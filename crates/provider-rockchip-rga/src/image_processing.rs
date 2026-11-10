// SPDX-License-Identifier: LicenseRef-Proprietary

//! RGA 的 [`ImageProcessing`] 适配：固定功能 2D，在 DMA-BUF 域上。
//!
//! [`ImageProcessing`] 的抬头写着「全景投影、任意光流 warp 和融合不属于固定功能 2D
//! 硬件，实现方应当如实拒绝」——RGA 正是那句话描述的硬件。它能做的是 convert 与
//! copy；resize 它也能做，但**这一版只接 convert 与 copy**：[`convert_dmabuf`] 是一次
//! 同步的格式转换/缩放，而把缩放接出来需要先确定 RGA 的缩放滤波与 portable 路径是否
//! 逐位一致，那是另一件事。
//!
//! ## 为什么在 DMA-BUF 域上
//!
//! RGA 吃的是 DMA-BUF，不是主机指针。这个 adapter 因此只接受 DMA-BUF 域的面，跨域要
//! 由 `ResourceInterop` 协商并由计划插入显式的 Transfer 节点。
//!
//! ## 一处硬性拒绝：源与目的不能是同一块
//!
//! RGA 对同一块缓冲原地转换的行为未定义。[`convert_dmabuf`] 已经拒绝了，这里在
//! **发起之前**再拒一次——原地转换的后果是输出一半新一半旧，而那不会报错。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pano_contracts::{
    ChannelOrder, ColorMatrix, Completion, ImageDescriptor, ImageOperation, ImageOperationRequest,
    ImageProcessing, ImageSurface, ResourceLease, SampleType, WritableLease,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_interop_dmabuf::{DMABUF_DOMAIN, DmaBufResourcePool, ImageSource};

use crate::rga::{convert_dmabuf, query_rga_support};

/// RGA 在这一版里接的格式。**列出来而不是"凡是 8 位就行"**：不在这张表里的格式
/// RGA 可能挑不到核，而那报的是 "no core match"，与"这个 provider 不做这种格式"是
/// 两回事。
fn is_supported_format(descriptor: &ImageDescriptor) -> bool {
    if descriptor.sample == SampleType::Unorm8
        && (descriptor.channels == ChannelOrder::Rgba || descriptor.channels == ChannelOrder::Bgra)
    {
        return true;
    }
    descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && (descriptor.sample == SampleType::Unorm8 || descriptor.sample == SampleType::Unorm16)
}

/// 是否是 RGBA8 之外的（也就是 YUV 的）格式。RGA 这条路上只有这两类。
fn is_yuv(descriptor: &ImageDescriptor) -> bool {
    descriptor.channels == ChannelOrder::Yuv420SemiPlanar
}

/// RGA 在这次转换上**实际**会用哪个 YCbCr 矩阵。
///
/// 不是"请求里写的那个"——这两者曾在 YUV→RGB 方向上不一致：色彩空间字段属于目的
/// 通道，而 legacy 的写法把它写在源通道上，于是被静默忽略，转换回落到 BT.601。
///
/// 把它写成一个纯函数而不是藏在 `supports()` 里，有两个理由：
///
/// - 它**不需要硬件**就能被测。`supports()` 第一件事是问这台机器上有没有 RGA，所以
///   嵌在里面的判断只能在板子上验；而这条规则是请求的纯函数。
/// - D-6 的决定落地时（把字段挪到目的通道），要改的是**这一个**函数加 `rga_im2d.rs`
///   里那两行，而不是散在各处的条件。
#[must_use]
pub fn rga_actual_matrix(request: &ImageOperationRequest) -> ColorMatrix {
    let source_yuv = is_yuv(&request.source);
    let destination_yuv = is_yuv(&request.destination);
    if source_yuv && !destination_yuv {
        // **YUV→RGB：BT.709**（2026-09-12 起）。色彩空间值此前写在源通道上被忽略、
        // 回落到 BT.601；D-6 改正之后它写在目的通道上，真的生效。实测数据在
        // `rga_im2d.rs` 里那段注释。
        return ColorMatrix::Bt709;
    }
    if !source_yuv && destination_yuv {
        // RGB→YUV：legacy 把值放在了目的通道上，生效，确实是 BT.709。
        return ColorMatrix::Bt709;
    }
    // 同类之间不转矩阵（YUV→YUV 是重排，RGB→RGB 是拷贝），所以"实际用了哪个矩阵"没有
    // 意义——按请求里的说法算相符。
    request.destination.color.matrix
}

/// 请求声明的矩阵与 RGA 实际会用的那个是否相符。
///
/// `Unspecified` 视为相符：调用方没有对矩阵提出要求。**声明了别的就必须被拒绝**——
/// 此前这条路会接受一份写着 bt709 的 YUV→RGB 请求然后交出 BT.601 的像素，而下游拿着
/// 那份描述去做后续颜色运算，错得毫无征兆。
#[must_use]
pub fn rga_matrix_agrees(request: &ImageOperationRequest) -> bool {
    let declared = request.destination.color.matrix;
    if declared == ColorMatrix::Unspecified {
        return true;
    }
    declared == rga_actual_matrix(request)
}

/// RGA 的 [`ImageProcessing`] 实现。只接 DMA-BUF 域上的 convert 与 copy。
#[derive(Debug)]
pub struct RgaImageProcessing {
    pool: Arc<DmaBufResourcePool>,
    operations: AtomicUsize,
}

impl RgaImageProcessing {
    /// 以提供源与目的原生描述的 DMA-BUF 池构造。
    #[must_use]
    pub fn new(pool: Arc<DmaBufResourcePool>) -> Self {
        Self {
            pool,
            operations: AtomicUsize::new(0),
        }
    }

    /// 已成功提交的操作数。
    #[must_use]
    pub fn operation_count(&self) -> usize {
        self.operations.load(Ordering::Relaxed)
    }
}

impl ImageProcessing for RgaImageProcessing {
    fn supports(&self, request: &ImageOperationRequest) -> bool {
        // 这台机器上没有 RGA 时如实说不。返回 true 然后在第一帧失败，正是
        // `supports()` 存在要避免的事。
        if !query_rga_support().available {
            return false;
        }
        // **全景投影、任意 warp、融合不在这里。** `ImageProcessing` 的抬头明写了这一
        // 条，而 RGA 正是它描述的那种固定功能硬件。
        if request.operation != ImageOperation::Convert && request.operation != ImageOperation::Copy
        {
            return false;
        }
        if !request.source.valid() || !request.destination.valid() {
            return false;
        }
        if !is_supported_format(&request.source) || !is_supported_format(&request.destination) {
            return false;
        }
        // **声明的矩阵与实际会用的那个必须相符。** 见 `rga_matrix_agrees` 的抬头。D-6
        // 改正之后两个方向都是 BT.709，所以这条检查现在很少拦住什么——留着是因为它拦
        // 的是"声明与实际不符"，而不是"某个具体的矩阵"：下一次有人改那两行时，声明会
        // 跟着一起变还是落后，全靠它。
        if !rga_matrix_agrees(request) {
            return false;
        }
        // copy 不改格式也不改尺寸；改了就不是 copy 了。
        if request.operation == ImageOperation::Copy {
            return request.source.width == request.destination.width
                && request.source.height == request.destination.height
                && request.source.sample == request.destination.sample
                && request.source.channels == request.destination.channels;
        }
        // convert 这一版不改尺寸——缩放要先确定 RGA 的滤波与 portable 路径是否逐位
        // 一致，那是另一件事。
        request.source.width == request.destination.width
            && request.source.height == request.destination.height
    }

    fn submit(
        &self,
        request: &ImageOperationRequest,
        source: &ImageSurface,
        destination: WritableLease,
    ) -> Result<ResourceLease> {
        if !self.supports(request) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "RGA 不做这次操作",
            ));
        }
        if !source.valid() || source.domain() != DMABUF_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "RGA 的源必须是 DMA-BUF 域的面",
            ));
        }
        if !destination.valid() || destination.descriptor().domain != DMABUF_DOMAIN {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "RGA 的目的必须是 DMA-BUF 域的面",
            ));
        }
        // 提交的两端描述必须与请求一致——请求是计划筛候选时用的那份事实，提交时换一份
        // 就等于绕过了筛选。
        if *source.descriptor() != request.source {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "提交的源描述与请求不一致",
            ));
        }
        // **源与目的不能是同一块。** RGA 原地转换的行为未定义，后果是输出一半新一半旧，
        // 而那不会报错。在发起之前就拒。
        if source.lease().descriptor().allocation == destination.descriptor().allocation {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "RGA 不能原地转换：源与目的必须是两块不同的分配",
            ));
        }
        // 持有句柄不等于可以读。
        source.ready().wait()?;

        let source_image = self.pool.image_for(source.lease().descriptor())?;
        let destination_image = self.pool.image_for(destination.descriptor())?;

        convert_dmabuf(&source_image, &destination_image)?;
        self.operations.fetch_add(1, Ordering::Relaxed);
        // `convert_dmabuf` 是同步的（IM_SYNC）：返回时目的缓冲在设备端已完成，所以发布
        // 一个立即就绪的 Completion 是**真的**。改成异步提交的那天，这里必须换成真正的
        // 完成信号。
        destination.publish(Completion::immediate())
    }
}
