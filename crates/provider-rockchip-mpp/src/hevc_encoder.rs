// SPDX-License-Identifier: LicenseRef-Proprietary

//! Rockchip MPP 的 HEVC 编码器：Main/8-bit 与 **Main10/P010** 两档。**没有软件回退**。
//!
//! 理由与解码侧逐字相同：一个悄悄降级到软件编码的路径会以"慢十倍"的形式出现，而不是
//! 以错误的形式——那种问题要靠看时间才能发现。这里宁可失败。
//!
//! ## 为什么要它：新架构在板子上**出不了片**
//!
//! 解码侧已经有 `MppVideoDecoding`，输出端却只有 Apple 那一个 `VideoEncoderFactory`。
//! 于是板子上的 `PanoramaSession` 即使能解码、能拼接，`encodesOutput()` 那条口也开不出
//! 编码器——也就是说新链在 Linux 上**没有产品路径的出口**。这是 P5 的必要条件之一。
//!
//! ## 两种输入，来源不同
//!
//! - `HostNv12`：主机内存里的 NV12。要一次上传，但任何后端都能喂。
//! - `HostP010`：主机内存里的 P010（10 bit 在 `u16` 的**高**位）。产品的 ordinary
//!   Main10 链就是这一档：新架构在板子上此前**出不了 10 bit 片**——这个编码器只认
//!   8 位，而产品的输出格式是 P010，于是 `session.openEncoder()` 在真素材上直接失败
//!   （"这个编码器只接 NV12 或 RGBA8 的 8 位输入"）。
//! - `NativeNv12`：DMA-BUF 里的 NV12。零拷贝，由 RGA 或 GLES 的产物直接进编码器。
//! - `NativeRgba8`：DMA-BUF 里的 RGBA8。硬件自己做 RGB→YUV，**它的舍入与 RGA 不一定
//!   相同**——所以这是一个显式选项，不是"顺手也支持"。
//!
//! 三者不是同一件事的三档：选了 native 之后帧的所有权与对齐要求都变了（64 字节行跨度、
//! 16 行存储高度），所以它是配置项而不是运行期的自动选择。
//!
//! ## 输出
//!
//! 4 字节长度前缀的 HEVC（不是 Annex-B），同步帧带完整的 hvcC。
//!
//! **档次由输入决定，并且要核对 MPP 真的产出了它**：8 位输入要 Main（`profile_idc` 1、
//! bitDepth 8），P010 输入要 Main10（`profile_idc` 2、bitDepth 10）。配了不等于给了
//! ——MPP 交出别的档次时构造直接失败，而不是让封装器隐式收下这些样本。
//!
//! ## 定序
//!
//! 调用必须串行，`encode_*` 是同步的、一次返回一个 access unit，PTS 必须严格递增。
//! `last = true` 提交 EOS，之后不能再有帧。

use pano_container_hevc::ParameterSets;
use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_interop_dmabuf::{Image, PixelFormat};

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[path = "hevc_encoder_mpp.rs"]
mod imp;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[path = "hevc_encoder_unavailable.rs"]
mod imp;

/// 编码器的输入形态。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EncoderInput {
    /// 主机内存里的 NV12。
    #[default]
    HostNv12,
    /// 主机内存里的 P010。
    HostP010,
    /// DMA-BUF 里的 NV12。
    NativeNv12,
    /// DMA-BUF 里的 RGBA8。
    NativeRgba8,
}

impl EncoderInput {
    /// 是否是 DMA-BUF 输入。
    #[must_use]
    pub const fn is_native(self) -> bool {
        !matches!(self, Self::HostNv12 | Self::HostP010)
    }

    /// DMA-BUF 输入要求的像素格式。
    const fn expected_format(self) -> PixelFormat {
        match self {
            Self::NativeRgba8 => PixelFormat::Rgba8,
            Self::HostNv12 | Self::HostP010 | Self::NativeNv12 => PixelFormat::Nv12,
        }
    }
}

/// 编码器配置。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HevcEncoderConfig {
    /// YCbCr signal encoded into the HEVC VUI.
    pub color: pano_contracts::ColorSpec,
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 帧率分子。
    pub frame_rate_numerator: u32,
    /// 帧率分母。
    pub frame_rate_denominator: u32,
    /// 同步帧间隔。
    pub keyframe_interval: u32,
    /// 固定 QP。码率控制模式是 FIXQP——**不是**"没实现码率控制"，而是导出要的是可
    /// 复现的输出，而 ABR 的码率决策依赖运行时间。
    pub quantizer: u32,
    /// 输入形态。
    pub input: EncoderInput,
}

impl Default for HevcEncoderConfig {
    fn default() -> Self {
        Self {
            color: Default::default(),
            width: 0,
            height: 0,
            frame_rate_numerator: 30,
            frame_rate_denominator: 1,
            keyframe_interval: 30,
            quantizer: 26,
            input: EncoderInput::HostNv12,
        }
    }
}

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 配置是否可解。**不碰 MPP**，所以在没有 `librockchip_mpp` 的机器上也给同样的答案——
/// "这组尺寸/帧率/GOP 合不合法"不该因为换了台机器而不同。
///
/// # Errors
///
/// 任何一项越界时返回 [`ErrorCode::InvalidArgument`]。
pub fn validate_encoder_config(config: &HevcEncoderConfig) -> Status {
    // 逐条上界与遗留实现逐字相同——放宽任何一条都会把一个 MPP 会拒绝的配置放进去，
    // 而那时失败发生在第一帧而不是构造时。
    if config.width < 2 || config.height < 2 || config.width > 8192 || config.height > 8192 {
        return Err(invalid("MPP 编码器的尺寸必须在 2..8192 之间"));
    }
    // **必须是偶数。** 4:2:0 的色度平面是半宽半高，奇数尺寸没有唯一的取整方式，而各处
    // 取整不一致的后果是最后一行/列错位——不报错。
    if config.width % 2 != 0 || config.height % 2 != 0 {
        return Err(invalid("MPP 编码器的尺寸必须是偶数（4:2:0）"));
    }
    if config.frame_rate_numerator == 0
        || config.frame_rate_denominator == 0
        || config.frame_rate_numerator > 1_000_000
        || config.frame_rate_denominator > 1_000_000
    {
        return Err(invalid("MPP 编码器的帧率必须非零且在上界内"));
    }
    if config.keyframe_interval == 0 || config.keyframe_interval > 1_000_000 {
        // 0 不是"由实现决定"：这一层要的是一个确定的 GOP，因为导出的可复现性依赖它。
        // 要"由实现决定"的那层在 `MppVideoEncoderFactory` 里补默认值。
        return Err(invalid("MPP 编码器需要一个明确的同步帧间隔"));
    }
    if config.quantizer > 51 {
        return Err(invalid("HEVC 的 QP 上限是 51"));
    }
    Ok(())
}

/// 这台机器上有没有 MPP。
///
/// 库在不在与设备能不能用是两件事，只有问它才知道：创建一个编码上下文再销毁是最轻的
/// 问法——它不碰任何配置，所以不会因为参数不合法而误报不可用。
#[must_use]
pub fn mpp_encoder_available() -> bool {
    imp::mpp_encoder_available()
}

/// 这块硬件到底能不能编 **Main10**。
///
/// **这件事只能量，不能从配置里读。** RK3588 上 `h265:profile = 2` 配得下去、
/// `MPP_ENC_SET_CFG` 也返回成功，而它交回来的参数集仍然是 `profile_idc` 1 / bitDepth 8
/// （板子实测）。于是"支持"这个问题只有一个可靠的问法：真的建一个 Main10 编码器，看它
/// 交出来的档次是什么。第一次调用时量一次并记住——建一个 64×64 的上下文再销毁，比在
/// `openEncoder` 上失败便宜得多，而那种失败正是 `supports()` 协议明确禁止的答法（"不要
/// 返回 true 然后在第一帧失败"）。
#[must_use]
pub fn mpp_main10_encoder_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        if !mpp_encoder_available() {
            return false;
        }
        // `create` 自己会核对 MPP 交出来的档次，所以这里只看它成不成。
        let probe = HevcEncoderConfig {
            width: 64,
            height: 64,
            frame_rate_numerator: 30,
            frame_rate_denominator: 1,
            keyframe_interval: 30,
            input: EncoderInput::HostP010,
            ..HevcEncoderConfig::default()
        };
        HevcEncoder::create(&probe).is_ok()
    })
}

/// 主机内存里的一帧 NV12。两个平面的行跨度由调用方声明，它们可以不等于宽度。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostNv12Frame<'a> {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面，至少 `(height - 1) * luma_row_stride + width` 字节。
    pub luma: &'a [u8],
    /// 交错 `CbCr` 平面，至少 `(height / 2 - 1) * chroma_row_stride + width` 字节。
    pub chroma: &'a [u8],
    /// 亮度行跨度（字节）。
    pub luma_row_stride: usize,
    /// 色度行跨度（字节）。
    pub chroma_row_stride: usize,
}

/// 主机内存里的一帧 P010，**编码器的输入**。两个平面的行跨度按字节声明，可以带
/// padding。
///
/// 名字带 `Encode` 是因为解码那一侧已经有一个 `HostP010Frame`（`P010Buffer` 的别名，
/// 解码器**产**出的那一份）。
///
/// 10 bit 的样本在 `u16` 的**高**位（P010 的约定），低 6 位是 0。与 NV12 那一条分开
/// 而不是加一个位深字段：两者的平面类型、行跨度单位与合法黑值都不同，合成一个入口会
/// 让每次调用都要先判断自己走的是哪一半。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostP010EncodeFrame<'a> {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 亮度平面。
    pub luma: &'a [u16],
    /// 交错 `CbCr` 平面。
    pub chroma: &'a [u16],
    /// 亮度行跨度（字节）。
    pub luma_row_stride_bytes: usize,
    /// 色度行跨度（字节）。
    pub chroma_row_stride_bytes: usize,
}

/// 一个编码好的 access unit。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodedAccessUnit {
    /// 4 字节长度前缀的 access unit。
    pub data: Vec<u8>,
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 时长。
    pub duration: MediaTime,
    /// 是否同步帧。
    pub keyframe: bool,
    /// 仅同步帧：完整的 hvcC。非同步帧是**根本没有**，与"有一个长度为零的配置"不是
    /// 一回事。
    pub configuration: Option<Vec<u8>>,
    /// 仅同步帧：hvcC 里的参数集。
    pub parameter_sets: Option<ParameterSets>,
}

/// 交给实现的一帧输入。
#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    expect(
        dead_code,
        reason = "没有 MPP 的那一份实现不读输入，构造它的入口照常校验"
    )
)]
pub(crate) enum EncodeInput<'a> {
    Nv12(&'a HostNv12Frame<'a>),
    P010(&'a HostP010EncodeFrame<'a>),
    Native(&'a Image),
}

/// 一个平面在 `rows` 行、每行 `row_elements` 个元素、行跨度 `stride` 个元素时至少要
/// 多少个元素。
fn plane_elements(rows: usize, stride: usize, row_elements: usize) -> Option<usize> {
    if rows == 0 {
        return Some(0);
    }
    (rows - 1).checked_mul(stride)?.checked_add(row_elements)
}

/// HEVC 硬件编码器。
pub struct HevcEncoder {
    inner: imp::Encoder,
}

impl core::fmt::Debug for HevcEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HevcEncoder").finish_non_exhaustive()
    }
}

impl HevcEncoder {
    /// 打开一路编码器。
    ///
    /// # Errors
    ///
    /// 配置非法时透传 [`validate_encoder_config`] 的错误；构建时没有 MPP、或 MPP 没有
    /// 产出配置要求的档次时返回 [`ErrorCode::Unsupported`]；MPP 失败时返回
    /// [`ErrorCode::IoError`]。
    pub fn create(config: &HevcEncoderConfig) -> Result<Self> {
        validate_encoder_config(config)?;
        imp::Encoder::create(config).map(|inner| Self { inner })
    }

    /// 主机 NV12。配置成 native 时拒绝——不要悄悄替调用方上传。
    ///
    /// # Errors
    ///
    /// 输入与配置不符、平面缺失或行跨度不足时返回 [`ErrorCode::InvalidArgument`]；其余
    /// 见 [`HevcEncoder::encode_dmabuf`]。
    pub fn encode_host(
        &mut self,
        frame: &HostNv12Frame<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        let config = self.inner.config();
        if config.input.is_native() {
            return Err(invalid("这个编码器配的是 DMA-BUF 输入，不收主机帧"));
        }
        if config.input == EncoderInput::HostP010 {
            return Err(invalid("这个编码器配的是主机 P010，不收 NV12"));
        }
        if frame.luma.is_empty() || frame.chroma.is_empty() {
            return Err(invalid("主机帧缺少亮度或色度平面"));
        }
        if frame.width != config.width || frame.height != config.height {
            return Err(invalid("帧尺寸与编码器配置不一致"));
        }
        let width = frame.width as usize;
        if frame.luma_row_stride < width || frame.chroma_row_stride < width {
            return Err(invalid("行跨度小于一行的字节数"));
        }
        let height = frame.height as usize;
        let luma = plane_elements(height, frame.luma_row_stride, width);
        let chroma = plane_elements(height / 2, frame.chroma_row_stride, width);
        if luma.is_none_or(|needed| frame.luma.len() < needed)
            || chroma.is_none_or(|needed| frame.chroma.len() < needed)
        {
            return Err(invalid("主机帧的平面比声明的尺寸与行跨度小"));
        }
        self.inner
            .encode(&EncodeInput::Nv12(frame), presentation_time, duration, last)
    }

    /// 主机 P010。配置成别的输入时拒绝——不要替调用方做位深转换。
    ///
    /// # Errors
    ///
    /// 输入与配置不符、平面缺失或行跨度不合法时返回 [`ErrorCode::InvalidArgument`]；其余
    /// 见 [`HevcEncoder::encode_dmabuf`]。
    pub fn encode_host_p010(
        &mut self,
        frame: &HostP010EncodeFrame<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        let config = self.inner.config();
        if config.input != EncoderInput::HostP010 {
            return Err(invalid("这个编码器没有配主机 P010 输入"));
        }
        if frame.luma.is_empty() || frame.chroma.is_empty() {
            return Err(invalid("P010 帧缺少亮度或色度平面"));
        }
        if frame.width != config.width || frame.height != config.height {
            return Err(invalid("帧尺寸与编码器配置不一致"));
        }
        // 一行的字节数是 `width * 2`：亮度每个样本两字节，色度一行是 W/2 对（Cb,Cr），
        // 加起来也是 `width * 2`。
        let row_bytes = frame.width as usize * 2;
        if frame.luma_row_stride_bytes < row_bytes || frame.chroma_row_stride_bytes < row_bytes {
            return Err(invalid("P010 的行跨度小于一行的字节数"));
        }
        if frame.luma_row_stride_bytes % 2 != 0 || frame.chroma_row_stride_bytes % 2 != 0 {
            return Err(invalid("P010 的行跨度必须是两字节的整数倍"));
        }
        let width = frame.width as usize;
        let height = frame.height as usize;
        let luma = plane_elements(height, frame.luma_row_stride_bytes / 2, width);
        let chroma = plane_elements(height / 2, frame.chroma_row_stride_bytes / 2, width);
        if luma.is_none_or(|needed| frame.luma.len() < needed)
            || chroma.is_none_or(|needed| frame.chroma.len() < needed)
        {
            return Err(invalid("P010 帧的平面比声明的尺寸与行跨度小"));
        }
        self.inner
            .encode(&EncodeInput::P010(frame), presentation_time, duration, last)
    }

    /// DMA-BUF。格式必须与配置一致，行跨度必须已经按 64 字节 / 16 行对齐。
    /// **调用方要先等它的生产者完成**：这里不为另一个设备的写入定序。
    ///
    /// # Errors
    ///
    /// 输入与配置不符或对齐不对时返回 [`ErrorCode::InvalidArgument`]；PTS 不严格递增、
    /// 时长非正或已经提交过 EOS 时返回 [`ErrorCode::InvalidArgument`]；MPP 失败时返回
    /// [`ErrorCode::IoError`]，之后的调用一律返回第一次失败的原因。
    pub fn encode_dmabuf(
        &mut self,
        image: &Image,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        let config = self.inner.config();
        if !config.input.is_native() {
            return Err(invalid("这个编码器配的是主机输入，不收 DMA-BUF"));
        }
        image.validate()?;
        if image.format != config.input.expected_format() {
            return Err(invalid("DMA-BUF 的格式与编码器配置不一致"));
        }
        if image.width != config.width || image.height != config.height {
            return Err(invalid("帧尺寸与编码器配置不一致"));
        }
        // **对齐必须已经对上。** MPP 按配置里的 stride/ver_stride 读那块内存；不符时它
        // 读到的是错位的像素，而不是一个错误。
        if image.stride_bytes != self.inner.row_stride()
            || image.storage_height != self.inner.storage_height()
        {
            return Err(invalid("DMA-BUF 的行跨度或存储高度与编码器要求的对齐不符"));
        }
        self.inner.encode(
            &EncodeInput::Native(image),
            presentation_time,
            duration,
            last,
        )
    }

    /// 是否已经提交过 EOS。
    #[must_use]
    pub fn finished(&self) -> bool {
        self.inner.done()
    }

    /// 配置要求的行跨度。DMA-BUF 的调用方要按它分配。
    #[must_use]
    pub fn required_row_stride(&self) -> u32 {
        self.inner.row_stride()
    }

    /// 配置要求的存储高度。DMA-BUF 的调用方要按它分配。
    #[must_use]
    pub fn required_storage_height(&self) -> u32 {
        self.inner.storage_height()
    }
}
