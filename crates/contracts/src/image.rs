// SPDX-License-Identifier: LicenseRef-Proprietary

//! 图像语义与原生存储分开描述。
//!
//! 逻辑尺寸、像素类型、颜色学属于图像；tiling、stride、原生格式属于存储。把两者混在
//! 一个结构里，会得到"宽高位深都一样所以能直连"这种错误结论——P010 与 NV15 就是反例：
//! 同样是 10 bit、同样的宽高，前者用 16 位容器承载一个样本，后者把 4 个 10 bit 分量
//! 打包进 5 字节，两者不能互换。

use core::fmt;

use pano_core::Result;

use crate::completion::Completion;
use crate::resource::ResourceLease;
use crate::resource_domain::ResourceDomainId;

/// 单个分量的数值类型。位深单列，因为 10 bit 样本可以放在 16 位容器里。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SampleType {
    /// 8 位无符号归一化。
    #[default]
    Unorm8,
    /// 16 位无符号归一化。
    Unorm16,
    /// IEEE 754 binary16。
    Float16,
    /// IEEE 754 binary32。
    Float32,
    /// 三个 10 位颜色分量与 2 位 alpha 打包在一个 32 位字中。
    Unorm10A2,
}

impl SampleType {
    /// 稳定名称。
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unorm8 => "unorm8",
            Self::Unorm16 => "unorm16",
            Self::Unorm10A2 => "unorm10a2",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
        }
    }

    /// 容器位宽。
    #[must_use]
    pub const fn container_bits(self) -> u8 {
        match self {
            Self::Unorm8 => 8,
            Self::Unorm10A2 => 10,
            Self::Unorm16 | Self::Float16 => 16,
            Self::Float32 => 32,
        }
    }
}

/// 分量排列。名字按内存中的字节顺序，不按某个平台的习惯叫法。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChannelOrder {
    /// 单通道。
    R,
    /// 双通道。
    Rg,
    /// 三通道。
    Rgb,
    /// 四通道 RGBA。
    #[default]
    Rgba,
    /// 四通道 BGRA。
    Bgra,
    /// 亮度 + 交错色度，色度平面独立。
    Yuv420SemiPlanar,
}

impl ChannelOrder {
    /// 稳定名称。
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::R => "r",
            Self::Rg => "rg",
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
            Self::Bgra => "bgra",
            Self::Yuv420SemiPlanar => "yuv420sp",
        }
    }
}

/// 原色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorPrimaries {
    /// 未指定。
    #[default]
    Unspecified,
    /// BT.709。
    Bt709,
    /// BT.2020。
    Bt2020,
    /// Display P3。
    P3,
}

/// 传递函数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TransferFunction {
    /// 未指定。
    #[default]
    Unspecified,
    /// 线性光。混合与补偿是否在线性域进行必须显式标注。
    Linear,
    /// BT.709。
    Bt709,
    /// SMPTE ST 2084。
    Pq,
    /// HLG。
    Hlg,
    /// sRGB。
    SRgb,
}

/// YCbCr→RGB 的矩阵。
///
/// `Bt601` 在这里**不是**为了支持 SD 素材：它是因为有硬件真的按它转，而契约表达不了
/// 那件事。RK3588 的 RGA 在 YUV→RGB 方向上把色彩空间字段写在了源通道上（那个字段属于
/// 目的通道），于是被静默忽略，转换回落到 BT.601。枚举里没有这一项的时候，那个
/// provider 只能接受一份写着 bt709 的请求然后交出 BT.601 的像素，**而且无法如实拒绝**。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorMatrix {
    /// 未指定。
    #[default]
    Unspecified,
    /// 恒等（RGB）。
    Identity,
    /// BT.601。
    Bt601,
    /// BT.709。
    Bt709,
    /// BT.2020 non-constant luminance。
    Bt2020Ncl,
}

/// 码值范围。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorRange {
    /// 未指定。
    #[default]
    Unspecified,
    /// video range。
    Limited,
    /// full range。
    Full,
}

/// Location of a 4:2:0 chroma sample relative to its luma block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChromaLocation {
    /// The decoder supplied no location.
    #[default]
    Unspecified,
    /// Co-sited with the left column, vertically centered.
    Left,
    /// Centered on both axes.
    Center,
    /// Co-sited with the top-left luma sample.
    TopLeft,
    /// Centered on the top row.
    Top,
    /// Co-sited with the bottom-left luma sample.
    BottomLeft,
    /// Centered on the bottom row.
    Bottom,
}

/// 颜色学。
///
/// 四项分别声明，不用一个"色彩空间"枚举打包——BT.709 的 primaries 配 linear transfer
/// 是合法组合，把它们绑死会让线性光工作域无法表达。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ColorSpec {
    /// 原色。
    pub primaries: ColorPrimaries,
    /// 传递函数。
    pub transfer: TransferFunction,
    /// 矩阵。
    pub matrix: ColorMatrix,
    /// 范围。
    pub range: ColorRange,
}

impl ColorSpec {
    /// H.273 (H.265 VUI / MP4 nclx) primaries, transfer characteristics and matrix coefficients.
    pub const fn h273(self) -> (u8, u8, u8) {
        let primaries = match self.primaries {
            ColorPrimaries::Bt2020 => 9,
            ColorPrimaries::P3 => 12,
            _ => 1,
        };
        let transfer = match self.transfer {
            TransferFunction::Pq => 16,
            TransferFunction::Hlg => 18,
            TransferFunction::Linear => 8,
            TransferFunction::SRgb => 13,
            _ => 1,
        };
        let matrix = match self.matrix {
            ColorMatrix::Identity => 0,
            ColorMatrix::Bt601 => 6,
            ColorMatrix::Bt2020Ncl => 9,
            ColorMatrix::Unspecified if primaries == 9 => 9,
            _ => 1,
        };
        (primaries, transfer, matrix)
    }
}

/// 像素矩形。原点在左上，像素中心为 n + 0.5。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rect {
    /// 左边。
    pub x: u32,
    /// 上边。
    pub y: u32,
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
}

impl Rect {
    /// 宽或高为零。
    #[must_use]
    pub const fn empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// 图像的逻辑描述。这里没有地址、没有 stride、没有原生格式枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDescriptor {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 分量类型。
    pub sample: SampleType,
    /// 分量排列。
    pub channels: ChannelOrder,
    /// 有效样本位深。unorm16 容器里的 10 bit 样本记 10，不是 16。
    pub bits_per_sample: u8,
    /// 是否带 alpha。
    pub has_alpha: bool,
    /// 有效区域。解码器给出的对齐尺寸大于有效区域时，二者不同。
    pub valid_region: Rect,
    /// 颜色学。
    pub color: ColorSpec,
}

impl Default for ImageDescriptor {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            sample: SampleType::Unorm8,
            channels: ChannelOrder::Rgba,
            bits_per_sample: 8,
            has_alpha: false,
            valid_region: Rect::default(),
            color: ColorSpec::default(),
        }
    }
}

impl ImageDescriptor {
    /// Packed B, G and R in bits 0..30 of a little-endian word, followed by alpha.
    #[must_use]
    pub fn is_bgr10a2(&self) -> bool {
        self.sample == SampleType::Unorm10A2
            && self.channels == ChannelOrder::Bgra
            && self.bits_per_sample == 10
    }

    /// 尺寸、位深、alpha 与有效区域都自洽。
    #[must_use]
    pub fn valid(&self) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        if self.bits_per_sample == 0 {
            return false;
        }
        if self.sample == SampleType::Unorm10A2
            && (self.bits_per_sample != 10
                || !matches!(self.channels, ChannelOrder::Rgba | ChannelOrder::Bgra))
        {
            return false;
        }
        // 有效位深不能超过容器：10 bit 装进 unorm16 合法，18 bit 不合法。
        if self.bits_per_sample > self.sample.container_bits() {
            return false;
        }
        if self.has_alpha
            && self.channels != ChannelOrder::Rgba
            && self.channels != ChannelOrder::Bgra
        {
            return false;
        }
        self.valid_region_in_bounds()
    }

    /// 有效区域是否落在图像内。未指定有效区域时按整幅图处理。
    #[must_use]
    pub fn valid_region_in_bounds(&self) -> bool {
        if self.valid_region.empty() {
            return true;
        }
        let right = u64::from(self.valid_region.x) + u64::from(self.valid_region.width);
        let bottom = u64::from(self.valid_region.y) + u64::from(self.valid_region.height);
        right <= u64::from(self.width) && bottom <= u64::from(self.height)
    }

    /// 人类可读的描述。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ImageDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}x{} {}/{}@{}bit",
            self.width,
            self.height,
            self.channels.name(),
            self.sample.name(),
            self.bits_per_sample
        )?;
        if !self.valid_region.empty() {
            write!(
                f,
                " valid={}x{}+{}+{}",
                self.valid_region.width,
                self.valid_region.height,
                self.valid_region.x,
                self.valid_region.y
            )?;
        }
        if self.color.transfer == TransferFunction::Linear {
            f.write_str(" linear-light")?;
        }
        Ok(())
    }
}

/// 一帧图像的存储。句柄是不透明的：它持有租约，不暴露原生对象。
#[derive(Clone, Debug, Default)]
pub struct ImageSurface {
    descriptor: ImageDescriptor,
    lease: ResourceLease,
}

impl ImageSurface {
    /// 以描述与租约构造。
    #[must_use]
    pub fn new(descriptor: ImageDescriptor, lease: ResourceLease) -> Self {
        Self { descriptor, lease }
    }

    /// 描述与租约都有效。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.descriptor.valid() && self.lease.valid()
    }

    /// 逻辑描述。
    #[must_use]
    pub fn descriptor(&self) -> &ImageDescriptor {
        &self.descriptor
    }

    /// 租约。
    #[must_use]
    pub fn lease(&self) -> &ResourceLease {
        &self.lease
    }

    /// 所在资源域。
    #[must_use]
    pub fn domain(&self) -> ResourceDomainId {
        self.lease.domain()
    }

    /// 像素何时可读。持有句柄不等于可以读。
    #[must_use]
    pub fn ready(&self) -> &Completion {
        self.lease.ready()
    }
}

/// 映射视图中的一个平面。`data` 在产生它的视图存活期间有效。
#[derive(Clone, Copy, Debug)]
pub struct MappedPlane {
    /// 平面首地址。
    pub data: *mut u8,
    /// 相邻行首的字节间距。
    pub row_stride: usize,
    /// 平面宽（样本）。
    pub width: u32,
    /// 平面高（行）。
    pub height: u32,
}

impl Default for MappedPlane {
    fn default() -> Self {
        Self {
            data: core::ptr::null_mut(),
            row_stride: 0,
            width: 0,
            height: 0,
        }
    }
}

/// 一次有效的 host 映射所产生的线性视图。
///
/// 它的生存期就是映射的作用域：析构即 unmap。缓存一致性由 adapter 负责，与设备任务
/// 是否完成无关。
pub trait MappedImageView {
    /// 平面数。
    fn plane_count(&self) -> usize;

    /// 第 `index` 个平面。
    ///
    /// # Errors
    ///
    /// 下标越界时返回 [`pano_core::ErrorCode::OutOfBounds`]。
    fn plane(&self, index: usize) -> Result<MappedPlane>;

    /// 逻辑描述。
    fn descriptor(&self) -> &ImageDescriptor;
}

/// 每像素字节数。**只对交错排列的格式有意义**，平面格式返回 0。
///
/// 主机、Metal、GLES 三个域的分配器都要按描述算字节，而这件事完全由描述符决定，与
/// 域无关。各自抄一份的那天，三份会各自漂移——而"字节算错了"表现出来的是行错位，
/// 不是一条错误。
#[must_use]
pub const fn bytes_per_pixel(sample: SampleType, order: ChannelOrder) -> usize {
    let channels = match order {
        ChannelOrder::R => 1,
        ChannelOrder::Rg => 2,
        ChannelOrder::Rgb => 3,
        ChannelOrder::Rgba | ChannelOrder::Bgra => 4,
        // 平面格式没有单一的"每像素字节数"。
        ChannelOrder::Yuv420SemiPlanar => return 0,
    };
    match sample {
        SampleType::Unorm8 => channels,
        SampleType::Unorm10A2 => {
            if channels == 4 {
                4
            } else {
                0
            }
        }
        SampleType::Unorm16 | SampleType::Float16 => channels * 2,
        SampleType::Float32 => channels * 4,
    }
}

/// 一张面**紧密排列**时的字节数。平面格式按各平面之和算。
///
/// **返回 0 表示这个描述符没有紧密排列的字节数**：不认识的格式，或者 4:2:0 半平面
/// 的高度是奇数——色度是半高，奇数没有唯一的取整方式，而各处取整不一致的后果是最后
/// 一行错位。调用方据此如实拒绝，不要拿 0 继续算。
#[must_use]
pub const fn image_byte_size(descriptor: &ImageDescriptor) -> u64 {
    if matches!(descriptor.channels, ChannelOrder::Yuv420SemiPlanar) {
        // 容器宽度由 `sample` 说，`bits_per_sample` 说的是有效位深：P010 是 unorm16
        // 里的 10 bit，NV12 是 unorm8 里的 8 bit。
        let sample_bytes: u64 = match descriptor.sample {
            SampleType::Unorm8 => 1,
            SampleType::Unorm16 => 2,
            SampleType::Unorm10A2 | SampleType::Float16 | SampleType::Float32 => return 0,
        };
        if descriptor.height % 2 != 0 {
            return 0;
        }
        // 色度一行是 W/2 个样本对，字节数与亮度一行相同。
        let luma_row = descriptor.width as u64 * sample_bytes;
        return luma_row * descriptor.height as u64 + luma_row * (descriptor.height / 2) as u64;
    }
    let per_pixel = bytes_per_pixel(descriptor.sample, descriptor.channels) as u64;
    if per_pixel == 0 {
        return 0;
    }
    descriptor.width as u64 * descriptor.height as u64 * per_pixel
}
