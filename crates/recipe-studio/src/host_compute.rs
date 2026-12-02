// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 配方 kernel 的 **host 实现**：第一个真实的 [`ComputeProviding`]。
//!
//! 在它之前，[`ComputeProviding`] 只有拒绝型替身。协议、资源域、计划编译各自都能单独
//! 测，但没有一条路径把三者串起来跑过一次——所以下面这些事都是写这个类型时才第一次
//! 成立的：
//!
//! - 写租约真的被 `publish()` 消费掉，只读租约真的被交回去；
//! - 缓冲输入真的被 `map_read_buffer` 映射并按元素解释；
//! - `supports()` 真的会对不认识的 kernel 名说不。
//!
//! ## 它为什么在配方里，不在 host provider 里
//!
//! kernel 的名字与参数布局是**配方的契约**：`studio.pano_rect` 的第 0 号缓冲是网格
//! texcoord 表，这件事只有配方知道。host provider 提供的是可移植的算法，它不该知道有人
//! 把它当 kernel 派发。依赖方向也只允许这一种：配方在最外层，可以依赖 provider；反过来
//! 不行。
//!
//! ## 参数形状
//!
//! **大资源当输入面传、小标量走字节切片**（`studio.pano_rect` 为例）：
//!
//! - `images[0]`：master（camera 0）`RGBA16Float`
//! - `images[1]`：slave（camera 1）`RGBA16Float`
//! - `images[2]`：camera 0 / master 的遮罩（4 通道 unorm8）
//! - `images[3]`：camera 1 / slave 的遮罩（同上）
//! - `buffers[0]`：master 的 [`PanoMeshTexCoord`] 表（`mesh_width` × `mesh_height`）
//! - `buffers[1]`：slave 的同上
//! - `parameters`：[`PanoRectKernelParameters`]
//! - `outputs`：两张 BGRA8：`[0]` = master/lower，`[1]` = slave/upper
//!
//! ## 遮罩的编码方式由**描述符**说，不是参数块里的平行标志
//!
//! 遮罩是否按 sRGB EOTF 采样，写在 `ImageDescriptor::color.transfer` 里（`SRgb` 或
//! `Linear`）。参数块里一度有两个 `maskSrgb` 标志——那是**同一件事的第二份声明**，而两份
//! 可以分叉。
//!
//! 更要紧的是后端能不能照做：GL ES 的核心里没有单通道 sRGB 格式，所以遮罩必须以 4 通道
//! 到达，由驱动按 `SRGB8_ALPHA8` 做硬件 EOTF。写成 R8 + 一个标志的话，GLES 只能在着色器
//! 里算 EOTF——那与硬件的舍入不同，会改数值。Metal 侧同理（`BGRA8Unorm_sRGB` vs
//! `BGRA8Unorm`）。**编码方式写在描述符里，每个后端各自映射到自己的原生格式**，三边才都
//! 能照做。
//!
//! ## 为什么是**网格**，不是每像素的 remap 表
//!
//! 这个 kernel 一度收一张输出尺寸的 `PanoRectCpuRemapPoint` 数组。那是一个**只有 host
//! 能实现的形状**：GPU 的 `PanoRect` 走顶点属性 + triangle strip，把网格展开成逐像素的表
//! 正是它要避免的事——8K 输出时那张表约 0.8 GiB。kernel 名是契约，**契约必须是所有后端
//! 都表达得了的形状**。
//!
//! ## 两张 MRT 在一次派发里出
//!
//! `output_count = 2`：`outputs[0]` 是 lower/master/camera 0，`outputs[1]` 是
//! upper/slave/camera 1。**顺序按 camera 序号**，不按 [`PanoRectBgra8Pair`] 的字段顺序
//! （那个结构是 upper 在前）——两处顺序不同是有意的，所以实现里那一步赋值必须显式写
//! 出来，不能靠"看起来一一对应"。产品的 `PanoRect` 是**一次光栅、两个 MRT**，拆成两次提交
//! 就是把整个光栅循环跑两遍。
//!
//! ## 参数块的字节布局
//!
//! 各参数块按 C++ 结构体逐字段（全部 4 字节、无填充、本机字节序）编码；
//! `to_bytes`/`from_bytes` 是唯一的编解码处，`BYTES` 即 C++ 的 `sizeof`。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pano_contracts::{
    BufferSurface, ChannelOrder, ColorRange, ComputeProviding, ComputeRequest, ConstP010Image,
    ConstPlaneView, GlobalRotation3, ImageDescriptor, ImageSurface, MappedImageView, P010Image,
    PlaneView, ResourceAccess, ResourceDomainId, ResourceLease, Rgba16FloatSpan, SampleType,
    TransferFunction, WritableLease, bytes_per_pixel, immediate_completion, ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::nv12_bt709::{Nv12Image, convert_rgba16_float_to_nv12_with_color};
use pano_provider_host::p010_bt709::{
    ConstRgba16FloatImage, Rgba16FloatImage, convert_p010_to_rgba16_float_with_parameters,
    convert_rgba16_float_to_p010_with_parameters,
};
use pano_provider_host::{ImageSpan, render_global_rotation_rgba16_float, view_as_span};

use crate::compensation_tables::{
    COMPENSATION_TABLE_COUNT, CompensationTableSlot, compensation_table_channels,
    compensation_table_name, cylinder_cpst_image_index,
};
use crate::direct_reframe::{
    DIRECT_REFRAME_RGBA16F_KERNEL, DirectReframeKernelParameters,
    render_direct_reframe_rgba16f_host,
};
use crate::pano_mesh::{EisDualCameraCpuMesh, PanoMeshTexCoord};
use crate::pano_rect::{
    AiSepCpstPayload, EisCpuCylinderOptions, PanoRectBgra8Pair, PanoRectMaskPair, PanoRectSrgbMask,
    render_eis_cpu_cylinder_rgba16_float, render_eis_cpu_cylinder_rgba16_float_cpst,
    render_pano_rect_cpu_mesh_bgra8_rows, validate_cpst_alpha_heights,
};

/// P010 → `RGBA16Float`。**这一步是转码那条计划的第一步。**
///
/// 为什么需要它：硬件解码器交出的是 P010（Apple 与 MPP 的解码都是），而这条链的第一个
/// kernel（`PanoRect`）只收 `RGBA16Float`——旧实现里这次转换发生在 stitcher 之外，由驱动
/// 解码器的那一层做。新架构把解码放进了计划，于是这次转换也必须在计划里有位置，否则
/// "从解码开始"的那种会话根本喂不进 `PanoRect`，而失败会以"两眼原图必须是 `RGBA16Float`"的
/// 形式出现在一个指不出原因的地方。
///
/// **一次处理两只眼**：`output_count = 2`，与 `PanoRect` 的双 MRT 同理。两眼分两次派发也
/// 行，但那样这一步的输出就不是"一对眼睛"，下游要自己把两次结果配起来。
///
/// 输入面的 `bits_per_sample` 是 **10**（不是 16）：容器宽度由 `sample = Unorm16` 说，
/// 这一项说的是有效位深。
///
/// 数值本身不在这里：转换是 provider-host 的 `convert_p010_to_rgba16_float`，这个 kernel
/// 只是它的**派发口**。
pub const P010_DECODE_KERNEL: &str = "studio.p010_decode";

/// 全景的后置全局旋转。
///
/// 旧实现在 Cylinder 之后还有一步：GLES 那条是 `renderGlobalRotationRgba16Float`，Metal
/// 那条把它与 Cylinder **融进一次调用**。新链的 `cylinder_cpst` 参数块里没有旋转矩阵，
/// 所以那一步谁都没做——交出来的全景没有经过增稳与坐标基变换。它不报错，画面只是朝向
/// 不对。
///
/// **做成单独一个 stage，而不是塞进 Cylinder。** 塞进去要改那个 kernel 的参数块，而它的
/// 数值被逐位迁移对照钉着；单独一步与 GLES 那条的结构一致，三个后端的全局旋转也都已经在。
pub const GLOBAL_ROTATION_KERNEL: &str = "studio.global_rotation";

/// `RGBA16Float` → P010。**转码那条计划的最后一步（编码之前）。**
///
/// 与 [`P010_DECODE_KERNEL`] 对称，理由也对称：硬件编码器只收 P010，而这条链交出来的
/// 全景是 `RGBA16Float`。少了这一步，打开编码器会如实拒绝那份输入描述——而那句拒绝指向的
/// 是编码器，不是图的形态。一次一张（全景只有一张），所以 `output_count = 1`。
pub const P010_ENCODE_KERNEL: &str = "studio.p010_encode";

/// `RGBA16Float` → NV12。**RK3588 那条计划的最后一步（编码之前）。**
///
/// 与 [`P010_ENCODE_KERNEL`] 是**两条平行的出口，不是一条的降级**：RK3588 的硬件 HEVC
/// 编码器只出 8 bit（配了 Main10 profile 也没用，MPP 交回来的仍是 8 bit，板子实测），所以
/// 那条产品路径的成片是 Main 8 bit；Apple 那条收 P010、出 Main10。输出格式是**平台事实**，
/// 两条都要有。
///
/// 数值契约与 P010 那条**不同**（亮度系数、量化与色度求和方式都不同），各自取自各自那
/// 一侧的旧实现，见 provider-host `nv12_bt709` 的抬头。
pub const NV12_ENCODE_KERNEL: &str = "studio.nv12_encode";

/// `studio.pano_rect` 的 kernel 名。出现在 [`ComputeRequest::kernel`] 与诊断里，是
/// 契约的一部分。
pub const PANO_RECT_KERNEL: &str = "studio.pano_rect";

/// `studio.cylinder` 的 kernel 名。
pub const CYLINDER_KERNEL: &str = "studio.cylinder";

/// 带逐列颜色补偿的柱面。见 [`CylinderCpstKernelParameters`] 的说明。
pub const CYLINDER_CPST_KERNEL: &str = "studio.cylinder_cpst";

/// 按 C++ 结构体逐字段读参数块。
struct FieldReader<'a> {
    bytes: &'a [u8],
}

impl FieldReader<'_> {
    fn word(&mut self) -> Option<[u8; 4]> {
        let (head, tail) = self.bytes.split_first_chunk::<4>()?;
        self.bytes = tail;
        Some(*head)
    }

    fn u32(&mut self) -> Option<u32> {
        self.word().map(u32::from_ne_bytes)
    }

    fn i32(&mut self) -> Option<i32> {
        self.word().map(i32::from_ne_bytes)
    }

    fn f32(&mut self) -> Option<f32> {
        self.word().map(f32::from_ne_bytes)
    }
}

/// 按 C++ 结构体逐字段写参数块。
#[derive(Default)]
struct FieldWriter {
    bytes: Vec<u8>,
}

impl FieldWriter {
    fn put(mut self, word: [u8; 4]) -> Self {
        self.bytes.extend_from_slice(&word);
        self
    }
}

/// [`P010_DECODE_KERNEL`] 的标量参数块。尺寸写在这里而不是从描述符推导，理由与
/// `PanoRect` 的那一份相同：provider 要能核对两者一致。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct P010DecodeKernelParameters {
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
}

impl P010DecodeKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 8;

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        FieldWriter::default()
            .put(self.width.to_ne_bytes())
            .put(self.height.to_ne_bytes())
            .bytes
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut reader = FieldReader { bytes };
        Some(Self {
            width: reader.u32()?,
            height: reader.u32()?,
        })
    }
}

/// [`P010_ENCODE_KERNEL`] 的标量参数块。**宽高必须都是偶数**：Cb/Cr 是每 2×2 一对。
pub type P010EncodeKernelParameters = P010DecodeKernelParameters;

/// [`NV12_ENCODE_KERNEL`] 的标量参数块。**宽高必须都是偶数**：Cb/Cr 是每 2×2 一对。
pub type Nv12EncodeKernelParameters = P010DecodeKernelParameters;

/// [`GLOBAL_ROTATION_KERNEL`] 的标量参数块。
///
/// 矩阵**行主序**（`values[row * 3 + column]`），与 [`GlobalRotation3`] 逐字相同。与
/// `EisRotation3d`（行主序 double）和 `EisMatrix4`（列主序 float）都不是同一个类型——
/// 这三者混用过一次就会调半天。
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct GlobalRotationKernelParameters {
    /// 输出宽。
    pub output_width: u32,
    /// 输出高。
    pub output_height: u32,
    /// 行主序 3×3 旋转。
    pub row_major: [f32; 9],
}

impl Default for GlobalRotationKernelParameters {
    fn default() -> Self {
        Self {
            output_width: 0,
            output_height: 0,
            row_major: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl GlobalRotationKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 44;

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut writer = FieldWriter::default()
            .put(self.output_width.to_ne_bytes())
            .put(self.output_height.to_ne_bytes());
        for value in self.row_major {
            writer = writer.put(value.to_ne_bytes());
        }
        writer.bytes
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut reader = FieldReader { bytes };
        let output_width = reader.u32()?;
        let output_height = reader.u32()?;
        let mut row_major = [0.0; 9];
        for value in &mut row_major {
            *value = reader.f32()?;
        }
        Some(Self {
            output_width,
            output_height,
            row_major,
        })
    }
}

/// [`PANO_RECT_KERNEL`] 的标量参数块。
///
/// **按值逐字节传递**，所以布局是契约：不要插入指针、不要依赖默认值。尺寸写在这里而不
/// 是从输出描述推导，是为了让 provider 能核对两者一致——推导出来的东西无法与它自己比对。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PanoRectKernelParameters {
    /// 输出宽。
    pub output_width: u32,
    /// 输出高（这条带子的行数）。
    pub output_height: u32,
    /// 网格宽。
    pub mesh_width: u32,
    /// 网格高。
    pub mesh_height: u32,
    /// master 网格有效行区间起点。slave 写 [0, 0.65H)，master 写 [0.35H, H)。
    pub master_row_begin: u32,
    /// master 网格有效行区间终点（不含）。
    pub master_row_end: u32,
    /// slave 网格有效行区间起点。
    pub slave_row_begin: u32,
    /// slave 网格有效行区间终点（不含）。
    pub slave_row_end: u32,
    /// **全幅光栅的高度。**
    ///
    /// 产品只消费全景中央的一条带（seam 高度那么多行），而那条带的投影坐标必须按
    /// **全幅**高度算。把输出面的高度当全幅会把整个球压进那几百行——**不报错**，出来的
    /// seam 里有图，只是整幅被竖向压扁了，接到柱面上之后中央一条是黑的、两个半球也对
    /// 不上。旧实现传的是 `seam_width / 2` 与 `seam_first_row`，而这两个数在新的参数块
    /// 里**一度根本不存在**。
    ///
    /// 0 表示"这条带就是全幅"（全幅高 = `output_height`、首行 = 0）。给了非零值时必须
    /// 满足 `first_row + output_height <= panorama_height`。
    pub panorama_height: u32,
    /// 这条带子在全幅里的首行。语义见 [`Self::panorama_height`]。
    pub first_row: u32,
}

impl PanoRectKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 40;

    /// Metal 原生中央带在公共参数块后追加一个归一化投影高度。
    pub const BAND_BYTES: usize = Self::BYTES + size_of::<f32>();

    fn fields(&self) -> [u32; 10] {
        [
            self.output_width,
            self.output_height,
            self.mesh_width,
            self.mesh_height,
            self.master_row_begin,
            self.master_row_end,
            self.slave_row_begin,
            self.slave_row_end,
            self.panorama_height,
            self.first_row,
        ]
    }

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.fields()
            .into_iter()
            .fold(FieldWriter::default(), |writer, value| {
                writer.put(value.to_ne_bytes())
            })
            .bytes
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut reader = FieldReader { bytes };
        Some(Self {
            output_width: reader.u32()?,
            output_height: reader.u32()?,
            mesh_width: reader.u32()?,
            mesh_height: reader.u32()?,
            master_row_begin: reader.u32()?,
            master_row_end: reader.u32()?,
            slave_row_begin: reader.u32()?,
            slave_row_end: reader.u32()?,
            panorama_height: reader.u32()?,
            first_row: reader.u32()?,
        })
    }
}

/// [`CYLINDER_KERNEL`] 的标量参数块。
///
/// 网格的两张 texcoord 表走**两个缓冲**（master、slave），行区间这四个整数是标量所以走
/// 这里。把行区间塞进缓冲头部也能跑，但那样缓冲的元素数就不再等于网格点数，长度校验随之
/// 失去意义。布局是契约，理由同 [`PanoRectKernelParameters`]。
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct CylinderKernelParameters {
    /// 输出宽。
    pub output_width: u32,
    /// 输出高。
    pub output_height: u32,
    /// 网格宽。
    pub mesh_width: u32,
    /// 网格高。
    pub mesh_height: u32,
    /// master 网格有效行区间起点。
    pub master_row_begin: u32,
    /// master 网格有效行区间终点（不含）。
    pub master_row_end: u32,
    /// slave 网格有效行区间起点。
    pub slave_row_begin: u32,
    /// slave 网格有效行区间终点（不含）。
    pub slave_row_end: u32,
    /// 对应 `PanoRectPass::getOverlapRatio()` 写入 fragment buffer(1) 的值。
    pub stitch_width: f32,
    /// `EffectControl` 的纹理高。
    pub effect_texture_height: i32,
    /// 传进来的 mesh 必须已经是该帧最终 mesh。这个标志只是把上游的事实带下来，**不会**
    /// 让 cylinder 再作用一次增稳——重复作用会把增稳叠两遍。
    pub mesh_contains_intra_frame_stabilization: u32,
}

impl Default for CylinderKernelParameters {
    fn default() -> Self {
        Self {
            output_width: 0,
            output_height: 0,
            mesh_width: 0,
            mesh_height: 0,
            master_row_begin: 0,
            master_row_end: 0,
            slave_row_begin: 0,
            slave_row_end: 0,
            stitch_width: 0.2,
            effect_texture_height: 0,
            mesh_contains_intra_frame_stabilization: 1,
        }
    }
}

impl CylinderKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 44;

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        FieldWriter::default()
            .put(self.output_width.to_ne_bytes())
            .put(self.output_height.to_ne_bytes())
            .put(self.mesh_width.to_ne_bytes())
            .put(self.mesh_height.to_ne_bytes())
            .put(self.master_row_begin.to_ne_bytes())
            .put(self.master_row_end.to_ne_bytes())
            .put(self.slave_row_begin.to_ne_bytes())
            .put(self.slave_row_end.to_ne_bytes())
            .put(self.stitch_width.to_ne_bytes())
            .put(self.effect_texture_height.to_ne_bytes())
            .put(self.mesh_contains_intra_frame_stabilization.to_ne_bytes())
            .bytes
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut reader = FieldReader { bytes };
        Some(Self {
            output_width: reader.u32()?,
            output_height: reader.u32()?,
            mesh_width: reader.u32()?,
            mesh_height: reader.u32()?,
            master_row_begin: reader.u32()?,
            master_row_end: reader.u32()?,
            slave_row_begin: reader.u32()?,
            slave_row_end: reader.u32()?,
            stitch_width: reader.f32()?,
            effect_texture_height: reader.i32()?,
            mesh_contains_intra_frame_stabilization: reader.u32()?,
        })
    }
}

/// [`CYLINDER_CPST_KERNEL`] 的标量参数块。
///
/// ## 为什么是**另一个 kernel 名**，不是同一个的一个开关
///
/// 产品的柱面 fragment 有 colorAdjust=0 与 colorAdjust=1 两条分支，而它们要的**输入
/// 不同**：后者多七张逐列补偿表。[`ComputeRequest`] 的形状（各路输入的数量）就是筛候选
/// 的依据，同一个名字挂两种输入数量会让 `supports()` 无法回答"这一步你能不能做"——它
/// 只能回答其中一种。Metal 后端也按这两个契约选择独立的普通/CPST fragment。
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct CylinderCpstKernelParameters {
    /// 输出宽。
    pub output_width: u32,
    /// 输出高。
    pub output_height: u32,
    /// 网格宽。
    pub mesh_width: u32,
    /// 网格高。
    pub mesh_height: u32,
    /// master 网格有效行区间起点。
    pub master_row_begin: u32,
    /// master 网格有效行区间终点（不含）。
    pub master_row_end: u32,
    /// slave 网格有效行区间起点。
    pub slave_row_begin: u32,
    /// slave 网格有效行区间终点（不含）。
    pub slave_row_end: u32,
    /// 拼缝宽度比例。
    pub stitch_width: f32,
    /// mesh 是否已含帧内增稳。语义同 [`CylinderKernelParameters`]。
    pub mesh_contains_intra_frame_stabilization: u32,
    /// CPST 两个 alpha 高度相对的**源图高度**。
    ///
    /// 源图高度**不能从输入面推**：[`validate_cpst_alpha_heights`] 明写它不读 core seam
    /// 高度或 wide 高度——参考实现比的就是 CPST 源图高度。推一下会在某些几何上恰好相等，
    /// 于是错法只在另一些几何上显形。
    pub cpst_source_height: i32,
    /// 主 alpha 高度。
    pub ext_alpha_height: i32,
    /// 边缘 alpha 高度。
    pub edge_ext_alpha_height: i32,
    /// Metal 那条着色器的纹理缩放。**host 实现只接 1**：产品就是 1，而 host 那条链里没有
    /// 对应的缩放——接了别的值就得发明一个产品没有的行为。
    pub texture_scale: f32,
}

impl Default for CylinderCpstKernelParameters {
    fn default() -> Self {
        Self {
            output_width: 0,
            output_height: 0,
            mesh_width: 0,
            mesh_height: 0,
            master_row_begin: 0,
            master_row_end: 0,
            slave_row_begin: 0,
            slave_row_end: 0,
            stitch_width: 0.2,
            mesh_contains_intra_frame_stabilization: 1,
            cpst_source_height: 0,
            ext_alpha_height: 0,
            edge_ext_alpha_height: 0,
            texture_scale: 1.0,
        }
    }
}

impl CylinderCpstKernelParameters {
    /// 参数块的字节数（C++ 的 `sizeof`）。
    pub const BYTES: usize = 56;

    /// 编码成参数字节。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        FieldWriter::default()
            .put(self.output_width.to_ne_bytes())
            .put(self.output_height.to_ne_bytes())
            .put(self.mesh_width.to_ne_bytes())
            .put(self.mesh_height.to_ne_bytes())
            .put(self.master_row_begin.to_ne_bytes())
            .put(self.master_row_end.to_ne_bytes())
            .put(self.slave_row_begin.to_ne_bytes())
            .put(self.slave_row_end.to_ne_bytes())
            .put(self.stitch_width.to_ne_bytes())
            .put(self.mesh_contains_intra_frame_stabilization.to_ne_bytes())
            .put(self.cpst_source_height.to_ne_bytes())
            .put(self.ext_alpha_height.to_ne_bytes())
            .put(self.edge_ext_alpha_height.to_ne_bytes())
            .put(self.texture_scale.to_ne_bytes())
            .bytes
    }

    /// 从参数字节解码。长度不是 [`Self::BYTES`] 时返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut reader = FieldReader { bytes };
        Some(Self {
            output_width: reader.u32()?,
            output_height: reader.u32()?,
            mesh_width: reader.u32()?,
            mesh_height: reader.u32()?,
            master_row_begin: reader.u32()?,
            master_row_end: reader.u32()?,
            slave_row_begin: reader.u32()?,
            slave_row_end: reader.u32()?,
            stitch_width: reader.f32()?,
            mesh_contains_intra_frame_stabilization: reader.u32()?,
            cpst_source_height: reader.i32()?,
            ext_alpha_height: reader.i32()?,
            edge_ext_alpha_height: reader.i32()?,
            texture_scale: reader.f32()?,
        })
    }
}

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn decode_parameters<T>(parameters: &[u8], decode: impl FnOnce(&[u8]) -> Option<T>) -> Result<T> {
    decode(parameters).ok_or_else(|| {
        platform_error(
            ErrorCode::InvalidArgument,
            "提交的输入或输出数量与请求声明不一致",
        )
    })
}

/// 这个 kernel 的输出必须是 `BGRA8Unorm`。`PanoRect` 复现的是产品的
/// `rectEisCpuMaskSamplingShader`，它的 MRT 就是这个格式；换一种格式不是"同一个 kernel
/// 的另一种输出"，是另一条数值链。
fn is_bgra8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Bgra
        && descriptor.bits_per_sample == 8
        && descriptor.has_alpha
}

/// 遮罩是 4 通道 8 位，编码方式写在描述符的 transfer 里。
///
/// 四个通道装的是同一个码值（着色器读 `.r`）。**用 4 通道而不是 R8**，是因为 GL ES 核心
/// 没有单通道 sRGB 格式：R8 的话 GLES 只能在着色器里算 EOTF，与硬件的舍入不同。
fn is_mask(descriptor: &ImageDescriptor) -> bool {
    if descriptor.sample != SampleType::Unorm8 || descriptor.bits_per_sample != 8 {
        return false;
    }
    if descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra {
        return false;
    }
    // 编码方式必须**显式**。Unspecified 不能默认成 sRGB——Studio 的 PNG 回退路径就是
    // 非 sRGB 的，猜错了整条过渡带的亮度都会偏。
    descriptor.color.transfer == TransferFunction::SRgb
        || descriptor.color.transfer == TransferFunction::Linear
}

/// NV12：8 位半平面。与 [`is_p010`] 分开列，两者只差样本类型与有效位——合成一条"半平面"
/// 判据会让 10 bit 的面被 8 bit 那条路收下。
fn is_nv12(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 8
}

/// 硬件解码器交出来的那种面：P010（10 bit 4:2:0，两个 plane 交错 `CbCr`）。
///
/// `bits_per_sample` 是 **10**，不是 16：容器宽度由 `sample` 说，这一项说的是**有效
/// 位深**。编码器的 P010 判据也是 10；写成 16 会让这一步声明的格式与解码器宣告的格式不
/// 相等，而计划里那个描述符正是下游唯一能核对的东西。
pub(crate) fn is_p010(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm16
        && descriptor.channels == ChannelOrder::Yuv420SemiPlanar
        && descriptor.bits_per_sample == 10
}

/// 两眼输入必须是 `RGBA16Float`。产品的 ordinary Main10 链在这里采的是 half 原图，不是
/// 8 bit 代理。
fn is_rgba16_float(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Float16
        && descriptor.channels == ChannelOrder::Rgba
        && descriptor.bits_per_sample == 16
}

/// 映射平面上 `rows` 行、每行 `row_bytes` 有效字节的范围（最后一行不必占满跨度）。
///
/// host 映射的平面覆盖 `row_stride × height` 字节；这里只核对所取的行数与行宽落在其中。
fn plane_extent(
    data: *mut u8,
    row_stride: usize,
    plane_height: u32,
    rows: usize,
    row_bytes: usize,
) -> Result<usize> {
    if data.is_null() || rows == 0 || row_stride < row_bytes || (plane_height as usize) < rows {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "映射平面为空或容不下请求的行",
        ));
    }
    row_stride
        .checked_mul(rows - 1)
        .and_then(|value| value.checked_add(row_bytes))
        .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "映射平面的地址计算溢出"))
}

fn require_u16_aligned(data: *mut u8) -> Status {
    if data.align_offset(align_of::<u16>()) != 0 {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "映射平面的首地址未按 16 位对齐",
        ));
    }
    Ok(())
}

/// 第 `index` 个平面上 `rows` 行的只读 16 位视图（以及字节行跨度）。
#[expect(clippy::cast_ptr_alignment, reason = "首地址已在运行时核对按 u16 对齐")]
pub(crate) fn plane_words(
    view: &dyn MappedImageView,
    index: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(&[u16], usize)> {
    let plane = view.plane(index)?;
    let extent = plane_extent(plane.data, plane.row_stride, plane.height, rows, row_bytes)?;
    require_u16_aligned(plane.data)?;
    // SAFETY: 平面在 `view` 存活期间有效，`extent` 字节落在 `row_stride × height` 的映射
    // 内（行数与行宽已核对），首地址按 u16 对齐；返回的切片借用 `view`。
    let words = unsafe {
        core::slice::from_raw_parts(
            plane.data.cast_const().cast::<u16>(),
            extent / size_of::<u16>(),
        )
    };
    Ok((words, plane.row_stride))
}

/// 第 `index` 个平面上 `rows` 行的可写 16 位视图（以及字节行跨度）。
///
/// 调用方对同一个平面只取一次：两个平面是不相交的内存。
#[expect(
    clippy::mut_from_ref,
    reason = "写租约映射的内存不归视图对象所有，可写性来自写租约"
)]
#[expect(clippy::cast_ptr_alignment, reason = "首地址已在运行时核对按 u16 对齐")]
fn plane_words_mut(
    view: &dyn MappedImageView,
    index: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(&mut [u16], usize)> {
    let plane = view.plane(index)?;
    let extent = plane_extent(plane.data, plane.row_stride, plane.height, rows, row_bytes)?;
    require_u16_aligned(plane.data)?;
    // SAFETY: 这是写租约的映射，此刻没有别的读者或写者；`extent` 字节落在映射内、首地址
    // 按 u16 对齐；调用方对每个平面只取一次可写视图，所以不存在别名。
    let words = unsafe {
        core::slice::from_raw_parts_mut(plane.data.cast::<u16>(), extent / size_of::<u16>())
    };
    Ok((words, plane.row_stride))
}

/// 第 `index` 个平面上 `rows` 行的只读字节视图（以及行跨度）。
fn plane_bytes(
    view: &dyn MappedImageView,
    index: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(&[u8], usize)> {
    let plane = view.plane(index)?;
    let extent = plane_extent(plane.data, plane.row_stride, plane.height, rows, row_bytes)?;
    // SAFETY: 平面在 `view` 存活期间有效，`extent` 字节落在映射内；只读，字节视图无对齐要求。
    let bytes = unsafe { core::slice::from_raw_parts(plane.data.cast_const(), extent) };
    Ok((bytes, plane.row_stride))
}

/// 第 `index` 个平面上 `rows` 行的可写字节视图（以及行跨度）。
#[expect(
    clippy::mut_from_ref,
    reason = "写租约映射的内存不归视图对象所有，可写性来自写租约"
)]
fn plane_bytes_mut(
    view: &dyn MappedImageView,
    index: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(&mut [u8], usize)> {
    let plane = view.plane(index)?;
    let extent = plane_extent(plane.data, plane.row_stride, plane.height, rows, row_bytes)?;
    // SAFETY: 同 `plane_words_mut`，字节视图没有对齐要求。
    let bytes = unsafe { core::slice::from_raw_parts_mut(plane.data, extent) };
    Ok((bytes, plane.row_stride))
}

fn as_rgba16_float(view: &dyn MappedImageView) -> Result<Rgba16FloatSpan<'_>> {
    let plane = view.plane(0)?;
    let width = plane.width as usize;
    let height = plane.height as usize;
    // `Rgba16FloatSpan::row_stride` 的单位是**字节**，尽管 data 是 u16。这里一度按元素数
    // 换算过，于是 16 宽的图给出 64 而不是 128，validate() 当场判成"行跨度不足"。
    let (data, row_stride) = plane_words(view, 0, height, width * 8)?;
    let span = Rgba16FloatSpan {
        data,
        width,
        height,
        row_stride,
    };
    span.validate()?;
    Ok(span)
}

/// 把映射出来的一张 4 通道 8 位面拷成紧密排列的单通道码值。
///
/// 这里**必须**逐行拷：映射视图的行跨度未必等于宽度，而 `encoded_red` 是紧密排列的。按
/// 整块拷贝会在有 padding 的面上整幅错位。
fn copy_mask(view: &dyn MappedImageView, srgb_sampling: bool) -> Result<PanoRectSrgbMask> {
    let plane = view.plane(0)?;
    let width = plane.width as usize;
    let height = plane.height as usize;
    let mut mask = PanoRectSrgbMask {
        width,
        height,
        encoded_red: vec![0; width * height],
        srgb_sampling,
    };
    if width == 0 || height == 0 {
        return Ok(mask);
    }
    let extent = plane_extent(
        plane.data,
        plane.row_stride,
        plane.height,
        height,
        width * 4,
    )?;
    // SAFETY: 平面在 `view` 存活期间有效，`extent` 字节落在映射内；只读。
    let bytes = unsafe { core::slice::from_raw_parts(plane.data.cast_const(), extent) };
    for (row, target) in mask.encoded_red.chunks_exact_mut(width).enumerate() {
        let source = &bytes[row * plane.row_stride..row * plane.row_stride + width * 4];
        // 四个通道装的是同一个码值，取第 0 个——着色器读的也是 `.r`。
        for (value, pixel) in target.iter_mut().zip(source.chunks_exact(4)) {
            *value = pixel[0];
        }
    }
    Ok(mask)
}

/// 把映射出来的一块网格缓冲按 [`PanoMeshTexCoord`] 逐元素读出来。
fn read_mesh(
    access: &dyn ResourceAccess,
    buffer: &BufferSurface,
    points: usize,
) -> Result<Vec<PanoMeshTexCoord>> {
    let view = access.map_read_buffer(buffer)?;
    let stride = size_of::<PanoMeshTexCoord>();
    let bytes_needed = points
        .checked_mul(stride)
        .ok_or_else(|| platform_error(ErrorCode::OutOfBounds, "网格缓冲的字节数计算溢出"))?;
    let data = view.data();
    if data.is_null() || usize::try_from(view.byte_size()).is_ok_and(|size| size < bytes_needed) {
        return Err(platform_error(
            ErrorCode::IncompatibleSurface,
            "网格缓冲的元素数与网格尺寸不符",
        ));
    }
    // SAFETY: 缓冲映射在 `view` 存活期间有效，映射字节数不少于 `bytes_needed`；只读。
    let bytes = unsafe { core::slice::from_raw_parts(data.cast_const(), bytes_needed) };
    Ok(bytes
        .chunks_exact(stride)
        .map(|element| {
            let (u, v) = element.split_at(4);
            let word = |part: &[u8]| {
                part.first_chunk::<4>()
                    .map_or(0.0, |w| f32::from_ne_bytes(*w))
            };
            PanoMeshTexCoord {
                u: word(u),
                v: word(v),
            }
        })
        .collect())
}

/// 把渲染结果逐行写进写租约的映射，然后发布。
///
/// 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
fn publish_rows(
    access: &dyn ResourceAccess,
    output: &mut WritableLease,
    descriptor: &ImageDescriptor,
    rows: usize,
    row_bytes: usize,
    fill: impl Fn(usize, &mut [u8]),
) -> Result<ResourceLease> {
    {
        let target = access.map_output(output, descriptor)?;
        let (bytes, row_stride) = plane_bytes_mut(target.as_ref(), 0, rows, row_bytes)?;
        for row in 0..rows {
            fill(
                row,
                &mut bytes[row * row_stride..row * row_stride + row_bytes],
            );
        }
    }
    core::mem::take(output).publish(immediate_completion())
}

fn copy_half_row(source: &[u16], target: &mut [u8]) {
    for (chunk, value) in target.chunks_exact_mut(2).zip(source) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
}

/// 网格参数的公共校验：尺寸非零、行区间非倒序且不越界。
///
/// **逐条比，不合并**：`begin <= end <= height` 写成一条链式比较看着紧凑，但越界与倒序是
/// 两种不同的输入错误，合并之后诊断分不出是哪一种。
fn validate_mesh_rows(mesh_width: u32, mesh_height: u32, rows: [u32; 4]) -> Status {
    if mesh_width == 0 || mesh_height == 0 {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "参数块里的网格尺寸不能为零",
        ));
    }
    let [master_begin, master_end, slave_begin, slave_end] = rows;
    if master_begin > master_end || slave_begin > slave_end {
        return Err(platform_error(ErrorCode::InvalidArgument, "网格行区间倒序"));
    }
    if master_end > mesh_height || slave_end > mesh_height {
        return Err(platform_error(
            ErrorCode::OutOfBounds,
            "网格行区间超出网格高度",
        ));
    }
    Ok(())
}

/// **按元素数比，不按字节数比**：元素跨度与 [`PanoMeshTexCoord`] 对不上时字节数可能仍然
/// "够大"，而那种情况下逐元素读到的是错位的数据，不是越界。
fn validate_mesh_buffers(buffers: &[BufferSurface], points: usize) -> Status {
    for buffer in buffers {
        if buffer.descriptor().element_stride as usize != size_of::<PanoMeshTexCoord>() {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "网格缓冲的元素跨度与 PanoMeshTexCoord 不符",
            ));
        }
        if buffer.descriptor().element_count() != points {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "网格缓冲的元素数与网格尺寸不符",
            ));
        }
    }
    Ok(())
}

fn read_dual_mesh(
    access: &dyn ResourceAccess,
    buffers: &[BufferSurface],
    width: u32,
    height: u32,
    rows: [u32; 4],
) -> Result<EisDualCameraCpuMesh> {
    let points = width as usize * height as usize;
    let [Some(master), Some(slave)] = [buffers.first(), buffers.get(1)] else {
        return Err(platform_error(
            ErrorCode::InvalidArgument,
            "提交的输入或输出数量与请求声明不一致",
        ));
    };
    let [
        master_row_begin,
        master_row_end,
        slave_row_begin,
        slave_row_end,
    ] = rows;
    Ok(EisDualCameraCpuMesh {
        width: width as usize,
        height: height as usize,
        master: read_mesh(access, master, points)?,
        slave: read_mesh(access, slave, points)?,
        master_row_begin: master_row_begin as usize,
        master_row_end: master_row_end as usize,
        slave_row_begin: slave_row_begin as usize,
        slave_row_end: slave_row_end as usize,
    })
}

/// host 域上的配方 kernel 派发。
///
/// 它是**软件替代**：计划编译认 host 域为非加速，所以要求加速的 stage 不会落到这里。这
/// 正是想要的——它是功能基线，不是性能路径。
pub struct StudioHostCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    dispatches: AtomicUsize,
}

impl core::fmt::Debug for StudioHostCompute {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudioHostCompute")
            .field("domain", &self.domain)
            .field("dispatches", &self.dispatches)
            .finish_non_exhaustive()
    }
}

impl StudioHostCompute {
    /// 以资源访问器与本 provider 的资源域构造。
    #[must_use]
    pub fn new(access: Arc<dyn ResourceAccess>, domain: ResourceDomainId) -> Self {
        Self {
            access,
            domain,
            dispatches: AtomicUsize::new(0),
        }
    }

    /// `PanoRect` 与两种柱面 kernel 成功派发的次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.dispatches.load(Ordering::Relaxed)
    }

    fn submit_global_rotation(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, GlobalRotationKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "全局旋转的参数尺寸与输出描述不一致",
            ));
        }
        let (Some(image), Some(output)) = (images.first(), outputs.first_mut()) else {
            return Err(count_mismatch());
        };
        if !is_rgba16_float(image.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "全局旋转的输入必须是 RGBA16Float",
            ));
        }
        let view = self.access.map_read(image)?;
        let source = as_rgba16_float(view.as_ref())?;
        let rotation = GlobalRotation3 {
            values: params.row_major,
        };
        let width = params.output_width as usize;
        let rendered = render_global_rotation_rgba16_float(
            &source,
            &rotation,
            width,
            params.output_height as usize,
        )?;
        let row_values = width * 4;
        let lease = publish_rows(
            self.access.as_ref(),
            output,
            &request.output,
            params.output_height as usize,
            row_values * size_of::<u16>(),
            |row, target| {
                let start = row * row_values;
                copy_half_row(&rendered.half_bits[start..start + row_values], target);
            },
        )?;
        Ok(vec![lease])
    }

    fn check_encode_input(
        image: &ImageSurface,
        params: P010DecodeKernelParameters,
        request: &ComputeRequest,
        label: &str,
    ) -> Status {
        if params.width != request.output.width || params.height != request.output.height {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("{label} 编码转换的参数尺寸与输出描述不一致"),
            ));
        }
        // Cb/Cr 每 2×2 一对，所以宽高必须都是偶数。奇数不会报错，只会让最后一行或一列
        // 的色度取到越界的那一对。
        if params.width % 2 != 0 || params.height % 2 != 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                format!("{label} 的宽高必须都是偶数"),
            ));
        }
        let source = image.descriptor();
        if !is_rgba16_float(source) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                format!("{label} 编码转换的输入必须是 RGBA16Float"),
            ));
        }
        if source.width != params.width || source.height != params.height {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                format!("{label} 编码转换的输入尺寸与参数不一致"),
            ));
        }
        Ok(())
    }

    fn submit_p010_encode(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, P010EncodeKernelParameters::from_bytes)?;
        let (Some(image), Some(output)) = (images.first(), outputs.first_mut()) else {
            return Err(count_mismatch());
        };
        Self::check_encode_input(image, params, request, "P010")?;
        let width = params.width as usize;
        let height = params.height as usize;
        let view = self.access.map_read(image)?;
        let (input_data, input_stride) = plane_words(view.as_ref(), 0, height, width * 8)?;
        {
            let target = self.access.map_output(output, &request.output)?;
            let (luma, luma_stride) = plane_words_mut(target.as_ref(), 0, height, width * 2)?;
            let (chroma, chroma_stride) =
                plane_words_mut(target.as_ref(), 1, height / 2, width * 2)?;
            let input = ConstRgba16FloatImage {
                data: input_data,
                width: params.width,
                height: params.height,
                row_stride_bytes: input_stride,
            };
            let mut converted = P010Image {
                width: params.width,
                height: params.height,
                luma: PlaneView {
                    data: luma,
                    row_stride_bytes: luma_stride,
                },
                chroma: PlaneView {
                    data: chroma,
                    row_stride_bytes: chroma_stride,
                },
            };
            let ycbcr = ycbcr_parameters(request.output.color, 10);
            convert_rgba16_float_to_p010_with_parameters(&input, &mut converted, &ycbcr)?;
            // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
        }
        Ok(vec![
            core::mem::take(output).publish(immediate_completion())?,
        ])
    }

    fn submit_nv12_encode(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, Nv12EncodeKernelParameters::from_bytes)?;
        let (Some(image), Some(output)) = (images.first(), outputs.first_mut()) else {
            return Err(count_mismatch());
        };
        Self::check_encode_input(image, params, request, "NV12")?;
        let width = params.width as usize;
        let height = params.height as usize;
        let view = self.access.map_read(image)?;
        let (input_data, input_stride) = plane_words(view.as_ref(), 0, height, width * 8)?;
        {
            let target = self.access.map_output(output, &request.output)?;
            let (luma, luma_row_stride) = plane_bytes_mut(target.as_ref(), 0, height, width)?;
            let (chroma, chroma_row_stride) =
                plane_bytes_mut(target.as_ref(), 1, height / 2, width)?;
            let input = ConstRgba16FloatImage {
                data: input_data,
                width: params.width,
                height: params.height,
                row_stride_bytes: input_stride,
            };
            let mut converted = Nv12Image {
                luma,
                chroma,
                width: params.width,
                height: params.height,
                luma_row_stride,
                chroma_row_stride,
            };
            convert_rgba16_float_to_nv12_with_color(&input, &mut converted, request.output.color)?;
            // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
        }
        Ok(vec![
            core::mem::take(output).publish(immediate_completion())?,
        ])
    }

    fn submit_p010_decode(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, P010DecodeKernelParameters::from_bytes)?;
        if params.width != request.output.width || params.height != request.output.height {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "P010 转换的参数尺寸与输出描述不一致",
            ));
        }
        let width = params.width as usize;
        let height = params.height as usize;
        // **两眼的顺序原样保留**：images[0] 出 outputs[0]。这一步不换位——换位的那一处是
        // Cylinder（它的契约是 slave 在前），而在这里换会让下游的两次换位抵消掉，画面看起来
        // 对，只是两眼各带了另一只的颜色转换舍入。
        for (eye, (image, output)) in images.iter().zip(outputs.iter()).enumerate() {
            let descriptor = image.descriptor();
            let nv12_input = is_nv12(descriptor);
            if !is_p010(descriptor) && !nv12_input {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "半平面 YUV 转换的输入必须是 P010 或 NV12",
                )
                .with("eye", eye));
            }
            if descriptor.width != params.width || descriptor.height != params.height {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "半平面 YUV 输入的尺寸与参数不一致",
                )
                .with("eye", eye));
            }
            let view = self.access.map_read(image)?;
            let target = self.access.map_output(output, &request.output)?;
            let (data, row_stride_bytes) = plane_words_mut(target.as_ref(), 0, height, width * 8)?;
            let mut converted = Rgba16FloatImage {
                data,
                width: params.width,
                height: params.height,
                row_stride_bytes,
            };
            let ycbcr = ycbcr_parameters(descriptor.color, 10);
            if nv12_input {
                let (luma_bytes, luma_stride) = plane_bytes(view.as_ref(), 0, height, width)?;
                let (chroma_bytes, chroma_stride) =
                    plane_bytes(view.as_ref(), 1, height / 2, width)?;
                let full_range = descriptor.color.range == ColorRange::Full;
                let promote = |b: u8| -> u16 {
                    if full_range {
                        (u16::from(b) << 8) | u16::from(b)
                    } else {
                        u16::from(b) << 8
                    }
                };
                let mut luma_u16 = vec![0_u16; width * height];
                for row in 0..height {
                    let src = &luma_bytes[row * luma_stride..row * luma_stride + width];
                    let dst = &mut luma_u16[row * width..(row + 1) * width];
                    for (out_px, &in_px) in dst.iter_mut().zip(src) {
                        *out_px = promote(in_px);
                    }
                }
                let chroma_rows = height / 2;
                let mut chroma_u16 = vec![0_u16; width * chroma_rows];
                for row in 0..chroma_rows {
                    let src = &chroma_bytes[row * chroma_stride..row * chroma_stride + width];
                    let dst = &mut chroma_u16[row * width..(row + 1) * width];
                    for (out_px, &in_px) in dst.iter_mut().zip(src) {
                        *out_px = promote(in_px);
                    }
                }
                let input = ConstP010Image {
                    width: params.width,
                    height: params.height,
                    luma: ConstPlaneView {
                        data: &luma_u16,
                        row_stride_bytes: width * 2,
                    },
                    chroma: ConstPlaneView {
                        data: &chroma_u16,
                        row_stride_bytes: width * 2,
                    },
                };
                convert_p010_to_rgba16_float_with_parameters(&input, &mut converted, &ycbcr)?;
            } else {
                let (luma, luma_stride) = plane_words(view.as_ref(), 0, height, width * 2)?;
                let (chroma, chroma_stride) =
                    plane_words(view.as_ref(), 1, height / 2, width * 2)?;
                let input = ConstP010Image {
                    width: params.width,
                    height: params.height,
                    luma: ConstPlaneView {
                        data: luma,
                        row_stride_bytes: luma_stride,
                    },
                    chroma: ConstPlaneView {
                        data: chroma,
                        row_stride_bytes: chroma_stride,
                    },
                };
                convert_p010_to_rgba16_float_with_parameters(&input, &mut converted, &ycbcr)?;
            }
        }
        // host 上算完就是算完了：**已完成**的信号，与这个适配里另外几个 kernel 一致。给
        // 一个永不就绪的 Completion 会让下游一直等一个永远不会到的信号。
        let mut published = Vec::with_capacity(outputs.len());
        for output in outputs.iter_mut() {
            published.push(core::mem::take(output).publish(immediate_completion())?);
        }
        Ok(published)
    }

    fn submit_pano_rect(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, PanoRectKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        // 行区间的两种错法要分开报：倒序与越界是不同的输入错误。
        let rows = [
            params.master_row_begin,
            params.master_row_end,
            params.slave_row_begin,
            params.slave_row_end,
        ];
        validate_mesh_rows(params.mesh_width, params.mesh_height, rows)?;

        let [
            Some(master_image),
            Some(slave_image),
            Some(master_mask),
            Some(slave_mask),
        ] = [images.first(), images.get(1), images.get(2), images.get(3)]
        else {
            return Err(count_mismatch());
        };
        if !is_rgba16_float(master_image.descriptor()) || !is_rgba16_float(slave_image.descriptor())
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect 的两眼输入必须是 RGBA16Float",
            ));
        }
        if !is_mask(master_mask.descriptor()) || !is_mask(slave_mask.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect 的两张遮罩必须是 4 通道 8 位，且显式标明 sRGB 或线性编码",
            ));
        }
        let mesh_points = params.mesh_width as usize * params.mesh_height as usize;
        validate_mesh_buffers(buffers, mesh_points)?;

        let master_view = self.access.map_read(master_image)?;
        let slave_view = self.access.map_read(slave_image)?;
        let master_mask_view = self.access.map_read(master_mask)?;
        let slave_mask_view = self.access.map_read(slave_mask)?;
        let mesh = read_dual_mesh(
            self.access.as_ref(),
            buffers,
            params.mesh_width,
            params.mesh_height,
            rows,
        )?;
        let master = as_rgba16_float(master_view.as_ref())?;
        let slave = as_rgba16_float(slave_view.as_ref())?;
        let masks = PanoRectMaskPair {
            camera_0_master: copy_mask(
                master_mask_view.as_ref(),
                master_mask.descriptor().color.transfer == TransferFunction::SRgb,
            )?,
            camera_1_slave: copy_mask(
                slave_mask_view.as_ref(),
                slave_mask.descriptor().color.transfer == TransferFunction::SRgb,
            )?,
        };

        // **按全幅的坐标渲染那一条带。** 见 `PanoRectKernelParameters::panorama_height`：
        // 把输出面的高度当全幅会把整个球压进这几百行。
        let panorama_height = if params.panorama_height != 0 {
            params.panorama_height
        } else {
            params.output_height
        };
        if u64::from(params.first_row) + u64::from(params.output_height)
            > u64::from(panorama_height)
        {
            return Err(
                platform_error(ErrorCode::InvalidArgument, "PanoRect 的带子越出全幅光栅")
                    .with("firstRow", params.first_row)
                    .with("rows", params.output_height)
                    .with("panoramaHeight", panorama_height),
            );
        }
        let rendered: PanoRectBgra8Pair = render_pano_rect_cpu_mesh_bgra8_rows(
            &mesh,
            &masks,
            params.output_width as usize,
            panorama_height as usize,
            params.first_row as usize,
            params.output_height as usize,
            &master,
            &slave,
        )?;

        // **顺序在这里显式写出来。** outputs 按 camera 序号：[0]=master/lower、
        // [1]=slave/upper；而 `PanoRectBgra8Pair` 的字段顺序是 upper 在前。两处不一致是
        // 有意的，靠"看起来一一对应"写就会把两眼互换而不报任何错。
        let ordered = [
            &rendered.lower, // camera 0 / master
            &rendered.upper, // camera 1 / slave
        ];
        let row_bytes = params.output_width as usize
            * bytes_per_pixel(request.output.sample, request.output.channels);
        let mut published = Vec::with_capacity(outputs.len());
        for (output, image) in outputs.iter_mut().zip(ordered) {
            let lease = publish_rows(
                self.access.as_ref(),
                output,
                &request.output,
                params.output_height as usize,
                row_bytes,
                |row, target| {
                    let start = row * image.row_stride;
                    target.copy_from_slice(&image.pixels[start..start + row_bytes]);
                },
            )?;
            published.push(lease);
        }

        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }

    /// 两种柱面共用的输入：两眼原图与 AI seam 的格式核对。
    ///
    /// 纹理顺序：colorTexture0 = slave/Camera01（顶），colorTexture1 = master/Camera00
    /// （底），第三张是 AI 拼好的 seam。颠倒了不会报错，只会上下翻。
    fn check_cylinder_images(images: &[ImageSurface], seam_message: &str) -> Status {
        let [Some(slave), Some(master), Some(seam)] =
            [images.first(), images.get(1), images.get(2)]
        else {
            return Err(count_mismatch());
        };
        if !is_rgba16_float(slave.descriptor()) || !is_rgba16_float(master.descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Cylinder 的两眼原图必须是 RGBA16Float",
            ));
        }
        // 下游也会拒绝非 BGRA 的 seam，但它收的是 `View`——`sample` 与 `bits_per_sample`
        // 在转换时就丢了，只剩 ChannelOrder。所以一张 unorm16/bgra 的 seam 下游看不出问题，
        // 会被按 8 位采样，读到错位的像素而不是错误。**那种输入只有这里拦得住**，这条不是
        // 重复校验。
        if !is_bgra8(seam.descriptor()) {
            return Err(platform_error(ErrorCode::IncompatibleSurface, seam_message));
        }
        Ok(())
    }

    fn publish_cylinder(
        &self,
        request: &ComputeRequest,
        output: &mut WritableLease,
        rendered: &pano_contracts::Rgba16FloatBuffer,
        width: u32,
        height: u32,
    ) -> Result<ResourceLease> {
        let row_values = width as usize * 4;
        let stride_values = rendered.row_stride / size_of::<u16>();
        publish_rows(
            self.access.as_ref(),
            output,
            &request.output,
            height as usize,
            row_values * size_of::<u16>(),
            |row, target| {
                let start = row * stride_values;
                copy_half_row(&rendered.half_bits[start..start + row_values], target);
            },
        )
    }

    fn submit_cylinder(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, CylinderKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        let rows = [
            params.master_row_begin,
            params.master_row_end,
            params.slave_row_begin,
            params.slave_row_end,
        ];
        validate_mesh_rows(params.mesh_width, params.mesh_height, rows)?;
        Self::check_cylinder_images(
            images,
            "Cylinder 的 seam 输入必须是 BGRA8（AI 输出的原格式，不要人工升位）",
        )?;
        let mesh_points = params.mesh_width as usize * params.mesh_height as usize;
        validate_mesh_buffers(buffers, mesh_points)?;
        let [Some(slave_image), Some(master_image), Some(seam_image)] =
            [images.first(), images.get(1), images.get(2)]
        else {
            return Err(count_mismatch());
        };
        let Some(output) = outputs.first_mut() else {
            return Err(count_mismatch());
        };

        let slave_view = self.access.map_read(slave_image)?;
        let master_view = self.access.map_read(master_image)?;
        let seam_view = self.access.map_read(seam_image)?;
        let mesh = read_dual_mesh(
            self.access.as_ref(),
            buffers,
            params.mesh_width,
            params.mesh_height,
            rows,
        )?;
        let slave_color = as_rgba16_float(slave_view.as_ref())?;
        let master_color = as_rgba16_float(master_view.as_ref())?;
        let seam: ImageSpan<'_> = view_as_span(seam_view.as_ref(), seam_image.descriptor())?;

        let mut options = EisCpuCylinderOptions {
            stitch_width: params.stitch_width,
            mesh_contains_intra_frame_stabilization: params.mesh_contains_intra_frame_stabilization
                != 0,
            ..EisCpuCylinderOptions::default()
        };
        options.effect_control.texture_height = params.effect_texture_height;

        let rendered = render_eis_cpu_cylinder_rgba16_float(
            &mesh,
            &slave_color,
            &master_color,
            &seam,
            params.output_width as usize,
            params.output_height as usize,
            &options,
        )?;
        let lease = self.publish_cylinder(
            request,
            output,
            &rendered,
            params.output_width,
            params.output_height,
        )?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![lease])
    }

    #[expect(clippy::too_many_lines, reason = "逐步对照 C++ 的单个 kernel 适配")]
    fn submit_cylinder_cpst(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, CylinderCpstKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        let rows = [
            params.master_row_begin,
            params.master_row_end,
            params.slave_row_begin,
            params.slave_row_end,
        ];
        validate_mesh_rows(params.mesh_width, params.mesh_height, rows)?;
        // **host 这条链没有纹理缩放。** 接一个不是 1 的值就得发明一个产品没有的行为；如实
        // 拒绝比那诚实。Metal 那边它是着色器的一个参数。
        #[expect(clippy::float_cmp, reason = "与 C++ 的精确比较一致：只接受恰好为 1")]
        if params.texture_scale != 1.0 {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "host 的柱面实现只接 textureScale == 1",
            ));
        }
        // C++ 把 int32 的源图高度隐式转换成 size_t：负值按模变成极大值，这里逐字照搬。
        #[expect(clippy::cast_sign_loss, reason = "对应 C++ int32 → size_t 的隐式转换")]
        let cpst_source_height = params.cpst_source_height as usize;
        validate_cpst_alpha_heights(
            params.ext_alpha_height,
            params.edge_ext_alpha_height,
            cpst_source_height,
        )?;
        Self::check_cylinder_images(images, "Cylinder 的 seam 输入必须是 BGRA8")?;

        // 七张补偿表：一行高的 float32。四通道的三个分量装 Y/Cr/Cb，两通道的装
        // master/slave 两路——与 Metal 那边的纹理布局是同一套，因为那边它们本来就是这七张
        // 纹理。哪一张几个通道由 `compensation_tables` 说，不在这里再写一份。
        let table_image = |slot: CompensationTableSlot| {
            images
                .get(cylinder_cpst_image_index(slot) as usize)
                .ok_or_else(count_mismatch)
        };
        for slot in CompensationTableSlot::ALL {
            let descriptor = table_image(slot)?.descriptor();
            if descriptor.height != 1
                || descriptor.width == 0
                || descriptor.sample != SampleType::Float32
                || descriptor.bits_per_sample != 32
            {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "逐列补偿表必须是一行高的 float32",
                )
                .with("table", compensation_table_name(slot)));
            }
            let expected = if compensation_table_channels(slot) == 4 {
                ChannelOrder::Rgba
            } else {
                ChannelOrder::Rg
            };
            if descriptor.channels != expected {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "逐列补偿表的通道数与它承载的分量数不符",
                )
                .with("table", compensation_table_name(slot)));
            }
        }

        let mesh_points = params.mesh_width as usize * params.mesh_height as usize;
        validate_mesh_buffers(buffers, mesh_points)?;
        let [Some(slave_image), Some(master_image), Some(seam_image)] =
            [images.first(), images.get(1), images.get(2)]
        else {
            return Err(count_mismatch());
        };
        let Some(output) = outputs.first_mut() else {
            return Err(count_mismatch());
        };

        let slave_view = self.access.map_read(slave_image)?;
        let master_view = self.access.map_read(master_image)?;
        let seam_view = self.access.map_read(seam_image)?;
        let slave_color = as_rgba16_float(slave_view.as_ref())?;
        let master_color = as_rgba16_float(master_view.as_ref())?;
        let seam: ImageSpan<'_> = view_as_span(seam_view.as_ref(), seam_image.descriptor())?;

        // 七张表拆回二十行。**顺序写出来**：装错一个分量不会报错，只会让补偿在某一路或
        // 某一个通道上失效。
        let mut tables: Vec<Box<dyn MappedImageView>> =
            Vec::with_capacity(COMPENSATION_TABLE_COUNT);
        for slot in CompensationTableSlot::ALL {
            tables.push(self.access.map_read(table_image(slot)?)?);
        }
        let row = |slot: CompensationTableSlot, channel: usize| -> Result<Vec<f32>> {
            let channels = compensation_table_channels(slot) as usize;
            let width = table_image(slot)?.descriptor().width as usize;
            let view = tables.get(slot as usize).ok_or_else(count_mismatch)?;
            let plane = view.plane(0)?;
            let row_bytes = width * channels * size_of::<f32>();
            let extent = plane_extent(plane.data, plane.row_stride, plane.height, 1, row_bytes)?;
            // SAFETY: 表的映射在 `tables` 存活期间有效，首行 `row_bytes` 字节落在映射内；
            // 只读。
            let bytes = unsafe { core::slice::from_raw_parts(plane.data.cast_const(), extent) };
            Ok(bytes
                .chunks_exact(channels * size_of::<f32>())
                .map(|pixel| {
                    let at = channel * size_of::<f32>();
                    pixel
                        .get(at..at + size_of::<f32>())
                        .and_then(|word| word.first_chunk::<4>())
                        .map_or(0.0, |word| f32::from_ne_bytes(*word))
                })
                .collect())
        };

        // **边缘高度为零时那三张表是占位，不是数据。**
        //
        // 产品这条路上没有边缘表：参考实现的 getter 省略全部 edge key（Studio 的那处
        // 32 位截断是理由），所以 `edge_ext_alpha_height` 恒为 0。可是 stage 的图像输入数
        // 是固定的十张，那三张必须有面，于是 `pack_compensation_tables` 给出 1 宽的占位。
        // 把占位当数据拆出来会让 payload 的 `validate()` 拒绝（"edge 高度为零但 edge 数据
        // 非空"），而那条拒绝是对的——是这里不该拆。
        //
        // 占位本身也要核对：真的边缘表配上 0 高度说明调用方少写了一个参数，静静忽略它会让
        // 边缘补偿整段失效而不报错。
        let edge_slots = [
            CompensationTableSlot::EdgeFactor00,
            CompensationTableSlot::EdgeFactor01,
            CompensationTableSlot::EdgeAlpha,
        ];
        let edge_placeholders = params.edge_ext_alpha_height == 0;
        if edge_placeholders {
            for slot in edge_slots {
                let width = table_image(slot)?.descriptor().width;
                if width != 1 {
                    return Err(platform_error(
                        ErrorCode::InvalidArgument,
                        "边缘 alpha 高度为零，但边缘表不是 1 宽的占位",
                    )
                    .with("table", compensation_table_name(slot))
                    .with("width", width));
                }
            }
        }
        let mut cpst = AiSepCpstPayload {
            factor_width: table_image(CompensationTableSlot::Factor00)?
                .descriptor()
                .width as usize,
            ext_alpha_h: params.ext_alpha_height,
            edge_ext_alpha_h: params.edge_ext_alpha_height,
            ..AiSepCpstPayload::default()
        };
        // 表号与通道数都从枚举取：数字写在这里就会变成第二份说法，而两份说法分叉时画面
        // 只是某一路补偿失效。
        {
            use CompensationTableSlot::{
                Alpha, EdgeAlpha, EdgeFactor00, EdgeFactor01, Factor00, Factor01, MeanGray,
            };
            let slots: [(&mut Vec<f32>, CompensationTableSlot, usize); 18] = [
                (&mut cpst.y00, Factor00, 0),
                (&mut cpst.cr00, Factor00, 1),
                (&mut cpst.cb00, Factor00, 2),
                (&mut cpst.y01, Factor01, 0),
                (&mut cpst.cr01, Factor01, 1),
                (&mut cpst.cb01, Factor01, 2),
                (&mut cpst.alpha00, Alpha, 0),
                (&mut cpst.alpha01, Alpha, 1),
                (&mut cpst.mean_gray00, MeanGray, 0),
                (&mut cpst.mean_gray01, MeanGray, 1),
                (&mut cpst.edge_y_00, EdgeFactor00, 0),
                (&mut cpst.edge_cr_00, EdgeFactor00, 1),
                (&mut cpst.edge_cb_00, EdgeFactor00, 2),
                (&mut cpst.edge_y_01, EdgeFactor01, 0),
                (&mut cpst.edge_cr_01, EdgeFactor01, 1),
                (&mut cpst.edge_cb_01, EdgeFactor01, 2),
                (&mut cpst.edge_alpha_00, EdgeAlpha, 0),
                (&mut cpst.edge_alpha_01, EdgeAlpha, 1),
            ];
            for (target, slot, channel) in slots {
                if edge_placeholders && edge_slots.contains(&slot) {
                    continue;
                }
                *target = row(slot, channel)?;
            }
        }
        cpst.valid = true;
        cpst.validate()?;

        let mesh = read_dual_mesh(
            self.access.as_ref(),
            buffers,
            params.mesh_width,
            params.mesh_height,
            rows,
        )?;
        let mut options = EisCpuCylinderOptions {
            stitch_width: params.stitch_width,
            mesh_contains_intra_frame_stabilization: params.mesh_contains_intra_frame_stabilization
                != 0,
            ..EisCpuCylinderOptions::default()
        };
        // host 那条链里 CPST 的 alpha 比例是相对 `effect_control.texture_height` 算的，而
        // 那正是参数块里的 `cpst_source_height`——不是输入面的高度。
        options.effect_control.texture_height = params.cpst_source_height;

        let rendered = render_eis_cpu_cylinder_rgba16_float_cpst(
            &mesh,
            &slave_color,
            &master_color,
            &seam,
            params.output_width as usize,
            params.output_height as usize,
            &cpst,
            &options,
        )?;
        let lease = self.publish_cylinder(
            request,
            output,
            &rendered,
            params.output_width,
            params.output_height,
        )?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![lease])
    }

    fn submit_direct_reframe_rgba16f(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode_parameters(parameters, DirectReframeKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
            || params.mesh_width < 2
            || params.mesh_height < 2
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "DirectReframe 参数尺寸与输出描述不一致",
            ));
        }
        let (Some(slave_img), Some(master_img), Some(seam_img)) =
            (images.first(), images.get(1), images.get(2))
        else {
            return Err(count_mismatch());
        };
        let [master_buf, slave_buf] = buffers else {
            return Err(count_mismatch());
        };
        let [output] = outputs else {
            return Err(count_mismatch());
        };
        let mesh_points = params.mesh_width as usize * params.mesh_height as usize;
        validate_mesh_buffers(buffers, mesh_points)?;
        let master_mesh = read_mesh(self.access.as_ref(), master_buf, mesh_points)?;
        let slave_mesh = read_mesh(self.access.as_ref(), slave_buf, mesh_points)?;

        let slave_view = if slave_img.valid() {
            if !is_rgba16_float(slave_img.descriptor()) {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "host DirectReframe 副目输入必须是 RGBA16Float",
                ));
            }
            Some(self.access.map_read(slave_img)?)
        } else {
            None
        };
        let master_view = if master_img.valid() {
            if !is_rgba16_float(master_img.descriptor()) {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "host DirectReframe 主目输入必须是 RGBA16Float",
                ));
            }
            Some(self.access.map_read(master_img)?)
        } else {
            None
        };
        let seam_view = if seam_img.valid() {
            if !is_bgra8(seam_img.descriptor()) {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "host DirectReframe 接缝输入必须是 BGRA8",
                ));
            }
            Some(self.access.map_read(seam_img)?)
        } else {
            None
        };

        let slave_span = match &slave_view {
            Some(view) => Some(as_rgba16_float(view.as_ref())?),
            None => None,
        };
        let master_span = match &master_view {
            Some(view) => Some(as_rgba16_float(view.as_ref())?),
            None => None,
        };
        let seam_slice = if let Some(view) = &seam_view {
            let plane = view.plane(0)?;
            let w = plane.width as usize;
            let h = plane.height as usize;
            let extent = plane_extent(plane.data, plane.row_stride, plane.height, h, w * 4)?;
            // SAFETY: 映射在 `seam_view` 存活期间有效，字节范围已由 `plane_extent` 校验。
            let bytes = unsafe { core::slice::from_raw_parts(plane.data.cast_const(), extent) };
            Some((bytes, w, h, plane.row_stride))
        } else {
            None
        };

        let rendered = render_direct_reframe_rgba16f_host(
            slave_span.as_ref(),
            master_span.as_ref(),
            seam_slice,
            &master_mesh,
            &slave_mesh,
            &params,
        )?;
        let lease = self.publish_cylinder(
            request,
            output,
            &rendered,
            params.output_width,
            params.output_height,
        )?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![lease])
    }
}

fn count_mismatch() -> Error {
    platform_error(
        ErrorCode::InvalidArgument,
        "提交的输入或输出数量与请求声明不一致",
    )
}

impl ComputeProviding for StudioHostCompute {
    /// 认七个 kernel：`studio.p010_decode`、`studio.global_rotation`、
    /// `studio.p010_encode`、`studio.nv12_encode`、`studio.pano_rect`、
    /// `studio.cylinder` 与 `studio.cylinder_cpst`。
    fn supports(&self, request: &ComputeRequest) -> bool {
        if !request.output.valid() {
            return false;
        }
        let shape = |images: usize, buffers: usize, outputs: u32, bytes: usize| {
            request.image_input_count == images
                && request.buffer_input_count == buffers
                && request.output_count == outputs
                && request.parameter_bytes == bytes
        };
        // 不认识的名字如实拒绝。**不要**去匹配前缀或忽略大小写：kernel 名是契约，宽松
        // 匹配会让一个拼错的名字悄悄落到别的实现上。
        match request.kernel.as_str() {
            // 两只眼进、两只眼出。**一次两只**：见 `P010_DECODE_KERNEL` 的说明。
            P010_DECODE_KERNEL => {
                shape(2, 0, 2, P010DecodeKernelParameters::BYTES)
                    && is_rgba16_float(&request.output)
            }
            // 一张全景进、一张全景出。没有缓冲输入。
            GLOBAL_ROTATION_KERNEL => {
                shape(1, 0, 1, GlobalRotationKernelParameters::BYTES)
                    && is_rgba16_float(&request.output)
            }
            // 一张全景进、一张 P010 出。
            P010_ENCODE_KERNEL => {
                shape(1, 0, 1, P010EncodeKernelParameters::BYTES) && is_p010(&request.output)
            }
            // 一张全景进、一张 NV12 出。与 P010 那一条逐条相同，只有输出格式不同。
            NV12_ENCODE_KERNEL => {
                shape(1, 0, 1, Nv12EncodeKernelParameters::BYTES) && is_nv12(&request.output)
            }
            // 四张图（两眼 + 两张遮罩）、两块网格缓冲、两张 MRT。要一张输出的请求如实拒绝：
            // 产品的 PanoRect 就是双 MRT，只收一张的调用方要么会丢一眼，要么会把光栅跑两遍。
            PANO_RECT_KERNEL => {
                shape(4, 2, 2, PanoRectKernelParameters::BYTES) && is_bgra8(&request.output)
            }
            // 三张图：slave 原图、master 原图、AI 拼好的 seam。两块缓冲：网格的
            // master / slave texcoord 表。
            CYLINDER_KERNEL => {
                shape(3, 2, 1, CylinderKernelParameters::BYTES) && is_rgba16_float(&request.output)
            }
            // 上面三张，**加上七张逐列补偿表**。七张而不是把它们合成一张：它们的宽度不同
            // （因子表、alpha 表、边缘表各有自己的宽度），而 Metal 那边它们本来就是七张一行
            // 高的浮点纹理。
            CYLINDER_CPST_KERNEL => {
                shape(10, 2, 1, CylinderCpstKernelParameters::BYTES)
                    && is_rgba16_float(&request.output)
            }
            DIRECT_REFRAME_RGBA16F_KERNEL => {
                (shape(3, 2, 1, DirectReframeKernelParameters::BYTES)
                    || shape(10, 2, 1, DirectReframeKernelParameters::BYTES))
                    && is_rgba16_float(&request.output)
            }
            _ => false,
        }
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                format!("host 配方 kernel 不支持这次请求：{}", request.kernel),
            ));
        }
        // 数量由 provider 自己核对，不相信调用方——契约明写了这一条，而且明写了对不上时
        // 不要按较短的那个截断。
        if images.len() != request.image_input_count
            || buffers.len() != request.buffer_input_count
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(count_mismatch());
        }
        for output in outputs.iter() {
            if !output.valid() {
                return Err(platform_error(ErrorCode::InvalidArgument, "输出写租约无效"));
            }
            if output.descriptor().domain != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输出不在本 provider 的资源域上",
                ));
            }
        }
        // 所有输入必须与本 provider 同域。跨域要先由 `ResourceInterop` 协商出一条边并插入
        // 显式的 Transfer 节点——在这里"顺手读一下"就等于绕过预算与诊断。
        let allow_optional_images = request.kernel == DIRECT_REFRAME_RGBA16F_KERNEL;
        for image in images {
            if !image.valid() {
                if allow_optional_images {
                    continue;
                }
                return Err(platform_error(ErrorCode::InvalidArgument, "输入图像面无效"));
            }
            if image.domain() != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入图像不在本 provider 的资源域上",
                ));
            }
        }
        for buffer in buffers {
            if !buffer.valid() || buffer.domain() != self.domain {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入缓冲无效或不在本 provider 的资源域上",
                ));
            }
        }

        match request.kernel.as_str() {
            P010_DECODE_KERNEL => self.submit_p010_decode(request, images, parameters, outputs),
            P010_ENCODE_KERNEL => self.submit_p010_encode(request, images, parameters, outputs),
            NV12_ENCODE_KERNEL => self.submit_nv12_encode(request, images, parameters, outputs),
            GLOBAL_ROTATION_KERNEL => {
                self.submit_global_rotation(request, images, parameters, outputs)
            }
            CYLINDER_KERNEL => self.submit_cylinder(request, images, buffers, parameters, outputs),
            CYLINDER_CPST_KERNEL => {
                self.submit_cylinder_cpst(request, images, buffers, parameters, outputs)
            }
            DIRECT_REFRAME_RGBA16F_KERNEL => {
                self.submit_direct_reframe_rgba16f(request, images, buffers, parameters, outputs)
            }
            _ => self.submit_pano_rect(request, images, buffers, parameters, outputs),
        }
    }
}
