// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景矩形投影：遮罩、网格光栅化与渲染。
//!
//! 光栅化把 EIS 生成的稀疏网格展开成逐像素的采样表；渲染按这张表把两路鱼眼采样到
//! 全景坐标。8 bit 与 16 bit 两条渲染路径**不是同一条**：8 bit 代理只负责产生几何，
//! Main10 主链必须用 16 bit 路径直接采样原始像素，不能把 8 bit 结果升位冒充高位深
//! 输出。
//!
//! 遮罩文件的解析在这里；**从哪个目录找这些文件**属于组合层——那需要知道安装布局与
//! 版本锁定的资源包，配方不该知道。
//!
//! 逐位复刻，按机械变换搬运。C++ 显式的 `fma` 写成 `mul_add`；内部沿用与光流相同的
//! `View` / `Image` 表示，边界上转换一次。
//!
//! 遮罩 gzip 在 C++ 中由 zlib 解压；这里用模块内的 [`gzip`] 按 `gzread` 的语义解码。

mod gzip;

use std::cmp::Ordering;
use std::sync::OnceLock;

use pano_contracts::ChannelOrder;
use pano_core::half::decode_binary16;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::image_view::{ImageBuffer, ImageSpan};
use pano_provider_host::image16::{
    Rgba16Buffer, Rgba16FloatBuffer, Rgba16FloatSpan, Rgba16Span, Rgba16WarpedPair,
    encode_binary16_toward_zero, round_to_binary16, round_to_binary16_toward_zero,
};
use pano_provider_host::parallel_for::{SharedMut, parallel_for_each_row_mut, parallel_for_rows};

use crate::multiband_internal::to_image_buffer;
use crate::optical_flow_image::{Image, View, logical_channel_index};
use crate::pano_mesh::{EisDualCameraCpuMesh, PanoMeshTexCoord, build_pano_rect_cpu_grid};

fn invalid_argument(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// AI Sep 路径导出的逐列补偿因子。
///
/// 柱面渲染按它逐列调整颜色；结构由上游的补偿求解产生，这里只消费。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiSepCpstPayload {
    /// 因子纹理的宽度。
    pub factor_width: usize,
    /// 普通 alpha 的高度（像素）。
    pub ext_alpha_h: i32,
    /// edge alpha 的高度（像素）。
    pub edge_ext_alpha_h: i32,
    /// factor00 的 Y。
    pub y00: Vec<f32>,
    /// factor00 的 Cr。
    pub cr00: Vec<f32>,
    /// factor00 的 Cb。
    pub cb00: Vec<f32>,
    /// factor01 的 Y。
    pub y01: Vec<f32>,
    /// factor01 的 Cr。
    pub cr01: Vec<f32>,
    /// factor01 的 Cb。
    pub cb01: Vec<f32>,
    /// alpha 纹理的 R 通道。
    pub alpha00: Vec<f32>,
    /// alpha 纹理的 G 通道。
    pub alpha01: Vec<f32>,
    /// mean-gray 纹理的 R 通道。
    pub mean_gray00: Vec<f32>,
    /// mean-gray 纹理的 G 通道。
    pub mean_gray01: Vec<f32>,
    /// edge factor00 的 Y。
    pub edge_y_00: Vec<f32>,
    /// edge factor00 的 Cr。
    pub edge_cr_00: Vec<f32>,
    /// edge factor00 的 Cb。
    pub edge_cb_00: Vec<f32>,
    /// edge factor01 的 Y。
    pub edge_y_01: Vec<f32>,
    /// edge factor01 的 Cr。
    pub edge_cr_01: Vec<f32>,
    /// edge factor01 的 Cb。
    pub edge_cb_01: Vec<f32>,
    /// edge alpha 纹理的 R 通道。
    pub edge_alpha_00: Vec<f32>,
    /// edge alpha 纹理的 G 通道。
    pub edge_alpha_01: Vec<f32>,
    /// 是否为一份有效的读回。
    pub valid: bool,
}

impl AiSepCpstPayload {
    /// 复核公开 payload 的内部尺寸与数值域。
    ///
    /// 它只管 payload 自身的长度与数值有限性；factor 宽度和两个高度是否匹配本次
    /// Cylinder 输入几何要由调用方另外确认——那需要知道本次柱面输入的尺寸。
    ///
    /// # Errors
    ///
    /// 未标记有效、宽度为空或高度为负、各数组长度不一致、含非有限值或 alpha 超出
    /// `[0,1]` 时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if !self.valid {
            return Err(invalid_argument("PISFlowAi_Sep CPST payload 未标记为有效"));
        }
        if self.factor_width == 0 || self.ext_alpha_h < 0 || self.edge_ext_alpha_h < 0 {
            return Err(invalid_argument(
                "PISFlowAi_Sep CPST factor 宽度为空或 alpha 宽度为负",
            ));
        }
        let base_factors = [
            &self.y00,
            &self.cr00,
            &self.cb00,
            &self.y01,
            &self.cr01,
            &self.cb01,
            &self.mean_gray00,
            &self.mean_gray01,
        ];
        if !base_factors
            .iter()
            .all(|values| values.len() == self.factor_width)
        {
            return Err(invalid_argument(
                "PISFlowAi_Sep CPST 普通 factor/mean 宽度不一致",
            ));
        }
        let alpha_width = self.ext_alpha_h.unsigned_abs() as usize;
        if self.alpha00.len() != alpha_width || self.alpha01.len() != alpha_width {
            return Err(invalid_argument("PISFlowAi_Sep CPST alpha 宽度不一致"));
        }

        let edge_values = [
            &self.edge_y_00,
            &self.edge_cr_00,
            &self.edge_cb_00,
            &self.edge_y_01,
            &self.edge_cr_01,
            &self.edge_cb_01,
            &self.edge_alpha_00,
            &self.edge_alpha_01,
        ];
        let edge_alpha_width = self.edge_ext_alpha_h.unsigned_abs() as usize;
        if edge_alpha_width == 0 {
            if !edge_values.iter().all(|values| values.is_empty()) {
                return Err(invalid_argument(
                    "PISFlowAi_Sep CPST edge 高度为零但 edge 数据非空",
                ));
            }
        } else if !edge_values[..6]
            .iter()
            .all(|values| values.len() == self.factor_width)
            || self.edge_alpha_00.len() != edge_alpha_width
            || self.edge_alpha_01.len() != edge_alpha_width
        {
            return Err(invalid_argument("PISFlowAi_Sep CPST edge 宽度不一致"));
        }

        let all_values = [
            &self.y00,
            &self.cr00,
            &self.cb00,
            &self.y01,
            &self.cr01,
            &self.cb01,
            &self.alpha00,
            &self.alpha01,
            &self.mean_gray00,
            &self.mean_gray01,
            &self.edge_y_00,
            &self.edge_cr_00,
            &self.edge_cb_00,
            &self.edge_y_01,
            &self.edge_cr_01,
            &self.edge_cb_01,
            &self.edge_alpha_00,
            &self.edge_alpha_01,
        ];
        if !all_values
            .iter()
            .all(|values| values.iter().all(|value| value.is_finite()))
        {
            return Err(invalid_argument("PISFlowAi_Sep CPST 包含非有限值"));
        }
        let alpha_valid = |values: &[f32]| values.iter().all(|&value| (0.0..=1.0).contains(&value));
        if !alpha_valid(&self.alpha00)
            || !alpha_valid(&self.alpha01)
            || !alpha_valid(&self.edge_alpha_00)
            || !alpha_valid(&self.edge_alpha_01)
        {
            return Err(invalid_argument("PISFlowAi_Sep CPST alpha 超出 [0,1]"));
        }
        Ok(())
    }
}

/// 两个 CPST alpha 高度是否落在 Cylinder 源图范围内。
///
/// 与 [`AiSepCpstPayload::validate`] 是**两件事**，分开是有意的：那个只管 payload 自身
/// 的长度与数值有限性，这个要对着**本次**的 Cylinder 输入几何看。同一份 payload 换一个
/// 输入尺寸就可能不再合法，所以不能把它塞进 `validate()`。
///
/// 它明确**不读** core seam 高度或 wide 高度——参考实现比的就是 CPST 源图高度。
///
/// # Errors
///
/// 源图高度为零、高度为负或超过源图高度时返回 [`ErrorCode::InvalidArgument`]。
pub fn validate_cpst_alpha_heights(
    ext_alpha_height: i32,
    edge_ext_alpha_height: i32,
    cpst_source_height: usize,
) -> Status {
    if cpst_source_height == 0 {
        return Err(invalid_argument("CPST 源图高度不能为零"));
    }
    if ext_alpha_height < 0
        || edge_ext_alpha_height < 0
        || ext_alpha_height.unsigned_abs() as usize > cpst_source_height
        || edge_ext_alpha_height.unsigned_abs() as usize > cpst_source_height
    {
        return Err(invalid_argument("CPST alpha 高度超出源图高度"));
    }
    Ok(())
}

/// DJI Studio 1.1.45 build 26798 的 Osmo 360（10.1.0）正式 CPU `PanoRect` 网格宽。
///
/// `getInnateMeta(240)` 把宽写成 240、高写成 240/2；这里的高度不是 `InnateMetadata`
/// 默认字段中尚未进入该调用链的 240。
pub const DJI_STUDIO_101_PANO_RECT_GRID_WIDTH_1145: usize = 240;
/// 与 [`DJI_STUDIO_101_PANO_RECT_GRID_WIDTH_1145`] 配套的网格高。
pub const DJI_STUDIO_101_PANO_RECT_GRID_HEIGHT_1145: usize = 120;

/// 单通道遮罩码值。
///
/// `MTKTextureLoader` 以 `options=nil` 加载 10.1 默认 mask 时得到 `BGRA8Unorm_sRGB`。三色
/// 通道在原文件中逐像素相等，因此只保存 shader 读取的 R 码值；采样时必须先执行 sRGB
/// EOTF，再在线性域滤波。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanoRectSrgbMask {
    /// 宽（像素）。
    pub width: usize,
    /// 高（像素）。
    pub height: usize,
    /// 逐像素的 R 码值。
    pub encoded_red: Vec<u8>,
    /// 采样前是否执行 sRGB EOTF。1.2.11 的 PNG 回退为 `false`：直接按码值采样。
    pub srgb_sampling: bool,
}

impl Default for PanoRectSrgbMask {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            encoded_red: Vec::new(),
            srgb_sampling: true,
        }
    }
}

/// 两眼的 `PanoRect` 遮罩。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanoRectMaskPair {
    /// `PanoContext` mask00/inward；CPU `PanoRect` shader 的 texture 2，与 camera 0 /
    /// master 使用同一组插值 UV。
    pub camera_0_master: PanoRectSrgbMask,
    /// `PanoContext` mask01/outward；shader texture 3，对应 camera 1 / slave。
    pub camera_1_slave: PanoRectSrgbMask,
}

/// 读取由 `MTKTextureLoader` `options=nil` 解码后导出的单通道 sRGB 码值 gzip。
///
/// 解压尺寸必须精确等于 `width*height`，不接受截断或尾随解压数据。
///
/// 三个"按版本从资源目录找遮罩文件"的便捷入口没有随迁：从哪个目录找文件需要知道
/// 安装布局与版本锁定的资源包，那是组合层的事。配方只解析给定路径。
///
/// # Errors
///
/// 路径为空或尺寸无效返回 [`ErrorCode::InvalidArgument`]；文件打不开返回
/// [`ErrorCode::IoError`]；解压提前结束、解压失败、含尾随解压数据或校验失败返回
/// [`ErrorCode::InvalidFormat`]。
pub fn load_pano_rect_srgb_mask_gzip(
    path: &str,
    width: usize,
    height: usize,
) -> Result<PanoRectSrgbMask> {
    let count = width.checked_mul(height).unwrap_or(0);
    if path.is_empty() || width < 1 || height < 1 || count == 0 {
        return Err(invalid_argument("PanoRect mask gzip 的路径或尺寸无效"));
    }
    let Ok(bytes) = std::fs::read(path) else {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::IoError,
            format!("无法打开 PanoRect mask gzip: {path}"),
        ));
    };
    let trailing = || {
        Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            format!("PanoRect mask gzip 含尾随解压数据或校验失败: {path}"),
        )
    };
    // 多解一个字节，用来区分"恰好够"与"还有尾随数据"。
    match gzip::decode(&bytes, count + 1) {
        gzip::Outcome::Complete(data) if data.len() == count => Ok(PanoRectSrgbMask {
            width,
            height,
            encoded_red: data,
            srgb_sampling: true,
        }),
        // gzread 在干净的 EOF 上返回 0，gzerror 给出空消息。
        gzip::Outcome::Complete(data) if data.len() < count => Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "PanoRect mask gzip 提前结束或解压失败: ",
        )),
        // 数据或格式错误由 zlib 在同一次 inflate 中报出，gzread 返回 -1；只有"文件在已
        // 交付全部数据之后才截断"会拖到尾随读取与 gzclose 才暴露。
        gzip::Outcome::Failed { produced, message }
            if produced < count || message != gzip::END_OF_FILE =>
        {
            Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                // zlib 的 gz_error 把消息格式化为 "路径: 原因"。
                format!("PanoRect mask gzip 提前结束或解压失败: {path}: {message}"),
            ))
        }
        _ => Err(trailing()),
    }
}

/// 逐像素的 remap 采样点。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PanoRectCpuRemapPoint {
    /// master 的 u。
    pub master_u: f32,
    /// master 的 v。
    pub master_v: f32,
    /// slave 的 u。
    pub slave_u: f32,
    /// slave 的 v。
    pub slave_v: f32,
    /// 对应 `rectEisCpuMaskSamplingShader` 的 MRT alpha，即 mask.r。值已经完成逐 texel
    /// sRGB EOTF、normalized-linear 采样和 binary16 收窄。
    pub master_alpha: f32,
    /// slave 的 mask alpha，语义同 [`PanoRectCpuRemapPoint::master_alpha`]。
    pub slave_alpha: f32,
    /// bit 0：master UV 在闭区间 `[0,1]^2`；bit 1：slave UV 有效。mask 为 0 不会清除
    /// 有效位，因为产品仍输出未预乘的 raw RGB。
    pub valid: u8,
}

/// 逐像素的 remap 表。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoRectCpuRemap {
    /// 输出宽。
    pub output_width: usize,
    /// 输出高。
    pub output_height: usize,
    /// 网格宽。
    pub mesh_width: usize,
    /// 网格高。
    pub mesh_height: usize,
    /// 按行排列的采样点。
    pub points: Vec<PanoRectCpuRemapPoint>,
}

/// ordinary Main10 `PanoRect` 的两个 `BGRA8Unorm` MRT。
///
/// upper 对应 camera 1/slave，lower 对应 camera 0/master；物理字节顺序都明确为 BGRA。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanoRectBgra8Pair {
    /// camera 1/slave。
    pub upper: ImageBuffer,
    /// camera 0/master。
    pub lower: ImageBuffer,
}

/// `rectEisCpuCylinderSamplingShader`/16UI 的 `EffectControl` ABI。
///
/// Studio 把 `colorTexture0.height` 与 `paddingDict[height]` 写入 buffer(0)；原图分支会按
/// `scale=1-2*padding/texture_height`，把两眼 UV 变换为 `(uv-0.5)/scale+0.5`。该变换
/// 只作用于外围原图，中央 seam 不再套 padding。`{0,0}` 保留为无 padding 的便捷值；
/// padding>0 时 `texture_height` 必须严格大于 `2*padding`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EisCpuCylinderEffectControl {
    /// 原图纹理高度。
    pub texture_height: i32,
    /// 上下各自的 padding 行数。
    pub padding: i32,
}

/// 柱面渲染的选项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EisCpuCylinderOptions {
    /// 对应 `PanoRectPass::getOverlapRatio()` 写入 fragment buffer(1) 的值。Osmo 360
    /// 10.1.0 普通 AI 路径在 7680x3840 输出上是 768/3840=0.2。
    pub stitch_width: f32,
    /// 原图分支的 padding 控制。
    pub effect_control: EisCpuCylinderEffectControl,
    /// `intraFrameStabilize` 不在 cylinder shader 内再次作用；它决定上游
    /// `fetchTexcoordBuffer` 是否取 rolling-shutter Camera00/01 mesh。传入的 mesh 必须
    /// 已经是该帧最终 mesh，避免把增稳重复应用两次。
    pub mesh_contains_intra_frame_stabilization: bool,
}

impl Default for EisCpuCylinderOptions {
    fn default() -> Self {
        Self {
            stitch_width: 0.2,
            effect_control: EisCpuCylinderEffectControl::default(),
            mesh_contains_intra_frame_stabilization: true,
        }
    }
}

/// `value > 0`；NaN 为假。C++ 的 `!(value > 0)` 写法让 NaN 落进拒绝分支。
fn greater_than_zero(value: f32) -> bool {
    value.partial_cmp(&0.0) == Some(Ordering::Greater)
}

const MASTER_VALID: u8 = 1;
const SLAVE_VALID: u8 = 2;
const CHANNELS: usize = 4;

fn apple_linear_sampler_weight(fraction: f32) -> f32 {
    (fraction * 256.0 + 0.5).floor() * (1.0 / 256.0)
}

fn apple_linear_sampler_mix(first: f32, second: f32, weight: f32) -> f32 {
    // 固定功能采样器在量化权重落到端点时直接选择 texel，不经过
    // first + (second-first) 的抵消运算。
    if weight <= 0.0 {
        return first;
    }
    if weight >= 1.0 {
        return second;
    }
    weight.mul_add(second - first, first)
}

fn validate_mask(mask: &PanoRectSrgbMask, label: &str) -> Status {
    let count = mask.width.checked_mul(mask.height);
    if mask.width < 1 || mask.height < 1 || count != Some(mask.encoded_red.len()) {
        return Err(invalid_argument(format!("{label} 的尺寸或码值数量不一致")));
    }
    Ok(())
}

fn srgb_eotf_lut() -> &'static [f32; 256] {
    // mask 是 8 位 sRGB 码值；整个进程只计算这 256 个离散输入，像素热路径不再执行
    // pow。
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut values = [0.0_f32; 256];
        for (code, value) in (0_u8..=255).zip(values.iter_mut()) {
            let encoded = f32::from(code) / 255.0;
            *value = if encoded <= 0.040_45 {
                encoded / 12.92
            } else {
                ((encoded + 0.055) / 1.055).powf(2.4)
            };
        }
        values
    })
}

/// Metal normalized-linear 采样的 texel 寻址：先换算到 texel 中心坐标，再
/// `clamp_to_edge`。返回两列、两行与未量化的小数部分。
struct Texels {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    fraction_x: f32,
    fraction_y: f32,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "与 C++ static_cast<long>(floor) 一致；坐标随后被 clamp 到图像范围"
)]
fn texel_index(source: f32, size: usize) -> (usize, usize, f32) {
    let floor = source.floor();
    let unclamped = floor as i64;
    let maximum = (size - 1) as i64;
    let first = unclamped.clamp(0, maximum) as usize;
    let second = (unclamped + 1).clamp(0, maximum) as usize;
    (first, second, source - floor)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "纹理尺寸按 C++ 的 static_cast<float> 转换"
)]
fn texels(u: f32, v: f32, width: usize, height: usize) -> Texels {
    let source_x = u.mul_add(width as f32, -0.5);
    let source_y = v.mul_add(height as f32, -0.5);
    let (x0, x1, fraction_x) = texel_index(source_x, width);
    let (y0, y1, fraction_y) = texel_index(source_y, height);
    Texels {
        x0,
        x1,
        y0,
        y1,
        fraction_x,
        fraction_y,
    }
}

fn sample_mask_linear(mask: &PanoRectSrgbMask, u: f32, v: f32) -> f32 {
    if !((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)) {
        return 0.0;
    }
    let texel = texels(u, v, mask.width, mask.height);
    let tx = apple_linear_sampler_weight(texel.fraction_x);
    let ty = apple_linear_sampler_weight(texel.fraction_y);
    let linear = srgb_eotf_lut();
    let value = |x: usize, y: usize| {
        let code = mask.encoded_red[y * mask.width + x];
        if mask.srgb_sampling {
            linear[usize::from(code)]
        } else {
            f32::from(code) / 255.0
        }
    };
    let top = apple_linear_sampler_mix(value(texel.x0, texel.y0), value(texel.x1, texel.y0), tx);
    let bottom = apple_linear_sampler_mix(value(texel.x0, texel.y1), value(texel.x1, texel.y1), tx);
    // rectEisCpuMaskSamplingShader 的正式 Metal 探针锁定：sRGB EOTF 和 1/256 权重过滤
    // 之后，texture2d<half>::sample 的返回值按 RTZ 收窄。raw/global 的探针锁定的是
    // sampler 返回的 half4；不能把它外推为 RGBA16Float attachment 的舍入模式。
    round_to_binary16_toward_zero(apple_linear_sampler_mix(top, bottom, ty))
}

fn interpolate_texcoord(
    texcoords: &[PanoMeshTexCoord],
    width: usize,
    row: usize,
    column: usize,
    tx: f32,
    ty: f32,
) -> PanoMeshTexCoord {
    let top_left = texcoords[row * width + column];
    let top_right = texcoords[row * width + column + 1];
    let bottom_left = texcoords[(row + 1) * width + column];
    let bottom_right = texcoords[(row + 1) * width + column + 1];
    if tx + ty <= 1.0 {
        // triangle strip 的第一片是 TL,BL,TR。
        PanoMeshTexCoord {
            u: ty.mul_add(
                bottom_left.u - top_left.u,
                tx.mul_add(top_right.u - top_left.u, top_left.u),
            ),
            v: ty.mul_add(
                bottom_left.v - top_left.v,
                tx.mul_add(top_right.v - top_left.v, top_left.v),
            ),
        }
    } else {
        // 第二片是 TR,BL,BR；共享对角线为 BL↔TR。
        let right_weight = tx + ty - 1.0;
        PanoMeshTexCoord {
            u: right_weight.mul_add(
                bottom_right.u,
                (1.0 - tx).mul_add(bottom_left.u, (1.0 - ty) * top_right.u),
            ),
            v: right_weight.mul_add(
                bottom_right.v,
                (1.0 - tx).mul_add(bottom_left.v, (1.0 - ty) * top_right.v),
            ),
        }
    }
}

/// 第 `row` 行在 `u16` 切片中的起点。行跨度以字节计，校验已保证它按 16 位对齐。
const fn row_start(row_stride: usize, row: usize) -> usize {
    row * (row_stride / 2)
}

/// `texture2d<half, access::sample>` 的 normalized-linear 结果仍先落到 half4，fragment
/// 再把它提升为 float32。这里按该顺序解码、插值并收窄一次。
fn sample_rgba16_float_normalized(image: &Rgba16FloatSpan<'_>, u: f32, v: f32) -> [f32; 4] {
    let texel = texels(u, v, image.width, image.height);
    let tx = apple_linear_sampler_weight(texel.fraction_x);
    let ty = apple_linear_sampler_weight(texel.fraction_y);
    let row0 = row_start(image.row_stride, texel.y0);
    let row1 = row_start(image.row_stride, texel.y1);
    let mut output = [0.0_f32; 4];
    for (channel, value) in output.iter_mut().enumerate() {
        let p00 = decode_binary16(image.data[row0 + texel.x0 * CHANNELS + channel]);
        let p10 = decode_binary16(image.data[row0 + texel.x1 * CHANNELS + channel]);
        let p01 = decode_binary16(image.data[row1 + texel.x0 * CHANNELS + channel]);
        let p11 = decode_binary16(image.data[row1 + texel.x1 * CHANNELS + channel]);
        let top = apple_linear_sampler_mix(p00, p10, tx);
        let bottom = apple_linear_sampler_mix(p01, p11, tx);
        *value = round_to_binary16(apple_linear_sampler_mix(top, bottom, ty));
    }
    output
}

/// 闭区间 `[0,1]^2` 之外或非有限的坐标返回 (0,0,0,1)，不会 wrap，也不会 clamp 回
/// 鱼眼边缘。
fn uv_inside_finite(u: f32, v: f32) -> bool {
    (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) && u.is_finite() && v.is_finite()
}

fn sample_rgba16_float_cylinder_shader(image: &Rgba16FloatSpan<'_>, u: f32, v: f32) -> [f32; 4] {
    if !uv_inside_finite(u, v) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    sample_rgba16_float_normalized(image, u, v)
}

fn sample_bgra8_normalized(image: &View<'_>, u: f32, v: f32) -> [f32; 4] {
    if !uv_inside_finite(u, v) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let texel = texels(u, v, image.width, image.height);
    let tx = apple_linear_sampler_weight(texel.fraction_x);
    let ty = apple_linear_sampler_weight(texel.fraction_y);
    let row0 = texel.y0 * image.row_stride;
    let row1 = texel.y1 * image.row_stride;
    let inverse_255: f32 = 1.0 / 255.0;
    let mut output = [0.0_f32; 4];
    for (channel, value) in output.iter_mut().enumerate() {
        let physical = logical_channel_index(image.format, channel);
        let p00 = f32::from(image.data[row0 + texel.x0 * CHANNELS + physical]) * inverse_255;
        let p10 = f32::from(image.data[row0 + texel.x1 * CHANNELS + physical]) * inverse_255;
        let p01 = f32::from(image.data[row1 + texel.x0 * CHANNELS + physical]) * inverse_255;
        let p11 = f32::from(image.data[row1 + texel.x1 * CHANNELS + physical]) * inverse_255;
        let top = apple_linear_sampler_mix(p00, p10, tx);
        let bottom = apple_linear_sampler_mix(p01, p11, tx);
        *value = round_to_binary16(apple_linear_sampler_mix(top, bottom, ty));
    }
    output
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value 已限定在 (0,1)，scaled 的整数部分落在 0..=254"
)]
fn quantize_unorm8_rne(value: f32) -> u8 {
    // Metal 的 UNorm render target 使用就近偶数舍入。显式实现 tie-even，避免结果受
    // 调用进程浮点舍入模式影响；NaN 安全收敛为 0。
    if !greater_than_zero(value) {
        return 0;
    }
    if value >= 1.0 {
        return 255;
    }
    let scaled = value * 255.0;
    let lower_float = scaled.floor();
    let mut lower = lower_float as u32;
    let fraction = scaled - lower_float;
    if fraction > 0.5 || (fraction == 0.5 && (lower & 1) != 0) {
        lower += 1;
    }
    lower as u8
}

fn write_bgra8(rgba: &[f32; 4], destination: &mut [u8]) {
    destination[0] = quantize_unorm8_rne(rgba[2]);
    destination[1] = quantize_unorm8_rne(rgba[1]);
    destination[2] = quantize_unorm8_rne(rgba[0]);
    destination[3] = quantize_unorm8_rne(rgba[3]);
}

fn write_rgba16_float(rgba: &[f32; 4], destination: &mut [u16]) {
    for (target, &value) in destination.iter_mut().zip(rgba) {
        // rectEisCpuCylinderSamplingShader 的真实 RGBA16Float render-target oracle 对非
        // half-exact 的正数按 RTZ 收窄；这与 texture sample 本身返回的 half4、以及其他
        // pass 的 CPU 便捷转换不可混用。
        *target = encode_binary16_toward_zero(value);
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "AIR 指令顺序是 int->float 再运算，保留 float32 中间值"
)]
fn validate_cylinder_effect_control(
    control: EisCpuCylinderEffectControl,
    label: &str,
) -> Result<f32> {
    if control.texture_height < 0 || control.padding < 0 {
        return Err(invalid_argument(format!(
            "{label} 的 EffectControl 不接受负 texture_height 或 padding"
        )));
    }
    if control.padding == 0 {
        return Ok(1.0);
    }
    if control.texture_height <= 0
        || i64::from(control.padding) * 2 >= i64::from(control.texture_height)
    {
        return Err(invalid_argument(format!(
            "{label} 的 padding 必须满足 texture_height > 2*padding"
        )));
    }
    // AIR 指令顺序是 int->float、padding*2、除以 texture_height、再由 1 相减；保留
    // float32 中间值，不能先在整数域约分。
    let doubled_padding = control.padding as f32 * 2.0;
    let texture_scale = 1.0 - doubled_padding / control.texture_height as f32;
    if !texture_scale.is_finite() || !greater_than_zero(texture_scale) {
        return Err(invalid_argument(format!("{label} 的 padding 缩放无效")));
    }
    Ok(texture_scale)
}

fn apply_cylinder_padding(uv: PanoMeshTexCoord, texture_scale: f32) -> PanoMeshTexCoord {
    PanoMeshTexCoord {
        u: (uv.u - 0.5) / texture_scale + 0.5,
        v: (uv.v - 0.5) / texture_scale + 0.5,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "纹理宽度按 C++ 的 static_cast<float> 转换"
)]
fn sample_float_texture_1d(values: &[f32], normalized_x: f32) -> f32 {
    // 7 张 CPST texture 与原图使用同一个 constexpr sampler state
    // 0x807bff0000080a49。真实 Metal oracle 已锁定 normalized-linear、clamp-to-edge 与
    // Apple 1/256 插值权重；float 纹理采样不经过 half 收窄。
    let source_x = normalized_x.mul_add(values.len() as f32, -0.5);
    let (x0, x1, fraction) = texel_index(source_x, values.len());
    let tx = apple_linear_sampler_weight(fraction);
    apple_linear_sampler_mix(values[x0], values[x1], tx)
}

struct CylinderCpstChannels<'a> {
    y: &'a [f32],
    cr: &'a [f32],
    cb: &'a [f32],
    alpha: &'a [f32],
    edge_y: &'a [f32],
    edge_cr: &'a [f32],
    edge_cb: &'a [f32],
    edge_alpha: &'a [f32],
}

/// C++ `std::min(a, b)`：`b < a ? b : a`。
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::clamp(v, lo, hi)`：`v < lo ? lo : (hi < v ? hi : v)`，NaN 原样返回。
fn cpp_clamp(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if high < value {
        high
    } else {
        value
    }
}

fn apply_cylinder_cpst_color_adjust(
    rgba: &mut [f32; 4],
    posx: f32,
    alpha_position: f32,
    channels: &CylinderCpstChannels<'_>,
    apply_edge: bool,
    edge_alpha_position: f32,
) {
    const RED_LUMA: f32 = 0.299;
    const GREEN_LUMA: f32 = 0.587;
    const BLUE_LUMA: f32 = 0.114;
    const CR100_SCALE: f32 = 71.3;
    const CB100_SCALE: f32 = 56.4;
    const CR_SCALE: f32 = 0.713;
    const CB_SCALE: f32 = 0.564;
    const HUNDRED_INVERSE: f32 = 0.01;
    const RED_FROM_CR: f32 = 1.402_524_6;
    const BLUE_FROM_CB: f32 = 1.773_049_6;
    const GREEN_INVERSE: f32 = 1.703_577_5;

    let original = [rgba[0], rgba[1], rgba[2]];
    let luminance = original[0] * RED_LUMA + original[1] * GREEN_LUMA + original[2] * BLUE_LUMA;
    let y100 = luminance * 100.0;
    let cr100 = (original[0] - luminance) * CR100_SCALE + 50.0;
    let cb100 = (original[2] - luminance) * CB100_SCALE + 50.0;
    let corrected_y =
        cpp_min(y100 * sample_float_texture_1d(channels.y, posx), 100.0) * HUNDRED_INVERSE;
    let corrected_cr = cpp_min(cr100 * sample_float_texture_1d(channels.cr, posx), 100.0);
    let corrected_cb = cpp_min(cb100 * sample_float_texture_1d(channels.cb, posx), 100.0);
    let corrected_red = corrected_y - 0.701_262_3 + corrected_cr * 0.014_025_246;
    let corrected_blue = corrected_y - 0.886_524_8 + corrected_cb * 0.017_730_495;
    let corrected_green =
        (corrected_y - corrected_red * RED_LUMA - corrected_blue * BLUE_LUMA) * GREEN_INVERSE;
    let alpha = sample_float_texture_1d(channels.alpha, alpha_position);
    rgba[0] = alpha.mul_add(corrected_red - original[0], original[0]);
    rgba[1] = alpha.mul_add(corrected_green - original[1], original[1]);
    rgba[2] = alpha.mul_add(corrected_blue - original[2], original[2]);

    if !apply_edge {
        return;
    }

    // Edge factor 是归一化 Y/Cr/Cb 的加性偏移，不是上面 0..100 factor 的第二次乘法。
    // 先乘纵向 edge alpha，再逐通道 clamp，最后转回 RGB。
    let edge_alpha = sample_float_texture_1d(channels.edge_alpha, edge_alpha_position);
    let edge_luminance = rgba[0] * RED_LUMA + rgba[1] * GREEN_LUMA + rgba[2] * BLUE_LUMA;
    let edge_cr = (rgba[0] - edge_luminance) * CR_SCALE + 0.5;
    let edge_cb = (rgba[2] - edge_luminance) * CB_SCALE + 0.5;
    let adjusted_y = cpp_clamp(
        edge_luminance + sample_float_texture_1d(channels.edge_y, posx) * edge_alpha,
        0.0,
        1.0,
    );
    let adjusted_cr = cpp_clamp(
        edge_cr + sample_float_texture_1d(channels.edge_cr, posx) * edge_alpha,
        0.0,
        1.0,
    );
    let adjusted_cb = cpp_clamp(
        edge_cb + sample_float_texture_1d(channels.edge_cb, posx) * edge_alpha,
        0.0,
        1.0,
    );
    let red = adjusted_y + (adjusted_cr - 0.5) * RED_FROM_CR;
    let blue = adjusted_y + (adjusted_cb - 0.5) * BLUE_FROM_CB;
    let green = (adjusted_y - red * RED_LUMA - blue * BLUE_LUMA) * GREEN_INVERSE;
    rgba[0] = cpp_clamp(red, 0.0, 1.0);
    rgba[1] = cpp_clamp(green, 0.0, 1.0);
    rgba[2] = cpp_clamp(blue, 0.0, 1.0);
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "采样值已 clamp 到 [0,65535]，与 C++ 的 uint16 向零转换一致"
)]
fn sample_rgba16_normalized(image: &Rgba16Span<'_>, u: f32, v: f32, output: &mut [u16]) {
    let texel = texels(u, v, image.width, image.height);
    let tx = texel.fraction_x;
    let ty = texel.fraction_y;
    let row0 = row_start(image.row_stride, texel.y0);
    let row1 = row_start(image.row_stride, texel.y1);
    for (channel, target) in output.iter_mut().take(CHANNELS).enumerate() {
        let p00 = f32::from(image.data[row0 + texel.x0 * CHANNELS + channel]);
        let p10 = f32::from(image.data[row0 + texel.x1 * CHANNELS + channel]);
        let p01 = f32::from(image.data[row1 + texel.x0 * CHANNELS + channel]);
        let p11 = f32::from(image.data[row1 + texel.x1 * CHANNELS + channel]);
        let top = tx.mul_add(p10 - p00, p00);
        let bottom = tx.mul_add(p11 - p01, p01);
        let sampled = cpp_clamp(ty.mul_add(bottom - top, top), 0.0, 65535.0);
        *target = sampled as u16;
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "采样值已 clamp 到 [0,65535]，与 C++ 的 uint16 向零转换一致"
)]
fn sample_rgba16_cylinder_shader(image: &Rgba16Span<'_>, u: f32, v: f32, output: &mut [u16]) {
    // bilinearRead16UIFloat 对闭区间外的坐标返回 (0,0,0,1)，不会 wrap，也不会把无效
    // 坐标 clamp 回鱼眼边缘。
    if !uv_inside_finite(u, v) {
        output[0] = 0;
        output[1] = 0;
        output[2] = 0;
        output[3] = u16::MAX;
        return;
    }
    let texel = texels(u, v, image.width, image.height);
    let tx = texel.fraction_x;
    let ty = texel.fraction_y;
    let row0 = row_start(image.row_stride, texel.y0);
    let row1 = row_start(image.row_stride, texel.y1);
    let u16_scale: f32 = 65535.0;
    let u16_inverse_scale: f32 = 1.0 / u16_scale;
    for (channel, target) in output.iter_mut().take(CHANNELS).enumerate() {
        // bilinearRead16UIFloat 先以精确 binary32 常量 1/65535 归一化，在 normalized
        // float 域 mix，fragment 末尾再乘回 65535 并向零转 ushort。这两次缩放不能在
        // CPU 代数消去；真实 metallib 在部分码值上会因此产生 1 LSB 的向下截断。
        let p00 = f32::from(image.data[row0 + texel.x0 * CHANNELS + channel]) * u16_inverse_scale;
        let p10 = f32::from(image.data[row0 + texel.x1 * CHANNELS + channel]) * u16_inverse_scale;
        let p01 = f32::from(image.data[row1 + texel.x0 * CHANNELS + channel]) * u16_inverse_scale;
        let p11 = f32::from(image.data[row1 + texel.x1 * CHANNELS + channel]) * u16_inverse_scale;
        let top = tx.mul_add(p10 - p00, p00);
        let bottom = tx.mul_add(p11 - p01, p01);
        let sampled = cpp_clamp(ty.mul_add(bottom - top, top) * u16_scale, 0.0, u16_scale);
        *target = sampled as u16;
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "alpha 已 clamp 到 [0,1]，与 C++ 的 uint16 向零转换一致"
)]
fn alpha_to_u16(alpha: f32) -> u16 {
    let scaled = cpp_clamp(alpha, 0.0, 1.0) * 65535.0;
    scaled as u16
}

#[derive(Clone, Copy, Default)]
struct RasterAxisCoordinate {
    cell: usize,
    fraction: f32,
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "像素中心按 C++ 的 double 换算，fraction 收窄为 float"
)]
fn build_raster_axis_coordinates(
    screen_coordinates: &[f64],
    output_size: usize,
) -> Result<Vec<RasterAxisCoordinate>> {
    if screen_coordinates.len() < 2 || output_size < 1 {
        return Err(invalid_argument("PanoRect 栅格坐标轴尺寸无效"));
    }
    let mut output = vec![RasterAxisCoordinate::default(); output_size];
    for (pixel, coordinate) in output.iter_mut().enumerate() {
        let pixel_center = pixel as f64 + 0.5;
        // std::upper_bound：第一个大于 pixel_center 的位置。
        let upper = screen_coordinates.partition_point(|&value| value <= pixel_center);
        let cell = upper.saturating_sub(1).min(screen_coordinates.len() - 2);
        let denominator = screen_coordinates[cell + 1] - screen_coordinates[cell];
        if denominator.partial_cmp(&0.0) != Some(Ordering::Greater) || !denominator.is_finite() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "PanoRect 栅格顶点不是严格递增的有限坐标",
            ));
        }
        coordinate.cell = cell;
        coordinate.fraction = ((pixel_center - screen_coordinates[cell]) / denominator) as f32;
    }
    Ok(output)
}

struct RasterLookup {
    x: Vec<RasterAxisCoordinate>,
    y: Vec<RasterAxisCoordinate>,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "输出尺寸按 C++ 的 static_cast<double> 转换"
)]
#[expect(
    clippy::manual_midpoint,
    reason = "viewport 换算的求值顺序是 (x+1)*0.5*size，不能换成 midpoint"
)]
fn build_raster_lookup(
    mesh_width: usize,
    mesh_height: usize,
    output_width: usize,
    output_height: usize,
) -> Result<RasterLookup> {
    let geometry = build_pano_rect_cpu_grid(mesh_width, mesh_height)?;
    if geometry.vertices.len() < mesh_width * mesh_height {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InternalError,
            "PanoRect 网格顶点数量与尺寸不一致",
        ));
    }
    // 必须先使用产品构建出的 binary32 顶点，再提升为 double 做 viewport 换算；直接用
    // column/(W-1) 会改变边界处的 tx/ty 位模式。
    let screen_x: Vec<f64> = geometry.vertices[..mesh_width]
        .iter()
        .map(|vertex| (f64::from(vertex.x) + 1.0) * 0.5 * output_width as f64)
        .collect();
    let screen_y: Vec<f64> = (0..mesh_height)
        .map(|row| {
            (1.0 - f64::from(geometry.vertices[row * mesh_width].y)) * 0.5 * output_height as f64
        })
        .collect();
    let x = build_raster_axis_coordinates(&screen_x, output_width)?;
    let y = build_raster_axis_coordinates(&screen_y, output_height)?;
    Ok(RasterLookup { x, y })
}

fn validate_mesh_and_output(
    mesh: &EisDualCameraCpuMesh,
    output_width: usize,
    output_height: usize,
) -> Status {
    let count = mesh.width.checked_mul(mesh.height);
    if mesh.width < 2
        || mesh.height < 2
        || count.is_none()
        || count != Some(mesh.master.len())
        || count != Some(mesh.slave.len())
    {
        return Err(invalid_argument(
            "PanoRect CPU mesh 的尺寸或两眼 UV 数量不一致",
        ));
    }
    if output_width < 1 || output_height < 1 || output_width.checked_mul(output_height).is_none() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "PanoRect 输出尺寸为空或发生乘法溢出",
        ));
    }
    Ok(())
}

fn validate_masks(masks: &PanoRectMaskPair) -> Status {
    validate_mask(&masks.camera_0_master, "camera 0/master mask")?;
    validate_mask(&masks.camera_1_slave, "camera 1/slave mask")
}

fn uv_inside(uv: PanoMeshTexCoord) -> bool {
    (0.0..=1.0).contains(&uv.u) && (0.0..=1.0).contains(&uv.v)
}

/// 把网格的 W×H float2 顶点属性按产品 rect triangle strip 栅格化到任意输出尺寸。
///
/// 输入是 `build_eis_dual_camera_cpu_mesh` / `refine_eis_pano_rolling_cpu_mesh` 的结果。
/// 每个格子沿 bottom-left ↔ top-right 对角分成两片；目标采样位置是像素中心。函数使用
/// `build_pano_rect_cpu_grid` 产生的实际 binary32 顶点位置，不把网格误写成双线性。
///
/// `rasterizeOq101PanoRectCpuMesh1145` 与三个"按版本从资源目录找遮罩"的入口都留给
/// 组合层：它们要先知道安装布局与版本锁定的资源包在哪。
///
/// # Errors
///
/// 网格、遮罩或输出尺寸不一致时返回 [`ErrorCode::InvalidArgument`] /
/// [`ErrorCode::OutOfBounds`]；网格顶点不是严格递增的有限坐标时返回
/// [`ErrorCode::InvalidFormat`]。
pub fn rasterize_pano_rect_cpu_mesh(
    mesh: &EisDualCameraCpuMesh,
    masks: &PanoRectMaskPair,
    output_width: usize,
    output_height: usize,
) -> Result<PanoRectCpuRemap> {
    validate_mesh_and_output(mesh, output_width, output_height)?;
    validate_masks(masks)?;
    let lookup = build_raster_lookup(mesh.width, mesh.height, output_width, output_height)?;

    let mut points = vec![PanoRectCpuRemapPoint::default(); output_width * output_height];
    parallel_for_each_row_mut(&mut points, output_width, output_height, |y, row_points| {
        let row = lookup.y[y].cell;
        let ty = lookup.y[y].fraction;
        for (x, point) in row_points.iter_mut().enumerate() {
            let column = lookup.x[x].cell;
            let tx = lookup.x[x].fraction;
            let master = interpolate_texcoord(&mesh.master, mesh.width, row, column, tx, ty);
            let slave = interpolate_texcoord(&mesh.slave, mesh.width, row, column, tx, ty);
            point.master_u = master.u;
            point.master_v = master.v;
            point.slave_u = slave.u;
            point.slave_v = slave.v;
            if uv_inside(master) {
                point.valid |= MASTER_VALID;
                point.master_alpha = sample_mask_linear(&masks.camera_0_master, master.u, master.v);
            }
            if uv_inside(slave) {
                point.valid |= SLAVE_VALID;
                point.slave_alpha = sample_mask_linear(&masks.camera_1_slave, slave.u, slave.v);
            }
        }
    });
    Ok(PanoRectCpuRemap {
        output_width,
        output_height,
        mesh_width: mesh.width,
        mesh_height: mesh.height,
        points,
    })
}

/// 两张同尺寸 BGRA8 输出按行并行写入。`function(y, upper_row, lower_row)`。
fn for_each_bgra8_row_pair<F>(upper: &mut Image, lower: &mut Image, row_count: usize, function: F)
where
    F: Fn(usize, &mut [u8], &mut [u8]) + Sync,
{
    let stride = upper.row_stride;
    let upper_shared = SharedMut::new(&mut upper.pixels);
    let lower_shared = SharedMut::new(&mut lower.pixels);
    parallel_for_rows(row_count, |begin, end| {
        for y in begin..end {
            // SAFETY: parallel_for_rows 交出的行区间互不重叠，每行只在这里取一次。
            let upper_row = unsafe { upper_shared.slice(y * stride, (y + 1) * stride) };
            // SAFETY: 同上；lower 是另一块独立缓冲。
            let lower_row = unsafe { lower_shared.slice(y * stride, (y + 1) * stride) };
            function(y, upper_row, lower_row);
        }
    });
}

/// 两张同尺寸 RGBA16 输出按行并行写入。
fn for_each_rgba16_row_pair<F>(output: &mut Rgba16WarpedPair, row_count: usize, function: F)
where
    F: Fn(usize, &mut [u16], &mut [u16]) + Sync,
{
    let row_len = output.upper.width * CHANNELS;
    let upper_shared = SharedMut::new(&mut output.upper.pixels);
    let lower_shared = SharedMut::new(&mut output.lower.pixels);
    parallel_for_rows(row_count, |begin, end| {
        for y in begin..end {
            // SAFETY: parallel_for_rows 交出的行区间互不重叠，每行只在这里取一次。
            let upper_row = unsafe { upper_shared.slice(y * row_len, (y + 1) * row_len) };
            // SAFETY: 同上；lower 是另一块独立缓冲。
            let lower_row = unsafe { lower_shared.slice(y * row_len, (y + 1) * row_len) };
            function(y, upper_row, lower_row);
        }
    });
}

fn allocate_bgra8_pair(width: usize, height: usize) -> Result<(Image, Image)> {
    let upper = Image::allocate(width, height, ChannelOrder::Bgra)?;
    let lower = Image::allocate(width, height, ChannelOrder::Bgra)?;
    Ok((upper, lower))
}

fn validate_remap(remap: &PanoRectCpuRemap, message: &str) -> Status {
    let count = remap.output_width.checked_mul(remap.output_height);
    if remap.output_width < 1 || remap.output_height < 1 || count != Some(remap.points.len()) {
        return Err(invalid_argument(message));
    }
    Ok(())
}

/// 复现 ordinary `rectEisCpuMaskSamplingShader` 的正式格式链。
///
/// 两眼输入为 RGBA16Float/half，normalized-linear 采样后以 float fragment 写入两张
/// `BGRA8Unorm` MRT。mask alpha 取代原图 alpha，RGB 不预乘；越界 UV 写透明黑。这里不会
/// 先把 half 位型解释成 RGBA16Uint，也不会经过 `/257` 代理量化。
///
/// # Errors
///
/// 输入视图非法时透传其校验错误；remap 的尺寸或点数不一致时返回
/// [`ErrorCode::InvalidArgument`]。
pub fn render_pano_rect_cpu_remap_bgra8(
    master: &Rgba16FloatSpan<'_>,
    slave: &Rgba16FloatSpan<'_>,
    remap: &PanoRectCpuRemap,
) -> Result<PanoRectBgra8Pair> {
    master.validate()?;
    slave.validate()?;
    validate_remap(remap, "ordinary PanoRect CPU remap 的输出尺寸或点数不一致")?;
    let (mut upper, mut lower) = allocate_bgra8_pair(remap.output_width, remap.output_height)?;
    let width = remap.output_width;
    for_each_bgra8_row_pair(
        &mut upper,
        &mut lower,
        remap.output_height,
        |y, upper_row, lower_row| {
            for x in 0..width {
                let point = remap.points[y * width + x];
                let pixel = x * CHANNELS..(x + 1) * CHANNELS;
                if (point.valid & SLAVE_VALID) != 0
                    && uv_inside_finite(point.slave_u, point.slave_v)
                {
                    let mut sampled =
                        sample_rgba16_float_normalized(slave, point.slave_u, point.slave_v);
                    sampled[3] = point.slave_alpha;
                    write_bgra8(&sampled, &mut upper_row[pixel.clone()]);
                }
                if (point.valid & MASTER_VALID) != 0
                    && uv_inside_finite(point.master_u, point.master_v)
                {
                    let mut sampled =
                        sample_rgba16_float_normalized(master, point.master_u, point.master_v);
                    sampled[3] = point.master_alpha;
                    write_bgra8(&sampled, &mut lower_row[pixel]);
                }
            }
        },
    );
    Ok(PanoRectBgra8Pair {
        upper: to_image_buffer(upper),
        lower: to_image_buffer(lower),
    })
}

/// 与 [`render_pano_rect_cpu_remap_bgra8`] 相同的 ordinary Main10 格式语义，但直接在
/// mesh 热循环内完成栅格、mask 和 half 原图采样，不分配逐像素 remap。
///
/// # Errors
///
/// 同 [`render_pano_rect_cpu_mesh_bgra8_rows`]。
pub fn render_pano_rect_cpu_mesh_bgra8(
    mesh: &EisDualCameraCpuMesh,
    masks: &PanoRectMaskPair,
    output_width: usize,
    output_height: usize,
    master: &Rgba16FloatSpan<'_>,
    slave: &Rgba16FloatSpan<'_>,
) -> Result<PanoRectBgra8Pair> {
    render_pano_rect_cpu_mesh_bgra8_rows(
        mesh,
        masks,
        output_width,
        output_height,
        0,
        output_height,
        master,
        slave,
    )
}

/// 与 [`render_pano_rect_cpu_mesh_bgra8`] 使用完全相同的全幅 raster 坐标和采样语义，
/// 但只分配并渲染 `[first_row, first_row + row_count)` 行。
///
/// 返回图像高度为 `row_count`，局部第 0 行仍对应全幅 `first_row`。该入口用于产品只
/// 消费中央 seam 的路径，避免先生成两张完整 8K MRT 再建立裁剪视图；它不是改变投影或
/// seam 坐标的近似优化。`row_count` 必须非零且所选区间不得超过 `output_height`。
///
/// # Errors
///
/// 输入视图非法时透传其校验错误；网格、遮罩或输出尺寸不一致时返回
/// [`ErrorCode::InvalidArgument`] / [`ErrorCode::OutOfBounds`]；行区间越界返回
/// [`ErrorCode::OutOfBounds`]。
#[expect(clippy::too_many_arguments, reason = "与 C++ 公开接口逐项对应")]
pub fn render_pano_rect_cpu_mesh_bgra8_rows(
    mesh: &EisDualCameraCpuMesh,
    masks: &PanoRectMaskPair,
    output_width: usize,
    output_height: usize,
    first_row: usize,
    row_count: usize,
    master: &Rgba16FloatSpan<'_>,
    slave: &Rgba16FloatSpan<'_>,
) -> Result<PanoRectBgra8Pair> {
    master.validate()?;
    slave.validate()?;
    validate_mesh_and_output(mesh, output_width, output_height)?;
    validate_masks(masks)?;
    if row_count == 0 || first_row > output_height || row_count > output_height - first_row {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "ordinary PanoRect 行区间必须非空且位于完整输出高度内",
        ));
    }
    let lookup = build_raster_lookup(mesh.width, mesh.height, output_width, output_height)?;
    let (mut upper, mut lower) = allocate_bgra8_pair(output_width, row_count)?;
    for_each_bgra8_row_pair(
        &mut upper,
        &mut lower,
        row_count,
        |local_y, upper_row, lower_row| {
            let full_y = first_row + local_y;
            let row = lookup.y[full_y].cell;
            let ty = lookup.y[full_y].fraction;
            for x in 0..output_width {
                let column = lookup.x[x].cell;
                let tx = lookup.x[x].fraction;
                let master_uv = interpolate_texcoord(&mesh.master, mesh.width, row, column, tx, ty);
                let slave_uv = interpolate_texcoord(&mesh.slave, mesh.width, row, column, tx, ty);
                let pixel = x * CHANNELS..(x + 1) * CHANNELS;
                if uv_inside(slave_uv) {
                    let mut sampled = sample_rgba16_float_normalized(slave, slave_uv.u, slave_uv.v);
                    sampled[3] = sample_mask_linear(&masks.camera_1_slave, slave_uv.u, slave_uv.v);
                    write_bgra8(&sampled, &mut upper_row[pixel.clone()]);
                }
                if uv_inside(master_uv) {
                    let mut sampled =
                        sample_rgba16_float_normalized(master, master_uv.u, master_uv.v);
                    sampled[3] =
                        sample_mask_linear(&masks.camera_0_master, master_uv.u, master_uv.v);
                    write_bgra8(&sampled, &mut lower_row[pixel]);
                }
            }
        },
    );
    Ok(PanoRectBgra8Pair {
        upper: to_image_buffer(upper),
        lower: to_image_buffer(lower),
    })
}

fn allocate_rgba16_pair(width: usize, height: usize) -> Result<Rgba16WarpedPair> {
    Ok(Rgba16WarpedPair {
        upper: Rgba16Buffer::allocate(width, height)?,
        lower: Rgba16Buffer::allocate(width, height)?,
    })
}

/// 条件 16UI 实验路径：复现 CPU mask fragment 的两张 uint16 MRT。
///
/// camera 0/master 写 lower，camera 1/slave 写 upper；RGB 用同一插值 UV 采原始 ushort，
/// alpha 单独取默认 mask.r，绝不预乘 RGB。该 API 不代表 ordinary Main10 默认的
/// half→BGRA8 数值链。
///
/// # Errors
///
/// 输入视图非法时透传其校验错误；remap 的尺寸或点数不一致时返回
/// [`ErrorCode::InvalidArgument`]。
pub fn render_pano_rect_cpu_remap_rgba16(
    master: &Rgba16Span<'_>,
    slave: &Rgba16Span<'_>,
    remap: &PanoRectCpuRemap,
) -> Result<Rgba16WarpedPair> {
    master.validate()?;
    slave.validate()?;
    validate_remap(remap, "PanoRect CPU remap 的输出尺寸或点数不一致")?;
    let mut output = allocate_rgba16_pair(remap.output_width, remap.output_height)?;
    let width = remap.output_width;
    for_each_rgba16_row_pair(
        &mut output,
        remap.output_height,
        |y, upper_row, lower_row| {
            for x in 0..width {
                let point = remap.points[y * width + x];
                let pixel = x * CHANNELS..(x + 1) * CHANNELS;
                if (point.valid & SLAVE_VALID) != 0 {
                    let upper = &mut upper_row[pixel.clone()];
                    sample_rgba16_normalized(slave, point.slave_u, point.slave_v, upper);
                    upper[3] = alpha_to_u16(point.slave_alpha);
                }
                if (point.valid & MASTER_VALID) != 0 {
                    let lower = &mut lower_row[pixel];
                    sample_rgba16_normalized(master, point.master_u, point.master_v, lower);
                    lower[3] = alpha_to_u16(point.master_alpha);
                }
            }
        },
    );
    Ok(output)
}

/// 面向 8K 条件 16UI 实验链的融合入口。
///
/// 每个输出像素只遍历一次，在同一热循环内完成 triangle-strip UV 插值、两张 sRGB mask
/// 采样和两眼 RGBA16 采样。它不分配每像素 remap（8K 时约 0.8 GiB），且按互不重叠的
/// 输出行并行写入；同一输入在不同 worker 调度下仍得到逐像素确定的结果。masks 应由
/// 调用方在视频开始时加载一次并跨帧复用。
///
/// # Errors
///
/// 输入视图非法时透传其校验错误；网格、遮罩或输出尺寸不一致时返回
/// [`ErrorCode::InvalidArgument`] / [`ErrorCode::OutOfBounds`]。
pub fn render_pano_rect_cpu_mesh_rgba16(
    mesh: &EisDualCameraCpuMesh,
    masks: &PanoRectMaskPair,
    output_width: usize,
    output_height: usize,
    master: &Rgba16Span<'_>,
    slave: &Rgba16Span<'_>,
) -> Result<Rgba16WarpedPair> {
    master.validate()?;
    slave.validate()?;
    validate_mesh_and_output(mesh, output_width, output_height)?;
    validate_masks(masks)?;
    let lookup = build_raster_lookup(mesh.width, mesh.height, output_width, output_height)?;
    let mut output = allocate_rgba16_pair(output_width, output_height)?;
    for_each_rgba16_row_pair(&mut output, output_height, |y, upper_row, lower_row| {
        let row = lookup.y[y].cell;
        let ty = lookup.y[y].fraction;
        for x in 0..output_width {
            let column = lookup.x[x].cell;
            let tx = lookup.x[x].fraction;
            let master_uv = interpolate_texcoord(&mesh.master, mesh.width, row, column, tx, ty);
            let slave_uv = interpolate_texcoord(&mesh.slave, mesh.width, row, column, tx, ty);
            let pixel = x * CHANNELS..(x + 1) * CHANNELS;
            if uv_inside(slave_uv) {
                let upper = &mut upper_row[pixel.clone()];
                sample_rgba16_normalized(slave, slave_uv.u, slave_uv.v, upper);
                upper[3] = alpha_to_u16(sample_mask_linear(
                    &masks.camera_1_slave,
                    slave_uv.u,
                    slave_uv.v,
                ));
            }
            if uv_inside(master_uv) {
                let lower = &mut lower_row[pixel];
                sample_rgba16_normalized(master, master_uv.u, master_uv.v, lower);
                lower[3] = alpha_to_u16(sample_mask_linear(
                    &masks.camera_0_master,
                    master_uv.u,
                    master_uv.v,
                ));
            }
        }
    });
    Ok(output)
}

/// Apple GPU 光栅子在这个 triangle-strip 上产生的 varying 比直接 CPU 重心插值低一个
/// 16-bit 子像素级。真实 4x4 metallib oracle 在 raw 和 seam 两个分支都能观察到该差值，
/// 因此统一在采样 V 上保留。
const METAL_RASTER_SUBPIXEL: f32 = 1.0 / 65536.0;

/// texCoord02 的网格属性与 clip-space 是同一个规则平面，fragment 像素中心可直接写成该
/// 归一坐标。若再走 float triangle 插值，lower/upper 恰落像素中心时会产生伪 ULP，与真实
/// rasterizer 的严格分支结果不一致。
#[expect(
    clippy::cast_precision_loss,
    reason = "像素坐标按 C++ 的 static_cast<float> 转换"
)]
fn model_position(x: usize, y: usize, width: usize, height: usize) -> PanoMeshTexCoord {
    PanoMeshTexCoord {
        u: (x as f32 + 0.5) / width as f32,
        v: (y as f32 + 0.5) / height as f32,
    }
}

/// 中央 seam 的采样 v。
///
/// Metal 光栅插值在正好落到 seam texel 边界时从边界下侧到达。真实 metallib 的 4x4 探针
/// 把 v=.75 量化到下一个 16-bit 子像素步，故在 CPU 侧显式保留这一级光栅精度。interior
/// oracle 需要一个 16-bit 子像素补偿；但归一坐标恰为 0/1 时 sampler clamp 会精确落在
/// 端点，不能把 0 推成越界黑或把 1 错混入倒数第二行。
fn seam_v(model_v: f32, stitch_width: f32) -> f32 {
    let exact_seam_v = (model_v - 0.5) / stitch_width + 0.5;
    if exact_seam_v > 0.0 && exact_seam_v < 1.0 {
        exact_seam_v - METAL_RASTER_SUBPIXEL
    } else {
        exact_seam_v
    }
}

fn validate_stitch_width(stitch_width: f32, message: &str) -> Status {
    if !stitch_width.is_finite() || !greater_than_zero(stitch_width) || stitch_width > 1.0 {
        return Err(invalid_argument(message));
    }
    Ok(())
}

/// 条件 16UI 实验路径：复现 eisCylinderPass 的 ushort 采样。
///
/// cylinder framebuffer 顶部使用 colorTexture0/texCoord01（slave/Camera01），底部使用
/// colorTexture1/texCoord00（master/Camera00），中央区域把 modelPosition.y 按
/// `stitch_width` 归一化后采样 `stitched_seam`。texCoord02/顶点方向、严格 `<`/`>` 分支、
/// 越界黑色不透明、normalized bilinear 与 uint16 向零转换均按
/// rectEisCpuCylinder16UISamplingShader 保留。
///
/// 本入口对应 colorAdjust=0、`enable_gamma=0` 的基础 fragment。产品的 cpst/sgGamma 可选
/// 颜色校正需要额外浮点纹理，不能静默用近似值代替。
///
/// # Errors
///
/// 输入视图非法时透传其校验错误；网格或输出尺寸不一致、`stitch_width` 不在 `(0,1]`、
/// seam 宽度不等于输出宽度、`EffectControl` 非法时返回 [`ErrorCode::InvalidArgument`]
/// 或 [`ErrorCode::OutOfBounds`]。
pub fn render_eis_cpu_cylinder_rgba16(
    mesh: &EisDualCameraCpuMesh,
    color_texture_0_slave: &Rgba16Span<'_>,
    color_texture_1_master: &Rgba16Span<'_>,
    stitched_seam: &Rgba16Span<'_>,
    output_width: usize,
    output_height: usize,
    options: &EisCpuCylinderOptions,
) -> Result<Rgba16Buffer> {
    color_texture_0_slave.validate()?;
    color_texture_1_master.validate()?;
    stitched_seam.validate()?;
    validate_mesh_and_output(mesh, output_width, output_height)?;
    validate_stitch_width(
        options.stitch_width,
        "eisCylinderPass 的 stitch_width 必须位于 (0,1]",
    )?;
    if stitched_seam.width != output_width {
        return Err(invalid_argument(
            "eisCylinderPass 的 seam 宽度必须与输出宽度一致",
        ));
    }
    let texture_scale =
        validate_cylinder_effect_control(options.effect_control, "eisCylinderPass")?;
    let lookup = build_raster_lookup(mesh.width, mesh.height, output_width, output_height)?;
    let mut output = Rgba16Buffer::allocate(output_width, output_height)?;
    let half_stitch_width = options.stitch_width * 0.5;
    let lower_boundary = 0.5 - half_stitch_width;
    let upper_boundary = 0.5 + half_stitch_width;

    parallel_for_each_row_mut(
        &mut output.pixels,
        output_width * CHANNELS,
        output_height,
        |y, row_pixels| {
            let row = lookup.y[y].cell;
            let ty = lookup.y[y].fraction;
            for x in 0..output_width {
                let column = lookup.x[x].cell;
                let tx = lookup.x[x].fraction;
                let model = model_position(x, y, output_width, output_height);
                let destination = &mut row_pixels[x * CHANNELS..(x + 1) * CHANNELS];
                if model.v < lower_boundary {
                    // framebuffer 顶部：colorTexture0 + texCoordinate01。产品 Camera01 是
                    // slave 的活动网格。
                    let mut uv = interpolate_texcoord(&mesh.slave, mesh.width, row, column, tx, ty);
                    uv.v -= METAL_RASTER_SUBPIXEL;
                    let uv = apply_cylinder_padding(uv, texture_scale);
                    sample_rgba16_cylinder_shader(color_texture_0_slave, uv.u, uv.v, destination);
                } else if model.v > upper_boundary {
                    // framebuffer 底部：colorTexture1 + texCoordinate00。产品 Camera00 是
                    // master 的活动网格。
                    let mut uv =
                        interpolate_texcoord(&mesh.master, mesh.width, row, column, tx, ty);
                    uv.v -= METAL_RASTER_SUBPIXEL;
                    let uv = apply_cylinder_padding(uv, texture_scale);
                    sample_rgba16_cylinder_shader(color_texture_1_master, uv.u, uv.v, destination);
                } else {
                    sample_rgba16_cylinder_shader(
                        stitched_seam,
                        model.u,
                        seam_v(model.v, options.stitch_width),
                        destination,
                    );
                }
            }
        },
    );
    Ok(output)
}

/// `ImageSpan` 与 `View` 描述同一件事，只是一个带 `ImageDescriptor`、一个带像素格式。
/// 转换在这里做一次，而不是让公开签名泄漏内部类型。
fn view_from_image_span<'a>(span: &ImageSpan<'a>) -> View<'a> {
    View {
        data: span.data,
        width: span.descriptor.width as usize,
        height: span.descriptor.height as usize,
        row_stride: span.row_stride,
        format: span.descriptor.channels,
    }
}

#[expect(clippy::too_many_arguments, reason = "两个公开重载共用的实现")]
#[expect(
    clippy::cast_precision_loss,
    reason = "alpha 高度与源图高度按 C++ 的 static_cast<float> 转换"
)]
fn render_eis_cpu_cylinder_rgba16_float_impl(
    mesh: &EisDualCameraCpuMesh,
    color_texture_0_slave: &Rgba16FloatSpan<'_>,
    color_texture_1_master: &Rgba16FloatSpan<'_>,
    stitched_seam_bgra8: &View<'_>,
    output_width: usize,
    output_height: usize,
    cpst: Option<&AiSepCpstPayload>,
    options: &EisCpuCylinderOptions,
) -> Result<Rgba16FloatBuffer> {
    color_texture_0_slave.validate()?;
    color_texture_1_master.validate()?;
    stitched_seam_bgra8.validate()?;
    if stitched_seam_bgra8.format != ChannelOrder::Bgra {
        return Err(invalid_argument(
            "ordinary eisCylinderPass 的 AI seam 必须是 BGRA8Unorm",
        ));
    }
    validate_mesh_and_output(mesh, output_width, output_height)?;
    validate_stitch_width(
        options.stitch_width,
        "ordinary eisCylinderPass 的 stitch_width 必须位于 (0,1]",
    )?;
    let texture_scale =
        validate_cylinder_effect_control(options.effect_control, "ordinary eisCylinderPass")?;
    if let Some(cpst) = cpst {
        cpst.validate()?;
        if cpst.factor_width != stitched_seam_bgra8.width {
            return Err(invalid_argument(
                "ordinary cylinder CPST factor 宽度必须等于 seam 宽度",
            ));
        }
        if color_texture_0_slave.height != color_texture_1_master.height {
            return Err(invalid_argument(
                "ordinary cylinder CPST 要求两眼原图高度一致",
            ));
        }
        let source_height = color_texture_0_slave.height;
        if cpst.ext_alpha_h.unsigned_abs() as usize > source_height
            || cpst.edge_ext_alpha_h.unsigned_abs() as usize > source_height
        {
            return Err(invalid_argument(
                "ordinary cylinder CPST alpha 高度超过原图高度",
            ));
        }
    }

    let lookup = build_raster_lookup(mesh.width, mesh.height, output_width, output_height)?;
    let mut output = Rgba16FloatBuffer::allocate(output_width, output_height)?;
    let half_stitch_width = options.stitch_width * 0.5;
    let lower_boundary = 0.5 - half_stitch_width;
    let upper_boundary = 0.5 + half_stitch_width;
    let source_height = color_texture_0_slave.height as f32;
    let ext_alpha_ratio = cpst.map_or(0.0, |cpst| cpst.ext_alpha_h as f32 / source_height);
    let edge_ext_alpha_ratio =
        cpst.map_or(0.0, |cpst| cpst.edge_ext_alpha_h as f32 / source_height);

    parallel_for_each_row_mut(
        &mut output.half_bits,
        output_width * CHANNELS,
        output_height,
        |y, row_bits| {
            let row = lookup.y[y].cell;
            let ty = lookup.y[y].fraction;
            for x in 0..output_width {
                let column = lookup.x[x].cell;
                let tx = lookup.x[x].fraction;
                // 与 16UI 路径使用同一个 texCoord02 像素中心；raw/seam 分支与 CPST 分支
                // 必须读取同一 model.v，不能只给其中一条减 eps。
                let model = model_position(x, y, output_width, output_height);
                let mut sampled = if model.v < lower_boundary {
                    let mut uv = interpolate_texcoord(&mesh.slave, mesh.width, row, column, tx, ty);
                    uv.v -= METAL_RASTER_SUBPIXEL;
                    let uv = apply_cylinder_padding(uv, texture_scale);
                    sample_rgba16_float_cylinder_shader(color_texture_0_slave, uv.u, uv.v)
                } else if model.v > upper_boundary {
                    let mut uv =
                        interpolate_texcoord(&mesh.master, mesh.width, row, column, tx, ty);
                    uv.v -= METAL_RASTER_SUBPIXEL;
                    let uv = apply_cylinder_padding(uv, texture_scale);
                    sample_rgba16_float_cylinder_shader(color_texture_1_master, uv.u, uv.v)
                } else {
                    sample_bgra8_normalized(
                        stitched_seam_bgra8,
                        model.u,
                        seam_v(model.v, options.stitch_width),
                    )
                };

                // CPST 分支直接比较 texCoordinate02.y。边界探针确认像素中心正好等于
                // lower/upper 时严格区间不执行校正，因此这里不能套原图/seam 采样路径的
                // 16-bit 子像素补偿。
                let cpst_model_v = model.v;
                if let Some(cpst) = cpst {
                    if cpst_model_v > upper_boundary
                        && cpst_model_v < upper_boundary + ext_alpha_ratio
                    {
                        // AIR 的正 Y 侧：texture1 factor、texture2.R alpha；edge 对应
                        // texture5 与 texture6.R。
                        let alpha_position =
                            1.0 - (cpst_model_v - upper_boundary) / ext_alpha_ratio;
                        let apply_edge = edge_ext_alpha_ratio > 0.0
                            && cpst_model_v < upper_boundary + edge_ext_alpha_ratio;
                        let edge_alpha_position = if apply_edge {
                            1.0 - (cpst_model_v - upper_boundary) / edge_ext_alpha_ratio
                        } else {
                            0.0
                        };
                        let channels = CylinderCpstChannels {
                            y: &cpst.y01,
                            cr: &cpst.cr01,
                            cb: &cpst.cb01,
                            alpha: &cpst.alpha00,
                            edge_y: &cpst.edge_y_01,
                            edge_cr: &cpst.edge_cr_01,
                            edge_cb: &cpst.edge_cb_01,
                            edge_alpha: &cpst.edge_alpha_00,
                        };
                        apply_cylinder_cpst_color_adjust(
                            &mut sampled,
                            model.u,
                            alpha_position,
                            &channels,
                            apply_edge,
                            edge_alpha_position,
                        );
                    } else if cpst_model_v > lower_boundary - ext_alpha_ratio
                        && cpst_model_v < lower_boundary
                    {
                        // AIR 的负 Y 侧：texture0 factor、texture2.G alpha；edge 对应
                        // texture4 与 texture6.G。两侧 alpha 纹理的横向方向不同，此处
                        // 必须保留 shader 的 1-(v-start)/h。
                        let alpha_position = 1.0
                            - (cpst_model_v - (lower_boundary - ext_alpha_ratio)) / ext_alpha_ratio;
                        let apply_edge = edge_ext_alpha_ratio > 0.0
                            && cpst_model_v > lower_boundary - edge_ext_alpha_ratio;
                        let edge_alpha_position = if apply_edge {
                            1.0 - (cpst_model_v - (lower_boundary - edge_ext_alpha_ratio))
                                / edge_ext_alpha_ratio
                        } else {
                            0.0
                        };
                        let channels = CylinderCpstChannels {
                            y: &cpst.y00,
                            cr: &cpst.cr00,
                            cb: &cpst.cb00,
                            alpha: &cpst.alpha01,
                            edge_y: &cpst.edge_y_00,
                            edge_cr: &cpst.edge_cr_00,
                            edge_cb: &cpst.edge_cb_00,
                            edge_alpha: &cpst.edge_alpha_01,
                        };
                        apply_cylinder_cpst_color_adjust(
                            &mut sampled,
                            model.u,
                            alpha_position,
                            &channels,
                            apply_edge,
                            edge_alpha_position,
                        );
                    }
                }
                // fragment 在 float32 域返回，RGBA16Float attachment 最后收窄。
                write_rgba16_float(&sampled, &mut row_bits[x * CHANNELS..(x + 1) * CHANNELS]);
            }
        },
    );
    Ok(output)
}

/// ordinary Main10 的基础 cylinder。
///
/// 两眼原图是 RGBA16Float，中央 AI seam 是 `DualStitcher` 输出的 `BGRA8Unorm`；fragment
/// 以 float32 计算并写回 RGBA16Float。几何、纹理顺序、分支边界与
/// [`render_eis_cpu_cylinder_rgba16`] 共用，但不会将 half 位型当作 ushort 归一化，也不会
/// 把 BGRA8 seam 人工升位成 RGBA16。本入口只覆盖 colorAdjust=0 且不绑定 sgGamma 的
/// 基础分支。
///
/// # Errors
///
/// 输入视图非法时透传其校验错误；seam 不是 BGRA8、网格或输出尺寸不一致、
/// `stitch_width` 不在 `(0,1]`、`EffectControl` 非法时返回
/// [`ErrorCode::InvalidArgument`] 或 [`ErrorCode::OutOfBounds`]。
pub fn render_eis_cpu_cylinder_rgba16_float(
    mesh: &EisDualCameraCpuMesh,
    color_texture_0_slave: &Rgba16FloatSpan<'_>,
    color_texture_1_master: &Rgba16FloatSpan<'_>,
    stitched_seam_bgra8: &ImageSpan<'_>,
    output_width: usize,
    output_height: usize,
    options: &EisCpuCylinderOptions,
) -> Result<Rgba16FloatBuffer> {
    render_eis_cpu_cylinder_rgba16_float_impl(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        &view_from_image_span(stitched_seam_bgra8),
        output_width,
        output_height,
        None,
        options,
    )
}

/// ordinary Main10 的 colorAdjust=1 版本（C++ 中是同名重载）。
///
/// `cpst` 是同一帧 `PISFlowAi_Sep` `getCpstFactorsResult` 的完整读回；函数按正式 7 张
/// float 纹理布局复现 rectEisCpuCylinderSamplingShader：
///
/// 0/1 factor YCrCb，2 alpha 双通道，3 mean-gray 双通道，4/5 edge factor YCrCb，6
/// edge-alpha 双通道。
///
/// modelPosition.x 先归一为横向 posx。按 framebuffer v=0 在顶、v=1 在底：顶侧
/// `lower-ext<v<lower` 使用 factor00(y00/cr00/cb00)、alpha01/G 与 edge
/// factor00/edge-alpha01/G；底侧 `upper<v<upper+ext` 使用 factor01(y01/cr01/cb01)、
/// alpha00/R 与 edge factor01/edge-alpha00/R。这里刻意使用 CPST key/slot 名，不把它再
/// 解释为物理 Camera00/01，避免与顶部原图 slave/Camera01 的纹理顺序混淆。mean-gray
/// 虽未被该 fragment 读取，仍作为正式纹理 3 严格校验，防止残缺 payload 被误认为可用。
/// 该版本不启用可选 sgGamma；gamma 是另一条独立开关。
///
/// # Errors
///
/// 同 [`render_eis_cpu_cylinder_rgba16_float`]；另外 CPST 自校验失败、factor 宽度不等于
/// seam 宽度、两眼高度不一致或 alpha 高度超过原图高度时返回
/// [`ErrorCode::InvalidArgument`]。
#[expect(clippy::too_many_arguments, reason = "与 C++ 公开接口逐项对应")]
pub fn render_eis_cpu_cylinder_rgba16_float_cpst(
    mesh: &EisDualCameraCpuMesh,
    color_texture_0_slave: &Rgba16FloatSpan<'_>,
    color_texture_1_master: &Rgba16FloatSpan<'_>,
    stitched_seam_bgra8: &ImageSpan<'_>,
    output_width: usize,
    output_height: usize,
    cpst: &AiSepCpstPayload,
    options: &EisCpuCylinderOptions,
) -> Result<Rgba16FloatBuffer> {
    render_eis_cpu_cylinder_rgba16_float_impl(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        &view_from_image_span(stitched_seam_bgra8),
        output_width,
        output_height,
        Some(cpst),
        options,
    )
}
