// SPDX-License-Identifier: LicenseRef-Proprietary

//! `FT_DeNoise` 导出视频降噪参数表解密、解析、多维插值与盲噪声估计（1:1 对齐 DJI Studio）。
//!
//! 零外部依赖实现：
//! - `DenoiseLevel`（`Off` / `Light` / `Basic`）枚举与 CLI/UI 编解码；
//! - 标准 `AES-128-ECB`（密钥 `"2b3e96e33b801b52"`）+ `PKCS#7` 解密及轻量 JSON 解析器，支持可选外部 `FT_DeNoise/*.bin` 目录覆盖；
//! - 默认直接采用 [`crate::denoise_tables`] 内嵌的 `10.1.0` / `53.0.0` 全套参数表；
//! - `MetaPara`、`LightSuperparameters` 与 `Superparameters` 的 `ISO × ADRC × FOV × eyez` 多维线性插值；
//! - 元数据缺失时的 `blind_noise_estimation` 四分之一分辨率拉普拉斯盲噪估计回退。

use std::path::Path;

use crate::denoise_tables::{
    BasicMulTable, BasicPresetBundle, BasicSpeDrcEntry, KfCommonTable, LightKfTable,
    LightMulTable, LightPresetBundle, LightSpeDrcEntry, NrSettingTable, TplDrcEntry,
    embedded_basic_preset, embedded_light_preset,
};

/// `FT_DeNoise` 外部 `.bin` 参数文件的 `AES-128-ECB` 密钥。
pub const FT_DENOISE_AES128_KEY: [u8; 16] = *b"2b3e96e33b801b52";

/// 视频导出降噪档位（对齐 DJI Studio 导出面板：关闭 / 轻度 / 标准）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DenoiseLevel {
    /// 关闭降噪（`0`）。
    #[default]
    Off = 0,
    /// 轻度降噪（`1`，`LightSpatialDenoiserOpt` + `LightTemporalDenoiserOpt`）。
    Light = 1,
    /// 标准降噪（`2`，`Denoiser_V01_GpuOpt` 多尺度 NLM + `TVDenoiserGpuOpt` 卡尔曼时域滤波）。
    Basic = 2,
}

impl DenoiseLevel {
    /// 从 `u8` 编码还原（未知值安全回退为 `Off`）。
    #[must_use]
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Light,
            2 => Self::Basic,
            _ => Self::Off,
        }
    }

    /// 转为 `u8` 编码（供 FFI / IPC 使用）。
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// 解析 CLI 参数（支持 `off|light|basic` 及常见别名，大小写不敏感）。
    #[must_use]
    pub fn parse_cli(text: &str) -> Option<Self> {
        let s = text.trim();
        if s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("none")
            || s.eq_ignore_ascii_case("false")
            || s == "0"
        {
            Some(Self::Off)
        } else if s.eq_ignore_ascii_case("light")
            || s.eq_ignore_ascii_case("low")
            || s == "1"
        {
            Some(Self::Light)
        } else if s.eq_ignore_ascii_case("basic")
            || s.eq_ignore_ascii_case("standard")
            || s.eq_ignore_ascii_case("normal")
            || s.eq_ignore_ascii_case("medium")
            || s == "2"
        {
            Some(Self::Basic)
        } else {
            None
        }
    }

    /// 规范化 CLI 字符串。
    #[must_use]
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Light => "light",
            Self::Basic => "basic",
        }
    }

    /// 面向中文 UI 的展示标签。
    #[must_use]
    pub const fn display_zh(self) -> &'static str {
        match self {
            Self::Off => "关闭",
            Self::Light => "轻度",
            Self::Basic => "标准",
        }
    }
}

/// 单帧降噪超参解算所需的相机与视口输入（对应 DJI Studio `MetaPara`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseMetaInput {
    /// 机型 `djmd` schema 名（如 `"oq101"`, `"oqb101"`, `"oq102"`, `"wab530"`）。
    pub product_schema: &'static str,
    /// 视频帧率（fps）。
    pub fps: f32,
    /// 输出画面宽度（像素）。
    pub res_width: u32,
    /// 机内逐帧感光度 `ISO`（缺失或 `<= 0` 时由调用方回退默认 `100` 或调用 [`blind_noise_estimation`]）。
    pub iso: f32,
    /// 机内逐帧 `ADRC` 动态范围增益（缺失或 `< 1` 时按 `1.0` 处理）。
    pub adrc_gain: f32,
    /// 当前帧取景视场角（度，全景直出时传 `60.0`）。
    pub fov_deg: f32,
    /// 当前帧球心偏移 / 畸变控制系数 `eyez`（全景直出或未设时传 `1.0`）。
    pub eyez: f32,
    /// 双鱼眼独立曝光标志（DJI Studio 导出固定为 `true`）。
    pub idp_exp: bool,
}

impl Default for DenoiseMetaInput {
    fn default() -> Self {
        Self {
            product_schema: "oq101",
            fps: 30.0,
            res_width: 3840,
            iso: 100.0,
            adrc_gain: 1.0,
            fov_deg: 60.0,
            eyez: 1.0,
            idp_exp: true,
        }
    }
}

/// 解算后的 `Light`（轻度）降噪单帧超参数（对应 `LightSuperparameters`）。
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct LightFrameParams {
    /// 是否启用空域降噪分支。
    pub snr_enable: bool,
    /// 是否启用时域降噪分支（`frame >= 20` 生效）。
    pub tnr_enable: bool,
    /// 粗尺度引导图降采样倍率（`8`）。
    pub spe_scales: u32,
    /// 结构张量相对半分辨率的额外降采样倍率（`2` -> 四分之一分辨率）。
    pub spe_edge_ratio: u32,
    /// 边缘估计是否读取原始输入帧 `tsrc`（`true`）而非时域滤波输出 `src`。
    pub spe_use_tfilter: bool,
    /// 四方向线性边缘搜索半长（`1..=4`）。
    pub spe_search_length: i32,
    /// 绿通道 1x 融合权重 9 段 LUT。
    pub cof_base_lut: [f32; 9],
    /// 红蓝通道 1x 融合基础权重。
    pub cof_base_uv: f32,
    /// 绿通道边缘保护系数。
    pub edge_protection: f32,
    /// 红蓝通道边缘保护系数。
    pub edge_protection_uv: f32,
    /// 线性搜索边缘检测阈值 9 段 LUT。
    pub edge_detect_thr_lut: [f32; 9],
    /// 边缘检测置信度衰减系数。
    pub edge_detect_cof: f32,
    /// 双边相似性权重下限。
    pub mini_sim: f32,
    /// 结构张量主特征值下限。
    pub sa_l1_min: f32,
    /// 结构张量次特征值阈值。
    pub sa_l2_min: f32,
    /// 结构张量各向异性比值阈值。
    pub sa_l1divl2: f32,
    /// 双边噪声底斜率 `p1`。
    pub p1: f32,
    /// 双边指数衰减 `p2`。
    pub p2: f32,
    /// 色度双边权重倍率。
    pub weight_uv_ratio: f32,

    /// 时域初始运动掩码标量 `r0`。
    pub tpl_r0: f32,
    /// 光流计算降采样倍率（`8`）。
    pub align_ratio: u32,
    /// 运动检测降采样倍率（`4`）。
    pub md_ratio: u32,
    /// 运动检测邻域半径（`1` -> `3x3`）。
    pub md_kernel: i32,
    /// 运动掩码是否执行形态学开运算（腐蚀+膨胀）。
    pub morph_enable: bool,
    /// 时域过程噪声 `q_y` 9 段 LUT。
    pub tpl_q_y: [f32; 9],
    /// 时域色度过程噪声 `q_uv` 9 段 LUT。
    pub tpl_q_uv: [f32; 9],
    /// 2D 空域混合最小权重 9 段 LUT。
    pub tpl_weight_2d_min: [f32; 9],
    /// 2D 空域混合最大权重 9 段 LUT。
    pub tpl_weight_2d_max: [f32; 9],
    /// 2D 色度最小权重倍率。
    pub tpl_weight_2d_min_uvratio: f32,
    /// 2D 色度最大权重倍率。
    pub tpl_weight_2d_max_uvratio: f32,
    /// 3D 时域融合最小权重 9 段 LUT。
    pub tpl_weight_3d_min: [f32; 9],
    /// 3D 时域融合最大权重 9 段 LUT。
    pub tpl_weight_3d_max: [f32; 9],
    /// 光流抑制低亮度阈值（`[0..255]`）。
    pub flow_adj_lowluma: f32,
    /// 光流抑制高亮度阈值（`[0..255]`）。
    pub flow_adj_highluma: f32,
    /// 光流抑制 L1 梯度阈值（`[0..255]`）。
    pub flow_adj_grad: f32,
    /// 光流抑制低 `Cr` 阈值（`[0..255]`）。
    pub flow_adj_lowu: f32,
    /// 光流抑制高 `Cr` 阈值（`[0..255]`）。
    pub flow_adj_highu: f32,
    /// 光流抑制低 `Cb` 阈值（`[0..255]`）。
    pub flow_adj_lowv: f32,
    /// 光流抑制高 `Cb` 阈值（`[0..255]`）。
    pub flow_adj_highv: f32,
    /// 光流抑制最大幅值 `|fx| + |fy|`。
    pub flow_adj_maxdir: f32,
    /// 光流平坦区域阻尼乘子。
    pub flow_adj_ratio: f32,
    /// 运动比值分段折线横坐标（递减 `[rx0, rx1, rx2, rx3]`）。
    pub tpl_ratiox: [f32; 4],
    /// 运动增益分段折线纵坐标（`[ry0, ry1, ry2, ry3]`）。
    pub tpl_ratioy: [f32; 4],
}

/// 解算后的 `Basic`（标准）降噪单帧超参数（对应 `Superparameters`）。
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct BasicFrameParams {
    /// 是否启用空域降噪分支。
    pub snr_enable: bool,
    /// 是否启用时域卡尔曼滤波分支（`frame >= 20` 生效）。
    pub tnr_enable: bool,
    /// 金字塔三级降采样倍率（`[16, 8, 2]`）。
    pub spe_scales: [u32; 3],
    /// 结构张量降采样倍率 `s1`（`4`）。
    pub spe_s1: u32,
    /// 边缘检测基础降采样倍率 `s2`（`2`）。
    pub spe_s2: u32,
    /// 是否在 `L0`（`1/16`）执行 NLM 预滤波。
    pub enable_pre_nlm: bool,
    /// NLM 搜索窗口半宽（`1` -> `3x3`）。
    pub nlm_search_half: i32,
    /// NLM 匹配块半宽（`1` -> `3x3`）。
    pub nlm_patch_half: i32,
    /// NLM 最小缩放下限。
    pub nlm_min_scale_value: f32,
    /// NLM 噪声标准差。
    pub nlm_sig_noise: f32,
    /// NLM 滤波强度 `h` 9 段 LUT。
    pub nlm_sig_h: [f32; 9],
    /// NLM 局部标准差折线横坐标 `[lut0..3]`。
    pub nlm_std_lut: [f32; 4],
    /// NLM sigma 倍率折线纵坐标 `[lut0..3]`。
    pub nlm_sigma_lut: [f32; 4],

    /// 边缘估计是否读取原始输入帧 `tsrc`。
    pub spe_use_tfilter: bool,
    /// 四方向线性边缘搜索半长。
    pub spe_search_length: i32,
    /// 线性搜索边缘检测阈值 9 段 LUT。
    pub edge_detect_thr_lut: [f32; 9],
    /// 边缘检测置信度衰减系数。
    pub edge_detect_cof: f32,
    /// 结构张量主特征值下限。
    pub sa_l1_min: f32,
    /// 结构张量次特征值上限。
    pub sa_l2_min: f32,
    /// 结构张量各向异性比值阈值。
    pub sa_l1divl2: f32,

    /// `L1 -> L2`（`4x`）亮度融合权重 9 段 LUT。
    pub scale_weight_4x: [f32; 9],
    /// `L1 -> L2`（`4x`）色度融合权重。
    pub scale_weight_uv_4x: f32,

    /// 空域预热阶段 `L2 -> L3`（`1x`）亮度融合权重 9 段 LUT。
    pub scale_weight_1x: [f32; 9],
    /// 空域预热阶段 `L2 -> L3`（`1x`）色度融合权重。
    pub scale_weight_uv_1x: f32,
    /// 空域预热阶段亮度边缘保护系数。
    pub edge_protection: f32,
    /// 空域预热阶段色度边缘保护系数。
    pub edge_protection_uv: f32,
    /// 空域预热阶段最小双边权重。
    pub mini_sim: f32,
    /// 空域预热阶段双边 `p1`。
    pub p1: f32,
    /// 空域预热阶段双边 `p2`。
    pub p2: f32,
    /// 空域预热阶段色度双边权重比。
    pub weight_uv_ratio: f32,

    /// 时域阶段 `L2 -> L3`（`1x`）亮度融合权重 9 段 LUT。
    pub scale_weight_t: [f32; 9],
    /// 时域阶段 `L2 -> L3`（`1x`）色度融合权重。
    pub scale_weight_uv_t: f32,
    /// 时域阶段亮度边缘保护系数。
    pub edge_protection_t: f32,
    /// 时域阶段色度边缘保护系数。
    pub edge_protection_uv_t: f32,
    /// 时域阶段最小双边权重。
    pub mini_sim_t: f32,
    /// 时域阶段双边 `p1_t`。
    pub p1_t: f32,
    /// 时域阶段双边 `p2_t`。
    pub p2_t: f32,
    /// 时域阶段色度双边权重比 `weight_uv_ratio_t`。
    pub weight_uv_ratio_t: f32,

    /// 卡尔曼观测噪声 `r0`。
    pub tpl_r0: f32,
    /// 运动检测降采样倍率（`2` -> 半分辨率）。
    pub md_ratio: u32,
    /// 卡尔曼亮度过程噪声 `q_y` 9 段 LUT。
    pub tpl_q_y: [f32; 9],
    /// 卡尔曼色度过程噪声 `q_uv` 9 段 LUT。
    pub tpl_q_uv: [f32; 9],
    /// 2D 空域混合最小权重 9 段 LUT。
    pub tpl_weight_2d_min: [f32; 9],
    /// 2D 空域混合最大权重 9 段 LUT。
    pub tpl_weight_2d_max: [f32; 9],
    /// 2D 色度最小权重倍率。
    pub tpl_weight_2d_min_uvratio: f32,
    /// 2D 色度最大权重倍率。
    pub tpl_weight_2d_max_uvratio: f32,
    /// 3D 卡尔曼更新最小权重 9 段 LUT。
    pub tpl_weight_3d_min: [f32; 9],
    /// 3D 卡尔曼更新最大权重 9 段 LUT。
    pub tpl_weight_3d_max: [f32; 9],
    /// 光流抑制低亮度阈值（`[0..255]`）。
    pub flow_adj_lowluma: f32,
    /// 光流抑制高亮度阈值（`[0..255]`）。
    pub flow_adj_highluma: f32,
    /// 光流抑制 L1 梯度阈值（`[0..255]`）。
    pub flow_adj_grad: f32,
    /// 光流抑制低 `Cr` 阈值（`[0..255]`）。
    pub flow_adj_lowu: f32,
    /// 光流抑制高 `Cr` 阈值（`[0..255]`）。
    pub flow_adj_highu: f32,
    /// 光流抑制低 `Cb` 阈值（`[0..255]`）。
    pub flow_adj_lowv: f32,
    /// 光流抑制高 `Cb` 阈值（`[0..255]`）。
    pub flow_adj_highv: f32,
    /// 光流抑制最大幅值 `|fx| + |fy|`。
    pub flow_adj_maxdir: f32,
    /// 光流平坦区域阻尼乘子。
    pub flow_adj_ratio: f32,
    /// 运动比值分段折线横坐标 `[rx0..3]`。
    pub tpl_ratiox: [f32; 4],
    /// 运动增益分段折线纵坐标 `[ry0..3]`。
    pub tpl_ratioy: [f32; 4],
}

/// 将 `product_schema` 映射为 `FT_DeNoise` 设备参数目录版本（`"wab530" -> "53.0.0"`，其余 `"10.1.0"`）。
#[must_use]
pub fn device_version_for_schema(product_schema: &str) -> &'static str {
    if product_schema == "wab530" {
        "53.0.0"
    } else {
        "10.1.0"
    }
}

/// 根据设备版本、视频帧率与输出宽度计算 `FT_DeNoise` 帧率分桶（`30` / `60` / `120`）。
#[must_use]
pub fn fps_bucket_for(device_version: &str, fps: f32, res_width: u32) -> i32 {
    let fps_i = if fps.is_finite() && fps > 0.0 {
        fps.round() as i32
    } else {
        30
    };
    if device_version == "53.0.0" {
        if fps_i <= 30 || res_width == 3000 {
            30
        } else if fps_i <= 100 {
            60
        } else {
            30
        }
    } else if fps_i <= 30 || res_width == 3840 {
        30
    } else if fps_i <= 90 {
        60
    } else if fps_i <= 240 {
        120
    } else {
        30
    }
}

/// 在四分之一分辨率 `[0..255]` 亮度/绿通道平面上执行盲噪声标准差估计并映射等效 `ISO`。
///
/// 1:1 对齐 DJI Studio `blind_noise_estimation`：使用 `3×3` 拉普拉斯算子
/// `[1, -2, 1; -2, 4, -2; 1, -2, 1]` 估计高频噪声平均绝对偏差 `esti_std = mean(|L|) * sqrt(pi/2) / 6`，
/// 再分段线性映射至 `[200, 8000]` 等效 ISO。
#[must_use]
pub fn blind_noise_estimation(quarter_luma_u8: &[u8], width: usize, height: usize) -> f32 {
    if width < 3 || height < 3 || quarter_luma_u8.len() < width.saturating_mul(height) {
        return 200.0;
    }
    let mut sum_abs: f64 = 0.0;
    let mut count: u64 = 0;
    for y in 1..(height - 1) {
        let r0 = (y - 1) * width;
        let r1 = y * width;
        let r2 = (y + 1) * width;
        for x in 1..(width - 1) {
            let c = i32::from(quarter_luma_u8[r1 + x]);
            if !(8..=245).contains(&c) {
                continue;
            }
            let lap = i32::from(quarter_luma_u8[r0 + x - 1])
                - 2 * i32::from(quarter_luma_u8[r0 + x])
                + i32::from(quarter_luma_u8[r0 + x + 1])
                - 2 * i32::from(quarter_luma_u8[r1 + x - 1])
                + 4 * c
                - 2 * i32::from(quarter_luma_u8[r1 + x + 1])
                + i32::from(quarter_luma_u8[r2 + x - 1])
                - 2 * i32::from(quarter_luma_u8[r2 + x])
                + i32::from(quarter_luma_u8[r2 + x + 1]);
            sum_abs += f64::from(lap.unsigned_abs());
            count += 1;
        }
    }
    if count == 0 {
        return 200.0;
    }
    // Immerkaer (1996) fast noise variance estimation: sqrt(pi / 2) / 6 ~= 0.20888568955
    let esti_std = ((sum_abs / (count as f64)) * 0.208_885_689_55) as f32;
    if esti_std < 0.3 {
        200.0
    } else if esti_std < 0.5 {
        200.0 + (esti_std - 0.3) * ((1600.0 - 200.0) / 0.2)
    } else if esti_std < 0.8 {
        1600.0 + (esti_std - 0.5) * ((8000.0 - 1600.0) / 0.3)
    } else {
        8000.0
    }
}

#[inline]
fn interp_f32(keys: &[f32], vals: &[f32], x: f32) -> f32 {
    let n = keys.len().min(vals.len());
    if n == 0 {
        return 0.0;
    }
    if n == 1 || x <= keys[0] {
        return vals[0];
    }
    if x >= keys[n - 1] {
        return vals[n - 1];
    }
    for i in 0..(n - 1) {
        if x >= keys[i] && x <= keys[i + 1] {
            let span = keys[i + 1] - keys[i];
            if span.abs() <= 1.0e-12 {
                return vals[i];
            }
            let t = (x - keys[i]) / span;
            return vals[i] + (vals[i + 1] - vals[i]) * t;
        }
    }
    vals[n - 1]
}

#[inline]
fn interp_i32(keys: &[f32], vals: &[i32], x: f32) -> i32 {
    let n = keys.len().min(vals.len());
    if n == 0 {
        return 0;
    }
    if n == 1 || x <= keys[0] {
        return vals[0];
    }
    if x >= keys[n - 1] {
        return vals[n - 1];
    }
    for i in 0..(n - 1) {
        if x >= keys[i] && x <= keys[i + 1] {
            let span = keys[i + 1] - keys[i];
            if span.abs() <= 1.0e-12 {
                return vals[i];
            }
            let t = (x - keys[i]) / span;
            return (vals[i] as f32 + (vals[i + 1] - vals[i]) as f32 * t).round() as i32;
        }
    }
    vals[n - 1]
}

fn interp_scalar_2d(
    iso_keys: &[f32; 7],
    drc_keys: &[f32; 3],
    arrs: [&[f32; 7]; 3],
    iso: f32,
    drc: f32,
) -> f32 {
    let by_drc = [
        interp_f32(iso_keys, arrs[0], iso),
        interp_f32(iso_keys, arrs[1], iso),
        interp_f32(iso_keys, arrs[2], iso),
    ];
    interp_f32(drc_keys, &by_drc, drc)
}

fn interp_lut9_1d(iso_keys: &[f32; 7], mat: &[[f32; 9]; 7], iso: f32) -> [f32; 9] {
    let mut out = [0.0_f32; 9];
    for (k, dst) in out.iter_mut().enumerate() {
        let col = [
            mat[0][k], mat[1][k], mat[2][k], mat[3][k], mat[4][k], mat[5][k], mat[6][k],
        ];
        *dst = interp_f32(iso_keys, &col, iso);
    }
    out
}

fn interp_lut9_2d(
    iso_keys: &[f32; 7],
    drc_keys: &[f32; 3],
    mats: [&[[f32; 9]; 7]; 3],
    iso: f32,
    drc: f32,
) -> [f32; 9] {
    let l0 = interp_lut9_1d(iso_keys, mats[0], iso);
    let l1 = interp_lut9_1d(iso_keys, mats[1], iso);
    let l2 = interp_lut9_1d(iso_keys, mats[2], iso);
    let mut out = [0.0_f32; 9];
    for k in 0..9 {
        out[k] = interp_f32(drc_keys, &[l0[k], l1[k], l2[k]], drc);
    }
    out
}

fn sanitize_meta(meta: &DenoiseMetaInput) -> (i32, f32, f32, f32, f32, f32) {
    let iso_i = if meta.iso.is_finite() && meta.iso >= 1.0 {
        meta.iso.round() as i32
    } else {
        100
    };
    let iso_f = iso_i as f32;
    let drc_i = if meta.adrc_gain.is_finite() {
        meta.adrc_gain as i32
    } else {
        1
    };
    let drc = if drc_i >= 1 { drc_i as f32 } else { 1.0 };
    let fov = if meta.fov_deg.is_finite() && meta.fov_deg > 0.0 {
        meta.fov_deg
    } else {
        60.0
    };
    let eyez = if meta.eyez.is_finite() && meta.eyez >= 0.0 {
        meta.eyez
    } else {
        1.0
    };
    let total_fov =
        (f64::from(fov) * (f64::from(eyez) - 1.0).exp()).clamp(15.0, 155.0) as f32;
    (iso_i, iso_f, drc, fov, eyez, total_fov)
}

/// 从给定 [`LightPresetBundle`] 与帧级 [`DenoiseMetaInput`] 插值计算单帧 `Light` 降噪超参数。
#[must_use]
pub fn resolve_light_params_from_bundle(
    bundle: &LightPresetBundle,
    meta: &DenoiseMetaInput,
    frame_index: u32,
) -> LightFrameParams {
    let nr = &bundle.nr_setting;
    let kf = &bundle.kf;
    let kc = &kf.common;
    let mul = &bundle.mul;
    let (iso_i, iso_f, drc, fov, eyez, total_fov) = sanitize_meta(meta);

    let mut snr_enable = nr.snr_enable;
    if (1..=nr.light_mode_iso_thr).contains(&iso_i)
        && drc > 0.0
        && drc <= nr.light_mode_drcgain_thr
    {
        snr_enable = false;
    }

    let drc_spe = [&mul.spe_drcgain[0], &mul.spe_drcgain[1], &mul.spe_drcgain[2]];
    let mut cof_base_lut = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_1x,
            &drc_spe[1].spe_scale_weight_1x,
            &drc_spe[2].spe_scale_weight_1x,
        ],
        iso_f,
        drc,
    );
    let mut cof_base_uv = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_uv_1x,
            &drc_spe[1].spe_scale_weight_uv_1x,
            &drc_spe[2].spe_scale_weight_uv_1x,
        ],
        iso_f,
        drc,
    );

    let spe_fov_r = interp_f32(&nr.fov_list, &mul.spe_fov_ratio, fov).max(0.1);
    let spe_dist_r = interp_f32(&nr.distortion_ctrl_list, &mul.spe_distortion_ctrl_ratio, eyez)
        .max(0.1);
    let spe_tfov_1x = interp_f32(&nr.fov_list, &mul.spe_totalfov_scaleweight_1x, total_fov)
        .max(0.1);
    let spe_idp_luma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &mul.spe_idp_exp_luma_ratio, iso_f)
    };
    let spe_idp_chroma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &mul.spe_idp_exp_chroma_ratio, iso_f)
    };
    for v in &mut cof_base_lut {
        *v = (*v * spe_idp_luma / spe_tfov_1x).clamp(0.0, 1.0);
    }
    cof_base_uv = (cof_base_uv * spe_idp_chroma / spe_tfov_1x).clamp(0.0, 1.0);

    let edge_protection = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_edge_protection,
            &drc_spe[1].spe_edge_protection,
            &drc_spe[2].spe_edge_protection,
        ],
        iso_f,
        drc,
    )
    .clamp(0.0, 1.0);
    let edge_protection_uv = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_edge_protection_uv,
            &drc_spe[1].spe_edge_protection_uv,
            &drc_spe[2].spe_edge_protection_uv,
        ],
        iso_f,
        drc,
    )
    .clamp(0.0, 1.0);
    let edge_detect_thr_lut = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_edge_detect_thr,
            &drc_spe[1].spe_edge_detect_thr,
            &drc_spe[2].spe_edge_detect_thr,
        ],
        iso_f,
        drc,
    );
    let edge_detect_cof = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_edge_detect_cof,
            &drc_spe[1].spe_edge_detect_cof,
            &drc_spe[2].spe_edge_detect_cof,
        ],
        iso_f,
        drc,
    )
    .clamp(0.0, 0.999);
    let mini_sim = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_mini_sim,
            &drc_spe[1].spe_mini_sim,
            &drc_spe[2].spe_mini_sim,
        ],
        iso_f,
        drc,
    );

    let p1 = interp_f32(&nr.iso_list, &mul.spe_scale_fusion_p1, iso_f);
    let p2 = interp_f32(&nr.iso_list, &mul.spe_scale_fusion_p2, iso_f) * spe_fov_r * spe_dist_r;

    let drc_tpl = [&kc.tpl_drcgain[0], &kc.tpl_drcgain[1], &kc.tpl_drcgain[2]];
    let mut tpl_q_y = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_tpl[0].tpl_q_y,
            &drc_tpl[1].tpl_q_y,
            &drc_tpl[2].tpl_q_y,
        ],
        iso_f,
        drc,
    );
    let mut tpl_q_uv = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_tpl[0].tpl_q_uv,
            &drc_tpl[1].tpl_q_uv,
            &drc_tpl[2].tpl_q_uv,
        ],
        iso_f,
        drc,
    );
    let tpl_fov_r = interp_f32(&nr.fov_list, &kc.tpl_fov_ratio, fov).max(0.05);
    let tpl_dist_r =
        interp_f32(&nr.distortion_ctrl_list, &kc.tpl_distortion_ctrl_ratio, eyez).max(0.05);
    let tpl_tfov_uv = interp_f32(&nr.fov_list, &kc.tpl_totalfov_uv_ratio, total_fov).max(0.05);
    let tpl_idp_luma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &kc.tpl_idp_exp_luma_ratio, iso_f)
    };
    let tpl_idp_chroma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &kc.tpl_idp_exp_chroma_ratio, iso_f)
    };
    let q_y_mul = tpl_fov_r * tpl_dist_r * tpl_idp_luma;
    let q_uv_mul = tpl_fov_r * tpl_dist_r * tpl_tfov_uv * tpl_idp_chroma;
    for v in &mut tpl_q_y {
        *v *= q_y_mul;
    }
    for v in &mut tpl_q_uv {
        *v *= q_uv_mul;
    }

    let align_arr = if frame_index % 2 == 1 {
        &kf.tpl_align_ratio_odd
    } else {
        &kf.tpl_align_ratio_even
    };
    let align_ratio = interp_i32(&nr.iso_list, align_arr, iso_f).max(1) as u32;
    let md_ratio = interp_i32(&nr.iso_list, &kc.tpl_md_ratio, iso_f).max(1) as u32;

    LightFrameParams {
        snr_enable,
        tnr_enable: nr.tnr_enable,
        spe_scales: mul.spe_scales.max(1) as u32,
        spe_edge_ratio: interp_i32(&nr.iso_list, &mul.spe_edge_ratio, iso_f).max(1) as u32,
        spe_use_tfilter: interp_i32(&nr.iso_list, &mul.spe_use_tfilter, iso_f) != 0,
        spe_search_length: interp_i32(&nr.iso_list, &mul.spe_search_length, iso_f).clamp(1, 8),
        cof_base_lut,
        cof_base_uv,
        edge_protection,
        edge_protection_uv,
        edge_detect_thr_lut,
        edge_detect_cof,
        mini_sim,
        sa_l1_min: interp_f32(&nr.iso_list, &mul.sa_l1_min, iso_f),
        sa_l2_min: interp_f32(&nr.iso_list, &mul.sa_l2_min, iso_f),
        sa_l1divl2: interp_f32(&nr.iso_list, &mul.sa_l1divl2, iso_f),
        p1,
        p2,
        weight_uv_ratio: interp_f32(&nr.iso_list, &mul.spe_weight_uv_ratio, iso_f),
        tpl_r0: interp_f32(&nr.iso_list, &kc.tpl_r0, iso_f).max(1.0e-4),
        align_ratio,
        md_ratio,
        md_kernel: interp_i32(&nr.iso_list, &kf.tpl_md_kernel, iso_f).clamp(1, 4),
        morph_enable: interp_i32(&nr.iso_list, &kf.tpl_morph_enable, iso_f) != 0,
        tpl_q_y,
        tpl_q_uv,
        tpl_weight_2d_min: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_2d_min,
                &drc_tpl[1].tpl_weight_2d_min,
                &drc_tpl[2].tpl_weight_2d_min,
            ],
            iso_f,
            drc,
        ),
        tpl_weight_2d_max: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_2d_max,
                &drc_tpl[1].tpl_weight_2d_max,
                &drc_tpl[2].tpl_weight_2d_max,
            ],
            iso_f,
            drc,
        ),
        tpl_weight_2d_min_uvratio: interp_f32(&nr.iso_list, &kc.tpl_weight_2d_min_uvratio, iso_f),
        tpl_weight_2d_max_uvratio: interp_f32(&nr.iso_list, &kc.tpl_weight_2d_max_uvratio, iso_f),
        tpl_weight_3d_min: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_3d_min,
                &drc_tpl[1].tpl_weight_3d_min,
                &drc_tpl[2].tpl_weight_3d_min,
            ],
            iso_f,
            drc,
        ),
        tpl_weight_3d_max: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_3d_max,
                &drc_tpl[1].tpl_weight_3d_max,
                &drc_tpl[2].tpl_weight_3d_max,
            ],
            iso_f,
            drc,
        ),
        flow_adj_lowluma: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_flow_adj_lowluma,
                &drc_tpl[1].tpl_flow_adj_lowluma,
                &drc_tpl[2].tpl_flow_adj_lowluma,
            ],
            iso_f,
            drc,
        ),
        flow_adj_highluma: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_flow_adj_highluma,
                &drc_tpl[1].tpl_flow_adj_highluma,
                &drc_tpl[2].tpl_flow_adj_highluma,
            ],
            iso_f,
            drc,
        ),
        flow_adj_grad: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_flow_adj_grad,
                &drc_tpl[1].tpl_flow_adj_grad,
                &drc_tpl[2].tpl_flow_adj_grad,
            ],
            iso_f,
            drc,
        ),
        flow_adj_lowu: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_lowu, iso_f),
        flow_adj_highu: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_highu, iso_f),
        flow_adj_lowv: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_lowv, iso_f),
        flow_adj_highv: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_highv, iso_f),
        flow_adj_maxdir: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_maxdir, iso_f),
        flow_adj_ratio: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_ratio, iso_f),
        tpl_ratiox: [
            interp_f32(&nr.iso_list, &kc.tpl_ratiox0, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratiox1, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratiox2, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratiox3, iso_f),
        ],
        tpl_ratioy: [
            interp_f32(&nr.iso_list, &kc.tpl_ratioy0, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratioy1, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratioy2, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratioy3, iso_f),
        ],
    }
}

/// 从给定 [`BasicPresetBundle`] 与帧级 [`DenoiseMetaInput`] 插值计算单帧 `Basic` 降噪超参数。
#[must_use]
pub fn resolve_basic_params_from_bundle(
    bundle: &BasicPresetBundle,
    meta: &DenoiseMetaInput,
) -> BasicFrameParams {
    let nr = &bundle.nr_setting;
    let kc = &bundle.kf;
    let mul = &bundle.mul;
    let (iso_i, iso_f, drc, fov, eyez, total_fov) = sanitize_meta(meta);

    let mut snr_enable = nr.snr_enable;
    if (1..=nr.light_mode_iso_thr).contains(&iso_i)
        && drc > 0.0
        && drc <= nr.light_mode_drcgain_thr
    {
        snr_enable = false;
    }

    let drc_spe = [&mul.spe_drcgain[0], &mul.spe_drcgain[1], &mul.spe_drcgain[2]];
    let nlm_sig_noise = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].nlm_sig_noise,
            &drc_spe[1].nlm_sig_noise,
            &drc_spe[2].nlm_sig_noise,
        ],
        iso_f,
        drc,
    );
    let nlm_sig_h = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].nlm_sig_h,
            &drc_spe[1].nlm_sig_h,
            &drc_spe[2].nlm_sig_h,
        ],
        iso_f,
        drc,
    );

    let mut scale_weight_4x = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_4x,
            &drc_spe[1].spe_scale_weight_4x,
            &drc_spe[2].spe_scale_weight_4x,
        ],
        iso_f,
        drc,
    );
    let mut scale_weight_uv_4x = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_uv_4x,
            &drc_spe[1].spe_scale_weight_uv_4x,
            &drc_spe[2].spe_scale_weight_uv_4x,
        ],
        iso_f,
        drc,
    );
    let mut scale_weight_1x = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_1x,
            &drc_spe[1].spe_scale_weight_1x,
            &drc_spe[2].spe_scale_weight_1x,
        ],
        iso_f,
        drc,
    );
    let mut scale_weight_uv_1x = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_uv_1x,
            &drc_spe[1].spe_scale_weight_uv_1x,
            &drc_spe[2].spe_scale_weight_uv_1x,
        ],
        iso_f,
        drc,
    );
    let mut scale_weight_t = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_t,
            &drc_spe[1].spe_scale_weight_t,
            &drc_spe[2].spe_scale_weight_t,
        ],
        iso_f,
        drc,
    );
    let mut scale_weight_uv_t = interp_scalar_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_spe[0].spe_scale_weight_uv_t,
            &drc_spe[1].spe_scale_weight_uv_t,
            &drc_spe[2].spe_scale_weight_uv_t,
        ],
        iso_f,
        drc,
    );

    let spe_fov_r = interp_f32(&nr.fov_list, &mul.spe_fov_ratio, fov).max(0.1);
    let spe_dist_r = interp_f32(&nr.distortion_ctrl_list, &mul.spe_distortion_ctrl_ratio, eyez)
        .max(0.1);
    let spe_tfov_4x = interp_f32(&nr.fov_list, &mul.spe_totalfov_scaleweight_4x, total_fov)
        .max(0.1);
    let spe_tfov_1x = interp_f32(&nr.fov_list, &mul.spe_totalfov_scaleweight_1x, total_fov)
        .max(0.1);
    let spe_tfov_t =
        interp_f32(&nr.fov_list, &mul.spe_totalfov_scaleweight_t, total_fov).max(0.1);
    let spe_idp_luma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &mul.spe_idp_exp_luma_ratio, iso_f)
    };
    let spe_idp_chroma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &mul.spe_idp_exp_chroma_ratio, iso_f)
    };
    for v in &mut scale_weight_4x {
        *v = (*v * spe_idp_luma / spe_tfov_4x).clamp(0.0, 1.0);
    }
    scale_weight_uv_4x = (scale_weight_uv_4x * spe_idp_chroma / spe_tfov_4x).clamp(0.0, 1.0);
    for v in &mut scale_weight_1x {
        *v = (*v * spe_idp_luma / spe_tfov_1x).clamp(0.0, 1.0);
    }
    scale_weight_uv_1x = (scale_weight_uv_1x * spe_idp_chroma / spe_tfov_1x).clamp(0.0, 1.0);
    for v in &mut scale_weight_t {
        *v = (*v * spe_idp_luma / spe_tfov_t).clamp(0.0, 1.0);
    }
    scale_weight_uv_t = (scale_weight_uv_t * spe_idp_chroma / spe_tfov_t).clamp(0.0, 1.0);

    let drc_tpl = [&kc.tpl_drcgain[0], &kc.tpl_drcgain[1], &kc.tpl_drcgain[2]];
    let mut tpl_q_y = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_tpl[0].tpl_q_y,
            &drc_tpl[1].tpl_q_y,
            &drc_tpl[2].tpl_q_y,
        ],
        iso_f,
        drc,
    );
    let mut tpl_q_uv = interp_lut9_2d(
        &nr.iso_list,
        &nr.drcgain_list,
        [
            &drc_tpl[0].tpl_q_uv,
            &drc_tpl[1].tpl_q_uv,
            &drc_tpl[2].tpl_q_uv,
        ],
        iso_f,
        drc,
    );
    let tpl_fov_r = interp_f32(&nr.fov_list, &kc.tpl_fov_ratio, fov).max(0.05);
    let tpl_dist_r =
        interp_f32(&nr.distortion_ctrl_list, &kc.tpl_distortion_ctrl_ratio, eyez).max(0.05);
    let tpl_tfov_uv = interp_f32(&nr.fov_list, &kc.tpl_totalfov_uv_ratio, total_fov).max(0.05);
    let tpl_idp_luma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &kc.tpl_idp_exp_luma_ratio, iso_f)
    };
    let tpl_idp_chroma = if meta.idp_exp {
        1.0
    } else {
        interp_f32(&nr.iso_list, &kc.tpl_idp_exp_chroma_ratio, iso_f)
    };
    let q_y_mul = tpl_fov_r * tpl_dist_r * tpl_idp_luma;
    let q_uv_mul = tpl_fov_r * tpl_dist_r * tpl_tfov_uv * tpl_idp_chroma;
    for v in &mut tpl_q_y {
        *v *= q_y_mul;
    }
    for v in &mut tpl_q_uv {
        *v *= q_uv_mul;
    }

    BasicFrameParams {
        snr_enable,
        tnr_enable: nr.tnr_enable,
        spe_scales: [
            mul.spe_scales[0].max(1) as u32,
            mul.spe_scales[1].max(1) as u32,
            mul.spe_scales[2].max(1) as u32,
        ],
        spe_s1: interp_i32(&nr.iso_list, &mul.spe_s1, iso_f).max(1) as u32,
        spe_s2: interp_i32(&nr.iso_list, &mul.spe_s2, iso_f).max(1) as u32,
        enable_pre_nlm: interp_i32(&nr.iso_list, &mul.spe_enable_pre_nlm, iso_f) != 0,
        nlm_search_half: interp_i32(&nr.iso_list, &mul.nlm_search_half, iso_f).clamp(1, 4),
        nlm_patch_half: interp_i32(&nr.iso_list, &mul.nlm_patch_half, iso_f).clamp(1, 4),
        nlm_min_scale_value: interp_f32(&nr.iso_list, &mul.nlm_min_scale_value, iso_f),
        nlm_sig_noise,
        nlm_sig_h,
        nlm_std_lut: [
            interp_f32(&nr.iso_list, &mul.nlm_std_lut0, iso_f),
            interp_f32(&nr.iso_list, &mul.nlm_std_lut1, iso_f),
            interp_f32(&nr.iso_list, &mul.nlm_std_lut2, iso_f),
            interp_f32(&nr.iso_list, &mul.nlm_std_lut3, iso_f),
        ],
        nlm_sigma_lut: [
            interp_f32(&nr.iso_list, &mul.nlm_sigma_lut0, iso_f),
            interp_f32(&nr.iso_list, &mul.nlm_sigma_lut1, iso_f),
            interp_f32(&nr.iso_list, &mul.nlm_sigma_lut2, iso_f),
            interp_f32(&nr.iso_list, &mul.nlm_sigma_lut3, iso_f),
        ],
        spe_use_tfilter: interp_i32(&nr.iso_list, &mul.spe_use_tfilter, iso_f) != 0,
        spe_search_length: interp_i32(&nr.iso_list, &mul.spe_search_length, iso_f).clamp(1, 8),
        edge_detect_thr_lut: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_edge_detect_thr,
                &drc_spe[1].spe_edge_detect_thr,
                &drc_spe[2].spe_edge_detect_thr,
            ],
            iso_f,
            drc,
        ),
        edge_detect_cof: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_edge_detect_cof,
                &drc_spe[1].spe_edge_detect_cof,
                &drc_spe[2].spe_edge_detect_cof,
            ],
            iso_f,
            drc,
        )
        .clamp(0.0, 0.999),
        sa_l1_min: interp_f32(&nr.iso_list, &mul.sa_l1_min, iso_f),
        sa_l2_min: interp_f32(&nr.iso_list, &mul.sa_l2_min, iso_f),
        sa_l1divl2: interp_f32(&nr.iso_list, &mul.sa_l1divl2, iso_f),
        scale_weight_4x,
        scale_weight_uv_4x,
        scale_weight_1x,
        scale_weight_uv_1x,
        edge_protection: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_edge_protection,
                &drc_spe[1].spe_edge_protection,
                &drc_spe[2].spe_edge_protection,
            ],
            iso_f,
            drc,
        )
        .clamp(0.0, 1.0),
        edge_protection_uv: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_edge_protection_uv,
                &drc_spe[1].spe_edge_protection_uv,
                &drc_spe[2].spe_edge_protection_uv,
            ],
            iso_f,
            drc,
        )
        .clamp(0.0, 1.0),
        mini_sim: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_mini_sim,
                &drc_spe[1].spe_mini_sim,
                &drc_spe[2].spe_mini_sim,
            ],
            iso_f,
            drc,
        ),
        p1: interp_f32(&nr.iso_list, &mul.spe_scale_fusion_p1, iso_f),
        p2: interp_f32(&nr.iso_list, &mul.spe_scale_fusion_p2, iso_f) * spe_fov_r * spe_dist_r,
        weight_uv_ratio: interp_f32(&nr.iso_list, &mul.spe_weight_uv_ratio, iso_f),
        scale_weight_t,
        scale_weight_uv_t,
        edge_protection_t: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_edge_protection_t,
                &drc_spe[1].spe_edge_protection_t,
                &drc_spe[2].spe_edge_protection_t,
            ],
            iso_f,
            drc,
        )
        .clamp(0.0, 1.0),
        edge_protection_uv_t: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_edge_protection_uv_t,
                &drc_spe[1].spe_edge_protection_uv_t,
                &drc_spe[2].spe_edge_protection_uv_t,
            ],
            iso_f,
            drc,
        )
        .clamp(0.0, 1.0),
        mini_sim_t: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_spe[0].spe_mini_sim_t,
                &drc_spe[1].spe_mini_sim_t,
                &drc_spe[2].spe_mini_sim_t,
            ],
            iso_f,
            drc,
        ),
        p1_t: interp_f32(&nr.iso_list, &mul.spe_scale_fusion_p1_t, iso_f),
        p2_t: interp_f32(&nr.iso_list, &mul.spe_scale_fusion_p2_t, iso_f) * spe_fov_r * spe_dist_r,
        weight_uv_ratio_t: interp_f32(&nr.iso_list, &mul.spe_weight_uv_ratio_t, iso_f),
        tpl_r0: interp_f32(&nr.iso_list, &kc.tpl_r0, iso_f).max(1.0e-4),
        md_ratio: interp_i32(&nr.iso_list, &kc.tpl_md_ratio, iso_f).max(1) as u32,
        tpl_q_y,
        tpl_q_uv,
        tpl_weight_2d_min: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_2d_min,
                &drc_tpl[1].tpl_weight_2d_min,
                &drc_tpl[2].tpl_weight_2d_min,
            ],
            iso_f,
            drc,
        ),
        tpl_weight_2d_max: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_2d_max,
                &drc_tpl[1].tpl_weight_2d_max,
                &drc_tpl[2].tpl_weight_2d_max,
            ],
            iso_f,
            drc,
        ),
        tpl_weight_2d_min_uvratio: interp_f32(&nr.iso_list, &kc.tpl_weight_2d_min_uvratio, iso_f),
        tpl_weight_2d_max_uvratio: interp_f32(&nr.iso_list, &kc.tpl_weight_2d_max_uvratio, iso_f),
        tpl_weight_3d_min: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_3d_min,
                &drc_tpl[1].tpl_weight_3d_min,
                &drc_tpl[2].tpl_weight_3d_min,
            ],
            iso_f,
            drc,
        ),
        tpl_weight_3d_max: interp_lut9_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_weight_3d_max,
                &drc_tpl[1].tpl_weight_3d_max,
                &drc_tpl[2].tpl_weight_3d_max,
            ],
            iso_f,
            drc,
        ),
        flow_adj_lowluma: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_flow_adj_lowluma,
                &drc_tpl[1].tpl_flow_adj_lowluma,
                &drc_tpl[2].tpl_flow_adj_lowluma,
            ],
            iso_f,
            drc,
        ),
        flow_adj_highluma: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_flow_adj_highluma,
                &drc_tpl[1].tpl_flow_adj_highluma,
                &drc_tpl[2].tpl_flow_adj_highluma,
            ],
            iso_f,
            drc,
        ),
        flow_adj_grad: interp_scalar_2d(
            &nr.iso_list,
            &nr.drcgain_list,
            [
                &drc_tpl[0].tpl_flow_adj_grad,
                &drc_tpl[1].tpl_flow_adj_grad,
                &drc_tpl[2].tpl_flow_adj_grad,
            ],
            iso_f,
            drc,
        ),
        flow_adj_lowu: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_lowu, iso_f),
        flow_adj_highu: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_highu, iso_f),
        flow_adj_lowv: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_lowv, iso_f),
        flow_adj_highv: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_highv, iso_f),
        flow_adj_maxdir: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_maxdir, iso_f),
        flow_adj_ratio: interp_f32(&nr.iso_list, &kc.tpl_flow_adj_ratio, iso_f),
        tpl_ratiox: [
            interp_f32(&nr.iso_list, &kc.tpl_ratiox0, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratiox1, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratiox2, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratiox3, iso_f),
        ],
        tpl_ratioy: [
            interp_f32(&nr.iso_list, &kc.tpl_ratioy0, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratioy1, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratioy2, iso_f),
            interp_f32(&nr.iso_list, &kc.tpl_ratioy3, iso_f),
        ],
    }
}

/// 解算单帧 `Light` 降噪超参数（优先尝试可选外部 `FT_DeNoise` 目录，否则使用内嵌参数表）。
#[must_use]
pub fn resolve_light_params(
    meta: &DenoiseMetaInput,
    frame_index: u32,
    external_ft_denoise_dir: Option<&Path>,
) -> LightFrameParams {
    let dev = device_version_for_schema(meta.product_schema);
    let bucket = fps_bucket_for(dev, meta.fps, meta.res_width);
    if let Some(dir) = external_ft_denoise_dir {
        if let Some(bundle) = load_external_light_preset(dir, dev, bucket) {
            return resolve_light_params_from_bundle(&bundle, meta, frame_index);
        }
    }
    let embedded = embedded_light_preset(dev, bucket);
    resolve_light_params_from_bundle(embedded, meta, frame_index)
}

/// 解算单帧 `Basic` 降噪超参数（优先尝试可选外部 `FT_DeNoise` 目录，否则使用内嵌参数表）。
#[must_use]
pub fn resolve_basic_params(
    meta: &DenoiseMetaInput,
    external_ft_denoise_dir: Option<&Path>,
) -> BasicFrameParams {
    let dev = device_version_for_schema(meta.product_schema);
    let bucket = fps_bucket_for(dev, meta.fps, meta.res_width);
    if let Some(dir) = external_ft_denoise_dir {
        if let Some(bundle) = load_external_basic_preset(dir, dev, bucket) {
            return resolve_basic_params_from_bundle(&bundle, meta);
        }
    }
    let embedded = embedded_basic_preset(dev, bucket);
    resolve_basic_params_from_bundle(embedded, meta)
}

// ============================================================================
// Pure-Rust AES-128-ECB + PKCS#7 Decryption & Minimal JSON Loader
// ============================================================================

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab,
    0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4,
    0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71,
    0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2,
    0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6,
    0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb,
    0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf, 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45,
    0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
    0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44,
    0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a,
    0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49,
    0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d,
    0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08, 0xba, 0x78, 0x25,
    0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e,
    0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1,
    0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb,
    0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7,
    0xfb, 0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde,
    0xe9, 0xcb, 0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42,
    0xfa, 0xc3, 0x4e, 0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49,
    0x6d, 0x8b, 0xd1, 0x25, 0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c,
    0xcc, 0x5d, 0x65, 0xb6, 0x92, 0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15,
    0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84, 0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7,
    0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06, 0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02,
    0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b, 0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc,
    0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73, 0x96, 0xac, 0x74, 0x22, 0xe7, 0xad,
    0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e, 0x47, 0xf1, 0x1a, 0x71, 0x1d,
    0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b, 0xfc, 0x56, 0x3e, 0x4b,
    0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4, 0x1f, 0xdd, 0xa8,
    0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f, 0x60, 0x51,
    0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef, 0xa0,
    0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c,
    0x7d,
];

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline]
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    p
}

fn aes128_expand_key(key: &[u8; 16]) -> [[u8; 16]; 11] {
    let mut rk = [[0u8; 16]; 11];
    rk[0] = *key;
    for r in 1..=10 {
        let prev = rk[r - 1];
        let mut t = [
            AES_SBOX[usize::from(prev[13])] ^ RCON[r - 1],
            AES_SBOX[usize::from(prev[14])],
            AES_SBOX[usize::from(prev[15])],
            AES_SBOX[usize::from(prev[12])],
        ];
        let mut cur = [0u8; 16];
        for col in 0..4 {
            for row in 0..4 {
                t[row] ^= prev[col * 4 + row];
                cur[col * 4 + row] = t[row];
            }
        }
        rk[r] = cur;
    }
    rk
}

fn aes128_decrypt_block(block: &[u8; 16], rk: &[[u8; 16]; 11]) -> [u8; 16] {
    let mut s = *block;
    for i in 0..16 {
        s[i] ^= rk[10][i];
    }
    for round in (1..=9).rev() {
        // InvShiftRows
        s = [
            s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12],
            s[9], s[6], s[3],
        ];
        // InvSubBytes + AddRoundKey
        for i in 0..16 {
            s[i] = AES_INV_SBOX[usize::from(s[i])] ^ rk[round][i];
        }
        // InvMixColumns
        for col in 0..4 {
            let base = col * 4;
            let a0 = s[base];
            let a1 = s[base + 1];
            let a2 = s[base + 2];
            let a3 = s[base + 3];
            s[base] = gf_mul(a0, 0x0e) ^ gf_mul(a1, 0x0b) ^ gf_mul(a2, 0x0d) ^ gf_mul(a3, 0x09);
            s[base + 1] =
                gf_mul(a0, 0x09) ^ gf_mul(a1, 0x0e) ^ gf_mul(a2, 0x0b) ^ gf_mul(a3, 0x0d);
            s[base + 2] =
                gf_mul(a0, 0x0d) ^ gf_mul(a1, 0x09) ^ gf_mul(a2, 0x0e) ^ gf_mul(a3, 0x0b);
            s[base + 3] =
                gf_mul(a0, 0x0b) ^ gf_mul(a1, 0x0d) ^ gf_mul(a2, 0x09) ^ gf_mul(a3, 0x0e);
        }
    }
    s = [
        s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12], s[9],
        s[6], s[3],
    ];
    for i in 0..16 {
        s[i] = AES_INV_SBOX[usize::from(s[i])] ^ rk[0][i];
    }
    s
}

/// 解密 `FT_DeNoise` 的 `AES-128-ECB + PKCS#7` `.bin` 字节（若输入已是明文 JSON 亦兼容返回）。
#[must_use]
pub fn decrypt_ft_denoise_bin(bytes: &[u8]) -> Option<String> {
    let trimmed = bytes.trim_ascii();
    if trimmed.starts_with(b"{") && trimmed.ends_with(b"}") {
        return std::str::from_utf8(trimmed).ok().map(str::to_owned);
    }
    if bytes.is_empty() || bytes.len() % 16 != 0 {
        return None;
    }
    let rk = aes128_expand_key(&FT_DENOISE_AES128_KEY);
    let mut out = Vec::with_capacity(bytes.len());
    for chunk in bytes.chunks_exact(16) {
        let mut blk = [0u8; 16];
        blk.copy_from_slice(chunk);
        out.extend_from_slice(&aes128_decrypt_block(&blk, &rk));
    }
    let pad = usize::from(*out.last()?);
    if (1..=16).contains(&pad) && out.len() >= pad && out[out.len() - pad..].iter().all(|&b| usize::from(b) == pad) {
        out.truncate(out.len() - pad);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    String::from_utf8(out).ok()
}

#[derive(Clone, Debug)]
enum JsonVal {
    Bool(bool),
    Num(f64),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Num(n) => Some(*n != 0.0),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Num(n) => Some(*n as f32),
            _ => None,
        }
    }

    fn as_i32(&self) -> Option<i32> {
        match self {
            Self::Num(n) => Some(n.round() as i32),
            _ => None,
        }
    }

    fn as_f32_arr<const N: usize>(&self) -> Option<[f32; N]> {
        let Self::Arr(items) = self else {
            return None;
        };
        if items.len() < N {
            return None;
        }
        let mut out = [0.0_f32; N];
        for (dst, item) in out.iter_mut().zip(items.iter().take(N)) {
            *dst = item.as_f32()?;
        }
        Some(out)
    }

    fn as_i32_arr<const N: usize>(&self) -> Option<[i32; N]> {
        let Self::Arr(items) = self else {
            return None;
        };
        if items.len() < N {
            return None;
        }
        let mut out = [0_i32; N];
        for (dst, item) in out.iter_mut().zip(items.iter().take(N)) {
            *dst = item.as_i32()?;
        }
        Some(out)
    }

    fn as_f32_mat7x9(&self) -> Option<[[f32; 9]; 7]> {
        let Self::Arr(rows) = self else {
            return None;
        };
        if rows.len() < 7 {
            return None;
        }
        let mut out = [[0.0_f32; 9]; 7];
        for (dst, row) in out.iter_mut().zip(rows.iter().take(7)) {
            *dst = row.as_f32_arr::<9>()?;
        }
        Some(out)
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            src: text.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.src.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_val(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        match *self.src.get(self.pos)? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => {
                let _ = self.parse_str()?;
                Some(JsonVal::Num(0.0))
            }
            b't' if self.src.get(self.pos..self.pos + 4) == Some(b"true") => {
                self.pos += 4;
                Some(JsonVal::Bool(true))
            }
            b'f' if self.src.get(self.pos..self.pos + 5) == Some(b"false") => {
                self.pos += 5;
                Some(JsonVal::Bool(false))
            }
            b'n' if self.src.get(self.pos..self.pos + 4) == Some(b"null") => {
                self.pos += 4;
                Some(JsonVal::Num(0.0))
            }
            b'-' | b'+' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }

    fn parse_str(&mut self) -> Option<String> {
        self.skip_ws();
        if self.src.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        let mut buf = Vec::new();
        while let Some(&b) = self.src.get(self.pos) {
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(buf).ok();
            }
            if b == b'\\' {
                let esc = *self.src.get(self.pos)?;
                self.pos += 1;
                buf.push(esc);
            } else {
                buf.push(b);
            }
        }
        None
    }

    fn parse_num(&mut self) -> Option<JsonVal> {
        let start = self.pos;
        while let Some(&b) = self.src.get(self.pos) {
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(self.src.get(start..self.pos)?).ok()?;
        let val: f64 = s.parse().ok()?;
        Some(JsonVal::Num(val))
    }

    fn parse_arr(&mut self) -> Option<JsonVal> {
        self.pos += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.src.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Some(JsonVal::Arr(items));
            }
            items.push(self.parse_val()?);
            self.skip_ws();
            if self.src.get(self.pos) == Some(&b',') {
                self.pos += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> Option<JsonVal> {
        self.pos += 1;
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.src.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Some(JsonVal::Obj(entries));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.src.get(self.pos) != Some(&b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_val()?;
            entries.push((key, val));
            self.skip_ws();
            if self.src.get(self.pos) == Some(&b',') {
                self.pos += 1;
            }
        }
    }
}

fn parse_nr_setting_json(v: &JsonVal) -> Option<NrSettingTable> {
    Some(NrSettingTable {
        snr_enable: v.get("snr_enable")?.as_bool()?,
        tnr_enable: v.get("tnr_enable")?.as_bool()?,
        light_mode_iso_thr: v.get("light_mode_iso_thr")?.as_i32()?,
        light_mode_drcgain_thr: v.get("light_mode_drcgain_thr")?.as_f32()?,
        iso_list: v.get("iso_list")?.as_f32_arr()?,
        drcgain_list: v.get("drcgain_list")?.as_f32_arr()?,
        fov_list: v.get("fov_list")?.as_f32_arr()?,
        distortion_ctrl_list: v.get("distortion_ctrl_list")?.as_f32_arr()?,
    })
}

fn parse_kf_common_json(v: &JsonVal) -> Option<KfCommonTable> {
    let JsonVal::Arr(drcs) = v.get("tpl_drcgain")? else {
        return None;
    };
    if drcs.len() < 3 {
        return None;
    }
    let parse_drc = |e: &JsonVal| -> Option<TplDrcEntry> {
        Some(TplDrcEntry {
            tpl_q_y: e.get("tpl_q_y")?.as_f32_mat7x9()?,
            tpl_q_uv: e.get("tpl_q_uv")?.as_f32_mat7x9()?,
            tpl_weight_2d_min: e.get("tpl_weight_2d_min")?.as_f32_mat7x9()?,
            tpl_weight_2d_max: e.get("tpl_weight_2d_max")?.as_f32_mat7x9()?,
            tpl_weight_3d_min: e.get("tpl_weight_3d_min")?.as_f32_mat7x9()?,
            tpl_weight_3d_max: e.get("tpl_weight_3d_max")?.as_f32_mat7x9()?,
            tpl_flow_adj_lowluma: e.get("tpl_flow_adj_lowluma")?.as_f32_arr()?,
            tpl_flow_adj_highluma: e.get("tpl_flow_adj_highluma")?.as_f32_arr()?,
            tpl_flow_adj_grad: e.get("tpl_flow_adj_grad")?.as_f32_arr()?,
        })
    };
    Some(KfCommonTable {
        tpl_r0: v.get("tpl_r0")?.as_f32_arr()?,
        tpl_drcgain: [parse_drc(&drcs[0])?, parse_drc(&drcs[1])?, parse_drc(&drcs[2])?],
        tpl_weight_2d_min_uvratio: v.get("tpl_weight_2d_min_uvratio")?.as_f32_arr()?,
        tpl_weight_2d_max_uvratio: v.get("tpl_weight_2d_max_uvratio")?.as_f32_arr()?,
        tpl_flow_adj_lowu: v.get("tpl_flow_adj_lowu")?.as_f32_arr()?,
        tpl_flow_adj_highu: v.get("tpl_flow_adj_highu")?.as_f32_arr()?,
        tpl_flow_adj_lowv: v.get("tpl_flow_adj_lowv")?.as_f32_arr()?,
        tpl_flow_adj_highv: v.get("tpl_flow_adj_highv")?.as_f32_arr()?,
        tpl_flow_adj_maxdir: v.get("tpl_flow_adj_maxdir")?.as_f32_arr()?,
        tpl_flow_adj_ratio: v.get("tpl_flow_adj_ratio")?.as_f32_arr()?,
        tpl_ratiox0: v.get("tpl_ratiox0")?.as_f32_arr()?,
        tpl_ratiox1: v.get("tpl_ratiox1")?.as_f32_arr()?,
        tpl_ratiox2: v.get("tpl_ratiox2")?.as_f32_arr()?,
        tpl_ratiox3: v.get("tpl_ratiox3")?.as_f32_arr()?,
        tpl_ratioy0: v.get("tpl_ratioy0")?.as_f32_arr()?,
        tpl_ratioy1: v.get("tpl_ratioy1")?.as_f32_arr()?,
        tpl_ratioy2: v.get("tpl_ratioy2")?.as_f32_arr()?,
        tpl_ratioy3: v.get("tpl_ratioy3")?.as_f32_arr()?,
        tpl_md_ratio: v.get("tpl_md_ratio")?.as_i32_arr()?,
        tpl_fov_ratio: v.get("tpl_fov_ratio")?.as_f32_arr()?,
        tpl_distortion_ctrl_ratio: v.get("tpl_distortion_ctrl_ratio")?.as_f32_arr()?,
        tpl_totalfov_uv_ratio: v.get("tpl_totalfov_uv_ratio")?.as_f32_arr()?,
        tpl_idp_exp_luma_ratio: v.get("tpl_idp_exp_luma_ratio")?.as_f32_arr()?,
        tpl_idp_exp_chroma_ratio: v.get("tpl_idp_exp_chroma_ratio")?.as_f32_arr()?,
    })
}

fn read_json_bin(path: &Path) -> Option<JsonVal> {
    let raw = std::fs::read(path).ok()?;
    let text = decrypt_ft_denoise_bin(&raw)?;
    JsonParser::new(&text).parse_val()
}

/// 从外部 `FT_DeNoise` 目录加载指定 `(device_version, fps_bucket)` 的 `LightPresetBundle`。
#[must_use]
pub fn load_external_light_preset(
    ft_denoise_root: &Path,
    device_version: &str,
    fps_bucket: i32,
) -> Option<LightPresetBundle> {
    let sub = ft_denoise_root.join(device_version).join("light");
    let nr_v = read_json_bin(&sub.join(format!("{fps_bucket}fps_nr_setting.bin")))?;
    let kf_v = read_json_bin(&sub.join(format!("{fps_bucket}fps_kf.bin")))?;
    let mul_v = read_json_bin(&sub.join(format!("{fps_bucket}fps_mul.bin")))?;

    let JsonVal::Arr(spe_drcs) = mul_v.get("spe_drcgain")? else {
        return None;
    };
    if spe_drcs.len() < 3 {
        return None;
    }
    let parse_spe = |e: &JsonVal| -> Option<LightSpeDrcEntry> {
        Some(LightSpeDrcEntry {
            spe_scale_weight_1x: e.get("spe_scale_weight_1x")?.as_f32_mat7x9()?,
            spe_scale_weight_uv_1x: e.get("spe_scale_weight_uv_1x")?.as_f32_arr()?,
            spe_edge_protection: e.get("spe_edge_protection")?.as_f32_arr()?,
            spe_edge_protection_uv: e.get("spe_edge_protection_uv")?.as_f32_arr()?,
            spe_edge_detect_thr: e.get("spe_edge_detect_thr")?.as_f32_mat7x9()?,
            spe_edge_detect_cof: e.get("spe_edge_detect_cof")?.as_f32_arr()?,
            spe_mini_sim: e.get("spe_mini_sim")?.as_f32_arr()?,
        })
    };

    Some(LightPresetBundle {
        nr_setting: parse_nr_setting_json(&nr_v)?,
        kf: LightKfTable {
            common: parse_kf_common_json(&kf_v)?,
            tpl_align_method_odd: kf_v.get("tpl_align_method_odd")?.as_i32_arr()?,
            tpl_align_ratio_odd: kf_v.get("tpl_align_ratio_odd")?.as_i32_arr()?,
            tpl_align_method_even: kf_v.get("tpl_align_method_even")?.as_i32_arr()?,
            tpl_align_ratio_even: kf_v.get("tpl_align_ratio_even")?.as_i32_arr()?,
            tpl_morph_enable: kf_v.get("tpl_morph_enable")?.as_i32_arr()?,
            tpl_md_kernel: kf_v.get("tpl_md_kernel")?.as_i32_arr()?,
        },
        mul: LightMulTable {
            spe_drcgain: [
                parse_spe(&spe_drcs[0])?,
                parse_spe(&spe_drcs[1])?,
                parse_spe(&spe_drcs[2])?,
            ],
            sa_l1_min: mul_v.get("sa_l1_min")?.as_f32_arr()?,
            sa_l2_min: mul_v.get("sa_l2_min")?.as_f32_arr()?,
            sa_l1divl2: mul_v.get("sa_l1divl2")?.as_f32_arr()?,
            spe_scales: mul_v.get("spe_scales")?.as_i32()?,
            spe_edge_ratio: mul_v.get("spe_edge_ratio")?.as_i32_arr()?,
            spe_scale_fusion_p1: mul_v.get("spe_scale_fusion_p1")?.as_f32_arr()?,
            spe_scale_fusion_p2: mul_v.get("spe_scale_fusion_p2")?.as_f32_arr()?,
            spe_weight_uv_ratio: mul_v.get("spe_weight_uv_ratio")?.as_f32_arr()?,
            spe_use_tfilter: mul_v.get("spe_use_tfilter")?.as_i32_arr()?,
            spe_search_length: mul_v.get("spe_searchLength")?.as_i32_arr()?,
            spe_fov_ratio: mul_v.get("spe_fov_ratio")?.as_f32_arr()?,
            spe_distortion_ctrl_ratio: mul_v.get("spe_distortion_ctrl_ratio")?.as_f32_arr()?,
            spe_totalfov_scaleweight_1x: mul_v.get("spe_totalfov_scaleweight_1x")?.as_f32_arr()?,
            spe_idp_exp_luma_ratio: mul_v.get("spe_idp_exp_luma_ratio")?.as_f32_arr()?,
            spe_idp_exp_chroma_ratio: mul_v.get("spe_idp_exp_chroma_ratio")?.as_f32_arr()?,
        },
    })
}

/// 从外部 `FT_DeNoise` 目录加载指定 `(device_version, fps_bucket)` 的 `BasicPresetBundle`。
#[must_use]
pub fn load_external_basic_preset(
    ft_denoise_root: &Path,
    device_version: &str,
    fps_bucket: i32,
) -> Option<BasicPresetBundle> {
    let sub = ft_denoise_root.join(device_version).join("basic");
    let nr_v = read_json_bin(&sub.join(format!("{fps_bucket}fps_nr_setting.bin")))?;
    let kf_v = read_json_bin(&sub.join(format!("{fps_bucket}fps_kf.bin")))?;
    let mul_v = read_json_bin(&sub.join(format!("{fps_bucket}fps_mul.bin")))?;

    let JsonVal::Arr(spe_drcs) = mul_v.get("spe_drcgain")? else {
        return None;
    };
    if spe_drcs.len() < 3 {
        return None;
    }
    let parse_spe = |e: &JsonVal| -> Option<BasicSpeDrcEntry> {
        Some(BasicSpeDrcEntry {
            nlm_sig_noise: e.get("nlm_sig_noise")?.as_f32_arr()?,
            nlm_sig_h: e.get("nlm_sig_h")?.as_f32_mat7x9()?,
            spe_scale_weight_4x: e.get("spe_scale_weight_4x")?.as_f32_mat7x9()?,
            spe_scale_weight_1x: e.get("spe_scale_weight_1x")?.as_f32_mat7x9()?,
            spe_scale_weight_uv_4x: e.get("spe_scale_weight_uv_4x")?.as_f32_arr()?,
            spe_scale_weight_uv_1x: e.get("spe_scale_weight_uv_1x")?.as_f32_arr()?,
            spe_edge_protection: e.get("spe_edge_protection")?.as_f32_arr()?,
            spe_edge_protection_uv: e.get("spe_edge_protection_uv")?.as_f32_arr()?,
            spe_edge_detect_thr: e.get("spe_edge_detect_thr")?.as_f32_mat7x9()?,
            spe_edge_detect_cof: e.get("spe_edge_detect_cof")?.as_f32_arr()?,
            spe_mini_sim: e.get("spe_mini_sim")?.as_f32_arr()?,
            spe_scale_weight_t: e.get("spe_scale_weight_t")?.as_f32_mat7x9()?,
            spe_scale_weight_uv_t: e.get("spe_scale_weight_uv_t")?.as_f32_arr()?,
            spe_edge_protection_t: e.get("spe_edge_protection_t")?.as_f32_arr()?,
            spe_edge_protection_uv_t: e.get("spe_edge_protection_uv_t")?.as_f32_arr()?,
            spe_mini_sim_t: e.get("spe_mini_sim_t")?.as_f32_arr()?,
        })
    };

    Some(BasicPresetBundle {
        nr_setting: parse_nr_setting_json(&nr_v)?,
        kf: parse_kf_common_json(&kf_v)?,
        mul: BasicMulTable {
            spe_drcgain: [
                parse_spe(&spe_drcs[0])?,
                parse_spe(&spe_drcs[1])?,
                parse_spe(&spe_drcs[2])?,
            ],
            nlm_search_half: mul_v.get("nlm_search_half")?.as_i32_arr()?,
            nlm_patch_half: mul_v.get("nlm_patch_half")?.as_i32_arr()?,
            nlm_min_scale_value: mul_v.get("nlm_min_scale_value")?.as_f32_arr()?,
            nlm_std_lut0: mul_v.get("nlm_std_lut0")?.as_f32_arr()?,
            nlm_std_lut1: mul_v.get("nlm_std_lut1")?.as_f32_arr()?,
            nlm_std_lut2: mul_v.get("nlm_std_lut2")?.as_f32_arr()?,
            nlm_std_lut3: mul_v.get("nlm_std_lut3")?.as_f32_arr()?,
            nlm_sigma_lut0: mul_v.get("nlm_sigma_lut0")?.as_f32_arr()?,
            nlm_sigma_lut1: mul_v.get("nlm_sigma_lut1")?.as_f32_arr()?,
            nlm_sigma_lut2: mul_v.get("nlm_sigma_lut2")?.as_f32_arr()?,
            nlm_sigma_lut3: mul_v.get("nlm_sigma_lut3")?.as_f32_arr()?,
            sa_l1_min: mul_v.get("sa_l1_min")?.as_f32_arr()?,
            sa_l2_min: mul_v.get("sa_l2_min")?.as_f32_arr()?,
            sa_l1divl2: mul_v.get("sa_l1divl2")?.as_f32_arr()?,
            spe_scales: mul_v.get("spe_scales")?.as_i32_arr()?,
            spe_s1: mul_v.get("spe_s1")?.as_i32_arr()?,
            spe_s2: mul_v.get("spe_s2")?.as_i32_arr()?,
            spe_scale_fusion_p1: mul_v.get("spe_scale_fusion_p1")?.as_f32_arr()?,
            spe_scale_fusion_p2: mul_v.get("spe_scale_fusion_p2")?.as_f32_arr()?,
            spe_weight_uv_ratio: mul_v.get("spe_weight_uv_ratio")?.as_f32_arr()?,
            spe_use_tfilter: mul_v.get("spe_use_tfilter")?.as_i32_arr()?,
            spe_search_length: mul_v.get("spe_searchLength")?.as_i32_arr()?,
            spe_enable_pre_nlm: mul_v.get("spe_enable_pre_nlm")?.as_i32_arr()?,
            spe_fov_ratio: mul_v.get("spe_fov_ratio")?.as_f32_arr()?,
            spe_distortion_ctrl_ratio: mul_v.get("spe_distortion_ctrl_ratio")?.as_f32_arr()?,
            spe_totalfov_scaleweight_4x: mul_v.get("spe_totalfov_scaleweight_4x")?.as_f32_arr()?,
            spe_totalfov_scaleweight_1x: mul_v.get("spe_totalfov_scaleweight_1x")?.as_f32_arr()?,
            spe_idp_exp_luma_ratio: mul_v.get("spe_idp_exp_luma_ratio")?.as_f32_arr()?,
            spe_idp_exp_chroma_ratio: mul_v.get("spe_idp_exp_chroma_ratio")?.as_f32_arr()?,
            spe_scale_fusion_p1_t: mul_v.get("spe_scale_fusion_p1_t")?.as_f32_arr()?,
            spe_scale_fusion_p2_t: mul_v.get("spe_scale_fusion_p2_t")?.as_f32_arr()?,
            spe_weight_uv_ratio_t: mul_v.get("spe_weight_uv_ratio_t")?.as_f32_arr()?,
            spe_totalfov_scaleweight_t: mul_v.get("spe_totalfov_scaleweight_t")?.as_f32_arr()?,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoise_level_roundtrip_and_cli() {
        assert_eq!(DenoiseLevel::parse_cli("off"), Some(DenoiseLevel::Off));
        assert_eq!(DenoiseLevel::parse_cli("Light"), Some(DenoiseLevel::Light));
        assert_eq!(DenoiseLevel::parse_cli("basic"), Some(DenoiseLevel::Basic));
        assert_eq!(DenoiseLevel::parse_cli("standard"), Some(DenoiseLevel::Basic));
        assert_eq!(DenoiseLevel::parse_cli("unknown"), None);
        for lvl in [DenoiseLevel::Off, DenoiseLevel::Light, DenoiseLevel::Basic] {
            assert_eq!(DenoiseLevel::from_u8(lvl.as_u8()), lvl);
        }
    }

    #[test]
    fn light_and_basic_params_bypass_snr_at_low_iso_and_scale_up_at_high_iso() {
        let low = DenoiseMetaInput {
            product_schema: "oq101",
            fps: 30.0,
            res_width: 3840,
            iso: 100.0,
            adrc_gain: 1.0,
            fov_deg: 60.0,
            eyez: 1.0,
            idp_exp: true,
        };
        let lp_low = resolve_light_params(&low, 0, None);
        let bp_low = resolve_basic_params(&low, None);
        assert!(!lp_low.snr_enable);
        assert!(!bp_low.snr_enable);
        assert!(lp_low.tnr_enable);
        assert!(bp_low.tnr_enable);

        let high = DenoiseMetaInput {
            iso: 3200.0,
            adrc_gain: 2.0,
            ..low
        };
        let lp_high = resolve_light_params(&high, 21, None);
        let bp_high = resolve_basic_params(&high, None);
        assert!(lp_high.snr_enable);
        assert!(bp_high.snr_enable);
        assert!(bp_high.nlm_sig_noise > bp_low.nlm_sig_noise);
        assert!(lp_high.cof_base_lut[4] > lp_low.cof_base_lut[4]);
    }

    #[test]
    fn blind_noise_estimation_maps_clean_and_noisy_patches() {
        let clean = vec![128u8; 64 * 64];
        assert_eq!(blind_noise_estimation(&clean, 64, 64), 200.0);

        let mut noisy = vec![128u8; 64 * 64];
        for (i, px) in noisy.iter_mut().enumerate() {
            let delta = ((i.wrapping_mul(1_103_515_245).wrapping_add(12345) >> 16) & 15) as i32 - 7;
            *px = (128 + delta).clamp(16, 240) as u8;
        }
        let est = blind_noise_estimation(&noisy, 64, 64);
        assert!(est > 1600.0);
    }

    #[test]
    fn fips197_aes128_block_decryption_matches_reference() {
        let key: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let ct: [u8; 16] = [
            0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
            0xc5, 0x5a,
        ];
        let expected_pt: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let rk = aes128_expand_key(&key);
        assert_eq!(aes128_decrypt_block(&ct, &rk), expected_pt);
    }
}
