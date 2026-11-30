// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI 色彩模式还原曲线与标准 `.cube` 3D LUT 解析与插值。
//!
//! DJI 全景与运动相机在 `D-Log M`（`COLOR_MODE_CAM_MLG_M = 19`）模式下往往仍在容器
//! VUI 中写入 `BT.709` 色彩标签，仅靠容器层无法识别 Log 灰片；`HLG`（`COLOR_MODE_HLG = 9`）
//! 则使用 BT.2020 / ARIB STD-B67。D-Log M 采用机型对应的 Studio 3D LUT；HLG 和 PQ 的
//! SDR 还原采用从 Studio 1.2.41 实际工程导出采样的显示变换。D-Log 沿用已有的解析曲线。

use std::fs;
use std::path::Path;

use pano_core::{Error, ErrorCode, Result, domain};

use crate::metadata_frames::ColorMode;

fn invalid_lut(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

/// 内置色彩空间还原预设。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorTransferPreset {
    /// 不做色彩曲线转换（直通）。
    #[default]
    None,
    /// DJI D-Log M → Rec.709 SDR 还原。
    DLogMToRec709,
    /// DJI D-Log → Rec.709 SDR 还原。
    DLogToRec709,
    /// BT.2020 HLG (ARIB STD-B67) → Rec.709 SDR 色调映射。
    HlgToRec709,
    /// BT.2020 PQ → Rec.709 SDR.
    PqToRec709,
}

impl ColorTransferPreset {
    /// 根据 `djmd` 记录的 [`ColorMode`] 自动推导推荐的 SDR 还原预设。
    #[must_use]
    pub const fn from_color_mode(mode: Option<ColorMode>) -> Self {
        match mode {
            Some(ColorMode::DLogM | ColorMode::DCinelike) => Self::DLogMToRec709,
            Some(ColorMode::DLog | ColorMode::DLog2) => Self::DLogToRec709,
            Some(ColorMode::Hlg) => Self::HlgToRec709,
            _ => Self::None,
        }
    }

    /// 预设的稳定 CLI 标识符。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DLogMToRec709 => "dlog-m",
            Self::DLogToRec709 => "dlog",
            Self::HlgToRec709 => "hlg",
            Self::PqToRec709 => "pq",
        }
    }

    /// 对归一化 `[0, 1]` RGB 三元组求值，输出归一化 `[0, 1]` Rec.709 RGB。
    #[must_use]
    pub fn eval_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::None => [
                rgb[0].clamp(0.0, 1.0),
                rgb[1].clamp(0.0, 1.0),
                rgb[2].clamp(0.0, 1.0),
            ],
            Self::DLogMToRec709 => eval_dlog_m_to_rec709(rgb),
            Self::DLogToRec709 => eval_dlog_to_rec709(rgb),
            Self::HlgToRec709 => eval_hdr_to_rec709(crate::DisplayTarget::Hlg, rgb),
            Self::PqToRec709 => eval_hdr_to_rec709(crate::DisplayTarget::Pq1000, rgb),
        }
    }
}

#[inline]
fn linear_to_rec709_oetf(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x < 0.018 {
        4.5 * x
    } else {
        1.099 * x.powf(0.45) - 0.099
    }
}

#[inline]
fn soft_shoulder_tonemap(x: f32) -> f32 {
    let v = x.max(0.0);
    if v <= 0.65 {
        v
    } else {
        let over = v - 0.65;
        0.65 + 0.35 * (over / (over + 0.35))
    }
}

/// DJI D-Log 逆光电转换（D-Log 白皮书标准分段式）。
#[inline]
fn dlog_to_linear(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    if x <= 0.14 {
        (x - 0.0929) / 6.025
    } else {
        (10.0_f32.powf(3.89616 * x - 2.27752) - 0.0108) / 0.9892
    }
    .max(0.0)
}

/// DJI D-Log M → Rec.709：消除黑位抬升、恢复暗部对比度与高光柔和滚降并还原色度。
#[inline]
fn eval_dlog_m_to_rec709(rgb: [f32; 3]) -> [f32; 3] {
    // Embedded Studio LUT has been validated when creating the resource manifest.
    crate::color_pipeline::dlog_m_lut(false).map_or(rgb, |lut| lut.sample(rgb))
}

/// DJI D-Log (D-Gamut) → Rec.709。
#[inline]
fn eval_dlog_to_rec709(rgb: [f32; 3]) -> [f32; 3] {
    let lr = dlog_to_linear(rgb[0]);
    let lg = dlog_to_linear(rgb[1]);
    let lb = dlog_to_linear(rgb[2]);
    // D-Gamut → Rec.709 线性主色度矩阵
    let r_lin = soft_shoulder_tonemap(1.4257 * lr - 0.3095 * lg - 0.1162 * lb);
    let g_lin = soft_shoulder_tonemap(-0.1456 * lr + 1.2582 * lg - 0.1126 * lb);
    let b_lin = soft_shoulder_tonemap(-0.0419 * lr - 0.2289 * lg + 1.2708 * lb);
    [
        linear_to_rec709_oetf(r_lin),
        linear_to_rec709_oetf(g_lin),
        linear_to_rec709_oetf(b_lin),
    ]
}

fn eval_hdr_to_rec709(source: crate::DisplayTarget, rgb: [f32; 3]) -> [f32; 3] {
    crate::color_pipeline::cached_display_lut(source, crate::DisplayTarget::Rec709)
        .map_or(rgb, |lut| lut.sample(rgb))
}

/// 标准 `.cube` 3D 查找表（R 轴最快递增、G 次之、B 最慢，即 `idx = (b * N + g) * N + r`）。
#[derive(Clone, Debug, PartialEq)]
pub struct CubeLut3D {
    /// 可选标题。
    pub title: String,
    /// 每维采样阶数 `N`（合法范围 `2..=129`）。
    pub size: usize,
    /// Preserve the neutral axis of calibrated HDR-to-SDR project views.
    pub tetrahedral: bool,
    /// 输入定义域下界。
    pub domain_min: [f32; 3],
    /// 输入定义域上界。
    pub domain_max: [f32; 3],
    /// 长度为 `size * size * size` 的输出 RGB 表项。
    pub table: Vec<[f32; 3]>,
}

impl CubeLut3D {
    /// 将内置 [`ColorTransferPreset`] 烘焙为指定阶数（如 `33`）的 3D LUT。
    ///
    /// # Errors
    ///
    /// `size` 不在 `2..=129` 内时返回 [`ErrorCode::InvalidArgument`]。
    pub fn from_preset(preset: ColorTransferPreset, size: usize) -> Result<Self> {
        if !(2..=129).contains(&size) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "3D LUT 阶数必须在 2..=129 范围内",
            ));
        }
        let total = size * size * size;
        let mut table = Vec::with_capacity(total);
        let denom = (size - 1) as f32;
        for b in 0..size {
            let fb = b as f32 / denom;
            for g in 0..size {
                let fg = g as f32 / denom;
                for r in 0..size {
                    let fr = r as f32 / denom;
                    table.push(preset.eval_rgb([fr, fg, fb]));
                }
            }
        }
        Ok(Self {
            tetrahedral: matches!(
                preset,
                ColorTransferPreset::HlgToRec709 | ColorTransferPreset::PqToRec709
            ),
            title: preset.as_str().to_owned(),
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            table,
        })
    }

    /// 解析 `.cube` 文本格式 3D LUT。
    ///
    /// # Errors
    ///
    /// 缺少 `LUT_3D_SIZE`、包含 1D LUT、定义域退化或表项数量不符时返回 [`ErrorCode::InvalidFormat`]。
    pub fn parse_str(content: &str) -> Result<Self> {
        let mut title = String::new();
        let mut size: Option<usize> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut table: Vec<[f32; 3]> = Vec::new();

        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                rest.trim().trim_matches('"').clone_into(&mut title);
                continue;
            }
            if line.starts_with("LUT_1D_SIZE") {
                return Err(invalid_lut("暂不支持 1D .cube LUT，请提供 3D .cube LUT"));
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let n: usize = rest
                    .trim()
                    .parse()
                    .map_err(|_| invalid_lut("LUT_3D_SIZE 不是有效整数"))?;
                if !(2..=129).contains(&n) {
                    return Err(invalid_lut("LUT_3D_SIZE 超出合理范围 (2..=129)"));
                }
                size = Some(n);
                table.reserve(n * n * n);
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                domain_min = parse_rgb_triplet(rest, "DOMAIN_MIN")?;
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                domain_max = parse_rgb_triplet(rest, "DOMAIN_MAX")?;
                continue;
            }
            if line
                .as_bytes()
                .first()
                .is_some_and(|c| c.is_ascii_digit() || *c == b'-' || *c == b'+' || *c == b'.')
            {
                table.push(parse_rgb_triplet(line, "LUT 数据行")?);
            }
        }

        let Some(n) = size else {
            return Err(invalid_lut(".cube 文件缺少 LUT_3D_SIZE 声明"));
        };
        for ch in 0..3 {
            if !domain_min[ch].is_finite()
                || !domain_max[ch].is_finite()
                || domain_max[ch] <= domain_min[ch]
            {
                return Err(invalid_lut(".cube DOMAIN_MAX 必须严格大于 DOMAIN_MIN"));
            }
        }
        let expected = n * n * n;
        if table.len() != expected {
            return Err(invalid_lut(format!(
                ".cube 3D LUT 数据行数 ({}) 与 LUT_3D_SIZE {n}³ ({expected}) 不符",
                table.len()
            )));
        }
        Ok(Self {
            tetrahedral: false,
            title,
            size: n,
            domain_min,
            domain_max,
            table,
        })
    }

    /// 从本地 `.cube` 文件加载 3D LUT。
    ///
    /// # Errors
    ///
    /// 文件读取失败返回 [`ErrorCode::IoError`]；格式损坏返回 [`ErrorCode::InvalidFormat`]。
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|e| {
            Error::new(
                domain::CONTRACTS,
                ErrorCode::IoError,
                format!("无法读取 .cube LUT 文件 {}: {e}", path.display()),
            )
        })?;
        Self::parse_str(&text)
    }

    /// Sample with the interpolation selected for this table. Custom cubes retain trilinear sampling.
    #[must_use]
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        if !self.tetrahedral {
            return self.sample_trilinear(rgb);
        }
        let n = self.size;
        let pos: [f32; 3] = std::array::from_fn(|i| {
            let signal = (rgb[i] - self.domain_min[i]) / (self.domain_max[i] - self.domain_min[i]);
            signal.clamp(0., 1.) * (n - 1) as f32
        });
        let cell = pos.map(|p| (p as usize).min(n - 2));
        let weight: [f32; 3] = std::array::from_fn(|i| pos[i] - cell[i] as f32);
        let mut order = [0, 1, 2];
        order.sort_unstable_by(|&a, &b| weight[b].total_cmp(&weight[a]));
        let [large, middle, small] = order.map(|i| weight[i]);
        let stride = [1, n, n * n];
        let base = (cell[2] * n + cell[1]) * n + cell[0];
        let first = base + stride[order[0]];
        let second = first + stride[order[1]];
        let last = base + 1 + n + n * n;
        std::array::from_fn(|i| {
            (1. - large) * self.table[base][i]
                + (large - middle) * self.table[first][i]
                + (middle - small) * self.table[second][i]
                + small * self.table[last][i]
        })
    }

    /// 对输入 RGB 三元组执行三线性插值采样。
    #[must_use]
    #[inline]
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let max_idx = (n - 1) as f32;
        let map_coord = |val: f32, ch: usize| -> (usize, usize, f32) {
            let norm =
                ((val - self.domain_min[ch]) / (self.domain_max[ch] - self.domain_min[ch])).clamp(0.0, 1.0);
            let pos = norm * max_idx;
            let i0 = (pos.floor() as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            let frac = pos - i0 as f32;
            (i0, i1, frac)
        };
        let (r0, r1, fr) = map_coord(rgb[0], 0);
        let (g0, g1, fg) = map_coord(rgb[1], 1);
        let (b0, b1, fb) = map_coord(rgb[2], 2);

        let at = |r: usize, g: usize, b: usize| -> [f32; 3] { self.table[(b * n + g) * n + r] };
        let c000 = at(r0, g0, b0);
        let c100 = at(r1, g0, b0);
        let c010 = at(r0, g1, b0);
        let c110 = at(r1, g1, b0);
        let c001 = at(r0, g0, b1);
        let c101 = at(r1, g0, b1);
        let c011 = at(r0, g1, b1);
        let c111 = at(r1, g1, b1);

        let lerp = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        let c00 = lerp(c000, c100, fr);
        let c10 = lerp(c010, c110, fr);
        let c01 = lerp(c001, c101, fr);
        let c11 = lerp(c011, c111, fr);
        let c0 = lerp(c00, c10, fg);
        let c1 = lerp(c01, c11, fg);
        lerp(c0, c1, fb)
    }

    /// 原地对紧密排列的 `RGBA8` 像素缓冲批量施加 3D LUT。
    pub fn apply_rgba8_in_place(&self, rgba: &mut [u8]) {
        const INV_255: f32 = 1.0 / 255.0;
        for px in rgba.chunks_exact_mut(4) {
            let out = self.sample([
                f32::from(px[0]) * INV_255,
                f32::from(px[1]) * INV_255,
                f32::from(px[2]) * INV_255,
            ]);
            px[0] = (out[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            px[1] = (out[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            px[2] = (out[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
}

fn parse_rgb_triplet(text: &str, label: &str) -> Result<[f32; 3]> {
    let mut iter = text.split_whitespace();
    let mut out = [0.0_f32; 3];
    for slot in &mut out {
        let token = iter
            .next()
            .ok_or_else(|| invalid_lut(format!("{label} 缺少 RGB 分量")))?;
        let val: f32 = token
            .parse()
            .map_err(|_| invalid_lut(format!("{label} 含非法浮点数 `{token}`")))?;
        if !val.is_finite() {
            return Err(invalid_lut(format!("{label} 含非有限浮点数")));
        }
        *slot = val;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_identity_cube_lut_and_interpolates_accurately() -> Result<()> {
        let cube = "\
# Test 2x2x2 identity LUT
TITLE \"Identity\"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        let lut = CubeLut3D::parse_str(cube)?;
        assert_eq!(lut.title, "Identity");
        assert_eq!(lut.size, 2);
        let out = lut.sample_trilinear([0.25, 0.5, 0.75]);
        assert!((out[0] - 0.25).abs() < 1e-6);
        assert!((out[1] - 0.50).abs() < 1e-6);
        assert!((out[2] - 0.75).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn dlog_m_and_hlg_presets_bake_and_preserve_monotonic_luma() -> Result<()> {
        for preset in [
            ColorTransferPreset::DLogMToRec709,
            ColorTransferPreset::DLogToRec709,
            ColorTransferPreset::HlgToRec709,
        ] {
            let lut = CubeLut3D::from_preset(preset, 17)?;
            let black = lut.sample_trilinear([0.0, 0.0, 0.0]);
            let mid = lut.sample_trilinear([0.5, 0.5, 0.5]);
            let white = lut.sample_trilinear([1.0, 1.0, 1.0]);
            assert!(black[0] <= mid[0] && mid[0] <= white[0]);
            assert!(white[0] > 0.75);
        }
        Ok(())
    }
}
