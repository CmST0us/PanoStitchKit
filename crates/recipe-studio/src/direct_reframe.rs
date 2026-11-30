// SPDX-License-Identifier: LicenseRef-Proprietary

//! DirectReframe（取景驱动反向渲染与按需拼接）的配方契约、调度表与主机参考实现。
//!
//! 将「全图拼接 → 等距柱状图 → 全局旋转 → 取景 Warp → P010 量化」塌缩为：
//! 1. **零中间 `RGBA16Float` 鱼眼**：`PanoRectP010` 与 `DirectReframe` 直接消费 `VideoToolbox`
//!    零拷贝 P010 双平面；
//! 2. **零 8K 等距柱状图**：`DirectReframeP010` / `DirectReframeRgba16f` 从最终取景像素反向
//!    投射射线，一次采样鱼眼或接缝并直接量化写出 P010 / `RGBA16Float`；
//! 3. **按需跳过上游拼接**：[`Oq101ReframeSchedule`] 持有全轨视锥可见性计划，单镜头帧
//!    直接向 `StageExecutor` 返回 `StageDirective::Skip`，跳过 `PanoRect`、光流、动态接缝与
//!    Blend；跨接缝帧仅在视锥覆盖的局部经度弧段上执行。

use std::sync::Arc;

use pano_contracts::{
    FrameStitchDirective, FrustumVisibilityPlanner, GlobalRotation3, ReframeCamera,
    ReframeProjection, ReframeTrack, SeamArc, VisibilityPlanOptions, VisibilitySummary,
    sphere_direction_to_cylinder_uv,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::image16::{Rgba16FloatBuffer, Rgba16FloatSpan};
use pano_provider_host::parallel_for::parallel_for_each_row_mut;

use crate::pano_mesh::PanoMeshTexCoord;

/// 直接采样 P010 鱼眼并输出 BGRA8 双 MRT 重叠带的 kernel 名。
pub const PANO_RECT_P010_KERNEL: &str = "studio.pano_rect_p010";
/// 单 Pass 反向取景并直接量化写出 P010 的 kernel 名。
pub const DIRECT_REFRAME_P010_KERNEL: &str = "studio.direct_reframe_p010";
/// 单 Pass 反向取景并写出 `RGBA16Float` 的 kernel 名。
pub const DIRECT_REFRAME_RGBA16F_KERNEL: &str = "studio.direct_reframe_rgba16f";

/// `DirectReframeKernelParameters::flags` 标志位。
pub mod reframe_flags {
    /// 本帧存在有效 `seam` 纹理且需要显示。
    pub const HAS_SEAM: u32 = 1 << 0;
    /// 输入双眼为原生 P010 双平面（否则为 `RGBA16Float`）。
    pub const P010_EYES: u32 = 1 << 1;
    /// 副目输入有效。
    pub const HAS_SLAVE: u32 = 1 << 2;
    /// 主目输入有效。
    pub const HAS_MASTER: u32 = 1 << 3;
    /// 使用 Phase 3 的 RGB 加性校色。
    pub const PHASE3_COLOR: u32 = 1 << 4;
}

/// [`PANO_RECT_P010_KERNEL`] 参数块（逐字段 4 字节，无填充）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PanoRectP010KernelParameters {
    /// 输出宽（像素）。
    pub output_width: u32,
    /// 输出高（像素）。
    pub output_height: u32,
    /// 全幅全景高（像素，`seam_width / 2`）。
    pub panorama_height: u32,
    /// 接缝带首行。
    pub first_row: u32,
    /// 网格宽（顶点数）。
    pub mesh_width: u32,
    /// 网格高（顶点数）。
    pub mesh_height: u32,
    /// 本帧有效列区间起点（含）。
    pub col_begin: u32,
    /// 本帧有效列区间终点（不含）。
    pub col_end: u32,
}

impl PanoRectP010KernelParameters {
    /// 参数块字节数。
    pub const BYTES: usize = 8 * 4;

    /// 序列化为本机字节序字节切片。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        for word in [
            self.output_width,
            self.output_height,
            self.panorama_height,
            self.first_row,
            self.mesh_width,
            self.mesh_height,
            self.col_begin,
            self.col_end,
        ] {
            out.extend_from_slice(&word.to_ne_bytes());
        }
        out
    }

    /// 反序列化。长度不符返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let mut words = [0_u32; 8];
        for (dst, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Some(Self {
            output_width: words[0],
            output_height: words[1],
            panorama_height: words[2],
            first_row: words[3],
            mesh_width: words[4],
            mesh_height: words[5],
            col_begin: words[6],
            col_end: words[7],
        })
    }
}

/// [`DIRECT_REFRAME_P010_KERNEL`] 与 [`DIRECT_REFRAME_RGBA16F_KERNEL`] 共用的参数块。
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DirectReframeKernelParameters {
    /// 输出取景宽（像素）。
    pub output_width: u32,
    /// 输出取景高（像素）。
    pub output_height: u32,
    /// Rolling 网格宽（通常 240）。
    pub mesh_width: u32,
    /// Rolling 网格高（通常 120）。
    pub mesh_height: u32,
    /// 投影类型编码（[`ReframeProjection`]）。
    pub projection: u32,
    /// 标志位（见 [`reframe_flags`]）。
    pub flags: u32,
    /// 垂直视场角（度）。
    pub fov_deg: f32,
    /// 接缝带宽度比例（通常 `0.2`）。
    pub stitch_width: f32,
    /// 纹理缩放系数（通常 `1.0`）。
    pub texture_scale: f32,
    /// CPST 普通 alpha 扩展比例（`ext_alpha_height / source_height`）。
    pub ext_alpha_ratio: f32,
    /// CPST 边缘 alpha 扩展比例（`edge_ext_alpha_height / source_height`）。
    pub edge_ext_alpha_ratio: f32,
    /// CPST 过渡淡入权重 `[0, 1]`。
    pub cpst_weight: f32,
    /// 球面偏置透视后移系数 `eyez ∈ [0, 1]`（仅 `Perspective` 读取；`Natural` 由 `fov_deg` 自动推导）。
    pub eyez: f32,
    /// 合成取景旋转矩阵 `M_reframe = M_global · B · R_view`（行主序 9 个 f32）。
    pub m_reframe: [f32; 9],
}

impl Default for DirectReframeKernelParameters {
    fn default() -> Self {
        Self {
            output_width: 1920,
            output_height: 1080,
            mesh_width: 240,
            mesh_height: 120,
            projection: ReframeProjection::Perspective as u32,
            flags: 0,
            fov_deg: 90.0,
            stitch_width: 0.2,
            texture_scale: 1.0,
            ext_alpha_ratio: 0.0,
            edge_ext_alpha_ratio: 0.0,
            cpst_weight: 0.0,
            eyez: 0.0,
            m_reframe: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl DirectReframeKernelParameters {
    /// 参数块总字节数（22 个 4 字节标量）。
    pub const BYTES: usize = 22 * 4;

    /// 序列化为本机字节序。
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        for w in [
            self.output_width,
            self.output_height,
            self.mesh_width,
            self.mesh_height,
            self.projection,
            self.flags,
        ] {
            out.extend_from_slice(&w.to_ne_bytes());
        }
        for f in [
            self.fov_deg,
            self.stitch_width,
            self.texture_scale,
            self.ext_alpha_ratio,
            self.edge_ext_alpha_ratio,
            self.cpst_weight,
            self.eyez,
        ] {
            out.extend_from_slice(&f.to_ne_bytes());
        }
        for f in self.m_reframe {
            out.extend_from_slice(&f.to_ne_bytes());
        }
        out
    }

    /// 反序列化。长度不符返回 `None`。
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let read_u32 = |idx: usize| -> Option<u32> {
            let off = idx * 4;
            let c = bytes.get(off..off + 4)?;
            Some(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        };
        let read_f32 = |idx: usize| -> Option<f32> {
            let off = idx * 4;
            let c = bytes.get(off..off + 4)?;
            Some(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        };
        let output_width = read_u32(0)?;
        let output_height = read_u32(1)?;
        let mesh_width = read_u32(2)?;
        let mesh_height = read_u32(3)?;
        let projection = read_u32(4)?;
        let flags = read_u32(5)?;
        let fov_deg = read_f32(6)?;
        let stitch_width = read_f32(7)?;
        let texture_scale = read_f32(8)?;
        let ext_alpha_ratio = read_f32(9)?;
        let edge_ext_alpha_ratio = read_f32(10)?;
        let cpst_weight = read_f32(11)?;
        let eyez = read_f32(12)?;
        let mut m_reframe = [0.0_f32; 9];
        for (i, slot) in m_reframe.iter_mut().enumerate() {
            *slot = read_f32(13 + i)?;
        }
        Some(Self {
            output_width,
            output_height,
            mesh_width,
            mesh_height,
            projection,
            flags,
            fov_deg,
            stitch_width,
            texture_scale,
            ext_alpha_ratio,
            edge_ext_alpha_ratio,
            cpst_weight,
            eyez,
            m_reframe,
        })
    }
}

/// 片段级 `DirectReframe` 调度表：由组合根在导出前一次算完，所有 stage 绑定只读共享。
#[derive(Clone, Debug)]
pub struct Oq101ReframeSchedule {
    track: ReframeTrack,
    directives: Vec<FrameStitchDirective>,
    summary: VisibilitySummary,
    output_width: u32,
    output_height: u32,
}

/// 共享的 `DirectReframe` 调度表句柄。
pub type SharedOq101ReframeSchedule = Arc<Oq101ReframeSchedule>;

impl Oq101ReframeSchedule {
    /// 由全片段全局旋转矩阵序列与取景轨道构建按需拼接调度表。
    ///
    /// # Errors
    ///
    /// 输出尺寸为零或全局旋转矩阵非法时返回 [`ErrorCode::InvalidArgument`]。
    pub fn build(
        global_rotations: &[GlobalRotation3],
        track: ReframeTrack,
        options: &VisibilityPlanOptions,
    ) -> Result<Arc<Self>> {
        let directives =
            FrustumVisibilityPlanner::plan_timeline(global_rotations, &track, options)?;
        let summary = FrustumVisibilityPlanner::summarize(&directives);
        Ok(Arc::new(Self {
            track,
            directives,
            summary,
            output_width: options.output_width,
            output_height: options.output_height,
        }))
    }

    /// 无预先全局旋转序列时的动态回退构造（每帧按完整接缝执行，用于诊断/单帧测试）。
    ///
    /// # Errors
    ///
    /// 输出尺寸为零时返回 [`ErrorCode::InvalidArgument`]。
    pub fn unscheduled(
        track: ReframeTrack,
        output_width: u32,
        output_height: u32,
    ) -> Result<Arc<Self>> {
        if output_width == 0 || output_height == 0 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "DirectReframe 输出尺寸不能为零",
            ));
        }
        Ok(Arc::new(Self {
            track,
            directives: Vec::new(),
            summary: VisibilitySummary::default(),
            output_width,
            output_height,
        }))
    }

    /// 输出宽。
    #[must_use]
    pub const fn output_width(&self) -> u32 {
        self.output_width
    }

    /// 输出高。
    #[must_use]
    pub const fn output_height(&self) -> u32 {
        self.output_height
    }

    /// 全轨逐帧指令切片。
    #[must_use]
    pub fn directives(&self) -> &[FrameStitchDirective] {
        &self.directives
    }

    /// 可见性统计报告。
    #[must_use]
    pub const fn summary(&self) -> VisibilitySummary {
        self.summary
    }

    /// 取指定帧号的虚拟取景相机参数。
    #[must_use]
    pub fn camera_at(&self, sequence: u64) -> ReframeCamera {
        self.track.camera_at(sequence)
    }

    /// 取指定帧号的按需拼接指令。超出预计算长度时保守回退为全接缝。
    #[must_use]
    pub fn directive_for(&self, sequence: u64) -> FrameStitchDirective {
        usize::try_from(sequence)
            .ok()
            .and_then(|idx| self.directives.get(idx).copied())
            .unwrap_or(FrameStitchDirective::PartialSeam {
                arc: SeamArc::full(),
                cpst_weight: 1.0,
            })
    }
}

fn sample_grid_bilinear(
    grid: &[PanoMeshTexCoord],
    grid_w: usize,
    grid_h: usize,
    u: f32,
    v: f32,
) -> [f32; 2] {
    let fx = u.clamp(0.0, 1.0) * (grid_w - 1) as f32;
    let fy = v.clamp(0.0, 1.0) * (grid_h - 1) as f32;
    let x0 = (fx.floor() as usize).min(grid_w - 1);
    let y0 = (fy.floor() as usize).min(grid_h - 1);
    let x1 = (x0 + 1).min(grid_w - 1);
    let y1 = (y0 + 1).min(grid_h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let p00 = grid[y0 * grid_w + x0];
    let p01 = grid[y0 * grid_w + x1];
    let p10 = grid[y1 * grid_w + x0];
    let p11 = grid[y1 * grid_w + x1];
    let top_u = p00.u + (p01.u - p00.u) * tx;
    let top_v = p00.v + (p01.v - p00.v) * tx;
    let bot_u = p10.u + (p11.u - p10.u) * tx;
    let bot_v = p10.v + (p11.v - p10.v) * tx;
    [top_u + (bot_u - top_u) * ty, top_v + (bot_v - top_v) * ty]
}

fn sample_rgba16f_linear(span: &Rgba16FloatSpan<'_>, u: f32, v: f32) -> [f32; 3] {
    let wf = span.width as f32;
    let hf = span.height as f32;
    let x = u * wf - 0.5;
    let y = v * hf - 0.5;
    let x0 = (x.floor() as isize).clamp(0, span.width as isize - 1) as usize;
    let y0 = (y.floor() as isize).clamp(0, span.height as isize - 1) as usize;
    let x1 = (x0 + 1).min(span.width - 1);
    let y1 = (y0 + 1).min(span.height - 1);
    let tx = (x - x.floor()).clamp(0.0, 1.0);
    let ty = (y - y.floor()).clamp(0.0, 1.0);
    let read = |px: usize, py: usize| -> [f32; 3] {
        let base = py * (span.row_stride / 2) + px * 4;
        [
            pano_core::half::decode_binary16(span.data[base]),
            pano_core::half::decode_binary16(span.data[base + 1]),
            pano_core::half::decode_binary16(span.data[base + 2]),
        ]
    };
    let c00 = read(x0, y0);
    let c01 = read(x1, y0);
    let c10 = read(x0, y1);
    let c11 = read(x1, y1);
    let mut rgb = [0.0_f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + (c01[ch] - c00[ch]) * tx;
        let bot = c10[ch] + (c11[ch] - c10[ch]) * tx;
        rgb[ch] = top + (bot - top) * ty;
    }
    rgb
}

fn sample_bgra8_linear(
    data: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    u: f32,
    v: f32,
) -> [f32; 3] {
    let x = u * width as f32 - 0.5;
    let y = v * height as f32 - 0.5;
    let x0 = (x.floor() as isize).clamp(0, width as isize - 1) as usize;
    let y0 = (y.floor() as isize).clamp(0, height as isize - 1) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = (x - x.floor()).clamp(0.0, 1.0);
    let ty = (y - y.floor()).clamp(0.0, 1.0);
    let read = |px: usize, py: usize| -> [f32; 3] {
        let base = py * stride + px * 4;
        [
            f32::from(data[base + 2]) / 255.0,
            f32::from(data[base + 1]) / 255.0,
            f32::from(data[base]) / 255.0,
        ]
    };
    let c00 = read(x0, y0);
    let c01 = read(x1, y0);
    let c10 = read(x0, y1);
    let c11 = read(x1, y1);
    let mut rgb = [0.0_f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + (c01[ch] - c00[ch]) * tx;
        let bot = c10[ch] + (c11[ch] - c10[ch]) * tx;
        rgb[ch] = top + (bot - top) * ty;
    }
    rgb
}

/// 可移植 CPU 参考实现：从两路 `RGBA16Float` 鱼眼 + 可选 `BGRA8` 接缝直接渲染取景画面。
///
/// 供 `--host-only` 及与 Metal GPU 的逐像素数值对拍测试使用。
///
/// # Errors
///
/// 尺寸、网格长度或参数非法时返回 [`ErrorCode::InvalidArgument`]。
pub fn render_direct_reframe_rgba16f_host(
    slave: Option<&Rgba16FloatSpan<'_>>,
    master: Option<&Rgba16FloatSpan<'_>>,
    seam: Option<(&[u8], usize, usize, usize)>,
    master_grid: &[PanoMeshTexCoord],
    slave_grid: &[PanoMeshTexCoord],
    params: &DirectReframeKernelParameters,
) -> Result<Rgba16FloatBuffer> {
    let out_w = params.output_width as usize;
    let out_h = params.output_height as usize;
    let gw = params.mesh_width as usize;
    let gh = params.mesh_height as usize;
    if out_w == 0 || out_h == 0 || gw < 2 || gh < 2 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "DirectReframe 输出或网格尺寸非法",
        ));
    }
    if master_grid.len() != gw * gh || slave_grid.len() != gw * gh {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "DirectReframe 网格点数与声明尺寸不符",
        ));
    }
    let projection = ReframeProjection::from_u32(params.projection).ok_or_else(|| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "未知的取景投影类型",
        )
    })?;
    let camera = ReframeCamera {
        fov_deg: params.fov_deg,
        projection,
        eyez: params.eyez,
        ..ReframeCamera::default()
    };
    let aspect = out_w as f32 / out_h as f32;
    let lower = 0.5 - params.stitch_width * 0.5;
    let upper = 0.5 + params.stitch_width * 0.5;
    let has_seam = (params.flags & reframe_flags::HAS_SEAM) != 0 && seam.is_some();
    let m = params.m_reframe;

    let mut output = Rgba16FloatBuffer::allocate(out_w, out_h)?;
    let row_words = output.row_stride / 2;
    let one_half = pano_core::half::encode_binary16(1.0);
    parallel_for_each_row_mut(&mut output.half_bits, row_words, out_h, |y, row| {
        let ndc_y = (y as f32 + 0.5) / out_h as f32 * 2.0 - 1.0;
        for x in 0..out_w {
            let ndc_x = (x as f32 + 0.5) / out_w as f32 * 2.0 - 1.0;
            let d = camera.camera_ray(ndc_x, ndc_y, aspect);
            let rot = [
                m[0] * d[0] + m[1] * d[1] + m[2] * d[2],
                m[3] * d[0] + m[4] * d[1] + m[5] * d[2],
                m[6] * d[0] + m[7] * d[1] + m[8] * d[2],
            ];
            let rgb = if let Some([u_cyl, v_cyl]) = sphere_direction_to_cylinder_uv(rot) {
                if v_cyl < lower || (!has_seam && slave.is_some() && master.is_none()) {
                    if let Some(s_eye) = slave {
                        let uv_raw = sample_grid_bilinear(slave_grid, gw, gh, u_cyl, v_cyl);
                        let u = (uv_raw[0] - 0.5) / params.texture_scale + 0.5;
                        let v = (uv_raw[1] - 0.5) / params.texture_scale + 0.5;
                        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                            sample_rgba16f_linear(s_eye, u, v)
                        } else {
                            [0.0; 3]
                        }
                    } else {
                        [0.0; 3]
                    }
                } else if v_cyl > upper || (!has_seam && master.is_some()) {
                    if let Some(m_eye) = master {
                        let uv_raw = sample_grid_bilinear(master_grid, gw, gh, u_cyl, v_cyl);
                        let u = (uv_raw[0] - 0.5) / params.texture_scale + 0.5;
                        let v = (uv_raw[1] - 0.5) / params.texture_scale + 0.5;
                        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                            sample_rgba16f_linear(m_eye, u, v)
                        } else {
                            [0.0; 3]
                        }
                    } else {
                        [0.0; 3]
                    }
                } else if let Some((s_data, sw, sh, s_stride)) = seam {
                    let seam_v = (v_cyl - 0.5) / params.stitch_width + 0.5;
                    if (0.0..=1.0).contains(&seam_v) {
                        sample_bgra8_linear(s_data, sw, sh, s_stride, u_cyl, seam_v)
                    } else {
                        [0.0; 3]
                    }
                } else {
                    [0.0; 3]
                }
            } else {
                [0.0; 3]
            };
            let base = x * 4;
            row[base] = pano_core::half::encode_binary16(rgb[0]);
            row[base + 1] = pano_core::half::encode_binary16(rgb[1]);
            row[base + 2] = pano_core::half::encode_binary16(rgb[2]);
            row[base + 3] = one_half;
        }
    });
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_contracts::{ReframeInterpolation, ReframeKeyframe};

    #[test]
    fn parameter_blocks_round_trip() {
        let pr = PanoRectP010KernelParameters {
            output_width: 3840,
            output_height: 384,
            panorama_height: 1920,
            first_row: 768,
            mesh_width: 240,
            mesh_height: 120,
            col_begin: 120,
            col_end: 2400,
        };
        let encoded = pr.to_bytes();
        assert_eq!(encoded.len(), PanoRectP010KernelParameters::BYTES);
        assert_eq!(PanoRectP010KernelParameters::from_bytes(&encoded), Some(pr));

        let dr = DirectReframeKernelParameters {
            output_width: 1920,
            output_height: 1080,
            mesh_width: 240,
            mesh_height: 120,
            projection: ReframeProjection::Stereographic as u32,
            flags: reframe_flags::HAS_MASTER | reframe_flags::P010_EYES,
            fov_deg: 95.0,
            stitch_width: 0.2,
            texture_scale: 1.0,
            ext_alpha_ratio: 0.05,
            edge_ext_alpha_ratio: 0.01,
            cpst_weight: 0.75,
            eyez: 0.65,
            m_reframe: [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        };
        let encoded = dr.to_bytes();
        assert_eq!(encoded.len(), DirectReframeKernelParameters::BYTES);
        assert_eq!(
            DirectReframeKernelParameters::from_bytes(&encoded),
            Some(dr)
        );
    }

    #[test]
    fn schedule_pan_produces_single_eye_warmup_and_seam_phases() {
        let track = ReframeTrack::from_keyframes(
            vec![
                ReframeKeyframe {
                    frame: 0,
                    camera: ReframeCamera {
                        pitch_deg: -70.0,
                        fov_deg: 60.0,
                        ..ReframeCamera::default()
                    },
                },
                ReframeKeyframe {
                    frame: 15,
                    camera: ReframeCamera {
                        pitch_deg: 0.0,
                        fov_deg: 60.0,
                        ..ReframeCamera::default()
                    },
                },
                ReframeKeyframe {
                    frame: 30,
                    camera: ReframeCamera {
                        pitch_deg: 70.0,
                        fov_deg: 60.0,
                        ..ReframeCamera::default()
                    },
                },
            ],
            ReframeInterpolation::Linear,
        );
        assert!(track.is_ok());
        let Ok(track) = track else { return };
        let globals = vec![GlobalRotation3::default(); 31];
        let options = VisibilityPlanOptions {
            output_width: 1920,
            output_height: 1080,
            stitch_width: 0.2,
            warmup_frames: 2,
            cpst_ramp_frames: 4,
            ..VisibilityPlanOptions::default()
        };
        let schedule = Oq101ReframeSchedule::build(&globals, track, &options);
        assert!(schedule.is_ok());
        let Ok(schedule) = schedule else { return };
        let summary = schedule.summary();
        assert_eq!(summary.total_frames, 31);
        assert!(summary.single_eye_master_frames > 0);
        assert!(summary.single_eye_slave_frames > 0);
        assert!(summary.warmup_frames > 0);
        assert!(summary.partial_seam_frames > 0);
        assert!(!schedule.directive_for(0).needs_seam_pipeline());
        assert!(schedule.directive_for(15).displays_seam());
        assert!(!schedule.directive_for(30).needs_seam_pipeline());
    }

    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    #[test]
    fn metal_direct_reframe_rgba16f_matches_host_reference() {
        use pano_contracts::{
            Access, BufferDescriptor, ChannelOrder, ComputeProviding, ComputeRequest,
            ImageDescriptor, Rect, ResourceAccess, ResourceAllocator, SampleType, TransferFunction,
        };
        use pano_provider_host::HostResourceAccess;
        use pano_provider_metal::kernels::direct_reframe::direct_reframe_shader_source;
        use pano_provider_metal::{
            MetalAllocator, MetalContext, MetalResourceAccess, MetalResourcePool,
            read_back_rgba16_float,
        };
        use std::sync::Arc;

        use crate::metal_compute::StudioMetalCompute;

        let context = MetalContext::new();
        let init = context.initialize(direct_reframe_shader_source(), false);
        assert!(init.is_ok(), "Metal DirectReframe 着色器编译失败: {init:?}");
        let pool_res = MetalResourcePool::create(&context);
        assert!(pool_res.is_ok(), "MetalResourcePool 创建失败: {pool_res:?}");
        let Ok(pool) = pool_res else {
            return;
        };
        let allocator = MetalAllocator::new(Arc::clone(&pool), 0);
        let host_access = Arc::new(HostResourceAccess::new(
            pano_provider_host::HostResourcePool::create(),
        ));
        let access = MetalResourceAccess::new(Arc::clone(&pool), host_access);
        let compute = StudioMetalCompute::new(context.clone(), Arc::clone(&pool), false);

        let eye_w = 32_usize;
        let eye_h = 32_usize;
        let seam_w = 64_usize;
        let seam_h = 16_usize;
        let out_w = 32_usize;
        let out_h = 24_usize;
        let mesh_w = 16_usize;
        let mesh_h = 8_usize;

        let make_eye_host = |bias_r: f32, bias_b: f32| -> Rgba16FloatBuffer {
            let mut buf = Rgba16FloatBuffer::allocate(eye_w, eye_h).unwrap_or_default();
            for y in 0..eye_h {
                for x in 0..eye_w {
                    let base = y * (buf.row_stride / 2) + x * 4;
                    let u = x as f32 / (eye_w - 1) as f32;
                    let v = y as f32 / (eye_h - 1) as f32;
                    buf.half_bits[base] = pano_core::half::encode_binary16(bias_r + 0.4 * u);
                    buf.half_bits[base + 1] = pano_core::half::encode_binary16(0.2 + 0.5 * v);
                    buf.half_bits[base + 2] = pano_core::half::encode_binary16(bias_b + 0.3 * u);
                    buf.half_bits[base + 3] = pano_core::half::encode_binary16(1.0);
                }
            }
            buf
        };
        let slave_host = make_eye_host(0.45, 0.10);
        let master_host = make_eye_host(0.10, 0.45);
        let mut seam_bgra = vec![0_u8; seam_w * seam_h * 4];
        for y in 0..seam_h {
            for x in 0..seam_w {
                let base = (y * seam_w + x) * 4;
                seam_bgra[base] = ((x * 200) / seam_w) as u8;
                seam_bgra[base + 1] = ((y * 220) / seam_h) as u8;
                seam_bgra[base + 2] = 180;
                seam_bgra[base + 3] = 255;
            }
        }

        let mut master_mesh = Vec::with_capacity(mesh_w * mesh_h);
        let mut slave_mesh = Vec::with_capacity(mesh_w * mesh_h);
        for gy in 0..mesh_h {
            let fv = gy as f32 / (mesh_h - 1) as f32;
            for gx in 0..mesh_w {
                let fu = gx as f32 / (mesh_w - 1) as f32;
                master_mesh.push(PanoMeshTexCoord {
                    u: 0.1 + 0.8 * fu,
                    v: 0.1 + 0.8 * fv,
                });
                slave_mesh.push(PanoMeshTexCoord {
                    u: 0.9 - 0.8 * fu,
                    v: 0.1 + 0.8 * fv,
                });
            }
        }

        let upload_rgba16f = |buf: &Rgba16FloatBuffer| -> Option<pano_contracts::ImageSurface> {
            let desc = ImageDescriptor {
                width: buf.width as u32,
                height: buf.height as u32,
                sample: SampleType::Float16,
                channels: ChannelOrder::Rgba,
                bits_per_sample: 16,
                has_alpha: true,
                valid_region: Rect {
                    x: 0,
                    y: 0,
                    width: buf.width as u32,
                    height: buf.height as u32,
                },
                ..ImageDescriptor::default()
            };
            let lease = allocator
                .allocate_image(&desc, Access::DEVICE_READ | Access::HOST_MAPPABLE)
                .ok()?;
            {
                let view = access.map_output(&lease, &desc).ok()?;
                let plane = view.plane(0).ok()?;
                let row_bytes = buf.width * 8;
                for y in 0..buf.height {
                    let dst = plane.data.wrapping_add(y * plane.row_stride);
                    let src = buf
                        .half_bits
                        .as_ptr()
                        .wrapping_add(y * (buf.row_stride / 2))
                        .cast::<u8>();
                    // SAFETY: plane 由 MetalResourceAccess 映射且高度/跨度匹配 desc，源/目标不重叠。
                    unsafe {
                        core::ptr::copy_nonoverlapping(src, dst, row_bytes);
                    }
                }
            }
            let published = lease.publish(pano_contracts::immediate_completion()).ok()?;
            Some(pano_contracts::ImageSurface::new(desc, published))
        };

        let upload_bgra8 =
            |bytes: &[u8], w: usize, h: usize| -> Option<pano_contracts::ImageSurface> {
                let mut desc = ImageDescriptor {
                    width: w as u32,
                    height: h as u32,
                    sample: SampleType::Unorm8,
                    channels: ChannelOrder::Bgra,
                    bits_per_sample: 8,
                    has_alpha: true,
                    valid_region: Rect {
                        x: 0,
                        y: 0,
                        width: w as u32,
                        height: h as u32,
                    },
                    ..ImageDescriptor::default()
                };
                desc.color.transfer = TransferFunction::Bt709;
                let lease = allocator
                    .allocate_image(&desc, Access::DEVICE_READ | Access::HOST_MAPPABLE)
                    .ok()?;
                {
                    let view = access.map_output(&lease, &desc).ok()?;
                    let plane = view.plane(0).ok()?;
                    let row_bytes = w * 4;
                    for y in 0..h {
                        let dst = plane.data.wrapping_add(y * plane.row_stride);
                        let src = bytes.as_ptr().wrapping_add(y * row_bytes);
                        // SAFETY: plane 由 MetalResourceAccess 映射且高度/跨度匹配 desc，源/目标不重叠。
                        unsafe {
                            core::ptr::copy_nonoverlapping(src, dst, row_bytes);
                        }
                    }
                }
                let published = lease.publish(pano_contracts::immediate_completion()).ok()?;
                Some(pano_contracts::ImageSurface::new(desc, published))
            };

        let upload_mesh = |pts: &[PanoMeshTexCoord]| -> Option<pano_contracts::BufferSurface> {
            let desc = BufferDescriptor {
                byte_size: (pts.len() * 8) as u64,
                element_stride: 8,
            };
            let lease = allocator
                .allocate(
                    desc.byte_size,
                    Access::DEVICE_READ | Access::HOST_MAPPABLE,
                    pano_contracts::NativeLayoutToken::default(),
                )
                .ok()?;
            let mut raw = Vec::with_capacity(pts.len() * 8);
            for p in pts {
                raw.extend_from_slice(&p.u.to_ne_bytes());
                raw.extend_from_slice(&p.v.to_ne_bytes());
            }
            {
                let view = access.map_output_buffer(&lease, &desc).ok()?;
                // SAFETY: shared buffer 长度等于 raw.len()。
                unsafe {
                    core::ptr::copy_nonoverlapping(raw.as_ptr(), view.data(), raw.len());
                }
            }
            let published = lease.publish(pano_contracts::immediate_completion()).ok()?;
            Some(pano_contracts::BufferSurface::new(desc, published))
        };

        let (Some(slave_surf), Some(master_surf), Some(seam_surf), Some(m_mesh), Some(s_mesh)) = (
            upload_rgba16f(&slave_host),
            upload_rgba16f(&master_host),
            upload_bgra8(&seam_bgra, seam_w, seam_h),
            upload_mesh(&master_mesh),
            upload_mesh(&slave_mesh),
        ) else {
            return;
        };

        let out_desc = ImageDescriptor {
            width: out_w as u32,
            height: out_h as u32,
            sample: SampleType::Float16,
            channels: ChannelOrder::Rgba,
            bits_per_sample: 16,
            has_alpha: true,
            valid_region: Rect {
                x: 0,
                y: 0,
                width: out_w as u32,
                height: out_h as u32,
            },
            ..ImageDescriptor::default()
        };

        for (projection, fov_deg, eyez) in [
            (ReframeProjection::Perspective, 95.0_f32, 0.0_f32),
            (ReframeProjection::Perspective, 122.0_f32, 0.65_f32),
            (ReframeProjection::Natural, 120.0_f32, 0.0_f32),
            (ReframeProjection::Equidistant, 95.0_f32, 0.0_f32),
            (ReframeProjection::Stereographic, 95.0_f32, 0.0_f32),
        ] {
            let camera = ReframeCamera {
                yaw_deg: 25.0,
                pitch_deg: 5.0,
                roll_deg: -10.0,
                fov_deg,
                projection,
                eyez,
            };
            let Ok(m_reframe) = camera.compose_reframe_matrix(&GlobalRotation3::default()) else {
                return;
            };
            let params = DirectReframeKernelParameters {
                output_width: out_w as u32,
                output_height: out_h as u32,
                mesh_width: mesh_w as u32,
                mesh_height: mesh_h as u32,
                projection: projection as u32,
                flags: reframe_flags::HAS_SLAVE
                    | reframe_flags::HAS_MASTER
                    | reframe_flags::HAS_SEAM,
                fov_deg: camera.fov_deg,
                stitch_width: 0.2,
                texture_scale: 1.0,
                ext_alpha_ratio: 0.0,
                edge_ext_alpha_ratio: 0.0,
                cpst_weight: 0.0,
                eyez: camera.eyez,
                m_reframe,
            };

            let request = ComputeRequest {
                kernel: DIRECT_REFRAME_RGBA16F_KERNEL.to_owned(),
                image_input_count: 3,
                buffer_input_count: 2,
                output_count: 1,
                parameter_bytes: DirectReframeKernelParameters::BYTES,
                output: out_desc,
            };
            assert!(compute.supports(&request));
            let Ok(out_lease) =
                allocator.allocate_image(&out_desc, Access::DEVICE_WRITE | Access::HOST_MAPPABLE)
            else {
                return;
            };
            let mut outputs = vec![out_lease];
            let leases = compute.submit(
                &request,
                &[slave_surf.clone(), master_surf.clone(), seam_surf.clone()],
                &[m_mesh.clone(), s_mesh.clone()],
                &params.to_bytes(),
                &mut outputs,
            );
            assert!(leases.is_ok(), "Metal DirectReframe 派发失败: {leases:?}");
            let Ok(leases) = leases else { return };
            let Ok(out_tex) = pool.texture_for(leases[0].descriptor(), 0) else {
                return;
            };
            let mut gpu_half = vec![0_u16; out_w * out_h * 4];
            // SAFETY: out_tex 为刚提交完成的 RGBA16Float 纹理，尺寸 out_w×out_h。
            let Ok(()) = (unsafe {
                read_back_rgba16_float(&context, out_tex, out_w, out_h, &mut gpu_half, out_w * 8)
            }) else {
                return;
            };

            let slave_span = Rgba16FloatSpan {
                data: &slave_host.half_bits,
                width: slave_host.width,
                height: slave_host.height,
                row_stride: slave_host.row_stride,
            };
            let master_span = Rgba16FloatSpan {
                data: &master_host.half_bits,
                width: master_host.width,
                height: master_host.height,
                row_stride: master_host.row_stride,
            };
            let host_out = render_direct_reframe_rgba16f_host(
                Some(&slave_span),
                Some(&master_span),
                Some((&seam_bgra, seam_w, seam_h, seam_w * 4)),
                &master_mesh,
                &slave_mesh,
                &params,
            );
            assert!(host_out.is_ok());
            let Ok(host_out) = host_out else { return };

            let mut max_diff = 0.0_f32;
            for (g, h) in gpu_half.iter().zip(host_out.half_bits.iter()) {
                let dg = pano_core::half::decode_binary16(*g);
                let dh = pano_core::half::decode_binary16(*h);
                max_diff = max_diff.max((dg - dh).abs());
            }
            assert!(
                max_diff < 0.02,
                "Metal GPU 与 Host CPU DirectReframe 数值不一致 ({projection:?}): max_diff={max_diff}"
            );
        }
    }
}
