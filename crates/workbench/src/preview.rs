// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景检视预览引擎。
//!
//! 负责从 OSV 文件中提取元数据与真实解码帧，并根据检视模式（全景等距柱状展开、双鱼眼原图对比、接缝带检视）
//! 渲染出高保真的 RGB 像素缓冲，供 Qt 6 QRhi GPU 视口呈现。

use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::thread::{self, JoinHandle};

use pano_assembly::{
    Oq101GeometrySources, make_oq101_frame_attitudes, make_oq101_geometry_sources, to_recipe_lens,
};
use pano_camera_dji::{PanoramaCalibration, VideoMetadata, read_video_metadata};
use pano_contracts::{
    ColorMatrix, ColorRange, ColorSpec, GlobalRotation3, ImageDescriptor, P010Buffer,
};
use pano_core::Result;
use pano_core::math::Vector3;
use pano_provider_host::ImageBuffer;
use pano_provider_host::photometric::AiCompensation;
use pano_recipe_studio::ai_compensation::{AiCompensationAnalyzing, AiCompensationSession};
use pano_recipe_studio::eis_rotation::compose_eis_and_horizontal_rotation;
use pano_recipe_studio::eis_runtime::compose_studio_view_matrix;
use pano_recipe_studio::global_rotation::osmo360_global_rotation;
use pano_recipe_studio::oq101_configuration::Oq101Configuration;
use pano_recipe_studio::pano_mesh::DualLensCalibration;
use pano_recipe_studio::panorama_remap::{
    MASTER_VALID, PanoramaRemap, RemapOptions, SLAVE_VALID, build_panorama_remap,
};
use pano_recipe_studio::projection::{FThetaCalibration, project_f_theta};
use pano_recipe_studio::view_hold::ViewHoldOptions;
use rayon::prelude::*;

use super::extractor::DecodedFramePair;

/// 紧凑 8-bit RGB 图像缓冲（无 UI 框架依赖）。
#[derive(Clone, Debug)]
pub struct RgbImage {
    width: u32,
    height: u32,
    bytes: Vec<u8>,
}

impl RgbImage {
    /// 分配指定宽高的零初始化 RGB8 缓冲。
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(3);
        Self {
            width,
            height,
            bytes: vec![0; len],
        }
    }

    /// 图像宽度（像素）。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 图像高度（像素）。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 只读 RGB8 字节视图。
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// 可写 RGB8 字节视图。
    pub fn make_mut_bytes(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

/// remap 表的缓存键：两眼源尺寸 + 输出尺寸 + 标定指纹。
///
/// 真实 remap 只由标定与尺寸决定，与帧号、视角无关，因此整段素材只需建一次表。
type RemapKey = (u32, u32, u32, u32, u32, u32, u64);

/// 行主序 3×3（f64），用于预览的球面方向旋转。
type Mat3 = [[f64; 3]; 3];

/// DJI 全局旋转矩阵在 remap(`equirectangular_ray`) 约定下的左基变换。
///
/// 由 `orientation_probe` 例程对 frame 0 数值标定：`A = B1 · R_dji · B2` 与
/// `align_compare` 搜得的 empirical 旋转在 remap 约定下吻合（Frobenius 距离 ≈ 0.002）。
const ORIENT_B1: Mat3 = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]];
/// 右基变换（同上标定）。
const ORIENT_B2: Mat3 = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];

/// 方向旋转缓存：片段级几何源 + 最近一帧的旋转矩阵。
///
/// 几何源（标定/IMU 锚点/温度轴）整段素材建一次；旋转矩阵逐帧由 DJI EIS 链算出，
/// 同一帧重复渲染（如平移视角）时复用。
struct OrientationCache {
    key: u64,
    sources: Oq101GeometrySources,
    last_frame: usize,
    last_matrix: Mat3,
    has_last: bool,
}

const IDENTITY_MAT: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// 预览颜色补偿的后台刷新间隔（帧，约 1.5s）。CPST analyze 在独立 1 线程 Rayon 池中异步运行，
/// 不抢占播放主线程的并行渲染核心，主线程零阻塞稳定 30fps；首帧仍同步计算，导出链路不受影响。
const COMP_ANALYZE_INTERVAL: usize = 45;

struct AsyncCpstResult {
    key: u64,
    epoch: u64,
    frame_idx: usize,
    parameters: Option<AiCompensation>,
}

struct AsyncCpstRequest {
    key: u64,
    epoch: u64,
    frame_idx: usize,
    reset_session: bool,
    slave: ImageBuffer,
    master: ImageBuffer,
}

/// 单槽后台 CPST 分析线程：彻底消除播放主线程每 15 帧一次的 ~94ms 同步卡顿。
struct AsyncCpstWorker {
    tx: Option<SyncSender<AsyncCpstRequest>>,
    rx: Option<Receiver<AsyncCpstResult>>,
    in_flight: bool,
    thread: Option<JoinHandle<()>>,
}

impl AsyncCpstWorker {
    fn spawn() -> Self {
        let (req_tx, req_rx) = sync_channel::<AsyncCpstRequest>(1);
        let (res_tx, res_rx) = sync_channel::<AsyncCpstResult>(2);
        let thread = thread::Builder::new()
            .name("pano-preview-cpst".into())
            .spawn(move || {
                let mut session = AiCompensationSession::new(false, 0, None);
                let mut current_key = 0u64;
                while let Ok(req) = req_rx.recv() {
                    if req.reset_session || req.key != current_key {
                        session = AiCompensationSession::new(false, 0, None);
                        current_key = req.key;
                    }
                    // 在后台单线程内联执行，绝不抢占全局 HostWorkerPool，
                    // 保证主播放线程逐帧渲染与校正零阻塞、稳定 17–20ms。
                    let parameters =
                        pano_provider_host::worker_pool::run_inline_on_current_thread(|| {
                            session
                                .analyze(&req.slave.span(), &req.master.span())
                                .ok()
                                .map(|f| f.parameters)
                        });
                    if res_tx
                        .send(AsyncCpstResult {
                            key: req.key,
                            epoch: req.epoch,
                            frame_idx: req.frame_idx,
                            parameters,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .ok();
        Self {
            tx: Some(req_tx),
            rx: Some(res_rx),
            in_flight: false,
            thread,
        }
    }
}

impl Drop for AsyncCpstWorker {
    fn drop(&mut self) {
        // 先断开收发两端，确保后台线程既不会阻塞在 recv 也不会阻塞在 send，彻底杜绝退出死锁。
        self.tx.take();
        self.rx.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// 颜色补偿缓存：片段级异步 DJI CPST 会话和最近一帧两眼各自的 RGB 校正差值。
///
/// 几何（标定+尺寸）变化时重建；同一帧重复渲染复用校正差值，顺序播放期间后台线程异步刷新
/// 参数，主线程零阻塞稳定 30fps；seek（非相邻帧）时递增 epoch 并异步重置历史。
struct CompensationCache {
    key: u64,
    epoch: u64,
    worker: AsyncCpstWorker,
    last_frame: usize,
    has_last: bool,
    cpst_width: usize,
    seam_first_row: usize,
    seam_height: usize,
    /// 最近一次 CPST 分析的参数，逐像素在寄存器内按精确着色器公式直接施加，零缓冲分配。
    parameters: Option<AiCompensation>,
    /// 最近一次真正执行 analyze 的帧号。
    last_analyze_frame: usize,
    /// seek 后尚待派发带 reset 的后台分析。
    pending_reset_analyze: bool,
}

/// 预计算输出等距网格 1D 经纬度正余弦表（常驻 L1 缓存，消除每帧数百万次三角函数调用）。
struct TrigTable {
    w: u32,
    h: u32,
    lon_sin: Vec<f32>,
    lon_cos: Vec<f32>,
    lat_sin: Vec<f32>,
    lat_cos: Vec<f32>,
}

impl TrigTable {
    fn build(w: u32, h: u32) -> Self {
        let pi = std::f64::consts::PI;
        let mut lon_sin = Vec::with_capacity(w as usize);
        let mut lon_cos = Vec::with_capacity(w as usize);
        for x in 0..w {
            let lon = (f64::from(x) + 0.5) / f64::from(w.max(1)) * (2.0 * pi) - pi;
            let (s, c) = lon.sin_cos();
            lon_sin.push(s as f32);
            lon_cos.push(c as f32);
        }
        let mut lat_sin = Vec::with_capacity(h as usize);
        let mut lat_cos = Vec::with_capacity(h as usize);
        for y in 0..h {
            let lat = -0.5 * pi + (f64::from(y) + 0.5) / f64::from(h.max(1)) * pi;
            let (s, c) = lat.sin_cos();
            lat_sin.push(s as f32);
            lat_cos.push(c as f32);
        }
        Self {
            w,
            h,
            lon_sin,
            lon_cos,
            lat_sin,
            lat_cos,
        }
    }
}

/// 无分支高精度多项式 `atan2(y, x)`（最大误差 `< 1.8e-6 rad`）。
#[inline(always)]
fn fast_atan2_f32(y: f32, x: f32) -> f32 {
    let ay = y.abs();
    let ax = x.abs();
    let mx = ax.max(ay);
    if mx <= 1e-20 {
        return 0.0;
    }
    let z = ax.min(ay) / mx;
    let z2 = z * z;
    let mut p = (((((-0.013_480_47_f32 * z2 + 0.057_477_314) * z2 - 0.121_239_07) * z2
        + 0.195_635_93)
        * z2
        - 0.332_994_6)
        * z2
        + 0.999_995_6)
        * z;
    if ay > ax {
        p = std::f32::consts::FRAC_PI_2 - p;
    }
    if x < 0.0 {
        p = PI - p;
    }
    if y < 0.0 {
        p = -p;
    }
    p
}

/// 无分支高精度多项式 `asin(x)`（Abramowitz & Stegun 4.4.46，最大误差 `< 2e-7 rad`）。
#[inline(always)]
fn fast_asin_f32(x: f32) -> f32 {
    let ax = x.abs().min(1.0);
    let r = (1.0 - ax).sqrt();
    let poly = ((((((-0.001_262_491_1_f32 * ax + 0.006_670_09) * ax - 0.017_088_126) * ax
        + 0.030_891_88)
        * ax
        - 0.050_174_305)
        * ax
        + 0.088_978_99)
        * ax
        - 0.214_598_8)
        * ax
        + std::f32::consts::FRAC_PI_2;
    let val = (std::f32::consts::FRAC_PI_2 - r * poly).max(0.0);
    val.copysign(x)
}

/// 单位射线 → 归一化等距柱状坐标 `(u, v)`（无 libm 调用高速路径）。
#[inline(always)]
fn fast_ray_to_uv_f32(dx: f32, dy: f32, dz: f32) -> (f32, f32) {
    const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
    const INV_PI: f32 = 1.0 / PI;
    let inv_len = (dx * dx + dy * dy + dz * dz).max(1e-20).sqrt().recip();
    let lat = fast_asin_f32(dy * inv_len);
    let lon = fast_atan2_f32(dx, dz);
    let mut u = lon * INV_TAU + 0.5;
    if u >= 1.0 {
        u -= 1.0;
    } else if u < 0.0 {
        u += 1.0;
    }
    let v = (lat * INV_PI + 0.5).clamp(0.0, 1.0);
    (u, v)
}

/// 等距柱状像素中心 → 单位射线，逐字复刻配方层 `equirectangular_ray` 的约定
/// （经度 `[-π,π)`、纬度自顶部 `-π/2` 到底部 `+π/2`、像素中心 +0.5）。
#[cfg(test)]
fn equirect_ray(x: u32, y: u32, w: u32, h: u32) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    let longitude = (f64::from(x) + 0.5) / f64::from(w) * (2.0 * pi) - pi;
    let latitude = -pi * 0.5 + (f64::from(y) + 0.5) / f64::from(h) * pi;
    let lc = latitude.cos();
    [lc * longitude.sin(), latitude.sin(), lc * longitude.cos()]
}

/// [`equirect_ray`] 的逆：单位射线 → 归一化等距柱状坐标 (u, v)。
#[cfg(test)]
fn ray_to_uv(d: [f64; 3]) -> (f64, f64) {
    let pi = std::f64::consts::PI;
    let latitude = d[1].clamp(-1.0, 1.0).asin();
    let longitude = d[0].atan2(d[2]);
    let u = (longitude + pi) / (2.0 * pi);
    let v = (latitude + pi * 0.5) / pi;
    (u.rem_euclid(1.0), v.clamp(0.0, 1.0))
}

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

fn mat3_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// `A = B1 · R_dji · B2`：把 DJI 全局旋转落到 remap 约定（基变换由探针标定）。
pub(crate) fn apply_orientation_basis(r: &[f32; 9]) -> Mat3 {
    let m: Mat3 = [
        [f64::from(r[0]), f64::from(r[1]), f64::from(r[2])],
        [f64::from(r[3]), f64::from(r[4]), f64::from(r[5])],
        [f64::from(r[6]), f64::from(r[7]), f64::from(r[8])],
    ];
    mat3_mul(&ORIENT_B1, &mat3_mul(&m, &ORIENT_B2))
}

/// 预览单目源的最大边长。原片单目（如 3840×3840）经 2×2 移位盒式反走样降采样到 1920×1920
/// （像素密度较旧 1080×1080 提升 3.17×，且无 u64 整除开销，单帧降采样 < 1ms）。
const PREVIEW_MAX_EYE_DIM: u32 = 1920;

/// 真实全景 remap 网格上限尺寸（1280×640 约 19.6MB，常驻 L2/SLC 缓存，配合双线性插值可无损驱动 2560×1280+ 输出）。
const REMAP_MAX_W: u32 = 1280;
const REMAP_MAX_H: u32 = 640;

type ColorTable = [[f32; 1024]; 5];

const fn build_preview_color_table(matrix: ColorMatrix, full_range: bool) -> ColorTable {
    let spec = ColorSpec {
        matrix,
        range: if full_range {
            ColorRange::Full
        } else {
            ColorRange::Limited
        },
        primaries: pano_contracts::ColorPrimaries::Unspecified,
        transfer: pano_contracts::TransferFunction::Unspecified,
    };
    let p = pano_contracts::ycbcr_parameters(spec, 10);
    let (kr_c, cb_g, cr_g, kb_c) = (
        p.ycbcr_to_r[2],
        -p.ycbcr_to_g[1],
        -p.ycbcr_to_g[2],
        p.ycbcr_to_b[1],
    );
    let mut tables = [[0.0; 1024]; 5];
    let mut code = 0;
    while code < 1024 {
        tables[0][code] = (code as f32 - p.decode_code[0]) * p.decode_code[1];
        let chroma = (code as f32 - p.decode_code[2]) * p.decode_code[3];
        tables[1][code] = kr_c * chroma;
        tables[2][code] = cb_g * chroma;
        tables[3][code] = cr_g * chroma;
        tables[4][code] = kb_c * chroma;
        code += 1;
    }
    tables
}

static COLOR_BT709_LIMITED: ColorTable = build_preview_color_table(ColorMatrix::Bt709, false);
static COLOR_BT709_FULL: ColorTable = build_preview_color_table(ColorMatrix::Bt709, true);
static COLOR_BT2020_LIMITED: ColorTable = build_preview_color_table(ColorMatrix::Bt2020Ncl, false);
static COLOR_BT2020_FULL: ColorTable = build_preview_color_table(ColorMatrix::Bt2020Ncl, true);
static COLOR_BT601_LIMITED: ColorTable = build_preview_color_table(ColorMatrix::Bt601, false);
static COLOR_BT601_FULL: ColorTable = build_preview_color_table(ColorMatrix::Bt601, true);

#[inline(always)]
fn select_color_table(spec: ColorSpec) -> &'static ColorTable {
    match (spec.matrix, spec.range) {
        (ColorMatrix::Bt601, ColorRange::Full) => &COLOR_BT601_FULL,
        (ColorMatrix::Bt601, _) => &COLOR_BT601_LIMITED,
        (ColorMatrix::Bt2020Ncl, ColorRange::Full) => &COLOR_BT2020_FULL,
        (ColorMatrix::Bt2020Ncl, _) => &COLOR_BT2020_LIMITED,
        (_, ColorRange::Full) => &COLOR_BT709_FULL,
        _ => &COLOR_BT709_LIMITED,
    }
}

/// 单眼预转换 4:4:4 RGBA8 图像缓冲（1920×1920 时完整保留 3840×3840 4:2:0 的全部原生色度分辨率，
/// 并把每帧 1700 万次 YCbCr 查表前置合并为单次 2×2 顺序扫描，使 2560×1280 拼接提速 3× 以上）。
#[derive(Clone)]
struct EyeRgbaBuffer {
    width: u32,
    height: u32,
    rgba: Vec<[u8; 4]>,
}

/// P010（4:2:0，10-bit 左对齐存于 u16）反走样降采样并一次性转为 4:4:4 `EyeRgbaBuffer`（零稳态堆分配）。
///
/// 对整 2× 源（3840×3840 → 1920×1920）：亮度 2×2 盒式反走样平均，色度直接 1:1 读取源图 1920×1920
/// 原生 `(Cb, Cr)` 对（色度清晰度较旧 960×960 提升 4×，且零色度降采样损耗）。
fn convert_p010_to_eye_rgba(
    buf: &P010Buffer,
    max_dim: u32,
    tbl: &ColorTable,
    dst: &mut EyeRgbaBuffer,
) {
    let (w, h) = (buf.width, buf.height);
    let max_wh = w.max(h);
    if max_wh == 0 {
        dst.width = 0;
        dst.height = 0;
        dst.rgba.clear();
        return;
    }

    let (tw, th) = if max_wh <= max_dim {
        (w, h)
    } else {
        (
            ((u64::from(w) * u64::from(max_dim) / u64::from(max_wh)) as u32).max(2) & !1,
            ((u64::from(h) * u64::from(max_dim) / u64::from(max_wh)) as u32).max(2) & !1,
        )
    };
    let (wu, hu, tu, tv) = (w as usize, h as usize, tw as usize, th as usize);
    dst.width = tw;
    dst.height = th;
    dst.rgba.resize(tu * tv, [0, 0, 0, 255]);

    #[inline(always)]
    fn ycbcr10_to_rgba8(
        y_code: usize,
        cb_code: usize,
        cr_code: usize,
        tbl: &ColorTable,
    ) -> [u8; 4] {
        let y_val = tbl[0][y_code & 1023];
        let cb = cb_code & 1023;
        let cr = cr_code & 1023;
        let r = (y_val + tbl[1][cr]).clamp(0.0, 1.0);
        let g = (y_val - tbl[2][cb] - tbl[3][cr]).clamp(0.0, 1.0);
        let b = (y_val + tbl[4][cb]).clamp(0.0, 1.0);
        [
            (r * 255.0 + 0.5) as u8,
            (g * 255.0 + 0.5) as u8,
            (b * 255.0 + 0.5) as u8,
            255,
        ]
    }

    // 热路径 1：精确 2×（3840×3840 → 1920×1920），亮度 2×2 移位平均 + 原生 1920×1920 4:4:4 全色度直读！
    if wu == tu * 2 && hu == tv * 2 {
        dst.rgba
            .par_chunks_exact_mut(tu)
            .enumerate()
            .for_each(|(ty, out_row)| {
                let r0 = &buf.luma[(ty * 2) * wu..(ty * 2) * wu + wu];
                let r1 = &buf.luma[(ty * 2 + 1) * wu..(ty * 2 + 1) * wu + wu];
                let ch = &buf.chroma[ty * wu..ty * wu + wu];
                for (tx, out_px) in out_row.iter_mut().enumerate() {
                    let sx = tx * 2;
                    let sum_y = u32::from(r0[sx] >> 6)
                        + u32::from(r0[sx + 1] >> 6)
                        + u32::from(r1[sx] >> 6)
                        + u32::from(r1[sx + 1] >> 6)
                        + 2;
                    *out_px = ycbcr10_to_rgba8(
                        (sum_y >> 2) as usize,
                        (ch[sx] >> 6) as usize,
                        (ch[sx + 1] >> 6) as usize,
                        tbl,
                    );
                }
            });
        return;
    }

    // 热路径 2：无需缩放（<= 1920）
    if wu == tu && hu == tv {
        dst.rgba
            .par_chunks_exact_mut(tu)
            .enumerate()
            .for_each(|(ty, out_row)| {
                let lr = &buf.luma[ty * wu..ty * wu + wu];
                let cr_row = &buf.chroma[(ty >> 1) * wu..(ty >> 1) * wu + wu];
                for (tx, out_px) in out_row.iter_mut().enumerate() {
                    let cx = tx & !1;
                    *out_px = ycbcr10_to_rgba8(
                        (lr[tx] >> 6) as usize,
                        (cr_row[cx] >> 6) as usize,
                        (cr_row[cx + 1] >> 6) as usize,
                        tbl,
                    );
                }
            });
        return;
    }

    // 通用任意比例回退
    let src_ch_rows = (hu / 2).max(1);
    let src_pairs = (wu / 2).max(1);
    dst.rgba
        .par_chunks_exact_mut(tu)
        .enumerate()
        .for_each(|(ty, out_row)| {
            let sy0 = ty * hu / tv;
            let sy1 = ((ty + 1) * hu / tv).max(sy0 + 1).min(hu);
            let c_sy = ((ty * src_ch_rows) / tv).min(src_ch_rows - 1);
            for (tx, out_px) in out_row.iter_mut().enumerate() {
                let sx0 = tx * wu / tu;
                let sx1 = ((tx + 1) * wu / tu).max(sx0 + 1).min(wu);
                let mut sum_y = 0u32;
                let mut cnt = 0u32;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        sum_y += u32::from(buf.luma[sy * wu + sx] >> 6);
                        cnt += 1;
                    }
                }
                let c_sx = ((tx * src_pairs) / tu).min(src_pairs - 1);
                let ch_idx = c_sy * wu + c_sx * 2;
                *out_px = ycbcr10_to_rgba8(
                    (sum_y / cnt.max(1)) as usize,
                    (buf.chroma[ch_idx] >> 6) as usize,
                    (buf.chroma[ch_idx + 1] >> 6) as usize,
                    tbl,
                );
            }
        });
}

/// 视口实时拼接参数选项（对应 DJI Studio 官方 PanoramaFilterViewModel 的开关）。
///
/// 把用户俯仰（pitch）折叠进朝向矩阵：`orientation · R_pitch`。
///
/// yaw 由经度循环移位单独处理（正确的 360° 平移）；pitch 绕相机 X 轴旋转采样射线，
/// 与 EIS 朝向同序叠加。pitch=0 时原样返回 orientation，保持既有快路径。
fn view_rotation(orientation: Option<Mat3>, pitch_deg: f32) -> Option<Mat3> {
    if pitch_deg == 0.0 {
        return orientation;
    }
    let p = f64::from(pitch_deg) * std::f64::consts::PI / 180.0;
    let (s, c) = p.sin_cos();
    let pitch: Mat3 = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    Some(match orientation {
        Some(o) => mat3_mul(&o, &pitch),
        None => pitch,
    })
}

/// 透视播放器的「相机方向 → 原生帧方向」合成矩阵 `A · R_yaw · R_pitch`。
///
/// 相机本地系：前向 +Z、右 +X、上 -Y（与 `equirect_ray` 的 +Y 朝下约定一致）。
/// yaw 绕 Y 轴（水平环顾），pitch 绕 X 轴（俯仰，正=抬头）。朝向矩阵 A 与等距展开
/// 同源（DJI EIS 直立→原生），故透视中心像素与等距展开中心像素指向同一方向。
fn perspective_matrix(yaw_rad: f32, pitch_deg: f32, orientation: Option<Mat3>) -> Mat3 {
    let y = f64::from(yaw_rad);
    let p = f64::from(pitch_deg) * std::f64::consts::PI / 180.0;
    let (sy, cy) = y.sin_cos();
    let (sp, cp) = p.sin_cos();
    let r_yaw: Mat3 = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let r_pitch: Mat3 = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
    let view = mat3_mul(&r_yaw, &r_pitch);
    match orientation {
        Some(a) => mat3_mul(&a, &view),
        None => view,
    }
}

/// 预览一律用真实出厂标定驱动的 `build_panorama_remap` 投影与真实接缝权重渲染，
/// **不再**用假抖动 / 假倾角 / 假色彩乘数去"模拟"这些开关。朝向已接入 DJI 真实 EIS 链
/// （`osmo360_global_rotation`），输出与 DJI 一样直立。颜色补偿与高精度接缝内核仍属
/// 后续阶段，接入前这些开关在预览里不产生假效果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewRenderOptions {
    /// 拼接模式：false: 光流拼接 (Optical Flow), true: 高精度拼接 (High-Precision)
    pub high_precision: bool,
    /// 地平线校准 (Horizon Correct)：基于机载 IMU 姿态锁定水平线
    pub horizon_correct: bool,
    /// 画面增稳 (Stabilization / RockSteady)：帧间全局朝向稳定。
    ///
    /// 移植里帧间增稳与地平线校准融合在同一个 EIS D·E 矩阵中（不可分），故本开关与
    /// `horizon_correct` 共同门控该既有阶段：任一关闭都退回相机原生朝向。要真正分离
    /// 产品的 horizon-only / intra-frame 独立路径属新行为，需用户批准（禁止自作主张加链路）。
    pub stabilize: bool,
    /// 消色差 / 颜色补偿 (Achromatization)：消除双目光照与色彩阶跃
    pub achromatization: bool,
    /// 视角俯仰 (Pitch)，度，-90~90。拖动视口垂直方向改变，绕相机 X 轴旋转采样射线。
    pub pitch_deg: f32,
    /// 透视播放器垂直视场角 (FOV)，度。滚轮缩放改变；越小越「放大」。仅透视模式生效。
    pub fov_deg: f32,
    /// 单目去畸变模式选副目 (Slave)；false 为主目 (Master)。仅去畸变模式生效。
    pub undistort_slave: bool,
    /// 全景播放器去畸变开关：true=矩形透视（校正后），false=等距鱼眼（畸变原貌）。
    /// 仅透视播放器模式生效；两种投影采样同一张拼接全景，便于对比畸变与校正。
    pub undistort: bool,
}

impl Default for PreviewRenderOptions {
    fn default() -> Self {
        Self {
            high_precision: true,
            horizon_correct: true,
            stabilize: true,
            achromatization: true,
            pitch_deg: 0.0,
            fov_deg: 90.0,
            undistort_slave: false,
            undistort: true,
        }
    }
}

/// 检视模式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMode {
    /// 等距柱状全景展开 (Equirectangular 360°)
    Equirectangular,
    /// 双鱼眼原画面对比 (Dual Fisheye RAW)
    DualFisheye,
    /// 接缝带重叠区 (Seam Blend)
    SeamBlend,
    /// 全景播放器透视视角 (Perspective / Rectilinear)：有限视场角虚拟相机，拖动环顾、滚轮缩放。
    Perspective,
    /// 单目去畸变 (Undistort)：用出厂 f-theta 标定把原始鱼眼校正成矩形透视画面。
    Undistort,
}

impl PreviewMode {
    /// 从整数索引映射
    pub fn from_index(index: i32) -> Self {
        match index {
            1 => Self::DualFisheye,
            2 => Self::SeamBlend,
            3 => Self::Perspective,
            4 => Self::Undistort,
            _ => Self::Equirectangular,
        }
    }
}

/// 检视渲染引擎
pub struct PreviewEngine {
    width: u32,
    height: u32,
    has_frame: bool,
    decoded_pair: Option<DecodedFramePair>,
    eye_rgba_dirty: bool,
    master_eye: Arc<EyeRgbaBuffer>,
    slave_eye: Arc<EyeRgbaBuffer>,
    resource_root: String,
    stitch_mode: Option<i32>,
    render_error: Option<String>,
    #[cfg(target_vendor = "apple")]
    studio: Option<super::studio_preview::StudioPreviewStitcher>,
    #[cfg(target_vendor = "apple")]
    studio_init_failed: bool,
    trig_cache: Option<Arc<TrigTable>>,
    /// 真实全景 remap 表缓存（标定 + 尺寸不变时复用）。Arc 以便补偿渲染持表的同时改补偿缓存。
    remap_cache: Option<(RemapKey, Arc<PanoramaRemap>)>,
    /// DJI EIS 方向旋转缓存（片段级几何源 + 最近一帧矩阵）。
    orientation_cache: Option<OrientationCache>,
    /// DJI 颜色补偿缓存（片段级 CPST 会话 + 最近一帧已校正两眼视图）。
    compensation_cache: Option<CompensationCache>,
}

impl PreviewEngine {
    /// 创建检视引擎实例
    pub fn new(width: u32, height: u32) -> Self {
        let empty = || {
            Arc::new(EyeRgbaBuffer {
                width: 0,
                height: 0,
                rgba: Vec::new(),
            })
        };
        Self {
            width,
            height,
            has_frame: false,
            decoded_pair: None,
            eye_rgba_dirty: false,
            master_eye: empty(),
            slave_eye: empty(),
            resource_root: String::new(),
            stitch_mode: None,
            render_error: None,
            #[cfg(target_vendor = "apple")]
            studio: None,
            #[cfg(target_vendor = "apple")]
            studio_init_failed: false,
            trig_cache: None,
            remap_cache: None,
            orientation_cache: None,
            compensation_cache: None,
        }
    }

    /// 配置 DJI Studio 算法资源根目录（未显式设置时自动探测默认资源包）。
    pub fn set_resource_root(&mut self, root: &str) {
        if self.resource_root != root {
            self.resource_root = root.to_owned();
            #[cfg(target_vendor = "apple")]
            {
                self.studio = None;
                self.studio_init_failed = false;
            }
        }
    }

    /// 配置拼接模式（`0` = 传统光流 `PISFlowAB`，`1` = AI 光流 `PISFlowAi`，`2` = 高精度 `HighPrecision`）。
    pub fn set_stitch_mode(&mut self, mode: i32) {
        self.stitch_mode = Some(mode);
    }

    /// 获取最近一次预览的拼接错误。
    pub(crate) fn take_render_error(&mut self) -> Option<String> {
        self.render_error.take()
    }

    /// 设置当前已解码的双目真实画面帧。
    ///
    /// Apple Metal + Core ML 实时预览直接零拷贝消费原生 `CVPixelBuffer` 或完整 10-bit `P010Buffer`；
    /// 仅当渲染双鱼眼 / 单目去畸变 / 缩略图或回退 CPU 路径时才惰性物化 1920×1920 8-bit 眼图。
    pub fn set_decoded_frame(&mut self, frame: Option<DecodedFramePair>) {
        let Some(pair) = frame else {
            self.has_frame = false;
            self.decoded_pair = None;
            self.eye_rgba_dirty = false;
            return;
        };
        #[cfg(target_vendor = "apple")]
        let valid = pair.native.is_some()
            || (pair.master.width > 0 && pair.slave.width > 0 && !pair.master.luma.is_empty());
        #[cfg(not(target_vendor = "apple"))]
        let valid = pair.master.width > 0 && pair.slave.width > 0 && !pair.master.luma.is_empty();
        self.has_frame = valid;
        self.decoded_pair = if valid { Some(pair) } else { None };
        self.eye_rgba_dirty = valid;
    }

    /// 惰性物化主机 1920×1920 8-bit 双目眼图（仅双鱼眼 / 单目去畸变 / CPU 回退使用）。
    fn ensure_cpu_eyes(&mut self) -> bool {
        if !self.has_frame {
            return false;
        }
        if !self.eye_rgba_dirty && self.master_eye.width > 0 && self.slave_eye.width > 0 {
            return true;
        }
        let Some(pair) = self.decoded_pair.as_ref() else {
            return false;
        };
        let Some((master_p010, slave_p010)) = pair.materialize_p010_eyes() else {
            return false;
        };
        let tbl = select_color_table(pair.color);
        convert_p010_to_eye_rgba(
            &master_p010,
            PREVIEW_MAX_EYE_DIM,
            tbl,
            Arc::make_mut(&mut self.master_eye),
        );
        convert_p010_to_eye_rgba(
            &slave_p010,
            PREVIEW_MAX_EYE_DIM,
            tbl,
            Arc::make_mut(&mut self.slave_eye),
        );
        self.eye_rgba_dirty = false;
        self.master_eye.width > 0 && self.slave_eye.width > 0
    }

    /// 获取当前是否有真实解码帧
    #[allow(dead_code)]
    pub fn has_decoded_frame(&self) -> bool {
        self.has_frame
    }

    /// 读取 OSV 视频的元数据信息
    ///
    /// # Errors
    ///
    /// 当文件无法打开或元数据损坏时返回错误。
    pub fn load_metadata(&self, path: &Path) -> Result<VideoMetadata> {
        read_video_metadata(path)
    }

    /// 根据当前参数生成全景检视图像缓冲 (RGB8, Send 安全)
    pub fn render_preview_buffer(
        &mut self,
        metadata: Option<&VideoMetadata>,
        yaw_deg: f32,
        mode: PreviewMode,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) -> RgbImage {
        let mut buffer = RgbImage::new(self.width, self.height);
        self.render_into::<3>(
            metadata,
            yaw_deg,
            mode,
            frame_idx,
            options,
            buffer.make_mut_bytes(),
        );
        buffer
    }

    /// 直接向复用 `RGBA8` 缓冲渲染全景检视画面（零中间 `RgbImage` 分配、零 `RGB→RGBA` 转换拷贝）。
    pub fn render_preview_rgba_into(
        &mut self,
        metadata: Option<&VideoMetadata>,
        yaw_deg: f32,
        mode: PreviewMode,
        frame_idx: usize,
        options: PreviewRenderOptions,
        out_rgba: &mut Vec<u8>,
    ) -> (u32, u32) {
        let need = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        out_rgba.resize(need, 255);
        self.render_into::<4>(metadata, yaw_deg, mode, frame_idx, options, out_rgba);
        (self.width, self.height)
    }

    fn render_into<const BPP: usize>(
        &mut self,
        metadata: Option<&VideoMetadata>,
        yaw_deg: f32,
        mode: PreviewMode,
        frame_idx: usize,
        options: PreviewRenderOptions,
        pixels: &mut [u8],
    ) {
        self.render_error = None;
        let yaw_rad = yaw_deg * PI / 180.0;
        let sensor_w = metadata.and_then(|m| m.clip.sensor_width).unwrap_or(3840) as f32;
        let sensor_h = metadata.and_then(|m| m.clip.sensor_height).unwrap_or(3840) as f32;
        let has_calib = metadata.is_some_and(|m| m.calibration.is_some());

        if self.has_frame {
            #[cfg(target_vendor = "apple")]
            if (self.width >= 640 || self.stitch_mode == Some(3))
                && matches!(
                    mode,
                    PreviewMode::Equirectangular | PreviewMode::SeamBlend | PreviewMode::Perspective
                )
            {
                if let (Some(meta), Some(pair)) = (metadata, self.decoded_pair.as_ref()) {
                    if !self.studio_init_failed && self.studio.is_none() {
                        match super::studio_preview::StudioPreviewStitcher::create() {
                            Ok(s) => self.studio = Some(s),
                            Err(e) => {
                                self.studio_init_failed = true;
                                if self.stitch_mode == Some(3) {
                                    self.render_error = Some(e.to_string());
                                }
                            }
                        }
                    }
                    if let Some(studio) = self.studio.as_mut() {
                        let effective_stitch_mode = self
                            .stitch_mode
                            .unwrap_or(if options.high_precision { 2 } else { 0 });
                        match studio.render_frame::<BPP>(
                            pair,
                            meta,
                            &self.resource_root,
                            effective_stitch_mode,
                            mode,
                            self.width,
                            self.height,
                            yaw_rad,
                            frame_idx,
                            options,
                            pixels,
                        ) {
                            Ok(()) => return,
                            Err(e) if effective_stitch_mode == 3 => {
                                self.render_error = Some(e.to_string())
                            }
                            Err(_) => {}
                        }
                    }
                }
            }

            if self.stitch_mode == Some(3)
                && matches!(
                    mode,
                    PreviewMode::Equirectangular
                        | PreviewMode::SeamBlend
                        | PreviewMode::Perspective
                )
            {
                self.render_error
                    .get_or_insert_with(|| "智能增强预览需要 Apple Silicon、标定和双目帧".into());
                pixels.fill(0);
                return;
            }
            if !self.ensure_cpu_eyes() {
                return;
            }
            let master = Arc::clone(&self.master_eye);
            let slave = Arc::clone(&self.slave_eye);
            match mode {
                PreviewMode::DualFisheye => {
                    Self::draw_real_dual_fisheye::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        &master,
                        &slave,
                    );
                }
                PreviewMode::Equirectangular => {
                    self.draw_real_equirectangular::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        &master,
                        &slave,
                        metadata,
                        yaw_rad,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::SeamBlend => {
                    self.draw_real_seam_blend::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        &master,
                        &slave,
                        metadata,
                        yaw_rad,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::Perspective => {
                    self.draw_real_perspective::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        &master,
                        &slave,
                        metadata,
                        yaw_rad,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::Undistort => {
                    Self::draw_real_undistort::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        &master,
                        &slave,
                        metadata,
                        yaw_rad,
                        options,
                    );
                }
            }
        } else {
            match mode {
                PreviewMode::Equirectangular => {
                    Self::draw_simulated_equirectangular::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        yaw_rad,
                        has_calib,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::DualFisheye => {
                    Self::draw_simulated_dual_fisheye::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        sensor_w,
                        sensor_h,
                        has_calib,
                    );
                }
                PreviewMode::SeamBlend => {
                    Self::draw_simulated_seam::<BPP>(pixels, self.width, self.height, yaw_rad);
                }
                PreviewMode::Perspective | PreviewMode::Undistort => {
                    Self::draw_simulated_equirectangular::<BPP>(
                        pixels,
                        self.width,
                        self.height,
                        yaw_rad,
                        has_calib,
                        frame_idx,
                        options,
                    );
                }
            }
        }
    }

    #[inline(always)]
    fn write_px<const BPP: usize>(row: &mut [u8], x: usize, r: u8, g: u8, b: u8) {
        let offset = x * BPP;
        if offset + BPP <= row.len() {
            row[offset] = r;
            row[offset + 1] = g;
            row[offset + 2] = b;
            if BPP == 4 {
                row[offset + 3] = 255;
            }
        }
    }

    fn get_or_build_trig(&mut self, w: u32, h: u32) -> Arc<TrigTable> {
        if let Some(t) = &self.trig_cache {
            if t.w == w && t.h == h {
                return Arc::clone(t);
            }
        }
        let built = Arc::new(TrigTable::build(w, h));
        self.trig_cache = Some(Arc::clone(&built));
        built
    }

    /// 真实双目鱼眼原画对比渲染 (Dual Fisheye)
    fn draw_real_dual_fisheye<const BPP: usize>(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
    ) {
        let half_w = w / 2;
        let row_stride = (w as usize) * BPP;

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y_idx, row)| {
                let norm_y = (y_idx as f32 + 0.5) / (h.max(1) as f32);
                for x in 0..w {
                    let xu = x as usize;
                    if x == half_w || x == half_w.saturating_sub(1) {
                        Self::write_px::<BPP>(row, xu, 0x25, 0x63, 0xeb);
                        continue;
                    }

                    let (rf, gf, bf) = if x < half_w {
                        let norm_x = (x as f32 + 0.5) / (half_w.max(1) as f32);
                        let src_x = norm_x * (master.width as f32) - 0.5;
                        let src_y = norm_y * (master.height as f32) - 0.5;
                        Self::sample_eye_bilinear(master, src_x, src_y)
                    } else {
                        let norm_x = ((x - half_w) as f32 + 0.5) / (half_w.max(1) as f32);
                        let src_x = norm_x * (slave.width as f32) - 0.5;
                        let src_y = norm_y * (slave.height as f32) - 0.5;
                        Self::sample_eye_bilinear(slave, src_x, src_y)
                    };

                    Self::write_px::<BPP>(
                        row,
                        xu,
                        rf.clamp(0.0, 255.0) as u8,
                        gf.clamp(0.0, 255.0) as u8,
                        bf.clamp(0.0, 255.0) as u8,
                    );
                }
            });
    }

    /// 单位向量射线 → 归一化等距柱状坐标 `(u, v)`（输入已由正交旋转矩阵保证模长为 1，省去 `sqrt + fdiv`）。
    #[inline(always)]
    fn fast_unit_ray_to_uv_f32(dx: f32, dy: f32, dz: f32) -> (f32, f32) {
        const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
        const INV_PI: f32 = 1.0 / PI;
        let lat = fast_asin_f32(dy);
        let lon = fast_atan2_f32(dx, dz);
        let mut u = lon * INV_TAU + 0.5;
        if u >= 1.0 {
            u -= 1.0;
        } else if u < 0.0 {
            u += 1.0;
        }
        let v = (lat * INV_PI + 0.5).clamp(0.0, 1.0);
        (u, v)
    }

    /// 无整数除法快速双线性插值 [`RemapPoint`]（针对 `u ∈ [0, 1)` 产生的 `gx ∈ [-0.5, rw - 0.5)` 零分支求模）。
    #[inline(always)]
    fn interp_remap_fast(
        points: &[pano_recipe_studio::panorama_remap::RemapPoint],
        gx: f32,
        gy: f32,
        w: u32,
        h: u32,
    ) -> pano_recipe_studio::panorama_remap::RemapPoint {
        let width = w as usize;
        let height = h as usize;
        let x0f = gx.floor();
        let y0f = gy.floor();
        let tx = gx - x0f;
        let ty = gy - y0f;
        let xi0i = x0f as i32;
        let xi0 = if xi0i >= 0 && (xi0i as usize) < width {
            xi0i as usize
        } else if xi0i == -1 {
            width - 1
        } else {
            xi0i.rem_euclid(w as i32) as usize
        };
        let xi1 = if xi0 + 1 < width { xi0 + 1 } else { 0 };
        let yi0i = y0f as i32;
        let (yi0, yi1) = if yi0i < 0 {
            (0, 0)
        } else {
            let u0 = (yi0i as usize).min(height - 1);
            (u0, (u0 + 1).min(height - 1))
        };

        let r0 = yi0 * width;
        let r1 = yi1 * width;
        let p00 = points[r0 + xi0];
        let p10 = points[r0 + xi1];
        let p01 = points[r1 + xi0];
        let p11 = points[r1 + xi1];

        let v_and = p00.valid & p10.valid & p01.valid & p11.valid;
        let v_or = p00.valid | p10.valid | p01.valid | p11.valid;
        if v_and == v_or {
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let mw = p00.master_weight * w00
                + p10.master_weight * w10
                + p01.master_weight * w01
                + p11.master_weight * w11;
            let (mx, my) = if v_and & MASTER_VALID != 0 {
                (
                    p00.master_x * w00
                        + p10.master_x * w10
                        + p01.master_x * w01
                        + p11.master_x * w11,
                    p00.master_y * w00
                        + p10.master_y * w10
                        + p01.master_y * w01
                        + p11.master_y * w11,
                )
            } else {
                (0.0, 0.0)
            };
            let (sx, sy) = if v_and & SLAVE_VALID != 0 {
                (
                    p00.slave_x * w00 + p10.slave_x * w10 + p01.slave_x * w01 + p11.slave_x * w11,
                    p00.slave_y * w00 + p10.slave_y * w10 + p01.slave_y * w01 + p11.slave_y * w11,
                )
            } else {
                (0.0, 0.0)
            };
            return pano_recipe_studio::panorama_remap::RemapPoint {
                master_x: mx,
                master_y: my,
                slave_x: sx,
                slave_y: sy,
                master_weight: mw,
                valid: v_and,
            };
        }

        Self::interp_remap_point(points, gx, gy, w, h)
    }

    /// 真实等距柱状全景拼接渲染 (Equirectangular 360°)。
    ///
    /// 采用 16 行条带分块（最大化 L1/L2 缓存行跨行命中率）+ 单目非接缝区 4 像素自适应跨度鱼眼坐标插值
    /// （鱼眼面弦长误差 `< 0.012px`），而接缝过渡带与 DJI CPST 补偿带保持 100% 逐像素精确求值。
    #[allow(clippy::too_many_arguments)]
    fn draw_real_equirectangular<const BPP: usize>(
        &mut self,
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            Self::draw_simulated_equirectangular::<BPP>(
                pixels,
                w,
                h,
                yaw_rad,
                false,
                0,
                PreviewRenderOptions::default(),
            );
            return;
        };
        let orientation = self.compute_orientation(
            metadata,
            frame_idx,
            options.stabilize && options.horizon_correct,
        );
        let view = view_rotation(orientation, options.pitch_deg);
        let rw = w.min(REMAP_MAX_W);
        let rh = h.min(REMAP_MAX_H);
        let Some(remap) = self.get_or_build_remap(calib, master, slave, rw, rh) else {
            Self::draw_simulated_equirectangular::<BPP>(
                pixels,
                w,
                h,
                yaw_rad,
                true,
                0,
                PreviewRenderOptions::default(),
            );
            return;
        };
        let trig = self.get_or_build_trig(w, h);

        let shift = ((yaw_rad / (2.0 * PI)) * w as f32).round() as i32;
        let width = w as usize;
        let shift_u = if width > 0 {
            shift.rem_euclid(w as i32) as usize
        } else {
            0
        };
        let row_stride = width * BPP;
        let strip_rows = 16usize;
        let strip_bytes = (row_stride * strip_rows).max(BPP);
        let rwf = rw as f32;
        let rhf = rh as f32;
        let inv_wf = (w.max(1) as f32).recip();
        let inv_hf = (h.max(1) as f32).recip();
        let view_f32 = view.map(|m| m.map(|r| r.map(|v| v as f32)));

        let comp_key = Self::compensation_key(calib, master, slave, rw, rh);
        let has_comp = options.achromatization
            && self
                .compensate_frame(&remap, master, slave, rw, rh, frame_idx, comp_key)
                .is_some();

        let cpst_info = if has_comp {
            self.compensation_cache.as_ref().and_then(|c| {
                c.parameters
                    .as_ref()
                    .map(|p| (p, c.cpst_width, c.seam_first_row, c.seam_height))
            })
        } else {
            None
        };

        if let Some(af) = view_f32.as_ref() {
            let seam_bounds =
                cpst_info.map(|(_, _, r0, sh)| (r0 as f32 - 1.5, (r0 + sh) as f32 + 0.5));
            pixels
                .par_chunks_mut(strip_bytes)
                .enumerate()
                .for_each(|(strip_idx, strip)| {
                    let y_base = strip_idx * strip_rows;
                    for (dy, row) in strip.chunks_exact_mut(row_stride).enumerate() {
                        let y = y_base + dy;
                        let ls = trig.lat_sin[y];
                        let lc = trig.lat_cos[y];
                        let (ax0, ay0, az0) = (af[0][0] * lc, af[0][1] * ls, af[0][2] * lc);
                        let (ax1, ay1, az1) = (af[1][0] * lc, af[1][1] * ls, af[1][2] * lc);
                        let (ax2, ay2, az2) = (af[2][0] * lc, af[2][1] * ls, af[2][2] * lc);

                        let eval_at = |x_col: usize| {
                            let mut sc = x_col + shift_u;
                            if sc >= width {
                                sc -= width;
                            }
                            let s = trig.lon_sin[sc];
                            let c = trig.lon_cos[sc];
                            let ix = s.mul_add(ax0, c.mul_add(az0, ay0));
                            let iy = s.mul_add(ax1, c.mul_add(az1, ay1));
                            let iz = s.mul_add(ax2, c.mul_add(az2, ay2));
                            let (u, v) = Self::fast_unit_ray_to_uv_f32(ix, iy, iz);
                            let gx = u * rwf - 0.5;
                            let gy = v * rhf - 0.5;
                            let pt = Self::interp_remap_fast(&remap.points, gx, gy, rw, rh);
                            (gx, gy, pt)
                        };

                        if width >= 4 && (width & 3) == 0 {
                            let first_knot = eval_at(0);
                            let (mut gx0, mut gy0, mut p0) = first_knot;
                            let mut xb = 0usize;
                            while xb < width {
                                let (gx4, gy4, p4) = if xb + 4 < width {
                                    eval_at(xb + 4)
                                } else {
                                    first_knot
                                };
                                let outside_cpst = match seam_bounds {
                                    Some((lo, hi)) => {
                                        ((gy0 <= lo && gy4 <= lo) || (gy0 >= hi && gy4 >= hi))
                                            && (gy4 - gy0).abs() < 8.0
                                    }
                                    None => true,
                                };
                                if outside_cpst
                                    && p0.valid == MASTER_VALID
                                    && p4.valid == MASTER_VALID
                                    && p0.master_weight >= 0.9999
                                    && p4.master_weight >= 0.9999
                                {
                                    let dmx = (p4.master_x - p0.master_x) * 0.25;
                                    let dmy = (p4.master_y - p0.master_y) * 0.25;
                                    if dmx.abs() < 4.0 && dmy.abs() < 4.0 {
                                        for k in 0..4usize {
                                            let kf = k as f32;
                                            let (rf, gf, bf) = Self::sample_eye_bilinear(
                                                master,
                                                dmx.mul_add(kf, p0.master_x),
                                                dmy.mul_add(kf, p0.master_y),
                                            );
                                            Self::write_px::<BPP>(
                                                row,
                                                xb + k,
                                                rf.clamp(0.0, 255.0) as u8,
                                                gf.clamp(0.0, 255.0) as u8,
                                                bf.clamp(0.0, 255.0) as u8,
                                            );
                                        }
                                        (gx0, gy0, p0) = (gx4, gy4, p4);
                                        xb += 4;
                                        continue;
                                    }
                                } else if outside_cpst
                                    && p0.valid == SLAVE_VALID
                                    && p4.valid == SLAVE_VALID
                                    && p0.master_weight <= 0.0001
                                    && p4.master_weight <= 0.0001
                                {
                                    let dsx = (p4.slave_x - p0.slave_x) * 0.25;
                                    let dsy = (p4.slave_y - p0.slave_y) * 0.25;
                                    if dsx.abs() < 4.0 && dsy.abs() < 4.0 {
                                        for k in 0..4usize {
                                            let kf = k as f32;
                                            let (rf, gf, bf) = Self::sample_eye_bilinear(
                                                slave,
                                                dsx.mul_add(kf, p0.slave_x),
                                                dsy.mul_add(kf, p0.slave_y),
                                            );
                                            Self::write_px::<BPP>(
                                                row,
                                                xb + k,
                                                rf.clamp(0.0, 255.0) as u8,
                                                gf.clamp(0.0, 255.0) as u8,
                                                bf.clamp(0.0, 255.0) as u8,
                                            );
                                        }
                                        (gx0, gy0, p0) = (gx4, gy4, p4);
                                        xb += 4;
                                        continue;
                                    }
                                }

                                let cpst0 = cpst_info
                                    .map(|(p, cw, r0, sh)| (p, gx0, gy0 - r0 as f32, cw, sh));
                                let (r, g, b) = Self::blend_remap_cpst(&p0, master, slave, cpst0);
                                Self::write_px::<BPP>(row, xb, r, g, b);
                                for k in 1..4usize {
                                    let (gxk, gyk, pk) = eval_at(xb + k);
                                    let cpstk = cpst_info
                                        .map(|(p, cw, r0, sh)| (p, gxk, gyk - r0 as f32, cw, sh));
                                    let (rk, gk, bk) =
                                        Self::blend_remap_cpst(&pk, master, slave, cpstk);
                                    Self::write_px::<BPP>(row, xb + k, rk, gk, bk);
                                }
                                (gx0, gy0, p0) = (gx4, gy4, p4);
                                xb += 4;
                            }
                        } else {
                            for x in 0..width {
                                let (gx, gy, pt) = eval_at(x);
                                let cpst_arg = cpst_info
                                    .map(|(p, cw, r0, sh)| (p, gx, gy - r0 as f32, cw, sh));
                                let (r, g, b) =
                                    Self::blend_remap_cpst(&pt, master, slave, cpst_arg);
                                Self::write_px::<BPP>(row, x, r, g, b);
                            }
                        }
                    }
                });
            return;
        }

        let same_grid = rw == w && rh == h;
        pixels
            .par_chunks_mut(strip_bytes)
            .enumerate()
            .for_each(|(strip_idx, strip)| {
                let y_base = strip_idx * strip_rows;
                for (dy, row) in strip.chunks_exact_mut(row_stride).enumerate() {
                    let y = y_base + dy;
                    let gy = if same_grid {
                        y as f32
                    } else {
                        ((y as f32 + 0.5) * inv_hf) * rhf - 0.5
                    };
                    for x in 0..width {
                        let mut src_col = x + shift_u;
                        if src_col >= width {
                            src_col -= width;
                        }
                        let (gx, point) = if same_grid {
                            (src_col as f32, remap.points[y * (rw as usize) + src_col])
                        } else {
                            let gx = ((src_col as f32 + 0.5) * inv_wf) * rwf - 0.5;
                            (gx, Self::interp_remap_fast(&remap.points, gx, gy, rw, rh))
                        };
                        let cpst_arg =
                            cpst_info.map(|(p, cw, r0, sh)| (p, gx, gy - r0 as f32, cw, sh));
                        let (r, g, b) = Self::blend_remap_cpst(&point, master, slave, cpst_arg);
                        Self::write_px::<BPP>(row, x, r, g, b);
                    }
                }
            });
    }

    /// 真实接缝带检视 (Seam Blend)
    #[allow(clippy::too_many_arguments)]
    fn draw_real_seam_blend<const BPP: usize>(
        &mut self,
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        self.draw_real_equirectangular::<BPP>(
            pixels, w, h, master, slave, metadata, yaw_rad, frame_idx, options,
        );

        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            return;
        };
        let orientation = self.compute_orientation(
            metadata,
            frame_idx,
            options.stabilize && options.horizon_correct,
        );
        let view = view_rotation(orientation, options.pitch_deg);
        let rw = w.min(REMAP_MAX_W);
        let rh = h.min(REMAP_MAX_H);
        let Some(remap) = self.get_or_build_remap(calib, master, slave, rw, rh) else {
            return;
        };
        let trig = self.get_or_build_trig(w, h);

        let shift = ((yaw_rad / (2.0 * PI)) * w as f32).round() as i32;
        let width = w as usize;
        let rwu = rw as usize;
        let row_stride = width * BPP;
        let rwf = rw as f32;
        let rhf = rh as f32;
        let view_f32 = view.map(|m| m.map(|r| r.map(|v| v as f32)));

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row)| {
                let ls = trig.lat_sin[y];
                let lc = trig.lat_cos[y];
                let gy_unoriented = ((y as f32 + 0.5) / (h as f32)) * rhf - 0.5;
                for x in 0..width {
                    let src_col = (x as i32 + shift).rem_euclid(w as i32) as usize;
                    let (gx, gy) = if let Some(af) = view_f32.as_ref() {
                        let rx = lc * trig.lon_sin[src_col];
                        let ry = ls;
                        let rz = lc * trig.lon_cos[src_col];
                        let ix = af[0][0] * rx + af[0][1] * ry + af[0][2] * rz;
                        let iy = af[1][0] * rx + af[1][1] * ry + af[1][2] * rz;
                        let iz = af[2][0] * rx + af[2][1] * ry + af[2][2] * rz;
                        let (u, v) = fast_ray_to_uv_f32(ix, iy, iz);
                        (u * rwf - 0.5, v * rhf - 0.5)
                    } else {
                        (
                            ((src_col as f32 + 0.5) / (w as f32)) * rwf - 0.5,
                            gy_unoriented,
                        )
                    };
                    let xi = (gx.round() as i32).rem_euclid(rw as i32) as usize;
                    let yi = (gy.round() as i32).clamp(0, rh as i32 - 1) as usize;
                    let point = &remap.points[yi * rwu + xi];
                    let both_valid =
                        (point.valid & MASTER_VALID != 0) && (point.valid & SLAVE_VALID != 0);
                    if both_valid {
                        let offset = x * BPP;
                        row[offset] = ((u16::from(row[offset]) + 0xc0 * 2) / 3) as u8;
                        row[offset + 1] = ((u16::from(row[offset + 1]) + 0x84 * 2) / 3) as u8;
                        row[offset + 2] = ((u16::from(row[offset + 2]) + 0xfc * 2) / 3) as u8;
                    }
                }
            });
    }

    /// 全景播放器透视视角 (Perspective / Rectilinear)。
    #[allow(clippy::too_many_arguments)]
    fn draw_real_perspective<const BPP: usize>(
        &mut self,
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            Self::draw_simulated_equirectangular::<BPP>(
                pixels,
                w,
                h,
                yaw_rad,
                false,
                0,
                PreviewRenderOptions::default(),
            );
            return;
        };
        let orientation = self.compute_orientation(
            metadata,
            frame_idx,
            options.stabilize && options.horizon_correct,
        );
        let rw = w.min(REMAP_MAX_W);
        let rh = h.min(REMAP_MAX_H);
        let Some(remap) = self.get_or_build_remap(calib, master, slave, rw, rh) else {
            Self::draw_simulated_equirectangular::<BPP>(
                pixels,
                w,
                h,
                yaw_rad,
                true,
                0,
                PreviewRenderOptions::default(),
            );
            return;
        };

        let m = perspective_matrix(yaw_rad, options.pitch_deg, orientation);
        let mf = m.map(|r| r.map(|v| v as f32));
        let fov = options.fov_deg.clamp(20.0, 140.0);
        let half_fov = fov * PI / 180.0 * 0.5;
        let tan_half = half_fov.tan();
        let aspect = (w as f32) / (h.max(1) as f32);
        let undistort = options.undistort;
        let wf = w as f32;
        let hf = h as f32;
        let rwf = rw as f32;
        let rhf = rh as f32;
        let width = w as usize;
        let row_stride = width * BPP;

        let comp_key = Self::compensation_key(calib, master, slave, rw, rh);
        let comp = if options.achromatization
            && self
                .compensate_frame(&remap, master, slave, rw, rh, frame_idx, comp_key)
                .is_some()
        {
            self.compensation_cache.as_ref().and_then(|c| {
                c.parameters
                    .as_ref()
                    .map(|p| (p, c.cpst_width, c.seam_first_row as f32, c.seam_height))
            })
        } else {
            None
        };

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row)| {
                let ndc_y = (y as f32 + 0.5) / hf * 2.0 - 1.0;
                let ny = ndc_y * tan_half;
                for x in 0..width {
                    let ndc_x = (x as f32 + 0.5) / wf * 2.0 - 1.0;
                    let dir = if undistort {
                        let nx = ndc_x * tan_half * aspect;
                        let inv = (nx * nx + ny * ny + 1.0).sqrt().recip();
                        [nx * inv, ny * inv, inv]
                    } else {
                        let px = ndc_x * aspect;
                        let r = (px * px + ndc_y * ndc_y).sqrt();
                        let (s, c) = (r * half_fov).sin_cos();
                        if r > 1e-7 {
                            [s * px / r, s * ndc_y / r, c]
                        } else {
                            [0.0, 0.0, 1.0]
                        }
                    };
                    let wx = mf[0][0] * dir[0] + mf[0][1] * dir[1] + mf[0][2] * dir[2];
                    let wy = mf[1][0] * dir[0] + mf[1][1] * dir[1] + mf[1][2] * dir[2];
                    let wz = mf[2][0] * dir[0] + mf[2][1] * dir[1] + mf[2][2] * dir[2];
                    let (u, v) = fast_ray_to_uv_f32(wx, wy, wz);
                    let gx = u * rwf - 0.5;
                    let gy = v * rhf - 0.5;
                    let point = Self::interp_remap_point(&remap.points, gx, gy, rw, rh);
                    let cpst_arg = comp.map(|(p, cw, r0f, sh)| (p, gx, gy - r0f, cw, sh));
                    let (r, g, b) = Self::blend_remap_cpst(&point, master, slave, cpst_arg);
                    Self::write_px::<BPP>(row, x, r, g, b);
                }
            });
    }

    /// 单目去畸变 (Undistort / Rectilinear)
    #[allow(clippy::too_many_arguments)]
    fn draw_real_undistort<const BPP: usize>(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        options: PreviewRenderOptions,
    ) {
        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            Self::draw_simulated_equirectangular::<BPP>(
                pixels,
                w,
                h,
                yaw_rad,
                false,
                0,
                PreviewRenderOptions::default(),
            );
            return;
        };
        let (eye, lens) = if options.undistort_slave {
            (slave, &calib.slave)
        } else {
            (master, &calib.master)
        };
        let ftheta = FThetaCalibration {
            focal_length_x: lens.fx,
            focal_length_y: lens.fy,
            principal_point_x: lens.cx,
            principal_point_y: lens.cy,
            radial: lens.radial[..usize::from(lens.radial_count).min(lens.radial.len())].to_vec(),
            tangential: lens.tangential
                [..usize::from(lens.tangential_count).min(lens.tangential.len())]
                .to_vec(),
        };

        let src_last_x = f64::from(eye.width) - 1.0;
        let src_last_y = f64::from(eye.height) - 1.0;
        let cal_w = if lens.image_width > 1 {
            f64::from(lens.image_width - 1)
        } else {
            src_last_x
        };
        let cal_h = if lens.image_height > 1 {
            f64::from(lens.image_height - 1)
        } else {
            src_last_y
        };
        let scale_x = if eye.width > 1 {
            src_last_x / cal_w
        } else {
            1.0
        };
        let scale_y = if eye.height > 1 {
            src_last_y / cal_h
        } else {
            1.0
        };

        let m = perspective_matrix(yaw_rad, options.pitch_deg, None);
        let fov = f64::from(options.fov_deg).clamp(20.0, 140.0);
        let tan_half = (fov * std::f64::consts::PI / 180.0 * 0.5).tan();
        let aspect = f64::from(w) / f64::from(h.max(1));
        let wf = f64::from(w);
        let hf = f64::from(h);
        let width = w as usize;
        let row_stride = width * BPP;

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row)| {
                let ny = ((y as f64 + 0.5) / hf * 2.0 - 1.0) * tan_half;
                for x in 0..width {
                    let nx = ((x as f64 + 0.5) / wf * 2.0 - 1.0) * tan_half * aspect;
                    let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
                    let dir = [nx * inv, ny * inv, inv];
                    let ray = mat3_vec(&m, dir);
                    let (r, g, b) =
                        match project_f_theta(&ftheta, Vector3::new(ray[0], ray[1], ray[2]), 1.0) {
                            Ok(p) => {
                                let sx = p.x * scale_x;
                                let sy = p.y * scale_y;
                                if sx < 0.0 || sy < 0.0 || sx > src_last_x || sy > src_last_y {
                                    (15u8, 17u8, 24u8)
                                } else {
                                    let (rf, gf, bf) =
                                        Self::sample_eye_bilinear(eye, sx as f32, sy as f32);
                                    (
                                        rf.clamp(0.0, 255.0) as u8,
                                        gf.clamp(0.0, 255.0) as u8,
                                        bf.clamp(0.0, 255.0) as u8,
                                    )
                                }
                            }
                            Err(_) => (15, 17, 24),
                        };
                    Self::write_px::<BPP>(row, x, r, g, b);
                }
            });
    }

    /// 在等距 remap 网格上按分数坐标 (gx, gy) 双线性插值出一个 [`RemapPoint`]。
    ///
    /// 对 >99.4% 四角有效性一致的内部网格点走无分支、无除法的纯 FMA 快速路径。
    #[inline(always)]
    fn interp_remap_point(
        points: &[pano_recipe_studio::panorama_remap::RemapPoint],
        gx: f32,
        gy: f32,
        w: u32,
        h: u32,
    ) -> pano_recipe_studio::panorama_remap::RemapPoint {
        use pano_recipe_studio::panorama_remap::RemapPoint;
        let width = w as usize;
        let x0f = gx.floor();
        let y0f = gy.floor();
        let tx = gx - x0f;
        let ty = gy - y0f;
        let xi0 = (x0f as i32).rem_euclid(w as i32) as usize;
        let xi1 = (xi0 + 1) % width;
        let yi0 = (y0f as i32).clamp(0, h as i32 - 1) as usize;
        let yi1 = (y0f as i32 + 1).clamp(0, h as i32 - 1) as usize;
        let p00 = points[yi0 * width + xi0];
        let p10 = points[yi0 * width + xi1];
        let p01 = points[yi1 * width + xi0];
        let p11 = points[yi1 * width + xi1];
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let v_and = p00.valid & p10.valid & p01.valid & p11.valid;
        let v_or = p00.valid | p10.valid | p01.valid | p11.valid;
        if v_and == v_or {
            let mw = p00.master_weight * w00
                + p10.master_weight * w10
                + p01.master_weight * w01
                + p11.master_weight * w11;
            let (mx, my) = if v_and & MASTER_VALID != 0 {
                (
                    p00.master_x * w00
                        + p10.master_x * w10
                        + p01.master_x * w01
                        + p11.master_x * w11,
                    p00.master_y * w00
                        + p10.master_y * w10
                        + p01.master_y * w01
                        + p11.master_y * w11,
                )
            } else {
                (0.0, 0.0)
            };
            let (sx, sy) = if v_and & SLAVE_VALID != 0 {
                (
                    p00.slave_x * w00 + p10.slave_x * w10 + p01.slave_x * w01 + p11.slave_x * w11,
                    p00.slave_y * w00 + p10.slave_y * w10 + p01.slave_y * w01 + p11.slave_y * w11,
                )
            } else {
                (0.0, 0.0)
            };
            return RemapPoint {
                master_x: mx,
                master_y: my,
                slave_x: sx,
                slave_y: sy,
                master_weight: mw,
                valid: v_and,
            };
        }

        let corners = [(p00, w00), (p10, w10), (p01, w01), (p11, w11)];
        let mut mw_sum = 0.0_f32;
        let mut mx = 0.0_f32;
        let mut my = 0.0_f32;
        let mut sw_sum = 0.0_f32;
        let mut sx = 0.0_f32;
        let mut sy = 0.0_f32;
        let mut master_weight = 0.0_f32;
        for (p, wt) in corners {
            master_weight += p.master_weight * wt;
            if p.valid & MASTER_VALID != 0 {
                mw_sum += wt;
                mx += p.master_x * wt;
                my += p.master_y * wt;
            }
            if p.valid & SLAVE_VALID != 0 {
                sw_sum += wt;
                sx += p.slave_x * wt;
                sy += p.slave_y * wt;
            }
        }
        let master_ok = mw_sum > 1e-6;
        let slave_ok = sw_sum > 1e-6;
        if master_ok {
            let inv = mw_sum.recip();
            mx *= inv;
            my *= inv;
        }
        if slave_ok {
            let inv = sw_sum.recip();
            sx *= inv;
            sy *= inv;
        }
        RemapPoint {
            master_x: mx,
            master_y: my,
            slave_x: sx,
            slave_y: sy,
            master_weight,
            valid: u8::from(master_ok) * MASTER_VALID | u8::from(slave_ok) * SLAVE_VALID,
        }
    }

    /// 取（或按标定 + 尺寸重建）真实全景 remap 表。
    fn get_or_build_remap(
        &mut self,
        calib: &PanoramaCalibration,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        w: u32,
        h: u32,
    ) -> Option<Arc<PanoramaRemap>> {
        let key: RemapKey = (
            master.width,
            master.height,
            slave.width,
            slave.height,
            w,
            h,
            Self::calibration_fingerprint(calib),
        );
        let stale = match &self.remap_cache {
            Some((cached_key, _)) => *cached_key != key,
            None => true,
        };
        if stale {
            let calibration = DualLensCalibration {
                master: to_recipe_lens(&calib.master),
                slave: to_recipe_lens(&calib.slave),
            };
            let options = RemapOptions {
                output_width: w as usize,
                output_height: h as usize,
                ..RemapOptions::default()
            };
            let view_hold = ViewHoldOptions::default();
            match build_panorama_remap(
                &calibration,
                master.width as usize,
                master.height as usize,
                slave.width as usize,
                slave.height as usize,
                &options,
                &view_hold,
            ) {
                Ok(remap) => self.remap_cache = Some((key, Arc::new(remap))),
                Err(_) => {
                    self.remap_cache = None;
                    return None;
                }
            }
        }
        self.remap_cache
            .as_ref()
            .map(|(_, remap)| Arc::clone(remap))
    }

    /// 在寄存器内直接对单眼浮点 RGB (0..255) 施加 DJI CPST 1D 着色器公式（零条带分配、零 8-bit 量化损失）。
    #[inline]
    fn apply_cpst_eye(
        rgb_255: (f32, f32, f32),
        params: &AiCompensation,
        eye: usize,
        gx: f32,
        gy_seam: f32,
        cw: usize,
        ch: usize,
    ) -> (f32, f32, f32) {
        #[expect(
            clippy::excessive_precision,
            reason = "与 photometric.rs 着色器烘焙常量逐字一致"
        )]
        const INVERSE_CB: f32 = 1.773_049_592_971_801_8;
        #[expect(
            clippy::excessive_precision,
            reason = "与 photometric.rs 着色器烘焙常量逐字一致"
        )]
        const INVERSE_CR: f32 = 1.402_524_590_492_248_5;
        #[expect(
            clippy::excessive_precision,
            reason = "与 photometric.rs 着色器烘焙常量逐字一致"
        )]
        const GREEN_SCALE: f32 = 1.703_577_518_463_134_8;
        const INV_255: f32 = 1.0 / 255.0;

        if gy_seam <= -1.0 || gy_seam >= ch as f32 || cw == 0 || ch == 0 {
            return rgb_255;
        }
        let alphas = &params.vertical_alpha[eye];
        let factors = &params.horizontal_factors[eye];
        let gains = &params.edge_gains[eye];
        if alphas.len() != ch || factors.len() != cw * 4 || gains.len() != cw * 3 {
            return rgb_255;
        }

        let mut eff = ch as u32;
        if (cw as f32) * 0.038 < ch as f32 {
            eff = ((ch as f32) * 0.5 + (((cw as f32) * 0.019) as u32) as f32) as u32;
        }
        if eff == 0 {
            return rgb_255;
        }
        let inv_eff = (eff as f32).recip();

        let (yc, boundary_fade) = if gy_seam < 0.0 {
            (0.0_f32, gy_seam + 1.0)
        } else if gy_seam > (ch - 1) as f32 {
            ((ch - 1) as f32, (ch as f32) - gy_seam)
        } else {
            (gy_seam, 1.0_f32)
        };

        let x0f = gx.floor();
        let tx = gx - x0f;
        let xi0 = (x0f as i32).rem_euclid(cw as i32) as usize;
        let xi1 = (xi0 + 1) % cw;

        let y0f = yc.floor();
        let ty = yc - y0f;
        let yi0 = (y0f as usize).min(ch - 1);
        let yi1 = (yi0 + 1).min(ch - 1);

        let valpha = alphas[yi0] * (1.0 - ty) + alphas[yi1] * ty;
        let edge_w = |yr: usize| -> f32 {
            if eye != 0 {
                let diff = eff.wrapping_sub(ch as u32).wrapping_add(yr as u32) as f32;
                ((-diff).mul_add(inv_eff, 1.0)).clamp(0.0, 1.0)
            } else {
                ((yr as f32) * inv_eff).clamp(0.0, 1.0)
            }
        };
        let weight = edge_w(yi0) * (1.0 - ty) + edge_w(yi1) * ty;

        let r_n = (rgb_255.0 * INV_255).clamp(0.0, 1.0);
        let g_n = (rgb_255.1 * INV_255).clamp(0.0, 1.0);
        let b_n = (rgb_255.2 * INV_255).clamp(0.0, 1.0);

        let luma = b_n.mul_add(0.114, g_n.mul_add(0.587, r_n * 0.299));
        let mut color = [
            luma,
            (r_n - luma).mul_add(0.713, 0.5),
            (b_n - luma).mul_add(0.564, 0.5),
        ];

        for (k, c_k) in color.iter_mut().enumerate() {
            let fac = factors[xi0 * 4 + k] * (1.0 - tx) + factors[xi1 * 4 + k] * tx;
            let gain = gains[xi0 * 3 + k] * (1.0 - tx) + gains[xi1 * 3 + k] * tx;
            let adjusted = ((fac * 100.0) * *c_k).clamp(0.0, 100.0) * 0.01;
            let mixed = adjusted.mul_add(valpha, (-*c_k).mul_add(valpha, *c_k));
            *c_k = weight.mul_add(gain, mixed).clamp(0.0, 1.0);
        }

        let out_b = ((color[2] - 0.5).mul_add(INVERSE_CB, color[0])).clamp(0.0, 1.0) * 255.0;
        let out_r = ((color[1] - 0.5).mul_add(INVERSE_CR, color[0])).clamp(0.0, 1.0) * 255.0;
        let out_g = (out_r * (-0.299 * INV_255) + out_b * (-0.114 * INV_255) + color[0])
            .mul_add(GREEN_SCALE, 0.0)
            .clamp(0.0, 1.0)
            * 255.0;

        if boundary_fade < 1.0 {
            (
                rgb_255.0 + (out_r - rgb_255.0) * boundary_fade,
                rgb_255.1 + (out_g - rgb_255.1) * boundary_fade,
                rgb_255.2 + (out_b - rgb_255.2) * boundary_fade,
            )
        } else {
            (out_r, out_g, out_b)
        }
    }

    #[inline(always)]
    fn blend_remap_cpst(
        point: &pano_recipe_studio::panorama_remap::RemapPoint,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        cpst: Option<(&AiCompensation, f32, f32, usize, usize)>,
    ) -> (u8, u8, u8) {
        const CPST_EYE_SLAVE: usize = 0;
        const CPST_EYE_MASTER: usize = 1;

        let master_valid = point.valid & MASTER_VALID != 0;
        let slave_valid = point.valid & SLAVE_VALID != 0;
        if !master_valid && !slave_valid {
            return (15, 17, 24);
        }
        let mw = point.master_weight;
        let sw = 1.0 - mw;
        let mut m_rgb = if master_valid && mw > 1e-5 {
            Self::sample_eye_bilinear(master, point.master_x, point.master_y)
        } else {
            (0.0, 0.0, 0.0)
        };
        let mut s_rgb = if slave_valid && sw > 1e-5 {
            Self::sample_eye_bilinear(slave, point.slave_x, point.slave_y)
        } else {
            (0.0, 0.0, 0.0)
        };
        if let Some((params, gx, gy_seam, cw, ch)) = cpst {
            if gy_seam > -1.0 && gy_seam < ch as f32 {
                if master_valid && mw > 1e-5 {
                    m_rgb =
                        Self::apply_cpst_eye(m_rgb, params, CPST_EYE_MASTER, gx, gy_seam, cw, ch);
                }
                if slave_valid && sw > 1e-5 {
                    s_rgb =
                        Self::apply_cpst_eye(s_rgb, params, CPST_EYE_SLAVE, gx, gy_seam, cw, ch);
                }
            }
        }
        (
            (m_rgb.0 * mw + s_rgb.0 * sw).clamp(0.0, 255.0) as u8,
            (m_rgb.1 * mw + s_rgb.1 * sw).clamp(0.0, 255.0) as u8,
            (m_rgb.2 * mw + s_rgb.2 * sw).clamp(0.0, 255.0) as u8,
        )
    }

    /// 颜色补偿缓存键：与 remap 重建触发一致（标定指纹 + 两眼源尺寸 + remap 网格尺寸）。
    fn compensation_key(
        calib: &PanoramaCalibration,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        w: u32,
        h: u32,
    ) -> u64 {
        let mut key = Self::calibration_fingerprint(calib);
        for v in [master.width, master.height, slave.width, slave.height, w, h] {
            key = key
                .wrapping_mul(0x0000_0100_0000_01b3)
                .wrapping_add(u64::from(v));
        }
        key
    }

    /// 维护异步 DJI CPST 参数分析会话：仅在首帧或每隔 `COMP_ANALYZE_INTERVAL`（45 帧）真正需要
    /// 后台刷新参数时才采样生成 `rw × seam_height` 重叠条带，其余 44/45 帧**零分配、零采样**直接复用 `parameters`！
    #[allow(clippy::too_many_arguments)]
    fn compensate_frame(
        &mut self,
        remap: &PanoramaRemap,
        master: &EyeRgbaBuffer,
        slave: &EyeRgbaBuffer,
        w: u32,
        h: u32,
        frame_idx: usize,
        key: u64,
    ) -> Option<()> {
        let overlap = RemapOptions::default();
        let width = w as usize;
        let r0 = (overlap.master_overlap_begin * f64::from(h)) as usize;
        let r1 = (overlap.master_overlap_end * f64::from(h)) as usize;
        let seam_height = r1.saturating_sub(r0);
        if seam_height == 0 || width == 0 {
            return None;
        }

        let rebuild = match &self.compensation_cache {
            Some(c) => c.key != key,
            None => true,
        };
        if rebuild {
            self.compensation_cache = Some(CompensationCache {
                key,
                epoch: 1,
                worker: AsyncCpstWorker::spawn(),
                last_frame: 0,
                has_last: false,
                cpst_width: width,
                seam_first_row: r0,
                seam_height,
                parameters: None,
                last_analyze_frame: 0,
                pending_reset_analyze: false,
            });
        }
        let cache = self.compensation_cache.as_mut()?;
        cache.cpst_width = width;
        cache.seam_first_row = r0;
        cache.seam_height = seam_height;

        if let Some(rx) = cache.worker.rx.as_ref() {
            while let Ok(res) = rx.try_recv() {
                cache.worker.in_flight = false;
                if res.key == cache.key {
                    if let Some(params) = res.parameters {
                        cache.parameters = Some(params);
                        if res.epoch == cache.epoch {
                            cache.last_analyze_frame = res.frame_idx;
                        }
                    }
                }
            }
        }
        if cache.has_last && cache.last_frame == frame_idx {
            return cache.parameters.as_ref().map(|_| ());
        }
        let is_seek = cache.has_last && frame_idx != cache.last_frame + 1;
        if is_seek {
            cache.epoch = cache.epoch.wrapping_add(1);
            cache.pending_reset_analyze = true;
        }

        let need_initial = cache.parameters.is_none();
        let need_refresh = cache.pending_reset_analyze
            || frame_idx.saturating_sub(cache.last_analyze_frame) >= COMP_ANALYZE_INTERVAL;

        if need_initial || (need_refresh && !cache.worker.in_flight) {
            let descriptor = ImageDescriptor {
                width: w,
                height: seam_height as u32,
                has_alpha: true,
                ..ImageDescriptor::default()
            };
            let mut master_seam = ImageBuffer::allocate(descriptor).ok()?;
            let mut slave_seam = ImageBuffer::allocate(descriptor).ok()?;
            let band = &remap.points[r0 * width..r1 * width];
            master_seam
                .pixels
                .par_chunks_exact_mut(4)
                .zip(slave_seam.pixels.par_chunks_exact_mut(4))
                .zip(band.par_iter())
                .for_each(|((m, s), point)| {
                    if point.valid & MASTER_VALID != 0 {
                        let (r, g, b) =
                            Self::sample_eye_bilinear(master, point.master_x, point.master_y);
                        m[0] = r.round().clamp(0.0, 255.0) as u8;
                        m[1] = g.round().clamp(0.0, 255.0) as u8;
                        m[2] = b.round().clamp(0.0, 255.0) as u8;
                        m[3] = 255;
                    }
                    if point.valid & SLAVE_VALID != 0 {
                        let (r, g, b) =
                            Self::sample_eye_bilinear(slave, point.slave_x, point.slave_y);
                        s[0] = r.round().clamp(0.0, 255.0) as u8;
                        s[1] = g.round().clamp(0.0, 255.0) as u8;
                        s[2] = b.round().clamp(0.0, 255.0) as u8;
                        s[3] = 255;
                    }
                });

            if need_initial {
                if let (Some(tx), Some(rx)) = (cache.worker.tx.as_ref(), cache.worker.rx.as_ref()) {
                    let req = AsyncCpstRequest {
                        key: cache.key,
                        epoch: cache.epoch,
                        frame_idx,
                        reset_session: true,
                        slave: slave_seam,
                        master: master_seam,
                    };
                    if tx.send(req).is_ok() {
                        while let Ok(res) = rx.recv() {
                            if res.key == cache.key && res.epoch == cache.epoch {
                                if let Some(params) = res.parameters {
                                    cache.parameters = Some(params);
                                    cache.last_analyze_frame = res.frame_idx;
                                }
                                break;
                            }
                        }
                    }
                }
                cache.worker.in_flight = false;
                cache.pending_reset_analyze = false;
            } else if let Some(tx) = cache.worker.tx.as_ref() {
                let req = AsyncCpstRequest {
                    key: cache.key,
                    epoch: cache.epoch,
                    frame_idx,
                    reset_session: cache.pending_reset_analyze,
                    slave: slave_seam,
                    master: master_seam,
                };
                match tx.try_send(req) {
                    Ok(()) => {
                        cache.worker.in_flight = true;
                        cache.pending_reset_analyze = false;
                    }
                    Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {}
                }
            }
        }

        cache.last_frame = frame_idx;
        cache.has_last = true;
        cache.parameters.as_ref().map(|_| ())
    }

    /// 逐帧合成 DJI 真实方向旋转（remap 约定下的「直立→原生」矩阵 A）。
    fn compute_orientation(
        &mut self,
        metadata: Option<&VideoMetadata>,
        frame_idx: usize,
        horizon_correct: bool,
    ) -> Option<Mat3> {
        if !horizon_correct {
            return None;
        }
        let metadata = metadata?;
        let key = Self::orientation_key(metadata);
        let rebuild = match &self.orientation_cache {
            Some(c) => c.key != key,
            None => true,
        };
        if rebuild {
            let sensor_w = metadata.clip.sensor_width.unwrap_or(3840) as usize;
            let sensor_h = metadata.clip.sensor_height.unwrap_or(3840) as usize;
            let config = Oq101Configuration {
                input_width: sensor_w,
                input_height: sensor_h,
                mesh_width: 64,
                mesh_height: 64,
                ..Oq101Configuration::default()
            };
            let sources = make_oq101_geometry_sources(metadata, &config).ok()?;
            self.orientation_cache = Some(OrientationCache {
                key,
                sources,
                last_frame: 0,
                last_matrix: IDENTITY_MAT,
                has_last: false,
            });
        }
        let cache = self.orientation_cache.as_mut()?;
        if cache.sources.static_fallback {
            return None;
        }
        let primary_len = match metadata.imu_frames.first() {
            Some(first) => metadata
                .imu_frames
                .iter()
                .take_while(|f| f.metadata_track == first.metadata_track)
                .count(),
            None => 0,
        };
        if primary_len == 0 {
            return cache.has_last.then_some(cache.last_matrix);
        }
        let safe_idx = frame_idx.min(primary_len - 1);
        if cache.has_last && cache.last_frame == safe_idx {
            return Some(cache.last_matrix);
        }
        let computed = (|| -> Option<Mat3> {
            let attitudes = make_oq101_frame_attitudes(metadata, &cache.sources, safe_idx).ok()?;
            let eis = compose_eis_and_horizontal_rotation(
                &attitudes.global_attitude,
                &cache.sources.setup.fine_tuning,
            )
            .ok()?;
            let studio_view = compose_studio_view_matrix(&cache.sources.setup.direction, &eis);
            let identity = GlobalRotation3 {
                values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            };
            let rotation = osmo360_global_rotation(&studio_view, &identity).ok()?;
            Some(apply_orientation_basis(&rotation.values))
        })();
        match computed {
            Some(matrix) => {
                cache.last_frame = safe_idx;
                cache.last_matrix = matrix;
                cache.has_last = true;
                Some(matrix)
            }
            None => cache.has_last.then_some(cache.last_matrix),
        }
    }

    /// `A = B1 · R_dji · B2`：把 DJI 全局旋转落到 remap 约定（基变换由探针标定）。
    #[allow(dead_code)]
    fn apply_orientation_basis(r: &[f32; 9]) -> Mat3 {
        apply_orientation_basis(r)
    }

    /// 方向缓存键：标定指纹 + IMU 帧数 + schema，换素材时重建几何源。
    fn orientation_key(metadata: &VideoMetadata) -> u64 {
        let mut hash = metadata
            .calibration
            .as_ref()
            .map(Self::calibration_fingerprint)
            .unwrap_or(0);
        hash = hash
            .wrapping_mul(0x0000_0100_0000_01b3)
            .wrapping_add(metadata.imu_frames.len() as u64);
        for byte in metadata.product_schema.bytes() {
            hash = hash
                .wrapping_mul(0x0000_0100_0000_01b3)
                .wrapping_add(u64::from(byte));
        }
        hash
    }

    /// 标定指纹：任何影响几何的字段变化都会得到不同的值，从而触发 remap 重建。
    fn calibration_fingerprint(calib: &PanoramaCalibration) -> u64 {
        fn fold(hash: &mut u64, value: f64) {
            for byte in value.to_bits().to_le_bytes() {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for lens in [&calib.master, &calib.slave] {
            fold(&mut hash, lens.fx);
            fold(&mut hash, lens.fy);
            fold(&mut hash, lens.cx);
            fold(&mut hash, lens.cy);
            fold(&mut hash, lens.yaw);
            fold(&mut hash, lens.pitch);
            fold(&mut hash, lens.roll);
            for &r in lens.radial.iter().take(usize::from(lens.radial_count)) {
                fold(&mut hash, r);
            }
            for &t in lens
                .tangential
                .iter()
                .take(usize::from(lens.tangential_count))
            {
                fold(&mut hash, t);
            }
            fold(&mut hash, f64::from(lens.image_width));
            fold(&mut hash, f64::from(lens.image_height));
        }
        hash
    }

    /// 从预转换 1920×1920 4:4:4 `EyeRgbaBuffer` 双线性采样 → sRGB (f32, 0..255)。
    ///
    /// 相邻四角位于连续缓存行，无任何 LUT 随机查表或跨平面读取，单样本仅 4 次 u32 读取 + 12 次 FMA。
    #[inline(always)]
    fn sample_eye_bilinear(eye: &EyeRgbaBuffer, x: f32, y: f32) -> (f32, f32, f32) {
        let w = eye.width as usize;
        let h = eye.height as usize;
        if w == 0 || h == 0 {
            return (0.0, 0.0, 0.0);
        }
        let cx = x.clamp(0.0, (w - 1) as f32);
        let cy = y.clamp(0.0, (h - 1) as f32);
        let x0f = cx.floor();
        let y0f = cy.floor();
        let x0 = x0f as usize;
        let y0 = y0f as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = cx - x0f;
        let ty = cy - y0f;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let r0 = y0 * w;
        let r1 = y1 * w;
        let p00 = eye.rgba[r0 + x0];
        let p10 = eye.rgba[r0 + x1];
        let p01 = eye.rgba[r1 + x0];
        let p11 = eye.rgba[r1 + x1];
        (
            f32::from(p00[0]) * w00
                + f32::from(p10[0]) * w10
                + f32::from(p01[0]) * w01
                + f32::from(p11[0]) * w11,
            f32::from(p00[1]) * w00
                + f32::from(p10[1]) * w10
                + f32::from(p01[1]) * w01
                + f32::from(p11[1]) * w11,
            f32::from(p00[2]) * w00
                + f32::from(p10[2]) * w10
                + f32::from(p01[2]) * w01
                + f32::from(p11[2]) * w11,
        )
    }

    /// 模拟全景几何网格（未载入文件或降级时展示）
    fn draw_simulated_equirectangular<const BPP: usize>(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        yaw_rad: f32,
        has_calib: bool,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        let row_stride = (w as usize) * BPP;
        let wave_phase = (frame_idx as f32) * 0.1;

        let seam_thresh = if options.high_precision {
            0.080f32
        } else {
            0.025f32
        };

        let horizon_tilt = if options.horizon_correct {
            0.0
        } else {
            0.18f32
        };

        let jitter = if !options.stabilize {
            (
                (frame_idx as f32 * 1.5).sin() * 0.015,
                (frame_idx as f32 * 2.1).cos() * 0.015,
            )
        } else {
            (0.0, 0.0)
        };

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y_idx, row)| {
                let y = y_idx as u32;
                let v = (y as f32 + 0.5) / (h as f32);
                let lat = (0.5 - v) * PI + horizon_tilt + jitter.1;

                for x in 0..w {
                    let u = (x as f32 + 0.5) / (w as f32);
                    let mut lon = (u - 0.5) * 2.0 * PI + yaw_rad + jitter.0;
                    while lon < -PI {
                        lon += 2.0 * PI;
                    }
                    while lon > PI {
                        lon -= 2.0 * PI;
                    }

                    let dynamic_wave =
                        ((lon * 4.0 + wave_phase).sin() * 0.05 + (lat * 3.0).cos() * 0.05).max(0.0);
                    let sky = ((lat.sin() * 0.5 + 0.5) + dynamic_wave).clamp(0.0, 1.0);
                    let ground_grid = if lat < 0.0 {
                        let gx = u8::from((lon * 6.0).sin() * (lat * 8.0).cos() > 0.0);
                        gx * 20
                    } else {
                        0
                    };

                    let base_r = (24.0 + sky * 35.0) as u8;
                    let base_g = (30.0 + sky * 55.0) as u8;
                    let base_b = (50.0 + sky * 95.0) as u8;

                    let is_front_seam = lon.abs() < seam_thresh;
                    let is_back_seam = (lon.abs() - PI).abs() < seam_thresh;

                    let (r, g, b) = if is_front_seam || is_back_seam {
                        if options.high_precision {
                            (0x8b, 0x5c, 0xf6)
                        } else {
                            (0x38, 0xbd, 0xf8)
                        }
                    } else {
                        (
                            base_r.saturating_add(ground_grid),
                            base_g.saturating_add(ground_grid),
                            base_b.saturating_add(ground_grid),
                        )
                    };

                    let grid_line = has_calib && ((x % 80 == 0) || (y % 80 == 0));
                    let (final_r, final_g, final_b) = if grid_line {
                        (
                            r.saturating_add(25),
                            g.saturating_add(25),
                            b.saturating_add(45),
                        )
                    } else {
                        (r, g, b)
                    };

                    let (out_r, out_g, out_b) =
                        if !options.achromatization && (lon > 0.1 || lon < -PI + 0.1) {
                            (
                                (final_r as f32 * 0.78) as u8,
                                (final_g as f32 * 0.82) as u8,
                                (final_b as f32 * 0.92) as u8,
                            )
                        } else {
                            (final_r, final_g, final_b)
                        };

                    Self::write_px::<BPP>(row, x as usize, out_r, out_g, out_b);
                }
            });
    }

    /// 模拟双鱼眼几何网格
    fn draw_simulated_dual_fisheye<const BPP: usize>(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        _sensor_w: f32,
        _sensor_h: f32,
        has_calib: bool,
    ) {
        let half_w = w / 2;
        let radius = (half_w.min(h) as f32) * 0.42;
        let row_stride = (w as usize) * BPP;

        for y in 0..h {
            let row = &mut pixels[(y as usize) * row_stride..(y as usize + 1) * row_stride];
            for x in 0..w {
                let is_left_eye = x < half_w;
                let center_x = if is_left_eye {
                    (half_w / 2) as f32
                } else {
                    (half_w + half_w / 2) as f32
                };
                let center_y = (h / 2) as f32;

                let dx = x as f32 - center_x;
                let dy = y as f32 - center_y;
                let dist = (dx * dx + dy * dy).sqrt();

                let (r, g, b) = if dist <= radius {
                    let norm_dist = dist / radius;
                    let angle = dy.atan2(dx);
                    let val = (angle.sin() * 0.5 + 0.5) * 60.0 + (1.0 - norm_dist) * 80.0;
                    if is_left_eye {
                        (
                            40 + val as u8,
                            60 + (val * 0.8) as u8,
                            110 + (val * 0.5) as u8,
                        )
                    } else {
                        (
                            110 + (val * 0.5) as u8,
                            60 + (val * 0.8) as u8,
                            40 + val as u8,
                        )
                    }
                } else if (dist - radius).abs() < 2.0 {
                    (0x5a, 0x5a, 0x6e)
                } else {
                    (0x12, 0x12, 0x16)
                };

                let highlight = has_calib && (dist - radius * 0.5).abs() < 1.0;
                Self::write_px::<BPP>(
                    row,
                    x as usize,
                    if highlight { 0x4f } else { r },
                    if highlight { 0xa3 } else { g },
                    if highlight { 0xff } else { b },
                );
            }
        }
    }

    /// 模拟接缝光流检视带
    fn draw_simulated_seam<const BPP: usize>(pixels: &mut [u8], w: u32, h: u32, yaw_rad: f32) {
        let row_stride = (w as usize) * BPP;
        for y in 0..h {
            let v = (y as f32) / (h as f32);
            let row = &mut pixels[(y as usize) * row_stride..(y as usize + 1) * row_stride];
            for x in 0..w {
                let u = (x as f32) / (w as f32);
                let dist_from_center = (u - 0.5).abs();

                let in_overlap_band = dist_from_center < 0.25;
                let (r, g, b) = if in_overlap_band {
                    let alpha = ((u - 0.25) / 0.5).clamp(0.0, 1.0);
                    let wave = ((v * 20.0 + yaw_rad * 3.0).sin() * 0.5 + 0.5) * 30.0;
                    let eye_a = 50.0 + wave;
                    let eye_b = 130.0 - wave;
                    let mixed = eye_a * (1.0 - alpha) + eye_b * alpha;
                    (
                        (mixed * 0.8) as u8,
                        (mixed * 1.1).min(255.0) as u8,
                        (mixed * 1.3).min(255.0) as u8,
                    )
                } else if (dist_from_center - 0.25).abs() < 0.005 {
                    (0xff, 0xcc, 0x00)
                } else {
                    (0x18, 0x18, 0x22)
                };

                Self::write_px::<BPP>(row, x as usize, r, g, b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_provider_host::compensation_correct::correct_compensation;
    use pano_provider_host::photometric::CompensationDevice;

    #[test]
    fn fast_ray_to_uv_matches_reference_across_sphere() {
        for yi in 0..32 {
            for xi in 0..64 {
                let d = equirect_ray(xi, yi, 64, 32);
                let (u_ref, v_ref) = ray_to_uv(d);
                let (u_fast, v_fast) = fast_ray_to_uv_f32(d[0] as f32, d[1] as f32, d[2] as f32);
                let du = (u_fast - u_ref as f32).abs();
                let du_wrap = du.min((1.0 - du).abs());
                let dv = (v_fast - v_ref as f32).abs();
                assert!(du_wrap < 1e-5, "du={du_wrap} at ({xi}, {yi})");
                assert!(dv < 1e-5, "dv={dv} at ({xi}, {yi})");
            }
        }
    }

    #[test]
    fn convert_p010_to_eye_rgba_2x2_fast_path_preserves_chroma_and_antialiases_luma() {
        let src = P010Buffer {
            width: 8,
            height: 8,
            luma: (0..64).map(|i| ((100 + i * 8) << 6) as u16).collect(),
            chroma: (0..32)
                .map(|i| {
                    if i % 2 == 0 {
                        (420u16) << 6
                    } else {
                        (610u16) << 6
                    }
                })
                .collect(),
        };
        let mut dst = EyeRgbaBuffer {
            width: 0,
            height: 0,
            rgba: Vec::new(),
        };
        convert_p010_to_eye_rgba(&src, 4, &COLOR_BT709_FULL, &mut dst);
        assert_eq!((dst.width, dst.height), (4, 4));
        assert_eq!(dst.rgba.len(), 16);
        assert!(dst.rgba[15][0] > dst.rgba[0][0]);
        for px in &dst.rgba {
            assert_eq!(px[3], 255);
            assert!(
                px[0] > px[2],
                "positive Cr and negative Cb should yield R > B"
            );
        }
    }

    #[test]
    fn apply_cpst_eye_matches_reference_correct_compensation() {
        let cw = 64usize;
        let ch = 16usize;
        let desc = ImageDescriptor {
            width: cw as u32,
            height: ch as u32,
            has_alpha: true,
            ..ImageDescriptor::default()
        };
        let mut slave_img = ImageBuffer::allocate(desc).expect("alloc slave");
        let mut master_img = ImageBuffer::allocate(desc).expect("alloc master");
        for y in 0..ch {
            for x in 0..cw {
                let idx = (y * cw + x) * 4;
                slave_img.pixels[idx] = (40 + (x * 2) % 180) as u8;
                slave_img.pixels[idx + 1] = (60 + (y * 7) % 150) as u8;
                slave_img.pixels[idx + 2] = (90 + (x + y * 3) % 140) as u8;
                slave_img.pixels[idx + 3] = 255;

                master_img.pixels[idx] = (55 + (x * 3) % 170) as u8;
                master_img.pixels[idx + 1] = (75 + (y * 5) % 140) as u8;
                master_img.pixels[idx + 2] = (80 + (x * 2 + y) % 150) as u8;
                master_img.pixels[idx + 3] = 255;
            }
        }
        let params = AiCompensation {
            vertical_alpha: [
                (0..ch).map(|y| y as f32 / (ch - 1) as f32).collect(),
                (0..ch).map(|y| 1.0 - y as f32 / (ch - 1) as f32).collect(),
            ],
            horizontal_factors: [
                (0..cw * 4).map(|i| 0.92 + (i % 7) as f32 * 0.025).collect(),
                (0..cw * 4).map(|i| 1.08 - (i % 5) as f32 * 0.02).collect(),
            ],
            edge_gains: [
                (0..cw * 3)
                    .map(|i| -0.03 + (i % 5) as f32 * 0.015)
                    .collect(),
                (0..cw * 3).map(|i| 0.02 - (i % 4) as f32 * 0.012).collect(),
            ],
        };
        let [ref_slave, ref_master] = correct_compensation(
            &slave_img.span(),
            &master_img.span(),
            &params,
            CompensationDevice::SuppressTranslucent,
        )
        .expect("correct_compensation");

        for y in 0..ch {
            for x in 0..cw {
                let idx = (y * cw + x) * 4;
                let s_out = PreviewEngine::apply_cpst_eye(
                    (
                        f32::from(slave_img.pixels[idx]),
                        f32::from(slave_img.pixels[idx + 1]),
                        f32::from(slave_img.pixels[idx + 2]),
                    ),
                    &params,
                    0,
                    x as f32,
                    y as f32,
                    cw,
                    ch,
                );
                let m_out = PreviewEngine::apply_cpst_eye(
                    (
                        f32::from(master_img.pixels[idx]),
                        f32::from(master_img.pixels[idx + 1]),
                        f32::from(master_img.pixels[idx + 2]),
                    ),
                    &params,
                    1,
                    x as f32,
                    y as f32,
                    cw,
                    ch,
                );
                for (got, want) in [
                    (s_out.0, ref_slave.pixels[idx]),
                    (s_out.1, ref_slave.pixels[idx + 1]),
                    (s_out.2, ref_slave.pixels[idx + 2]),
                    (m_out.0, ref_master.pixels[idx]),
                    (m_out.1, ref_master.pixels[idx + 1]),
                    (m_out.2, ref_master.pixels[idx + 2]),
                ] {
                    let diff = (got.round() - f32::from(want)).abs();
                    assert!(
                        diff <= 1.0,
                        "mismatch at ({x},{y}): got {got:.2} vs ref {want}"
                    );
                }
            }
        }
    }
}
