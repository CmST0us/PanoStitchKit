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
use pano_contracts::{GlobalRotation3, ImageDescriptor, P010Buffer};
use pano_core::Result;
use pano_core::math::Vector3;
use pano_provider_host::photometric::AiCompensation;
use pano_provider_host::{CompensationDevice, ImageBuffer, correct_compensation};
use pano_recipe_studio1211::ai_compensation::{AiCompensationAnalyzing, AiCompensationSession};
use pano_recipe_studio1211::eis_rotation::compose_eis_and_horizontal_rotation;
use pano_recipe_studio1211::eis_runtime::compose_studio_view_matrix;
use pano_recipe_studio1211::global_rotation::osmo360_global_rotation;
use pano_recipe_studio1211::oq101_configuration::Oq101Configuration;
use pano_recipe_studio1211::pano_mesh::DualLensCalibration;
use pano_recipe_studio1211::panorama_remap::{
    MASTER_VALID, PanoramaRemap, RemapOptions, SLAVE_VALID, build_panorama_remap,
};
use pano_recipe_studio1211::projection::{FThetaCalibration, project_f_theta};
use pano_recipe_studio1211::view_hold::ViewHoldOptions;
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
    master: Vec<[i16; 3]>,
    slave: Vec<[i16; 3]>,
    seam_first_row: usize,
    seam_height: usize,
    /// 最近一次 CPST 分析的参数，供间隔内的中间帧零阻塞复用。
    parameters: Option<AiCompensation>,
    /// 最近一次真正执行 analyze 的帧号。
    last_analyze_frame: usize,
    /// seek 后尚待派发带 reset 的后台分析。
    pending_reset_analyze: bool,
}

/// 等距柱状像素中心 → 单位射线，逐字复刻配方层 `equirectangular_ray` 的约定
/// （经度 `[-π,π)`、纬度自顶部 `-π/2` 到底部 `+π/2`、像素中心 +0.5）。
fn equirect_ray(x: u32, y: u32, w: u32, h: u32) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    let longitude = (f64::from(x) + 0.5) / f64::from(w) * (2.0 * pi) - pi;
    let latitude = -pi * 0.5 + (f64::from(y) + 0.5) / f64::from(h) * pi;
    let lc = latitude.cos();
    [lc * longitude.sin(), latitude.sin(), lc * longitude.cos()]
}

/// [`equirect_ray`] 的逆：单位射线 → 归一化等距柱状坐标 (u, v)。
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

/// 预览单目源的最大边长。原片单目（如 3840×3840）降采样到此尺寸再做 remap 采样，
/// 降低内存带宽、提升缓存命中；**仅预览**，导出链路仍用全分辨率。1080 为偶数，保证
/// 4:2:0 色度半高/半宽整除。
const PREVIEW_MAX_EYE_DIM: u32 = 1080;

// 预览采样会对同一批 10-bit 码值反复做归一化和矩阵乘法。
// 按原表达式预计算每个码值的贡献，保留 clamp 与双线性插值的位置和求值顺序。
const fn preview_color_tables() -> [[f32; 1024]; 5] {
    let mut tables = [[0.0; 1024]; 5];
    let mut code = 0;
    while code < 1024 {
        tables[0][code] = if code > 64 {
            (code as f32 - 64.0) / 876.0
        } else {
            0.0
        };
        let chroma = (code as f32 - 512.0) / 896.0;
        tables[1][code] = 1.5748 * chroma;
        tables[2][code] = 0.1873 * chroma;
        tables[3][code] = 0.4681 * chroma;
        tables[4][code] = 1.8556 * chroma;
        code += 1;
    }
    tables
}

static PREVIEW_COLOR_TABLES: [[f32; 1024]; 5] = preview_color_tables();

/// P010（4:2:0，10-bit 左对齐存于 u16）面积平均降采样到最大边 `max_dim`。
///
/// 亮度按目标像素的源 footprint 做盒式平均；色度按 Cb/Cr **分别**平均（绝不把交错的
/// Cb、Cr 混在一起），保持 4:2:0 配对。源不大于 `max_dim` 时原样克隆。按目标行 rayon 并行。
fn downsample_p010(buf: &P010Buffer, max_dim: u32) -> P010Buffer {
    let (w, h) = (buf.width, buf.height);
    let max_wh = w.max(h);
    if max_wh <= max_dim || max_wh == 0 {
        return buf.clone();
    }
    // 保持宽高比，目标宽高取偶数（色度半宽/半高需整除）。
    let tw = ((u64::from(w) * u64::from(max_dim) / u64::from(max_wh)) as u32).max(2) & !1;
    let th = ((u64::from(h) * u64::from(max_dim) / u64::from(max_wh)) as u32).max(2) & !1;
    let (wu, hu, tu, tv) = (w as usize, h as usize, tw as usize, th as usize);

    let mut luma = vec![0u16; tu * tv];
    luma.par_chunks_mut(tu).enumerate().for_each(|(ty, row)| {
        let sy0 = ty * hu / tv;
        let sy1 = ((ty + 1) * hu / tv).max(sy0 + 1).min(hu);
        for (tx, dst) in row.iter_mut().enumerate() {
            let sx0 = tx * wu / tu;
            let sx1 = ((tx + 1) * wu / tu).max(sx0 + 1).min(wu);
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    sum += u64::from(buf.luma[sy * wu + sx]);
                    cnt += 1;
                }
            }
            *dst = (sum / cnt.max(1)) as u16;
        }
    });

    // 色度：源 (h/2) 行 × w 个 u16（w/2 对 CbCr）；目标 (th/2) 行 × tw 个 u16。
    let src_ch_rows = hu / 2;
    let dst_ch_rows = tv / 2;
    let src_pairs = wu / 2;
    let dst_pairs = tu / 2;
    let mut chroma = vec![0u16; tu * dst_ch_rows];
    chroma
        .par_chunks_mut(tu)
        .enumerate()
        .for_each(|(cty, row)| {
            let sy0 = cty * src_ch_rows / dst_ch_rows;
            let sy1 = ((cty + 1) * src_ch_rows / dst_ch_rows)
                .max(sy0 + 1)
                .min(src_ch_rows);
            for ctx in 0..dst_pairs {
                let sx0 = ctx * src_pairs / dst_pairs;
                let sx1 = ((ctx + 1) * src_pairs / dst_pairs)
                    .max(sx0 + 1)
                    .min(src_pairs);
                let mut sum_cb = 0u64;
                let mut sum_cr = 0u64;
                let mut cnt = 0u64;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let idx = sy * wu + sx * 2;
                        sum_cb += u64::from(buf.chroma[idx]);
                        sum_cr += u64::from(buf.chroma[idx + 1]);
                        cnt += 1;
                    }
                }
                let c = cnt.max(1);
                row[ctx * 2] = (sum_cb / c) as u16;
                row[ctx * 2 + 1] = (sum_cr / c) as u16;
            }
        });

    P010Buffer {
        width: tw,
        height: th,
        luma,
        chroma,
    }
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
    cached_frame: Option<DecodedFramePair>,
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
        Self {
            width,
            height,
            cached_frame: None,
            remap_cache: None,
            orientation_cache: None,
            compensation_cache: None,
        }
    }

    /// 设置当前已解码的双目真实画面帧。
    ///
    /// 预览专用：把单目源降采样到 [`PREVIEW_MAX_EYE_DIM`]（如 3840→1080）再缓存，remap
    /// 与采样都在降采样后的源上进行，省内存带宽。导出链路不经此引擎，仍用全分辨率。
    pub fn set_decoded_frame(&mut self, frame: Option<DecodedFramePair>) {
        self.cached_frame = frame.map(|pair| DecodedFramePair {
            master: Arc::new(downsample_p010(&pair.master, PREVIEW_MAX_EYE_DIM)),
            slave: Arc::new(downsample_p010(&pair.slave, PREVIEW_MAX_EYE_DIM)),
            presentation_time: pair.presentation_time,
            frame_index: pair.frame_index,
        });
    }

    /// 获取当前是否有真实解码帧
    #[allow(dead_code)]
    pub fn has_decoded_frame(&self) -> bool {
        self.cached_frame.is_some()
    }

    /// 读取 OSV 视频的元数据信息
    ///
    /// # Errors
    ///
    /// 当文件无法打开或元数据损坏时返回错误。
    pub fn load_metadata(&self, path: &Path) -> Result<VideoMetadata> {
        read_video_metadata(path)
    }

    /// 根据当前参数生成全景检视图像缓冲 (Send 安全)
    pub fn render_preview_buffer(
        &mut self,
        metadata: Option<&VideoMetadata>,
        yaw_deg: f32,
        mode: PreviewMode,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) -> RgbImage {
        let mut buffer = RgbImage::new(self.width, self.height);
        let pixels = buffer.make_mut_bytes();

        let yaw_rad = yaw_deg * PI / 180.0;
        let sensor_w = metadata.and_then(|m| m.clip.sensor_width).unwrap_or(3840) as f32;
        let sensor_h = metadata.and_then(|m| m.clip.sensor_height).unwrap_or(3840) as f32;
        let has_calib = metadata.is_some_and(|m| m.calibration.is_some());

        // 先把帧对克隆出来（Arc 克隆），释放对 self.cached_frame 的借用，
        // 让下面的真实几何渲染可以 &mut self 访问 remap 缓存。
        let frames = self.cached_frame.clone();
        if let Some(frames) = &frames {
            match mode {
                PreviewMode::DualFisheye => {
                    Self::draw_real_dual_fisheye(
                        pixels,
                        self.width,
                        self.height,
                        &frames.master,
                        &frames.slave,
                    );
                }
                PreviewMode::Equirectangular => {
                    self.draw_real_equirectangular(
                        pixels,
                        self.width,
                        self.height,
                        &frames.master,
                        &frames.slave,
                        metadata,
                        yaw_rad,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::SeamBlend => {
                    self.draw_real_seam_blend(
                        pixels,
                        self.width,
                        self.height,
                        &frames.master,
                        &frames.slave,
                        metadata,
                        yaw_rad,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::Perspective => {
                    self.draw_real_perspective(
                        pixels,
                        self.width,
                        self.height,
                        &frames.master,
                        &frames.slave,
                        metadata,
                        yaw_rad,
                        frame_idx,
                        options,
                    );
                }
                PreviewMode::Undistort => {
                    Self::draw_real_undistort(
                        pixels,
                        self.width,
                        self.height,
                        &frames.master,
                        &frames.slave,
                        metadata,
                        yaw_rad,
                        options,
                    );
                }
            }
        } else {
            // 未载入真实帧时使用模拟几何网格作为引导
            match mode {
                PreviewMode::Equirectangular => {
                    Self::draw_simulated_equirectangular(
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
                    Self::draw_simulated_dual_fisheye(
                        pixels,
                        self.width,
                        self.height,
                        sensor_w,
                        sensor_h,
                        has_calib,
                    );
                }
                PreviewMode::SeamBlend => {
                    Self::draw_simulated_seam(pixels, self.width, self.height, yaw_rad);
                }
                PreviewMode::Perspective | PreviewMode::Undistort => {
                    Self::draw_simulated_equirectangular(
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

        buffer
    }

    /// 从 10-bit P010 图像近邻采样并转为 sRGB（双鱼眼原画检视用）。
    #[inline(always)]
    fn sample_p010(buf: &P010Buffer, x: f32, y: f32) -> (u8, u8, u8) {
        let w = buf.width as usize;
        let h = buf.height as usize;
        if w == 0 || h == 0 {
            return (0, 0, 0);
        }
        let xi = (x.clamp(0.0, (w - 1) as f32).round() as usize).min(w - 1);
        let yi = (y.clamp(0.0, (h - 1) as f32).round() as usize).min(h - 1);
        let (r, g, b) = Self::p010_rgb_at(buf, xi, yi);
        (r as u8, g as u8, b as u8)
    }

    /// 真实双目鱼眼原画对比渲染 (Dual Fisheye)
    fn draw_real_dual_fisheye(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &P010Buffer,
        slave: &P010Buffer,
    ) {
        let half_w = w / 2;
        let row_stride = (w * 3) as usize;

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y_idx, row)| {
                let y = y_idx as u32;
                for x in 0..w {
                    let offset = (x * 3) as usize;
                    if x == half_w || x == half_w - 1 {
                        // 中间分界线
                        if offset + 2 < row.len() {
                            row[offset] = 0x25;
                            row[offset + 1] = 0x63;
                            row[offset + 2] = 0xeb;
                        }
                        continue;
                    }

                    let (color_r, color_g, color_b) = if x < half_w {
                        // 左侧: Master 相机
                        let norm_x = (x as f32) / (half_w as f32);
                        let norm_y = (y as f32) / (h as f32);
                        let src_x = norm_x * (master.width as f32);
                        let src_y = norm_y * (master.height as f32);
                        Self::sample_p010(master, src_x, src_y)
                    } else {
                        // 右侧: Slave 相机
                        let norm_x = ((x - half_w) as f32) / (half_w as f32);
                        let norm_y = (y as f32) / (h as f32);
                        let src_x = norm_x * (slave.width as f32);
                        let src_y = norm_y * (slave.height as f32);
                        Self::sample_p010(slave, src_x, src_y)
                    };

                    if offset + 2 < row.len() {
                        row[offset] = color_r;
                        row[offset + 1] = color_g;
                        row[offset + 2] = color_b;
                    }
                }
            });
    }

    /// 真实等距柱状全景拼接渲染 (Equirectangular 360°)。
    ///
    /// 几何**完全**来自 DJI Studio 的真实投影：用出厂标定建 [`build_panorama_remap`] 表
    /// （f-theta 多项式 + 每路 DJI 外参旋转 + 标定分辨率缩放 + 真实 novel-linear 接缝权重），
    /// 再对 P010 双线性采样、按表内权重融合。不做任何假抖动 / 假倾角 / 假色彩乘数。
    ///
    /// 朝向 likewise 走 DJI 真实链路：逐帧由 EIS 姿态合成 `osmo360_global_rotation`，
    /// 经基变换落到 remap 约定后对采样方向做球面旋转，使输出与 DJI 一样直立。
    fn draw_real_equirectangular(
        &mut self,
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &P010Buffer,
        slave: &P010Buffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            // 没有出厂标定就没有真实几何可言：退回引导网格，绝不拿假投影冒充 1:1。
            Self::draw_simulated_equirectangular(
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
        // 地平线校准与画面增稳在移植里共用同一条融合 EIS D·E 全局朝向阶段（不可分），
        // 任一关闭都退回相机原生朝向，与导出的 --no-global-rotation 一致。
        let orientation = self.compute_orientation(
            metadata,
            frame_idx,
            options.horizon_correct && options.stabilize,
        );
        let view = view_rotation(orientation, options.pitch_deg);
        let Some(remap) = self.get_or_build_remap(calib, master, slave, w, h) else {
            Self::draw_simulated_equirectangular(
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

        // 视角偏航 = 经度平移。全景在经度方向周期，水平循环移位就是正确的 360° 平移。
        let shift = ((yaw_rad / (2.0 * PI)) * w as f32).round() as i32;
        let width = w as usize;
        let row_stride = (w * 3) as usize;

        // 颜色补偿：在原生 remap 网格的重叠带（35%~65% 行）上生成两眼 seam 条带，走 DJI
        // CPST 分析与逐路校正。按 remap 坐标给 P010 源像素叠加对应的颜色差值。
        // 朝向/偏航作为渲染后球面旋转施加（与 DJI 同序）。
        let comp_key = Self::compensation_key(calib, master, slave, w, h);
        if options.achromatization
            && self
                .compensate_frame(&remap, master, slave, w, h, frame_idx, comp_key)
                .is_some()
        {
            if let Some(cache) = self.compensation_cache.as_ref() {
                let cm = cache.master.as_slice();
                let cs = cache.slave.as_slice();
                let r0 = cache.seam_first_row;
                let sh = cache.seam_height;
                let r1 = r0 + sh;
                if let Some(a) = view.as_ref() {
                    // 方向消旋开启时使用双线性 remap 点插值 + 双线性 CPST 色差采样，
                    // 彻底消除机身快速旋转（如 1.4°/帧）时 1280×640 最近邻取整引起的 0.28° 阶梯跳变与接缝闪烁。
                    pixels
                        .par_chunks_exact_mut(row_stride)
                        .enumerate()
                        .for_each(|(y, row)| {
                            for x in 0..width {
                                let (gx, gy) = Self::oriented_remap_coords(x, y, w, h, shift, a);
                                let point = Self::interp_remap_point(&remap.points, gx, gy, w, h);
                                let (r, g, b) = if gy > r0 as f64 - 1.0 && gy < r1 as f64 {
                                    let delta = [cm, cs].map(|strip| {
                                        Self::sample_correction(
                                            strip,
                                            gx,
                                            gy - r0 as f64,
                                            width,
                                            sh,
                                        )
                                    });
                                    Self::blend_remap_corrected(&point, master, slave, delta)
                                } else {
                                    Self::blend_remap_point(&point, master, slave)
                                };
                                let offset = x * 3;
                                row[offset] = r;
                                row[offset + 1] = g;
                                row[offset + 2] = b;
                            }
                        });
                } else {
                    pixels
                        .par_chunks_exact_mut(row_stride)
                        .enumerate()
                        .for_each(|(y, row)| {
                            for x in 0..width {
                                let index = Self::oriented_remap_index(x, y, w, h, shift, None);
                                let point = &remap.points[index];
                                let yn = index / width;
                                let (r, g, b) = if (r0..r1).contains(&yn) {
                                    let strip_index = (yn - r0) * width + index % width;
                                    Self::blend_remap_corrected(
                                        point,
                                        master,
                                        slave,
                                        [
                                            cm[strip_index].map(f32::from),
                                            cs[strip_index].map(f32::from),
                                        ],
                                    )
                                } else {
                                    Self::blend_remap_point(point, master, slave)
                                };
                                let offset = x * 3;
                                row[offset] = r;
                                row[offset + 1] = g;
                                row[offset + 2] = b;
                            }
                        });
                }
                return;
            }
        }

        // 补偿不可用（几何非法/分析失败）时退回未补偿融合，绝不拿假色彩冒充。
        if let Some(a) = view.as_ref() {
            pixels
                .par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(|(y, row)| {
                    for x in 0..width {
                        let (gx, gy) = Self::oriented_remap_coords(x, y, w, h, shift, a);
                        let point = Self::interp_remap_point(&remap.points, gx, gy, w, h);
                        let (r, g, b) = Self::blend_remap_point(&point, master, slave);
                        let offset = x * 3;
                        row[offset] = r;
                        row[offset + 1] = g;
                        row[offset + 2] = b;
                    }
                });
        } else {
            pixels
                .par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(|(y, row)| {
                    for x in 0..width {
                        let index = Self::oriented_remap_index(x, y, w, h, shift, None);
                        let point = &remap.points[index];
                        let (r, g, b) = Self::blend_remap_point(point, master, slave);
                        let offset = x * 3;
                        row[offset] = r;
                        row[offset + 1] = g;
                        row[offset + 2] = b;
                    }
                });
        }
    }

    /// 真实接缝带检视 (Seam Blend)：先渲染真实全景，再标出**真实**重叠过渡带。
    ///
    /// 重叠带直接取 remap 表里两眼都有效的像素，不再用硬编码 `pz` 阈值画一条假缝。
    fn draw_real_seam_blend(
        &mut self,
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &P010Buffer,
        slave: &P010Buffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        self.draw_real_equirectangular(
            pixels, w, h, master, slave, metadata, yaw_rad, frame_idx, options,
        );

        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            return;
        };
        let orientation = self.compute_orientation(
            metadata,
            frame_idx,
            options.horizon_correct && options.stabilize,
        );
        let view = view_rotation(orientation, options.pitch_deg);
        let Some(remap) = self.get_or_build_remap(calib, master, slave, w, h) else {
            return;
        };

        let shift = ((yaw_rad / (2.0 * PI)) * w as f32).round() as i32;
        let width = w as usize;
        let row_stride = (w * 3) as usize;

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..width {
                    let index = Self::oriented_remap_index(x, y, w, h, shift, view.as_ref());
                    let point = &remap.points[index];
                    let both_valid =
                        (point.valid & MASTER_VALID != 0) && (point.valid & SLAVE_VALID != 0);
                    if both_valid {
                        let offset = x * 3;
                        // 紫色提示真实接缝过渡带（1/3 原色 + 2/3 提示色）。
                        row[offset] = ((u16::from(row[offset]) + 0xc0 * 2) / 3) as u8;
                        row[offset + 1] = ((u16::from(row[offset + 1]) + 0x84 * 2) / 3) as u8;
                        row[offset + 2] = ((u16::from(row[offset + 2]) + 0xfc * 2) / 3) as u8;
                    }
                }
            });
    }

    /// 全景播放器透视视角 (Perspective / Rectilinear)。
    ///
    /// 与等距展开共用同一张真实 remap 表与同一条 DJI 朝向/颜色补偿链路，只是把「输出像素
    /// → 采样方向」换成透视投影：每个视口像素按视场角生成相机射线，经 `A·R_yaw·R_pitch`
    /// 旋到原生帧，反投影到等距网格后**双线性插值** remap 点（鱼眼坐标/权重），再对高分辨率
    /// 鱼眼源双线性采样。因此放大（小 FOV）时仍清晰，不出现等距网格的马赛克。不做任何假投影。
    fn draw_real_perspective(
        &mut self,
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &P010Buffer,
        slave: &P010Buffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            Self::draw_simulated_equirectangular(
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
            options.horizon_correct && options.stabilize,
        );
        let Some(remap) = self.get_or_build_remap(calib, master, slave, w, h) else {
            Self::draw_simulated_equirectangular(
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
        let fov = f64::from(options.fov_deg).clamp(20.0, 140.0);
        let half_fov = fov * std::f64::consts::PI / 180.0 * 0.5;
        let tan_half = half_fov.tan();
        let aspect = f64::from(w) / f64::from(h);
        let undistort = options.undistort;
        let wf = f64::from(w);
        let hf = f64::from(h);
        let width = w as usize;
        let row_stride = (w * 3) as usize;

        // 与等距展开共用补偿；透视视口只从条带插值颜色差值。
        let comp_key = Self::compensation_key(calib, master, slave, w, h);
        let comp = if options.achromatization
            && self
                .compensate_frame(&remap, master, slave, w, h, frame_idx, comp_key)
                .is_some()
        {
            self.compensation_cache.as_ref().map(|c| {
                (
                    c.master.as_slice(),
                    c.slave.as_slice(),
                    c.seam_first_row,
                    c.seam_height,
                )
            })
        } else {
            None
        };

        pixels
            .par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row)| {
                let ndc_y = (y as f64 + 0.5) / hf * 2.0 - 1.0;
                let ny = ndc_y * tan_half;
                for x in 0..width {
                    let ndc_x = (x as f64 + 0.5) / wf * 2.0 - 1.0;
                    // 去畸变开=矩形透视（tan）；关=等距鱼眼（theta 随半径线性），采样同一张全景。
                    let dir = if undistort {
                        let nx = ndc_x * tan_half * aspect;
                        let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
                        [nx * inv, ny * inv, inv]
                    } else {
                        let px = ndc_x * aspect;
                        let r = (px * px + ndc_y * ndc_y).sqrt();
                        let (s, c) = (r * half_fov).sin_cos();
                        if r > 1e-9 {
                            [s * px / r, s * ndc_y / r, c]
                        } else {
                            [0.0, 0.0, 1.0]
                        }
                    };
                    let world = mat3_vec(&m, dir);
                    let (u, v) = ray_to_uv(world);
                    let gx = u * wf - 0.5;
                    let gy = v * hf - 0.5;
                    let point = Self::interp_remap_point(&remap.points, gx, gy, w, h);
                    let (r, g, b) = match comp {
                        Some((cm, cs, r0, sh)) if gy > r0 as f64 - 1.0 && gy < (r0 + sh) as f64 => {
                            let delta = [cm, cs].map(|strip| {
                                Self::sample_correction(strip, gx, gy - r0 as f64, width, sh)
                            });
                            Self::blend_remap_corrected(&point, master, slave, delta)
                        }
                        _ => Self::blend_remap_point(&point, master, slave),
                    };
                    let offset = x * 3;
                    row[offset] = r;
                    row[offset + 1] = g;
                    row[offset + 2] = b;
                }
            });
    }

    /// 单目去畸变 (Undistort / Rectilinear)：把原始鱼眼用出厂 f-theta 标定校正成矩形透视画面。
    ///
    /// 每个输出像素按视场角生成矩形相机射线（镜头自身光轴系，+Z 前向），经 `R_yaw·R_pitch`
    /// 环顾后，用 [`project_f_theta`] **正向**投到原始鱼眼像素（含真实径向/切向畸变），再按
    /// remap 同款「标定分辨率→源图分辨率」换算双线性采样。无需数值求逆、不做任何假投影。
    /// 矩形视场超出鱼眼覆盖处显示暗底。纯预览，不建 remap 表、不走接缝补偿。
    fn draw_real_undistort(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        master: &P010Buffer,
        slave: &P010Buffer,
        metadata: Option<&VideoMetadata>,
        yaw_rad: f32,
        options: PreviewRenderOptions,
    ) {
        let Some(calib) = metadata.and_then(|m| m.calibration.as_ref()) else {
            Self::draw_simulated_equirectangular(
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

        // 标定分辨率 → 源图（已降采样）分辨率换算，与 remap_camera_coordinate 完全一致。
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
        let aspect = f64::from(w) / f64::from(h);
        let wf = f64::from(w);
        let hf = f64::from(h);
        let width = w as usize;
        let row_stride = (w * 3) as usize;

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
                                        Self::sample_p010_bilinear(eye, sx as f32, sy as f32);
                                    (
                                        rf.clamp(0.0, 255.0) as u8,
                                        gf.clamp(0.0, 255.0) as u8,
                                        bf.clamp(0.0, 255.0) as u8,
                                    )
                                }
                            }
                            Err(_) => (15, 17, 24),
                        };
                    let offset = x * 3;
                    row[offset] = r;
                    row[offset + 1] = g;
                    row[offset + 2] = b;
                }
            });
    }

    /// 在等距 remap 网格上按分数坐标 (gx, gy) 双线性插值出一个 [`RemapPoint`]。
    ///
    /// 经度方向环形、纬度方向夹取。鱼眼坐标按「有效角点」加权平均（无效角点不参与，避免
    /// 视场边界把坐标拉飞）；融合权重直接双线性。透视放大时由此获得平滑的高分辨率采样。
    fn interp_remap_point(
        points: &[pano_recipe_studio1211::panorama_remap::RemapPoint],
        gx: f64,
        gy: f64,
        w: u32,
        h: u32,
    ) -> pano_recipe_studio1211::panorama_remap::RemapPoint {
        use pano_recipe_studio1211::panorama_remap::RemapPoint;
        let width = w as usize;
        let x0f = gx.floor();
        let y0f = gy.floor();
        let tx = (gx - x0f) as f32;
        let ty = (gy - y0f) as f32;
        let xi0 = (x0f as i32).rem_euclid(w as i32) as usize;
        let xi1 = (xi0 + 1) % width;
        let yi0 = (y0f as i32).clamp(0, h as i32 - 1) as usize;
        let yi1 = (y0f as i32 + 1).clamp(0, h as i32 - 1) as usize;
        let corners = [
            (points[yi0 * width + xi0], (1.0 - tx) * (1.0 - ty)),
            (points[yi0 * width + xi1], tx * (1.0 - ty)),
            (points[yi1 * width + xi0], (1.0 - tx) * ty),
            (points[yi1 * width + xi1], tx * ty),
        ];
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
            mx /= mw_sum;
            my /= mw_sum;
        }
        if slave_ok {
            sx /= sw_sum;
            sy /= sw_sum;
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

    /// Interpolate the color correction only. Detail still comes from both full-resolution eyes.
    fn sample_correction(
        strip: &[[i16; 3]],
        x: f64,
        y: f64,
        width: usize,
        height: usize,
    ) -> [f32; 3] {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let tx = (x - x.floor()) as f32;
        let ty = (y - y.floor()) as f32;
        let tap = |x: i32, y: i32| {
            if !(0..height as i32).contains(&y) {
                return [0.0; 3];
            }
            strip[y as usize * width + x.rem_euclid(width as i32) as usize].map(f32::from)
        };
        let (a, b, c, d) = (
            tap(x0, y0),
            tap(x0 + 1, y0),
            tap(x0, y0 + 1),
            tap(x0 + 1, y0 + 1),
        );
        std::array::from_fn(|k| {
            (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty
        })
    }

    /// 取（或按标定 + 尺寸重建）真实全景 remap 表。
    ///
    /// 表只由标定与尺寸决定，整段素材建一次即可；标定指纹变化（换素材）时重建。
    fn get_or_build_remap(
        &mut self,
        calib: &PanoramaCalibration,
        master: &P010Buffer,
        slave: &P010Buffer,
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
            // 重叠区取产品 CPU 网格分割的默认值（slave 0..65%，master 35..100%）。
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

    /// 按 remap 表一点融合两眼：真实 novel-linear 权重 + 双线性采样。
    ///
    /// `master_weight` 已由 `build_panorama_remap` 填好：仅 master=1、仅 slave=0、
    /// 重叠区=按整列有效边界算出的线性权重。这里不再自造任何过渡曲线。
    fn blend_remap_point(
        point: &pano_recipe_studio1211::panorama_remap::RemapPoint,
        master: &P010Buffer,
        slave: &P010Buffer,
    ) -> (u8, u8, u8) {
        Self::blend_remap_corrected(point, master, slave, [[0.0; 3]; 2])
    }

    fn blend_remap_corrected(
        point: &pano_recipe_studio1211::panorama_remap::RemapPoint,
        master: &P010Buffer,
        slave: &P010Buffer,
        delta: [[f32; 3]; 2],
    ) -> (u8, u8, u8) {
        let master_valid = point.valid & MASTER_VALID != 0;
        let slave_valid = point.valid & SLAVE_VALID != 0;
        if !master_valid && !slave_valid {
            // 两眼视场之外：与既有暗底一致。
            return (15, 17, 24);
        }
        let mw = point.master_weight;
        let sw = 1.0 - mw;
        let (mr, mg, mb) = if master_valid {
            Self::sample_p010_bilinear(master, point.master_x, point.master_y)
        } else {
            (0.0, 0.0, 0.0)
        };
        let (sr, sg, sb) = if slave_valid {
            Self::sample_p010_bilinear(slave, point.slave_x, point.slave_y)
        } else {
            (0.0, 0.0, 0.0)
        };
        let mix = |m: f32, s: f32, k: usize| {
            ((m + delta[0][k]) * mw + (s + delta[1][k]) * sw).clamp(0.0, 255.0) as u8
        };
        (mix(mr, sr, 0), mix(mg, sg, 1), mix(mb, sb, 2))
    }

    /// 颜色补偿缓存键：与 remap 重建触发一致（标定指纹 + 两眼源尺寸 + 输出尺寸）。
    fn compensation_key(
        calib: &PanoramaCalibration,
        master: &P010Buffer,
        slave: &P010Buffer,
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

    /// 逐帧生成两眼 seam 条带并走 DJI 颜色补偿（CPST 常规 + 边缘），把相对两眼原色的逐像素差值存入缓存。
    ///
    /// 输入是**对齐 warp 之后、未校正**的那一对（与参考实现一致）：在原生 remap 网格的重叠带
    /// （`master_overlap_begin..end`，默认 35%~65% 行）上对每路按表内鱼眼坐标双线性采样成
    /// 8-bit RGBA（视场外 alpha=0）。条带必须宽而短——CPST 要求 `extent=(w*0.038/h)*4>1`
    /// （宽高比 > 6.58），整幅 2:1 全景不满足，故只取重叠条。交给
    /// `AiCompensationSession::analyze` 求逐行 alpha / 逐列增益 / 边缘增益，再用
    /// `correct_compensation` 逐路校正。几何变化重建会话；同帧复用；非相邻帧（seek）清历史。
    /// 任何一步失败返回 `None`，调用方退回未补偿融合。
    fn compensate_frame(
        &mut self,
        remap: &PanoramaRemap,
        master: &P010Buffer,
        slave: &P010Buffer,
        w: u32,
        h: u32,
        frame_idx: usize,
        key: u64,
    ) -> Option<()> {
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
                master: Vec::new(),
                slave: Vec::new(),
                seam_first_row: 0,
                seam_height: 0,
                parameters: None,
                last_analyze_frame: 0,
                pending_reset_analyze: false,
            });
        }
        let cache = self.compensation_cache.as_mut()?;
        // 先非阻塞收割后台已完成的 CPST 参数，匹配当前 key 与 epoch 才采纳。
        if let Some(rx) = cache.worker.rx.as_ref() {
            while let Ok(res) = rx.try_recv() {
                cache.worker.in_flight = false;
                if res.key == cache.key && res.epoch == cache.epoch {
                    if let Some(params) = res.parameters {
                        cache.parameters = Some(params);
                        cache.last_analyze_frame = res.frame_idx;
                    }
                }
            }
        }
        if cache.has_last && cache.last_frame == frame_idx {
            return Some(());
        }
        let is_seek = cache.has_last && frame_idx != cache.last_frame + 1;
        if is_seek {
            cache.epoch = cache.epoch.wrapping_add(1);
            cache.pending_reset_analyze = true;
        }

        // 重叠带 = remap 的 master_overlap_begin..end（默认 35%~65% 行）。seam 条带是宽而短
        // 的重叠条（宽高比 > 6.58 才满足 CPST 的 extent > 1），不是整幅 2:1 全景。
        let overlap = RemapOptions::default();
        let width = w as usize;
        let r0 = (overlap.master_overlap_begin * f64::from(h)) as usize;
        let r1 = (overlap.master_overlap_end * f64::from(h)) as usize;
        let seam_height = r1.saturating_sub(r0);
        if seam_height == 0 {
            return None;
        }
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
                        Self::sample_p010_bilinear(master, point.master_x, point.master_y);
                    m[0] = r.round().clamp(0.0, 255.0) as u8;
                    m[1] = g.round().clamp(0.0, 255.0) as u8;
                    m[2] = b.round().clamp(0.0, 255.0) as u8;
                    m[3] = 255;
                }
                if point.valid & SLAVE_VALID != 0 {
                    let (r, g, b) = Self::sample_p010_bilinear(slave, point.slave_x, point.slave_y);
                    s[0] = r.round().clamp(0.0, 255.0) as u8;
                    s[1] = g.round().clamp(0.0, 255.0) as u8;
                    s[2] = b.round().clamp(0.0, 255.0) as u8;
                    s[3] = 255;
                }
            });

        // 首次载入（尚无任何参数）时同步执行一次以保证首帧色彩准确；
        // 之后播放/拖动期间全部交由后台单槽线程异步刷新，主线程零 75ms 阻塞，彻底消除周期性抽顿！
        if cache.parameters.is_none() {
            if let (Some(tx), Some(rx)) = (cache.worker.tx.as_ref(), cache.worker.rx.as_ref()) {
                let req = AsyncCpstRequest {
                    key: cache.key,
                    epoch: cache.epoch,
                    frame_idx,
                    reset_session: true,
                    slave: slave_seam.clone(),
                    master: master_seam.clone(),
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
        } else {
            let need_refresh = cache.pending_reset_analyze
                || frame_idx.saturating_sub(cache.last_analyze_frame) >= COMP_ANALYZE_INTERVAL;
            if need_refresh && !cache.worker.in_flight {
                if let Some(tx) = cache.worker.tx.as_ref() {
                    let req = AsyncCpstRequest {
                        key: cache.key,
                        epoch: cache.epoch,
                        frame_idx,
                        reset_session: cache.pending_reset_analyze,
                        slave: slave_seam.clone(),
                        master: master_seam.clone(),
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
        }
        let parameters = cache.parameters.as_ref()?;
        let [corrected_slave, corrected_master] = correct_compensation(
            &slave_seam.span(),
            &master_seam.span(),
            parameters,
            CompensationDevice::SuppressTranslucent,
        )
        .ok()?;
        // Store signed differences so uncorrected detail and sampling precision
        // match on both sides of the band, including in a zoomed viewport.
        let deltas = |original: &[u8], corrected: &[u8]| {
            original
                .chunks_exact(4)
                .zip(corrected.chunks_exact(4))
                .map(|(a, b)| std::array::from_fn(|k| i16::from(b[k]) - i16::from(a[k])))
                .collect()
        };
        cache.master = deltas(&master_seam.pixels, &corrected_master.pixels);
        cache.slave = deltas(&slave_seam.pixels, &corrected_slave.pixels);
        cache.seam_first_row = r0;
        cache.seam_height = seam_height;
        cache.last_frame = frame_idx;
        cache.has_last = true;
        Some(())
    }

    /// 逐帧合成 DJI 真实方向旋转（remap 约定下的「直立→原生」矩阵 A）。
    ///
    /// 走与导出完全相同的链：`make_oq101_frame_attitudes` →
    /// `compose_eis_and_horizontal_rotation` → `compose_studio_view_matrix` →
    /// `osmo360_global_rotation`，再用数值标定好的基变换 `A = B1 · R_dji · B2` 落到
    /// remap 约定。EIS 时序/姿态缺失或非法时返回 `None`（退回相机原生朝向，不冒充）。
    fn compute_orientation(
        &mut self,
        metadata: Option<&VideoMetadata>,
        frame_idx: usize,
        horizon_correct: bool,
    ) -> Option<Mat3> {
        // 地平线校准关闭时不施加 EIS 全局旋转，与导出的 --no-global-rotation 一致：
        // 预览退回相机原生朝向，开关因此可见地改变画面水平。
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
            let config = Oq101Configuration {
                input_width: 3840,
                input_height: 3840,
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
            // 单帧曝光/姿态残缺时沿用上一帧世界系方向，避免退回未增稳原生朝向产生 90°–180° 跳变。
            None => cache.has_last.then_some(cache.last_matrix),
        }
    }

    /// `A = B1 · R_dji · B2`：把 DJI 全局旋转落到 remap 约定（基变换由探针标定）。
    #[allow(dead_code)]
    fn apply_orientation_basis(r: &[f32; 9]) -> Mat3 {
        apply_orientation_basis(r)
    }

    /// 输出像素 → remap 表连续浮点坐标 `(gx, gy)`（供双线性插值消除旋转阶梯闪烁）。
    #[inline]
    fn oriented_remap_coords(
        x: usize,
        y: usize,
        w: u32,
        h: u32,
        shift: i32,
        orientation: &Mat3,
    ) -> (f64, f64) {
        let src_col = (x as i32 + shift).rem_euclid(w as i32) as u32;
        let ray_out = equirect_ray(src_col, y as u32, w, h);
        let ray_in = mat3_vec(orientation, ray_out);
        let (u, v) = ray_to_uv(ray_in);
        (u * f64::from(w) - 0.5, v * f64::from(h) - 0.5)
    }

    /// 输出像素 → remap 表下标。无方向矩阵时退化为经度循环平移；有时先按 DJI 旋转
    /// 把直立采样方向转回原生帧，再反投影到 remap 网格。
    fn oriented_remap_index(
        x: usize,
        y: usize,
        w: u32,
        h: u32,
        shift: i32,
        orientation: Option<&Mat3>,
    ) -> usize {
        let width = w as usize;
        let src_col = (x as i32 + shift).rem_euclid(w as i32) as usize;
        let Some(a) = orientation else {
            return y * width + src_col;
        };
        let ray_out = equirect_ray(src_col as u32, y as u32, w, h);
        let ray_in = mat3_vec(a, ray_out);
        let (u, v) = ray_to_uv(ray_in);
        let xi = (u * f64::from(w) - 0.5).round() as i32;
        let yi = (v * f64::from(h) - 0.5).round() as i32;
        let xi = xi.rem_euclid(w as i32) as usize;
        let yi = yi.clamp(0, h as i32 - 1) as usize;
        yi * width + xi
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

    /// P010 双线性采样 → sRGB (f32, 0..255)。两个方向都夹取，与真实 remap 的
    /// `sample_clamped` 一致（经度方向不环形，避免鱼眼左右边缘互相污染）。
    fn sample_p010_bilinear(buf: &P010Buffer, x: f32, y: f32) -> (f32, f32, f32) {
        let w = buf.width as usize;
        let h = buf.height as usize;
        if w == 0 || h == 0 {
            return (0.0, 0.0, 0.0);
        }
        let cx = f64::from(x).clamp(0.0, (w - 1) as f64);
        let cy = f64::from(y).clamp(0.0, (h - 1) as f64);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (cx - x0 as f64) as f32;
        let ty = (cy - y0 as f64) as f32;
        let (r00, g00, b00) = Self::p010_rgb_at(buf, x0, y0);
        let (r10, g10, b10) = Self::p010_rgb_at(buf, x1, y0);
        let (r01, g01, b01) = Self::p010_rgb_at(buf, x0, y1);
        let (r11, g11, b11) = Self::p010_rgb_at(buf, x1, y1);
        let lerp = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
        (
            lerp(lerp(r00, r10, tx), lerp(r01, r11, tx), ty),
            lerp(lerp(g00, g10, tx), lerp(g01, g11, tx), ty),
            lerp(lerp(b00, b10, tx), lerp(b01, b11, tx), ty),
        )
    }

    /// 整数坐标取 P010 像素 → sRGB (f32, 0..255)。BT.709 limited 范围。
    fn p010_rgb_at(buf: &P010Buffer, xi: usize, yi: usize) -> (f32, f32, f32) {
        let w = buf.width as usize;
        let h = buf.height as usize;
        if w == 0 || h == 0 {
            return (0.0, 0.0, 0.0);
        }
        let xi = xi.min(w - 1);
        let yi = yi.min(h - 1);
        let luma_idx = yi * w + xi;
        let chroma_idx = (yi / 2) * w + (xi / 2) * 2;
        if luma_idx >= buf.luma.len() || chroma_idx + 1 >= buf.chroma.len() {
            return (0.0, 0.0, 0.0);
        }
        let y_raw = buf.luma[luma_idx] >> 6;
        let cb_raw = buf.chroma[chroma_idx] >> 6;
        let cr_raw = buf.chroma[chroma_idx + 1] >> 6;
        let y_val = PREVIEW_COLOR_TABLES[0][y_raw as usize];
        let r = (y_val + PREVIEW_COLOR_TABLES[1][cr_raw as usize]).clamp(0.0, 1.0);
        let g = (y_val
            - PREVIEW_COLOR_TABLES[2][cb_raw as usize]
            - PREVIEW_COLOR_TABLES[3][cr_raw as usize])
            .clamp(0.0, 1.0);
        let b = (y_val + PREVIEW_COLOR_TABLES[4][cb_raw as usize]).clamp(0.0, 1.0);
        (r * 255.0, g * 255.0, b * 255.0)
    }

    /// 模拟全景几何网格（未载入文件或降级时展示）
    fn draw_simulated_equirectangular(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        yaw_rad: f32,
        has_calib: bool,
        frame_idx: usize,
        options: PreviewRenderOptions,
    ) {
        let row_stride = (w * 3) as usize;
        let wave_phase = (frame_idx as f32) * 0.1;

        let seam_thresh = if options.high_precision {
            0.080f32
        } else {
            0.025f32
        };

        // 地平线校准反馈：关闭地平线校准时立即呈现 10° 物理机身倾斜，开启时锁定严格水平
        let horizon_tilt = if options.horizon_correct {
            0.0
        } else {
            0.18f32 // ~10.3° 真实机身物理倾斜
        };

        // 增稳控制反馈：关闭增稳时引入机身瞬时高频微晃颤动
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
                let _cos_lat = lat.cos();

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
                            // 高精度模式：紫色神经网络无缝融合光晕
                            (0x8b, 0x5c, 0xf6)
                        } else {
                            // 光流模式：青色动态寻缝接缝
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

                    // 消色差模式反馈：关闭消色差时右侧背阴区域直出未补偿曝光（-22% 偏暗且微冷）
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

                    let offset = (x * 3) as usize;
                    if offset + 2 < row.len() {
                        row[offset] = out_r;
                        row[offset + 1] = out_g;
                        row[offset + 2] = out_b;
                    }
                }
            });
    }

    /// 模拟双鱼眼几何网格
    fn draw_simulated_dual_fisheye(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        _sensor_w: f32,
        _sensor_h: f32,
        has_calib: bool,
    ) {
        let half_w = w / 2;
        let radius = (half_w.min(h) as f32) * 0.42;

        for y in 0..h {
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

                let idx = ((y * w + x) * 3) as usize;
                if let Some(chunk) = pixels.get_mut(idx..idx + 3) {
                    chunk[0] = if has_calib && (dist - radius * 0.5).abs() < 1.0 {
                        0x4f
                    } else {
                        r
                    };
                    chunk[1] = if has_calib && (dist - radius * 0.5).abs() < 1.0 {
                        0xa3
                    } else {
                        g
                    };
                    chunk[2] = if has_calib && (dist - radius * 0.5).abs() < 1.0 {
                        0xff
                    } else {
                        b
                    };
                }
            }
        }
    }

    /// 模拟接缝光流检视带
    fn draw_simulated_seam(pixels: &mut [u8], w: u32, h: u32, yaw_rad: f32) {
        for y in 0..h {
            let v = (y as f32) / (h as f32);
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

                let idx = ((y * w + x) * 3) as usize;
                if let Some(chunk) = pixels.get_mut(idx..idx + 3) {
                    chunk[0] = r;
                    chunk[1] = g;
                    chunk[2] = b;
                }
            }
        }
    }
}
