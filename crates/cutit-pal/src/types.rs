// SPDX-License-Identifier: LicenseRef-Proprietary

//! 平台无关的值类型与跨层数据契约。

use std::fmt;
use std::path::PathBuf;

/// 平台抽象层结果类型。
pub type PalResult<T> = Result<T, PalError>;

/// 平台抽象层错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PalError {
    /// 目标文件不存在或无法读取。
    NotFound(String),
    /// 不支持的媒体格式或参数。
    Unsupported(String),
    /// 解码、渲染或导出管线错误。
    Runtime(String),
}

impl fmt::Display for PalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(m) => write!(f, "未找到资源: {m}"),
            Self::Unsupported(m) => write!(f, "当前平台不支持: {m}"),
            Self::Runtime(m) => write!(f, "运行时错误: {m}"),
        }
    }
}

impl std::error::Error for PalError {}

/// GPU 图形/计算后端类型。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuApiKind {
    /// 纯 CPU 回退。
    #[default]
    Cpu = 0,
    /// Apple Metal。
    Metal = 1,
    /// NVIDIA CUDA。
    Cuda = 2,
    /// Vulkan（跨平台 Linux/Windows/Android）。
    Vulkan = 3,
    /// Direct3D 12（Windows）。
    Direct3D12 = 4,
    /// OpenGL ES / Rockchip RGA。
    OpenGlEs = 5,
}

/// 硬件视频编解码加速类型。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoAccelKind {
    /// 软件编解码回退。
    #[default]
    Software = 0,
    /// Apple VideoToolbox。
    VideoToolbox = 1,
    /// NVIDIA NVDEC / NVENC。
    NvdecNvenc = 2,
    /// Windows Media Foundation / D3D11VA。
    MediaFoundation = 3,
    /// Linux VA-API。
    Vaapi = 4,
    /// Rockchip MPP。
    RockchipMpp = 5,
}

/// AI 推理加速后端类型。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiAccelKind {
    /// CPU 回退。
    #[default]
    CpuFallback = 0,
    /// Apple CoreML / Neural Engine。
    CoreMlAne = 1,
    /// NVIDIA TensorRT。
    TensorRt = 2,
    /// Windows DirectML。
    DirectMl = 3,
    /// Rockchip RKNN。
    Rknn = 4,
}

/// 实时音频输出后端类型。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioApiKind {
    /// 静音空后端（无头测试 / CI 环境）。
    #[default]
    Null = 0,
    /// Apple CoreAudio / AudioToolbox。
    CoreAudio = 1,
    /// Windows WASAPI。
    Wasapi = 2,
    /// Linux PipeWire / PulseAudio。
    PipeWire = 3,
}

/// 运行时探测到的完整硬件能力清单（只读，供上层 UI 展示与策略选择）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformCapabilities {
    /// 平台名称（例如 `"macOS Apple Silicon"`）。
    pub platform_name: String,
    /// GPU 图形/计算 API。
    pub gpu_api: GpuApiKind,
    /// GPU 硬件设备名称。
    pub gpu_device_name: String,
    /// 视频硬件编解码引擎。
    pub video_accel: VideoAccelKind,
    /// AI 推理加速引擎。
    pub ai_accel: AiAccelKind,
    /// 实时音频输出引擎。
    pub audio_api: AudioApiKind,
    /// 是否支持零拷贝硬件纹理句柄导出。
    pub zero_copy_gpu_interop: bool,
    /// 是否具备 80 类检测 + 1728-D Re-ID 视觉模型。
    pub ai_tracking_ready: bool,
    /// 供顶部状态徽章展示的紧凑硬件摘要（如 `"Metal · VideoToolbox · ANE"`）。
    pub summary_badge: String,
}

/// 媒体文件分类。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MediaKind {
    /// 未知格式。
    #[default]
    Unknown = 0,
    /// DJI 360° 全景 `.OSV` 双鱼眼流。
    Pano360Osv = 1,
    /// 标准平面视频（`.mp4` / `.mov` / `.mkv` / `.webm`）。
    StandardVideo = 2,
    /// 静态图像（`.png` / `.jpg` / `.webp`）。
    Image = 3,
    /// 纯音频（`.wav` / `.mp3` / `.m4a` / `.aac` / `.flac`）。
    Audio = 4,
}

/// 帧像素语义（用于 360° 与平面统一渲染器路由）。
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameSourceKind {
    /// 2:1 等距柱状全景（供 360° 球面重投影）。
    #[default]
    Equirectangular = 0,
    /// 2:1 接缝检视全景。
    SeamInspect = 1,
    /// 并排原始双鱼眼。
    DualFisheye = 2,
    /// 标准 2D 平面图像/视频帧。
    Flat2D = 3,
}

/// GPU 表面像素格式。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuPixelFormat {
    /// 8-bit sRGB/线性 RGBA。
    #[default]
    Rgba8Unorm = 0,
    /// 8-bit BGRA。
    Bgra8Unorm = 1,
    /// 10-bit 4:2:0 P010 双平面。
    P010 = 2,
    /// 8-bit 4:2:0 NV12 双平面。
    Nv12 = 3,
}

/// 不透明跨平台 GPU 表面句柄（供 `QRhi` 零拷贝导入或安全回退上传）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSurfaceHandle {
    /// 句柄所属的 GPU API。
    pub api: GpuApiKind,
    /// 底层不透明原生对象指针（例如 `MTLTexture*` / `VkImage` / `ID3D12Resource*`；0 表示无原生句柄）。
    pub native_object: usize,
    /// 宽度（像素）。
    pub width: u32,
    /// 高度（像素）。
    pub height: u32,
    /// 像素格式。
    pub format: GpuPixelFormat,
}

/// 解码后的一帧图像（同时兼容 CPU staging RGBA8 与可选零拷贝 GPU 句柄）。
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// 宽度（像素）。
    pub width: u32,
    /// 高度（像素）。
    pub height: u32,
    /// 帧时间戳（秒）。
    pub pts_secs: f64,
    /// 帧语义。
    pub source_kind: FrameSourceKind,
    /// RGBA8 像素数据（`width * height * 4`）。
    pub rgba: Vec<u8>,
    /// 可选零拷贝原生 GPU 纹理句柄。
    pub gpu_handle: Option<GpuSurfaceHandle>,
}

/// 音频波形峰值摘要（归一化 `[0.0, 1.0]`，用于时间轴音轨与视频音轨实时波形绘制）。
#[derive(Debug, Clone, Default)]
pub struct WaveformPeaks {
    /// 归一化振幅包络。
    pub peaks: Vec<f32>,
    /// 原始音频时长（秒）。
    pub duration_secs: f64,
    /// 采样率（Hz）。
    pub sample_rate: u32,
    /// 声道数。
    pub channels: u16,
}

/// 时间轴 IMU 曲线点数。
pub const IMU_CURVE_POINTS: usize = 96;
/// 实时 RGB 直方图分箱数。
pub const HISTOGRAM_BINS: usize = 64;

/// 探测单个媒体文件后的统一元数据、缩略图与波形/IMU 摘要。
#[derive(Debug, Clone)]
pub struct MediaProbe {
    /// 媒体类型。
    pub kind: MediaKind,
    /// 文件绝对路径。
    pub path: PathBuf,
    /// 展示名称（文件名）。
    pub display_name: String,
    /// 相机/编码器设备名。
    pub product_name: String,
    /// 分辨率宽（音频为 0）。
    pub width: u32,
    /// 分辨率高（音频为 0）。
    pub height: u32,
    /// 尺寸描述文本（如 `"3840×3840"` 或 `"1920×1080"`）。
    pub dimensions_text: String,
    /// 色彩空间文本（如 `"Rec.709"` / `"DJI D-Log M"`）。
    pub color_space: String,
    /// 位深文本（如 `"10-bit"` / `"8-bit"`）。
    pub bit_depth: String,
    /// 总帧数。
    pub total_frames: u32,
    /// 帧率。
    pub fps: f32,
    /// 总时长（秒）。
    pub duration_secs: f64,
    /// 文件大小（字节）。
    pub file_size_bytes: u64,
    /// 是否包含音轨。
    pub has_audio: bool,
    /// 是否为 360° 全景素材。
    pub is_pano_360: bool,
    /// 是否包含相机内参标定。
    pub has_calibration: bool,
    /// 是否包含 IMU 姿态轨迹。
    pub has_imu_track: bool,
    /// IMU 帧样本数。
    pub imu_samples: u32,
    /// 360° 默认前向偏航角（度）。
    pub default_yaw_deg: f32,
    /// 360° 默认前向俯仰角（度）。
    pub default_pitch_deg: f32,
    /// 360° IMU 运动曲线。
    pub imu_curve: [f32; IMU_CURVE_POINTS],
    /// 缩略图宽。
    pub thumb_width: u32,
    /// 缩略图高。
    pub thumb_height: u32,
    /// 缩略图 RGBA8。
    pub thumb_rgba: Vec<u8>,
    /// 音频波形峰值摘要。
    pub waveform: WaveformPeaks,
}

/// 360° 拼接与检视配置（平台无关）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanoStitchConfig {
    /// 0 = 传统光流, 1 = AI 光流, 2 = 高精度。
    pub stitch_mode: i32,
    /// 开启防抖（EIS）。
    pub stabilize: bool,
    /// 开启地平线锁定。
    pub horizon_correct: bool,
    /// 开启色散消除。
    pub achromatization: bool,
    /// 0 = 实时预览, 1 = 接缝检视, 2 = 双鱼眼, 3 = 视锥(360°+ROI), 4 = 成片(生产管线流)。
    pub inspect_mode: i32,
}

impl Default for PanoStitchConfig {
    fn default() -> Self {
        Self {
            stitch_mode: 2,
            stabilize: true,
            horizon_correct: true,
            achromatization: true,
            inspect_mode: 0,
        }
    }
}

/// 360° 实时播放与帧代次快照。
#[derive(Debug, Clone, Copy, Default)]
pub struct PanoPlaybackSnapshot {
    /// 帧代次号（每次发布新纹理递增）。
    pub frame_generation: u64,
    /// 纹理宽。
    pub frame_width: u32,
    /// 纹理高。
    pub frame_height: u32,
    /// 帧像素语义。
    pub source_kind: FrameSourceKind,
    /// 当前帧号。
    pub frame_index: u32,
    /// 素材总帧数。
    pub total_frames: u32,
    /// 素材原生帧率。
    pub content_fps: f32,
    /// 实际播放帧率。
    pub playback_fps: f32,
    /// 距离最近一次上屏发布的精确秒数（供 60Hz/120Hz VSync PLL）。
    pub frame_age_secs: f32,
    /// 是否正在播放。
    pub is_playing: bool,
    /// 是否正在加载/追帧。
    pub is_loading: bool,
    /// 是否存在活动真实素材。
    pub has_real_source: bool,
}

/// 64-bin RGB 直方图快照（归一化 `0..=1000`）。
#[derive(Debug, Clone, Copy)]
pub struct PanoHistogram {
    /// 红通道分箱。
    pub r: [u32; HISTOGRAM_BINS],
    /// 绿通道分箱。
    pub g: [u32; HISTOGRAM_BINS],
    /// 蓝通道分箱。
    pub b: [u32; HISTOGRAM_BINS],
}

impl Default for PanoHistogram {
    fn default() -> Self {
        Self {
            r: [0; HISTOGRAM_BINS],
            g: [0; HISTOGRAM_BINS],
            b: [0; HISTOGRAM_BINS],
        }
    }
}

/// 360° 视觉-IMU 移动速度方向分析状态。
#[derive(Debug, Clone, Copy, Default)]
pub struct PanoVelocityState {
    /// 0=待分析, 1=分析中, 2=视觉+IMU刚性融合, 3=视觉FOE手持主导, 4=纯IMU回退。
    pub status: u8,
    /// 分析进度 `0.0..=1.0`。
    pub progress: f32,
    /// 轨迹修订号。
    pub revision: u64,
}

/// 360° 视口相机参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanoViewportCamera {
    /// 偏航角（度）。
    pub yaw_deg: f32,
    /// 俯仰角（度）。
    pub pitch_deg: f32,
    /// 滚转角（度）。
    pub roll_deg: f32,
    /// 视场角（度）。
    pub fov_deg: f32,
    /// 视口宽高比。
    pub aspect: f32,
    /// 渲染模式（0=透视, 1=等距鱼眼, 2=小行星, 3=360°等距柱状）。
    pub render_mode: i32,
}

impl Default for PanoViewportCamera {
    fn default() -> Self {
        Self {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 86.0,
            aspect: 16.0 / 9.0,
            render_mode: 0,
        }
    }
}

/// AI 检测出的候选主体（归一化视口坐标 `[0, 1]`）。
#[derive(Debug, Clone)]
pub struct PanoDetectedSubject {
    /// 左上角 X。
    pub x: f32,
    /// 左上角 Y。
    pub y: f32,
    /// 宽度。
    pub width: f32,
    /// 高度。
    pub height: f32,
    /// 置信度 `0.0..=1.0`。
    pub confidence: f32,
    /// COCO 类别编号 `0..=79`。
    pub class_id: u8,
    /// 中文语义类别名。
    pub label: String,
}

/// 360° 球面主体跟踪请求。
#[derive(Debug, Clone, Copy)]
pub struct PanoSubjectRequest {
    /// 锚点帧号。
    pub anchor_frame: u32,
    /// 起始帧号。
    pub start_frame: u32,
    /// 结束帧号。
    pub end_frame: u32,
    /// 选框左边界 `[0, 1]`。
    pub box_u0: f32,
    /// 选框上边界 `[0, 1]`。
    pub box_v0: f32,
    /// 选框右边界 `[0, 1]`。
    pub box_u1: f32,
    /// 选框下边界 `[0, 1]`。
    pub box_v1: f32,
    /// 当前视口相机。
    pub camera: PanoViewportCamera,
    /// 语义类别（`-1` 自动识别/通用，`0..=79` COCO 类别）。
    pub target_class_id: i16,
}

/// 360° 主体跟踪状态摘要。
#[derive(Debug, Clone)]
pub struct PanoSubjectState {
    /// 0=空闲, 1=跟踪中, 2=就绪, 3=失败。
    pub status: u8,
    /// 是否启用了硬件 AI 检测 + Re-ID 加速。
    pub used_ai_reid: bool,
    /// 语义类别编号（`-1` 为自定义）。
    pub target_class_id: i16,
    /// 中文语义标签。
    pub target_label: String,
    /// 跟踪进度 `0.0..=1.0`。
    pub progress: f32,
    /// 修订号。
    pub revision: u64,
    /// 锚点帧。
    pub anchor_frame: u32,
    /// 已跟踪帧数。
    pub tracked_frames: u32,
    /// 总帧数。
    pub total_frames: u32,
    /// 有效锁定率 `0.0..=1.0`。
    pub lock_ratio: f32,
}

impl Default for PanoSubjectState {
    fn default() -> Self {
        Self {
            status: 0,
            used_ai_reid: false,
            target_class_id: -1,
            target_label: String::new(),
            progress: 0.0,
            revision: 0,
            anchor_frame: 0,
            tracked_frames: 0,
            total_frames: 0,
            lock_ratio: 0.0,
        }
    }
}

/// 视口重投影后的实时跟踪框。
#[derive(Debug, Clone, Copy, Default)]
pub struct PanoSubjectBox {
    /// 在当前视角下是否可见。
    pub visible: bool,
    /// 左上角 X。
    pub x: f32,
    /// 左上角 Y。
    pub y: f32,
    /// 宽度。
    pub width: f32,
    /// 高度。
    pub height: f32,
    /// 当前帧锁定置信度。
    pub confidence: f32,
}

/// 烘焙出的 360° 运镜关键帧。
#[derive(Debug, Clone, Copy, Default)]
pub struct PanoKeyframe {
    /// 视频帧号。
    pub frame: u32,
    /// 归一化时间轴位置 `0.0..=1.0`。
    pub pos: f64,
    /// 偏航角（度）。
    pub yaw_deg: f32,
    /// 俯仰角（度）。
    pub pitch_deg: f32,
    /// 滚转角（度）。
    pub roll_deg: f32,
    /// 视场角（度）。
    pub fov_deg: f32,
}

/// 导出任务配置（统一覆盖 360° 硬件直出与常规 NLE 多轨导出）。
#[derive(Debug, Clone)]
pub struct ExportJobSpec {
    /// 主输入素材路径。
    pub input_path: PathBuf,
    /// 输出文件路径。
    pub output_path: PathBuf,
    /// 算法资源包目录（360° 导出时使用）。
    pub resource_root: String,
    /// 是否走 360° 硬件拼接/重取景管线。
    pub is_pano_360: bool,
    /// 输出容器格式（`"mp4"` / `"mov"` / `"webm"`）。
    pub container_format: String,
    /// 视频编码器偏好（`"h264"` / `"hevc"` / `"vp9"`）。
    pub video_codec: String,
    /// 输出宽度。
    pub output_width: u32,
    /// 输出高度。
    pub output_height: u32,
    /// 目标帧率。
    pub fps: f32,
    /// 目标码率（bps）。
    pub bitrate_bps: u32,
    /// 最大帧数（0 表示全片）。
    pub max_frames: u32,
    /// 是否包含音频。
    pub include_audio: bool,
    /// 360° 高精度模式。
    pub high_precision: bool,
    /// 360° AI 光流。
    pub ai_flow: bool,
    /// 360° 防抖。
    pub stabilize: bool,
    /// 360° 地平线锁定。
    pub horizon_correct: bool,
    /// 360° 色散消除。
    pub achromatization: bool,
    /// 是否覆盖已有输出文件。
    pub overwrite: bool,
    /// 360° 是否开启平面重取景（false 表示输出 2:1 360° ERP）。
    pub reframe: bool,
    /// 360° 静态偏航角。
    pub reframe_yaw_deg: f32,
    /// 360° 静态俯仰角。
    pub reframe_pitch_deg: f32,
    /// 360° 静态滚转角。
    pub reframe_roll_deg: f32,
    /// 360° 静态视场角。
    pub reframe_fov_deg: f32,
    /// 360° 投影类型（0=透视, 1=等距, 2=小行星）。
    pub reframe_projection: u32,
    /// 360° 序列化关键帧串 `frame:yaw:pitch:roll:fov;...`。
    pub reframe_keyframes: String,
    /// 关闭 GOP 跳过。
    pub no_gop_skip: bool,
    /// 编码策略（`"default"` / `"speed"` / `"realtime"`）。
    pub encoder_policy: String,
    /// 常规 NLE 裁剪起点（秒）。
    pub trim_start_secs: f64,
    /// 常规 NLE 裁剪时长（秒，0 表示全长）。
    pub trim_duration_secs: f64,
}

/// 导出进度快照。
#[derive(Debug, Clone)]
pub struct ExportProgress {
    /// 是否正在导出。
    pub is_exporting: bool,
    /// 是否已结束。
    pub is_finished: bool,
    /// 是否出错。
    pub has_error: bool,
    /// 进度比例 `0.0..=1.0`。
    pub progress_ratio: f32,
    /// 当前已编码帧数。
    pub current_frame: u32,
    /// 总帧数。
    pub total_frames: u32,
    /// 实时导出速度（fps）。
    pub fps: f32,
    /// 主状态文案。
    pub status: String,
    /// 详情文案。
    pub detail: String,
}

impl Default for ExportProgress {
    fn default() -> Self {
        Self {
            is_exporting: false,
            is_finished: false,
            has_error: false,
            progress_ratio: 0.0,
            current_frame: 0,
            total_frames: 0,
            fps: 0.0,
            status: "就绪".to_string(),
            detail: String::new(),
        }
    }
}
