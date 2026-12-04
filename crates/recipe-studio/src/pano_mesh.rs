// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景网格与 EIS 的 CPU 几何。
//!
//! 这些结构是**上传给 GPU 的 buffer 的内存镜像**，不是内部数据结构：顶点是 float4、纹理
//! 坐标是连续 float2、索引是 `u32`，布局和字段顺序都由 GPU 侧的 ABI 决定。看起来多余的
//! 东西（重复的经度端点、跨行的退化索引、只填一半的最后一行）都是 ABI 的一部分，整理掉
//! 会让上传的 buffer 与着色器的预期错位。
//!
//! 实现是 Studio 的逐位复刻，包括三张按位模式抄下的角度表。C++
//! 显式的 `fma` 在这里写成 `mul_add`；其余算式保持原有求值顺序（C++ 未关闭收缩，允许
//! 最低有效位级别的差异）。
//!
//! 行并行来自 host provider：网格生成逐行独立，并行与串行逐位相同。
//!
//! 标定用配方自己的 [`LensCalibration`]，而不是相机插件的类型：这里只需要几何参数，
//! 机型语义在相机插件里已经转换过一次，不该再依赖回去。

use core::cell::RefCell;
use std::fs::File;
use std::io::Read;

use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::parallel_for_each_row_mut;

use crate::eis_rotation::{EisMatrix4, three_axis_eis_rotation};

/// 出厂标定里参与网格几何的那一部分。
///
/// 相机插件解出的 `FactoryLensCalibration` 还带着遮挡轮廓、外参四元数等与网格无关的
/// 字段；组合层把需要的搬过来即可。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LensCalibration {
    /// 焦距 x。
    pub fx: f64,
    /// 焦距 y。
    pub fy: f64,
    /// 主点 x。
    pub cx: f64,
    /// 主点 y。
    pub cy: f64,
    /// 统一相机模型的 ξ。
    pub xi: f64,
    /// 径向畸变系数。
    pub radial: [f64; 10],
    /// 有效的径向系数个数。
    pub radial_count: u8,
    /// 切向畸变系数。
    pub tangential: [f64; 2],
    /// 有效的切向系数个数。
    pub tangential_count: u8,
    /// 偏航角（度）。
    pub yaw: f64,
    /// 俯仰角（度）。
    pub pitch: f64,
    /// 横滚角（度）。
    pub roll: f64,
    /// 标定所用的图像宽。
    ///
    /// 为 0 或 1 表示这份标定没有记录自己的分辨率，投影时退回源图尺寸——那等于"标定
    /// 就是在这个分辨率上做的"。网格构造用不到这两项，全景 remap 的坐标缩放要用。
    pub image_width: u16,
    /// 标定所用的图像高。语义同 [`LensCalibration::image_width`]。
    pub image_height: u16,
    /// 标定温度。
    pub calibration_temperature: i16,
    /// 温度补偿一阶标量系数。
    pub temperature_compensation_k: f64,
    /// 高阶温度补偿多项式系数（`DewarpParams.temp_compen_k_order`，按阶次升序）。
    pub temperature_compensation_k_order: [f32; 8],
    /// 有效的高阶温度补偿系数项数（`0` 表示退回使用标量 `temperature_compensation_k`）。
    pub temperature_compensation_k_order_count: u8,
    /// 是否启用相机-IMU 标定。
    ///
    /// EIS 的全局校准会用到：10.2.0 按这个布尔决定是否采用相机-IMU 四元数，10.1.0 则按
    /// 两颗镜头的标定温度是否 >=1 决定——同一个判断在两个机型上读的是**不同的字段**。
    pub camera_imu_calibration_enabled: bool,
    /// 相机-IMU 外参四元数。默认是恒等旋转，与 C++ `Quaternion{}` 一致。
    pub camera_imu_extrinsic: Quaternion,
}

/// 双镜头标定。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DualLensCalibration {
    /// 主镜头。
    pub master: LensCalibration,
    /// 从镜头。
    pub slave: LensCalibration,
}

/// `PanoRectPass`/`PanoSpherePass` 上传到 Metal 的单个 float4 顶点。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoMeshVertex {
    /// x。
    pub x: f32,
    /// y。
    pub y: f32,
    /// z。
    pub z: f32,
    /// w，默认 1。
    pub w: f32,
}

impl Default for PanoMeshVertex {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        }
    }
}

/// 产品 CPU mesh 与 Metal vertex buffer 共用的连续 float2 纹理坐标。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PanoMeshTexCoord {
    /// u。
    pub u: f32,
    /// v。
    pub v: f32,
}

/// 网格图元类型。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum PanoMeshPrimitive {
    /// 独立三角形。
    #[default]
    Triangles = 0,
    /// 三角形带。
    TriangleStrip = 1,
}

/// `initSphereWithCpuGrid`/`initRectWithCpuGrid` 的可移植内存镜像。
///
/// CPU sphere 会填充 `model_texcoords`，CPU rect 的该数组为空；`initRectWithCSV` 也复用
/// 此几何容器并填入自己的模型 UV。索引均为产品使用的 `u32`。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoCpuGrid {
    /// 网格宽（顶点数）。
    pub width: usize,
    /// 网格高（顶点数）。
    pub height: usize,
    /// 图元类型。
    pub primitive: PanoMeshPrimitive,
    /// float4 顶点。
    pub vertices: Vec<PanoMeshVertex>,
    /// 模型 UV。
    pub model_texcoords: Vec<PanoMeshTexCoord>,
    /// 索引。
    pub indices: Vec<u32>,
}

/// DJI Studio 的 `remap0.bin`/`remap1.bin` 单项 ABI。
///
/// 磁盘格式固定为两个小端 `u32`，单位是 0.01 个源图像像素；它不是 float2。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanoRemapEntry {
    /// x（0.01 像素）。
    pub x_centipixel: u32,
    /// y（0.01 像素）。
    pub y_centipixel: u32,
}

/// 已解码的 W×H 行主序静态映射。
///
/// 磁盘首行直接放在 `entries[0]`；产品在构建 rect 网格时才执行纵向翻转，解码阶段不能
/// 预先翻转。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanoRemap {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 行主序表项。
    pub entries: Vec<PanoRemapEntry>,
}

/// `PanoRectPass` 的静态 remap 构建结果。
///
/// `geometry` 保存 float4 顶点、可选的模型 UV 和 triangle-strip 索引；
/// `camera0_texcoords`/`camera1_texcoords` 分别对应传入的 remap0/remap1，名称不猜测上层
/// 当前交换过的 master/slave 语义。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoRemapRectGrid {
    /// 几何。
    pub geometry: PanoCpuGrid,
    /// remap0 的纹理坐标。
    pub camera0_texcoords: Vec<PanoMeshTexCoord>,
    /// remap1 的纹理坐标。
    pub camera1_texcoords: Vec<PanoMeshTexCoord>,
}

/// `PanoSpherePass` 的静态 CSV 构建结果。
///
/// 字段顺序对应产品的 vertices、texCoords00、texCoords01、texCoords02 与 indices 五份
/// CPU 数组。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PanoRemapSphereGrid {
    /// 几何。
    pub geometry: PanoCpuGrid,
    /// remap0 的纹理坐标。
    pub camera0_texcoords: Vec<PanoMeshTexCoord>,
    /// remap1 的纹理坐标。
    pub camera1_texcoords: Vec<PanoMeshTexCoord>,
}

/// `initRectWithCSV` 从 `PanoContext` 读取的三个额外字段。
///
/// remap 自身的宽高对应 `PanoContext+0x64/+0x68`；`source_width`/`source_height` 对应
/// `+0x6c/+0x70`，`sample_step` 对应 `+0x88`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoRectCsvOptions {
    /// 源图宽。
    pub source_width: usize,
    /// 源图高。
    pub source_height: usize,
    /// 采样步长。
    pub sample_step: usize,
}

impl Default for PanoRectCsvOptions {
    fn default() -> Self {
        Self {
            source_width: 3840,
            source_height: 3840,
            sample_step: 1,
        }
    }
}

/// `PanoRectPass` fragment buffer 0 的 8 字节内存镜像。
///
/// build 26798 先写原始纹理高度，再按高度查询固定 padding 表；两个字段都按 Metal int
/// 传入。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PanoRectPaddingParams {
    /// 原始纹理高度。
    pub texture_height: i32,
    /// padding。
    pub padding: i32,
}

/// `CreateLegacyPanoContext` 最终写入的两个路径字符串。
///
/// 缺省值是资源目录内的相对文件名；非空 override 按调用方原值保留，也可以是绝对路径。
/// mask00 对应 context `+0x118`，正式消费者把它加载为 inward；mask01 对应
/// `+0x120`/outward。本结构只描述路径选择，不表示已经解码、缩放或上传纹理。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanoRectMaskFilenames {
    /// mask00（inward）。
    pub mask00_inward: String,
    /// mask01（outward）。
    pub mask01_outward: String,
}

/// `initSphereWithCSV`/`initSphereWithCSV2` 从 `PanoContext` 读取的字段。
///
/// `source_width`/`source_height`/`sample_step` 分别对应 `+0x6c/+0x70/+0x88`；
/// `context8c_nonzero` 对应 `+0x8c` 是否非零，非零时经度整体增加 π/2。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoSphereCsvOptions {
    /// 源图宽。
    pub source_width: usize,
    /// 源图高。
    pub source_height: usize,
    /// 采样步长。
    pub sample_step: usize,
    /// 球半径。
    pub radius: f32,
    /// `+0x8c` 是否非零。
    pub context8c_nonzero: bool,
}

impl Default for PanoSphereCsvOptions {
    fn default() -> Self {
        Self {
            source_width: 3840,
            source_height: 3840,
            sample_step: 1,
            radius: 1.0,
            context8c_nonzero: false,
        }
    }
}

/// `EisBase` 构造器保存的全局相机模型数值。
///
/// build 26798 的正式全景 CPU mesh 只观察到 5 与 8；其他值不能用普通 f-theta 路径
/// 猜测性代替。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum EisCameraLensType {
    /// 统一中心相机模型。
    UnifiedCentral5 = 5,
    /// f-theta 模型。
    #[default]
    FTheta8 = 8,
}

/// `computeMeshData` 按值接收的 Intrinsic 语义镜像。
///
/// `radial` 在 type 8 必须至少有五项，`tangential` 在两种模型中都必须至少有两项。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisCameraIntrinsic {
    /// 焦距 x。
    pub fx: f64,
    /// 焦距 y。
    pub fy: f64,
    /// 主点 x。
    pub cx: f64,
    /// 主点 y。
    pub cy: f64,
    /// 径向畸变。
    pub radial: Vec<f64>,
    /// 切向畸变。
    pub tangential: Vec<f64>,
    /// type 5 使用的 ξ；type 8 忽略。
    pub xi: f64,
    /// type 5 使用的 skew；type 8 忽略。
    pub skew: f64,
    /// 标定温度。
    pub calibration_temperature: f32,
    /// 标量温度补偿系数。
    pub temperature_compensation_k: f32,
    /// 至少两项时优先使用 `1 + dt*k[0] + dt^2*k[1]`。
    pub temperature_compensation_k1: Vec<f32>,
}

/// `computeMeshData` 直接按行读取的 `f64` 3×3 外参。
///
/// 它与 core math 的列主序矩阵不共享裸存储，避免调用方无意中转置产品矩阵。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EisExtrinsicMatrix3 {
    /// 行主序元素。
    pub row_major: [f64; 9],
}

impl Default for EisExtrinsicMatrix3 {
    fn default() -> Self {
        Self {
            row_major: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// 一颗相机生成 CPU 纹理坐标 buffer 所需的数据。
///
/// `rotation_indices` 为空时按产品静态路径全部取 0；`rotations` 为空时使用一张单位
/// 矩阵。`effective_sensor_temperature` 必须已经完成产品上层的缺失值回退/跨帧平滑。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisCpuCameraParameters {
    /// 内参。
    pub intrinsic: EisCameraIntrinsic,
    /// 外参。
    pub extrinsic: EisExtrinsicMatrix3,
    /// 每个网格点的旋转下标。
    pub rotation_indices: Vec<i32>,
    /// 旋转表。
    pub rotations: Vec<EisMatrix4>,
    /// 有效传感器温度。
    pub effective_sensor_temperature: f32,
}

/// 两颗相机的参数。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisDualCameraParameters {
    /// 主相机。
    pub master: EisCpuCameraParameters,
    /// 从相机。
    pub slave: EisCpuCameraParameters,
}

/// `EisGetCpuMeshForPanoCamera*` 公开 ABI 中 8 字节 `SensorTemperature` 的语义。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisSensorTemperature {
    /// 是否有效。
    pub valid: bool,
    /// 温度值。
    pub value: f32,
}

/// 跨帧温度滤波状态。
///
/// 产品构造器把上一温度初始化为各相机的标定温度；随后 master/slave 独立保存滤波值。
/// `DirectionLock` 最近帧号不属于该状态，由逐帧输入显式提供。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisCpuTemperatureState {
    /// 是否已初始化。
    pub initialized: bool,
    /// 主相机上一温度。
    pub previous_master: f32,
    /// 从相机上一温度。
    pub previous_slave: f32,
}

/// 逐帧温度输入。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisCpuTemperatureFrame {
    /// 帧号。
    pub frame_index: i32,
    /// `DirectionLock` 最近帧号。
    pub direction_lock_last_frame_index: i64,
    /// `EisBase+0xd99`：两颗 intrinsic 的 tempCompenEnable 逻辑与；为 false 时两颗相机
    /// 都回退到各自标定温度。
    pub both_temperature_compensation_enabled: bool,
    /// 主相机温度。
    pub master: EisSensorTemperature,
    /// 从相机温度。
    pub slave: EisSensorTemperature,
}

/// 两颗相机的有效温度。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisDualCameraEffectiveTemperature {
    /// 主相机。
    pub master: f32,
    /// 从相机。
    pub slave: f32,
}

/// CPU mesh 选项。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EisCpuMeshOptions {
    /// 网格宽。
    pub grid_width: usize,
    /// 网格高。
    pub grid_height: usize,
    /// 传感器宽。
    pub sensor_width: usize,
    /// 传感器高。
    pub sensor_height: usize,
    /// 相机模型。
    pub camera_lens_type: EisCameraLensType,
    /// `EisBase+0x704` 的 LensType。0 使用标准经纬射线；1/2/3 使用 build 26798 主程序
    /// `__TEXT,__const` 中已锁定的 121 项角度表。
    pub pano_lens_type: i32,
}

/// 角度表的采样数。
pub const EIS_LENS_THETA_SAMPLE_COUNT: usize = 121;

/// Studio 的四张 0x1e4 字节 float 表。
///
/// `common` 是 0..120 度输入轴；其余三张是 `LensType` 1/2/3 的输出轴。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EisLensThetaTables1145 {
    /// 输入轴。
    pub common: [f32; EIS_LENS_THETA_SAMPLE_COUNT],
    /// `LensType` 1 输出轴。
    pub lens_type1: [f32; EIS_LENS_THETA_SAMPLE_COUNT],
    /// `LensType` 2 输出轴。
    pub lens_type2: [f32; EIS_LENS_THETA_SAMPLE_COUNT],
    /// `LensType` 3 输出轴。
    pub lens_type3: [f32; EIS_LENS_THETA_SAMPLE_COUNT],
}

/// 两颗相机的全景射线。
///
/// LensType=0 时 master/slave 都是标准经纬射线；1/2/3 时复现 `EisBase::initPart0` 的
/// 两套 findThetaOut 变换，slave 使用 `atan2(r,-y)`，master 使用 `atan2(r,+y)`。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisDualCameraPanoRays {
    /// 主相机射线。
    pub master: Vec<PanoMeshVertex>,
    /// 从相机射线。
    pub slave: Vec<PanoMeshVertex>,
}

/// 两颗相机的 CPU mesh。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisDualCameraCpuMesh {
    /// 网格宽。
    pub width: usize,
    /// 网格高。
    pub height: usize,
    /// 主相机 UV。
    pub master: Vec<PanoMeshTexCoord>,
    /// 从相机 UV。
    pub slave: Vec<PanoMeshTexCoord>,
    /// 主相机写入的起始行。
    pub master_row_begin: usize,
    /// 主相机写入的结束行（不含）。
    pub master_row_end: usize,
    /// 从相机写入的起始行。
    pub slave_row_begin: usize,
    /// 从相机写入的结束行（不含）。
    pub slave_row_end: usize,
}

/// Pano rolling 索引选项。
///
/// Pano rolling 路径把上一轮 W×H projected UV 的 v 映射到切片旋转表。该路径与
/// `CameraModel::derollingMapHex` 的连续相位四元数 API 不同，不能混用。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EisPanoRollingIndexOptions {
    /// 源图高。
    pub source_height: usize,
    /// 切片偏移。
    pub slice_offset: i32,
    /// 切片数。
    pub slice_count: usize,
}

impl Default for EisPanoRollingIndexOptions {
    fn default() -> Self {
        Self {
            source_height: 1920,
            slice_offset: 240,
            slice_count: 2400,
        }
    }
}

/// `EisBase::DeRollingLevel` 的实际分派结果。
///
/// DJI Studio 1.1.45 只把请求值 1 与 2 作为独立分支；请求值 0、3 及其他未知值都会进入
/// 三轮分支。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum EisPanoRollingLevel {
    /// 一轮迭代。
    OneIteration = 1,
    /// 静态缓存。
    StaticCache = 2,
    /// 三轮迭代。
    ThreeIterations = 3,
}

/// 两颗相机各自的 level-2 缓存。
///
/// 产品没有 frame、温度、请求 level 或元数据 cache key，也没有运行期失效逻辑；缓存只受
/// `EisBase` 实例生命周期约束。状态因而必须跟随同一条视频/EIS 实例复用，seek 不应自动
/// 清空；重建 `EisBase` 的等价时机才调用 reset。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisPanoRollingCpuMeshState {
    /// 主相机是否已缓存。
    pub master_static_cached: bool,
    /// 从相机是否已缓存。
    pub slave_static_cached: bool,
    /// 缓存的静态 mesh。
    pub level2_static_mesh: EisDualCameraCpuMesh,
}

// 以下常量与三张角度表来自 build 26798。

const PI_FLOAT: f32 = core::f32::consts::PI;
const NEGATIVE_HALF_PI_FLOAT: f32 = -core::f32::consts::FRAC_PI_2;
const PI: f64 = core::f64::consts::PI;
/// build 26798 的常量池不是最近的 double 0.2，而是低两个 ULP 的该位模式
/// （`0x1.9999999999998p-3`）。
const PREVIOUS_TEMPERATURE_WEIGHT: f64 = f64::from_bits(0x3fc9_9999_9999_9998);
const REMAP_REFERENCE_DIMENSION: f64 = 3840.0;
const REMAP_CENTIPIXEL_SCALE: f64 = 100.0;
const I32_MAX: usize = i32::MAX as usize;

// 以下三张表直接按小端 binary32 位模式抄自 build 26798 arm64 `__TEXT,__const`；用位模式
// 而不是十进制字面量，避免编译器重新舍入。
// LensType 1：arm64 切片偏移 0x344d418，SHA-256
// 9fad21f1bd68f232fe3c5daadfa49d90e17230273d35469136bdfa21e61a636d。
#[rustfmt::skip]
const LENS_TYPE1_BITS: [u32; EIS_LENS_THETA_SAMPLE_COUNT] = [
    0x0000_0000, 0x3f83_12fa, 0x4003_11ef, 0x4044_984f, 0x4083_0dcc, 0x40a3_cd69, 0x40c4_8a83,
    0x40e5_44a9, 0x4102_fdb7, 0x4113_5737, 0x4123_aea7, 0x4134_03dd, 0x4144_56b5, 0x4154_a70e,
    0x4164_f4ce, 0x4175_3fdf, 0x4182_c418, 0x418a_e6da, 0x4193_0832, 0x419b_281f, 0x41a3_46a1,
    0x41ab_63ba, 0x41b3_7f70, 0x41bb_99c9, 0x41c3_b2cb, 0x41cb_ca80, 0x41d3_e0f3, 0x41db_f62f,
    0x41e4_0a40, 0x41ec_1d34, 0x41f4_2f19, 0x41fc_3ffc, 0x4202_27f6, 0x4206_2f7e, 0x420a_369b,
    0x420e_3d56, 0x4212_43b8, 0x4216_49c7, 0x421a_4f8c, 0x421e_550f, 0x4222_5a58, 0x4226_5f6e,
    0x422a_645a, 0x422e_6923, 0x4232_6dd1, 0x4236_726b, 0x423a_76fa, 0x423e_7b85, 0x4242_8014,
    0x4246_84af, 0x424a_895d, 0x424e_8e22, 0x4252_9326, 0x4256_99a7, 0x425a_9d57, 0x425e_a2fe,
    0x4262_a8bb, 0x4266_aed1, 0x426a_b537, 0x426e_bbfa, 0x4272_c322, 0x4276_cab9, 0x427a_d2c7,
    0x427e_db55, 0x4281_7237, 0x4283_770d, 0x4285_7c32, 0x4287_81ab, 0x4289_877d, 0x428b_8dad,
    0x428d_9441, 0x428f_9b3f, 0x4291_a2ab, 0x4293_aa8c, 0x4295_b2e7, 0x4297_bbc3, 0x4299_c526,
    0x429b_cf16, 0x429d_d999, 0x429f_e4b6, 0x42a1_f074, 0x42a3_fcda, 0x42a6_09ee, 0x42a8_17b8,
    0x42aa_263f, 0x42ac_358b, 0x42ae_45a3, 0x42b0_5691, 0x42b2_6859, 0x42b4_7b0b, 0x42b6_8e97,
    0x42b8_a35c, 0x42ba_b712, 0x42bc_cf39, 0x42be_e720, 0x42c0_ffe5, 0x42c3_19d6, 0x42c5_3553,
    0x42c7_501c, 0x42ca_0000, 0x42cc_0000, 0x42ce_0000, 0x42d0_0000, 0x42d2_0000, 0x42d4_0000,
    0x42d6_0000, 0x42d8_0000, 0x42da_0000, 0x42dc_0000, 0x42de_0000, 0x42e0_0000, 0x42e2_0000,
    0x42e4_0000, 0x42e6_0000, 0x42e8_0000, 0x42ea_0000, 0x42ec_0000, 0x42ee_0000, 0x42f0_0000,
    0x42f2_0000, 0x42f4_0000,
];

// LensType 2：arm64 切片偏移 0x344d5fc，SHA-256
// c3ba159233ca24f34603467716f6a8d67c712aebd2e30000518c883bd5239dc8。
#[rustfmt::skip]
const LENS_TYPE2_BITS: [u32; EIS_LENS_THETA_SAMPLE_COUNT] = [
    0x0000_0000, 0x3f9c_ca4b, 0x401c_abdd, 0x406a_b670, 0x409c_344b, 0x40c2_d3fe, 0x40e9_2e68,
    0x4107_9c82, 0x411a_756a, 0x412d_1e31, 0x413f_93dd, 0x4151_d431, 0x4163_dd98, 0x4175_af1b,
    0x4183_a427, 0x418c_549c, 0x4194_e923, 0x419d_621d, 0x41a5_c00c, 0x41ae_038c, 0x41b6_2d4e,
    0x41be_3e11, 0x41c6_369f, 0x41ce_17c8, 0x41d5_e25f, 0x41dd_9738, 0x41e5_3724, 0x41ec_c2f3,
    0x41f4_3b6d, 0x41fb_a157, 0x4201_7ab8, 0x4205_1c37, 0x4208_b581, 0x420c_46ea, 0x420f_d0c4,
    0x4213_535a, 0x4216_cef7, 0x421a_43e1, 0x421d_b259, 0x4221_1a9f, 0x4224_7cef, 0x4227_d980,
    0x422b_308a, 0x422e_823e, 0x4231_cecd, 0x4235_1663, 0x4238_592c, 0x423b_9751, 0x423e_d0f6,
    0x4242_0641, 0x4245_3753, 0x4248_644c, 0x424b_8d4b, 0x424e_b26b, 0x4251_d3c7, 0x4254_f178,
    0x4258_0b96, 0x425b_2236, 0x425e_356d, 0x4261_454e, 0x4264_51eb, 0x4267_5b54, 0x426a_6199,
    0x426d_64c8, 0x4270_64ed, 0x4273_6215, 0x4276_5c4b, 0x4279_5397, 0x427c_4803, 0x427f_3996,
    0x4281_142b, 0x4282_8a25, 0x4283_febb, 0x4285_71ef, 0x4286_e3c2, 0x4288_5435, 0x4289_c347,
    0x428b_30fa, 0x428c_9d4c, 0x428e_083c, 0x428f_71c8, 0x4290_d9ef, 0x4292_40ac, 0x4293_a5fe,
    0x4295_09df, 0x4296_6c4d, 0x4297_cd41, 0x4299_2cb7, 0x429a_8aa8, 0x429b_e70e, 0x429d_41e1,
    0x429e_9b1a, 0x429f_f2af, 0x42a1_4899, 0x42a2_9ccc, 0x42a3_ef40, 0x42a5_3fe7, 0x42a6_8eb8,
    0x42a7_dba5, 0x42a9_26a1, 0x42aa_6f9f, 0x42ab_b68f, 0x42ac_fb62, 0x42ae_3e09, 0x42af_7e71,
    0x42b0_bc8a, 0x42b1_f842, 0x42b3_3184, 0x42b4_683c, 0x42b5_9c57, 0x42b6_cdbe, 0x42b8_0000,
    0x42ba_0000, 0x42bc_0000, 0x42be_0000, 0x42c0_0000, 0x42c2_0000, 0x42c4_0000, 0x42c6_0000,
    0x42c8_0000, 0x42ca_0000,
];

// LensType 3：arm64 切片偏移 0x344d9c4，SHA-256
// e04f7ee9c24898b92bad21e1ffbf44a7acf2e3408e2d1532c5ffbeab34ddee99。
#[rustfmt::skip]
const LENS_TYPE3_BITS: [u32; EIS_LENS_THETA_SAMPLE_COUNT] = [
    0x0000_0000, 0x3f8c_5b79, 0x400c_546e, 0x4052_6d1a, 0x408c_3878, 0x40af_2cac, 0x40d2_0fff,
    0x40f4_df74, 0x410b_cc20, 0x411d_1be6, 0x412e_5de0, 0x413f_90fd, 0x4150_b44d, 0x4161_c6fe,
    0x4172_c85d, 0x4181_dbea, 0x418a_4a75, 0x4192_afa1, 0x419b_0b4b, 0x41a3_5d5b, 0x41ab_a5c5,
    0x41b3_e487, 0x41bc_19a8, 0x41c4_4534, 0x41cc_6741, 0x41d4_7fe8, 0x41dc_8f4b, 0x41e4_958c,
    0x41ec_92d4, 0x41f4_874c, 0x41fc_7323, 0x4202_2b44, 0x4206_18d5, 0x420a_025d, 0x420d_e7f7,
    0x4211_c9ba, 0x4215_a7c2, 0x4219_8226, 0x421d_5901, 0x4221_2c6c, 0x4224_fc7f, 0x4228_c953,
    0x422c_9301, 0x4230_59a1, 0x4234_1d4a, 0x4237_de13, 0x423b_9c14, 0x423f_5763, 0x4243_1017,
    0x4246_c644, 0x424a_7a00, 0x424e_2b62, 0x4251_da7c, 0x4255_8764, 0x4259_322d, 0x425c_daec,
    0x4260_81b4, 0x4264_2697, 0x4267_c9aa, 0x426b_6afd, 0x426f_0aa5, 0x4272_a8b1, 0x4276_4535,
    0x4279_e042, 0x427d_79e7, 0x4280_891c, 0x4282_54a1, 0x4284_1f8b, 0x4285_e9e2, 0x4287_b3ae,
    0x4289_7cf6, 0x428b_45c1, 0x428d_0e15, 0x428e_d5fb, 0x4290_9d77, 0x4292_6490, 0x4294_2b4b,
    0x4295_f1af, 0x4297_b7c0, 0x4299_7d82, 0x429b_42fa, 0x429d_082b, 0x429e_cd19, 0x42a0_91c7,
    0x42a2_5636, 0x42a4_1a69, 0x42a5_de60, 0x42a7_a21d, 0x42a9_659f, 0x42ab_28e6, 0x42ac_ebef,
    0x42ae_aeba, 0x42b0_7143, 0x42b2_3388, 0x42b3_f583, 0x42b5_b730, 0x42b7_7889, 0x42b9_3988,
    0x42ba_fa26, 0x42bc_ba5a, 0x42be_7b25, 0x42c0_0000, 0x42c2_0000, 0x42c4_0000, 0x42c6_0000,
    0x42c8_0000, 0x42ca_0000, 0x42cc_0000, 0x42ce_0000, 0x42d0_0000, 0x42d2_0000, 0x42d4_0000,
    0x42d6_0000, 0x42d8_0000, 0x42da_0000, 0x42dc_0000, 0x42de_0000, 0x42e0_0000, 0x42e2_0000,
    0x42e4_0000, 0x42e6_0000,
];

const fn floats_from_bits(
    bits: &[u32; EIS_LENS_THETA_SAMPLE_COUNT],
) -> [f32; EIS_LENS_THETA_SAMPLE_COUNT] {
    let mut values = [0.0; EIS_LENS_THETA_SAMPLE_COUNT];
    let mut index = 0;
    while index < EIS_LENS_THETA_SAMPLE_COUNT {
        values[index] = f32::from_bits(bits[index]);
        index += 1;
    }
    values
}

const fn common_theta_axis() -> [f32; EIS_LENS_THETA_SAMPLE_COUNT] {
    // common 位于 arm64 切片偏移 0x344d7e0，SHA-256 为
    // bd6027cadbd48769ed300eeb688835f75fa48e813cda22a36a790e699b0d5a05。
    // 0..120 均可由整数无损表示为 binary32，逐项生成与原始 484 字节一致。
    let mut values = [0.0; EIS_LENS_THETA_SAMPLE_COUNT];
    let mut index = 0;
    while index < EIS_LENS_THETA_SAMPLE_COUNT {
        values[index] = index as f32;
        index += 1;
    }
    values
}

static LENS_THETA_TABLES_1145: EisLensThetaTables1145 = EisLensThetaTables1145 {
    common: common_theta_axis(),
    lens_type1: floats_from_bits(&LENS_TYPE1_BITS),
    lens_type2: floats_from_bits(&LENS_TYPE2_BITS),
    lens_type3: floats_from_bits(&LENS_TYPE3_BITS),
};

fn contracts_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn checked_remap_count(width: usize, height: usize, require_mesh: bool) -> Result<usize> {
    let minimum = if require_mesh { 2 } else { 1 };
    if width < minimum || height < minimum {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            if require_mesh {
                "DJI remap 网格宽高必须都不小于 2"
            } else {
                "DJI remap 文件宽高必须都不小于 1"
            },
        ));
    }
    if width > I32_MAX || height > I32_MAX || width > usize::MAX / height {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI remap 尺寸超出产品 32 位索引或发生乘法溢出",
        ));
    }
    let count = width * height;
    if count > usize::MAX / 8 {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI remap 字节数发生乘法溢出",
        ));
    }
    Ok(count)
}

fn validate_remap_pair(remap0: &PanoRemap, remap1: &PanoRemap) -> Result<usize> {
    let count = checked_remap_count(remap0.width, remap0.height, true)?;
    if remap1.width != remap0.width || remap1.height != remap0.height {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "两份 DJI remap 的宽高不一致",
        ));
    }
    if remap0.entries.len() != count || remap1.entries.len() != count {
        return Err(contracts_error(
            ErrorCode::InvalidFormat,
            "DJI remap 的项目数量与声明宽高不一致",
        ));
    }
    if count - 1 > u32::MAX as usize {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI remap 网格顶点索引超出 uint32_t",
        ));
    }
    Ok(count)
}

fn checked_rect_strip_index_count(width: usize, height: usize) -> Result<usize> {
    let strips = height - 1;
    let joins = strips - 1;
    let maximum = usize::MAX;
    if strips > maximum / 2 || joins > maximum / 2 {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI rect triangle-strip 索引数量溢出",
        ));
    }
    let strip_factor = 2 * strips;
    let join_count = 2 * joins;
    if width > (maximum - join_count) / strip_factor {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI rect triangle-strip 索引数量溢出",
        ));
    }
    Ok(width * strip_factor + join_count)
}

/// 逐行 triangle strip，相邻行之间插入两个退化索引。
fn fill_rect_strip_indices(width: usize, height: usize, indices: &mut Vec<u32>) {
    for row in 0..height - 1 {
        if row != 0 {
            indices.push(((row + 1) * width - 1) as u32);
            indices.push((row * width) as u32);
        }
        for column in 0..width {
            indices.push((row * width + column) as u32);
            indices.push(((row + 1) * width + column) as u32);
        }
    }
}

fn select_lens_theta_table(
    tables: &EisLensThetaTables1145,
    pano_lens_type: i32,
) -> Option<&[f32; EIS_LENS_THETA_SAMPLE_COUNT]> {
    match pano_lens_type {
        1 => Some(&tables.lens_type1),
        2 => Some(&tables.lens_type2),
        3 => Some(&tables.lens_type3),
        _ => None,
    }
}

fn find_theta_out(
    theta: f32,
    common: &[f32; EIS_LENS_THETA_SAMPLE_COUNT],
    mapped: &[f32; EIS_LENS_THETA_SAMPLE_COUNT],
) -> f32 {
    // 产品逐项把 common 的 float 先 fcvtzs 再 scvtf 后比较。锁定表恰为 0..120 的整数，
    // 显式转换仍保留这两次 AArch64 转换的语义。
    let mut found = 0;
    while found < common.len() {
        let truncated = (common[found] as i32) as f32;
        if theta <= truncated {
            break;
        }
        found += 1;
    }

    let last = common.len() - 1;
    let lower = (if found == 0 { 0 } else { found - 1 }).min(last);
    let mut upper = lower + 1;
    let mut interpolation = 0.0_f32;
    if upper <= last {
        let numerator = theta - common[lower];
        let denominator = common[upper] - common[lower];
        interpolation = numerator / denominator;
    } else {
        upper = last;
    }

    // findThetaOut 并非普通的全 double lerp：右端权重先在 float 中相乘，左端和 (1-t)
    // 才提升为 double 并执行一条 fmadd，最后再收窄为 float。
    let left = f64::from(mapped[lower]);
    let one_minus = 1.0 - f64::from(interpolation);
    let right_weighted = interpolation * mapped[upper];
    left.mul_add(one_minus, f64::from(right_weighted)) as f32
}

fn transform_lens_ray(
    ray: &PanoMeshVertex,
    common: &[f32; EIS_LENS_THETA_SAMPLE_COUNT],
    mapped: &[f32; EIS_LENS_THETA_SAMPLE_COUNT],
    master: bool,
) -> PanoMeshVertex {
    // initPart0 只用 x/z 形成径向量，随后针对两颗相机使用相反的 y 方向。
    let radial = ray.x.mul_add(ray.x, ray.z * ray.z).sqrt();
    let mut theta = radial.atan2(if master { ray.y } else { -ray.y });
    theta *= 180.0;
    let theta_degrees = (f64::from(theta) / PI) as f32;
    let theta_absolute = theta_degrees.abs();
    let mapped_theta = find_theta_out(theta_absolute, common, mapped);
    let signed_theta = (theta_degrees / theta_absolute) * mapped_theta;
    let theta_radians = (f64::from(signed_theta) / 180.0) * PI;
    let signed_radial = if master {
        f64::from(radial)
    } else {
        f64::from(-radial)
    };
    let transformed_y = (signed_radial / theta_radians.tan()) as f32;
    PanoMeshVertex {
        x: ray.x,
        y: transformed_y,
        z: ray.z,
        w: ray.w,
    }
}

fn checked_grid_count(width: usize, height: usize, label: &str) -> Result<usize> {
    if width < 2 || height < 2 {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的宽高必须都不小于 2"),
        ));
    }
    if width > I32_MAX || height > I32_MAX || width > usize::MAX / height {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            format!("{label} 的网格尺寸超出产品 32 位范围"),
        ));
    }
    Ok(width * height)
}

fn validate_intrinsic(
    intrinsic: &EisCameraIntrinsic,
    lens_type: EisCameraLensType,
    label: &str,
) -> Result<()> {
    // `!(fx > 0)`：NaN 也被拒绝。
    if intrinsic.fx.is_nan()
        || intrinsic.fx <= 0.0
        || intrinsic.fy.is_nan()
        || intrinsic.fy <= 0.0
        || !intrinsic.fx.is_finite()
        || !intrinsic.fy.is_finite()
        || !intrinsic.cx.is_finite()
        || !intrinsic.cy.is_finite()
        || !intrinsic.xi.is_finite()
        || !intrinsic.skew.is_finite()
        || !intrinsic.calibration_temperature.is_finite()
        || !intrinsic.temperature_compensation_k.is_finite()
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的 EIS intrinsic 含无效标量"),
        ));
    }
    if intrinsic.tangential.len() < 2 {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的 EIS intrinsic 至少需要两项切向系数"),
        ));
    }
    if lens_type == EisCameraLensType::FTheta8 && intrinsic.radial.len() < 5 {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的 type 8 intrinsic 至少需要五项径向系数"),
        ));
    }
    if intrinsic.radial.iter().any(|value| !value.is_finite()) {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的径向系数含非有限值"),
        ));
    }
    if intrinsic.tangential.iter().any(|value| !value.is_finite()) {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的切向系数含非有限值"),
        ));
    }
    if intrinsic
        .temperature_compensation_k1
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的温度补偿系数含非有限值"),
        ));
    }
    Ok(())
}

const IDENTITY_MATRIX4: EisMatrix4 = EisMatrix4 {
    values: [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ],
};

fn static_camera_parameters(camera: &EisCpuCameraParameters) -> EisCpuCameraParameters {
    // getCpuMeshForPanoCameraMaster/Slave 的静态入口不读取逐切片旋转；computeMeshData 在
    // 该路径使用单位矩阵与索引 0。
    EisCpuCameraParameters {
        intrinsic: camera.intrinsic.clone(),
        extrinsic: camera.extrinsic,
        rotation_indices: Vec::new(),
        rotations: Vec::new(),
        effective_sensor_temperature: camera.effective_sensor_temperature,
    }
}

fn validate_camera(
    camera: &EisCpuCameraParameters,
    lens_type: EisCameraLensType,
    count: usize,
    indices: &[i32],
    label: &str,
) -> Result<()> {
    validate_intrinsic(&camera.intrinsic, lens_type, label)?;
    if camera
        .extrinsic
        .row_major
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的 extrinsic 含非有限值"),
        ));
    }
    if !indices.is_empty() && indices.len() != count {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的 rotation index 数量与网格不一致"),
        ));
    }
    let rotation_count = if camera.rotations.is_empty() {
        1
    } else {
        camera.rotations.len()
    };
    if camera
        .rotations
        .iter()
        .any(|rotation| rotation.values.iter().any(|value| !value.is_finite()))
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            format!("{label} 的切片旋转矩阵含非有限值"),
        ));
    }
    if indices
        .iter()
        .any(|&index| index < 0 || index as usize >= rotation_count)
    {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            format!("{label} 的切片旋转索引越界"),
        ));
    }
    Ok(())
}

fn focal_temperature_scale(intrinsic: &EisCameraIntrinsic, sensor_temperature: f32) -> f64 {
    let delta_float = sensor_temperature - intrinsic.calibration_temperature;
    let delta = f64::from(delta_float);
    match intrinsic.temperature_compensation_k1.as_slice() {
        [] => delta.mul_add(f64::from(intrinsic.temperature_compensation_k), 1.0),
        [k0] => delta.mul_add(f64::from(*k0), 1.0),
        [k0, k1] => {
            let quadratic = delta * delta * f64::from(*k1);
            1.0 + delta.mul_add(f64::from(*k0), quadratic)
        }
        [k0, k1, rest @ ..] => {
            let quadratic = delta * delta * f64::from(*k1);
            let mut scale = 1.0 + delta.mul_add(f64::from(*k0), quadratic);
            let mut power = delta * delta;
            for &ki in rest {
                power *= delta;
                scale += power * f64::from(ki);
            }
            scale
        }
    }
}

fn apply_extrinsic(ray: &PanoMeshVertex, extrinsic: &EisExtrinsicMatrix3) -> PanoMeshVertex {
    let m = &extrinsic.row_major;
    let ray_x = f64::from(ray.x);
    let ray_y = f64::from(ray.y);
    let ray_z = f64::from(ray.z);
    let qx = m[2].mul_add(ray_z, m[0].mul_add(ray_x, m[1] * ray_y)) as f32;
    let qy = m[5].mul_add(ray_z, m[3].mul_add(ray_x, m[4] * ray_y)) as f32;
    let qz = m[8].mul_add(ray_z, m[6].mul_add(ray_x, m[7] * ray_y)) as f32;
    PanoMeshVertex {
        x: qx,
        y: qy,
        z: qz,
        w: 1.0,
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn apply_slice_rotation(point: &PanoMeshVertex, rotation: &EisMatrix4) -> PanoMeshVertex {
    let (qx, qy, qz) = (point.x, point.y, point.z);
    let r = &rotation.values;
    // computeMeshData 对列主序 float4x4 依次读取 0/1/2、4/5/6、8/9/10。
    PanoMeshVertex {
        x: r[2].mul_add(qz, r[0].mul_add(qx, r[1] * qy)),
        y: r[6].mul_add(qz, r[4].mul_add(qx, r[5] * qy)),
        z: r[10].mul_add(qz, r[8].mul_add(qx, r[9] * qy)),
        w: 1.0,
    }
}

/// 投影所需的逐相机常量。
struct Projection<'a> {
    intrinsic: &'a EisCameraIntrinsic,
    focal_scale: f64,
    sensor_width_minus_one: f64,
    sensor_height_minus_one: f64,
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn project_f_theta8(point: &PanoMeshVertex, projection: &Projection<'_>) -> PanoMeshTexCoord {
    let intrinsic = projection.intrinsic;
    let radial = point.x.mul_add(point.x, point.y * point.y).sqrt();
    let theta_float = radial.atan2(point.z);
    let theta = f64::from(theta_float);
    let theta2 = theta * theta;
    let theta3 = theta2 * theta;
    let theta5 = theta2 * theta3;
    let theta7 = theta2 * theta5;
    let theta9 = theta2 * theta7;
    let theta11 = theta2 * theta9;
    let mut rho = intrinsic.radial[0].mul_add(theta3, theta);
    rho = intrinsic.radial[1].mul_add(theta5, rho);
    rho = intrinsic.radial[2].mul_add(theta7, rho);
    rho = intrinsic.radial[3].mul_add(theta9, rho);
    rho = intrinsic.radial[4].mul_add(theta11, rho);

    let radial_double = f64::from(radial);
    let x = rho * f64::from(point.x) / radial_double;
    let y = rho * f64::from(point.y) / radial_double;
    let p0 = intrinsic.tangential[0];
    let p1 = intrinsic.tangential[1];
    // 产品先用一条 fmadd 形成 rho²+2x² / rho²+2y²；拆成乘法和加法会在非零切向畸变时
    // 产生一 ULP 差异。
    let rho2_plus_2x2 = rho.mul_add(rho, x * (x + x));
    let rho2_plus_2y2 = rho.mul_add(rho, y * (y + y));
    let xd = p1.mul_add(rho2_plus_2x2, (2.0 * p0 * x).mul_add(y, x));
    let yd = (2.0 * p1 * x).mul_add(y, p0.mul_add(rho2_plus_2y2, y));
    let u = (intrinsic.fx * projection.focal_scale).mul_add(xd, intrinsic.cx)
        / projection.sensor_width_minus_one;
    let v = (intrinsic.fy * projection.focal_scale).mul_add(yd, intrinsic.cy)
        / projection.sensor_height_minus_one;
    PanoMeshTexCoord {
        u: u as f32,
        v: v as f32,
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn compute_fr5(coefficients: &[f64], radius_squared: f32) -> f32 {
    match coefficients {
        [] => 1.0,
        [only] => only.mul_add(f64::from(radius_squared), 1.0) as f32,
        [first, second, rest @ ..] if coefficients.len() <= 9 => {
            let mut power = radius_squared * radius_squared;
            let mut result = second * f64::from(power);
            result = first.mul_add(f64::from(radius_squared), result);
            for coefficient in rest {
                power *= radius_squared;
                result = coefficient.mul_add(f64::from(power), result);
            }
            (result + 1.0) as f32
        }
        _ => {
            // 大于九项时产品落入逐项 float 收窄的通用循环。
            let mut result = 1.0_f32;
            let mut power = radius_squared;
            for coefficient in coefficients {
                result = coefficient.mul_add(f64::from(power), f64::from(result)) as f32;
                power *= radius_squared;
            }
            result
        }
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn project_unified_central5(
    point: &PanoMeshVertex,
    projection: &Projection<'_>,
) -> PanoMeshTexCoord {
    let intrinsic = projection.intrinsic;
    let denominator = intrinsic.xi + f64::from(point.z);
    // `!(denominator > 0)`：NaN 同样返回零坐标。
    if denominator.is_nan() || denominator <= 0.0 {
        return PanoMeshTexCoord::default();
    }
    let x = (f64::from(point.x) / denominator) as f32;
    let y = (f64::from(point.y) / denominator) as f32;
    let radius_squared = x.mul_add(x, y * y);
    let fr = compute_fr5(&intrinsic.radial, radius_squared);
    let x_double = f64::from(x);
    let y_double = f64::from(y);
    let r2 = f64::from(radius_squared);
    let p0 = intrinsic.tangential[0];
    let p1 = intrinsic.tangential[1];
    // build 26798 分别以 fmadd(x+x,x,r²) 和 fmadd(y+y,y,r²) 形成两项；保留该收窄顺序，
    // 不能代数化为 r²+2*x*x。
    let r2_plus_2x2 = (x_double + x_double).mul_add(x_double, r2);
    let r2_plus_2y2 = (y_double + y_double).mul_add(y_double, r2);
    let xd = p1.mul_add(
        r2_plus_2x2,
        (2.0 * p0 * x_double).mul_add(y_double, f64::from(fr * x)),
    ) as f32;
    let yd =
        (2.0 * p1 * x_double).mul_add(y_double, p0.mul_add(r2_plus_2y2, f64::from(fr * y))) as f32;

    // skew*yd 和最后的 +cx 在产品中分别舍入；把 cx 融入内层 fma 会改变 ULP。
    let u_distorted = (intrinsic.fx * projection.focal_scale)
        .mul_add(f64::from(xd), intrinsic.skew * f64::from(yd));
    let u_numerator = intrinsic.cx + u_distorted;
    let v_numerator = (intrinsic.fy * projection.focal_scale).mul_add(f64::from(yd), intrinsic.cy);
    PanoMeshTexCoord {
        u: (u_numerator / projection.sensor_width_minus_one) as f32,
        v: (v_numerator / projection.sensor_height_minus_one) as f32,
    }
}

/// 一颗相机的 `computeMeshData` 行写入。
///
/// `rays` 已经乘过外参：外参变换只依赖网格与标定，与逐切片旋转分开执行，保留原始
/// "double FMA → float → float FMA" 的顺序。
struct CameraFill<'a> {
    rays: &'a [PanoMeshVertex],
    width: usize,
    lens_type: EisCameraLensType,
    camera: &'a EisCpuCameraParameters,
    projection: Projection<'a>,
}

impl CameraFill<'_> {
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn project(&self, ray: &PanoMeshVertex, rotation: &EisMatrix4) -> PanoMeshTexCoord {
        let point = apply_slice_rotation(ray, rotation);
        match self.lens_type {
            EisCameraLensType::FTheta8 => project_f_theta8(&point, &self.projection),
            EisCameraLensType::UnifiedCentral5 => {
                project_unified_central5(&point, &self.projection)
            }
        }
    }

    fn fill_row(&self, row: usize, output: &mut [PanoMeshTexCoord], rolling: Option<RollingPass>) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the processor and OS support FMA. Dispatch once for the entire row.
            unsafe { self.fill_row_fma(row, output, rolling) };
            return;
        }
        self.project_row(row, output, rolling);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn fill_row_fma(
        &self,
        row: usize,
        output: &mut [PanoMeshTexCoord],
        rolling: Option<RollingPass>,
    ) {
        self.project_row(row, output, rolling);
    }

    // Keep the original fused operations inside both row kernels. Generic x86_64
    // otherwise calls libm for every multiply-add in each lens projection.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn project_row(
        &self,
        row: usize,
        output: &mut [PanoMeshTexCoord],
        rolling: Option<RollingPass>,
    ) {
        let start = row * self.width;
        let rays = &self.rays[start..start + self.width];
        if let Some(pass) = rolling {
            for (uv, ray) in output.iter_mut().zip(rays) {
                let mut slice = pass.slices.index(uv.v);
                for _ in 0..pass.iterations {
                    *uv = self.project(ray, &self.camera.rotations[slice as usize]);
                    let next = pass.slices.index(uv.v);
                    // A vertex depends only on its own preceding slice. Once that slice
                    // repeats, every remaining iteration yields the same UV bits.
                    if next == slice {
                        break;
                    }
                    slice = next;
                }
            }
        } else {
            for (column, (uv, ray)) in output.iter_mut().zip(rays).enumerate() {
                let slice = self
                    .camera
                    .rotation_indices
                    .get(start + column)
                    .copied()
                    .unwrap_or(0);
                let rotation = self
                    .camera
                    .rotations
                    .get(slice as usize)
                    .unwrap_or(&IDENTITY_MATRIX4);
                *uv = self.project(ray, rotation);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "逐项对应参考实现 fillCameraCoordinates 的参数"
)]
fn fill_camera_coordinates(
    rays: &[PanoMeshVertex],
    width: usize,
    begin_row: usize,
    end_row: usize,
    sensor_width_minus_one: f64,
    sensor_height_minus_one: f64,
    lens_type: EisCameraLensType,
    camera: &EisCpuCameraParameters,
    output: &mut [PanoMeshTexCoord],
    rolling: Option<RollingPass>,
) {
    let fill = CameraFill {
        rays,
        width,
        lens_type,
        camera,
        projection: Projection {
            intrinsic: &camera.intrinsic,
            focal_scale: focal_temperature_scale(
                &camera.intrinsic,
                camera.effective_sensor_temperature,
            ),
            sensor_width_minus_one,
            sensor_height_minus_one,
        },
    };
    let rows = end_row - begin_row;
    let region = &mut output[begin_row * width..end_row * width];
    if rows * width >= 4096 {
        parallel_for_each_row_mut(region, width, rows, |row, slice| {
            fill.fill_row(row + begin_row, slice, rolling);
        });
    } else {
        for (row, slice) in region.chunks_exact_mut(width).enumerate() {
            fill.fill_row(row + begin_row, slice, rolling);
        }
    }
}

/// 投影射线的线程局部缓存。
///
/// 射线只依赖网格与镜头映射，从不依赖逐帧的旋转或温度；rolling 的多轮迭代复用它们。
/// 外参结果按位作为键（区分有符号零），标定变化时失效。
struct RayCache {
    width: usize,
    height: usize,
    lens: i32,
    rays: EisDualCameraPanoRays,
    camera_rays: EisDualCameraPanoRays,
    master_extrinsic: [u64; 9],
    slave_extrinsic: [u64; 9],
    camera_rays_valid: bool,
}

thread_local! {
    static RAY_CACHE: RefCell<RayCache> = RefCell::new(RayCache {
        width: 0,
        height: 0,
        lens: -1,
        rays: EisDualCameraPanoRays::default(),
        camera_rays: EisDualCameraPanoRays::default(),
        master_extrinsic: [0; 9],
        slave_extrinsic: [0; 9],
        camera_rays_valid: false,
    });
}

fn extrinsic_key(extrinsic: &EisExtrinsicMatrix3) -> [u64; 9] {
    extrinsic.row_major.map(f64::to_bits)
}

fn apply_extrinsics(
    rays: &EisDualCameraPanoRays,
    master: &EisExtrinsicMatrix3,
    slave: &EisExtrinsicMatrix3,
) -> EisDualCameraPanoRays {
    EisDualCameraPanoRays {
        master: rays
            .master
            .iter()
            .map(|ray| apply_extrinsic(ray, master))
            .collect(),
        slave: rays
            .slave
            .iter()
            .map(|ray| apply_extrinsic(ray, slave))
            .collect(),
    }
}

/// 取得已乘外参的两眼射线并交给 `use_rays`。
fn with_camera_rays<R>(
    options: &EisCpuMeshOptions,
    master: &EisExtrinsicMatrix3,
    slave: &EisExtrinsicMatrix3,
    count: usize,
    use_rays: impl FnOnce(&EisDualCameraPanoRays) -> R,
) -> Result<R> {
    let build_uncached = || -> Result<EisDualCameraPanoRays> {
        let built = build_eis_dual_camera_pano_rays(
            options.grid_width,
            options.grid_height,
            options.pano_lens_type,
        )?;
        Ok(apply_extrinsics(&built, master, slave))
    };
    RAY_CACHE.with(|cell| {
        let Ok(mut cache) = cell.try_borrow_mut() else {
            return Ok(use_rays(&build_uncached()?));
        };
        let hit = cache.width == options.grid_width
            && cache.height == options.grid_height
            && cache.lens == options.pano_lens_type;
        if !hit {
            // 过大的网格不进缓存，也不挤掉缓存里已有的那一份。
            if count > 262_144 {
                return Ok(use_rays(&build_uncached()?));
            }
            cache.rays = build_eis_dual_camera_pano_rays(
                options.grid_width,
                options.grid_height,
                options.pano_lens_type,
            )?;
            cache.width = options.grid_width;
            cache.height = options.grid_height;
            cache.lens = options.pano_lens_type;
            cache.camera_rays_valid = false;
        }
        let master_key = extrinsic_key(master);
        let slave_key = extrinsic_key(slave);
        if !cache.camera_rays_valid
            || cache.master_extrinsic != master_key
            || cache.slave_extrinsic != slave_key
        {
            cache.camera_rays = apply_extrinsics(&cache.rays, master, slave);
            cache.master_extrinsic = master_key;
            cache.slave_extrinsic = slave_key;
            cache.camera_rays_valid = true;
        }
        Ok(use_rays(&cache.camera_rays))
    })
}

/// 复现 Studio 的 `paddingDict` 查询。
///
/// 正式表包含 1472/1920/2880/2976/3840/5632/5984，当前七项的值均为 0；未知高度在
/// Objective-C 中经 `nil.intValue` 同样得到 0。保留显式 API，避免把该 ABI 错写成由调用方
/// 任意指定的裁边量。
#[must_use]
pub fn build_pano_rect_padding_params(texture_height: i32) -> PanoRectPaddingParams {
    // commonSetup: 中的七个 NSNumber key 在 build 26798 都映射到 0；
    // objectForKeyedSubscript: 对未知 key 返回 nil，随后 intValue 仍为 0。
    PanoRectPaddingParams {
        texture_height,
        padding: 0,
    }
}

/// 复现 build 26798 的缺省 mask 文件名选择。
///
/// 两个非空 override 分别独立优先；空字符串按产品回退。未知产品与 10.1.0 同走 101
/// fisheye 缺省分支。C++ 的两个 override 默认为空串，这里由调用方显式传 `""`。
#[must_use]
pub fn resolve_pano_rect_mask_filenames1145(
    product_version: &str,
    mask00_override: &str,
    mask01_override: &str,
) -> PanoRectMaskFilenames {
    let (default_mask00, default_mask01) = match product_version {
        "53.0.0" => ("default-mask-slave.png", "default-mask-master.png"),
        "10.2.0" | "00.1.0" => ("102_mask_01.png", "102_mask_00.png"),
        _ => ("101_mask_fisheye_91_8_l.png", "101_mask_fisheye_91_8_r.png"),
    };
    PanoRectMaskFilenames {
        mask00_inward: if mask00_override.is_empty() {
            default_mask00.to_owned()
        } else {
            mask00_override.to_owned()
        },
        mask01_outward: if mask01_override.is_empty() {
            default_mask01.to_owned()
        } else {
            mask01_override.to_owned()
        },
    }
}

/// 按 DJI Studio 1.1.45 的固定小端 ABI 解码内存中的 remap。
///
/// 字节数必须精确等于 `width*height*8`；函数会在分配前检查 32 位尺寸与乘法溢出。
///
/// # Errors
///
/// 尺寸非法或溢出时返回 [`ErrorCode::InvalidArgument`] / [`ErrorCode::OutOfBounds`]；
/// 字节数不符时返回 [`ErrorCode::InvalidFormat`]。
pub fn decode_pano_remap_little_endian(
    bytes: &[u8],
    width: usize,
    height: usize,
) -> Result<PanoRemap> {
    let count = checked_remap_count(width, height, false)?;
    if bytes.len() != count * 8 {
        return Err(contracts_error(
            ErrorCode::InvalidFormat,
            "DJI remap 字节数必须精确等于 width*height*8",
        ));
    }
    let entries = bytes
        .chunks_exact(8)
        .map(|chunk| {
            let x = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            PanoRemapEntry {
                x_centipixel: x,
                y_centipixel: y,
            }
        })
        .collect();
    Ok(PanoRemap {
        width,
        height,
        entries,
    })
}

/// 按 DJI Studio 1.1.45 的固定小端 ABI 解码 remap 文件。
///
/// # Errors
///
/// 尺寸非法时同 [`decode_pano_remap_little_endian`]；无法打开或读取文件时返回
/// [`ErrorCode::IoError`]；文件大小不符时返回 [`ErrorCode::InvalidFormat`]。
pub fn load_pano_remap_little_endian(path: &str, width: usize, height: usize) -> Result<PanoRemap> {
    let count = checked_remap_count(width, height, false)?;
    let expected_bytes = count * 8;
    if expected_bytes as u64 > i64::MAX as u64 {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI remap 文件大小超出标准流可读取范围",
        ));
    }
    let mut file = File::open(path).map_err(|_| {
        contracts_error(
            ErrorCode::IoError,
            format!("无法打开 DJI remap 文件: {path}"),
        )
    })?;
    let length = file
        .metadata()
        .map(|metadata| metadata.len())
        .map_err(|_| {
            contracts_error(
                ErrorCode::IoError,
                format!("无法打开 DJI remap 文件: {path}"),
            )
        })?;
    if u64::try_from(expected_bytes).ok() != Some(length) {
        return Err(contracts_error(
            ErrorCode::InvalidFormat,
            format!("DJI remap 文件大小与声明宽高不一致: {path}"),
        ));
    }
    let mut bytes = vec![0_u8; expected_bytes];
    file.read_exact(&mut bytes).map_err(|_| {
        contracts_error(
            ErrorCode::IoError,
            format!("读取 DJI remap 文件失败: {path}"),
        )
    })?;
    decode_pano_remap_little_endian(&bytes, width, height)
}

fn remap_texcoord(entry: PanoRemapEntry, width_scale: f64, height_scale: f64) -> PanoMeshTexCoord {
    PanoMeshTexCoord {
        u: ((f64::from(entry.x_centipixel) / width_scale) / REMAP_CENTIPIXEL_SCALE) as f32,
        v: ((f64::from(entry.y_centipixel) / height_scale) / REMAP_CENTIPIXEL_SCALE) as f32,
    }
}

/// 复现 `initRectWithGridInt`。
///
/// 输入行按 `(H-1-y)*W+x` 读取，两分量均按 `raw/(3840*100)` 归一化。该路径的 rect 顶点 y
/// 从 -1 增长到 +1，不能复用 `initRectWithCpuGrid` 中 y 从 +1 降到 -1 的顶点数组。
///
/// # Errors
///
/// 两份 remap 尺寸非法、不一致或索引数量溢出时失败。
pub fn build_pano_rect_grid_int(
    remap0: &PanoRemap,
    remap1: &PanoRemap,
) -> Result<PanoRemapRectGrid> {
    validate_remap_pair(remap0, remap1)?;
    let index_count = checked_rect_strip_index_count(remap0.width, remap0.height)?;

    let width = remap0.width;
    let height = remap0.height;
    let count = width * height;
    let mut output = PanoRemapRectGrid {
        geometry: PanoCpuGrid {
            width,
            height,
            primitive: PanoMeshPrimitive::TriangleStrip,
            vertices: vec![PanoMeshVertex::default(); count],
            model_texcoords: Vec::new(),
            indices: Vec::with_capacity(index_count),
        },
        camera0_texcoords: vec![PanoMeshTexCoord::default(); count],
        camera1_texcoords: vec![PanoMeshTexCoord::default(); count],
    };

    let width_denominator = (width - 1) as f64;
    let height_denominator = (height - 1) as f64;
    for row in 0..height {
        let y = ((row as f64 / height_denominator - 0.5) * 2.0) as f32;
        let source_row = height - 1 - row;
        for column in 0..width {
            let output_index = row * width + column;
            let source_index = source_row * width + column;
            let x = ((column as f64 / width_denominator - 0.5) * 2.0) as f32;
            output.geometry.vertices[output_index] = PanoMeshVertex {
                x,
                y,
                z: 0.0,
                w: 1.0,
            };
            output.camera0_texcoords[output_index] = remap_texcoord(
                remap0.entries[source_index],
                REMAP_REFERENCE_DIMENSION,
                REMAP_REFERENCE_DIMENSION,
            );
            output.camera1_texcoords[output_index] = remap_texcoord(
                remap1.entries[source_index],
                REMAP_REFERENCE_DIMENSION,
                REMAP_REFERENCE_DIMENSION,
            );
        }
    }
    fill_rect_strip_indices(width, height, &mut output.geometry.indices);
    Ok(output)
}

/// 正整数的 `ceil(dimension / step)`。
///
/// 产品用 `ceil(double(dimension)/double(step))`；正整数输入下这个无溢出的整数等价式与
/// 其精确相等。
fn ceil_divide(dimension: usize, step: usize) -> usize {
    dimension / step + usize::from(dimension % step != 0)
}

/// 复现 `initRectWithCSV`。
///
/// 以 `sample_step` 对 W×H remap 下采样，输出尺寸为 `ceil(W/step)×ceil(H/step)`，并按
/// `100*(source_dimension-1)` 归一化 UV。`sample_step>1` 时两眼的纵向端点选择不同，函数
/// 保留产品的该差异。
///
/// # Errors
///
/// remap 或选项非法、下采样尺寸不足、数量溢出或下采样索引越界时失败。
pub fn build_pano_rect_csv_grid(
    remap0: &PanoRemap,
    remap1: &PanoRemap,
    options: &PanoRectCsvOptions,
) -> Result<PanoRemapRectGrid> {
    validate_remap_pair(remap0, remap1)?;
    if options.source_width < 2
        || options.source_height < 2
        || options.source_width > I32_MAX
        || options.source_height > I32_MAX
        || options.sample_step == 0
        || options.sample_step > I32_MAX
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "DJI CSV rect 的源图宽高必须在 [2, INT32_MAX]，步长必须为正",
        ));
    }

    let step = options.sample_step;
    let output_width = ceil_divide(remap0.width, step);
    let output_height = ceil_divide(remap0.height, step);
    let output_count = checked_remap_count(output_width, output_height, true)?;
    let index_count = checked_rect_strip_index_count(output_width, output_height)?;

    let mut output = PanoRemapRectGrid {
        geometry: PanoCpuGrid {
            width: output_width,
            height: output_height,
            primitive: PanoMeshPrimitive::TriangleStrip,
            vertices: vec![PanoMeshVertex::default(); output_count],
            model_texcoords: vec![PanoMeshTexCoord::default(); output_count],
            indices: Vec::with_capacity(index_count),
        },
        camera0_texcoords: vec![PanoMeshTexCoord::default(); output_count],
        camera1_texcoords: vec![PanoMeshTexCoord::default(); output_count],
    };

    let output_width_minus_one = (output_width - 1) as f64;
    let output_height_minus_one = (output_height - 1) as f64;
    let source_width_minus_one = (options.source_width - 1) as f64;
    let source_height_minus_one = (options.source_height - 1) as f64;
    for row in 0..output_height {
        let y = ((row as f64 / output_height_minus_one - 0.5) * 2.0) as f32;
        let source_row_0 = step * (output_height - 1 - row);
        let source_row_1 = remap0.height - 1 - row * step;
        for column in 0..output_width {
            let output_index = row * output_width + column;
            let source_column = column * step;
            let source_index_0 = source_row_0 * remap0.width + source_column;
            let source_index_1 = source_row_1 * remap0.width + source_column;
            let (Some(&entry_0), Some(&entry_1)) = (
                remap0.entries.get(source_index_0),
                remap1.entries.get(source_index_1),
            ) else {
                return Err(contracts_error(
                    ErrorCode::OutOfBounds,
                    "DJI CSV rect 的下采样索引超出 remap",
                ));
            };

            let x = ((column as f64 / output_width_minus_one - 0.5) * 2.0) as f32;
            output.geometry.vertices[output_index] = PanoMeshVertex {
                x,
                y,
                z: 0.0,
                w: 1.0,
            };
            output.geometry.model_texcoords[output_index] = PanoMeshTexCoord {
                u: (column as f64 / output_width_minus_one) as f32,
                v: (1.0 - row as f64 / output_height_minus_one) as f32,
            };
            output.camera0_texcoords[output_index] =
                remap_texcoord(entry_0, source_width_minus_one, source_height_minus_one);
            output.camera1_texcoords[output_index] =
                remap_texcoord(entry_1, source_width_minus_one, source_height_minus_one);
        }
    }
    fill_rect_strip_indices(output_width, output_height, &mut output.geometry.indices);
    Ok(output)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SphereCsvVariant {
    Csv1,
    Csv2,
}

fn build_pano_sphere_csv_grid_impl(
    remap0: &PanoRemap,
    remap1: &PanoRemap,
    options: &PanoSphereCsvOptions,
    variant: SphereCsvVariant,
) -> Result<PanoRemapSphereGrid> {
    validate_remap_pair(remap0, remap1)?;
    if options.source_width < 2
        || options.source_height < 2
        || options.source_width > I32_MAX
        || options.source_height > I32_MAX
        || options.sample_step == 0
        || options.sample_step > I32_MAX
        || !options.radius.is_finite()
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "DJI CSV sphere 的源图宽高必须在 [2, INT32_MAX]，步长必须为正，半径必须有限",
        ));
    }

    // arm64 先以 double 做除法和 ceil，再转回 int32；正整数输入下，下式与其精确等价，
    // 同时不会在 dimension+step-1 处溢出。
    let step = options.sample_step;
    let columns = ceil_divide(remap0.width, step);
    let rows = ceil_divide(remap0.height, step);
    if columns < 2 || rows < 2 || columns >= I32_MAX || rows >= I32_MAX {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "DJI CSV sphere 下采样后的 C、R 必须都不小于 2 且可执行 32 位加一",
        ));
    }

    let vertex_width = columns + 1;
    // CSV2 的 madd w24,w8,w25,w8 也分配 (C+1)*(R+1)，但后面的行循环只写 R 行；calloc
    // 留下的整条零行是可观察 ABI。
    let vertex_height = rows + 1;
    let populated_height = if variant == SphereCsvVariant::Csv1 {
        rows + 1
    } else {
        rows
    };
    if vertex_width > I32_MAX || vertex_height > I32_MAX || vertex_width > I32_MAX / vertex_height {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI CSV sphere 顶点数量超出产品 int32 输出范围",
        ));
    }
    let vertex_count = vertex_width * vertex_height;

    let index_columns = if variant == SphereCsvVariant::Csv1 {
        columns + 1
    } else {
        columns - 1
    };
    let index_rows = rows - 1;
    if index_rows != 0 && index_columns > I32_MAX / index_rows {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI CSV sphere 索引格数量超出产品 int32 范围",
        ));
    }
    let index_cells = index_rows * index_columns;
    if index_cells > I32_MAX / 6 {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "DJI CSV sphere 索引数量超出产品 int32 输出范围",
        ));
    }
    let index_count = index_cells * 6;

    let blank_vertex = if variant == SphereCsvVariant::Csv2 {
        PanoMeshVertex {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        }
    } else {
        PanoMeshVertex::default()
    };
    let mut output = PanoRemapSphereGrid {
        geometry: PanoCpuGrid {
            width: vertex_width,
            height: vertex_height,
            primitive: PanoMeshPrimitive::Triangles,
            vertices: vec![blank_vertex; vertex_count],
            model_texcoords: vec![PanoMeshTexCoord::default(); vertex_count],
            indices: Vec::with_capacity(index_count),
        },
        camera0_texcoords: vec![PanoMeshTexCoord::default(); vertex_count],
        camera1_texcoords: vec![PanoMeshTexCoord::default(); vertex_count],
    };

    let radius = f64::from(options.radius);
    let latitude_step = PI / (rows - 1) as f64;
    let longitude_denominator = if variant == SphereCsvVariant::Csv1 {
        columns
    } else {
        columns - 1
    } as f64;
    let longitude_step = (2.0 * PI) / longitude_denominator;
    let longitude_offset = if options.context8c_nonzero {
        PI * 0.5
    } else {
        0.0
    };
    let model_u_denominator = (columns - 1) as f64;
    let model_v_denominator = (rows - 1) as f64;
    let source_width_minus_one = (options.source_width - 1) as f64;
    let source_height_minus_one = (options.source_height - 1) as f64;

    for row in 0..populated_height {
        let latitude = latitude_step * row as f64;
        let latitude_sine = latitude.sin();
        let latitude_cosine = latitude.cos();
        let radial = latitude_sine * radius;
        let z = (latitude_cosine * radius) as f32;
        let model_v = (1.0 - row as f64 / model_v_denominator) as f32;

        for column in 0..vertex_width {
            let longitude = longitude_step * column as f64 + longitude_offset;
            let longitude_sine = longitude.sin();
            let longitude_cosine = longitude.cos();
            let output_index = row * vertex_width + column;
            output.geometry.vertices[output_index] = PanoMeshVertex {
                x: (radial * longitude_cosine) as f32,
                y: (radial * longitude_sine) as f32,
                z,
                w: 1.0,
            };
            // 两个导出都按 C-1 归一化模型 u；CSV1 的经度分母却是 C，CSV2 的顶点列数又是
            // C+1。这里故意不把它们"修正"为常规 UV。
            output.geometry.model_texcoords[output_index] = PanoMeshTexCoord {
                u: (column as f64 / model_u_denominator) as f32,
                v: model_v,
            };

            let mut source_index_0 = 0;
            let mut source_index_1 = 0;
            if row < rows {
                let wrapped_column = column % columns;
                let source_column = wrapped_column * step;
                let source_row_0 = step * (rows - 1 - row);
                let source_row_1 = remap0.height - 1 - row * step;
                source_index_0 = source_row_0 * remap0.width + source_column;
                source_index_1 = source_row_1 * remap0.width + source_column;
            }
            let (Some(&entry_0), Some(&entry_1)) = (
                remap0.entries.get(source_index_0),
                remap1.entries.get(source_index_1),
            ) else {
                return Err(contracts_error(
                    ErrorCode::OutOfBounds,
                    "DJI CSV sphere 的下采样索引超出 remap",
                ));
            };
            output.camera0_texcoords[output_index] =
                remap_texcoord(entry_0, source_width_minus_one, source_height_minus_one);
            output.camera1_texcoords[output_index] =
                remap_texcoord(entry_1, source_width_minus_one, source_height_minus_one);
        }
    }

    let indices = &mut output.geometry.indices;
    if variant == SphereCsvVariant::Csv1 {
        // 产品每行写 C+1 个"格"，最后一个会跨到下一行；最后一行额外顶点正是为了让末行
        // 的该跨行索引仍落在已分配范围内。
        for row in 0..rows - 1 {
            for column in 0..=columns {
                let top = (row * (columns + 1) + column) as u32;
                let bottom = ((row + 1) * (columns + 1) + column) as u32;
                indices.extend_from_slice(&[top, bottom, bottom + 1, top, bottom + 1, top + 1]);
            }
        }
    } else {
        // CSV2 明明分配 C+1 列和 R+1 行、只填 R 行，却以 C 为索引行跨度；第二组三角形的
        // 两个端点各重复一次。该退化序列直接来自 0x101efc124..0x101efc180。
        for row in 0..rows - 1 {
            for column in 1..columns {
                let top = (row * columns + column - 1) as u32;
                let bottom = ((row + 1) * columns + column - 1) as u32;
                let top_right = top + 1;
                let bottom_right = bottom + 1;
                indices.extend_from_slice(&[
                    top,
                    bottom,
                    top_right,
                    top_right,
                    bottom_right,
                    bottom_right,
                ]);
            }
        }
    }
    Ok(output)
}

/// 复现 build 26798 当前由 rect.mesh 与 sphere.mesh 调用的 `initSphereWithCSV`。
///
/// 令 `C=ceil(W/sampleStep)`、`R=ceil(H/sampleStep)`：产品会生成 `(C+1)*(R+1)` 个顶点，
/// 并保留最后一行及跨行索引等异常布局；这些看似多余的数据是 ABI 的一部分，不能整理成
/// 普通球面网格。
///
/// # Errors
///
/// remap 或选项非法、数量溢出或下采样索引越界时失败。
pub fn build_pano_sphere_csv_grid(
    remap0: &PanoRemap,
    remap1: &PanoRemap,
    options: &PanoSphereCsvOptions,
) -> Result<PanoRemapSphereGrid> {
    build_pano_sphere_csv_grid_impl(remap0, remap1, options, SphereCsvVariant::Csv1)
}

/// 复现同一二进制内无直接调用交叉引用的 `initSphereWithCSV2` 遗留导出。
///
/// 它同样分配 `(C+1)*(R+1)` 个顶点，却只填前 R 行，并以 C 为索引行跨度、保留重复退化
/// 索引；该函数只用于版本审计，不表示 build 26798 会选择 CSV2。
///
/// # Errors
///
/// 同 [`build_pano_sphere_csv_grid`]。
pub fn build_pano_sphere_csv2_grid(
    remap0: &PanoRemap,
    remap1: &PanoRemap,
    options: &PanoSphereCsvOptions,
) -> Result<PanoRemapSphereGrid> {
    build_pano_sphere_csv_grid_impl(remap0, remap1, options, SphereCsvVariant::Csv2)
}

/// 清空跨帧滤波，并按 `EisBase` 构造器行为写入两颗相机的标定温度。
pub fn reset_eis_cpu_temperature_state(
    state: &mut EisCpuTemperatureState,
    master: &EisCameraIntrinsic,
    slave: &EisCameraIntrinsic,
) {
    state.initialized = true;
    state.previous_master = master.calibration_temperature;
    state.previous_slave = slave.calibration_temperature;
}

fn select_effective_temperature(
    calibration_temperature: f32,
    previous_temperature: f32,
    input: EisSensorTemperature,
    frame: &EisCpuTemperatureFrame,
) -> f32 {
    // fcmp + b.mi 只拒绝有序的小于关系；NaN 因而会沿用外部输入。
    if !frame.both_temperature_compensation_enabled || !input.valid || input.value < -100.0 {
        return calibration_temperature;
    }
    let frame64 = i64::from(frame.frame_index);
    let direction_lock_near = frame.direction_lock_last_frame_index >= frame64 - 29
        && frame.direction_lock_last_frame_index <= frame64 + 29;
    if frame.frame_index == 0 || !direction_lock_near {
        return input.value;
    }
    f64::from(input.value).mul_add(
        0.8,
        f64::from(previous_temperature) * PREVIOUS_TEMPERATURE_WEIGHT,
    ) as f32
}

/// 复现公开 CPU mesh 方法进入 `computeMeshData` 前的温度选择。
///
/// 有效外部温度只拒绝 < -100；产品不会额外拒绝 NaN。非零帧且距离 `DirectionLock` 最近帧
/// 不超过 29 时执行 `fma(input,0.8,previous*0x1.9999999999998p-3)`，否则直接采用输入；这里
/// 的 previous 权重不是最近的 double 0.2。
pub fn update_eis_cpu_temperatures(
    state: &mut EisCpuTemperatureState,
    master_intrinsic: &EisCameraIntrinsic,
    slave_intrinsic: &EisCameraIntrinsic,
    frame: &EisCpuTemperatureFrame,
) -> EisDualCameraEffectiveTemperature {
    if !state.initialized {
        reset_eis_cpu_temperature_state(state, master_intrinsic, slave_intrinsic);
    }
    let output = EisDualCameraEffectiveTemperature {
        master: select_effective_temperature(
            master_intrinsic.calibration_temperature,
            state.previous_master,
            frame.master,
            frame,
        ),
        slave: select_effective_temperature(
            slave_intrinsic.calibration_temperature,
            state.previous_slave,
            frame.slave,
            frame,
        ),
    };
    state.previous_master = output.master;
    state.previous_slave = output.slave;
    output
}

/// 复现 `PanoSpherePass` 的 `initSphereWithCpuGrid`。
///
/// 网格包含经度重复端点，每个格子生成两个三角形；`scale` 在正式 EIS sphere 路径中为 1。
///
/// # Errors
///
/// 尺寸非法、`scale` 非有限或索引超出 `u32` 时失败。
pub fn build_pano_sphere_cpu_grid(width: usize, height: usize, scale: f32) -> Result<PanoCpuGrid> {
    let count = checked_grid_count(width, height, "sphere CPU mesh")?;
    if !scale.is_finite() {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "sphere CPU mesh 的 scale 不是有限值",
        ));
    }
    let cells = (width - 1) * (height - 1);
    if cells > usize::MAX / 6 || count - 1 > u32::MAX as usize {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "sphere CPU mesh 的索引数量超出产品 uint32 范围",
        ));
    }

    let mut output = PanoCpuGrid {
        width,
        height,
        primitive: PanoMeshPrimitive::Triangles,
        vertices: vec![PanoMeshVertex::default(); count],
        model_texcoords: vec![PanoMeshTexCoord::default(); count],
        indices: Vec::with_capacity(cells * 6),
    };

    let scale_double = f64::from(scale);
    // 产品先计算步长，再按行列索引相乘；与先做归一化除法再乘 π 并非逐位等价。
    let latitude_step = PI / (height - 1) as f64;
    let longitude_step = (2.0 * PI) / (width - 1) as f64;
    for row in 0..height {
        let latitude = latitude_step * row as f64;
        let latitude_sine = latitude.sin();
        let latitude_cosine = latitude.cos();
        for column in 0..width {
            let longitude = longitude_step * column as f64 + PI * 0.5;
            let index = row * width + column;
            output.vertices[index] = PanoMeshVertex {
                x: (-scale_double * latitude_sine * longitude.cos()) as f32,
                y: (scale_double * latitude_sine * longitude.sin()) as f32,
                z: (scale_double * latitude_cosine) as f32,
                w: 1.0,
            };
            output.model_texcoords[index] = PanoMeshTexCoord {
                u: (column as f64 / (width - 1) as f64) as f32,
                v: (1.0 - row as f64 / (height - 1) as f64) as f32,
            };
        }
    }

    for row in 0..height - 1 {
        for column in 0..width - 1 {
            let top_left = (row * width + column) as u32;
            let top_right = top_left + 1;
            let bottom_left = ((row + 1) * width + column) as u32;
            let bottom_right = bottom_left + 1;
            output.indices.extend_from_slice(&[
                top_left,
                bottom_left,
                top_right,
                top_right,
                bottom_left,
                bottom_right,
            ]);
        }
    }
    Ok(output)
}

/// 复现 `PanoRectPass` 的 `initRectWithCpuGrid`。
///
/// 顶点覆盖 [-1,1]×[1,-1]，索引采用逐行 triangle strip，并在相邻行之间插入两个退化
/// 索引。
///
/// # Errors
///
/// 尺寸非法或索引数量溢出时失败。
pub fn build_pano_rect_cpu_grid(width: usize, height: usize) -> Result<PanoCpuGrid> {
    let count = checked_grid_count(width, height, "rect CPU mesh")?;
    if count - 1 > u32::MAX as usize {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "rect CPU mesh 的索引超出产品 uint32 范围",
        ));
    }
    let strips = height - 1;
    if strips > (usize::MAX - 2 * (strips - 1)) / (2 * width) {
        return Err(contracts_error(
            ErrorCode::OutOfBounds,
            "rect CPU mesh 的 triangle-strip 索引数量溢出",
        ));
    }

    let mut output = PanoCpuGrid {
        width,
        height,
        primitive: PanoMeshPrimitive::TriangleStrip,
        vertices: vec![PanoMeshVertex::default(); count],
        model_texcoords: Vec::new(),
        indices: Vec::with_capacity(2 * width * strips + 2 * (strips - 1)),
    };

    for row in 0..height {
        let y = -2.0 * (row as f64 / (height - 1) as f64 - 0.5);
        for column in 0..width {
            let x = 2.0 * (column as f64 / (width - 1) as f64 - 0.5);
            output.vertices[row * width + column] = PanoMeshVertex {
                x: x as f32,
                y: y as f32,
                z: 0.0,
                w: 1.0,
            };
        }
    }
    fill_rect_strip_indices(width, height, &mut output.indices);
    Ok(output)
}

/// 把 DNG/OSV innate 标定转换为 `computeMeshData` 所需的公开结构。
///
/// 避免工具层重复猜测私有 ABI。radial/tangential 只复制 count 指定的前缀；extrinsic 使用
/// `three_axis_eis_rotation(pitch, yaw, roll)` 并显式转存为行主序。OQ101 标定没有二项式
/// k1 数组，因此保持 `temperature_compensation_k1` 为空，并使用标量
/// `temperature_compensation_k`；初始有效温度取 `calibration_temperature`。
///
/// # Errors
///
/// 畸变系数计数越界时返回 [`ErrorCode::InvalidFormat`]。
pub fn eis_cpu_camera_parameters(calibration: &LensCalibration) -> Result<EisCpuCameraParameters> {
    let (Some(radial), Some(tangential), Some(k_order)) = (
        calibration
            .radial
            .get(..usize::from(calibration.radial_count)),
        calibration
            .tangential
            .get(..usize::from(calibration.tangential_count)),
        calibration
            .temperature_compensation_k_order
            .get(..usize::from(calibration.temperature_compensation_k_order_count)),
    ) else {
        return Err(contracts_error(
            ErrorCode::InvalidFormat,
            "innate 相机标定的畸变或高阶温补系数计数越界",
        ));
    };
    // 对齐 DJI Studio `MetaHelper::fetchMetadata` (`mov w3, #0x9` / `mov w3, #0x2`)：
    // 无条件将 `Intrinsic.radial` 零扩展至 9 项 (`k1..k9`)、`tangential` 零扩展至 2 项 (`p1, p2`)，
    // 同时满足 `FTheta8` (至少 5 项) 与 `UnifiedCentral5` (`compute_fr5` `<= 9` 项快路径) 的精确求值顺序。
    let mut radial_vec = radial.to_vec();
    if radial_vec.len() < 9 {
        radial_vec.resize(9, 0.0);
    }
    let mut tangential_vec = tangential.to_vec();
    if tangential_vec.len() < 2 {
        tangential_vec.resize(2, 0.0);
    }
    let calibration_temperature = f32::from(calibration.calibration_temperature);

    // 原生构造器先除以 180 度，再乘它自己截断过的 π（0x1.921fb542fe938p+1）。
    let pi = f64::from_bits(0x4009_21fb_542f_e938);
    let extrinsic = three_axis_eis_rotation(
        (calibration.pitch / 180.0) * pi,
        (calibration.yaw / 180.0) * pi,
        (calibration.roll / 180.0) * pi,
    );
    Ok(EisCpuCameraParameters {
        intrinsic: EisCameraIntrinsic {
            fx: calibration.fx,
            fy: calibration.fy,
            cx: calibration.cx,
            cy: calibration.cy,
            radial: radial_vec,
            tangential: tangential_vec,
            xi: calibration.xi,
            skew: 0.0,
            calibration_temperature,
            temperature_compensation_k: calibration.temperature_compensation_k as f32,
            temperature_compensation_k1: k_order.to_vec(),
        },
        extrinsic: EisExtrinsicMatrix3 {
            row_major: extrinsic.values,
        },
        rotation_indices: Vec::new(),
        rotations: Vec::new(),
        effective_sensor_temperature: calibration_temperature,
    })
}

/// 按 `PanoramaCalibration` 的 master/slave 顺序转换两颗相机。
///
/// # Errors
///
/// 同 [`eis_cpu_camera_parameters`]。
pub fn eis_dual_camera_parameters(
    calibration: &DualLensCalibration,
) -> Result<EisDualCameraParameters> {
    let master = eis_cpu_camera_parameters(&calibration.master)?;
    let slave = eis_cpu_camera_parameters(&calibration.slave)?;
    Ok(EisDualCameraParameters { master, slave })
}

/// Studio 的四张角度表。
///
/// 返回值只读且在进程生命周期内稳定，便于调用方做版本指纹与数值审计。
#[must_use]
pub fn eis_lens_theta_tables1145() -> &'static EisLensThetaTables1145 {
    &LENS_THETA_TABLES_1145
}

/// 复现 `EisBase::initPart0` 在 LensType=0 时的 W×H 个 float4 射线。
///
/// 这里使用网格端点 `x/(W-1)`、`y/(H-1)`，不是输出像素中心。
///
/// # Errors
///
/// 尺寸非法时失败。
pub fn build_eis_standard_pano_rays(width: usize, height: usize) -> Result<Vec<PanoMeshVertex>> {
    let count = checked_grid_count(width, height, "EIS CPU ray mesh")?;
    let mut rays = vec![PanoMeshVertex::default(); count];
    let width_denominator = (width - 1) as f32;
    let height_denominator = (height - 1) as f32;
    let pi_promoted = f64::from(PI_FLOAT);
    for (row, ray_row) in rays.chunks_exact_mut(width).enumerate() {
        let vertical = row as f32 / height_denominator;
        let latitude = vertical.mul_add(PI_FLOAT, NEGATIVE_HALF_PI_FLOAT);
        let latitude_sine = latitude.sin();
        let latitude_cosine = latitude.cos();
        for (column, ray) in ray_row.iter_mut().enumerate() {
            let horizontal = column as f32 / width_denominator;
            let longitude_double = (f64::from(horizontal) * 2.0).mul_add(pi_promoted, -pi_promoted);
            let longitude = longitude_double as f32;
            let longitude_sine = longitude.sin();
            let longitude_cosine = longitude.cos();
            *ray = PanoMeshVertex {
                x: latitude_cosine * longitude_sine,
                y: latitude_sine,
                z: latitude_cosine * longitude_cosine,
                w: 1.0,
            };
        }
    }
    Ok(rays)
}

/// 两颗相机的全景射线。
///
/// LensType=0 时 master/slave 都是标准经纬射线；1/2/3 时复现 `EisBase::initPart0` 的两套
/// findThetaOut 变换。
///
/// # Errors
///
/// `LensType` 不在 0..=3 时返回 [`ErrorCode::Unsupported`]；尺寸非法时失败。
pub fn build_eis_dual_camera_pano_rays(
    width: usize,
    height: usize,
    pano_lens_type: i32,
) -> Result<EisDualCameraPanoRays> {
    // 必须先拒绝未知 LensType，再按 W×H 分配标准射线。否则一个非法枚举配合超大但仍在
    // 32 位范围内的尺寸会先触发巨额分配，而不是按产品版本边界快速返回 unsupported。
    if !(0..=3).contains(&pano_lens_type) {
        return Err(contracts_error(
            ErrorCode::Unsupported,
            "Pano LensType 只支持 DJI Studio 1.1.45 已锁定的 0/1/2/3",
        ));
    }
    let standard = build_eis_standard_pano_rays(width, height)?;
    if pano_lens_type == 0 {
        return Ok(EisDualCameraPanoRays {
            master: standard.clone(),
            slave: standard,
        });
    }

    let tables = eis_lens_theta_tables1145();
    // 上方已验证 1..3；保留防线，避免表选择器后续扩展时越界。
    let Some(mapped) = select_lens_theta_table(tables, pano_lens_type) else {
        return Err(contracts_error(
            ErrorCode::Unsupported,
            "Pano LensType 的版本锁定角度表不存在",
        ));
    };
    Ok(EisDualCameraPanoRays {
        master: standard
            .iter()
            .map(|ray| transform_lens_ray(ray, &tables.common, mapped, true))
            .collect(),
        slave: standard
            .iter()
            .map(|ray| transform_lens_ray(ray, &tables.common, mapped, false))
            .collect(),
    })
}

/// master 活动行的起点 `trunc(0.35H)` 与 slave 活动行的终点 `trunc(0.65H)`。
fn active_rows(grid_height: usize) -> (usize, usize) {
    (
        (grid_height as f64 * 0.35) as usize,
        (grid_height as f64 * 0.65) as usize,
    )
}

fn validate_mesh_cameras(
    options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    count: usize,
    indexed: bool,
) -> Result<()> {
    if options.sensor_width < 2
        || options.sensor_height < 2
        || options.sensor_width > I32_MAX
        || options.sensor_height > I32_MAX
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "EIS sensor 宽高必须在 [2, INT32_MAX] 内",
        ));
    }
    if !(0..=3).contains(&options.pano_lens_type) {
        return Err(contracts_error(
            ErrorCode::Unsupported,
            "Pano LensType 只支持 DJI Studio 1.1.45 已锁定的 0/1/2/3",
        ));
    }
    // C++ 还要拒绝 5、8 以外的 CamLensType；Rust 枚举只能取这两个值。
    for (camera, label) in [(master, "master"), (slave, "slave")] {
        let indices = if indexed {
            camera.rotation_indices.as_slice()
        } else {
            &[]
        };
        validate_camera(camera, options.camera_lens_type, count, indices, label)?;
    }
    Ok(())
}

fn fill_cpu_mesh(
    options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    output: &mut EisDualCameraCpuMesh,
    full_static_rows: bool,
    rolling: Option<RollingPass>,
) -> Result<()> {
    // 产品先用 scvtf 写入 float，再提升成 double 参与除法。直接从整数转 double 会在
    // sensor 尺寸超过 2^24 时绕过产品的 binary32 舍入。
    let sensor_width_minus_one = f64::from((options.sensor_width - 1) as f32);
    let sensor_height_minus_one = f64::from((options.sensor_height - 1) as f32);
    let master_begin = if full_static_rows {
        0
    } else {
        output.master_row_begin
    };
    let master_end = output.master_row_end;
    let slave_begin = output.slave_row_begin;
    let slave_end = if full_static_rows {
        options.grid_height
    } else {
        output.slave_row_end
    };
    with_camera_rays(
        options,
        &master.extrinsic,
        &slave.extrinsic,
        output.master.len(),
        |rays| {
            fill_camera_coordinates(
                &rays.master,
                options.grid_width,
                master_begin,
                master_end,
                sensor_width_minus_one,
                sensor_height_minus_one,
                options.camera_lens_type,
                master,
                &mut output.master,
                rolling,
            );
            fill_camera_coordinates(
                &rays.slave,
                options.grid_width,
                slave_begin,
                slave_end,
                sensor_width_minus_one,
                sensor_height_minus_one,
                options.camera_lens_type,
                slave,
                &mut output.slave,
                rolling,
            );
        },
    )
}

fn build_cpu_mesh(
    options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    full_static_rows: bool,
) -> Result<EisDualCameraCpuMesh> {
    let count = checked_grid_count(
        options.grid_width,
        options.grid_height,
        "EIS CPU texture mesh",
    )?;
    validate_mesh_cameras(options, master, slave, count, true)?;
    let (master_row_begin, slave_row_end) = active_rows(options.grid_height);
    let mut output = EisDualCameraCpuMesh {
        width: options.grid_width,
        height: options.grid_height,
        master: vec![PanoMeshTexCoord::default(); count],
        slave: vec![PanoMeshTexCoord::default(); count],
        master_row_begin,
        master_row_end: options.grid_height,
        slave_row_begin: 0,
        slave_row_end,
    };

    fill_cpu_mesh(options, master, slave, &mut output, full_static_rows, None)?;
    Ok(output)
}

/// 复现 `getCpuMeshForPanoCameraMaster/Slave` 的 `computeMeshData` 核心。
///
/// slave 写 `[0, trunc(0.65H))`，master 写 `[trunc(0.35H), H)`，其余坐标保持 (0,0)。输出
/// 已经按产品除以 `sensorWidth-1`/`sensorHeight-1`，可直接上传为 float2。两个整数分母会先
/// 按 scvtf 收窄到 float，再提升为 double 参与除法。
///
/// # Errors
///
/// 网格、sensor 尺寸、LensType 或相机参数非法时失败。
pub fn build_eis_dual_camera_cpu_mesh(
    options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
) -> Result<EisDualCameraCpuMesh> {
    build_cpu_mesh(options, master, slave, false)
}

/// 精确执行 `clamp(trunc(fmaf(v, float(sourceHeight-1), float(offset))), 0, sliceCount-1)`。
///
/// 输入必须是上一轮 `computeMeshData` 的完整 W×H float2；即使相机活动行只覆盖 65%，产品
/// 也为全部网格点生成索引。按 `AArch64` fcvtzs 语义，NaN 映射为 0，正负无穷经饱和与 clamp
/// 后映射为末项/0。
///
/// # Errors
///
/// 输入为空或选项超出 32 位范围时返回 [`ErrorCode::InvalidArgument`]。
pub fn build_eis_pano_rolling_rotation_indices(
    projected_uv: &[PanoMeshTexCoord],
    options: &EisPanoRollingIndexOptions,
) -> Result<Vec<i32>> {
    if projected_uv.is_empty() {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "Pano rolling 索引输入不能为空",
        ));
    }
    let slices = RollingSlices::new(options)?;
    Ok(projected_uv.iter().map(|uv| slices.index(uv.v)).collect())
}

#[derive(Clone, Copy)]
struct RollingSlices {
    scale: f32,
    offset: f32,
    last: i32,
}

impl RollingSlices {
    fn new(options: &EisPanoRollingIndexOptions) -> Result<Self> {
        if options.source_height == 0
            || options.slice_count == 0
            || options.source_height > I32_MAX
            || options.slice_count > I32_MAX
        {
            return Err(contracts_error(
                ErrorCode::InvalidArgument,
                "Pano rolling source height 与 slice count 必须在产品 32 位范围内",
            ));
        }
        Ok(Self {
            scale: (options.source_height - 1) as f32,
            offset: options.slice_offset as f32,
            last: (options.slice_count - 1) as i32,
        })
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn index(self, v: f32) -> i32 {
        let raw = v.mul_add(self.scale, self.offset);
        if raw >= self.last as f32 {
            self.last
        } else {
            // Rust float-to-int casts saturate and map NaN to zero, matching fcvtzs.
            (raw as i32).max(0)
        }
    }
}

#[derive(Clone, Copy)]
struct RollingPass {
    slices: RollingSlices,
    iterations: usize,
}

/// 从一次静态 `computeMeshData` 的结果开始，复现 Pano rolling 的 1 轮或 3 轮整数索引迭代。
///
/// master/slave 的 `rotations` 必须各有 `slice_count` 张矩阵；传入的 `rotation_indices`
/// 会被上一轮 UV 重建。该低级函数不保存 level-2 cache；需要完整分派时应调用
/// [`update_eis_pano_rolling_cpu_mesh`]，不能传 `iteration_count=0` 冒充 level 2。
///
/// # Errors
///
/// 静态 mesh 布局不符、迭代次数不是 1 或 3、旋转数量不等于 `slice_count`，或任一轮
/// 构建失败时返回错误。
pub fn refine_eis_pano_rolling_cpu_mesh(
    mesh_options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    static_mesh: &EisDualCameraCpuMesh,
    iteration_count: usize,
    index_options: &EisPanoRollingIndexOptions,
) -> Result<EisDualCameraCpuMesh> {
    let mut mesh = static_mesh.clone();
    refine_rolling_in_place(
        mesh_options,
        master,
        slave,
        &mut mesh,
        iteration_count,
        index_options,
    )?;
    Ok(mesh)
}

fn refine_rolling_in_place(
    mesh_options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    mesh: &mut EisDualCameraCpuMesh,
    iteration_count: usize,
    index_options: &EisPanoRollingIndexOptions,
) -> Result<()> {
    let count = checked_grid_count(
        mesh_options.grid_width,
        mesh_options.grid_height,
        "Pano rolling CPU mesh",
    )?;
    let (master_begin, slave_end) = active_rows(mesh_options.grid_height);
    if mesh.width != mesh_options.grid_width
        || mesh.height != mesh_options.grid_height
        || mesh.master.len() != count
        || mesh.slave.len() != count
        || mesh.master_row_begin != master_begin
        || mesh.master_row_end != mesh_options.grid_height
        || mesh.slave_row_begin != 0
        || mesh.slave_row_end != slave_end
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "Pano rolling static mesh 的尺寸或 master/slave 活动行不符合产品布局",
        ));
    }
    if iteration_count != 1 && iteration_count != 3 {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "Pano rolling 只接受产品有效的 1 轮或 3 轮迭代",
        ));
    }
    if master.rotations.len() != index_options.slice_count
        || slave.rotations.len() != index_options.slice_count
    {
        return Err(contracts_error(
            ErrorCode::InvalidArgument,
            "Pano rolling 两颗相机的切片旋转数量必须等于 sliceCount",
        ));
    }

    let slices = RollingSlices::new(index_options)?;
    validate_mesh_cameras(mesh_options, master, slave, count, false)?;
    fill_cpu_mesh(
        mesh_options,
        master,
        slave,
        mesh,
        false,
        Some(RollingPass {
            slices,
            iterations: iteration_count,
        }),
    )
}

/// 解析实际的 rolling level。
///
/// `VideoMode=4` 无条件强制 level 2；其他 `VideoMode` 下，请求 1/2 原样保留，其余请求值
/// 统一归一为 level 3。该 `VideoMode` 是 `EisBase+0x8b4`，不是 `VideoResource`。
#[must_use]
pub fn resolve_eis_pano_rolling_level(
    requested_level: i32,
    video_mode: i32,
) -> EisPanoRollingLevel {
    if video_mode == 4 || requested_level == 2 {
        return EisPanoRollingLevel::StaticCache;
    }
    if requested_level == 1 {
        return EisPanoRollingLevel::OneIteration;
    }
    EisPanoRollingLevel::ThreeIterations
}

/// 清空 master/slave 两份 level-2 静态缓存，等价于销毁并重建 `EisBase`。
pub fn reset_eis_pano_rolling_cpu_mesh_state(state: &mut EisPanoRollingCpuMeshState) {
    *state = EisPanoRollingCpuMeshState::default();
}

/// 复现正式 Pano rolling 入口的完整 level 分派。
///
/// - level 1：每帧从静态 mesh 开始执行一轮整数索引迭代；
/// - level 2：两颗相机分别在首次命中时捕获静态 mesh，之后只复制缓存；
/// - level 3：每帧从静态 mesh 开始执行三轮整数索引迭代。
///
/// level-2 cache 命中后会像产品一样忽略本次 master/slave 的旋转、温度和 intrinsic 等
/// 逐帧输入；它也不会因请求切到 level 1/3 而失效。mesh 几何与固定标定属于 `EisBase`
/// 实例配置，调用方若要更换它们必须先 reset state。
///
/// # Errors
///
/// 静态 mesh 构建或 rolling 迭代失败时返回错误。
pub fn update_eis_pano_rolling_cpu_mesh(
    state: &mut EisPanoRollingCpuMeshState,
    mesh_options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    requested_level: i32,
    video_mode: i32,
    index_options: &EisPanoRollingIndexOptions,
) -> Result<EisDualCameraCpuMesh> {
    frame_rolling_mesh(
        state,
        mesh_options,
        master,
        slave,
        resolve_eis_pano_rolling_level(requested_level, video_mode),
        index_options,
        None,
    )
}

/// A clip's calibration and grid are immutable. Only the two effective temperatures
/// can change the static starting mesh; each frame still applies its own rotations.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClipRollingSeed {
    previous: Option<([u32; 2], EisDualCameraCpuMesh)>,
}

pub(crate) fn frame_rolling_mesh(
    state: &mut EisPanoRollingCpuMeshState,
    mesh_options: &EisCpuMeshOptions,
    master: &EisCpuCameraParameters,
    slave: &EisCpuCameraParameters,
    effective_level: EisPanoRollingLevel,
    index_options: &EisPanoRollingIndexOptions,
    seed: Option<&mut ClipRollingSeed>,
) -> Result<EisDualCameraCpuMesh> {
    if effective_level == EisPanoRollingLevel::StaticCache
        && state.master_static_cached
        && state.slave_static_cached
    {
        // 产品在 cache 命中时只按固定 EisBase 网格字节数 memcpy；不会读取本帧 frame、
        // 温度、旋转或 level，也不会重新校验 intrinsic。
        return Ok(state.level2_static_mesh.clone());
    }

    let full_rows = effective_level != EisPanoRollingLevel::StaticCache;
    let build = || {
        build_cpu_mesh(
            mesh_options,
            &static_camera_parameters(master),
            &static_camera_parameters(slave),
            full_rows,
        )
    };
    let mut static_mesh = if let Some(seed) = seed.filter(|_| full_rows) {
        let temperatures =
            [master, slave].map(|camera| camera.effective_sensor_temperature.to_bits());
        if let Some((key, mesh)) = &seed.previous
            && *key == temperatures
        {
            mesh.clone()
        } else {
            let mesh = build()?;
            seed.previous = Some((temperatures, mesh.clone()));
            mesh
        }
    } else {
        build()?
    };

    if effective_level == EisPanoRollingLevel::StaticCache {
        // 主、从相机在产品中分别占用 +0x680/+0x678。正式 Pano caller 对同一帧依次请求两颗
        // 相机；这里一次构建成对结果，但仍独立保留两份捕获标志和缓冲，避免后续把一颗
        // 相机的缓存错误复用于另一颗。
        let cache = &mut state.level2_static_mesh;
        if !state.master_static_cached {
            cache.width = static_mesh.width;
            cache.height = static_mesh.height;
            cache.master_row_begin = static_mesh.master_row_begin;
            cache.master_row_end = static_mesh.master_row_end;
            cache.master.clone_from(&static_mesh.master);
            state.master_static_cached = true;
        }
        if !state.slave_static_cached {
            cache.width = static_mesh.width;
            cache.height = static_mesh.height;
            cache.slave_row_begin = static_mesh.slave_row_begin;
            cache.slave_row_end = static_mesh.slave_row_end;
            cache.slave.clone_from(&static_mesh.slave);
            state.slave_static_cached = true;
        }
        return Ok(state.level2_static_mesh.clone());
    }

    let iteration_count = if effective_level == EisPanoRollingLevel::OneIteration {
        1
    } else {
        3
    };
    refine_rolling_in_place(
        mesh_options,
        master,
        slave,
        &mut static_mesh,
        iteration_count,
        index_options,
    )?;
    Ok(static_mesh)
}

#[cfg(test)]
mod rolling_tests {
    use super::*;

    #[test]
    fn clip_seed_tracks_both_temperatures_and_uses_current_rotation() -> Result<()> {
        let options = EisCpuMeshOptions {
            grid_width: 9,
            grid_height: 7,
            sensor_width: 64,
            sensor_height: 64,
            camera_lens_type: EisCameraLensType::UnifiedCentral5,
            pano_lens_type: 0,
        };
        let slices = EisPanoRollingIndexOptions {
            source_height: 64,
            slice_offset: 0,
            slice_count: 1,
        };
        let mut master = EisCpuCameraParameters {
            intrinsic: EisCameraIntrinsic {
                fx: 10.0,
                fy: 12.0,
                cx: 32.0,
                cy: 32.0,
                xi: 1.5,
                tangential: vec![0.0; 2],
                temperature_compensation_k: 0.01,
                ..Default::default()
            },
            rotations: vec![IDENTITY_MATRIX4],
            ..Default::default()
        };
        let mut slave = master.clone();
        let mut state = EisPanoRollingCpuMeshState::default();
        let mut seed = ClipRollingSeed::default();
        for (i, (m, s)) in [(12.0, 8.0), (12.0, 8.0), (14.0, 8.0), (14.0, 6.0)]
            .into_iter()
            .enumerate()
        {
            master.effective_sensor_temperature = m;
            slave.effective_sensor_temperature = s;
            master.rotations[0].values[6] = 0.125 * i as f32;
            let expected = update_eis_pano_rolling_cpu_mesh(
                &mut state, &options, &master, &slave, 3, 0, &slices,
            )?;
            let actual = frame_rolling_mesh(
                &mut state,
                &options,
                &master,
                &slave,
                EisPanoRollingLevel::ThreeIterations,
                &slices,
                Some(&mut seed),
            )?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn per_vertex_refinement_matches_full_mesh_iterations() -> Result<()> {
        let slices = EisPanoRollingIndexOptions {
            source_height: 65,
            slice_offset: -4,
            slice_count: 64,
        };
        let camera = |sign: f32| {
            let rotations = (0..slices.slice_count)
                .map(|i| {
                    let (sin, cos) = (sign * (i as f32 - 31.0) * 0.024).sin_cos();
                    let mut matrix = IDENTITY_MATRIX4;
                    matrix.values[5] = cos;
                    matrix.values[6] = -sin;
                    matrix.values[9] = sin;
                    matrix.values[10] = cos;
                    matrix
                })
                .collect();
            EisCpuCameraParameters {
                intrinsic: EisCameraIntrinsic {
                    fx: 22.0,
                    fy: 29.0,
                    cx: 31.5,
                    cy: 32.0,
                    xi: 1.1,
                    radial: vec![0.001; 5],
                    tangential: vec![0.002, -0.001],
                    ..EisCameraIntrinsic::default()
                },
                rotations,
                ..EisCpuCameraParameters::default()
            }
        };
        let master = camera(1.0);
        let slave = camera(-1.0);
        for lens in [
            EisCameraLensType::FTheta8,
            EisCameraLensType::UnifiedCentral5,
        ] {
            let options = EisCpuMeshOptions {
                grid_width: 32,
                grid_height: 16,
                sensor_width: 64,
                sensor_height: 65,
                camera_lens_type: lens,
                pano_lens_type: 0,
            };
            let initial = build_cpu_mesh(
                &options,
                &static_camera_parameters(&master),
                &static_camera_parameters(&slave),
                true,
            )?;
            let mut reference = initial.clone();
            for iteration in 1..=3 {
                let mut left = master.clone();
                left.rotation_indices =
                    build_eis_pano_rolling_rotation_indices(&reference.master, &slices)?;
                let mut right = slave.clone();
                right.rotation_indices =
                    build_eis_pano_rolling_rotation_indices(&reference.slave, &slices)?;
                let next = build_eis_dual_camera_cpu_mesh(&options, &left, &right)?;
                let start = next.master_row_begin * next.width;
                let end = next.slave_row_end * next.width;
                reference.master[start..].copy_from_slice(&next.master[start..]);
                reference.slave[..end].copy_from_slice(&next.slave[..end]);
                if iteration != 2 {
                    let actual = refine_eis_pano_rolling_cpu_mesh(
                        &options, &master, &slave, &initial, iteration, &slices,
                    )?;
                    for (a, b) in actual
                        .master
                        .iter()
                        .chain(&actual.slave)
                        .zip(reference.master.iter().chain(&reference.slave))
                    {
                        assert_eq!(
                            [a.u.to_bits(), a.v.to_bits()],
                            [b.u.to_bits(), b.v.to_bits()]
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
