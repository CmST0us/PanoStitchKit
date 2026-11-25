// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI OQ 系列的相机 profile。
//!
//! 这是机型语义的**唯一**转换点。旧主链里有 24 处
//! `product_schema == "oq102" ? ... : ...`，散布在投影、rolling、遮罩与温度补偿
//! 各处；那正是架构文档禁止的"机型特例渗入算法"。这里把它们收敛成 profile 输出的
//! 数据：下游只看到 [`CameraRig`] 与一个明确的投影顺序，再也不需要问"这是不是
//! oq102"。
//!
//! 本模块只依赖契约层。它不解析容器、不读文件，也不引入旧 SDK 类型。

use pano_contracts::{
    CameraDescriptor, CameraIntrinsics, CameraOpticalFrame, CameraRig, CaptureDescriptor,
    ImuFrame as ImuCoordinateFrame, LensModel, ReadoutDirection, RigFrame, Transform,
};
use pano_core::math::{Quaternion, Vector3};
use pano_core::{CameraId, ClipId, Error, ErrorCode, MediaTime, Result, clocks, domain};

use crate::quaternion::normalized_dji_compatible;

/// 已知机型。字符串在这里解析一次，之后领域里不再出现机型名。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProductModel {
    /// 产品版本 10.1.0（DJI Osmo 360，`oq101` / `oqb101`）。
    Oq101,
    /// 产品版本 10.2.0（DJI Osmo 360 II，`oq102`）。
    Oq102,
    /// 产品版本 53.0.0（DJI Avata 360，`wab530`）。
    Wab530,
}

/// 机型的稳定名称。
#[must_use]
pub fn describe(model: ProductModel) -> &'static str {
    match model {
        ProductModel::Oq101 => "oq101",
        ProductModel::Oq102 => "oq102",
        ProductModel::Wab530 => "wab530",
    }
}

/// OSV 流 0：旧公共 API 里名为 slave 的槽位。
///
/// [`CameraId`] 按 **OSV 流序**固定分配，与机型无关。slave/master 在旧接口里只是
/// 槽位标签，不表达几何角色——用它们的先后顺序传参正是错位的来源。
pub const STREAM0: CameraId = CameraId::new(1);
/// OSV 流 1：旧公共 API 里名为 master 的槽位。
pub const STREAM1: CameraId = CameraId::new(2);

/// 建立 rig 所需的一路镜头事实。中立结构：不引用任何旧 SDK 类型。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LensCalibrationInput {
    /// 主点 x。
    pub principal_point_x: f64,
    /// 主点 y。
    pub principal_point_y: f64,
    /// x 方向焦距。
    pub focal_length_x: f64,
    /// y 方向焦距。
    pub focal_length_y: f64,
    /// 径向系数。
    pub radial: Vec<f64>,
    /// 切向系数。
    pub tangential: Vec<f64>,
    /// 统一模型的镜面参数。
    pub xi: f64,
    /// 传感器 skew。
    pub skew: f64,
    /// 图像宽。
    pub image_width: u32,
    /// 图像高。
    pub image_height: u32,
    /// 相机相对 rig 的外参。
    pub camera_extrinsic: Quaternion,
    /// 相机相对 IMU 的外参。
    pub camera_imu_extrinsic: Quaternion,
    /// 是否启用相机-IMU 标定。
    pub camera_imu_calibration_enabled: bool,
}

/// 建立 rig 的输入。
#[derive(Clone, Debug, PartialEq)]
pub struct RigInput {
    /// 机型 schema 名。
    pub product_schema: String,
    /// 产品名。
    pub product_name: String,
    /// OSV 流 0 的标定。解析器已按 Studio 的 `InnateMeta` 顺序给出；wire 上
    /// `PanoDewarpParams` 的字段 1、2 分别是 `native_refine_slave` 与
    /// `native_refine_master`，换序已在解析时完成。
    ///
    /// 已知限制：只取 `native_refine`，镜头保护镜与水下配置尚不能表达。
    pub stream0: LensCalibrationInput,
    /// OSV 流 1 的标定。
    pub stream1: LensCalibrationInput,
    /// 整帧读出耗时，单位由 `readout_timescale` 决定。
    pub readout_time: Option<u64>,
    /// 读出耗时的 timescale。
    pub readout_timescale: i32,
    /// 传感器读出方向的原始编码，取值见 `dvtm_library.proto` 的
    /// `SensorReadDirection.SenorReadDirectionType`（0..7 的角点 + 扫描轴组合）。
    ///
    /// DNG 的 XMP `drone-dji:SensorDirection` 是**另一套编码**，两者不能共用同一个
    /// 解码器。
    pub sensor_direction: Option<i32>,
    /// IMU 采样率。
    pub imu_sampling_rate: Option<u32>,
    /// 传感器帧率。
    pub sensor_frame_rate: Option<f32>,
    /// 帧数。
    pub frame_count: u64,
}

impl Default for RigInput {
    fn default() -> Self {
        Self {
            product_schema: String::new(),
            product_name: String::new(),
            stream0: LensCalibrationInput::default(),
            stream1: LensCalibrationInput::default(),
            readout_time: None,
            readout_timescale: 1_000_000,
            sensor_direction: None,
            imu_sampling_rate: None,
            sensor_frame_rate: None,
            frame_count: 0,
        }
    }
}

/// profile 的输出。机型差异全部体现在这里的数据上，不再是下游的条件分支。
#[derive(Clone, Debug)]
pub struct ResolvedProfile {
    /// 机型。
    pub model: ProductModel,
    /// 采集描述。
    pub capture: CaptureDescriptor,
    /// 相机 rig。
    pub rig: CameraRig,
    /// 投影阶段消费相机的顺序。
    ///
    /// 依据旧主链：公共输入槽位保持 OSV 流序；产品 10.1.0 在原生渲染边界交换两路，
    /// 10.2.0 不交换。因此 oq102 是 `[STREAM0, STREAM1]`，oq101 是
    /// `[STREAM1, STREAM0]`。这条差异到此为止。
    pub projection_order: Vec<CameraId>,
    /// IMU 采样所在的时间轴。缺失时不臆造默认值。
    pub imu_sample_interval: Option<MediaTime>,
    /// 流 0 的原始标定，供需要完整系数的配方使用。
    pub stream0_calibration: LensCalibrationInput,
    /// 流 1 的原始标定。
    pub stream1_calibration: LensCalibrationInput,
}

impl ResolvedProfile {
    /// 按 [`CameraId`] 取原始标定；不是本 rig 的相机返回 `None`。
    #[must_use]
    pub fn calibration_for(&self, camera: CameraId) -> Option<&LensCalibrationInput> {
        if camera == STREAM0 {
            Some(&self.stream0_calibration)
        } else if camera == STREAM1 {
            Some(&self.stream1_calibration)
        } else {
            None
        }
    }
}

/// 从 djmd 的原始编码解出读出方向。
///
/// 编码来自 `SensorReadDirection.SenorReadDirectionType`：
///
/// ```text
/// 0 TOP_LEFT   1 TOP_RIGHT    2 BOTTOM_RIGHT  3 BOTTOM_LEFT
/// 4 LEFT_TOP   5 RIGHT_TOP    6 RIGHT_BOTTOM  7 LEFT_BOTTOM
/// ```
///
/// 它是"起始角点 + 主扫描轴"的组合：首个词给出主扫描轴的起点。未知编码是缺失，
/// 不是"默认从上到下"——rolling 补偿用错方向会让画面在快速运动时朝反方向撕。
fn decode_readout(sensor_direction: Option<i32>) -> ReadoutDirection {
    match sensor_direction {
        Some(0 | 1) => ReadoutDirection::TopToBottom,
        Some(2 | 3) => ReadoutDirection::BottomToTop,
        Some(4 | 7) => ReadoutDirection::LeftToRight,
        Some(5 | 6) => ReadoutDirection::RightToLeft,
        _ => ReadoutDirection::Unspecified,
    }
}

fn make_camera(
    id: CameraId,
    calibration: &LensCalibrationInput,
    readout: ReadoutDirection,
    readout_duration: MediaTime,
) -> Result<CameraDescriptor> {
    if calibration.image_width == 0 || calibration.image_height == 0 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "标定缺少图像尺寸",
        )
        .with("camera", id.value()));
    }
    if calibration.radial.len() > 10 || calibration.tangential.len() > 2 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "畸变系数数量超出 f-theta 模型",
        )
        .with("camera", id.value())
        .with("radial", calibration.radial.len())
        .with("tangential", calibration.tangential.len()));
    }
    // OQ 系列的出厂标定是 f-theta 多项式，最多 10 个径向 + 2 个切向系数，外加统一
    // 模型的 xi 与传感器 skew。用等距鱼眼模型描述它会丢掉高阶项。
    let camera = CameraDescriptor {
        id,
        intrinsics: CameraIntrinsics {
            model: LensModel::FThetaPolynomial,
            focal_length_x: calibration.focal_length_x,
            focal_length_y: calibration.focal_length_y,
            principal_point_x: calibration.principal_point_x,
            principal_point_y: calibration.principal_point_y,
            radial: calibration.radial.clone(),
            tangential: calibration.tangential.clone(),
            xi: Some(calibration.xi),
            skew: Some(calibration.skew),
            image_circle_radius: None,
        },
        camera_to_rig: Transform::<CameraOpticalFrame, RigFrame>::from_quaternion(
            normalized_dji_compatible(calibration.camera_extrinsic),
            Vector3::default(),
        ),
        readout,
        readout_duration,
        width: calibration.image_width,
        height: calibration.image_height,
    };
    if !camera.valid() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "由标定构造的相机描述不完整",
        )
        .with("camera", id.value()));
    }
    Ok(camera)
}

/// 从机型字符串解析。未知机型明确失败，不猜测。
///
/// # Errors
///
/// 未知机型返回 [`ErrorCode::Unsupported`]。
pub fn parse_product_model(schema: &str, product_name: &str) -> Result<ProductModel> {
    match schema {
        "oq101" | "oqb101" | "assemble" => Ok(ProductModel::Oq101),
        "oq102" => Ok(ProductModel::Oq102),
        "wab530" => Ok(ProductModel::Wab530),
        _ => Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "未知机型；profile 不猜测未验证的机型",
        )
        .with("productSchema", schema)
        .with("productName", product_name)),
    }
}

/// 解析一次机型语义，产出与机型无关的 rig。
///
/// # Errors
///
/// 未知机型返回 [`ErrorCode::Unsupported`]；标定不完整、采集描述不完整返回
/// [`ErrorCode::InvalidFormat`]；读出时长或 IMU 采样间隔的 timescale 非法返回
/// [`ErrorCode::InvalidArgument`]。
pub fn resolve_profile(input: &RigInput, clip: ClipId) -> Result<ResolvedProfile> {
    let model = parse_product_model(&input.product_schema, &input.product_name)?;

    let readout = decode_readout(input.sensor_direction);
    let readout_duration = match input.readout_time {
        Some(time) => MediaTime::new(time as i64, input.readout_timescale, clocks::SENSOR)?,
        None => MediaTime::default(),
    };

    let stream0 = make_camera(STREAM0, &input.stream0, readout, readout_duration)?;
    let stream1 = make_camera(STREAM1, &input.stream1, readout, readout_duration)?;

    // IMU 外参取两路中启用了相机-IMU 标定的那一路；都未启用时保持单位变换，并在
    // capture 中如实标注"没有 IMU 标定"。
    let imu_extrinsic = if input.stream0.camera_imu_calibration_enabled {
        Some(input.stream0.camera_imu_extrinsic)
    } else if input.stream1.camera_imu_calibration_enabled {
        Some(input.stream1.camera_imu_extrinsic)
    } else {
        None
    };
    let has_imu_calibration = imu_extrinsic.is_some();
    let imu_to_rig = imu_extrinsic.map_or_else(
        Transform::<ImuCoordinateFrame, RigFrame>::identity,
        |extrinsic| {
            Transform::from_quaternion(normalized_dji_compatible(extrinsic), Vector3::default())
        },
    );

    let rig = CameraRig::new(vec![stream0, stream1], imu_to_rig)?;

    // 机型差异到此为止：10.1.0 与 53.0.0 在原生渲染边界交换两路，10.2.0 不交换。
    let projection_order = match model {
        ProductModel::Oq102 => vec![STREAM0, STREAM1],
        ProductModel::Oq101 | ProductModel::Wab530 => vec![STREAM1, STREAM0],
    };

    let imu_sample_interval = match input.imu_sampling_rate {
        // 采样间隔是有理数：1/rate 秒。写成浮点会在长序列上漂。
        Some(rate) if rate != 0 => Some(MediaTime::new(1, rate as i32, clocks::SENSOR)?),
        _ => None,
    };

    let capture = CaptureDescriptor {
        clip,
        product_schema: input.product_schema.clone(),
        timescale: input.readout_timescale,
        frame_count: input.frame_count,
        has_calibration: true,
        has_imu_samples: has_imu_calibration,
    };
    if !capture.valid() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "采集描述不完整",
        ));
    }
    Ok(ResolvedProfile {
        model,
        capture,
        rig,
        projection_order,
        imu_sample_interval,
        stream0_calibration: input.stream0.clone(),
        stream1_calibration: input.stream1.clone(),
    })
}
