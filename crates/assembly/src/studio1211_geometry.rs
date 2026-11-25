// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从 DJI 视频元数据驱动 OQ101 的每帧几何与姿态采样。
//!
//! 将相机元数据（IMU 姿态、曝光时间、vsync 相位、温度轴）转换为配方层所需的几何事实，
//! 并提供逐帧姿态源驱动绑定中的网格生成与时间轴插值。

use std::sync::{Arc, Mutex};

use pano_camera_dji::{FactoryLensCalibration, TemperatureTimeline, TimedAttitude, VideoMetadata};
use pano_contracts::GlobalRotation3;
use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_platform::BackendDeviceId;
use pano_recipe_studio1211::{
    eis::{oq101_pano_rolling_options, oq102_pano_rolling_options},
    eis_rotation::{
        EisRotation3d, build_eis_default_direction, compose_eis_and_horizontal_rotation,
        oq101_eis_fine_tuning, oq102_eis_fine_tuning,
    },
    eis_runtime::{EisSamplingFacts, compose_studio_view_matrix, sample_oq101_eis_attitude},
    global_rotation::osmo360_global_rotation,
    oq101_bindings::{Oq101AttitudeSource, Oq101BindingResources},
    oq101_configuration::Oq101Configuration,
    oq101_geometry::{Oq101FrameAttitudes, Oq101GeometryDriver, Oq101GeometrySetup},
    pano_mesh::{
        DualLensCalibration, EisCameraLensType, EisCpuMeshOptions, EisPanoRollingIndexOptions,
        EisSensorTemperature, LensCalibration, eis_dual_camera_parameters,
    },
    slice_sampling::{
        AttitudeBuffers, RollingSliceProfile, SliceSamplingInputs, combine_attitude_buffers,
        pano_rolling_slice_profile, sample_slice_attitudes,
    },
};

use crate::machine::Machine;

fn missing_error(message: impl Into<String>) -> Error {
    Error::new(domain::RUNTIME, ErrorCode::InvalidFormat, message)
}

/// 根据出厂标定的 `lens_model`（`DewarpParams` 字段 24）与 `xi` 解析 EIS 相机镜头投影模型。
///
/// 对齐 DJI Studio `MetaCollector::getInnateMeta` → `InnateMeta.camLensType`：
/// - `5`（或未写模型号但 `xi != 0`）：统一球面中心模型 [`EisCameraLensType::UnifiedCentral5`]（2~4 项径向系数）；
/// - `8`（默认）：f-theta 多项式模型 [`EisCameraLensType::FTheta8`]（5+ 项径向系数）。
#[must_use]
pub fn resolve_camera_lens_type(
    calib: &pano_camera_dji::PanoramaCalibration,
) -> EisCameraLensType {
    if (calib.lens_model - 5.0).abs() < 0.5 {
        EisCameraLensType::UnifiedCentral5
    } else if (calib.lens_model - 8.0).abs() < 0.5 {
        EisCameraLensType::FTheta8
    } else if calib.master.xi.abs() > 1.0e-6 || calib.slave.xi.abs() > 1.0e-6 {
        EisCameraLensType::UnifiedCentral5
    } else {
        EisCameraLensType::FTheta8
    }
}

/// 把相机插件解出的出厂标定搬成配方层的镜头标定（逐字段，不做任何近似）。
///
/// 组合层与工作台预览共用这一份转换，避免两处各写一遍导致几何漂移。
#[must_use]
pub fn to_recipe_lens(lens: &FactoryLensCalibration) -> LensCalibration {
    LensCalibration {
        fx: lens.fx,
        fy: lens.fy,
        cx: lens.cx,
        cy: lens.cy,
        xi: lens.xi,
        radial: lens.radial,
        radial_count: lens.radial_count,
        tangential: lens.tangential,
        tangential_count: lens.tangential_count,
        yaw: lens.yaw,
        pitch: lens.pitch,
        roll: lens.roll,
        image_width: lens.image_width,
        image_height: lens.image_height,
        calibration_temperature: lens.calibration_temperature,
        temperature_compensation_k: lens.temperature_compensation_k,
        temperature_compensation_k_order: lens.temperature_compensation_k_order,
        temperature_compensation_k_order_count: lens.temperature_compensation_k_order_count,
        camera_imu_calibration_enabled: lens.camera_imu_calibration_enabled,
        camera_imu_extrinsic: lens.camera_imu_extrinsic,
    }
}

/// 判断片段元数据是否具备完整的逐帧 IMU 与 EIS 卷帘时序。
///
/// 延时摄影（Timelapse）、缺少 IMU 或缺失 LRO/ITD 的素材返回 `false`，组合层可回退到
/// 基于出厂双目鱼眼标定的静态几何（`derolling_level = 2`）。
#[must_use]
pub fn has_full_eis_timing(metadata: &VideoMetadata) -> bool {
    let clip = &metadata.clip;
    let valid_rate = matches!(clip.imu_sampling_rate, Some(rate) if (1..=1_000_000).contains(&rate));
    let valid_lro = matches!(clip.lro_value, Some(lro) if lro > 0);
    let valid_itd = metadata
        .eis_itd_value
        .is_some_and(|itd| i32::try_from(i64::from(itd) * 125).is_ok());
    let is_53_0_0 =
        clip.product_proto_version == "53.0.0" || metadata.product_schema == "wab530";
    let valid_fps =
        !is_53_0_0 || clip.sensor_frame_rate.is_some_and(|r| r.is_finite() && r > 0.0);
    let has_anchor = metadata
        .imu_frames
        .first()
        .and_then(|f| f.preferred_attitude())
        .is_some_and(|a| !a.imu_to_world.is_empty());
    valid_rate && valid_lro && valid_itd && valid_fps && has_anchor
}

fn require_base_metadata(metadata: &VideoMetadata) -> Result<()> {
    if !matches!(
        metadata.product_schema.as_str(),
        "oq101" | "oqb101" | "oq102" | "wab530" | "assemble"
    ) {
        return Err(
            missing_error("这一层只认 oq101、oqb101、assemble、oq102 与 wab530")
                .with("schema", &metadata.product_schema),
        );
    }
    if metadata.calibration.is_none() {
        return Err(missing_error("缺工厂标定"));
    }
    Ok(())
}

fn neighbour(metadata: &VideoMetadata, index: usize, delta: isize) -> Option<&TimedAttitude> {
    let target = (index as isize).checked_add(delta)?;
    if target < 0 || target as usize >= metadata.imu_frames.len() {
        return None;
    }
    metadata.imu_frames[target as usize].preferred_attitude()
}

/// 片段级几何配置与时序基础数据。
#[derive(Clone, Debug)]
pub struct Oq101GeometrySources {
    /// 几何驱动安装参数。
    pub setup: Oq101GeometrySetup,
    /// 片段级切片采样输入参数。
    pub slice_inputs: SliceSamplingInputs,
    /// 全局采样事实。
    pub global_facts: EisSamplingFacts,
    /// 卷帘切片剖面。
    pub profile: RollingSliceProfile,
    /// 主相机温度时间轴。
    pub master_temperature: TemperatureTimeline,
    /// 从相机温度时间轴。
    pub slave_temperature: TemperatureTimeline,
    /// 是否运行在无 IMU / 缺 EIS 时序的静态标定回退模式（如延时摄影素材）。
    pub static_fallback: bool,
}

/// 校验标定与时序，并将元数据转换为 OQ101 几何驱动所需的片段级事实。
///
/// 支持 `oq101`、`oqb101`、`oq102` 及任意 Osmo 360 分辨率（8K/6K/5.7K/4K）：
/// - 网格归一化使用出厂标定自身的像素坐标系 (`calib.image_width × image_height`)，从而使
///   归一化 UV 在缩放/binning 视频流上自动对齐；
/// - 缺少 IMU 或 EIS 时序时自动回退到静态标定几何 (`requested_derolling_level = 2`)。
///
/// # Errors
///
/// 当产品 schema 不受支持、缺少出厂标定或标定参数非法时返回错误。
pub fn make_oq101_geometry_sources(
    metadata: &VideoMetadata,
    configuration: &Oq101Configuration,
) -> Result<Oq101GeometrySources> {
    require_base_metadata(metadata)?;

    let calib_raw = metadata
        .calibration
        .as_ref()
        .ok_or_else(|| missing_error("缺工厂标定"))?;

    let calibration = DualLensCalibration {
        master: to_recipe_lens(&calib_raw.master),
        slave: to_recipe_lens(&calib_raw.slave),
    };

    let cameras = eis_dual_camera_parameters(&calibration)?;
    let rolling = if metadata.product_schema == "oq102" {
        oq102_pano_rolling_options(&calibration)?
    } else {
        oq101_pano_rolling_options(&calibration)?
    };
    let fine_tuning = if metadata.product_schema == "oq102" {
        oq102_eis_fine_tuning(&calibration)?
    } else {
        oq101_eis_fine_tuning(&calibration)?
    };

    let is_53_0_0 =
        metadata.clip.product_proto_version == "53.0.0" || metadata.product_schema == "wab530";
    let static_fallback = !has_full_eis_timing(metadata);
    let direction = if static_fallback {
        EisRotation3d::default()
    } else {
        let anchor = metadata
            .imu_frames
            .first()
            .and_then(|f| f.preferred_attitude())
            .ok_or_else(|| missing_error("第 0 帧没有姿态，方向矩阵无从建立"))?;
        if anchor.imu_to_world.is_empty() {
            return Err(missing_error("第 0 帧姿态列表为空"));
        }
        build_eis_default_direction(&anchor.imu_to_world, is_53_0_0)?
    };

    let profile = pano_rolling_slice_profile(0, 0);

    // 标定内参 (fx/fy/cx/cy) 定义在出厂标定的像素坐标系中；使用标定宽高归一化 UV，
    // 使 4K (1920)/6K (3000)/5.7K (2880) 等缩放模式与 8K (3840) 一样精确投影。
    let mesh_sensor_w = if calib_raw.master.image_width >= 2 {
        usize::from(calib_raw.master.image_width)
    } else {
        configuration.input_width
    };
    let mesh_sensor_h = if calib_raw.master.image_height >= 2 {
        usize::from(calib_raw.master.image_height)
    } else {
        configuration.input_height
    };

    let camera_lens_type = resolve_camera_lens_type(calib_raw);
    let pano_lens_type = metadata.effective_pano_lens_type();
    let setup = Oq101GeometrySetup {
        mesh_options: EisCpuMeshOptions {
            grid_width: configuration.mesh_width,
            grid_height: configuration.mesh_height,
            sensor_width: mesh_sensor_w,
            sensor_height: mesh_sensor_h,
            camera_lens_type,
            pano_lens_type,
        },
        master: cameras.master,
        slave: cameras.slave,
        rolling_rotations: rolling,
        rolling_indices: EisPanoRollingIndexOptions::default(),
        fine_tuning,
        direction,
        temperature_compensation_enabled: calib_raw.master.temperature_compensation_enabled
            && calib_raw.slave.temperature_compensation_enabled,
        requested_derolling_level: if static_fallback { 2 } else { 0 },
        video_mode: 0,
    };

    let imu_rate = metadata.clip.imu_sampling_rate.unwrap_or(0);
    let itd = metadata.eis_itd_value.unwrap_or(0);
    let lro = metadata.clip.lro_value.unwrap_or(0);
    let sensor_h = metadata
        .clip
        .sensor_height
        .filter(|&h| h >= 2)
        .unwrap_or(configuration.input_height as u32);

    let slice_inputs = SliceSamplingInputs {
        imu_sampling_rate: imu_rate,
        itd_value: itd,
        lro_value: lro,
        sensor_height: sensor_h,
        sensor_frame_rate: metadata.clip.sensor_frame_rate,
        special_product: is_53_0_0,
        vsync_position: 0,
        exposure_numerator: 0,
        exposure_denominator: 1,
    };

    let global_facts = EisSamplingFacts {
        imu_sampling_rate: imu_rate,
        itd_value: itd,
        lro_value: lro,
        sensor_height: sensor_h,
        vsync_position: 0,
        exposure_numerator: 0,
        exposure_denominator: 1,
    };

    let slave_timeline =
        TemperatureTimeline::build(&metadata.exposure_frames, &metadata.temperature_frames, 0)?;
    let master_timeline =
        TemperatureTimeline::build(&metadata.exposure_frames, &metadata.temperature_frames, 1)?;

    Ok(Oq101GeometrySources {
        setup,
        slice_inputs,
        global_facts,
        profile,
        master_temperature: master_timeline,
        slave_temperature: slave_timeline,
        static_fallback,
    })
}

/// 采样并生成特定帧的姿态集合。
///
/// 静态回退模式下返回单位四元数姿态；当视频尾帧略多于 IMU 帧时自动钳制到末帧 IMU，
/// 缺失曝光或超界 vsync 相位回退到安全默认值，保证整片导出不因尾部单帧元数据缺失而中断。
///
/// # Errors
///
/// 当非回退模式下该帧姿态列表为空或姿态数据损坏时返回错误。
pub fn make_oq101_frame_attitudes(
    metadata: &VideoMetadata,
    sources: &Oq101GeometrySources,
    frame_index: usize,
) -> Result<Oq101FrameAttitudes> {
    let index = frame_index as i64;
    let master_temp = EisSensorTemperature {
        valid: sources.master_temperature.valid(),
        value: sources.master_temperature.at_index(index),
    };
    let slave_temp = EisSensorTemperature {
        valid: sources.slave_temperature.valid(),
        value: sources.slave_temperature.at_index(index),
    };

    if sources.static_fallback || metadata.imu_frames.is_empty() {
        let identity = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        return Ok(Oq101FrameAttitudes {
            frame_index: frame_index as i32,
            slice_attitudes: vec![identity; sources.setup.rolling_indices.slice_count],
            global_attitude: identity,
            master_temperature: master_temp,
            slave_temperature: slave_temp,
            direction_lock_last_frame_index: 0,
        });
    }

    let effective_idx = frame_index.min(metadata.imu_frames.len() - 1);
    let frame = &metadata.imu_frames[effective_idx];
    let current = frame.preferred_attitude().ok_or_else(|| {
        missing_error("这一帧没有姿态").with("frame_index", effective_idx.to_string())
    })?;

    if current.imu_to_world.is_empty() {
        return Err(
            missing_error("这一帧姿态列表为空").with("frame_index", effective_idx.to_string())
        );
    }
    let (exp_num, exp_den) = if frame.exposure_time.len() >= 2
        && frame.exposure_time[0] >= 0
        && frame.exposure_time[1] > 0
    {
        (frame.exposure_time[0], frame.exposure_time[1])
    } else {
        (0, 1)
    };

    let previous_frame = neighbour(metadata, effective_idx, -1);
    let previous = if let Some(mp) = &frame.multi_previous {
        if !mp.imu_to_world.is_empty() {
            &mp.imu_to_world
        } else if let Some(pf) = previous_frame {
            &pf.imu_to_world
        } else {
            &current.imu_to_world
        }
    } else if let Some(pf) = previous_frame {
        &pf.imu_to_world
    } else {
        &current.imu_to_world
    };

    let empty_next = Vec::new();
    let next = if sources.profile.include_next_attitudes {
        if let Some(mn) = &frame.multi_next {
            &mn.imu_to_world
        } else {
            &empty_next
        }
    } else {
        &empty_next
    };

    let buffers = AttitudeBuffers {
        previous,
        current: &current.imu_to_world,
        next,
    };
    let combined = combine_attitude_buffers(&buffers, sources.slice_inputs.imu_sampling_rate)?;

    let mut slice_inputs = sources.slice_inputs;
    slice_inputs.vsync_position = frame.vsync_position.unwrap_or(0).min(7);
    slice_inputs.exposure_numerator = i64::from(exp_num);
    slice_inputs.exposure_denominator = i64::from(exp_den);

    let slices = sample_slice_attitudes(&slice_inputs, &sources.profile.timing, &combined)?;

    let mut global_facts = sources.global_facts;
    global_facts.vsync_position = slice_inputs.vsync_position;
    global_facts.exposure_numerator = exp_num;
    global_facts.exposure_denominator = exp_den;

    let global = sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous)?;

    Ok(Oq101FrameAttitudes {
        frame_index: frame_index as i32,
        slice_attitudes: slices,
        global_attitude: global,
        master_temperature: master_temp,
        slave_temperature: slave_temp,
        direction_lock_last_frame_index: 0,
    })
}

/// 基于视频元数据的姿态提供源。
pub struct Oq101MetadataAttitudes {
    metadata: VideoMetadata,
    sources: Oq101GeometrySources,
}

impl Oq101MetadataAttitudes {
    /// 构造姿态提供源。
    #[must_use]
    pub fn new(metadata: VideoMetadata, sources: Oq101GeometrySources) -> Self {
        Self { metadata, sources }
    }
}

impl Oq101AttitudeSource for Oq101MetadataAttitudes {
    fn attitudes_for(&mut self, sequence: u64) -> Result<Oq101FrameAttitudes> {
        make_oq101_frame_attitudes(&self.metadata, &self.sources, sequence as usize)
    }
}

/// 轻量预计算整条片段（或前 `frame_limit` 帧）的全局旋转矩阵序列，不计算 rolling 网格。
///
/// `DirectReframe` 的 [`FrustumVisibilityPlanner`](pano_contracts::FrustumVisibilityPlanner)
/// 在导出启动前仅需每帧 `GlobalRotation3` 即可在毫秒级完成整条时间轴的视锥可见性分析与
/// GOP 解码跳过规划，无需提前生成每帧的 `240×120` 网格。
///
/// # Errors
///
/// 某帧缺少姿态或 `studio_view` 含非有限值时返回错误。
pub fn precompute_oq101_global_rotations(
    metadata: &VideoMetadata,
    sources: &Oq101GeometrySources,
    frame_limit: usize,
    user_rotation: &GlobalRotation3,
) -> Result<Vec<GlobalRotation3>> {
    if sources.static_fallback || metadata.imu_frames.is_empty() {
        return Ok(vec![*user_rotation; frame_limit]);
    }
    let total = if frame_limit == 0 {
        metadata.imu_frames.len()
    } else {
        frame_limit
    };
    let mut rotations = Vec::with_capacity(total);
    for frame_index in 0..total {
        let effective_idx = frame_index.min(metadata.imu_frames.len() - 1);
        let frame = &metadata.imu_frames[effective_idx];
        let current = frame.preferred_attitude().ok_or_else(|| {
            missing_error("这一帧没有姿态").with("frame_index", effective_idx.to_string())
        })?;
        if current.imu_to_world.is_empty() {
            return Err(
                missing_error("这一帧姿态列表为空").with("frame_index", effective_idx.to_string())
            );
        }
        let (exp_num, exp_den) = if frame.exposure_time.len() >= 2
            && frame.exposure_time[0] >= 0
            && frame.exposure_time[1] > 0
        {
            (frame.exposure_time[0], frame.exposure_time[1])
        } else {
            (0, 1)
        };
        let previous_frame = neighbour(metadata, effective_idx, -1);
        let previous = if let Some(mp) = &frame.multi_previous {
            if !mp.imu_to_world.is_empty() {
                &mp.imu_to_world
            } else if let Some(pf) = previous_frame {
                &pf.imu_to_world
            } else {
                &current.imu_to_world
            }
        } else if let Some(pf) = previous_frame {
            &pf.imu_to_world
        } else {
            &current.imu_to_world
        };

        let mut global_facts = sources.global_facts;
        global_facts.vsync_position = frame.vsync_position.unwrap_or(0).min(7);
        global_facts.exposure_numerator = exp_num;
        global_facts.exposure_denominator = exp_den;

        let global_attitude =
            sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous)?;
        let eis =
            compose_eis_and_horizontal_rotation(&global_attitude, &sources.setup.fine_tuning)?;
        let studio_view = compose_studio_view_matrix(&sources.setup.direction, &eis);
        if !studio_view.row_major.iter().all(|v| v.is_finite()) {
            return Err(missing_error("预计算 Studio 视图矩阵含非有限值")
                .with("frame_index", effective_idx.to_string()));
        }
        let rotation = osmo360_global_rotation(&studio_view, user_rotation)?;
        rotations.push(rotation);
    }
    Ok(rotations)
}

/// 将视频元数据驱动挂接到 OQ101 绑定资源中。
///
/// # Errors
///
/// 当时序校验失败、几何驱动初始化失败或无法向指定设备上传时返回错误。
pub fn attach_oq101_geometry(
    machine: &Machine,
    device: BackendDeviceId,
    metadata: &VideoMetadata,
    configuration: &Oq101Configuration,
    resources: &mut Oq101BindingResources,
) -> Result<()> {
    let sources = make_oq101_geometry_sources(metadata, configuration)?;
    let driver = Oq101GeometryDriver::create(sources.setup.clone())?;
    let uploader = machine.uploader_for(device)?;

    resources.geometry = Some(Arc::new(Mutex::new(driver)));
    resources.attitudes = Some(Arc::new(Mutex::new(Oq101MetadataAttitudes::new(
        metadata.clone(),
        sources,
    ))));
    resources.geometry_uploader = Some(Arc::new(uploader));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pano_camera_dji::{ClipMetadata, ImuFrame, PanoramaCalibration};

    fn synthetic_lens(width: u16, height: u16, yaw: f64) -> FactoryLensCalibration {
        FactoryLensCalibration {
            fx: f64::from(width) * 0.3,
            fy: f64::from(height) * 0.3,
            cx: f64::from(width) * 0.5,
            cy: f64::from(height) * 0.5,
            xi: 0.0,
            radial: [0.0; 10],
            radial_count: 8,
            tangential: [0.0; 2],
            tangential_count: 2,
            yaw,
            pitch: 0.0,
            roll: 0.0,
            image_width: width,
            image_height: height,
            camera_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
            camera_imu_extrinsic: Quaternion::new(0.0, 0.0, 0.0, 1.0),
            camera_imu_calibration_enabled: false,
            calibration_temperature: 25,
            temperature_compensation_k: 0.0,
            temperature_compensation_enabled: false,
            ..FactoryLensCalibration::default()
        }
    }

    fn synthetic_metadata(schema: &str, with_imu: bool) -> VideoMetadata {
        let mut meta = VideoMetadata {
            product_schema: schema.to_owned(),
            clip: ClipMetadata {
                product_name: "Osmo 360".to_owned(),
                sensor_width: Some(3840),
                sensor_height: Some(3840),
                imu_sampling_rate: with_imu.then_some(1000),
                lro_value: with_imu.then_some(4321),
                ..ClipMetadata::default()
            },
            eis_itd_value: with_imu.then_some(275),
            calibration: Some(PanoramaCalibration {
                master: synthetic_lens(3840, 3840, 0.0),
                slave: synthetic_lens(3840, 3840, 180.0),
                ..PanoramaCalibration::default()
            }),
            ..VideoMetadata::default()
        };
        if with_imu {
            let attitude = TimedAttitude {
                timestamp: 0,
                vsync: 0,
                offset: 0.0,
                imu_to_world: vec![Quaternion::new(0.0, 0.0, 0.0, 1.0); 35],
            };
            meta.imu_frames.push(ImuFrame {
                attitude_after_fusion: Some(attitude),
                // 故意省略 exposure_time 以验证缺失曝光回退。
                exposure_time: Vec::new(),
                vsync_position: Some(9),
                ..ImuFrame::default()
            });
        }
        meta
    }

    #[test]
    fn calibration_decouples_from_binned_video_and_supports_oqb101_and_timelapse() -> Result<()> {
        let cfg_4k = Oq101Configuration {
            input_width: 1920,
            input_height: 1920,
            mesh_width: 16,
            mesh_height: 8,
            ..Oq101Configuration::default()
        };

        // 1. 无 IMU 延时摄影素材回退到静态标定几何
        let timelapse = synthetic_metadata("oqb101", false);
        assert!(!has_full_eis_timing(&timelapse));
        let sources = make_oq101_geometry_sources(&timelapse, &cfg_4k)?;
        assert!(sources.static_fallback);
        assert_eq!(sources.setup.requested_derolling_level, 2);
        // 网格归一化保留出厂标定的 3840×3840 像素坐标系，而不是编码视频的 1920×1920。
        assert_eq!(sources.setup.mesh_options.sensor_width, 3840);
        assert_eq!(sources.setup.mesh_options.sensor_height, 3840);

        let att = make_oq101_frame_attitudes(&timelapse, &sources, 5)?;
        assert_eq!(att.frame_index, 5);
        assert_eq!(att.slice_attitudes.len(), sources.setup.rolling_indices.slice_count);

        let rots = precompute_oq101_global_rotations(
            &timelapse,
            &sources,
            10,
            &GlobalRotation3::default(),
        )?;
        assert_eq!(rots.len(), 10);

        // 2. 正常 IMU 素材尾部越界钳制 + 缺失曝光回退 + vsync 钳制
        let short_imu = synthetic_metadata("oq101", true);
        assert!(has_full_eis_timing(&short_imu));
        let sources_imu = make_oq101_geometry_sources(&short_imu, &cfg_4k)?;
        assert!(!sources_imu.static_fallback);
        let tail_att = make_oq101_frame_attitudes(&short_imu, &sources_imu, 3)?;
        assert_eq!(tail_att.frame_index, 3);
        let tail_rots = precompute_oq101_global_rotations(
            &short_imu,
            &sources_imu,
            4,
            &GlobalRotation3::default(),
        )?;
        assert_eq!(tail_rots.len(), 4);

        // 3. UnifiedCentral5 (lens_model = 5, 仅 4 项径向系数且 xi != 0) 正确路由至 UnifiedCentral5
        let mut uc5 = synthetic_metadata("oq101", false);
        if let Some(cal) = uc5.calibration.as_mut() {
            cal.lens_model = 5.0;
            cal.master.xi = 1.65;
            cal.master.radial_count = 4;
            cal.slave.xi = 1.65;
            cal.slave.radial_count = 4;
        }
        let sources_uc5 = make_oq101_geometry_sources(&uc5, &cfg_4k)?;
        assert_eq!(
            sources_uc5.setup.mesh_options.camera_lens_type,
            EisCameraLensType::UnifiedCentral5
        );
        let _driver = Oq101GeometryDriver::create(sources_uc5.setup)?;

        // 4. 固件缺失配件专属槽位时自动启用 pano_lens_type (1/2/3) 射线折射表；若存在专属槽位则保持 0
        let mut guard_fallback = synthetic_metadata("oq101", false);
        let mut set = pano_camera_dji::PanoramaCalibrationSet::default();
        if let Some(cal) = guard_fallback.calibration.clone() {
            set.insert(pano_camera_dji::CalibrationSlot::NativeRefine, cal);
        }
        guard_fallback.calibration_set = Some(set);
        let _ = guard_fallback.select_calibration_slot(pano_camera_dji::CalibrationSlot::LensGuards);
        let sources_guard = make_oq101_geometry_sources(&guard_fallback, &cfg_4k)?;
        assert_eq!(sources_guard.setup.mesh_options.pano_lens_type, 1);

        let _ = guard_fallback
            .select_calibration_slot(pano_camera_dji::CalibrationSlot::WaterProofUnderWater);
        let sources_uw = make_oq101_geometry_sources(&guard_fallback, &cfg_4k)?;
        assert_eq!(sources_uw.setup.mesh_options.pano_lens_type, 3);
        let _driver_uw = Oq101GeometryDriver::create(sources_uw.setup)?;
        Ok(())
    }
}
