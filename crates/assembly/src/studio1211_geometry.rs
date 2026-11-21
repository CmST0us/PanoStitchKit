// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从 DJI 视频元数据驱动 OQ101 的每帧几何与姿态采样。
//!
//! 将相机元数据（IMU 姿态、曝光时间、vsync 相位、温度轴）转换为配方层所需的几何事实，
//! 并提供逐帧姿态源驱动绑定中的网格生成与时间轴插值。

use std::sync::{Arc, Mutex};

use pano_camera_dji::{FactoryLensCalibration, TemperatureTimeline, TimedAttitude, VideoMetadata};
use pano_contracts::GlobalRotation3;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_platform::BackendDeviceId;
use pano_recipe_studio1211::{
    eis::{oq101_pano_rolling_options, oq102_pano_rolling_options},
    eis_rotation::{
        build_eis_default_direction, compose_eis_and_horizontal_rotation, oq101_eis_fine_tuning,
        oq102_eis_fine_tuning,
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
        camera_imu_calibration_enabled: lens.camera_imu_calibration_enabled,
        camera_imu_extrinsic: lens.camera_imu_extrinsic,
    }
}

fn require_timing(metadata: &VideoMetadata) -> Result<()> {
    let clip = &metadata.clip;
    if metadata.product_schema != "oq101" && metadata.product_schema != "oq102" {
        return Err(
            missing_error("这一层只认 oq101 与 oq102").with("schema", &metadata.product_schema)
        );
    }
    match clip.imu_sampling_rate {
        Some(rate) if (1..=1_000_000).contains(&rate) => {}
        _ => return Err(missing_error("缺 IMU 采样率，或它不在 1..1000000 Hz")),
    }
    if metadata.eis_itd_value.is_none() {
        return Err(missing_error("缺已修正的 ITD（eisItdValue）"));
    }
    match clip.lro_value {
        Some(lro) if lro > 0 => {}
        _ => return Err(missing_error("缺 LRO 行读出时间")),
    }
    match (clip.sensor_width, clip.sensor_height) {
        (Some(3840), Some(3840)) => {}
        _ => return Err(missing_error("这条链要求 3840×3840 的传感器")),
    }
    if metadata.calibration.is_none() {
        return Err(missing_error("缺工厂标定"));
    }
    if metadata.imu_frames.is_empty() {
        return Err(missing_error("没有 IMU 帧"));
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
}

/// 校验时序与标定，并将元数据转换为 OQ101 几何驱动所需的片段级事实。
///
/// # Errors
///
/// 当元数据中缺少必要的 IMU 采样率、LRO、ITD 或标定参数时返回格式错误。
pub fn make_oq101_geometry_sources(
    metadata: &VideoMetadata,
    configuration: &Oq101Configuration,
) -> Result<Oq101GeometrySources> {
    require_timing(metadata)?;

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

    let anchor = metadata
        .imu_frames
        .first()
        .and_then(|f| f.preferred_attitude())
        .ok_or_else(|| missing_error("第 0 帧没有姿态，方向矩阵无从建立"))?;

    if anchor.imu_to_world.is_empty() {
        return Err(missing_error("第 0 帧姿态列表为空"));
    }
    let is_53_0_0 = metadata.clip.product_proto_version == "53.0.0";
    let direction = build_eis_default_direction(&anchor.imu_to_world, is_53_0_0)?;

    let profile = pano_rolling_slice_profile(0, 0);

    let setup = Oq101GeometrySetup {
        mesh_options: EisCpuMeshOptions {
            grid_width: configuration.mesh_width,
            grid_height: configuration.mesh_height,
            sensor_width: configuration.input_width,
            sensor_height: configuration.input_height,
            camera_lens_type: EisCameraLensType::FTheta8,
            pano_lens_type: 0,
        },
        master: cameras.master,
        slave: cameras.slave,
        rolling_rotations: rolling,
        rolling_indices: EisPanoRollingIndexOptions::default(),
        fine_tuning,
        direction,
        temperature_compensation_enabled: calib_raw.master.temperature_compensation_enabled
            && calib_raw.slave.temperature_compensation_enabled,
        requested_derolling_level: 0,
        video_mode: 0,
    };

    let imu_rate = metadata.clip.imu_sampling_rate.unwrap_or(0);
    let itd = metadata.eis_itd_value.unwrap_or(0);
    let lro = metadata.clip.lro_value.unwrap_or(0);
    let sensor_h = metadata.clip.sensor_height.unwrap_or(3840);

    let slice_inputs = SliceSamplingInputs {
        imu_sampling_rate: imu_rate,
        itd_value: itd,
        lro_value: lro,
        sensor_height: sensor_h,
        sensor_frame_rate: metadata.clip.sensor_frame_rate,
        special_product: metadata.clip.product_proto_version == "53.0.0",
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
    })
}

/// 采样并生成特定帧的姿态集合。
///
/// # Errors
///
/// 当帧序号超出 IMU 帧边界或该帧姿态/曝光数据损坏时返回错误。
pub fn make_oq101_frame_attitudes(
    metadata: &VideoMetadata,
    sources: &Oq101GeometrySources,
    frame_index: usize,
) -> Result<Oq101FrameAttitudes> {
    if frame_index >= metadata.imu_frames.len() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::OutOfBounds,
            "帧号越出 IMU 帧的范围",
        )
        .with("frame_index", frame_index.to_string())
        .with("count", metadata.imu_frames.len().to_string()));
    }
    let frame = &metadata.imu_frames[frame_index];
    let current = frame.preferred_attitude().ok_or_else(|| {
        missing_error("这一帧没有姿态").with("frame_index", frame_index.to_string())
    })?;

    if current.imu_to_world.is_empty() {
        return Err(
            missing_error("这一帧姿态列表为空").with("frame_index", frame_index.to_string())
        );
    }
    if frame.exposure_time.len() < 2 || frame.exposure_time[0] < 0 || frame.exposure_time[1] <= 0 {
        return Err(
            missing_error("这一帧的曝光时长无效").with("frame_index", frame_index.to_string())
        );
    }

    let previous_frame = neighbour(metadata, frame_index, -1);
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
    slice_inputs.vsync_position = frame.vsync_position.unwrap_or(0);
    slice_inputs.exposure_numerator = i64::from(frame.exposure_time[0]);
    slice_inputs.exposure_denominator = i64::from(frame.exposure_time[1]);

    if slice_inputs.vsync_position > 7 {
        return Err(
            missing_error("vsync 相位超出 0..7").with("frame_index", frame_index.to_string())
        );
    }

    let slices = sample_slice_attitudes(&slice_inputs, &sources.profile.timing, &combined)?;

    let mut global_facts = sources.global_facts;
    global_facts.vsync_position = slice_inputs.vsync_position;
    global_facts.exposure_numerator = frame.exposure_time[0];
    global_facts.exposure_denominator = frame.exposure_time[1];

    let global = sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous)?;

    let index = frame_index as i64;
    let master_temp = EisSensorTemperature {
        valid: sources.master_temperature.valid(),
        value: sources.master_temperature.at_index(index),
    };
    let slave_temp = EisSensorTemperature {
        valid: sources.slave_temperature.valid(),
        value: sources.slave_temperature.at_index(index),
    };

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
/// 某帧缺少姿态或曝光数据、或 `studio_view` 含非有限值时返回错误。
pub fn precompute_oq101_global_rotations(
    metadata: &VideoMetadata,
    sources: &Oq101GeometrySources,
    frame_limit: usize,
    user_rotation: &GlobalRotation3,
) -> Result<Vec<GlobalRotation3>> {
    let total = if frame_limit == 0 {
        metadata.imu_frames.len()
    } else {
        frame_limit.min(metadata.imu_frames.len())
    };
    let mut rotations = Vec::with_capacity(total);
    for frame_index in 0..total {
        let frame = &metadata.imu_frames[frame_index];
        let current = frame.preferred_attitude().ok_or_else(|| {
            missing_error("这一帧没有姿态").with("frame_index", frame_index.to_string())
        })?;
        if current.imu_to_world.is_empty() {
            return Err(
                missing_error("这一帧姿态列表为空").with("frame_index", frame_index.to_string())
            );
        }
        if frame.exposure_time.len() < 2
            || frame.exposure_time[0] < 0
            || frame.exposure_time[1] <= 0
        {
            return Err(
                missing_error("这一帧的曝光时长无效").with("frame_index", frame_index.to_string())
            );
        }
        let previous_frame = neighbour(metadata, frame_index, -1);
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
        global_facts.vsync_position = frame.vsync_position.unwrap_or(0);
        global_facts.exposure_numerator = frame.exposure_time[0];
        global_facts.exposure_denominator = frame.exposure_time[1];

        let global_attitude =
            sample_oq101_eis_attitude(&global_facts, &current.imu_to_world, previous)?;
        let eis =
            compose_eis_and_horizontal_rotation(&global_attitude, &sources.setup.fine_tuning)?;
        let studio_view = compose_studio_view_matrix(&sources.setup.direction, &eis);
        if !studio_view.row_major.iter().all(|v| v.is_finite()) {
            return Err(missing_error("预计算 Studio 视图矩阵含非有限值")
                .with("frame_index", frame_index.to_string()));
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
