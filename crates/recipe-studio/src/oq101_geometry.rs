// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 每帧的几何：**rolling 网格**与**全局视图矩阵**。
//!
//! 它不产图像，所以不在 stage 图里——`Oq101Bindings` 收的是算好的结果。在这之前这一步
//! 只存在于旧实现的 `prepareGeometryUnlocked` 里，而那个函数同时还认识容器、元数据与
//! Metal 会话。
//!
//! ## 这里只有顺序与状态，没有算法
//!
//! 切片旋转、温度滤波、静态网格、三轮整数索引迭代、`D*E` 的收窄与基变换都在别处，也
//! 都各自逐位对照过。这个模块负责把它们按参考实现的顺序串起来，并且守住几件**不报错
//! 就发现不了**的事：
//!
//! 1. **逐帧旋转要写进基准相机的副本，不是基准相机本身。** 写回去会让下一帧带着上一
//!    帧的旋转表进来，而旋转表是整条链上唯一决定画面朝向的东西。
//! 2. **温度滤波在网格之前。** 有效温度要先写进 `effective_sensor_temperature` 才轮到
//!    [`update_eis_pano_rolling_cpu_mesh`](crate::pano_mesh::update_eis_pano_rolling_cpu_mesh) 去用它。反过来这一帧用的是上一帧的温度——
//!    画面只是畸变略有不同。
//! 3. **两份跨帧状态整份换出去，失败时原封不动。** 温度滤波与 level-2 网格缓存都是
//!    跨帧的；半帧成功不能污染下一帧。旧实现在这一点上更松（它先更新温度状态，网格
//!    失败也不回滚），但那个差别在产品上不可观察：那条失败路径会让整个片段中止。
//! 4. **方向矩阵 D 是片段级的，只算一次；E 每帧重算。** 旧实现把 D 固定成 frame0 的
//!    缺省方向（`direction_lock=false` 那条路），每帧只重算 E 再合成 Studio 视图矩阵。
//!    每帧重算 D 不会报错，画面会跟着相机慢慢转过去——增稳失效，而不是出错。
//! 5. **帧号必须从 0 严格递增。** 旧实现的 stabilizer 明确要求这一条。放宽它会让温度
//!    滤波的"距 `DirectionLock` 多少帧"算在一个错的差上。
//!
//! ## 它不认识容器
//!
//! 姿态由调用方先采好（`sample_slice_attitudes` 配 `pano_rolling_slice_profile`），温度
//! 读数同理。这条界线与 [`crate::eis_runtime`] 立的是同一条：哪一帧、怎么插值是组合层
//! 的事。

use pano_core::math::Quaternion;
use pano_core::profile::{Timeline, TimelineScope};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::eis::{EisPanoRollingRotationOptions, build_eis_pano_rolling_rotations};
use crate::eis_rotation::{
    EisFineTuningParameters, EisRotation3d, compose_eis_and_horizontal_rotation,
};
use crate::eis_runtime::{EisRuntimeMatrix3, compose_studio_view_matrix};
use crate::pano_mesh::{
    ClipRollingSeed, EisCpuCameraParameters, EisCpuMeshOptions, EisCpuTemperatureFrame,
    EisCpuTemperatureState, EisDualCameraCpuMesh, EisDualCameraEffectiveTemperature,
    EisPanoRollingCpuMeshState, EisPanoRollingIndexOptions, EisSensorTemperature,
    frame_rolling_mesh, reset_eis_cpu_temperature_state, reset_eis_pano_rolling_cpu_mesh_state,
    resolve_eis_pano_rolling_level, update_eis_cpu_temperatures,
};

fn setup_error(what: &str) -> Error {
    Error::new(domain::RUNTIME, ErrorCode::InvalidArgument, what)
}

/// 片段级、构造一次的那一批。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Oq101GeometrySetup {
    /// rolling 网格选项。
    pub mesh_options: EisCpuMeshOptions,
    /// **基准**主相机：标定得来的 intrinsic 与 extrinsic，不含逐帧旋转表。
    ///
    /// 传进来时 `rotations` 为空——非空说明调用方把某一帧的表当成了标定的一部分。
    pub master: EisCpuCameraParameters,
    /// **基准**从相机。语义同 [`Oq101GeometrySetup::master`]。
    pub slave: EisCpuCameraParameters,
    /// 切片旋转的后置外参。
    pub rolling_rotations: EisPanoRollingRotationOptions,
    /// 切片索引选项。
    pub rolling_indices: EisPanoRollingIndexOptions,
    /// 两颗 intrinsic 的 tempCompenEnable 逻辑与（`EisBase+0xd99`）。为 false 时两颗
    /// 相机都回退到各自的标定温度。
    pub temperature_compensation_enabled: bool,
    /// `EisBase::DeRollingLevel` 的请求值。
    ///
    /// 普通 Osmo 360 视频都是 0，而 0 会落到三轮分支——**这不是"默认关掉"**，见
    /// [`resolve_eis_pano_rolling_level`](crate::pano_mesh::resolve_eis_pano_rolling_level)。
    pub requested_derolling_level: i32,
    /// `VideoMode`。
    pub video_mode: i32,
    /// 六个全局校准字段，来自
    /// [`oq101_eis_fine_tuning`](crate::eis_rotation::oq101_eis_fine_tuning)。
    pub fine_tuning: EisFineTuningParameters,
    /// 片段级的方向矩阵 D。
    ///
    /// `direction_lock=false` 这条路上它是 `build_eis_default_direction(frame0 的姿态组)`，
    /// **整段固定**。它是设置项而不是驱动自己算的：驱动不认识容器，也就拿不到 frame0
    /// 的姿态组。这条界线与切片姿态那一条是同一条。
    pub direction: EisRotation3d,
}

impl Oq101GeometrySetup {
    /// 校验片段级设置。
    ///
    /// # Errors
    ///
    /// 网格或传感器尺寸无效、切片数为零、基准相机带旋转表、方向矩阵含非有限值时返回
    /// 错误。
    pub fn validate(&self) -> Status {
        if self.mesh_options.grid_width == 0 || self.mesh_options.grid_height == 0 {
            return Err(setup_error("rolling 网格的网格尺寸为零"));
        }
        if self.mesh_options.sensor_width < 2 || self.mesh_options.sensor_height < 2 {
            // 网格坐标要除以 sensor_width-1 / sensor_height-1。
            return Err(setup_error("传感器尺寸小于 2，网格归一化除不了"));
        }
        if self.rolling_indices.slice_count == 0 {
            return Err(setup_error("切片数为零"));
        }
        // **基准相机不能带旋转表。** 带着说明调用方把某一帧的表当成了标定的一部分，而
        // 那会让每一帧都从上一帧的表出发——画面朝向逐帧累积偏移，不报错。
        if !self.master.rotations.is_empty() || !self.slave.rotations.is_empty() {
            return Err(setup_error("基准相机不能带逐帧旋转表"));
        }
        // 方向矩阵 D 必须是有限的。默认的单位矩阵是合法的（它只说明还没标定），但非
        // 有限值会一路传到 GPU 的 dispatch 参数里。
        if !self.direction.values.iter().all(|value| value.is_finite()) {
            return Err(setup_error("片段级方向矩阵含非有限值"));
        }
        Ok(())
    }
}

/// 每帧变的那一批。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Oq101FrameAttitudes {
    /// 帧号。
    pub frame_index: i32,
    /// 切片姿态，数量必须等于 `rolling_indices.slice_count`（产品是 2400）。
    ///
    /// 少一张不会报错：网格的整数索引会夹到末项，表现是顶底一圈不随运动变化。
    pub slice_attitudes: Vec<Quaternion>,
    /// 全局那一路的单个采样姿态，来自
    /// [`sample_oq101_eis_attitude`](crate::eis_runtime::sample_oq101_eis_attitude)。
    ///
    /// 它用的是**固定 1920 行域的中心 959**，与切片采样不是同一条时序——共用一个采样
    /// 结果不会报错，增稳会差半帧。
    pub global_attitude: Quaternion,
    /// 主相机温度读数。
    pub master_temperature: EisSensorTemperature,
    /// 从相机温度读数。
    pub slave_temperature: EisSensorTemperature,
    /// `DirectionLock` 最近一帧的帧号。温度滤波只在距离它 29 帧以内才生效。
    pub direction_lock_last_frame_index: i64,
}

/// 一帧的几何结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Oq101FrameGeometry {
    /// 两颗相机的 rolling 网格。
    pub mesh: EisDualCameraCpuMesh,
    /// 本帧采用的有效温度。
    pub temperature: EisDualCameraEffectiveTemperature,
    /// 片段级的 D，逐帧原样带出来——诊断时要能看出它真的没变。
    pub direction: EisRotation3d,
    /// 本帧的 E。
    pub eis_and_horizontal: EisRotation3d,
    /// 交给 GPU 的那一份：`(Cᵀ·(D·E)·C)ᵀ`。
    pub studio_view: EisRuntimeMatrix3,
}

/// 一条片段一个几何驱动。**串行使用**：两份跨帧状态都在里面。
#[derive(Clone, Debug)]
pub struct Oq101GeometryDriver {
    setup: Oq101GeometrySetup,
    mesh_state: EisPanoRollingCpuMeshState,
    rolling_seed: ClipRollingSeed,
    temperature_state: EisCpuTemperatureState,
    frames: usize,
}

impl Oq101GeometryDriver {
    /// 用片段级设置构造驱动。
    ///
    /// # Errors
    ///
    /// [`Oq101GeometrySetup::validate`] 失败时返回其错误。
    pub fn create(setup: Oq101GeometrySetup) -> Result<Self> {
        setup.validate()?;
        let mut temperature_state = EisCpuTemperatureState::default();
        reset_eis_cpu_temperature_state(
            &mut temperature_state,
            &setup.master.intrinsic,
            &setup.slave.intrinsic,
        );
        Ok(Self {
            setup,
            mesh_state: EisPanoRollingCpuMeshState::default(),
            rolling_seed: ClipRollingSeed::default(),
            temperature_state,
            frames: 0,
        })
    }

    /// 推进一帧。失败时两份跨帧状态原封不动。
    ///
    /// # Errors
    ///
    /// 帧号不是从 0 严格递增、切片姿态数不符、旋转表/网格/E 的构造失败，或 Studio
    /// 视图矩阵含非有限值时返回错误。
    pub fn advance(&mut self, frame: &Oq101FrameAttitudes) -> Result<Oq101FrameGeometry> {
        // 帧号必须从 0 严格递增。旧实现的 stabilizer 明确要求这一条，而放宽它会让温度
        // 滤波的"距 DirectionLock 多少帧"算在一个错的差上——那不报错，只是补偿在某几帧
        // 上跳一下。
        if usize::try_from(frame.frame_index).ok() != Some(self.frames) {
            return Err(setup_error("几何驱动的帧号必须从 0 严格递增")
                .with("expected", self.frames)
                .with("actual", frame.frame_index));
        }
        if frame.slice_attitudes.len() != self.setup.rolling_indices.slice_count {
            return Err(setup_error("这一帧的切片姿态数与切片数不符")
                .with("expected", self.setup.rolling_indices.slice_count)
                .with("actual", frame.slice_attitudes.len()));
        }

        let slices = build_eis_pano_rolling_rotations(
            &frame.slice_attitudes,
            &self.setup.rolling_rotations,
        )?;

        // **副本。** 基准相机保持不带旋转表，见 `validate()` 里那条拒绝。
        let mut master = self.setup.master.clone();
        let mut slave = self.setup.slave.clone();
        master.rotations = slices.master;
        slave.rotations = slices.slave;

        // 温度滤波在网格之前，而且在**候选状态**上跑：网格失败时调用方手里那一份原封
        // 不动。旧实现先更新真状态，但那个差别在产品上不可观察——网格失败会让整个片段
        // 中止。
        //
        // 这一份候选**曾经**可证等价于直接改真状态：那时温度之后只剩网格一步，而它的
        // 失败路径都在温度之前就被拦住了。加上全局那一路之后就不是了——
        // `compose_eis_and_horizontal_rotation` 与 Studio 视图矩阵的有限性检查都在网格
        // 之后，它们失败时温度状态必须原封不动。
        let mut temperature_candidate = self.temperature_state;
        let temperature_frame = EisCpuTemperatureFrame {
            frame_index: frame.frame_index,
            direction_lock_last_frame_index: frame.direction_lock_last_frame_index,
            both_temperature_compensation_enabled: self.setup.temperature_compensation_enabled,
            master: frame.master_temperature,
            slave: frame.slave_temperature,
        };
        let effective = update_eis_cpu_temperatures(
            &mut temperature_candidate,
            &master.intrinsic,
            &slave.intrinsic,
            &temperature_frame,
        );
        master.effective_sensor_temperature = effective.master;
        slave.effective_sensor_temperature = effective.slave;

        let mut mesh_candidate = self.mesh_state.clone();
        let mut mesh_scope = TimelineScope::new("geometry.mesh", Timeline::current(), 0);
        let mesh = frame_rolling_mesh(
            &mut mesh_candidate,
            &self.setup.mesh_options,
            &master,
            &slave,
            resolve_eis_pano_rolling_level(
                self.setup.requested_derolling_level,
                self.setup.video_mode,
            ),
            &self.setup.rolling_indices,
            Some(&mut self.rolling_seed),
        );
        mesh_scope.finish();
        let mesh = mesh?;

        // 全局那一路。**D 不重算**：它是片段级的，每帧重算会让画面跟着相机转过去。
        let eis =
            compose_eis_and_horizontal_rotation(&frame.global_attitude, &self.setup.fine_tuning)?;
        let studio_view = compose_studio_view_matrix(&self.setup.direction, &eis);
        // 收窄到 float 再相乘的那一步可能产出非有限值，而那个矩阵直接喂给 GPU 的
        // dispatch 参数——那里不会报错，画面会整幅消失。
        if !studio_view.row_major.iter().all(|value| value.is_finite()) {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidFormat,
                "Studio 视图矩阵收窄后含非有限值",
            ));
        }

        // 每一步都成了才换状态。
        self.temperature_state = temperature_candidate;
        self.mesh_state = mesh_candidate;
        self.frames += 1;
        Ok(Oq101FrameGeometry {
            mesh,
            temperature: effective,
            direction: self.setup.direction,
            eis_and_horizontal: eis,
            studio_view,
        })
    }

    /// 等价于销毁并重建 `EisBase`：清掉 level-2 网格缓存与温度滤波。
    ///
    /// **seek 不该自动调它**——[`EisPanoRollingCpuMeshState`] 的说明写明了缓存只受
    /// `EisBase` 实例生命周期约束。
    pub fn reset(&mut self) {
        reset_eis_pano_rolling_cpu_mesh_state(&mut self.mesh_state);
        self.rolling_seed = ClipRollingSeed::default();
        // 温度那一份**目前不可观察**：reset 之后帧号必须从 0 重新开始，而
        // `update_eis_cpu_temperatures` 在帧号 0 上直接采用输入、不读上一温度，随后又
        // 无条件覆盖它。
        //
        // 仍然保留，因为 `reset()` 的契约是"等价于销毁并重建 EisBase"，而产品的构造器
        // 确实会把上一温度写成标定温度。留着它，这个类型的两条入口（构造与 reset）就是
        // 同一件事；删掉它，两条入口只在"帧号 0 恰好不读上一温度"这个前提下才等价，
        // 而那个前提不写在这里。
        reset_eis_cpu_temperature_state(
            &mut self.temperature_state,
            &self.setup.master.intrinsic,
            &self.setup.slave.intrinsic,
        );
        self.frames = 0;
    }

    /// 已经推进过几帧。诊断用，也是"这条驱动真的在跑"的凭据。
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames
    }

    /// 片段级设置。
    #[must_use]
    pub fn setup(&self) -> &Oq101GeometrySetup {
        &self.setup
    }
}
