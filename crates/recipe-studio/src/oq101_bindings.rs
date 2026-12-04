// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 这条链各 stage 的**绑定**。
//!
//! [`build_oq101_stage_graph`](crate::oq101_graph::build_oq101_stage_graph) 声明了图，
//! `PlanCompiler` 编得出计划，`StageExecutor` 也跑得起来——这一层回答的是"这一步的输入是
//! 哪几张面"，配方外面的人因此能把这些步接上。
//!
//! ## 每帧变的与每片段变的分开
//!
//! - **每片段**：网格缓冲、遮罩、CPST 的七张补偿表、尺寸。它们在 [`Oq101BindingResources`]
//!   里，构造一次。
//! - **每帧**：rolling 网格的四个行区间。EIS 每帧都会更新它们，所以它们在
//!   [`Oq101FrameParameters`] 里，由调用方在提交之前写一次。
//!
//! 把行区间也当成每片段的会让每一帧都用第一帧的增稳结果——**不报错**，画面看起来只是增稳
//! 失效。反过来，把网格当成每帧的会让 8K 网格每帧重传一次。
//!
//! ## 绑定不声明请求
//!
//! kernel 名、各路输入的数量、参数字节数、输出描述都来自计划里的探针。绑定只回答"输入是
//! 哪几张面"。
//!
//! ## 两眼的顺序
//!
//! `PanoRect` 的两张输出是 `[0]=lower/master`、`[1]=upper/slave`；AI 那条链收 `(upper, lower)`，
//! Cylinder 收 `(slave, master, seam)`。每一处换位都写在对应的绑定里，接反不会报错，只会让
//! 两只眼的角色互换。

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{BufferDescriptor, BufferSurface, GlobalRotation3, ImageSurface};
use pano_core::{CameraId, Error, ErrorCode, FrameId, Result, StageId, Status, domain};
use pano_platform::DomainUploader;
use pano_runtime::{
    FrameSet, StageBinding, StageDirective, StageExecutor, StageInputs, StageOutputs,
};

use crate::ai_compensation::CompensationTableExchange;
use crate::ai_compute::{AiComposeKernelParameters, AiPrepareKernelParameters};
use crate::compensation_tables::{
    COMPENSATION_TABLE_COUNT, CompensationTableSlot, compensation_table_name,
    pack_compensation_tables,
};
use crate::direct_reframe::{
    DirectReframeKernelParameters, PanoRectP010KernelParameters, SharedOq101ReframeSchedule,
    reframe_flags,
};
use crate::global_rotation::osmo360_global_rotation;
use crate::host_compute::{
    CylinderCpstKernelParameters, CylinderKernelParameters, GlobalRotationKernelParameters,
    P010DecodeKernelParameters, P010EncodeKernelParameters, PanoRectKernelParameters,
};
use crate::oq101_configuration::Oq101Configuration;
use crate::oq101_geometry::{Oq101FrameAttitudes, Oq101FrameGeometry, Oq101GeometryDriver};
use crate::oq101_graph::{
    OQ101_AI_COMPOSE_STAGE, OQ101_AI_MOTION_STAGE, OQ101_AI_PREPARE_STAGE, OQ101_CYLINDER_STAGE,
    OQ101_DIRECT_REFRAME_STAGE, OQ101_GLOBAL_ROTATION_STAGE, OQ101_NV12_ENCODE_STAGE,
    OQ101_P010_DECODE_STAGE, OQ101_P010_ENCODE_STAGE, OQ101_PANO_RECT_STAGE, OQ101_SEAM_STAGE,
    Oq101DecodeOutput, Oq101EncodeInput,
};
use crate::pano_mesh::PanoMeshTexCoord;

/// 每帧的姿态从哪来。
///
/// **配方不认识容器。** [`Oq101GeometryDriver`] 收的是已经采好的切片姿态与温度读数，而
/// "哪一帧、哪个字段、怎么插值"是相机插件与组合根的事。所以这里只有一个口。
///
/// ## 为什么每帧几何必须由绑定拉，而不是调用方在两次提交之间推
///
/// 解码驱动的会话里，调用方**无从知道**执行器下一步要拼哪一帧：重排序缓冲在解码器里，
/// 一次提交可能吐出零帧也可能吐出好几帧。所以每帧的量由绑定按它手里的 [`FrameSet`] 去取。
pub trait Oq101AttitudeSource: Send {
    /// `sequence` 是会话内的帧序号（`FrameId::sequence`），从 0 开始严格递增。
    ///
    /// # Errors
    ///
    /// 取不到时**如实失败**：返回上一帧的姿态不会报错，只会让增稳停在那一帧。
    fn attitudes_for(&mut self, sequence: u64) -> Result<Oq101FrameAttitudes>;
}

/// 共享的姿态口。实现带状态（游标、缓存），所以是互斥量里的可变对象。
pub type SharedOq101AttitudeSource = Arc<Mutex<dyn Oq101AttitudeSource>>;

/// 共享的几何驱动。驱动**有状态且串行**：两份绑定共用一条片段的驱动是对的，复制一份会让
/// 两条时间轴各自滤温度。
pub type SharedOq101GeometryDriver = Arc<Mutex<Oq101GeometryDriver>>;

/// 共享的补偿表交接口。必须是**这个会话自己的** AI 合成实例那一份。
pub type SharedCompensationTableExchange = Arc<Mutex<CompensationTableExchange>>;

/// 把一侧网格送进某个域。
///
/// 公开它是因为**每帧的网格有两条来路**：产品那条由绑定自己推进几何并上传，诊断那条由
/// 组合根手工装。两处各写一遍元素跨度与字节数就是留两份可以分叉的事实。
///
/// # Errors
///
/// 网格过大或上传失败时返回错误。
pub fn upload_pano_mesh_side(
    uploader: &DomainUploader,
    points: &[PanoMeshTexCoord],
) -> Result<BufferSurface> {
    // C++ 的 `sizeof(PanoMeshTexCoord)`：两个 float，无填充。
    const STRIDE: usize = 8;
    let byte_size = points.len().checked_mul(STRIDE).ok_or_else(|| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "网格点数过大，字节数溢出",
        )
    })?;
    let descriptor = BufferDescriptor {
        byte_size: byte_size as u64,
        element_stride: STRIDE as u32,
    };
    let mut bytes = Vec::with_capacity(byte_size);
    for point in points {
        bytes.extend_from_slice(&point.u.to_ne_bytes());
        bytes.extend_from_slice(&point.v.to_ne_bytes());
    }
    uploader.buffer(&descriptor, &bytes)
}

/// 每片段固定的那一批。
#[derive(Clone)]
pub struct Oq101BindingResources {
    /// master 在 [`FrameSet`] 里的相机号。**按号取，不按下标**。**0 是"未指定"**，不是
    /// "第一路"，所以默认值是 1/2。
    pub master_camera: CameraId,
    /// slave 的相机号。
    pub slave_camera: CameraId,

    /// `PanoRect` 的 master 网格。
    pub master_mesh: BufferSurface,
    /// `PanoRect` 的 slave 网格。
    pub slave_mesh: BufferSurface,
    /// master 遮罩。
    pub master_mask: ImageSurface,
    /// slave 遮罩。
    pub slave_mask: ImageSurface,

    /// Cylinder 的 master texcoord 表。
    ///
    /// **在 OQ101 的产品路径上，它们与上面那对网格是同一份数据**（旧实现把同一个
    /// `rolling_mesh` 同时交给 `PanoRect` 与 Cylinder）。仍然是两个字段，因为两个 stage 各自
    /// 声明自己的缓冲输入；装配时把同一对面填进四个字段即可。
    pub master_texcoord: BufferSurface,
    /// Cylinder 的 slave texcoord 表。
    pub slave_texcoord: BufferSurface,

    /// colorAdjust 那条分支的七张逐列补偿表，**按 kernel 契约的顺序**。
    ///
    /// **两条来路，互斥。** 给了 `compensation_exchange` 时这七张由柱面那一步每帧自己装，
    /// 这个字段留空；没给交接口时才用这里写死的七张——那是用例与单帧诊断的入口。
    pub compensation_tables: Vec<ImageSurface>,

    /// 本帧七张表的交接口。与 `compensation_uploader` **成对**给。
    pub compensation_exchange: Option<SharedCompensationTableExchange>,
    /// 把七张表送进柱面那一步所在域的上传口。
    pub compensation_uploader: Option<Arc<DomainUploader>>,

    /// 每帧几何的驱动。给了它（与下面两样一起）时，上面那两块网格与两块 texcoord 会被
    /// **每帧现算的**那一份顶掉，[`Oq101FrameParameters`] 里的行区间与旋转矩阵也一样。
    /// 三样必须一起给。
    pub geometry: Option<SharedOq101GeometryDriver>,
    /// 每帧姿态。
    pub attitudes: Option<SharedOq101AttitudeSource>,
    /// 每帧网格的上传口。
    pub geometry_uploader: Option<Arc<DomainUploader>>,
}

impl Default for Oq101BindingResources {
    fn default() -> Self {
        Self {
            master_camera: CameraId::new(1),
            slave_camera: CameraId::new(2),
            master_mesh: BufferSurface::default(),
            slave_mesh: BufferSurface::default(),
            master_mask: ImageSurface::default(),
            slave_mask: ImageSurface::default(),
            master_texcoord: BufferSurface::default(),
            slave_texcoord: BufferSurface::default(),
            compensation_tables: Vec::new(),
            compensation_exchange: None,
            compensation_uploader: None,
            geometry: None,
            attitudes: None,
            geometry_uploader: None,
        }
    }
}

impl fmt::Debug for Oq101BindingResources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Oq101BindingResources")
            .field("master_camera", &self.master_camera)
            .field("slave_camera", &self.slave_camera)
            .field("master_mesh", &self.master_mesh)
            .field("slave_mesh", &self.slave_mesh)
            .field("master_mask", &self.master_mask)
            .field("slave_mask", &self.slave_mask)
            .field("master_texcoord", &self.master_texcoord)
            .field("slave_texcoord", &self.slave_texcoord)
            .field("compensation_tables", &self.compensation_tables.len())
            .field(
                "compensation_exchange",
                &self.compensation_exchange.is_some(),
            )
            .field(
                "compensation_uploader",
                &self.compensation_uploader.is_some(),
            )
            .field("geometry", &self.geometry.is_some())
            .field("attitudes", &self.attitudes.is_some())
            .field("geometry_uploader", &self.geometry_uploader.is_some())
            .finish()
    }
}

impl Oq101BindingResources {
    /// 资源是否自洽。
    #[must_use]
    pub fn valid(&self) -> bool {
        // 两只眼的相机号必须不同。相同不会报错，只会让两路都取到同一只眼。
        if self.master_camera == self.slave_camera {
            return false;
        }
        // **0 是"未指定"**：用它取观测永远取不到。
        if !self.master_camera.valid() || !self.slave_camera.valid() {
            return false;
        }
        // 交接口与上传口成对。只给一个的后果是每帧的颜色补偿整段失效而不报错。
        if self.compensation_exchange.is_some() != self.compensation_uploader.is_some() {
            return false;
        }
        // 几何那三样也一起给。少一件的后果是网格不动或者旋转矩阵是单位阵，都不报错。
        let geometry_parts = usize::from(self.geometry.is_some())
            + usize::from(self.attitudes.is_some())
            + usize::from(self.geometry_uploader.is_some());
        if geometry_parts != 0 && geometry_parts != 3 {
            return false;
        }
        // 遮罩是片段级的，永远要有。
        if !self.master_mask.valid() || !self.slave_mask.valid() {
            return false;
        }
        // 网格与 texcoord 只在**没有**几何驱动时是片段级的。
        if self.geometry.is_some() {
            return true;
        }
        self.master_mesh.valid()
            && self.slave_mesh.valid()
            && self.master_texcoord.valid()
            && self.slave_texcoord.valid()
    }
}

/// 每帧变的那一批。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oq101FrameParameters {
    /// rolling 网格 master 的起始行。EIS 每帧更新。
    pub master_row_begin: u32,
    /// master 的结束行。
    pub master_row_end: u32,
    /// slave 的起始行。
    pub slave_row_begin: u32,
    /// slave 的结束行。
    pub slave_row_end: u32,
    /// 重叠比例，对应 `PanoRectPass::getOverlapRatio()`。
    pub stitch_width: f32,
    /// 传进来的网格已经是该帧最终网格。这个标志只把上游的事实带下来，**不会**让 cylinder
    /// 再作用一次增稳。
    pub mesh_contains_intra_frame_stabilization: bool,
    /// CPST 的源图高度。**不能**从输入面推。只有 colorAdjust 那条分支用得到。
    pub cpst_source_height: i32,
    /// CPST 的 alpha 帽高度（没有交接口时用）。
    pub ext_alpha_height: i32,
    /// CPST 的边缘 alpha 帽高度。
    pub edge_ext_alpha_height: i32,
    /// 本帧的全局旋转矩阵，**行主序**。只有图里带全局旋转那一步时用得到。**单位矩阵是一个
    /// 合法但错的值**：它不报错，画面只是没有增稳。
    pub global_rotation: GlobalRotation3,
}

impl Default for Oq101FrameParameters {
    fn default() -> Self {
        Self {
            master_row_begin: 0,
            master_row_end: 0,
            slave_row_begin: 0,
            slave_row_end: 0,
            stitch_width: 0.2,
            mesh_contains_intra_frame_stabilization: true,
            cpst_source_height: 0,
            ext_alpha_height: 0,
            edge_ext_alpha_height: 0,
            global_rotation: GlobalRotation3::default(),
        }
    }
}

impl Oq101FrameParameters {
    /// 行区间非空且有序、重叠比例在 (0,1) 内。
    #[must_use]
    pub fn valid(&self) -> bool {
        // 倒过来的区间在 kernel 里表现为一行都不画，而那看起来像"这一帧的接缝没了"。
        if self.master_row_end <= self.master_row_begin {
            return false;
        }
        if self.slave_row_end <= self.slave_row_begin {
            return false;
        }
        self.stitch_width > 0.0 && self.stitch_width < 1.0
    }
}

/// 最近一帧那份**现算的**几何。诊断与对照用。
///
/// 没有接几何驱动、或者还没跑过一帧时 `valid` 为假。预取可能跑在最后导出那一帧之前。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameGeometrySnapshot {
    /// 是否有值。
    pub valid: bool,
    /// 帧序号。
    pub sequence: u64,
    /// master 的起始行。
    pub master_row_begin: u32,
    /// master 的结束行。
    pub master_row_end: u32,
    /// slave 的起始行。
    pub slave_row_begin: u32,
    /// slave 的结束行。
    pub slave_row_end: u32,
    /// 全局旋转。
    pub rotation: GlobalRotation3,
}

/// 本帧的几何，**一帧算一次**。谁先用到谁算；用帧号判"是不是本帧的"。
#[derive(Clone, Debug, Default)]
struct Oq101FrameGeometrySlot {
    filled: bool,
    frame: FrameId,
    master_mesh: BufferSurface,
    slave_mesh: BufferSurface,
    master_row_begin: u32,
    master_row_end: u32,
    slave_row_begin: u32,
    slave_row_end: u32,
    rotation: GlobalRotation3,
}

/// 各绑定共享的那份状态。
#[expect(
    clippy::struct_excessive_bools,
    reason = "与 Oq101GraphOptions 形态开关逐项对应"
)]
struct State {
    configuration: Oq101Configuration,
    resources: Oq101BindingResources,
    geometry_slot: Mutex<Oq101FrameGeometrySlot>,
    color_adjust: bool,
    transcode: bool,
    global_rotation: bool,
    encode_input: Oq101EncodeInput,
    decode_output: Oq101DecodeOutput,
    seam_stage: StageId,
    reframe: Option<SharedOq101ReframeSchedule>,
    direct_p010_output: bool,
    frame: Mutex<Oq101FrameParameters>,
}

type SharedState = Arc<State>;

fn runtime_error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::RUNTIME, code, message)
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    fn frame(&self) -> Oq101FrameParameters {
        *lock(&self.frame)
    }

    /// 柱面这一步渲在多大的画布上。**与图里那一条必须一致**；只写这一次。
    fn cylinder_target(&self) -> (u32, u32) {
        if self.global_rotation {
            (
                self.configuration.cylinder_width as u32,
                self.configuration.cylinder_height as u32,
            )
        } else {
            (
                self.configuration.output_width as u32,
                self.configuration.output_height as u32,
            )
        }
    }

    /// 两眼是否来自 P010 转换那一步。判据是"两眼从哪来"，不是"转不转码"：零拷贝那条转码
    /// 图里没有转换那一步。`PanoRect` 与 Cylinder 必须用同一个判据。
    fn eyes_from_converted_p010(&self) -> bool {
        self.transcode && self.decode_output == Oq101DecodeOutput::HostP010
    }

    /// 本帧是否需要运行接缝流水线（`PanoRect`、光流、融合、补偿分析）。
    ///
    /// 非取景模式下始终返回 true；取景直出模式下由可见性调度表按帧裁决，单镜头帧
    /// 返回 false 以通过 `StageDirective::Skip` 整段跳过。
    fn needs_seam_pipeline(&self, frames: &FrameSet) -> bool {
        self.reframe.as_ref().is_none_or(|schedule| {
            schedule
                .directive_for(frames.id().sequence)
                .needs_seam_pipeline()
        })
    }

    fn observed_eyes(&self, frames: &FrameSet) -> Result<[ImageSurface; 2]> {
        let master = frames.observation(self.resources.master_camera);
        let slave = frames.observation(self.resources.slave_camera);
        match (master, slave) {
            (Some(master), Some(slave)) => Ok([master.image.clone(), slave.image.clone()]),
            _ => Err(runtime_error(ErrorCode::InvalidArgument, "本帧缺一只眼")),
        }
    }

    fn observed_eyes_optional(&self, frames: &FrameSet) -> [ImageSurface; 2] {
        let master = frames
            .observation(self.resources.master_camera)
            .map(|obs| obs.image.clone())
            .unwrap_or_default();
        let slave = frames
            .observation(self.resources.slave_camera)
            .map(|obs| obs.image.clone())
            .unwrap_or_default();
        [master, slave]
    }

    fn converted_eyes(produced: &StageOutputs) -> Result<[ImageSurface; 2]> {
        match produced.of(OQ101_P010_DECODE_STAGE) {
            [master, slave] => Ok([master.clone(), slave.clone()]),
            converted => Err(
                runtime_error(ErrorCode::NotReady, "P010 转换还没交出两只眼")
                    .with("count", converted.len()),
            ),
        }
    }
}

/// 本帧的几何：取姿态 → 推进驱动 → 上传两块网格 → 摆成行区间与旋转矩阵。
///
/// **一帧只做一次。** 驱动每帧只能推进一次（它带跨帧状态）。结果挂在帧局部附件上，预取线程
/// 与调用线程各自的帧不会互相顶掉。
fn ensure_frame_geometry(
    state: &SharedState,
    frames: &FrameSet,
    produced: &StageOutputs,
) -> Result<Arc<Oq101FrameGeometrySlot>> {
    let key = Arc::as_ptr(state).cast::<()>();
    if let Some(saved) = produced.attachment(key)
        && let Ok(slot) = saved.downcast::<Oq101FrameGeometrySlot>()
    {
        return Ok(slot);
    }
    let mut current = lock(&state.geometry_slot);
    if current.filled && current.frame == *frames.id() {
        let saved = Arc::new(current.clone());
        produced.attach(key, saved.clone());
        return Ok(saved);
    }
    let uploader = state
        .resources
        .geometry_uploader
        .as_ref()
        .ok_or_else(|| runtime_error(ErrorCode::InternalError, "No geometry uploader"))?;
    let geometry = match produced
        .attachment(key)
        .and_then(|v| v.downcast::<Oq101FrameGeometry>().ok())
    {
        Some(saved) => saved,
        None => Arc::new(advance_geometry(state, frames)?),
    };
    let rotation = osmo360_global_rotation(&geometry.studio_view, &state.frame().global_rotation)?;
    let master = upload_pano_mesh_side(uploader, &geometry.mesh.master)?;
    let slave = upload_pano_mesh_side(uploader, &geometry.mesh.slave)?;

    // 全都成了才换整份。半份新半份旧不会报错，只会让 PanoRect 用新网格而 Cylinder 用旧
    // texcoord。
    *current = Oq101FrameGeometrySlot {
        filled: true,
        frame: *frames.id(),
        master_mesh: master,
        slave_mesh: slave,
        master_row_begin: geometry.mesh.master_row_begin as u32,
        master_row_end: geometry.mesh.master_row_end as u32,
        slave_row_begin: geometry.mesh.slave_row_begin as u32,
        slave_row_end: geometry.mesh.slave_row_end as u32,
        rotation,
    };
    let saved = Arc::new(current.clone());
    produced.attach(key, saved.clone());
    Ok(saved)
}

fn advance_geometry(state: &State, frames: &FrameSet) -> Result<Oq101FrameGeometry> {
    let (Some(attitudes), Some(geometry)) = (&state.resources.attitudes, &state.resources.geometry)
    else {
        return Err(runtime_error(
            ErrorCode::InternalError,
            "No frame geometry driver",
        ));
    };
    let attitudes = lock(attitudes).attitudes_for(frames.id().sequence)?;
    lock(geometry).advance(&attitudes)
}

/// 转码那条图的第一步：把两只眼的 P010 观测转成 `RGBA16Float`。
///
/// **两眼的顺序是 master、slave**，与 `PanoRect` 那一步一致；Cylinder 才是反的。
struct P010DecodeBinding {
    state: SharedState,
}

impl StageBinding for P010DecodeBinding {
    fn prepare_following_stages(&self, frames: &FrameSet, produced: &StageOutputs) -> Status {
        if self.state.resources.geometry.is_some() {
            // The consumer renders the preceding frame while this producer prepares the next.
            // On a two-CPU host an additional row worker competes with that consumer.
            let prepare = || advance_geometry(&self.state, frames);
            let geometry = if pano_provider_host::HostWorkerPool::shared().concurrency() <= 2 {
                pano_provider_host::worker_pool::run_inline_on_current_thread(prepare)
            } else {
                prepare()
            }?;
            produced.attach(Arc::as_ptr(&self.state).cast(), Arc::new(geometry));
        }
        Ok(())
    }

    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        // 它是这个执行器负责的第一步：解码那一步由会话跑，不出现在上游输出里。
        if !produced.previous().is_empty() {
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "P010 转换是执行器的第一步，不该有上游输出",
            ));
        }
        let eyes = self.state.observed_eyes(frames)?;
        let params = P010DecodeKernelParameters {
            width: self.state.configuration.input_width as u32,
            height: self.state.configuration.input_height as u32,
        };
        Ok(StageInputs {
            images: eyes.to_vec(),
            buffers: Vec::new(),
            parameters: params.to_bytes(),
        })
    }
}

/// Cylinder 之后的全局旋转。
struct GlobalRotationBinding {
    state: SharedState,
}

impl StageBinding for GlobalRotationBinding {
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let [panorama] = produced.of(OQ101_CYLINDER_STAGE) else {
            return Err(
                runtime_error(ErrorCode::NotReady, "Cylinder 还没有交出全景")
                    .with("count", produced.of(OQ101_CYLINDER_STAGE).len()),
            );
        };
        // 两条来路：接了几何驱动时这一帧的矩阵是 `userRotation × studioView × Ry(-π/2)`；
        // 否则整份用调用方写的那一个。
        let mut row_major = self.state.frame().global_rotation.values;
        if self.state.resources.geometry.is_some() {
            row_major = ensure_frame_geometry(&self.state, frames, produced)?
                .rotation
                .values;
        }
        let params = GlobalRotationKernelParameters {
            output_width: self.state.configuration.output_width as u32,
            output_height: self.state.configuration.output_height as u32,
            row_major,
        };
        Ok(StageInputs {
            images: vec![panorama.clone()],
            buffers: Vec::new(),
            parameters: params.to_bytes(),
        })
    }
}

/// 转码那条图的倒数第二步：把全景打包成编码器要的那种半平面。
///
/// P010 与 NV12 共用这一个绑定：两条的输入与参数块（宽高）一字不差，只有 kernel 名与输出
/// 描述不同，而那两样都来自计划里的探针。
struct PackEncodeBinding;

impl StageBinding for PackEncodeBinding {
    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        // **吃的是最后那张成图**：取景直出优先，其次全局旋转，最后 Cylinder。
        let reframed = produced.of(OQ101_DIRECT_REFRAME_STAGE);
        let rotated = produced.of(OQ101_GLOBAL_ROTATION_STAGE);
        let panorama = if !reframed.is_empty() {
            reframed
        } else if !rotated.is_empty() {
            rotated
        } else {
            produced.of(OQ101_CYLINDER_STAGE)
        };
        let [panorama] = panorama else {
            return Err(
                runtime_error(ErrorCode::NotReady, "还没有交出全景").with("count", panorama.len())
            );
        };
        // 两条出口的参数块是同一个类型（宽高）；取景模式下以实际输出面尺寸为准。
        let params = P010EncodeKernelParameters {
            width: panorama.descriptor().width,
            height: panorama.descriptor().height,
        };
        Ok(StageInputs {
            images: vec![panorama.clone()],
            buffers: Vec::new(),
            parameters: params.to_bytes(),
        })
    }
}

struct PanoRectBinding {
    state: SharedState,
}

impl StageBinding for PanoRectBinding {
    fn prepare_frame(&self, frames: &FrameSet, produced: &StageOutputs) -> Status {
        if self.state.resources.geometry.is_some() {
            let _ = ensure_frame_geometry(&self.state, frames, produced)?;
        }
        Ok(())
    }

    fn directive(&self, frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
        Ok(if self.state.needs_seam_pipeline(frames) {
            StageDirective::Full
        } else {
            StageDirective::Skip
        })
    }

    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let state = &self.state;
        // 两眼从哪来由图的形态决定：转码那条图里它们是 P010 转换那一步的两张输出，不转码
        // 时它们直接是观测。零拷贝那条转码图也从观测来。
        let eyes = if state.eyes_from_converted_p010() {
            State::converted_eyes(produced)?
        } else {
            // 不转码时 PanoRect 是第一个 stage，不该有上游输出。零拷贝那条转码图前面有解码
            // 那一步，但它由会话驱动、不进 `StageOutputs`。
            if !state.transcode && !produced.previous().is_empty() {
                return Err(runtime_error(
                    ErrorCode::InvalidArgument,
                    "不转码时 PanoRect 是第一个 stage，不该有上游输出",
                ));
            }
            state.observed_eyes(frames)?
        };

        let frame = state.frame();
        let configuration = &state.configuration;
        let mut master_mesh = state.resources.master_mesh.clone();
        let mut slave_mesh = state.resources.slave_mesh.clone();
        let (mut master_row_begin, mut master_row_end, mut slave_row_begin, mut slave_row_end) = (
            frame.master_row_begin,
            frame.master_row_end,
            frame.slave_row_begin,
            frame.slave_row_end,
        );
        if state.resources.geometry.is_some() {
            let slot = ensure_frame_geometry(state, frames, produced)?;
            master_row_begin = slot.master_row_begin;
            master_row_end = slot.master_row_end;
            slave_row_begin = slot.slave_row_begin;
            slave_row_end = slot.slave_row_end;
            master_mesh = slot.master_mesh.clone();
            slave_mesh = slot.slave_mesh.clone();
        }

        let parameters = if state.decode_output == Oq101DecodeOutput::NativeMetalP010 {
            // 原生 P010 零拷贝路径：全宽渲染整条接缝带，确保池化纹理与下游全宽光流/统计一致；
            // 单镜头帧已由 `directive()` 整步跳过。
            let output_width = configuration.seam_width as u32;
            PanoRectP010KernelParameters {
                output_width,
                output_height: configuration.seam_height as u32,
                panorama_height: (configuration.seam_width / 2) as u32,
                first_row: configuration.seam_first_row as u32,
                mesh_width: configuration.mesh_width as u32,
                mesh_height: configuration.mesh_height as u32,
                col_begin: 0,
                col_end: output_width,
            }
            .to_bytes()
        } else {
            // **这一步只渲染全景中央的一条带。** 全幅高度是 `seam_width / 2`，首行是
            // `seam_first_row`。
            let mut bytes = PanoRectKernelParameters {
                output_width: configuration.seam_width as u32,
                output_height: configuration.seam_height as u32,
                panorama_height: (configuration.seam_width / 2) as u32,
                first_row: configuration.seam_first_row as u32,
                mesh_width: configuration.mesh_width as u32,
                mesh_height: configuration.mesh_height as u32,
                master_row_begin,
                master_row_end,
                slave_row_begin,
                slave_row_end,
            }
            .to_bytes();
            if state.decode_output == Oq101DecodeOutput::NativeMetalRgb10 {
                bytes.extend_from_slice(&configuration.stitch_width_ratio().to_ne_bytes());
            }
            bytes
        };

        let [master, slave] = eyes;
        Ok(StageInputs {
            images: vec![
                master,
                slave,
                state.resources.master_mask.clone(),
                state.resources.slave_mask.clone(),
            ],
            buffers: vec![master_mesh, slave_mesh],
            parameters,
        })
    }
}

/// 降采样接的是 `PanoRect` 的**两张 MRT**。
struct AiPrepareBinding {
    state: SharedState,
}

impl StageBinding for AiPrepareBinding {
    fn directive(&self, frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
        Ok(if self.state.needs_seam_pipeline(frames) {
            StageDirective::Full
        } else {
            StageDirective::Skip
        })
    }

    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let [lower, upper] = produced.of(OQ101_PANO_RECT_STAGE) else {
            return Err(runtime_error(
                ErrorCode::NotReady,
                "PanoRect 还没有产出两张 seam",
            ));
        };
        // **顺序是 upper、lower，而 PanoRect 的输出是 [0]=lower/master、[1]=upper/slave。**
        // 所以这里要换过来。接反不会报错：两只眼在融合里的角色互换。
        Ok(StageInputs {
            images: vec![upper.clone(), lower.clone()],
            buffers: Vec::new(),
            parameters: AiPrepareKernelParameters::default().to_bytes(),
        })
    }
}

/// motion 与推理都接降采样的两张模型输入，都不要参数字节。
///
/// **推理接的是降采样，不是上一个 stage**：上一个是 motion，形状完全不同。
struct AiModelInputsBinding {
    state: SharedState,
}

impl StageBinding for AiModelInputsBinding {
    fn directive(&self, frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
        Ok(if self.state.needs_seam_pipeline(frames) {
            StageDirective::Full
        } else {
            StageDirective::Skip
        })
    }

    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let models = produced.of(OQ101_AI_PREPARE_STAGE);
        if models.len() != 2 {
            return Err(runtime_error(
                ErrorCode::NotReady,
                "降采样还没有产出两张模型输入",
            ));
        }
        Ok(StageInputs {
            images: models.to_vec(),
            ..StageInputs::default()
        })
    }
}

struct AiComposeBinding {
    state: SharedState,
}

impl StageBinding for AiComposeBinding {
    fn directive(&self, frames: &FrameSet, _produced: &StageOutputs) -> Result<StageDirective> {
        Ok(if self.state.needs_seam_pipeline(frames) {
            StageDirective::Full
        } else {
            StageDirective::Skip
        })
    }

    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let ([lower, upper], [first_motion, second_motion], [first_flow, second_flow]) = (
            produced.of(OQ101_PANO_RECT_STAGE),
            produced.of(OQ101_AI_MOTION_STAGE),
            produced.of(OQ101_SEAM_STAGE),
        ) else {
            return Err(runtime_error(ErrorCode::NotReady, "合成的输入不齐"));
        };
        // motion 的尺寸**从面上读**，不从配置推。逐列补偿与柱面那一步是**同一个开关**。
        let params = AiComposeKernelParameters {
            motion_width: first_motion.descriptor().width,
            motion_height: first_motion.descriptor().height,
            column_compensation: u32::from(self.state.color_adjust),
            ..AiComposeKernelParameters::default()
        };
        if params.column_compensation != 0
            && let Some(exchange) = &self.state.resources.compensation_exchange
        {
            // 声明本帧，并清掉上一帧没被取走的那一份。
            lock(exchange).expect(frames.id());
        }
        // 顺序与降采样那一步一致：upper 在前。
        Ok(StageInputs {
            images: vec![
                upper.clone(),
                lower.clone(),
                first_motion.clone(),
                second_motion.clone(),
                first_flow.clone(),
                second_flow.clone(),
            ],
            buffers: Vec::new(),
            parameters: params.to_bytes(),
        })
    }
}

/// 本帧的七张表。
struct FrameTables {
    images: Vec<ImageSurface>,
    /// alpha 帽的长度**来自分析**，不来自调用方写的每帧参数。
    ext_alpha_height: i32,
    edge_ext_alpha_height: i32,
}

/// 本帧的七张表：从交接口取分析结果 → 打包 → 上传到柱面/DirectReframe 所在的域。
fn build_frame_tables(state: &State, frames: &FrameSet) -> Result<FrameTables> {
    let (Some(exchange), Some(uploader)) = (
        state.resources.compensation_exchange.as_ref(),
        state.resources.compensation_uploader.as_ref(),
    ) else {
        return Err(runtime_error(
            ErrorCode::InternalError,
            "没有补偿交接口或上传口",
        ));
    };
    let taken = {
        let mut exchange = lock(exchange);
        if let Some(device) = exchange.take_resident(frames.id()) {
            return Ok(FrameTables {
                images: Vec::from(device.images),
                ext_alpha_height: device.ext_alpha_height,
                edge_ext_alpha_height: 0,
            });
        }
        let Some(taken) = exchange.take(frames.id()) else {
            // 三种情形都到这里：合成那一步没跑、跑了但没交出来、以及交接口里那一份
            // 属于别的帧。诊断里把交接口的状态原样写出来。
            let held = if exchange.pending() {
                exchange.frame().to_string()
            } else {
                "none".to_owned()
            };
            return Err(
                runtime_error(ErrorCode::NotReady, "本帧没有可用的逐列补偿分析结果")
                    .with("frame", frames.id())
                    .with("held", held),
            );
        };
        taken
    };
    let view = taken.view();
    let packed = pack_compensation_tables(&view)?;
    let mut images = Vec::with_capacity(COMPENSATION_TABLE_COUNT);
    for (slot, (descriptor, values)) in CompensationTableSlot::ALL
        .into_iter()
        .zip(packed.descriptors.iter().zip(packed.values.iter()))
    {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        let surface = uploader
            .image(descriptor, &bytes, 0)
            .map_err(|error| error.with("table", compensation_table_name(slot)))?;
        images.push(surface);
    }
    Ok(FrameTables {
        images,
        ext_alpha_height: view.ext_alpha_height,
        edge_ext_alpha_height: view.edge_ext_alpha_height,
    })
}

struct CylinderBinding {
    state: SharedState,
}

impl CylinderBinding {
    fn build_frame_tables(&self, frames: &FrameSet) -> Result<FrameTables> {
        build_frame_tables(&self.state, frames)
    }
}

impl StageBinding for CylinderBinding {
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let state = &self.state;
        // 重叠带从哪一步来由 `seam_stage` 说，不写死成 AI 合成。
        let [composed] = produced.of(state.seam_stage) else {
            return Err(
                runtime_error(ErrorCode::NotReady, "上一步还没有产出拼好的 seam")
                    .with("seam_stage", state.seam_stage.value()),
            );
        };
        // 两眼的来源与 PanoRect 那一步同一条规矩。
        let [master, slave] = if state.eyes_from_converted_p010() {
            State::converted_eyes(produced)?
        } else {
            state.observed_eyes(frames)?
        };

        // **顺序是 slave、master、seam。** 与 PanoRect 那一步相反，这是 kernel 的契约。
        let mut images = vec![slave, master, composed.clone()];
        let frame = state.frame();
        let mut rows = [
            frame.master_row_begin,
            frame.master_row_end,
            frame.slave_row_begin,
            frame.slave_row_end,
        ];
        // texcoord 与 PanoRect 的网格是同一对面，所以接了几何驱动时它们也来自本帧那一份。
        let buffers = if state.resources.geometry.is_some() {
            let slot = ensure_frame_geometry(state, frames, produced)?;
            rows = [
                slot.master_row_begin,
                slot.master_row_end,
                slot.slave_row_begin,
                slot.slave_row_end,
            ];
            vec![slot.master_mesh.clone(), slot.slave_mesh.clone()]
        } else {
            vec![
                state.resources.master_texcoord.clone(),
                state.resources.slave_texcoord.clone(),
            ]
        };
        let [
            master_row_begin,
            master_row_end,
            slave_row_begin,
            slave_row_end,
        ] = rows;
        let (output_width, output_height) = state.cylinder_target();
        let mesh_width = state.configuration.mesh_width as u32;
        let mesh_height = state.configuration.mesh_height as u32;
        let stabilized = u32::from(frame.mesh_contains_intra_frame_stabilization);

        if state.color_adjust {
            // 两条来路：有交接口时七张表是**本帧**分析出来的；没有时用写死的那七张。alpha 帽
            // 的长度跟着表走。
            let tables = if state.resources.compensation_exchange.is_some() {
                self.build_frame_tables(frames)?
            } else {
                FrameTables {
                    images: state.resources.compensation_tables.clone(),
                    ext_alpha_height: frame.ext_alpha_height,
                    edge_ext_alpha_height: frame.edge_ext_alpha_height,
                }
            };
            if tables.images.len() != COMPENSATION_TABLE_COUNT {
                return Err(runtime_error(
                    ErrorCode::InvalidArgument,
                    "colorAdjust 需要七张逐列补偿表",
                )
                .with("count", tables.images.len()));
            }
            images.extend(tables.images);
            // **柱面的目标尺寸与计划里那一步的输出描述必须是同一个数。**
            let params = CylinderCpstKernelParameters {
                output_width,
                output_height,
                mesh_width,
                mesh_height,
                master_row_begin,
                master_row_end,
                slave_row_begin,
                slave_row_end,
                stitch_width: frame.stitch_width,
                mesh_contains_intra_frame_stabilization: stabilized,
                cpst_source_height: frame.cpst_source_height,
                ext_alpha_height: tables.ext_alpha_height,
                edge_ext_alpha_height: tables.edge_ext_alpha_height,
                ..CylinderCpstKernelParameters::default()
            };
            return Ok(StageInputs {
                images,
                buffers,
                parameters: params.to_bytes(),
            });
        }

        let params = CylinderKernelParameters {
            output_width,
            output_height,
            mesh_width,
            mesh_height,
            master_row_begin,
            master_row_end,
            slave_row_begin,
            slave_row_end,
            stitch_width: frame.stitch_width,
            // 特效纹理高度就是拼好的 seam 的高度——**从面上读**。
            effect_texture_height: composed.descriptor().height as i32,
            mesh_contains_intra_frame_stabilization: stabilized,
        };
        Ok(StageInputs {
            images,
            buffers,
            parameters: params.to_bytes(),
        })
    }
}

/// 取景直出绑定：单 Pass 融合 `Cylinder + GlobalRotation + Reframe [+ P010Encode]`。
struct DirectReframeBinding {
    state: SharedState,
}

impl StageBinding for DirectReframeBinding {
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let state = &self.state;
        let schedule = state.reframe.as_ref().ok_or_else(|| {
            runtime_error(ErrorCode::InternalError, "DirectReframe 绑定缺少调度表")
        })?;
        let seq = frames.id().sequence;
        let directive = schedule.directive_for(seq);
        let camera = schedule.camera_at(seq);
        let required = directive.required_eyes();
        let displays_seam = directive.displays_seam();
        let needs_seam = directive.needs_seam_pipeline();

        let [master, slave] = if state.eyes_from_converted_p010() {
            State::converted_eyes(produced)?
        } else {
            state.observed_eyes_optional(frames)
        };
        if required.needs_master() && !master.valid() {
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "DirectReframe 缺少本帧所需的主目图像",
            ));
        }
        if required.needs_slave() && !slave.valid() {
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "DirectReframe 缺少本帧所需的副目图像",
            ));
        }

        let seam = if displays_seam {
            let [composed] = produced.of(state.seam_stage) else {
                return Err(runtime_error(
                    ErrorCode::NotReady,
                    "DirectReframe 缺少本帧所需的接缝图",
                )
                .with("seam_stage", state.seam_stage.value()));
            };
            composed.clone()
        } else {
            ImageSurface::default()
        };

        let frame = state.frame();
        let (buffers, rotation) = if state.resources.geometry.is_some() {
            let slot = ensure_frame_geometry(state, frames, produced)?;
            let rot = if state.global_rotation {
                slot.rotation
            } else {
                GlobalRotation3::default()
            };
            (vec![slot.master_mesh.clone(), slot.slave_mesh.clone()], rot)
        } else {
            let rot = if state.global_rotation {
                frame.global_rotation
            } else {
                GlobalRotation3::default()
            };
            (
                vec![
                    state.resources.master_texcoord.clone(),
                    state.resources.slave_texcoord.clone(),
                ],
                rot,
            )
        };

        // 图像顺序契约：`[0]=slave, [1]=master, [2]=seam`（与 Cylinder 一致）。
        let mut images = vec![slave, master, seam];
        let mut ext_alpha_height = frame.ext_alpha_height;
        let mut edge_ext_alpha_height = frame.edge_ext_alpha_height;

        if state.color_adjust {
            if needs_seam {
                if let Some(exchange) = &state.resources.compensation_exchange {
                    if displays_seam {
                        let built = build_frame_tables(state, frames)?;
                        ext_alpha_height = built.ext_alpha_height;
                        edge_ext_alpha_height = built.edge_ext_alpha_height;
                        images.extend(built.images);
                    } else {
                        // WarmupSeam 帧：上游补偿分析已产出，必须取走避免滞留交接口，但
                        // 无需上传七张纹理到 GPU。
                        let mut exchange = lock(exchange);
                        let _ = exchange.take_resident(frames.id());
                        let _ = exchange.take(frames.id());
                        images.resize_with(3 + COMPENSATION_TABLE_COUNT, ImageSurface::default);
                    }
                } else if displays_seam {
                    if state.resources.compensation_tables.len() != COMPENSATION_TABLE_COUNT {
                        return Err(runtime_error(
                            ErrorCode::InvalidArgument,
                            "DirectReframe colorAdjust 需要七张逐列补偿表",
                        )
                        .with("count", state.resources.compensation_tables.len()));
                    }
                    images.extend(state.resources.compensation_tables.clone());
                } else {
                    images.resize_with(3 + COMPENSATION_TABLE_COUNT, ImageSurface::default);
                }
            } else {
                // SingleEye 帧：上游未执行补偿分析，填占位面。
                images.resize_with(3 + COMPENSATION_TABLE_COUNT, ImageSurface::default);
            }
        }

        let mut flags = 0_u32;
        if state.color_adjust && state.seam_stage == crate::oq101_graph::OQ101_PHASE3_STAGE {
            flags |= reframe_flags::PHASE3_COLOR;
        }
        if displays_seam {
            flags |= reframe_flags::HAS_SEAM;
        }
        if state.decode_output == Oq101DecodeOutput::NativeMetalP010 {
            flags |= reframe_flags::P010_EYES;
        }
        if images[0].valid() {
            flags |= reframe_flags::HAS_SLAVE;
        }
        if images[1].valid() {
            flags |= reframe_flags::HAS_MASTER;
        }

        let cpst_weight = if state.color_adjust && displays_seam {
            directive.cpst_weight()
        } else {
            0.0
        };
        let src_h = frame.cpst_source_height as f32;
        let ext_alpha_ratio = if src_h > 0.0 && ext_alpha_height > 0 {
            ext_alpha_height as f32 / src_h
        } else {
            0.0
        };
        let edge_ext_alpha_ratio = if src_h > 0.0 && edge_ext_alpha_height > 0 {
            edge_ext_alpha_height as f32 / src_h
        } else {
            0.0
        };

        let m_reframe = camera.compose_reframe_matrix(&rotation)?;
        let params = DirectReframeKernelParameters {
            output_width: schedule.output_width(),
            output_height: schedule.output_height(),
            mesh_width: state.configuration.mesh_width as u32,
            mesh_height: state.configuration.mesh_height as u32,
            projection: camera.projection as u32,
            flags,
            fov_deg: camera.fov_deg,
            stitch_width: frame.stitch_width,
            texture_scale: 1.0,
            ext_alpha_ratio,
            edge_ext_alpha_ratio,
            cpst_weight,
            eyez: camera.eyez,
            m_reframe,
        };
        Ok(StageInputs {
            images,
            buffers,
            parameters: params.to_bytes(),
        })
    }
}

/// 一个 (stage, 绑定) 对。
#[derive(Clone)]
pub struct Oq101Attachment {
    /// stage。
    pub stage: StageId,
    /// 绑定。
    pub binding: Arc<dyn StageBinding>,
}

impl fmt::Debug for Oq101Attachment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Oq101Attachment")
            .field("stage", &self.stage)
            .finish_non_exhaustive()
    }
}

/// 各 stage 的绑定，以及把它们挂到执行器上的那一步。
///
/// 每帧参数由**共享**的一份 [`Oq101FrameParameters`] 提供：所有绑定读的是同一份，所以不可能
/// 出现"`PanoRect` 用了新的行区间而 Cylinder 用了旧的"。
pub struct Oq101Bindings {
    state: SharedState,
}

impl fmt::Debug for Oq101Bindings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Oq101Bindings")
            .field("resources", &self.state.resources)
            .field("color_adjust", &self.state.color_adjust)
            .field("transcode", &self.state.transcode)
            .field("global_rotation", &self.state.global_rotation)
            .field("encode_input", &self.state.encode_input)
            .field("decode_output", &self.state.decode_output)
            .field("seam_stage", &self.state.seam_stage)
            .finish_non_exhaustive()
    }
}

/// [`Oq101Bindings::create`] 的形态开关。**每一项都必须与图的形态一致**（见
/// [`Oq101GraphOptions`](crate::oq101_graph::Oq101GraphOptions)）：给错时挂绑定会失败，或者
/// 第一帧的绑定会说出缺的是哪一步。
#[derive(Clone, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "与 Oq101GraphOptions 形态开关逐项对应"
)]
pub struct Oq101BindingOptions {
    /// 图的最后一步是 `cylinder_cpst`（或 `DirectReframe` 开启 CPST 颜色补偿）。
    pub color_adjust: bool,
    /// 图带解码与编码。
    pub transcode: bool,
    /// 图带全局旋转。
    pub global_rotation: bool,
    /// 出口格式；出口那一步的 `StageId` 跟着它走。
    pub encode_input: Oq101EncodeInput,
    /// 入口形态；零拷贝那条图里没有 P010 转换那一步。
    pub decode_output: Oq101DecodeOutput,
    /// 重叠带由哪一步产出。默认是这条链自己的 AI 合成；`external_seam` 那种图里它是组合根
    /// 插进去的那一步，此时中间那四步的绑定**不挂**。
    pub seam_stage: StageId,
    /// 取景直出调度表。非 `None` 时挂 [`OQ101_DIRECT_REFRAME_STAGE`] 并在单镜头帧跳过上游。
    pub reframe: Option<SharedOq101ReframeSchedule>,
    /// `DirectReframe` 是否直接写出 P010（为 true 时不再挂独立的 `P010Encode` stage）。
    pub direct_p010_output: bool,
}

impl Default for Oq101BindingOptions {
    fn default() -> Self {
        Self {
            color_adjust: false,
            transcode: false,
            global_rotation: false,
            encode_input: Oq101EncodeInput::P010,
            decode_output: Oq101DecodeOutput::HostP010,
            seam_stage: OQ101_AI_COMPOSE_STAGE,
            reframe: None,
            direct_p010_output: false,
        }
    }
}

impl Oq101Bindings {
    /// 建绑定。
    ///
    /// # Errors
    ///
    /// 资源不自洽、colorAdjust 时既没有交接口也没有七张表、或者给了交接口却没开
    /// colorAdjust 时返回 [`ErrorCode::InvalidArgument`]。
    pub fn create(
        configuration: &Oq101Configuration,
        resources: Oq101BindingResources,
        options: Oq101BindingOptions,
    ) -> Result<Arc<Self>> {
        if !resources.valid() {
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "绑定缺网格、遮罩或 texcoord 表，或者两只眼用了同一个相机号",
            ));
        }
        if options.color_adjust
            && resources.compensation_exchange.is_none()
            && resources.compensation_tables.len() != COMPENSATION_TABLE_COUNT
        {
            // 在这里拒绝，不等到第一帧。给了交接口时这里**不能**要求那七张——产品路径上的
            // 表是每帧现算的。
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "colorAdjust 需要七张逐列补偿表或者一个补偿交接口",
            )
            .with("count", resources.compensation_tables.len()));
        }
        if !options.color_adjust && resources.compensation_exchange.is_some() {
            // 给了交接口却没开 colorAdjust：那七张表永远不会被取走，合成那一步也不会做补偿
            // 分析——调用方以为开了颜色补偿，其实没有。
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "给了补偿交接口却没有开 colorAdjust",
            ));
        }
        Ok(Arc::new(Self {
            state: Arc::new(State {
                configuration: *configuration,
                resources,
                geometry_slot: Mutex::new(Oq101FrameGeometrySlot::default()),
                color_adjust: options.color_adjust,
                transcode: options.transcode,
                global_rotation: options.global_rotation,
                encode_input: options.encode_input,
                decode_output: options.decode_output,
                seam_stage: options.seam_stage,
                reframe: options.reframe,
                direct_p010_output: options.direct_p010_output,
                frame: Mutex::new(Oq101FrameParameters::default()),
            }),
        }))
    }

    /// 最近一帧那份**现算的**几何。诊断与对照用：成片上看不出旋转矩阵是哪一个，而"用了
    /// 调用方写的那一份而不是本帧算出来的"正是一处不报错的错法。
    #[must_use]
    pub fn frame_geometry(&self) -> FrameGeometrySnapshot {
        let slot = lock(&self.state.geometry_slot);
        if !slot.filled {
            return FrameGeometrySnapshot::default();
        }
        FrameGeometrySnapshot {
            valid: true,
            sequence: slot.frame.sequence,
            master_row_begin: slot.master_row_begin,
            master_row_end: slot.master_row_end,
            slave_row_begin: slot.slave_row_begin,
            slave_row_end: slot.slave_row_end,
            rotation: slot.rotation,
        }
    }

    /// 写本帧的参数。调用方在提交之前写，所有绑定读同一份。
    ///
    /// # Errors
    ///
    /// 行区间为空或倒序、重叠比例不在 (0,1) 内时返回 [`ErrorCode::InvalidArgument`]。
    pub fn set_frame_parameters(&self, parameters: &Oq101FrameParameters) -> Status {
        if !parameters.valid() {
            return Err(runtime_error(
                ErrorCode::InvalidArgument,
                "本帧参数非法：行区间必须非空且有序，重叠比例必须在(0,1) 内",
            ));
        }
        *lock(&self.state.frame) = *parameters;
        Ok(())
    }

    /// 当前的每帧参数。
    #[must_use]
    pub fn frame_parameters(&self) -> Oq101FrameParameters {
        self.state.frame()
    }

    /// 全部 (stage, 绑定) 对，给 `StageExecutor` 之外的宿主用。
    ///
    /// 所有绑定共享**同一份**状态，所以这张表必须整份取走：只挂其中几个会让计划里剩下的
    /// stage 在第一帧如实失败。计划里没有的 stage 不在表里——判据与图的开关是同一个事实的
    /// 两侧。
    #[must_use]
    pub fn attachments(&self) -> Vec<Oq101Attachment> {
        let shared = &self.state;
        let mut entries: Vec<Oq101Attachment> = Vec::new();
        let mut push = |stage: StageId, binding: Arc<dyn StageBinding>| {
            entries.push(Oq101Attachment { stage, binding });
        };
        // **零拷贝那条入口没有 P010 转换那一步**，所以也没有它的绑定。
        if shared.eyes_from_converted_p010() {
            push(
                OQ101_P010_DECODE_STAGE,
                Arc::new(P010DecodeBinding {
                    state: Arc::clone(shared),
                }),
            );
        }
        push(
            OQ101_PANO_RECT_STAGE,
            Arc::new(PanoRectBinding {
                state: Arc::clone(shared),
            }),
        );
        // **重叠带由别人产出时那四步不在图里**，所以它们的绑定也不挂。
        if shared.seam_stage == OQ101_AI_COMPOSE_STAGE {
            push(
                OQ101_AI_PREPARE_STAGE,
                Arc::new(AiPrepareBinding {
                    state: Arc::clone(shared),
                }),
            );
            push(
                OQ101_AI_MOTION_STAGE,
                Arc::new(AiModelInputsBinding {
                    state: Arc::clone(shared),
                }),
            );
            push(
                OQ101_SEAM_STAGE,
                Arc::new(AiModelInputsBinding {
                    state: Arc::clone(shared),
                }),
            );
            push(
                OQ101_AI_COMPOSE_STAGE,
                Arc::new(AiComposeBinding {
                    state: Arc::clone(shared),
                }),
            );
        }
        if shared.reframe.is_some() {
            push(
                OQ101_DIRECT_REFRAME_STAGE,
                Arc::new(DirectReframeBinding {
                    state: Arc::clone(shared),
                }),
            );
            if shared.transcode && !shared.direct_p010_output {
                let stage = match shared.encode_input {
                    Oq101EncodeInput::Nv12 => OQ101_NV12_ENCODE_STAGE,
                    Oq101EncodeInput::P010 => OQ101_P010_ENCODE_STAGE,
                };
                push(stage, Arc::new(PackEncodeBinding));
            }
        } else {
            push(
                OQ101_CYLINDER_STAGE,
                Arc::new(CylinderBinding {
                    state: Arc::clone(shared),
                }),
            );
            if shared.global_rotation {
                push(
                    OQ101_GLOBAL_ROTATION_STAGE,
                    Arc::new(GlobalRotationBinding {
                        state: Arc::clone(shared),
                    }),
                );
            }
            if shared.transcode {
                // 出口那一步的 StageId 跟着格式走。
                let stage = match shared.encode_input {
                    Oq101EncodeInput::Nv12 => OQ101_NV12_ENCODE_STAGE,
                    Oq101EncodeInput::P010 => OQ101_P010_ENCODE_STAGE,
                };
                push(stage, Arc::new(PackEncodeBinding));
            }
        }
        entries
    }

    /// 把全部绑定挂上。**计划里有的每一步都要挂上**，少一个 `StageExecutor::run` 会如实
    /// 失败而不是跳过。
    ///
    /// # Errors
    ///
    /// 返回 `bind_stage` 的错误，并附上 stage 号。
    pub fn attach_to(&self, executor: &mut StageExecutor) -> Status {
        for entry in self.attachments() {
            executor
                .bind_stage(entry.stage, entry.binding)
                .map_err(|error| error.with("stage", entry.stage.value()))?;
        }
        Ok(())
    }
}
