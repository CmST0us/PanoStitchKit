// SPDX-License-Identifier: LicenseRef-Proprietary

//! `studio.pano_rect`、`studio.cylinder(_cpst)`、`studio.global_rotation` 与 AI
//! 前两步的 **GLES 实现**。
//!
//! 柱面那一个是后补的，而它的缺失是一个具体的洞：板子上的默认图最后一步只有 host 实现，
//! 于是**整条链在最后一步掉回 CPU**——8K 的一张 `RGBA16Float` 全景在 CPU 上光栅，而 GLES 的
//! 柱面着色器早就写好了，只是没有人把它接到 `ComputeProviding` 上。
//!
//! 契约为了能被三个后端都表达，改过两次：
//!
//! 1. 逐像素 remap 表 → 网格 + 遮罩（GPU 走顶点属性，展开成逐像素表正是它要避免的事，8K
//!    时约 0.8 GiB）；
//! 2. R8 遮罩 + 参数块里的 sRGB 标志 → 4 通道遮罩 + 描述符里的 transfer（GL ES 核心没有
//!    单通道 sRGB 格式）。
//!
//! ## 与旧的 `encodePanoRect` 在遮罩采样上有一处已知差异
//!
//! 旧入口里有个 `forceSrgb`：无视 `srgbEncoded`，一律按 sRGB 采样。**这条路径不复制那个
//! 缺陷**：遮罩纹理的内部格式由描述符的 transfer 决定，所以它采样得是对的。两条路因此在
//! 非 sRGB 遮罩上会给出不同结果——这是**有意的**。
//!
//! ## 交出去的面是**行序倒置**的（D-8）
//!
//! GL 的 framebuffer 首行在底部，所以光栅化写出的纹理是自下而上的。便利入口在读回时翻转，
//! 而这条路交出去的是**纹理本身**——`GlesResourceAccess::copy_to_host` 逐行照读，不翻。
//! **接手这里输出的消费者必须知道这一条。**
//!
//! ## 输入可以在 GLES 域，**也可以是 DMA-BUF 的两眼**
//!
//! 后者是板子上真正的输入路径：MPP 解出来的帧就在 DMA-BUF 里，协商方对 `dmabuf → gles`
//! 给出的是 `nativeShare`。**两眼必须同时是 DMA-BUF 或同时是 GLES**：混着来会编译通过而
//! 采样到错误的坐标系，且不报错。遮罩、网格与输出仍然必须在 GLES 域上：这个 adapter 不做
//! 跨域搬运，它只是能**直接采**一块已经协商好可以原生共享的 DMA-BUF。
//!
//! ## 状态与上下文
//!
//! `ComputeProviding` 的方法收 `&self`；缓存、网格槽、导入缓存与 CPU 侧拓扑放在一个互斥量
//! 后面。GLES 上下文是 [`SharedGlesContext`]，与
//! [`create_gles_compensation_statistics`](crate::gles_compensation_statistics::create_gles_compensation_statistics)
//! 共享。加锁顺序固定为"本对象的状态 → 上下文"。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pano_contracts::{
    BufferSurface, ChannelOrder, ComputeProviding, ComputeRequest, GlobalRotation3,
    ImageDescriptor, ImageSurface, ResourceDescriptor, ResourceLease, SampleType, TransferFunction,
    WritableLease,
};
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_interop_dmabuf::{DMABUF_DOMAIN, Image, ImageSource};
use pano_provider_gles::gl_types::{
    GL_FALSE, GL_RGBA16F, GL_RGBA32F, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT, GL_TEXTURE_2D,
    GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_FETCH_BARRIER_BIT, GL_TEXTURE0, GL_WRITE_ONLY, GlBoolean,
    GlEnum, GlInt, GlUint,
};
use pano_provider_gles::kernels::{
    CylinderBindings, CylinderCompensationScalars, CylinderOptions, PanoRectBindings,
    PanoRectGeometry, ResampleFilter, ResampleOptions, ResampleSampling, encode_ai_resample,
    encode_ai_resample_into, encode_cylinder_into, encode_global_rotation_into,
    encode_pano_rect_into,
};
use pano_provider_gles::{
    DmaBufImportCache, GLES_DOMAIN, GlApi, GlesContext, GlesMeshSlot, GlesResourceCache,
    GlesResourcePool, ImportOptions, MASTER_SAMPLER_NAME, MeshTopology, SLAVE_SAMPLER_NAME,
    TextureDescriptor, bind_external_sampling, check_gl_error, external_sampling_source,
    external_sampling_supported,
};

use crate::ai_compute::{AI_MOTION_KERNEL, AI_PREPARE_KERNEL, AiPrepareKernelParameters};
use crate::ai_flow::{AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH};
use crate::compensation_tables::{CompensationTableSlot, cylinder_cpst_image_index};
use crate::host_compute::{
    CYLINDER_CPST_KERNEL, CYLINDER_KERNEL, CylinderCpstKernelParameters, CylinderKernelParameters,
    GLOBAL_ROTATION_KERNEL, GlobalRotationKernelParameters, PANO_RECT_KERNEL,
    PanoRectKernelParameters,
};
use crate::pano_mesh::{PanoMeshTexCoord, build_pano_rect_cpu_grid};

/// 共享的 GLES 上下文。
///
/// C++ 里各个 kernel 适配与统计口都引用同一个 `GlesContext&`；Rust 里编译 program 需要
/// `&mut`，所以它们共同持有这一个互斥量。
pub type SharedGlesContext = Arc<Mutex<GlesContext>>;

/// 鱼眼缩放的 compute 着色器原文（C++ 里 `resizeEyes` 的内联原始字符串）。
const FISHEYE_RESIZE_SHADER: &str = include_str!("../shaders/gles_fisheye_resize.glsl");

/// 七张表各自是不是四通道（Y/Cr/Cb 三个分量）；其余是两通道（master/slave 两路）。
const WIDE_TABLES: [bool; 7] = [true, true, false, false, true, true, false];

// 七张表里空的那一格必须正好是 mean_gray：GLES 这条着色器的绑定表里没有它。
const _: () = assert!(cylinder_cpst_image_index(CompensationTableSlot::MeanGray) == 6);

fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}

fn poisoned() -> Error {
    platform_error(ErrorCode::InternalError, "GLES 配方 kernel 的互斥量已中毒")
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex.lock().map_err(|_| poisoned())
}

fn is_bgra8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.channels == ChannelOrder::Bgra
        && descriptor.bits_per_sample == 8
        && descriptor.has_alpha
}

fn is_rgba16_float(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Float16
        && descriptor.channels == ChannelOrder::Rgba
        && descriptor.bits_per_sample == 16
}

/// 与 host / Metal **逐条相同**的遮罩判据。三边不一致就等于同一个契约有三种解释。
fn is_mask(descriptor: &ImageDescriptor) -> bool {
    if descriptor.sample != SampleType::Unorm8 || descriptor.bits_per_sample != 8 {
        return false;
    }
    if descriptor.channels != ChannelOrder::Rgba && descriptor.channels != ChannelOrder::Bgra {
        return false;
    }
    descriptor.color.transfer == TransferFunction::SRgb
        || descriptor.color.transfer == TransferFunction::Linear
}

/// 与 host 那份 AI 适配**逐条相同**的判据。
fn is_seam(descriptor: &ImageDescriptor) -> bool {
    if descriptor.sample != SampleType::Unorm8
        || descriptor.bits_per_sample != 8
        || !descriptor.has_alpha
    {
        return false;
    }
    descriptor.channels == ChannelOrder::Bgra || descriptor.channels == ChannelOrder::Rgba
}

fn is_model_input(descriptor: &ImageDescriptor) -> bool {
    descriptor.width as usize == AI_FLOW_INPUT_WIDTH
        && descriptor.height as usize == AI_FLOW_INPUT_HEIGHT
        && descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && descriptor.channels == ChannelOrder::Rgba
}

fn is_rgba8(descriptor: &ImageDescriptor) -> bool {
    descriptor.sample == SampleType::Unorm8
        && descriptor.bits_per_sample == 8
        && descriptor.channels == ChannelOrder::Rgba
}

fn decode<T>(parameters: &[u8], decode: impl FnOnce(&[u8]) -> Option<T>) -> Result<T> {
    decode(parameters).ok_or_else(|| {
        platform_error(
            ErrorCode::InvalidArgument,
            "参数块的字节数与 kernel 约定不符",
        )
    })
}

/// 级联的二分降采样的结果：最后一级的纹理，以及它是否上下倒置。
///
/// **倒置这一位必须跟着传下去**：中间那几张按旧实现的约定倒置存，下一次调用用
/// `source_flipped` 抵消；丢掉它会让最后那次高斯采反，而画面只是上下颠倒。
#[derive(Clone, Copy)]
struct CascadeResult {
    texture: GlUint,
    flipped: bool,
}

/// 互斥量后面的那一份：GL 对象缓存、网格槽、导入缓存与 CPU 侧拓扑。
struct GlesComputeState {
    cache: GlesResourceCache,
    // The two passes consume the same immutable GLES leases, in opposite binding order.
    resized_eyes: Option<([ResourceDescriptor; 2], [GlUint; 2])>,
    mesh_slot: GlesMeshSlot,
    imports: DmaBufImportCache,
    positions: Vec<f32>,
    indices: Vec<u32>,
    topology_width: u32,
    topology_height: u32,
    topology_builds: usize,
}

impl GlesComputeState {
    /// 拓扑只由网格尺寸决定，尺寸没变就不重新生成。每帧重建一次 8K 网格的顶点与索引是
    /// 白付的 CPU 与带宽。
    fn ensure_topology(&mut self, mesh_width: u32, mesh_height: u32) -> Status {
        if mesh_width == self.topology_width
            && mesh_height == self.topology_height
            && !self.positions.is_empty()
        {
            return Ok(());
        }
        let grid = build_pano_rect_cpu_grid(mesh_width as usize, mesh_height as usize)?;
        // C++ 把 float4 顶点数组按 float 重新解释；这里显式展开成同一串 float。
        self.positions = grid
            .vertices
            .iter()
            .flat_map(|vertex| [vertex.x, vertex.y, vertex.z, vertex.w])
            .collect();
        self.indices = grid.indices;
        self.topology_width = mesh_width;
        self.topology_height = mesh_height;
        self.topology_builds += 1;
        Ok(())
    }

    /// 准备拓扑并把两眼的设备 UV 绑到网格槽上。
    fn bind_mesh(
        &mut self,
        mesh_width: u32,
        mesh_height: u32,
        with_model_uv: bool,
        master_uv: GlUint,
        slave_uv: GlUint,
    ) -> Status {
        self.ensure_topology(mesh_width, mesh_height)?;
        let topology = MeshTopology {
            width: mesh_width as usize,
            height: mesh_height as usize,
            positions: &self.positions,
            indices: &self.indices,
        };
        self.mesh_slot
            .bind_device_uv(&topology, with_model_uv, master_uv, slave_uv)
    }
}

/// `studio.pano_rect`、`studio.cylinder(_cpst)`、`studio.global_rotation`、
/// `studio.ai_prepare` 与 `studio.ai_motion` 的 GLES 实现。
///
/// `studio.ai_compose` 的跨帧时序和补偿求解由会话持有。NVIDIA 上该会话把 warp、统计和融合交给 GLES。
pub struct StudioGlesCompute {
    context: SharedGlesContext,
    api: Arc<GlApi>,
    max_texture_size: usize,
    pool: Arc<GlesResourcePool>,
    // 可以为空：为空就是"这条 adapter 不收 DMA-BUF"。
    dma_buf_source: Option<Arc<dyn ImageSource>>,
    fisheye_size: u32,
    state: Mutex<GlesComputeState>,
    host_input: Option<Arc<dyn pano_contracts::ResourceAccess>>,
    dispatches: AtomicUsize,
}

impl core::fmt::Debug for StudioGlesCompute {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudioGlesCompute")
            .field("fisheye_size", &self.fisheye_size)
            .field("dma_buf", &self.dma_buf_source.is_some())
            .field("dispatches", &self.dispatch_count())
            .finish_non_exhaustive()
    }
}

impl StudioGlesCompute {
    /// 建一份适配。
    ///
    /// `dma_buf_source` 是带 DMA-BUF 的那一版：两眼可以直接是解码器的缓冲。收的是
    /// [`ImageSource`] 而**不是**某个具体的池：它只需要"把租约的描述符换成原生 [`Image`]"。
    /// 写成具体池的那一刻，**解码器的帧就进不去了**——那些缓冲不是我们分配的。为 `None`
    /// 等于声明"这条 adapter 不收 DMA-BUF"，那时 DMA-BUF 的输入会被如实拒绝而不是悄悄走
    /// 一条主机搬运。
    ///
    /// `fisheye_size` 非零时两眼先缩到 `fisheye_size`² 的 `RGBA16Float` 再采（降精度导出
    /// 那条路），为零时不缩。
    ///
    /// C++ 的构造函数不会失败；Rust 里缓存与网格槽要在构造时拿到入口表，所以上下文必须
    /// 已经初始化。
    ///
    /// # Errors
    ///
    /// 上下文未就绪返回 [`ErrorCode::NotReady`]；互斥量中毒返回
    /// [`ErrorCode::InternalError`]。
    pub fn create(
        context: SharedGlesContext,
        pool: Arc<GlesResourcePool>,
        dma_buf_source: Option<Arc<dyn ImageSource>>,
        fisheye_size: u32,
    ) -> Result<Self> {
        let (api, imports, max_texture_size) = {
            let guard = lock(&context)?;
            (
                guard.loaded_api()?,
                DmaBufImportCache::new(&guard),
                guard.device_info().max_texture_size,
            )
        };
        Ok(Self {
            state: Mutex::new(GlesComputeState {
                cache: GlesResourceCache::new(Arc::clone(&api)),
                resized_eyes: None,
                mesh_slot: GlesMeshSlot::new(Arc::clone(&api)),
                imports,
                positions: Vec::new(),
                indices: Vec::new(),
                topology_width: 0,
                topology_height: 0,
                topology_builds: 0,
            }),
            context,
            api,
            max_texture_size,
            pool,
            dma_buf_source,
            fisheye_size,
            host_input: None,
            dispatches: AtomicUsize::new(0),
        })
    }

    /// 在主机 P010 解码入口启用紧凑平面上传。
    pub fn with_host_input(mut self, access: Arc<dyn pano_contracts::ResourceAccess>) -> Self {
        self.host_input = Some(access);
        self
    }

    fn decode_host_eyes(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        use crate::host_compute::{P010DecodeKernelParameters, is_p010, plane_words};
        use pano_contracts::{ConstP010Image, ConstPlaneView};
        let params = decode(parameters, P010DecodeKernelParameters::from_bytes)?;
        let access = self
            .host_input
            .as_ref()
            .ok_or_else(|| platform_error(ErrorCode::Unsupported, "没有主机映射口"))?;
        let mut context = lock(&self.context)?;
        let mut state = lock(&self.state)?;
        for (image, output) in images.iter().zip(outputs.iter()) {
            let d = image.descriptor();
            if image.domain() != pano_contracts::domains::HOST
                || !is_p010(d)
                || (d.width, d.height) != (params.width, params.height)
                || (d.width, d.height) != (request.output.width, request.output.height)
            {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "GLES P010 输入格式或尺寸不符",
                ));
            }
            let view = access.map_read(image)?;
            let plane = |index, rows| -> Result<ConstPlaneView<'_>> {
                let (data, row_stride_bytes) =
                    plane_words(view.as_ref(), index, rows, d.width as usize * 2)?;
                Ok(ConstPlaneView {
                    data,
                    row_stride_bytes,
                })
            };
            let input = ConstP010Image {
                width: d.width,
                height: d.height,
                luma: plane(0, d.height as usize)?,
                chroma: plane(1, d.height as usize / 2)?,
            };
            pano_provider_gles::kernels::p010_convert::upload_p010_into_with_parameters(
                &mut context,
                &mut state.cache,
                "studio.decode",
                &input,
                self.output_texture(output)?,
                &pano_contracts::ycbcr_parameters(d.color, d.bits_per_sample),
            )?;
        }
        let fence = context.publish_completion()?;
        outputs
            .iter_mut()
            .map(|o| core::mem::take(o).publish(fence.clone()))
            .collect()
    }

    /// 成功派发的次数。
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.dispatches.load(Ordering::Relaxed)
    }

    fn state_snapshot(&self) -> MutexGuard<'_, GlesComputeState> {
        // 只读计数：中毒时仍然读得出最后一次写下的值。
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// VAO 与槽自有缓冲重建了几次。
    #[must_use]
    pub fn topology_generation(&self) -> u64 {
        self.state_snapshot().mesh_slot.generation()
    }

    /// **CPU 侧**的网格拓扑生成了几次。
    ///
    /// 与 [`Self::topology_generation`] 是两回事：拓扑每次都生成而 VAO 不重建，那个计数
    /// 完全看不出来——8K 网格的顶点与索引每帧算一遍是实打实的 CPU 开销。
    #[must_use]
    pub fn topology_build_count(&self) -> usize {
        self.state_snapshot().topology_builds
    }

    /// 真的做过几次 EGL 导入。**它是"零拷贝真的发生了"的唯一证据**：一条悄悄经过主机
    /// 内存的路径同样跑得出图。
    #[must_use]
    pub fn dma_buf_import_count(&self) -> usize {
        self.state_snapshot().imports.import_count()
    }

    /// 导入缓存命中几次。同一块分配连续几帧不该重复导入——导入很贵。
    #[must_use]
    pub fn dma_buf_import_hit_count(&self) -> usize {
        self.state_snapshot().imports.hit_count()
    }

    fn texture_for(&self, surface: &ImageSurface) -> Result<GlUint> {
        self.pool.texture_for(surface.lease().descriptor())
    }

    fn output_texture(&self, lease: &WritableLease) -> Result<GlUint> {
        self.pool.texture_for(lease.descriptor())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "与 C++ 的 resizeEyes 逐项对应，另加两份显式借用的状态"
    )]
    fn resize_eyes(
        &self,
        state: &mut GlesComputeState,
        context: &mut GlesContext,
        master: GlUint,
        slave: GlUint,
        master_image: Option<&Image>,
        slave_image: Option<&Image>,
        inputs: [&ImageSurface; 2],
    ) -> Result<[GlUint; 2]> {
        let _profile = ProfileScope::new("ordinary.fisheye_resize");
        let size = self.fisheye_size;
        if !(256..=8192).contains(&size)
            || size as usize > self.max_texture_size
            || master == 0
            || slave == 0
            || master_image.is_some() != slave_image.is_some()
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid fisheye resize",
            ));
        }
        let external = master_image.is_some();
        // Both pooled sources already have RGBA16F storage and linear/clamp samplers.
        // An equal-size resize samples their texel centers without changing the image.
        if !external
            && inputs.iter().all(|eye| {
                let d = eye.descriptor();
                d.width == size && d.height == size
            })
        {
            return Ok([master, slave]);
        }
        let key = (!external).then(|| inputs.map(|image| image.lease().descriptor().clone()));
        if let (Some(ids), Some((cached, textures))) = (&key, &state.resized_eyes)
            && ids == cached
        {
            return Ok(*textures);
        }
        let api = &self.api;
        if external && !external_sampling_supported(api) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "External GLES resize unavailable",
            ));
        }
        let source = if external {
            external_sampling_source(FISHEYE_RESIZE_SHADER)?
        } else {
            FISHEYE_RESIZE_SHADER.to_owned()
        };
        let program = context.compute_program(
            if external {
                "fisheye.resize.external"
            } else {
                "fisheye.resize"
            },
            &source,
        )?;
        let mut output = [0; 2];
        state.resized_eyes = None;
        for (eye, texture) in output.iter_mut().enumerate() {
            *texture = state
                .cache
                .texture(
                    &format!("fisheye.resized{eye}"),
                    &TextureDescriptor {
                        internal_format: GL_RGBA16F,
                        width: size as usize,
                        height: size as usize,
                        linear_filter: true,
                    },
                )?
                .object;
        }
        // 取缓存纹理会绑定纹理。两张输出都分配完（包括首帧与尺寸变化）之后才绑两个源。
        api.use_program(program);
        let sources = [
            (master, master_image, MASTER_SAMPLER_NAME),
            (slave, slave_image, SLAVE_SAMPLER_NAME),
        ];
        for (eye, (texture, image, name)) in sources.into_iter().enumerate() {
            api.active_texture(GL_TEXTURE0 + eye as GlEnum);
            api.bind_texture(
                if external {
                    GL_TEXTURE_EXTERNAL_OES
                } else {
                    GL_TEXTURE_2D
                },
                texture,
            );
            api.uniform_1i(api.get_uniform_location(program, name), eye as GlInt);
            if let Some(image) = image {
                bind_external_sampling(api, program, name, image)?;
            }
            api.bind_image_texture(
                eye as GlUint,
                output[eye],
                0,
                GL_FALSE as GlBoolean,
                0,
                GL_WRITE_ONLY,
                GL_RGBA16F,
            );
        }
        api.uniform_2ui(api.get_uniform_location(program, "size"), size, size);
        // The previous draw may still be sampling this pair when it is reused.
        api.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        api.dispatch_compute(size.div_ceil(16), size.div_ceil(16), 1);
        api.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        check_gl_error(api, "Fish-eye resize")?;
        state.resized_eyes = key.map(|ids| (ids, output));
        Ok(output)
    }

    /// 两眼走 EGL 导入。`retain_allocation` 为真：缓存自己 dup 一份 fd 并按**分配身份**
    /// 匹配，于是同一块分配跨帧不重复导入而又不拖住分配器。
    fn import_eyes(
        &self,
        state: &mut GlesComputeState,
        images: [&ImageSurface; 2],
        slots: [&str; 2],
    ) -> Result<([Image; 2], [GlUint; 2])> {
        let Some(source) = &self.dma_buf_source else {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "收到 DMA-BUF 的两眼，但这个适配没有 ImageSource——外来的 fd 换不成原生 Image",
            ));
        };
        let first = source.image_for(images[0].lease().descriptor())?;
        let second = source.image_for(images[1].lease().descriptor())?;
        let mut options = ImportOptions {
            color: images[0].descriptor().color,
            retain_allocation: true,
            ..ImportOptions::default()
        };
        let first_texture = state.imports.import(slots[0], &first, &options)?.texture;
        options.color = images[1].descriptor().color;
        let second_texture = state.imports.import(slots[1], &second, &options)?.texture;
        Ok(([first, second], [first_texture, second_texture]))
    }

    /// 级联的二分降采样，与旧实现那一段一字不差：`h > 96*4` 时每轮宽高各减半，直到
    /// `h < 96*4`。
    ///
    /// **采样方式是 `Native`（驱动的 `texture()`），不是定点那条。** 旧实现 GLES 的产品级联
    /// 每一次都传 `native=true`。**中间那几张仍然按旧实现的约定倒置存**，下一次调用用
    /// `source_flipped` 抵消；自上而下只在**最后一次写回**时出现。没有级联时返回入参
    /// （自上而下，因为 D-8 之后 GLES 域如此）。
    fn encode_ai_cascade(
        state: &mut GlesComputeState,
        context: &mut GlesContext,
        source: GlUint,
        width: usize,
        height: usize,
        prefix: &str,
    ) -> Result<CascadeResult> {
        let mut result = CascadeResult {
            texture: source,
            flipped: false,
        };
        let mut w = width;
        let mut h = height;
        if h > AI_FLOW_INPUT_HEIGHT * 4 {
            let mut level = 0_u32;
            loop {
                w /= 2;
                h /= 2;
                if w == 0 || h == 0 {
                    return Err(platform_error(
                        ErrorCode::Unsupported,
                        "AI 二分预处理产生了空纹理",
                    ));
                }
                let options = ResampleOptions {
                    filter: ResampleFilter::LinearHalf,
                    sampling: ResampleSampling::Native,
                    source_flipped: result.flipped,
                    flip_output: true,
                    ..ResampleOptions::default()
                };
                let next = encode_ai_resample(
                    context,
                    &mut state.cache,
                    result.texture,
                    w,
                    h,
                    &options,
                    &format!("{prefix}.cascade.{level}"),
                )?;
                level += 1;
                result = CascadeResult {
                    texture: next,
                    flipped: true,
                };
                if h < AI_FLOW_INPUT_HEIGHT * 4 {
                    break;
                }
            }
        }
        Ok(result)
    }

    fn encode_resample_into(
        context: &mut GlesContext,
        target: GlUint,
        source: GlUint,
        source_flipped: bool,
        width: usize,
        height: usize,
        filter: ResampleFilter,
    ) -> Status {
        let options = ResampleOptions {
            filter,
            sampling: ResampleSampling::Native,
            source_flipped,
            // stage 交出去的面在 GLES 域上自上而下（D-8）。
            flip_output: false,
            ..ResampleOptions::default()
        };
        encode_ai_resample_into(context, target, source, width, height, &options)
    }

    fn submit_ai_prepare(
        &self,
        state: &mut GlesComputeState,
        context: &mut GlesContext,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode(parameters, AiPrepareKernelParameters::from_bytes)?;
        // **这条路没有那个开关的实现。** 接受 1 然后忽略它，等于交出一份没有做那一步的
        // 结果而不报错。
        if params.filter_vertical_alpha_edges != 0 {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "GLES 这条 AI 降采样没有 filterVerticalAlphaEdges 的实现（产品默认关闭）",
            ));
        }
        if !is_seam(images[0].descriptor()) || !is_seam(images[1].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "AI 降采样的两张输入必须是带 alpha 的 8 位 seam",
            ));
        }
        if images[0].descriptor().width != images[1].descriptor().width
            || images[0].descriptor().height != images[1].descriptor().height
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "两张 seam 的尺寸必须一致",
            ));
        }
        self.render_ai_eyes(context, outputs, |context, eye, target| {
            let source = self.texture_for(&images[eye])?;
            let prefix = format!("studio.ai.prepare.{eye}");
            let cascaded = Self::encode_ai_cascade(
                state,
                context,
                source,
                images[eye].descriptor().width as usize,
                images[eye].descriptor().height as usize,
                &prefix,
            )?;
            // 级联之后到模型尺寸是**一次 5×5 高斯**，与旧实现那一步一字不差。
            Self::encode_resample_into(
                context,
                target,
                cascaded.texture,
                cascaded.flipped,
                request.output.width as usize,
                request.output.height as usize,
                ResampleFilter::GaussianSigma15,
            )
        })
    }

    fn submit_ai_motion(
        &self,
        context: &mut GlesContext,
        request: &ComputeRequest,
        images: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !is_model_input(images[0].descriptor()) || !is_model_input(images[1].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "motion 这一步收的是模型输入，不是 seam",
            ));
        }
        self.render_ai_eyes(context, outputs, |context, eye, target| {
            let source = self.texture_for(&images[eye])?;
            // motion 图完全由模型图决定：同一个 5×5 高斯，换一个目标尺寸。
            //
            // **这一步的源是已发布的模型面，自上而下**，而旧实现那一步的源是倒置的模型纹理
            // 配 `sourceFlipped=true`。两者算出同一幅图，但纹素下标互为镜像——只在采样落在
            // 半整数上时逐位相同。产品是 96 → 48（整数倍），所以相同。
            Self::encode_resample_into(
                context,
                target,
                source,
                false,
                request.output.width as usize,
                request.output.height as usize,
                ResampleFilter::GaussianSigma15,
            )
        })
    }

    // Both eye textures are consumed together. A single fence covers both ordered dispatches.
    fn render_ai_eyes(
        &self,
        context: &mut GlesContext,
        outputs: &mut [WritableLease],
        mut render: impl FnMut(&mut GlesContext, usize, GlUint) -> Status,
    ) -> Result<Vec<ResourceLease>> {
        for (eye, output) in outputs.iter().enumerate() {
            let result = self
                .output_texture(output)
                .and_then(|target| render(context, eye, target));
            if let Err(error) = result {
                self.api.finish();
                return Err(error);
            }
        }
        let completion = context
            .publish_completion()
            .inspect_err(|_| self.api.finish())?;
        let published = outputs
            .iter_mut()
            .map(|output| core::mem::take(output).publish(completion.clone()))
            .collect::<Result<Vec<_>>>()?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }

    fn submit_global_rotation(
        &self,
        context: &mut GlesContext,
        request: &ComputeRequest,
        images: &[ImageSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let params = decode(parameters, GlobalRotationKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "全局旋转的参数尺寸与输出描述不一致",
            ));
        }
        if !is_rgba16_float(images[0].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "全局旋转的输入必须是 RGBA16Float",
            ));
        }
        // **输入输出都已经是 GL 纹理。** 走便利入口会让它们从主机字节再走一遍。
        let source = self.texture_for(&images[0])?;
        let target = self.output_texture(&outputs[0])?;
        let rotation = GlobalRotation3 {
            values: params.row_major,
        };
        encode_global_rotation_into(
            context,
            target,
            source,
            &rotation,
            params.output_width as usize,
            params.output_height as usize,
        )?;
        // 与 PanoRect / Cylinder 同理：发布**真的**完成信号。
        let completion = context.publish_completion()?;
        let lease = core::mem::take(&mut outputs[0]).publish(completion)?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![lease])
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "ComputeProviding::submit 的五个参数加两份显式借用的状态"
    )]
    fn submit_pano_rect(
        &self,
        state: &mut GlesComputeState,
        context: &mut GlesContext,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        // GLES 的两眼是 RGBA16Float；DMA-BUF 的两眼是解码器给的原生格式，由导入器绑成外部
        // 纹理。两者不是同一个判据。
        let external_eyes = images[0].domain() == DMABUF_DOMAIN;
        if !external_eyes
            && (!is_rgba16_float(images[0].descriptor())
                || !is_rgba16_float(images[1].descriptor()))
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect 的两眼输入（GLES 域）必须是 RGBA16Float",
            ));
        }
        if !is_mask(images[2].descriptor()) || !is_mask(images[3].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "PanoRect 的两张遮罩必须是 4 通道 8 位，且显式标明 sRGB 或线性编码",
            ));
        }
        let params = decode(parameters, PanoRectKernelParameters::from_bytes)?;
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        if params.mesh_width == 0 || params.mesh_height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的网格尺寸不能为零",
            ));
        }
        validate_mesh_buffers(buffers, params.mesh_width, params.mesh_height)?;

        let master_uv = self.pool.buffer_for(buffers[0].lease().descriptor())?;
        let slave_uv = self.pool.buffer_for(buffers[1].lease().descriptor())?;
        state.bind_mesh(
            params.mesh_width,
            params.mesh_height,
            false,
            master_uv,
            slave_uv,
        )?;

        let imported = if external_eyes {
            Some(self.import_eyes(
                state,
                [&images[0], &images[1]],
                ["studio.pano_rect.master", "studio.pano_rect.slave"],
            )?)
        } else {
            None
        };
        let mut bindings = PanoRectBindings::default();
        if let Some(([master_image, slave_image], [master, slave])) = &imported {
            bindings.master_texture = *master;
            bindings.slave_texture = *slave;
            bindings.external = true;
            bindings.master_image = Some(master_image);
            bindings.slave_image = Some(slave_image);
        } else {
            bindings.master_texture = self.texture_for(&images[0])?;
            bindings.slave_texture = self.texture_for(&images[1])?;
        }
        if self.fisheye_size != 0 {
            let resized = self.resize_eyes(
                state,
                context,
                bindings.master_texture,
                bindings.slave_texture,
                bindings.master_image,
                bindings.slave_image,
                [&images[0], &images[1]],
            )?;
            bindings.master_texture = resized[0];
            bindings.slave_texture = resized[1];
            bindings.external = false;
            bindings.master_image = None;
            bindings.slave_image = None;
        }
        bindings.master_mask = self.texture_for(&images[2])?;
        bindings.slave_mask = self.texture_for(&images[3])?;
        // **顺序按 camera 序号**：outputs[0] = lower = master = camera 0。
        // `PanoRectBindings` 的字段名是 upper/lower，两处顺序不同是有意的。
        bindings.lower = self.output_texture(&outputs[0])?;
        bindings.upper = self.output_texture(&outputs[1])?;
        bindings.framebuffer = state.cache.framebuffer("studio.pano_rect.render")?;

        // 见 `PanoRectKernelParameters::panorama_height`：光栅坐标按**全幅**算，只渲染
        // [first_row, first_row + 输出面高度) 这几行。
        let geometry = PanoRectGeometry {
            output_width: params.output_width as usize,
            output_height: if params.panorama_height != 0 {
                params.panorama_height as usize
            } else {
                params.output_height as usize
            },
            first_row: params.first_row as usize,
            row_count: params.output_height as usize,
        };
        if geometry.first_row + geometry.row_count > geometry.output_height {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "PanoRect 的带子越出全幅光栅",
            ));
        }
        encode_pano_rect_into(context, &state.mesh_slot, &bindings, &geometry)?;

        // 同一个 fence 交给两张 MRT：它们是同一次绘制的两个附件，就绪时刻相同。
        let completion = context.publish_completion()?;
        let mut published = Vec::with_capacity(outputs.len());
        for output in outputs.iter_mut() {
            published.push(core::mem::take(output).publish(completion.clone())?);
        }
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "ComputeProviding::submit 的五个参数加两份显式借用的状态"
    )]
    fn submit_cylinder(
        &self,
        state: &mut GlesComputeState,
        context: &mut GlesContext,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        let cpst = request.kernel == CYLINDER_CPST_KERNEL;
        // 顺序：slave 原图、master 原图、AI seam，然后七张逐列补偿表。**与 PanoRect 相反**
        // ——柱面 framebuffer 顶部用 slave/Camera01。两眼的判据与 PanoRect 逐字相同。
        let external_eyes = images[0].domain() == DMABUF_DOMAIN;
        if !external_eyes
            && (!is_rgba16_float(images[0].descriptor())
                || !is_rgba16_float(images[1].descriptor()))
        {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Cylinder 的两眼原图（GLES 域）必须是 RGBA16Float",
            ));
        }
        if external_eyes && images[1].domain() != DMABUF_DOMAIN {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "两眼必须同域：一只 DMA-BUF 一只 GLES 采不到同一个坐标系",
            ));
        }
        if external_eyes && self.dma_buf_source.is_none() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "收到 DMA-BUF 的两眼，但这个适配没有 ImageSource——外来的 fd 换不成原生 Image",
            ));
        }
        if !is_bgra8(images[2].descriptor()) {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "Cylinder 的 seam 输入必须是 BGRA8",
            ));
        }
        // 七张表：一行高的 float32。四通道的三个分量装 Y/Cr/Cb，两通道的装 master/slave
        // 两路——与 host 和 Metal 两侧逐条相同的判据。
        if cpst {
            for (table, wide) in WIDE_TABLES.iter().enumerate() {
                let descriptor = images[3 + table].descriptor();
                if descriptor.height != 1
                    || descriptor.width == 0
                    || descriptor.sample != SampleType::Float32
                    || descriptor.bits_per_sample != 32
                {
                    return Err(platform_error(
                        ErrorCode::IncompatibleSurface,
                        "逐列补偿表必须是一行高的 float32",
                    ));
                }
                let expected = if *wide {
                    ChannelOrder::Rgba
                } else {
                    ChannelOrder::Rg
                };
                if descriptor.channels != expected {
                    return Err(platform_error(
                        ErrorCode::IncompatibleSurface,
                        "逐列补偿表的通道数与它承载的分量数不符",
                    ));
                }
            }
        }

        let params = if cpst {
            decode(parameters, CylinderCpstKernelParameters::from_bytes)?
        } else {
            let plain = decode(parameters, CylinderKernelParameters::from_bytes)?;
            if plain.effect_texture_height < 0 {
                return Err(platform_error(
                    ErrorCode::InvalidArgument,
                    "Cylinder effect texture height must not be negative",
                ));
            }
            CylinderCpstKernelParameters {
                output_width: plain.output_width,
                output_height: plain.output_height,
                mesh_width: plain.mesh_width,
                mesh_height: plain.mesh_height,
                stitch_width: plain.stitch_width,
                texture_scale: 1.0,
                cpst_source_height: images[0].descriptor().height as i32,
                ..CylinderCpstKernelParameters::default()
            }
        };
        if params.output_width != request.output.width
            || params.output_height != request.output.height
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的输出尺寸与请求的输出描述不一致",
            ));
        }
        if params.mesh_width == 0 || params.mesh_height == 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "参数块里的网格尺寸不能为零",
            ));
        }
        // **因子表的宽度必须等于 seam 的宽度。** 着色器把因子的列索引直接当 seam 的列索引
        // 用；错位不报错，只会让接缝处颜色整体偏移。
        if cpst && images[3].descriptor().width != images[2].descriptor().width {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "CPST 因子表的宽度必须等于 seam 宽度",
            ));
        }
        if params.cpst_source_height <= 0 {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "CPST 的源图高度必须为正",
            ));
        }
        // **GLES 这条链没有纹理缩放的产品用途。** 与 host 取同一条：产品就是 1。
        if params.texture_scale != 1.0 {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "GLES 的柱面实现只接 textureScale == 1",
            ));
        }
        validate_mesh_buffers(buffers, params.mesh_width, params.mesh_height)?;

        let master_uv = self.pool.buffer_for(buffers[0].lease().descriptor())?;
        let slave_uv = self.pool.buffer_for(buffers[1].lease().descriptor())?;
        // **必须带 model UV**：柱面的顶点着色器取 attribute 3。PanoRect 那条不取，所以这两
        // 条路在同一个槽上会各自重建 VAO。
        state.bind_mesh(
            params.mesh_width,
            params.mesh_height,
            true,
            master_uv,
            slave_uv,
        )?;

        // 两眼在 DMA-BUF 域上时走 EGL 导入，其余（seam 与七张表）照样从池里取。**导入槽名
        // 与 PanoRect 那一对不同**：同一帧里两步各导一次同一块分配，共用槽名会让后一次把
        // 前一次的导入顶掉。顺序按柱面的绑定顺序：images[0] 是 slave、images[1] 是 master。
        let imported = if external_eyes {
            Some(self.import_eyes(
                state,
                [&images[0], &images[1]],
                ["studio.cylinder.slave", "studio.cylinder.master"],
            )?)
        } else {
            None
        };
        let mut bindings = CylinderBindings::default();
        if let Some(([slave_image, master_image], [slave, master])) = &imported {
            bindings.slave_texture = *slave;
            bindings.master_texture = *master;
            bindings.external = true;
            bindings.slave_image = Some(slave_image);
            bindings.master_image = Some(master_image);
        }
        // **这七张表本来就是 GL 纹理。** 走便利入口会让它们从主机字节再上传一遍。
        //
        // **mean_gray（images[6]）那一格不绑。** 它在契约里占一个输入位，但 GLES 这条着色器
        // 的绑定表里没有它。表里少一格而按下标走，后面每一张都会错位一位——而错位不报错。
        let first_pooled = if external_eyes { 2 } else { 0 };
        let last = if cpst { 10 } else { 3 };
        for (index, image) in images.iter().enumerate().take(last).skip(first_pooled) {
            let slot = match index {
                0 => &mut bindings.slave_texture,
                1 => &mut bindings.master_texture,
                2 => &mut bindings.seam_texture,
                3 => &mut bindings.factor00,
                4 => &mut bindings.factor01,
                5 => &mut bindings.alpha,
                7 => &mut bindings.edge_factor00,
                8 => &mut bindings.edge_factor01,
                9 => &mut bindings.edge_alpha,
                _ => continue,
            };
            *slot = self.texture_for(image)?;
        }
        if self.fisheye_size != 0 {
            let resized = self.resize_eyes(
                state,
                context,
                bindings.master_texture,
                bindings.slave_texture,
                bindings.master_image,
                bindings.slave_image,
                [&images[1], &images[0]],
            )?;
            bindings.master_texture = resized[0];
            bindings.slave_texture = resized[1];
            bindings.external = false;
            bindings.master_image = None;
            bindings.slave_image = None;
        }
        bindings.target = self.output_texture(&outputs[0])?;
        bindings.framebuffer = state.cache.framebuffer("studio.cylinder_cpst.render")?;

        let options = CylinderOptions {
            stitch_width: params.stitch_width,
            texture_scale: params.texture_scale,
            source_height: params.cpst_source_height as f32,
        };
        let mut scalars = CylinderCompensationScalars::default();
        if cpst {
            scalars.ext_alpha_height = params.ext_alpha_height;
            scalars.edge_ext_alpha_height = params.edge_ext_alpha_height;
            // 宽度取自常驻表的描述符，不取自参数字节。
            let width = |slot: CompensationTableSlot| {
                images[cylinder_cpst_image_index(slot) as usize]
                    .descriptor()
                    .width as usize
            };
            scalars.factor_width = width(CompensationTableSlot::Factor00);
            scalars.alpha_width = width(CompensationTableSlot::Alpha);
            scalars.edge_factor_width = width(CompensationTableSlot::EdgeFactor00);
            scalars.edge_alpha_width = width(CompensationTableSlot::EdgeAlpha);
        } else {
            // 两个补偿区域都关着。着色器那几条分支不会跑，但 GLES 仍要求采样器绑定完整。
            let placeholder = state
                .cache
                .texture(
                    "studio.cylinder.plain.placeholder",
                    &TextureDescriptor {
                        internal_format: GL_RGBA32F,
                        width: 1,
                        height: 1,
                        linear_filter: false,
                    },
                )?
                .object;
            bindings.factor00 = placeholder;
            bindings.factor01 = placeholder;
            bindings.alpha = placeholder;
            bindings.edge_factor00 = placeholder;
            bindings.edge_factor01 = placeholder;
            bindings.edge_alpha = placeholder;
            scalars.factor_width = 1;
        }

        encode_cylinder_into(
            context,
            &state.mesh_slot,
            &bindings,
            &options,
            &scalars,
            params.output_width as usize,
            params.output_height as usize,
        )?;
        // 与 PanoRect 那一侧同理：发布**真的**完成信号。
        let completion = context.publish_completion()?;
        let lease = core::mem::take(&mut outputs[0]).publish(completion)?;
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(vec![lease])
    }
}

/// 网格缓冲的元素跨度与点数必须与参数块里的网格一致。
fn validate_mesh_buffers(buffers: &[BufferSurface], mesh_width: u32, mesh_height: u32) -> Status {
    let points = mesh_width as usize * mesh_height as usize;
    for buffer in buffers {
        if buffer.descriptor().element_stride as usize != size_of::<PanoMeshTexCoord>() {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "网格缓冲的元素跨度与 PanoMeshTexCoord 不符",
            ));
        }
        if buffer.descriptor().element_count() != points {
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                "网格缓冲的元素数与网格尺寸不符",
            ));
        }
    }
    Ok(())
}

impl ComputeProviding for StudioGlesCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        if !request.output.valid() {
            return false;
        }
        let kernel = request.kernel.as_str();
        match kernel {
            crate::host_compute::P010_DECODE_KERNEL => {
                self.host_input.is_some()
                    && request.image_input_count == 2
                    && request.buffer_input_count == 0
                    && request.output_count == 2
                    && is_rgba16_float(&request.output)
                    && request.parameter_bytes
                        == crate::host_compute::P010DecodeKernelParameters::BYTES
            }
            PANO_RECT_KERNEL => {
                request.image_input_count == 4
                    && request.buffer_input_count == 2
                    && request.output_count == 2
                    && request.parameter_bytes == PanoRectKernelParameters::BYTES
                    && is_bgra8(&request.output)
            }
            CYLINDER_KERNEL => {
                request.image_input_count == 3
                    && request.buffer_input_count == 2
                    && request.output_count == 1
                    && request.parameter_bytes == CylinderKernelParameters::BYTES
                    && is_rgba16_float(&request.output)
            }
            // 三张图 + 七张逐列补偿表，两块网格 texcoord 缓冲，出一张 RGBA16Float。
            CYLINDER_CPST_KERNEL => {
                request.image_input_count == 10
                    && request.buffer_input_count == 2
                    && request.output_count == 1
                    && request.parameter_bytes == CylinderCpstKernelParameters::BYTES
                    && is_rgba16_float(&request.output)
            }
            GLOBAL_ROTATION_KERNEL => {
                request.image_input_count == 1
                    && request.buffer_input_count == 0
                    && request.output_count == 1
                    && request.parameter_bytes == GlobalRotationKernelParameters::BYTES
                    && is_rgba16_float(&request.output)
            }
            // ---- AI 那四步里的**前两步** ----
            //
            // host 那份降采样用 float 双线性加 half 舍入，而这一条用整数累加复刻硬件的
            // 双线性——两者**不是**同一个数值契约。模型的输入因此不同，流场、融合与成片
            // 跟着不同。所以这是一条**对拍**上的差异，不是性能项。
            AI_PREPARE_KERNEL => {
                request.image_input_count == 2
                    && request.buffer_input_count == 0
                    && request.output_count == 2
                    && request.parameter_bytes == AiPrepareKernelParameters::BYTES
                    && is_model_input(&request.output)
            }
            AI_MOTION_KERNEL => {
                request.image_input_count == 2
                    && request.buffer_input_count == 0
                    && request.output_count == 2
                    && request.parameter_bytes == 0
                    && is_rgba8(&request.output)
                    && request.output.width > 0
                    && request.output.height > 0
            }
            // `studio.ai_compose` 不在这里：返回 true 然后在里面找一条近似的路，等于
            // 发明一个产品没有的行为。
            _ => false,
        }
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(platform_error(
                ErrorCode::Unsupported,
                format!("GLES 配方 kernel 不支持这次请求：{}", request.kernel),
            ));
        }
        if images.len() != request.image_input_count
            || buffers.len() != request.buffer_input_count
            || parameters.len() != request.parameter_bytes
            || outputs.len() != request.output_count as usize
        {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        // **哪几个输入可以是 DMA-BUF 的两眼。** PanoRect 与 Cylinder 的头两张都是两眼原图；
        // 其余输入都是这条链自己产的，必须在 GLES 域上——一张走错域的表不报错，只会让某
        // 一路补偿失效。
        let kernel = request.kernel.as_str();
        if kernel == crate::host_compute::P010_DECODE_KERNEL {
            return self.decode_host_eyes(request, images, parameters, outputs);
        }
        let eye_count = if matches!(
            kernel,
            PANO_RECT_KERNEL | CYLINDER_CPST_KERNEL | CYLINDER_KERNEL
        ) {
            2
        } else {
            0
        };
        for (index, image) in images.iter().enumerate() {
            if !image.valid() {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入图像无效",
                ));
            }
            let eye = index < eye_count;
            if image.domain() == GLES_DOMAIN || (eye && image.domain() == DMABUF_DOMAIN) {
                continue;
            }
            return Err(platform_error(
                ErrorCode::IncompatibleSurface,
                if eye {
                    "两眼输入必须在 GLES 或 DMA-BUF 资源域上"
                } else {
                    "除两眼之外的输入必须在 GLES 资源域上"
                },
            )
            .with("index", index)
            .with("domain", image.domain().name()));
        }
        if eye_count == 2 {
            // **两眼必须同侧**：混着来会编译通过而采样到错误的坐标系，且不报错。
            let first = images[0].domain() == DMABUF_DOMAIN;
            let second = images[1].domain() == DMABUF_DOMAIN;
            if first != second {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "两眼必须同时是 DMA-BUF 或同时是 GLES 纹理",
                ));
            }
            if first && self.dma_buf_source.is_none() {
                // 没有池就无从把租约换成原生 `Image`。如实拒绝，而不是悄悄退回一条经主机
                // 内存的路。
                return Err(platform_error(
                    ErrorCode::Unsupported,
                    "这个 adapter 没有 DMA-BUF 的 ImageSource，收不了 DMA-BUF 的两眼",
                ));
            }
        }
        for buffer in buffers {
            if !buffer.valid() || buffer.domain() != GLES_DOMAIN {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输入缓冲无效或不在 GLES 资源域上",
                ));
            }
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != GLES_DOMAIN {
                return Err(platform_error(
                    ErrorCode::IncompatibleSurface,
                    "输出写租约无效或不在 GLES 资源域上",
                ));
            }
        }
        let dependencies = images
            .iter()
            .map(ImageSurface::ready)
            .chain(buffers.iter().map(BufferSurface::ready));
        let mut context = GlesContext::lock_after(&self.context, dependencies)?;
        let mut state = lock(&self.state)?;
        context.make_current()?;
        match kernel {
            CYLINDER_CPST_KERNEL | CYLINDER_KERNEL => self.submit_cylinder(
                &mut state,
                &mut context,
                request,
                images,
                buffers,
                parameters,
                outputs,
            ),
            GLOBAL_ROTATION_KERNEL => {
                self.submit_global_rotation(&mut context, request, images, parameters, outputs)
            }
            AI_PREPARE_KERNEL => self.submit_ai_prepare(
                &mut state,
                &mut context,
                request,
                images,
                parameters,
                outputs,
            ),
            AI_MOTION_KERNEL => self.submit_ai_motion(&mut context, request, images, outputs),
            _ => self.submit_pano_rect(
                &mut state,
                &mut context,
                request,
                images,
                buffers,
                parameters,
                outputs,
            ),
        }
    }
}
