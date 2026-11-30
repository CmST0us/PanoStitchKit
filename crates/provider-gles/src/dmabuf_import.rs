// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把一块 DMA-BUF 导入成 GL 纹理。
//!
//! 这条路径的价值是**零拷贝**：解码器或分配器的缓冲直接变成一张可采样的纹理，不经过
//! host 内存。代价是每一项描述都必须与内核里那块分配完全对上——对不上时 EGL 通常不会
//! 报错，而是给出一张错位或错色的图。
//!
//! ## 三件必须分开的事
//!
//! - 格式：RGBA8 绑 `GL_TEXTURE_2D`；NV12 / NV15 / AFBC 绑 `GL_TEXTURE_EXTERNAL_OES`。
//! - 平面：NV12 / NV15 是**单 fd 双平面**，色度平面的偏移是
//!   `stride_bytes * storage_height`。NV15 两个平面的 EGL pitch 都仍是 MPP 的字节跨度，
//!   **不做像素换算**。
//! - 压缩：AFBC 走 DRM YU10 + modifier `0x0800000000000041`，单平面、偏移零、EGL pitch
//!   是 `stride_bytes * 3 / 2`，而且宽高要用**存储**尺寸而非可见尺寸。按线性解读会得到
//!   一张错位的图。EGL 图像覆盖的是**整块存储**，采样方必须自己把可见矩形的原点加进 uv
//!   （见 [`crate::external_sampling`]）。
//!
//! YUV 的颜色与范围提示固定为 BT.709 limited——这是产品的约定，不是可调项。
//!
//! ## 缓存
//!
//! 导入很贵，所以按槽名缓存。`retain_allocation` 为 true 时缓存自己 `dup` 一份 fd 并按
//! **分配身份**匹配，于是它能跨帧留住纹理而不拖住分配器；为 false 时按借用身份匹配，
//! 纹理只在同一次借用内有效。**原生张量池必须用后者**——让 EGL 缓存留住预留的所有者会
//! 把池耗干。
//!
//! 导入需要 `EGL_EXT_image_dma_buf_import`，实际只在 Linux 上存在；`retain_allocation`
//! 依赖 `fstat` 与 `dup`，只在 Unix 上实现。其他平台上上下文本身就建不起来，导入如实
//! 返回未就绪。

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use pano_core::{Error, ErrorCode, Result, domain};
use pano_interop_dmabuf::{Image, PixelFormat, same_identity};
use pano_sys_gles as sys;

use crate::context::{EglHandle, GlesContext, GlesContextHandle};
use crate::gl_api::{GlApi, ProcAddress, check_gl_error};
use crate::gl_types::{
    EGL_DMA_BUF_PLANE0_FD_EXT, EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
    EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT, EGL_DMA_BUF_PLANE0_OFFSET_EXT,
    EGL_DMA_BUF_PLANE0_PITCH_EXT, EGL_DMA_BUF_PLANE1_FD_EXT, EGL_DMA_BUF_PLANE1_OFFSET_EXT,
    EGL_DMA_BUF_PLANE1_PITCH_EXT, EGL_EXTENSIONS, EGL_HEIGHT, EGL_ITU_REC709_EXT,
    EGL_LINUX_DMA_BUF_EXT, EGL_LINUX_DRM_FOURCC_EXT, EGL_NO_HANDLE, EGL_NONE,
    EGL_SAMPLE_RANGE_HINT_EXT, EGL_WIDTH, EGL_YUV_COLOR_SPACE_HINT_EXT, EGL_YUV_NARROW_RANGE_EXT,
    EglEnum, EglInt, GL_CLAMP_TO_EDGE, GL_EXTENSIONS, GL_LINEAR, GL_NUM_EXTENSIONS, GL_TEXTURE_2D,
    GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T, GlEnum, GlInt, GlUint,
};

#[cfg(unix)]
use pano_interop_dmabuf::{AllocationIdentity, RetainedAllocation};

/// 非 Unix 平台没有 `fstat` / `dup`：保留分配的那条路不存在。
#[cfg(not(unix))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocationIdentity;

#[cfg(not(unix))]
#[derive(Debug)]
struct RetainedAllocation;

#[cfg(not(unix))]
impl RetainedAllocation {
    fn fd(&self) -> i32 {
        -1
    }

    fn identity(&self) -> &AllocationIdentity {
        &AllocationIdentity
    }
}

/// DRM fourcc。小端 ARM 上 `DRM_FORMAT_ABGR8888` 描述的正是 R,G,B,A 的字节序。
const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> EglInt {
    (a as EglInt) | ((b as EglInt) << 8) | ((c as EglInt) << 16) | ((d as EglInt) << 24)
}
const ABGR8888: EglInt = fourcc(b'A', b'B', b'2', b'4');
const NV12: EglInt = fourcc(b'N', b'V', b'1', b'2');
const NV15: EglInt = fourcc(b'N', b'V', b'1', b'5');
const YU10: EglInt = fourcc(b'Y', b'U', b'1', b'0');

/// ARM AFBC：稀疏、16×16 超级块、单 YU10 平面。
const AFBC_MODIFIER_LOW: EglInt = 0x41;
const AFBC_MODIFIER_HIGH: EglInt = 0x0800_0000;

/// 这台机器是否支持把 DMA-BUF 导入成 EGL 图像。
///
/// 分两级：基础导入，以及 AFBC 需要的 modifier 扩展。AFBC 用的缓冲在只有基础导入的机器
/// 上**不能**退化成线性——那会得到一张错位的图，所以要单独查询。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaBufImportSupport {
    /// `EGL_EXT_image_dma_buf_import`。
    pub basic_import: bool,
    /// `EGL_EXT_image_dma_buf_import_modifiers`。
    pub modifiers: bool,
}

/// 导入得到的纹理与它的绑定目标。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportedTexture {
    /// 纹理名。
    pub texture: GlUint,
    /// `GL_TEXTURE_2D` 或 `GL_TEXTURE_EXTERNAL_OES`。采样时必须绑到这个目标。
    pub target: GlEnum,
    /// 这次调用是否真的做了一次导入（而不是命中缓存）。
    pub imported: bool,
}

/// 导入选项。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// Matrix and range used by the external texture sampler.
    pub color: pano_contracts::ColorSpec,
    /// 缓存是否自己 dup 一份 fd 并按分配身份匹配。见模块文档。
    pub retain_allocation: bool,
    /// 每个槽保留多少张导入好的纹理。
    pub capacity: usize,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            retain_allocation: false,
            color: Default::default(),
            capacity: 3,
        }
    }
}

/// `eglCreateImageKHR`、`eglDestroyImageKHR` 与两个 GL 绑定入口。
#[derive(Clone, Copy, Default)]
struct Entries {
    create: sys::PFNEGLCREATEIMAGEKHRPROC,
    destroy: sys::PFNEGLDESTROYIMAGEKHRPROC,
    bind: sys::PFNGLEGLIMAGETARGETTEXTURE2DOESPROC,
    bind_storage: sys::PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC,
}

impl Entries {
    fn complete(&self) -> bool {
        self.create.is_some() && self.destroy.is_some() && self.bind.is_some()
    }

    fn destroy_image(&self, display: EglHandle, image: EglHandle) {
        if let Some(destroy) = self.destroy {
            // SAFETY: image 由同一个 display 上的 `eglCreateImageKHR` 创建，只销毁一次。
            unsafe { destroy(display.ptr(), image.ptr()) };
        }
    }
}

fn resolve_entries(api: &GlApi, query_storage: bool) -> Entries {
    let create: ProcAddress = api.proc_address(c"eglCreateImageKHR");
    let destroy: ProcAddress = api.proc_address(c"eglDestroyImageKHR");
    let bind: ProcAddress = api.proc_address(c"glEGLImageTargetTexture2DOES");
    let mut entries = Entries {
        // SAFETY: 这个名字的入口原型就是 `PFNEGLCREATEIMAGEKHRPROC`；两边都是同样大小的
        // 可空函数指针。
        create: unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLCREATEIMAGEKHRPROC>(create)
        },
        // SAFETY: 原型是 `PFNEGLDESTROYIMAGEKHRPROC`。
        destroy: unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNEGLDESTROYIMAGEKHRPROC>(destroy)
        },
        // SAFETY: 原型是 `PFNGLEGLIMAGETARGETTEXTURE2DOESPROC`。
        bind: unsafe {
            core::mem::transmute::<ProcAddress, sys::PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(bind)
        },
        bind_storage: None,
    };
    // 专有 Mali 上 imageStore 要求不可变纹理存储；外部 YUV 纹理仍然要 OES 绑定。
    let string_at: ProcAddress = api.proc_address(c"glGetStringi");
    // SAFETY: 原型是 `PFNGLGETSTRINGIPROC`。
    let string_at =
        unsafe { core::mem::transmute::<ProcAddress, sys::PFNGLGETSTRINGIPROC>(string_at) };
    if let (true, Some(string_at)) = (query_storage, string_at) {
        // SAFETY: GL_NUM_EXTENSIONS 只写回一个整数。
        let count = unsafe { api.get_integer(GL_NUM_EXTENSIONS) };
        for index in 0..count.max(0) {
            // SAFETY: 下标在 [0, GL_NUM_EXTENSIONS) 内；越界时 GL 返回空指针。
            let name = unsafe { string_at(GL_EXTENSIONS, index as GlUint) };
            if name.is_null() {
                continue;
            }
            // SAFETY: GL 返回以 NUL 结尾、由实现持有的静态字符串。
            let name = unsafe { core::ffi::CStr::from_ptr(name.cast()) };
            if name.to_bytes() == b"GL_EXT_EGL_image_storage" {
                let storage: ProcAddress = api.proc_address(c"glEGLImageTargetTexStorageEXT");
                // SAFETY: 原型是 `PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC`。
                entries.bind_storage = unsafe {
                    core::mem::transmute::<ProcAddress, sys::PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC>(
                        storage,
                    )
                };
                break;
            }
        }
    }
    entries
}

/// 只有 RGBA8 是普通的 2D 纹理。YUV 与压缩格式必须走外部纹理目标——绑错目标的采样
/// 结果是未定义的，而且不会报错。
fn target_for(format: PixelFormat) -> GlEnum {
    if format == PixelFormat::Rgba8 {
        GL_TEXTURE_2D
    } else {
        GL_TEXTURE_EXTERNAL_OES
    }
}

fn fourcc_for(format: PixelFormat) -> EglInt {
    match format {
        PixelFormat::Rgba8 => ABGR8888,
        PixelFormat::Nv12 => NV12,
        PixelFormat::Nv15 => NV15,
        PixelFormat::AfbcYuv420_10bit => YU10,
    }
}

fn format_name(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::Rgba8 => "RGBA8",
        PixelFormat::Nv12 => "NV12",
        PixelFormat::Nv15 => "NV15",
        PixelFormat::AfbcYuv420_10bit => "YU10 稀疏 AFBC",
    }
}

/// 构造 `eglCreateImageKHR` 的属性表。
fn make_attributes(
    image: &Image,
    import_fd: i32,
    color: pano_contracts::ColorSpec,
) -> Result<Vec<EglInt>> {
    let afbc = image.format == PixelFormat::AfbcYuv420_10bit;
    let target = target_for(image.format);
    // AFBC 用**存储**尺寸，不是可见尺寸：可见矩形由 crop 字段单独描述。
    let pitch = if afbc {
        (u64::from(image.stride_bytes) * 3 / 2) as EglInt
    } else {
        image.stride_bytes as EglInt
    };
    let mut attributes = vec![
        EGL_WIDTH,
        (if afbc {
            image.storage_width
        } else {
            image.width
        }) as EglInt,
        EGL_HEIGHT,
        (if afbc {
            image.storage_height
        } else {
            image.height
        }) as EglInt,
        EGL_LINUX_DRM_FOURCC_EXT,
        fourcc_for(image.format),
        EGL_DMA_BUF_PLANE0_FD_EXT,
        import_fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT,
        0,
        EGL_DMA_BUF_PLANE0_PITCH_EXT,
        pitch,
    ];
    if afbc {
        attributes.extend_from_slice(&[
            EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
            AFBC_MODIFIER_LOW,
            EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
            AFBC_MODIFIER_HIGH,
        ]);
    } else if target == GL_TEXTURE_EXTERNAL_OES {
        // 单 fd 双平面：色度平面紧跟在亮度平面之后。
        let chroma_offset = u64::from(image.stride_bytes) * u64::from(image.storage_height);
        let Ok(chroma_offset) = EglInt::try_from(chroma_offset) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "DMA-BUF 的色度平面偏移超出 EGL 的 int32 范围",
            ));
        };
        // NV15 是紧凑的 10 bit 半平面：两个平面的 pitch **都**仍是 MPP 的字节跨度，不做
        // 任何像素换算。
        attributes.extend_from_slice(&[
            EGL_DMA_BUF_PLANE1_FD_EXT,
            import_fd,
            EGL_DMA_BUF_PLANE1_OFFSET_EXT,
            chroma_offset,
            EGL_DMA_BUF_PLANE1_PITCH_EXT,
            image.stride_bytes as EglInt,
        ]);
    }
    if target == GL_TEXTURE_EXTERNAL_OES {
        use pano_contracts::{ColorMatrix, ColorRange};
        let matrix = match color.matrix {
            ColorMatrix::Bt601 => sys::EGL_ITU_REC601_EXT,
            ColorMatrix::Bt2020Ncl => sys::EGL_ITU_REC2020_EXT,
            _ => EGL_ITU_REC709_EXT,
        };
        attributes.extend_from_slice(&[
            EGL_YUV_COLOR_SPACE_HINT_EXT,
            matrix,
            EGL_SAMPLE_RANGE_HINT_EXT,
            if color.range == ColorRange::Full {
                sys::EGL_YUV_FULL_RANGE_EXT
            } else {
                EGL_YUV_NARROW_RANGE_EXT
            },
        ]);
    }
    attributes.push(EGL_NONE);
    Ok(attributes)
}

/// 查询这台机器的 DMA-BUF 导入能力。上下文未就绪时两项都是 false。
#[must_use]
pub fn query_dma_buf_import_support(context: &GlesContextHandle) -> DmaBufImportSupport {
    let mut support = DmaBufImportSupport::default();
    let Some(api) = context.api() else {
        return support;
    };
    if !resolve_entries(&api, false).complete() {
        return support;
    }
    // display 为 EGL_NO_DISPLAY 时查询的是客户端扩展；这里要的是 display 扩展，所以必须
    // 用真实的 display。
    let Some(extensions) = api.egl_query_string(context.display(), EGL_EXTENSIONS) else {
        return support;
    };
    support.basic_import = extensions.contains("EGL_EXT_image_dma_buf_import");
    // AFBC 需要 modifier 扩展。缺它时**不能**退化成线性，所以单独报告。
    support.modifiers = extensions.contains("EGL_EXT_image_dma_buf_import_modifiers");
    support
}

struct Cached {
    color: pano_contracts::ColorSpec,
    texture: GlUint,
    image: EglHandle,
    descriptor: Image,
    target: GlEnum,
    // retain_allocation 时缓存自己持有的那份 fd。
    allocation: Option<Arc<RetainedAllocation>>,
}

/// 按槽名缓存的 DMA-BUF 导入。见模块文档。
///
/// 不持有上下文，只持有它的共享句柄；上下文的生存期覆盖缓存。析构时上下文必须仍然
/// 可以 make-current。
pub struct DmaBufImportCache {
    context: GlesContextHandle,
    entries: Entries,
    storage_resolved: bool,
    // 每个槽是一个有界的 LRU：命中的挪到前面，满了淘汰最后一个。
    slots: HashMap<String, VecDeque<Cached>>,
    imports: usize,
    hits: usize,
    evictions: usize,
}

impl core::fmt::Debug for DmaBufImportCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DmaBufImportCache")
            .field("slots", &self.slots.len())
            .field("imports", &self.imports)
            .field("hits", &self.hits)
            .field("evictions", &self.evictions)
            .finish_non_exhaustive()
    }
}

impl DmaBufImportCache {
    /// 以上下文构造。上下文已就绪时立即解析 EGL 入口（不查 GL 扩展——那要求上下文
    /// current，留到第一次导入时做）。
    #[must_use]
    pub fn new(context: &GlesContext) -> Self {
        let handle = context.handle().clone();
        let entries = handle
            .api()
            .map(|api| resolve_entries(&api, false))
            .unwrap_or_default();
        Self {
            context: handle,
            entries,
            storage_resolved: false,
            slots: HashMap::new(),
            imports: 0,
            hits: 0,
            evictions: 0,
        }
    }

    /// 槽数。
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// 真正导入的次数。
    #[must_use]
    pub fn import_count(&self) -> usize {
        self.imports
    }

    /// 命中缓存的次数。
    #[must_use]
    pub fn hit_count(&self) -> usize {
        self.hits
    }

    /// 淘汰次数。
    #[must_use]
    pub fn eviction_count(&self) -> usize {
        self.evictions
    }

    fn release_cached(&self, api: &GlApi, display: EglHandle, cached: &Cached) {
        if cached.texture != 0 {
            api.delete_texture(cached.texture);
        }
        if !cached.image.is_null() {
            self.entries.destroy_image(display, cached.image);
        }
    }

    /// 释放全部导入的图像与纹理。上下文必须仍然 current。
    pub fn clear(&mut self) {
        let api = self.context.api();
        if let (Some(api), true) = (api, self.entries.complete()) {
            let display = EglHandle::from_ptr(self.context.display());
            for cached in self.slots.values().flatten() {
                self.release_cached(&api, display, cached);
            }
        }
        self.slots.clear();
    }

    /// 以默认选项导入。
    ///
    /// # Errors
    ///
    /// 同 [`DmaBufImportCache::import`]。
    pub fn import_default(&mut self, slot: &str, image: &Image) -> Result<ImportedTexture> {
        self.import(slot, image, &ImportOptions::default())
    }

    /// 导入一块 DMA-BUF，命中缓存时直接返回已有的纹理。
    ///
    /// # Errors
    ///
    /// 上下文未就绪返回 [`ErrorCode::NotReady`]；描述非法或容量为零返回
    /// [`ErrorCode::InvalidArgument`]；缺少导入入口、AFBC 缺 modifier 扩展、EGL 拒绝导入时
    /// 返回 [`ErrorCode::Unsupported`]；GL 绑定失败返回对应错误。
    pub fn import(
        &mut self,
        slot: &str,
        image: &Image,
        options: &ImportOptions,
    ) -> Result<ImportedTexture> {
        let Some(api) = self.context.api() else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES 上下文尚未就绪",
            ));
        };
        image.validate()?;
        if options.capacity == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "DMA-BUF 导入缓存的容量为零",
            ));
        }
        if !self.entries.complete() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这台机器缺少 EGL 的 DMA-BUF 导入入口",
            ));
        }
        let afbc = image.format == PixelFormat::AfbcYuv420_10bit;
        if afbc && !query_dma_buf_import_support(&self.context).modifiers {
            // 不退化成线性：那会得到一张错位的图，而且不报错。
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "AFBC 需要 EGL 的 DMA-BUF modifier 导入扩展",
            ));
        }

        self.context.make_current()?;
        let display = EglHandle::from_ptr(self.context.display());
        // GL 扩展查询要求本缓存的上下文 current；构造时只解析 EGL 入口，不能去查别人的。
        if !self.storage_resolved {
            self.entries = resolve_entries(&api, true);
            self.storage_resolved = true;
        }
        let target = target_for(image.format);

        let identity = if options.retain_allocation {
            inspect_identity(image.fd)?
        } else {
            AllocationIdentity::default()
        };

        let cached_slot = self.slots.entry(slot.to_owned()).or_default();
        let found = cached_slot.iter().position(|candidate| {
            if candidate.texture == 0
                || candidate.target != target
                || candidate.color != options.color
            {
                return false;
            }
            // 两种匹配方式对应两种生存期约定，不能混：
            //   retain_allocation —— 按**分配身份**匹配，纹理可以跨帧留住；
            //   否则              —— 按**借用身份**匹配，纹理只在同一次借用内有效。
            if options.retain_allocation {
                candidate.allocation.as_ref().is_some_and(|allocation| {
                    same_allocation(allocation.identity(), &identity)
                        && same_layout(&candidate.descriptor, image)
                })
            } else {
                same_identity(&candidate.descriptor, image)
            }
        });
        if let Some(index) = found {
            // 命中的挪到最前面：有界 LRU。
            if let Some(hit) = cached_slot.remove(index) {
                let result = ImportedTexture {
                    texture: hit.texture,
                    target: hit.target,
                    imported: false,
                };
                cached_slot.push_front(hit);
                self.hits += 1;
                return Ok(result);
            }
        }

        if cached_slot.len() >= options.capacity {
            // 淘汰最久未用的那个。删除纹理前必须等设备用完——GL 的名字被回收后，一张仍在
            // 被采样的纹理会变成另一张的内容。
            api.finish();
            if let Some(evicted) = cached_slot.pop_back() {
                if evicted.texture != 0 {
                    api.delete_texture(evicted.texture);
                }
                if !evicted.image.is_null() {
                    self.entries.destroy_image(display, evicted.image);
                }
            }
            self.evictions += 1;
        }

        let mut allocation = None;
        let mut import_fd = image.fd;
        if options.retain_allocation {
            let retained = Arc::new(retain(image.fd, &identity)?);
            import_fd = retained.fd();
            allocation = Some(retained);
        }

        let attributes = make_attributes(image, import_fd, options.color)?;
        let Some(create) = self.entries.create else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这台机器缺少 EGL 的 DMA-BUF 导入入口",
            ));
        };
        // SAFETY: 入口来自 `eglCreateImageKHR`；属性表以 EGL_NONE 结尾，在调用期间有效；
        // EGL_LINUX_DMA_BUF_EXT 要求上下文与 client buffer 都为空。
        let egl_image = unsafe {
            create(
                display.ptr(),
                EGL_NO_HANDLE,
                EGL_LINUX_DMA_BUF_EXT as EglEnum,
                EGL_NO_HANDLE,
                attributes.as_ptr(),
            )
        };
        if egl_image.is_null() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                format!("EGL 无法导入 {} 的 DMA-BUF", format_name(image.format)),
            ));
        }
        let egl_image = EglHandle::from_ptr(egl_image);

        let texture = api.gen_texture();
        api.bind_texture(target, texture);
        match (
            target == GL_TEXTURE_2D,
            self.entries.bind_storage,
            self.entries.bind,
        ) {
            (true, Some(bind_storage), _) => {
                // SAFETY: egl_image 刚由同一个 display 建出；属性表为空是允许的。
                unsafe { bind_storage(target, egl_image.ptr(), core::ptr::null()) };
            }
            (_, _, Some(bind)) => {
                // SAFETY: egl_image 刚由同一个 display 建出，目标纹理已绑定。
                unsafe { bind(target, egl_image.ptr()) };
            }
            _ => {}
        }
        api.tex_parameter_i(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GlInt);
        api.tex_parameter_i(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GlInt);
        api.tex_parameter_i(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GlInt);
        api.tex_parameter_i(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GlInt);
        if let Err(error) = check_gl_error(&api, "DMA-BUF 的 EGL 图像绑定") {
            api.delete_texture(texture);
            self.entries.destroy_image(display, egl_image);
            return Err(error);
        }

        let mut descriptor = image.clone();
        if options.retain_allocation {
            // 记下自己那份 fd，并**放掉 lease**：缓存留住的是分配，不是分配器的缓冲对象。
            // 留着 lease 会让池一直满。
            descriptor.fd = import_fd;
            descriptor.lease = None;
        }
        cached_slot.push_front(Cached {
            color: options.color,
            texture,
            image: egl_image,
            descriptor,
            target,
            allocation,
        });
        self.imports += 1;
        Ok(ImportedTexture {
            texture,
            target,
            imported: true,
        })
    }
}

impl Drop for DmaBufImportCache {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(unix)]
fn inspect_identity(fd: i32) -> Result<AllocationIdentity> {
    pano_interop_dmabuf::allocation_identity(fd)
}

#[cfg(unix)]
fn retain(fd: i32, identity: &AllocationIdentity) -> Result<RetainedAllocation> {
    RetainedAllocation::retain(fd, identity)
}

#[cfg(unix)]
fn same_allocation(a: &AllocationIdentity, b: &AllocationIdentity) -> bool {
    pano_interop_dmabuf::same_allocation(a, b)
}

#[cfg(unix)]
fn same_layout(a: &Image, b: &Image) -> bool {
    pano_interop_dmabuf::same_layout(a, b)
}

#[cfg(not(unix))]
fn unsupported_retain() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这个平台没有 fstat / dup，不能保留 DMA-BUF 分配",
    )
}

#[cfg(not(unix))]
fn inspect_identity(_fd: i32) -> Result<AllocationIdentity> {
    Err(unsupported_retain())
}

#[cfg(not(unix))]
fn retain(_fd: i32, _identity: &AllocationIdentity) -> Result<RetainedAllocation> {
    Err(unsupported_retain())
}

#[cfg(not(unix))]
fn same_allocation(_a: &AllocationIdentity, _b: &AllocationIdentity) -> bool {
    false
}

#[cfg(not(unix))]
fn same_layout(_a: &Image, _b: &Image) -> bool {
    false
}
