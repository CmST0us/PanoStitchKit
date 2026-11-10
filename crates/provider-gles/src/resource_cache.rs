// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 资源缓存：按槽名复用纹理、帧缓冲与缓冲对象。
//!
//! 一次渲染会反复取同样形状的中间纹理。每帧新建再销毁既慢，又会让驱动的分配器不停
//! 搬家，所以按槽名缓存。三类资源的复用规则**不同**：
//!
//! - 纹理：描述符必须完全一致才复用。更大的纹理不能当小纹理用——采样坐标会错，而且
//!   `glTexStorage2D` 建立的是不可变存储，尺寸改不了。
//! - 帧缓冲：只是个挂载点，没有几何，建一次就一直用。
//! - 缓冲：够大就复用，只在容量不够时重建。
//!
//! ## 世代号
//!
//! GL 的名字在删除后会被回收：重建一张纹理，很可能拿回**同一个 `GLuint`**。每个槽因此
//! 带一个世代号，重建时加一，调用方比较世代号就知道这张纹理还是不是上次那张。
//!
//! **世代号只解决"对象是否重建"，不解决"内容是否当前"。** [`GlesResourceCache::mask_texture`]
//! 因此保存上一份样本做精确比较，而不是靠世代号推断。
//!
//! 这里**不加锁**：GL 上下文本身就是线程绑定的，一次渲染里的十几次取用本来就在同一个
//! 临界区里。

use std::collections::HashMap;
use std::sync::Arc;

use pano_contracts::CoverageMaskView;
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::gl_api::{GlApi, GlPlainData, check_gl_error};
use crate::gl_types::{
    GL_CLAMP_TO_EDGE, GL_DYNAMIC_DRAW, GL_LINEAR, GL_NEAREST, GL_RGBA, GL_RGBA8, GL_SRGB8_ALPHA8,
    GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T, GL_UNPACK_ALIGNMENT, GL_UNSIGNED_BYTE, GlEnum, GlInt, GlSizei, GlUint,
};

/// 一张缓存纹理的描述。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    /// 内部格式。
    pub internal_format: GlEnum,
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 采样滤波。false 是 NEAREST——整数格式与查表纹理必须用它，线性插值会把索引插成
    /// 中间值。
    pub linear_filter: bool,
}

/// 一次取用的结果。`generation` 在这个槽被重建时加一，从 1 开始。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureLease {
    /// 纹理名。
    pub object: GlUint,
    /// 世代号。
    pub generation: u64,
    /// 这次调用是否重建了纹理。调用方据此决定要不要重新上传内容。
    pub rebuilt: bool,
}

#[derive(Debug, Default)]
struct TextureEntry {
    object: GlUint,
    descriptor: TextureDescriptor,
    generation: u64,
}

#[derive(Debug, Default)]
struct BufferEntry {
    object: GlUint,
    capacity: usize,
}

/// 遮罩槽的内容快照：上一次上传的样本，以及当时那张纹理的世代号。
#[derive(Debug, Default)]
struct MaskContent {
    samples: Vec<u8>,
    generation: u64,
}

/// 按槽名复用的纹理、帧缓冲与缓冲。见模块文档。
///
/// 缓存只引用入口表；上下文的生存期覆盖缓存的生存期。析构时上下文必须仍然 current。
#[derive(Debug)]
pub struct GlesResourceCache {
    api: Arc<GlApi>,
    textures: HashMap<String, TextureEntry>,
    mask_contents: HashMap<String, MaskContent>,
    mask_uploads: usize,
    framebuffers: HashMap<String, GlUint>,
    buffers: HashMap<String, BufferEntry>,
}

fn not_loaded() -> Error {
    Error::new(domain::PLATFORM, ErrorCode::NotReady, "GLES 入口表尚未加载")
}

impl GlesResourceCache {
    /// 新建一个空缓存。
    #[must_use]
    pub fn new(api: Arc<GlApi>) -> Self {
        Self {
            api,
            textures: HashMap::new(),
            mask_contents: HashMap::new(),
            mask_uploads: 0,
            framebuffers: HashMap::new(),
            buffers: HashMap::new(),
        }
    }

    /// 缓存引用的入口表。
    #[must_use]
    pub fn api(&self) -> &Arc<GlApi> {
        &self.api
    }

    /// 释放全部对象。上下文必须仍然 current——GL 对象只能在自己的上下文里删。
    pub fn clear(&mut self) {
        if self.api.loaded() {
            for entry in self.textures.values() {
                if entry.object != 0 {
                    self.api.delete_texture(entry.object);
                }
            }
            for &object in self.framebuffers.values() {
                if object != 0 {
                    self.api.delete_framebuffer(object);
                }
            }
            for entry in self.buffers.values() {
                if entry.object != 0 {
                    self.api.delete_buffer(entry.object);
                }
            }
        }
        self.textures.clear();
        self.framebuffers.clear();
        self.buffers.clear();
        self.mask_contents.clear();
    }

    /// 缓存的纹理槽数。
    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// 遮罩因内容变化而重新上传的次数。
    #[must_use]
    pub fn mask_upload_count(&self) -> usize {
        self.mask_uploads
    }

    /// 缓存的帧缓冲数。
    #[must_use]
    pub fn framebuffer_count(&self) -> usize {
        self.framebuffers.len()
    }

    /// 缓存的缓冲数。
    #[must_use]
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// 取一张纹理。描述符完全一致时复用，否则重建并把世代号加一。
    ///
    /// # Errors
    ///
    /// 入口表失效返回 [`ErrorCode::NotReady`]；描述符为空返回
    /// [`ErrorCode::InvalidArgument`]；GL 失败返回 [`ErrorCode::IoError`]。
    pub fn texture(&mut self, slot: &str, descriptor: &TextureDescriptor) -> Result<TextureLease> {
        let api = Arc::clone(&self.api);
        if !api.loaded() {
            return Err(not_loaded());
        }
        if descriptor.width == 0 || descriptor.height == 0 || descriptor.internal_format == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                format!("纹理 {slot} 的描述符为空"),
            ));
        }

        let entry = self.textures.entry(slot.to_owned()).or_default();
        if entry.object != 0 && entry.descriptor == *descriptor {
            return Ok(TextureLease {
                object: entry.object,
                generation: entry.generation,
                rebuilt: false,
            });
        }
        if entry.object != 0 {
            api.delete_texture(entry.object);
            entry.object = 0;
        }

        let object = api.gen_texture();
        if object == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                format!("无法创建纹理 {slot}"),
            ));
        }
        api.bind_texture(GL_TEXTURE_2D, object);
        api.tex_storage_2d(
            GL_TEXTURE_2D,
            1,
            descriptor.internal_format,
            descriptor.width as GlSizei,
            descriptor.height as GlSizei,
        );
        let filter = if descriptor.linear_filter {
            GL_LINEAR
        } else {
            GL_NEAREST
        } as GlInt;
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GlInt);
        api.tex_parameter_i(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GlInt);
        if let Err(error) = check_gl_error(&api, slot) {
            api.delete_texture(object);
            return Err(error);
        }

        // 世代号在重建时加一，从 1 开始。0 保留给"从来没有过"。
        entry.object = object;
        entry.descriptor = *descriptor;
        entry.generation += 1;
        Ok(TextureLease {
            object,
            generation: entry.generation,
            rebuilt: true,
        })
    }

    /// 取一张装着这份覆盖遮罩的纹理。
    ///
    /// 缓存知道"这张纹理的内容是这份遮罩"，因此能自己判断要不要重新上传——保存上一份
    /// 样本做精确比较，内容没变就跳过。内部格式随 `srgb_encoded` 变：sRGB 编码走
    /// `SRGB8_ALPHA8`（采样时做 EOTF 再在线性域滤波），否则走 `RGBA8` 按码值采样。
    ///
    /// # Errors
    ///
    /// 遮罩非法、取纹理失败或上传失败时返回错误。
    pub fn mask_texture(&mut self, slot: &str, mask: &CoverageMaskView<'_>) -> Result<GlUint> {
        mask.validate()?;
        let format = if mask.srgb_encoded {
            GL_SRGB8_ALPHA8
        } else {
            GL_RGBA8
        };
        let lease = self.texture(
            slot,
            &TextureDescriptor {
                internal_format: format,
                width: mask.width,
                height: mask.height,
                linear_filter: true,
            },
        )?;
        let object = lease.object;

        let content = self.mask_contents.entry(slot.to_owned()).or_default();
        // 两个条件都要满足才跳过：纹理还是上次那张（世代号没变），而且内容一样。
        let same_texture = content.generation == lease.generation;
        let same_content = content.samples.as_slice() == mask.samples;
        if same_texture && same_content {
            return Ok(object);
        }

        // 上传前先失效：中途失败时不能把半份内容当成有效快照留下来。
        content.samples.clear();
        // 产品遮罩只用红通道，但三色通道都写同一个码值、alpha 置满：内部格式是
        // SRGB8_ALPHA8 时采样会对 RGB 做 EOTF，alpha 不做。
        let mut rgba = vec![0_u8; mask.width * mask.height * 4];
        for (pixel, &value) in rgba.chunks_exact_mut(4).zip(mask.samples) {
            pixel[0] = value;
            pixel[1] = value;
            pixel[2] = value;
            pixel[3] = 255;
        }
        let api = &self.api;
        api.bind_texture(GL_TEXTURE_2D, object);
        api.pixel_store_i(GL_UNPACK_ALIGNMENT, 1);
        // SAFETY: 解包对齐为 1、行长为默认（provider 的每个上传入口用完都恢复成 0），
        // GL 读取 width*height*4 字节，正是 `rgba` 的长度。
        unsafe {
            api.tex_sub_image_2d(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                mask.width as GlSizei,
                mask.height as GlSizei,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                rgba.as_ptr().cast(),
            );
        };
        check_gl_error(api, "上传覆盖遮罩")?;
        content.samples.extend_from_slice(mask.samples);
        content.generation = lease.generation;
        self.mask_uploads += 1;
        Ok(object)
    }

    /// 取一个帧缓冲。建一次就一直用。
    ///
    /// # Errors
    ///
    /// 入口表失效返回 [`ErrorCode::NotReady`]；GL 没给出对象返回 [`ErrorCode::IoError`]。
    pub fn framebuffer(&mut self, slot: &str) -> Result<GlUint> {
        if !self.api.loaded() {
            return Err(not_loaded());
        }
        if let Some(&cached) = self.framebuffers.get(slot) {
            if cached != 0 {
                return Ok(cached);
            }
        }
        let object = self.api.gen_framebuffer();
        if object == 0 {
            self.framebuffers.remove(slot);
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                format!("无法创建 framebuffer {slot}"),
            ));
        }
        self.framebuffers.insert(slot.to_owned(), object);
        Ok(object)
    }

    /// 取一块至少 `required_bytes` 字节的缓冲。`target` 是 `GL_ARRAY_BUFFER` /
    /// `GL_SHADER_STORAGE_BUFFER` 之类的绑定点。
    ///
    /// # Errors
    ///
    /// 入口表失效返回 [`ErrorCode::NotReady`]；长度为零返回
    /// [`ErrorCode::InvalidArgument`]；GL 失败返回 [`ErrorCode::IoError`]。
    pub fn buffer(&mut self, slot: &str, target: GlEnum, required_bytes: usize) -> Result<GlUint> {
        let api = Arc::clone(&self.api);
        if !api.loaded() {
            return Err(not_loaded());
        }
        if required_bytes == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                format!("缓冲 {slot} 的请求长度为零"),
            ));
        }
        let entry = self.buffers.entry(slot.to_owned()).or_default();
        // 缓冲的复用规则与纹理**不同**：它没有几何，只有容量，够大就直接用。
        if entry.object != 0 && entry.capacity >= required_bytes {
            return Ok(entry.object);
        }
        if entry.object == 0 {
            entry.object = api.gen_buffer();
            if entry.object == 0 {
                self.buffers.remove(slot);
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IoError,
                    format!("无法创建缓冲 {slot}"),
                ));
            }
        }
        api.bind_buffer(target, entry.object);
        api.buffer_data_uninit(target, required_bytes, GL_DYNAMIC_DRAW);
        if let Err(error) = check_gl_error(&api, slot) {
            api.delete_buffer(entry.object);
            self.buffers.remove(slot);
            return Err(error);
        }
        entry.capacity = required_bytes;
        Ok(entry.object)
    }

    /// 上传到已缓存的缓冲。容量不足时会先扩容，扩容后原内容不保留。
    ///
    /// # Errors
    ///
    /// 数据为空返回 [`ErrorCode::InvalidArgument`]；取缓冲或上传失败时返回对应错误。
    pub fn upload_buffer<T: GlPlainData>(
        &mut self,
        slot: &str,
        target: GlEnum,
        data: &[T],
    ) -> Status {
        let bytes = core::mem::size_of_val(data);
        if bytes == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                format!("缓冲 {slot} 的上传数据为空"),
            ));
        }
        let object = self.buffer(slot, target, bytes)?;
        self.api.bind_buffer(target, object);
        // 用 glBufferSubData 而不是再 glBufferData：后者会重新分配，前一次 buffer() 保证
        // 的容量就白留了。
        self.api.buffer_sub_data(target, 0, data);
        check_gl_error(&self.api, slot)
    }
}

impl Drop for GlesResourceCache {
    fn drop(&mut self) {
        self.clear();
    }
}
