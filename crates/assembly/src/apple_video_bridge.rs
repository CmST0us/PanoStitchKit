// SPDX-License-Identifier: LicenseRef-Proprietary

//! Apple 平台的 Metal 纹理与 `VideoToolbox` `CVPixelBuffer` 之间的零拷贝桥接。
//!
//! 在 macOS 上，`CVPixelBuffer` 能够通过 `CVMetalTextureCache` 导出为两个 Metal 平面纹理（P010：Y 平面 R16Unorm，UV 平面 `RG16Unorm`）。
//! 本模块实现原生平面的导入与导出，使得硬件解码与硬件编码直接在 Metal 纹理池上运行，免除经由主机内存的中转。

use std::sync::Arc;

use pano_core::Result;
#[cfg(not(target_vendor = "apple"))]
use pano_core::{Error, ErrorCode, domain};
use pano_platform::{BackendDeviceId, ProviderRegistry};
use pano_provider_apple_video::AppleEncoderPolicy;
use pano_provider_metal::{MetalContext, MetalResourcePool};

/// Core Video's RGB-half to P010 conversion for a Studio panorama export.
pub const NATIVE_P010_PACK: &str = "apple.videotoolbox.metal.rgb_half_to_p010";

#[cfg(target_vendor = "apple")]
mod sys_bridge {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, Weak};

    use pano_contracts::{
        BufferSurface, ChannelOrder, ColorSpec, ComputeProviding, ComputeRequest, ImageDescriptor,
        ImageSurface, ResourceDescriptor, ResourceLease, SampleType, VideoDecoderFactory,
        VideoEncoderFactory, WritableLease, immediate_completion,
    };
    use pano_core::{Error, ErrorCode, Result, domain};
    use pano_platform::{BackendDeviceId, ProviderRegistry};
    use pano_provider_apple_video::{
        AppleEncoderPolicy, AppleVideoDecoderFactory, AppleVideoEncoderFactory, DecodedFrame,
        NativeEncoderFrame, NativePixelBuffer, pixel_transfer::PixelTransfer,
    };
    use pano_provider_metal::{ExternalTextures, METAL_DOMAIN, MetalContext, MetalResourcePool};
    use pano_sys_apple as sys;

    const BACKING_TYPE: &str = "apple.cv-pixel-buffer";

    struct Backing {
        buffer: sys::CVPixelBufferRef,
        planes: [sys::CVMetalTextureRef; 2],
    }

    // SAFETY: CVPixelBufferRef 与 CVMetalTextureRef 为线程安全的 CF 引用类型。
    unsafe impl Send for Backing {}
    // SAFETY: 同上。
    unsafe impl Sync for Backing {}

    impl Drop for Backing {
        fn drop(&mut self) {
            for plane in &mut self.planes {
                if !plane.is_null() {
                    // SAFETY: plane 经过检查非空且持有 +1 引用。
                    unsafe { sys::CFRelease((*plane).cast()) };
                    *plane = core::ptr::null_mut();
                }
            }
            if !self.buffer.is_null() {
                // SAFETY: buffer 经过检查非空且持有 +1 引用。
                unsafe { sys::CFRelease(self.buffer.cast()) };
                self.buffer = core::ptr::null_mut();
            }
        }
    }

    struct BridgeState {
        cache: sys::CVMetalTextureCacheRef,
        pools: HashMap<(u32, u32, u8, bool), sys::CVPixelBufferPoolRef>,
    }

    // SAFETY: 结构内部指针在互斥锁保护下访问或释放。
    unsafe impl Send for BridgeState {}

    impl Drop for BridgeState {
        fn drop(&mut self) {
            for (_, pool) in self.pools.drain() {
                if !pool.is_null() {
                    // SAFETY: pool 为有效的 CVPixelBufferPoolRef 引用。
                    unsafe { sys::CFRelease(pool.cast()) };
                }
            }
            if !self.cache.is_null() {
                // SAFETY: cache 为有效的 CVMetalTextureCacheRef 引用。
                unsafe { sys::CFRelease(self.cache.cast()) };
            }
        }
    }

    struct Bridge {
        pool: Weak<MetalResourcePool>,
        state: Mutex<BridgeState>,
    }

    impl Bridge {
        #[allow(clippy::unused_self)]
        fn wrap(
            &self,
            state: &BridgeState,
            buffer: sys::CVPixelBufferRef,
            desc: &ImageDescriptor,
        ) -> Result<ExternalTextures> {
            if buffer.is_null() {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "CVPixelBuffer 为空",
                ));
            }
            // SAFETY: buffer 有效。
            let format = unsafe { sys::CVPixelBufferGetPixelFormatType(buffer) };
            let is_p010 = format == sys::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                || format == sys::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
            let is_nv12 = format == sys::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                || format == sys::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
            let packed = format == sys::kCVPixelFormatType_ARGB2101010LEPacked && desc.is_bgr10a2();
            let half = format == sys::kCVPixelFormatType_64RGBAHalf
                && desc.sample == SampleType::Float16
                && desc.channels == ChannelOrder::Rgba;
            let formats: &[usize] = if packed {
                &[pano_provider_metal::objc_runtime::PIXEL_FORMAT_BGR10A2_UNORM]
            } else if half {
                &[pano_provider_metal::objc_runtime::PIXEL_FORMAT_RGBA16_FLOAT]
            } else if is_p010 {
                &[20, 60] // R16Unorm, RG16Unorm
            } else if is_nv12 {
                &[10, 30] // R8Unorm, RG8Unorm
            } else {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "无法导入此 CVPixelBuffer 像素格式",
                ));
            };
            // SAFETY: buffer 有效。
            let plane_count = unsafe { sys::CVPixelBufferGetPlaneCount(buffer) };
            // SAFETY: buffer 有效。
            let width = unsafe { sys::CVPixelBufferGetWidth(buffer) as u32 };
            // SAFETY: buffer 有效。
            let height = unsafe { sys::CVPixelBufferGetHeight(buffer) as u32 };

            if plane_count != (if formats.len() == 1 { 0 } else { 2 })
                || width != desc.width
                || height != desc.height
            {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "CVPixelBuffer 尺寸或平面数与描述符不匹配",
                ));
            }

            // SAFETY: 对 buffer 执行 retain。
            unsafe { sys::CFRetain(buffer.cast()) };
            let mut backing = Box::new(Backing {
                buffer,
                planes: [core::ptr::null_mut(); 2],
            });

            let mut external = ExternalTextures {
                textures: [core::ptr::null_mut(); 2],
                owner: None,
                type_name: BACKING_TYPE.to_string(),
                // SAFETY: buffer 有效。
                backing_bytes: unsafe { sys::CVPixelBufferGetDataSize(buffer) as u64 },
            };

            for (i, &pixel_format) in formats.iter().enumerate() {
                let plane_w = (desc.width / (i as u32 + 1)) as usize;
                let plane_h = (desc.height / (i as u32 + 1)) as usize;
                let mut texture_ref: sys::CVMetalTextureRef = core::ptr::null_mut();

                // SAFETY: 创建 Metal 纹理对象。
                let status = unsafe {
                    sys::CVMetalTextureCacheCreateTextureFromImage(
                        core::ptr::null_mut(),
                        state.cache,
                        buffer,
                        core::ptr::null_mut(),
                        pixel_format,
                        plane_w,
                        plane_h,
                        i,
                        &raw mut texture_ref,
                    )
                };
                if status != 0 || texture_ref.is_null() {
                    return Err(Error::new(
                        domain::PLATFORM,
                        ErrorCode::Unsupported,
                        "无法为 CVPixelBuffer 导入 Metal 纹理平面",
                    )
                    .with("CVReturn", status.to_string()));
                }

                backing.planes[i] = texture_ref;
                // SAFETY: texture_ref 为有效 CVMetalTextureRef。
                let mtl_tex = unsafe { sys::CVMetalTextureGetTexture(texture_ref) };
                external.textures[i] = mtl_tex;
            }

            external.owner = Some(Arc::new(*backing));
            Ok(external)
        }

        fn allocate(&self, desc: &ImageDescriptor) -> Result<ExternalTextures> {
            let mut state = self.state.lock().map_err(|_| {
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "获取锁失败")
            })?;
            let full_range = matches!(desc.color.range, pano_contracts::ColorRange::Full);
            let key = (desc.width, desc.height, desc.bits_per_sample, full_range);
            let pool_ref = match state.pools.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let pool_ref = if desc.sample == SampleType::Float16
                        && desc.channels == ChannelOrder::Rgba
                    {
                        pano_provider_apple_video::create_pixel_buffer_pool(
                            desc.width,
                            desc.height,
                            sys::kCVPixelFormatType_64RGBAHalf,
                        )?
                    } else {
                        pano_provider_apple_video::create_semi_planar_pixel_buffer_pool(
                            desc.width,
                            desc.height,
                            desc.bits_per_sample,
                            desc.color.range,
                        )?
                    };
                    *entry.insert(pool_ref)
                }
            };

            let mut buf_ref: sys::CVPixelBufferRef = core::ptr::null_mut();
            // SAFETY: 从池中创建 CVPixelBuffer。
            let status = unsafe {
                sys::CVPixelBufferPoolCreatePixelBuffer(
                    core::ptr::null_mut(),
                    pool_ref,
                    &raw mut buf_ref,
                )
            };
            if status != 0 || buf_ref.is_null() {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InsufficientMemory,
                    "无法分配原生视频缓冲区",
                ));
            }

            let res = self.wrap(&state, buf_ref, desc);
            // SAFETY: 释放池创建返回的局部所有权。
            unsafe { sys::CFRelease(buf_ref.cast()) };
            res
        }

        fn import(&self, frame: &DecodedFrame) -> Result<ImageSurface> {
            let target = self.pool.upgrade().ok_or_else(|| {
                Error::new(domain::PLATFORM, ErrorCode::DeviceLost, "Metal 池已失效")
            })?;
            let native_buf = frame.native.as_ref().ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "缺少原生 CVPixelBuffer 引用",
                )
            })?;
            let native_ptr = native_buf.as_ptr().cast::<sys::__CVBuffer>();
            let state = self.state.lock().map_err(|_| {
                Error::new(domain::PLATFORM, ErrorCode::InternalError, "获取锁失败")
            })?;
            let wrapped = self.wrap(&state, native_ptr, &frame.descriptor)?;
            // SAFETY: wrapped 包含正确平面的 Metal 纹理对象和生命周期所有者。
            let lease = unsafe { target.adopt_image(&frame.descriptor, wrapped)? };
            let ready = lease.publish(immediate_completion())?;
            Ok(ImageSurface::new(frame.descriptor, ready))
        }

        fn buffer(&self, resource: &ResourceDescriptor) -> Result<NativePixelBuffer> {
            let target = self.pool.upgrade().ok_or_else(|| {
                Error::new(domain::PLATFORM, ErrorCode::DeviceLost, "Metal 池已失效")
            })?;
            let external = target.external_owner_for(resource, BACKING_TYPE)?;
            let backing = external.downcast::<Backing>().map_err(|_| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "外部拥有者类型不匹配",
                )
            })?;

            // SAFETY: backing.buffer 为有效 CVPixelBufferRef。
            unsafe { NativePixelBuffer::retain(backing.buffer.cast()) }.ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InternalError,
                    "无法保留 CVPixelBuffer",
                )
            })
        }

        fn export_image(&self, image: &ImageSurface) -> Result<NativeEncoderFrame> {
            if let Some(batch) = self
                .pool
                .upgrade()
                .and_then(|pool| pool.batch_for(image.lease().descriptor()))
            {
                batch.commit();
            }
            let native = self.buffer(image.lease().descriptor())?;

            Ok(NativeEncoderFrame::new(
                native,
                Some(Box::new(image.clone())),
            ))
        }
    }

    struct NativeP010Pack {
        bridge: Arc<Bridge>,
        session: Mutex<Option<((u32, u32, ColorSpec), PixelTransfer)>>,
    }

    impl ComputeProviding for NativeP010Pack {
        fn supports(&self, r: &ComputeRequest) -> bool {
            r.kernel == super::NATIVE_P010_PACK
                && r.image_input_count == 1
                && r.buffer_input_count == 0
                && r.output_count == 1
                && r.output.width % 2 == 0
                && r.output.height % 2 == 0
                && r.output.color == pano_camera_dji::DisplayTarget::Rec709.color()
                && r.output.sample == SampleType::Unorm16
                && r.output.bits_per_sample == 10
                && r.output.channels == ChannelOrder::Yuv420SemiPlanar
                && r.output.valid()
                && r.parameter_bytes
                    == pano_recipe_studio::host_compute::P010EncodeKernelParameters::BYTES
        }

        fn submit(
            &self,
            r: &ComputeRequest,
            images: &[ImageSurface],
            buffers: &[BufferSurface],
            params: &[u8],
            outputs: &mut [WritableLease],
        ) -> Result<Vec<ResourceLease>> {
            let invalid = || {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::IncompatibleSurface,
                    "invalid native P010 packing surfaces",
                )
            };
            let ([input], [output]) = (images, outputs) else {
                return Err(invalid());
            };
            let p =
                pano_recipe_studio::host_compute::P010EncodeKernelParameters::from_bytes(params)
                    .ok_or_else(invalid)?;
            if !self.supports(r)
                || !buffers.is_empty()
                || (p.width, p.height) != (r.output.width, r.output.height)
                || input.domain() != METAL_DOMAIN
                || output.descriptor().domain != METAL_DOMAIN
                || (input.descriptor().width, input.descriptor().height) != (p.width, p.height)
                || input.descriptor().sample != SampleType::Float16
                || input.descriptor().channels != ChannelOrder::Rgba
            {
                return Err(invalid());
            }
            input.lease().ready().wait()?;
            let src = self.bridge.buffer(input.lease().descriptor())?;
            let dst = self.bridge.buffer(output.descriptor())?;
            let key = (p.width, p.height, r.output.color);
            let mut cached = self.session.lock().map_err(|_| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InternalError,
                    "原生 P010 转换会话锁已失效",
                )
            })?;
            if cached.as_ref().is_none_or(|(k, _)| *k != key) {
                *cached = Some((
                    key,
                    PixelTransfer::new(p.width, p.height, r.output.color, r.output.color)?,
                ));
            }
            let (_, session) = cached.as_ref().ok_or_else(invalid)?;
            session.transfer_image(&src, &dst, r.output.color)?;
            Ok(vec![
                std::mem::take(output).publish(immediate_completion())?,
            ])
        }
    }

    /// 登记 Apple Metal 原生视频解码器与编码器。
    pub(super) fn register_apple_metal_video_impl(
        context: &MetalContext,
        pool: &Arc<MetalResourcePool>,
        registry: &mut ProviderRegistry,
        device: BackendDeviceId,
        policy: AppleEncoderPolicy,
    ) -> Result<()> {
        let mut cache: sys::CVMetalTextureCacheRef = core::ptr::null_mut();
        // SAFETY: 创建 CVMetalTextureCache。
        let status = unsafe {
            sys::CVMetalTextureCacheCreate(
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                context.device(),
                core::ptr::null_mut(),
                &raw mut cache,
            )
        };
        if status != 0 || cache.is_null() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "无法创建 CVMetalTextureCache",
            ));
        }

        let bridge = Arc::new(Bridge {
            pool: Arc::downgrade(pool),
            state: Mutex::new(BridgeState {
                cache,
                pools: HashMap::new(),
            }),
        });

        let bridge_dec = bridge.clone();
        let decoder = Arc::new(AppleVideoDecoderFactory::new_native(
            METAL_DOMAIN,
            Arc::new(move |frame| bridge_dec.import(frame)),
        ));

        let bridge_enc = bridge.clone();
        let encoder = Arc::new(AppleVideoEncoderFactory::new_native(
            METAL_DOMAIN,
            Arc::new(move |image| bridge_enc.export_image(image)),
            policy,
        ));

        registry.add::<dyn VideoDecoderFactory>(
            "apple.videotoolbox.metal.decode",
            device,
            decoder,
        )?;
        registry.add::<dyn VideoEncoderFactory>(
            "apple.videotoolbox.metal.encode",
            device,
            encoder,
        )?;

        registry.add::<dyn ComputeProviding>(
            super::NATIVE_P010_PACK,
            device,
            Arc::new(NativeP010Pack {
                bridge: bridge.clone(),
                session: Mutex::new(None),
            }),
        )?;
        let bridge_alloc = bridge;
        // SAFETY: bridge 持有纹理缓存与像素缓冲池，在 Metal 池存活期间保证分配安全。
        unsafe {
            pool.set_p010_allocator(Some(Arc::new(move |desc| bridge_alloc.allocate(desc))));
        }
        Ok(())
    }
}

/// 登记 Apple Metal 原生视频编解码器工厂。
///
/// # Errors
///
/// 当 Metal 上下文不可用、纹理缓存创建失败或系统不支持时返回错误。
pub fn register_apple_metal_video(
    context: &MetalContext,
    pool: &Arc<MetalResourcePool>,
    registry: &mut ProviderRegistry,
    device: BackendDeviceId,
    policy: AppleEncoderPolicy,
) -> Result<()> {
    #[cfg(target_vendor = "apple")]
    {
        sys_bridge::register_apple_metal_video_impl(context, pool, registry, device, policy)
    }

    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (context, pool, registry, device, policy);
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "Apple Metal 视频桥接仅在 Apple 平台支持",
        ))
    }
}
