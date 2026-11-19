// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA surface writes into persistent, immutable OpenGL eye textures.

use crate::{CudaContext, cuda_api::check_cuda};
use pano_core::Result;
use pano_sys_nvidia as sys;
use std::{collections::BTreeMap, sync::Arc};

const GL_TEXTURE_2D: u32 = 0x0DE1;

/// Owns registrations and a nonblocking stream dedicated to accessing immutable OpenGL texture storage.
pub struct GlTextureSurfaces {
    ctx: Arc<CudaContext>,
    stream: sys::CUstream,
    registrations: BTreeMap<u32, sys::CUgraphicsResource>,
}

// SAFETY: driver handles belong to the primary context. Methods enter that context
// and only one thread can submit or change registrations at a time.
unsafe impl Send for GlTextureSurfaces {}

impl GlTextureSurfaces {
    /// # Errors
    /// Propagates stream creation errors.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Ok(Self {
            ctx: ctx.clone(),
            stream: ctx.create_stream()?,
            registrations: BTreeMap::new(),
        })
    }

    /// Access a group of GL surfaces in a single mapping interval. Wait for this stream
    /// before returning the input leases to the decoder or publishing to the renderer.
    ///
    /// # Safety
    /// All distinct names must denote exclusively leased GL_TEXTURE_2D storage in the
    /// current share group. All registered storage must outlive the writer. The callback
    /// must address only the mapped extents and enqueue its work on the supplied stream.
    /// # Errors
    /// Returns the first registration, mapping, kernel or synchronization error.
    pub unsafe fn with_mapped<const N: usize>(
        &mut self,
        textures: [u32; N],
        launch: impl FnOnce([sys::CUsurfObject; N], sys::CUstream) -> Result<()>,
    ) -> Result<()> {
        let _guard = self.ctx.enter()?;
        let api = &self.ctx.api().cuda;
        let mut resources = [std::ptr::null_mut(); N];
        for (slot, name) in resources.iter_mut().zip(textures) {
            let entry = self.registrations.entry(name);
            *slot = *match entry {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    let mut resource = std::ptr::null_mut();
                    // SAFETY: caller retains immutable texture storage for the registration lifetime.
                    check_cuda(
                        api,
                        unsafe {
                            api.cuGraphicsGLRegisterImage(
                                &raw mut resource,
                                name,
                                GL_TEXTURE_2D,
                                sys::CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST,
                            )
                        },
                        "register GL texture",
                    )?;
                    e.insert(resource)
                }
            };
        }
        // SAFETY: both resources are registered and exclusively leased.
        check_cuda(
            api,
            unsafe { api.cuGraphicsMapResources(N as u32, resources.as_mut_ptr(), self.stream) },
            "map GL textures",
        )?;
        let mut surfaces = [0; N];
        let result = (|| {
            for (surface, resource) in surfaces.iter_mut().zip(resources) {
                let mut array = std::ptr::null_mut();
                // SAFETY: the texture has one array at mip and array index zero.
                check_cuda(
                    api,
                    unsafe {
                        api.cuGraphicsSubResourceGetMappedArray(&raw mut array, resource, 0, 0)
                    },
                    "map GL array",
                )?;
                let mut desc = sys::CUDA_RESOURCE_DESC::default();
                desc.resType = sys::CU_RESOURCE_TYPE_ARRAY;
                desc.res.array.hArray = array;
                // SAFETY: descriptor references a live mapped surface-writable array.
                check_cuda(
                    api,
                    unsafe { api.cuSurfObjectCreate(surface, &raw const desc) },
                    "create GL surface",
                )?;
            }
            launch(surfaces, self.stream)
        })();
        // A partial launch can have enqueued work even when the callback returns an error.
        let mut result = result.and(self.ctx.synchronize_stream(self.stream));
        for surface in surfaces.into_iter().filter(|&s| s != 0) {
            // SAFETY: all kernels accessing these surface objects have finished.
            result = result.and(check_cuda(
                api,
                unsafe { api.cuSurfObjectDestroy(surface) },
                "release GL surface",
            ));
        }
        // SAFETY: release both resources together, before publishing to the second GL context.
        result
            .and(check_cuda(
                api,
                unsafe {
                    api.cuGraphicsUnmapResources(N as u32, resources.as_mut_ptr(), self.stream)
                },
                "unmap GL textures",
            ))
            .and(self.ctx.synchronize_stream(self.stream))
    }
}

impl Drop for GlTextureSurfaces {
    fn drop(&mut self) {
        if let Ok(_guard) = self.ctx.enter() {
            for &resource in self.registrations.values() {
                // SAFETY: the owning texture pool is still live; every write drained the stream.
                unsafe { self.ctx.api().cuda.cuGraphicsUnregisterResource(resource) };
            }
        }
        self.ctx.destroy_stream(self.stream);
    }
}
