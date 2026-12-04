// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA surface writes into persistent, immutable OpenGL eye textures.

use crate::context::CudaEvent;
use crate::{CudaContext, cuda_api::check_cuda};
use pano_contracts::{Completion, CompletionSignal, CompletionState, ResourceLease, WritableLease};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_nvidia as sys;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Condvar, Mutex, MutexGuard},
};

const GL_TEXTURE_2D: u32 = 0x0DE1;

/// An asynchronous worker first submits the producer on its GPU stream, then publishes
/// the recorded event. CPU readers wait for the event; CUDA consumers enqueue a dependency.
#[derive(Default)]
pub struct CudaSubmission {
    result: Mutex<Option<Result<Completion>>>,
    submitted: Condvar,
}

impl CudaSubmission {
    fn result(&self) -> MutexGuard<'_, Option<Result<Completion>>> {
        self.result.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Publish the recorded producer event or propagate submission failure to all waiters.
    pub fn resolve(&self, result: Result<Completion>) -> Result<()> {
        let mut slot = self.result();
        if slot.is_some() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InternalError,
                "CUDA submission already settled",
            ));
        }
        let status = result.as_ref().map(|_| ()).map_err(Clone::clone);
        *slot = Some(result);
        drop(slot);
        self.submitted.notify_all();
        status
    }

    /// Wake consumers when a conversion job was dropped before it published its event.
    pub fn cancel_unsubmitted(&self) {
        let mut slot = self.result();
        if slot.is_none() {
            *slot = Some(Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "CUDA worker stopped before submission",
            )));
            drop(slot);
            self.submitted.notify_all();
        }
    }

    fn event(&self) -> Result<Completion> {
        let slot = self
            .submitted
            .wait_while(self.result(), |v| v.is_none())
            .unwrap_or_else(|e| e.into_inner());
        slot.as_ref().expect("waited for submission").clone()
    }

    pub(crate) fn wait_on(&self, stream: sys::CUstream) -> Result<()> {
        let completion = self.event()?;
        if let Some(event) = completion.native_signal::<CudaEvent>() {
            return event.wait_on(stream);
        }
        completion.wait()
    }
}

impl CompletionSignal for CudaSubmission {
    fn state(&self) -> CompletionState {
        match self.result().clone() {
            None => CompletionState::Pending,
            Some(Ok(event)) => event.state(),
            Some(Err(_)) => CompletionState::Failed,
        }
    }
    fn wait(&self) -> Result<()> {
        self.event()?.wait()
    }
    fn error(&self) -> Option<Error> {
        match self.result().clone()? {
            Ok(event) => event.error(),
            Err(error) => Some(error),
        }
    }
}

/// A submitted CUDA/graphics access. The writer owns it until its event completes.
pub struct TextureAccess {
    finished: Arc<CudaEvent>,
    surfaces: Vec<sys::CUsurfObject>,
    leases: Vec<ResourceLease>,
}

impl TextureAccess {
    /// CUDA marker immediately following the stream-ordered unmap.
    pub fn completion(&self) -> Completion {
        Completion::new(self.finished.clone())
    }

    /// Publish the written allocations with their graphics dependency and hold them through unmap.
    ///
    /// # Errors
    /// Invalid writable allocations are drained before their storage is released.
    pub fn publish_outputs<const N: usize>(
        &mut self,
        outputs: [WritableLease; N],
        ready: Completion,
    ) -> Result<Vec<ResourceLease>> {
        if outputs.iter().any(|output| !output.valid()) {
            self.finished.wait()?;
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Invalid texture output lease",
            ));
        }
        let mut published = Vec::with_capacity(N);
        for output in outputs {
            let lease = output.publish(ready.clone())?;
            self.leases.push(lease.clone());
            published.push(lease);
        }
        Ok(published)
    }
}

/// Owns registrations and a nonblocking stream dedicated to accessing immutable OpenGL texture storage.
pub struct GlTextureSurfaces {
    ctx: Arc<CudaContext>,
    stream: sys::CUstream,
    registrations: BTreeMap<u32, sys::CUgraphicsResource>,
    pending: VecDeque<TextureAccess>,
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
            pending: VecDeque::new(),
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
        // SAFETY: the synchronous entry retains its caller's storage through this wait.
        let complete = unsafe { self.submit_mapped(textures, Vec::new(), launch) }?;
        complete.finished.wait()?;
        let _guard = self.ctx.enter()?;
        self.reap()
    }

    fn destroy_surfaces(
        &self,
        surfaces: impl IntoIterator<Item = sys::CUsurfObject>,
    ) -> Result<()> {
        let api = &self.ctx.api().cuda;
        let mut result = Ok(());
        for surface in surfaces.into_iter().filter(|s| *s != 0) {
            // SAFETY: the caller has observed the marker after the last kernel using the handle.
            result = result.and(check_cuda(
                api,
                unsafe { api.cuSurfObjectDestroy(surface) },
                "release GL surface",
            ));
        }
        result
    }

    fn reap(&mut self) -> Result<()> {
        while let Some(first) = self.pending.front() {
            match first.finished.state() {
                CompletionState::Ready => (),
                CompletionState::Pending => break,
                _ => first.finished.wait()?,
            }
            let access = self.pending.pop_front().expect("front was present");
            self.destroy_surfaces(access.surfaces)?;
        }
        Ok(())
    }

    fn resource_for(&mut self, name: u32) -> Result<sys::CUgraphicsResource> {
        use std::collections::btree_map::Entry;
        match self.registrations.entry(name) {
            Entry::Occupied(entry) => Ok(*entry.get()),
            Entry::Vacant(entry) => {
                let api = &self.ctx.api().cuda;
                let mut resource = std::ptr::null_mut();
                // SAFETY: callers enter this CUDA context and retain the immutable GL storage.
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
                Ok(*entry.insert(resource))
            }
        }
    }

    /// Register pool storage ahead of its first frame without mapping it or issuing GPU work.
    ///
    /// # Safety
    /// The textures must belong to the current GL share group and outlive this writer.
    /// # Errors
    /// Returns the CUDA context or interop registration error.
    pub unsafe fn register_textures(&mut self, textures: &[u32]) -> Result<()> {
        let _guard = self.ctx.enter()?;
        for &name in textures {
            self.resource_for(name)?;
        }
        Ok(())
    }

    /// Enqueue mapping, kernel work and unmapping on one stream. Retain its operands
    /// and surface descriptors until the exact event following this access is complete.
    ///
    /// # Safety
    /// The requirements of `with_mapped` apply. The leases or caller must retain all
    /// input and output storage through completion, including on failure and cancellation.
    pub unsafe fn submit_mapped<const N: usize>(
        &mut self,
        textures: [u32; N],
        leases: Vec<ResourceLease>,
        launch: impl FnOnce([sys::CUsurfObject; N], sys::CUstream) -> Result<()>,
    ) -> Result<&mut TextureAccess> {
        let _guard = self.ctx.enter()?;
        self.reap()?;
        let mut resources = [std::ptr::null_mut(); N];
        for (slot, name) in resources.iter_mut().zip(textures) {
            *slot = self.resource_for(name)?;
        }
        let api = &self.ctx.api().cuda;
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
        // Unmapping on the producer stream orders later graphics commands after the
        // kernel. Neither the input leases nor the CUDA surface objects can be reused yet.
        // SAFETY: every entry is still mapped and is released exactly once on this stream.
        let unmap =
            unsafe { api.cuGraphicsUnmapResources(N as u32, resources.as_mut_ptr(), self.stream) };
        let marker = result
            .and(check_cuda(api, unmap, "unmap GL textures"))
            .and_then(|()| CudaEvent::record(&self.ctx, self.stream));
        match marker {
            Ok(finished) => {
                self.pending.push_back(TextureAccess {
                    finished,
                    surfaces: surfaces.to_vec(),
                    leases,
                });
                Ok(self.pending.back_mut().expect("just queued this access"))
            }
            Err(error) => {
                // A callback or event recording can fail after launching part of a frame.
                self.ctx.synchronize_stream(self.stream)?;
                self.destroy_surfaces(surfaces)?;
                Err(error)
            }
        }
    }
}

impl Drop for GlTextureSurfaces {
    fn drop(&mut self) {
        if let Ok(_guard) = self.ctx.enter() {
            if let Some(last) = self.pending.back() {
                // Every marker is on the same stream, including the final unmap.
                if last.finished.wait().is_err() {
                    let _ = self.ctx.synchronize_stream(self.stream);
                }
            }
            while let Some(access) = self.pending.pop_front() {
                let _ = self.destroy_surfaces(access.surfaces);
            }
            for &resource in self.registrations.values() {
                // SAFETY: the owning texture pool is still live; every write drained the stream.
                unsafe { self.ctx.api().cuda.cuGraphicsUnregisterResource(resource) };
            }
        }
        self.ctx.destroy_stream(self.stream);
    }
}

#[cfg(test)]
mod submission_tests {
    use super::*;
    use pano_contracts::CompletionSource;

    #[test]
    fn published_marker_preserves_pending_and_failure() {
        let job = CudaSubmission::default();
        let source = Arc::new(CompletionSource::new());
        assert_eq!(job.state(), CompletionState::Pending);
        job.resolve(Ok(Completion::new(source.clone()))).unwrap();
        job.cancel_unsubmitted();
        assert_eq!(job.state(), CompletionState::Pending);
        source.signal_cancelled();
        assert!(job.wait().is_err());
        assert_eq!(job.state(), CompletionState::Cancelled);
    }

    #[test]
    fn abandoned_job_wakes_a_waiting_consumer() {
        let job = CudaSubmission::default();
        std::thread::scope(|scope| {
            let consumer = scope.spawn(|| job.wait());
            job.cancel_unsubmitted();
            assert!(consumer.join().unwrap().is_err());
        });
        assert!(job.resolve(Ok(Completion::immediate())).is_err());
        assert_eq!(job.state(), CompletionState::Failed);
    }
}
