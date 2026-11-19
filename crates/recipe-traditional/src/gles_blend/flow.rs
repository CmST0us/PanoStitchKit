// SPDX-License-Identifier: LicenseRef-Proprietary
//! Bidirectional PIS patch search on the decoder's CUDA context.
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_nvidia::{CudaContext, CudaFunction, CudaModule, DeviceBuffer};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Layer {
    pixels: u64,
    gradient: u64,
    sparse: u64,
    dense: u64,
    tensors: u64,
    seeds: u64,
    previous: u64,
    initial: u64,
    scratch: u64,
    arguments: u64,
    w: i32,
    h: i32,
    pw: i32,
    ph: i32,
    prevw: i32,
    prevh: i32,
    scale: i32,
}

struct Storage {
    buffer: DeviceBuffer,
    width: usize,
    height: usize,
}

impl Storage {
    fn layout(ctx: &Arc<CudaContext>, w: usize, h: usize) -> Result<Self> {
        let n = 2 * w * h;
        let p = 2 * ((w - 8) / 5 + 1) * ((h - 8) / 5 + 1);
        Ok(Self {
            buffer: DeviceBuffer::alloc(
                ctx,
                16 + n * (12 + 8 + 8) + p * (8 + 20 + 16 + 8 + 8 + 16),
            )?,
            width: w,
            height: h,
        })
    }

    fn layer(&self, scale: usize, previous: Option<Layer>) -> Layer {
        let (w, h) = (self.width, self.height);
        let (pw, ph) = ((w - 8) / 5 + 1, (h - 8) / 5 + 1);
        let (n, p) = ((2 * w * h) as u64, (2 * pw * ph) as u64);
        let pixels = self.buffer.pointer();
        let gradient = pixels + 12 * n;
        let dense = gradient + 8 * n;
        let sparse = dense + 8 * n;
        let tensors = sparse + 8 * p;
        let seeds = tensors + 20 * p;
        let initial = seeds + 16 * p;
        let scratch = initial + 8 * p;
        let arguments = (scratch + 8 * p + 15) & !15;
        let previous = previous.unwrap_or_default();
        Layer {
            pixels,
            gradient,
            sparse,
            dense,
            tensors,
            seeds,
            initial,
            scratch,
            arguments,
            previous: previous.dense,
            w: w as i32,
            h: h as i32,
            pw: pw as i32,
            ph: ph as i32,
            prevw: previous.w,
            prevh: previous.h,
            scale: scale as i32,
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct History {
    colors: u64,
    flow: u64,
    filtered_x: u64,
    initialized: i32,
}

pub(super) struct PisCudaSolver {
    context: Arc<CudaContext>,
    _module: CudaModule,
    low: CudaFunction,
    downsample: CudaFunction,
    gradient: CudaFunction,
    seeds: CudaFunction,
    relax: CudaFunction,
    propagate: CudaFunction,
    densify: CudaFunction,
    temporal: CudaFunction,
    filter_x: CudaFunction,
    filter_y: CudaFunction,
    storage: Option<([Storage; 2], DeviceBuffer)>,
    initialized: bool,
}
impl PisCudaSolver {
    pub(super) fn new(context: Arc<CudaContext>) -> Result<Self> {
        let module = CudaModule::load(&context, include_bytes!("../../shaders/pis_flow.ptx"))?;
        Ok(Self {
            context,
            low: module.function("prepare_low")?,
            downsample: module.function("downsample")?,
            gradient: module.function("gradient")?,
            seeds: module.function("prepare_seeds")?,
            relax: module.function("relax")?,
            propagate: module.function("propagate")?,
            densify: module.function("densify")?,
            temporal: module.function("filter_time")?,
            filter_x: module.function("filter_x")?,
            filter_y: module.function("filter_y")?,
            _module: module,
            storage: None,
            initialized: false,
        })
    }
    // Called exclusively while the shared rendering context owns all three buffers.
    pub(super) fn solve(
        &mut self,
        buffers: [u32; 2],
        grid: u32,
        size: [usize; 2],
        bgra: bool,
    ) -> Result<()> {
        let ctx = self.context.clone();
        let [width, height] = size;
        let bytes = width * height * 4;
        let invalid = || {
            Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Invalid resident PIS buffer geometry",
            )
        };
        // The default two-level PIS grid adds eight wrap samples on each side.
        let wrap = ((height * 69) >> 10) * 8;
        let w = width + wrap;
        if width < 2 || w / 2 < 8 || height / 2 < 8 {
            return Err(invalid());
        }
        if self.storage.is_none() {
            self.storage = Some((
                [
                    Storage::layout(&ctx, w, height)?,
                    Storage::layout(&ctx, w / 2, height / 2)?,
                ],
                DeviceBuffer::alloc(&ctx, w * height * 32)?,
            ));
        }
        let (levels, history) = self.storage.as_ref().ok_or_else(invalid)?;
        if levels[0].width != w || levels[0].height != height {
            return Err(invalid());
        }
        let mut fine = levels[0].layer(0, None);
        let mut coarse = levels[1].layer(1, None);
        fine.previous = coarse.dense;
        fine.prevw = coarse.w;
        fine.prevh = coarse.h;
        let mut h = History {
            colors: history.pointer(),
            flow: history.pointer() + (w * height * 8) as u64,
            filtered_x: history.pointer() + (w * height * 24) as u64,
            initialized: i32::from(self.initialized),
        };
        let mut width = width as i32;
        let mut bgra = i32::from(bgra);
        let stream = std::ptr::null_mut();
        let layer_ptr = (&raw mut fine).cast();
        // SAFETY: the caller holds the GL context and cache for the whole call. The three
        // buffers are disjoint, and mappings are checked for the exact work extents.
        unsafe {
            ctx.with_mapped_gl_buffer(buffers[0], false, |mut a, ca| {
                ctx.with_mapped_gl_buffer(buffers[1], false, |mut b, cb| {
                    ctx.with_mapped_gl_buffer(grid, true, |mut output, co| {
                        if ca < bytes || cb < bytes || co < 2 * bytes {
                            return Err(invalid());
                        }
                        let pixels = (w * height) as u32;
                        let groups = pixels.div_ceil(128);
                        self.low.launch_on(
                            stream,
                            [groups, 2, 1],
                            [128, 1, 1],
                            0,
                            &mut [
                                layer_ptr,
                                (&raw mut a).cast(),
                                (&raw mut b).cast(),
                                (&raw mut width).cast(),
                                (&raw mut bgra).cast(),
                            ],
                        )?;
                        self.downsample.launch_on(
                            stream,
                            [((coarse.w * coarse.h) as u32).div_ceil(128), 2, 1],
                            [128, 1, 1],
                            0,
                            &mut [(&raw mut coarse).cast(), layer_ptr],
                        )?;
                        for mut layer in [coarse, fine] {
                            let n = layer.w * layer.h;
                            let ptr = (&raw mut layer).cast();
                            let p = (layer.pw * layer.ph) as u32;

                            // SAFETY: Layer is the repr(C) by-value CUDA argument. All regions are disjoint,
                            // sized in Storage::layout, and remain live until the CUDA/GL mapping is released.
                            self.gradient.launch_on(
                                stream,
                                [(n as u32).div_ceil(128), 2, 1],
                                [128, 1, 1],
                                0,
                                &mut [ptr],
                            )?;
                            self.seeds.launch_on(
                                stream,
                                [p.div_ceil(4), 2, 1],
                                [128, 1, 1],
                                2048,
                                &mut [ptr],
                            )?;
                            for mut reverse in [0i32, 1] {
                                for mut pass in 0..6i32 {
                                    self.relax.launch_on(
                                        stream,
                                        [p.div_ceil(4), 2, 1],
                                        [128, 1, 1],
                                        2048,
                                        &mut [
                                            ptr,
                                            (&raw mut reverse).cast(),
                                            (&raw mut pass).cast(),
                                        ],
                                    )?;
                                }
                                self.propagate.launch_on(
                                    stream,
                                    [2, 1, 1],
                                    [32 * layer.ph as u32, 1, 1],
                                    512 * layer.ph as u32,
                                    &mut [ptr, (&raw mut reverse).cast()],
                                )?;
                            }
                            self.densify.launch_on(
                                stream,
                                [(n as u32).div_ceil(128), 2, 1],
                                [128, 1, 1],
                                0,
                                &mut [ptr],
                            )?;
                        }
                        self.temporal.launch_on(
                            stream,
                            [groups, 1, 1],
                            [128, 1, 1],
                            0,
                            &mut [
                                layer_ptr,
                                (&raw mut h).cast(),
                                (&raw mut a).cast(),
                                (&raw mut b).cast(),
                                (&raw mut width).cast(),
                                (&raw mut bgra).cast(),
                            ],
                        )?;
                        let groups = (width as u32 * height as u32).div_ceil(128);
                        self.filter_x.launch_on(
                            stream,
                            [groups, 1, 1],
                            [128, 1, 1],
                            0,
                            &mut [layer_ptr, (&raw mut h).cast(), (&raw mut width).cast()],
                        )?;
                        self.filter_y.launch_on(
                            stream,
                            [groups, 1, 1],
                            [128, 1, 1],
                            0,
                            &mut [
                                layer_ptr,
                                (&raw mut h).cast(),
                                (&raw mut width).cast(),
                                (&raw mut output).cast(),
                            ],
                        )
                    })
                })
            })
        }?;
        self.initialized = true;
        Ok(())
    }
}
