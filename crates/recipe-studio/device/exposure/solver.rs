// SPDX-License-Identifier: LicenseRef-Proprietary
//! NVIDIA entry points for ordinary and edge exposure on the 1920-column DSP grid.
//! The CPU reference and these kernels share block arithmetic and temporal state.
#![no_std]
#![feature(abi_ptx, core_intrinsics, stdarch_nvptx)]
#![allow(
    internal_features,
    dead_code,
    unused_imports,
    unused_attributes,
    unfulfilled_lint_expectations
)]
#[macro_use]
extern crate alloc;
extern crate core as std;
extern crate self as pano_core;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::{ptr, slice};
pub mod profile {
    pub struct ProfileScope;
    impl ProfileScope {
        #[inline(always)]
        pub fn new(_: &str) -> Self {
            Self
        }
        #[inline(always)]
        pub fn finish(&mut self) {}
    }
}
#[derive(Clone, Copy, Debug)]
pub enum ErrorCode {
    InvalidArgument,
    InvalidFormat,
    OutOfBounds,
}
pub mod domain {
    pub const RUNTIME: u8 = 1;
    pub const CONTRACTS: u8 = 2;
}
#[derive(Debug)]
pub struct Error(ErrorCode);
impl Error {
    pub fn new(_: u8, c: ErrorCode, _: &str) -> Self {
        Self(c)
    }
}
pub type Result<T> = core::result::Result<T, Error>;
pub type Status = Result<()>;
mod device_prelude {
    pub use alloc::vec::Vec;
    pub trait Math: Sized {
        fn mul_add(self, b: Self, c: Self) -> Self;
        fn sqrt(self) -> Self;
        fn powf(self, b: Self) -> Self;
        fn exp(self) -> Self;
        fn cbrt(self) -> Self;
        fn ceil(self) -> Self;
        fn floor(self) -> Self;
    }
    impl Math for f32 {
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            core::intrinsics::fmaf32(self, b, c)
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            core::intrinsics::sqrtf32(self)
        }
        fn powf(self, b: Self) -> Self {
            libm::pow(f64::from(self), f64::from(b)) as f32
        }
        fn cbrt(self) -> Self {
            libm::cbrt(f64::from(self)) as f32
        }
        fn exp(self) -> Self {
            libm::expf(self)
        }
        fn ceil(self) -> Self {
            core::intrinsics::ceilf32(self)
        }
        fn floor(self) -> Self {
            core::intrinsics::floorf32(self)
        }
    }
    impl Math for f64 {
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            core::intrinsics::fmaf64(self, b, c)
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            core::intrinsics::sqrtf64(self)
        }
        fn powf(self, b: Self) -> Self {
            libm::pow(self, b)
        }
        fn cbrt(self) -> Self {
            libm::cbrt(self)
        }
        fn exp(self) -> Self {
            libm::exp(self)
        }
        fn ceil(self) -> Self {
            core::intrinsics::ceilf64(self)
        }
        fn floor(self) -> Self {
            core::intrinsics::floorf64(self)
        }
    }
}
#[path = "../../src/compensation_gains.rs"]
mod compensation_gains;
#[path = "../../src/compensation_histogram.rs"]
mod compensation_histogram;
#[path = "../../src/compensation_postprocess.rs"]
mod compensation_postprocess;
#[path = "../../src/compensation_validation.rs"]
mod compensation_validation;
#[path = "../../src/edge_compensation.rs"]
mod edge_compensation;
use compensation_gains::*;
use compensation_histogram::*;
use compensation_postprocess::*;
use device_prelude::Math;
use edge_compensation::*;
// The statistics shader stores ordinary histogram bins at 7*DSP, edge inputs
// at 55*DSP, and two candidate sets of four colour planes at 158*DSP.
mod layout;
use layout::*;
#[derive(Clone, Copy)]
struct Cursor {
    at: usize,
    end: usize,
}
static mut CURSORS: [Cursor; 2] = [Cursor { at: 0, end: 0 }; 2];
fn which() -> usize {
    unsafe { core::arch::nvptx::_block_idx_x() as usize }
}
// Each of the two scalar block solvers owns its arena. Frame publication swaps
// arenas, so vectors in the previous history remain valid throughout dispatch.
struct Scratch;
unsafe impl GlobalAlloc for Scratch {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe {
            let id = which();
            let c = &mut (*(&raw mut CURSORS))[id];
            let alignment = layout.align().max(16);
            let p = (c.at + alignment - 1) & !(alignment - 1);
            if let Some(next) = p.checked_add(layout.size())
                && next <= c.end
            {
                c.at = next;
                return p as *mut u8;
            }
            core::ptr::null_mut()
        }
    }
    unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
}
#[global_allocator]
static SCRATCH: Scratch = Scratch;
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::intrinsics::abort()
}
#[derive(Default)]
struct OrdinaryState {
    centers: Vec<i32>,
    means: [Vec<f32>; 2],
    history: CompensationHistory,
}
fn initial() -> OrdinaryState {
    let mut st = OrdinaryState {
        centers: (0..64).map(|i| i * 30 + 15).collect(),
        ..Default::default()
    };
    st.means = core::array::from_fn(|_| vec![0.; 64]);
    st.history.gains.values = core::array::from_fn(|_| vec![0.; 64]);
    st.history.gains.classes = vec![1; 64];
    st.history.means = core::array::from_fn(|_| vec![0.; 64]);
    st.history.normalized_histogram = core::array::from_fn(|_| vec![0.; 1536]);
    st.history.similarity = vec![0.; 64];
    st
}
unsafe fn store<T>(p: *mut u8, v: T) {
    let v = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(v));
    unsafe { p.cast::<*mut T>().write(v) }
}
unsafe fn prior<'a, T>(p: *const u8) -> &'a T {
    unsafe { &*p.cast::<*const T>().read() }
}
struct OrdinaryPending {
    boundary: CompensationBoundary,
    gray: CompensationGrayStatistics,
    history: CompensationHistory,
    first: bool,
}
fn ordinary_begin(
    fixed: &[u32],
    out: &mut [f32],
    old: &OrdinaryState,
    first: bool,
) -> Result<OrdinaryPending> {
    let curves = unsafe { slice::from_raw_parts(fixed.as_ptr().add(FIX).cast::<f32>(), 4 * DSP) };
    let peaks = prepared_peaks(fixed, 0);
    let blocks = adjust_block_boundaries(DSP, 30, &old.centers, &peaks)?;
    let areas = areas_from_columns(&blocks.ends, |x| {
        let i = COLUMN_TERMS + x * 3;
        (
            fixed[i] as i32,
            f32::from_bits(fixed[i + 1]),
            f32::from_bits(fixed[i + 2]),
        )
    });
    let bound = CompensationBoundary {
        blocks,
        areas,
        peaks,
        filtered: CompensationHistogramSummary {
            gray: [curves[..DSP].to_vec(), curves[2 * DSP..3 * DSP].to_vec()],
            ..Default::default()
        },
    };
    // Histogram descriptors are independent of the moving seam bounds.
    let shapes = unsafe {
        slice::from_raw_parts(
            fixed
                .as_ptr()
                .add(FIX + 8 * DSP)
                .cast::<BlockHistogramShape>(),
            64,
        )
    };
    let gray = gray_from_shapes(
        &bound.filtered,
        &bound.blocks,
        &bound.areas,
        30,
        &old.means,
        DSP,
        64,
        |b| shapes[b],
    );
    for b in 0..64 {
        out[b * 16] = bound.blocks.ends[b] as f32;
        let begin = if b == 0 { 0 } else { bound.blocks.ends[b - 1] };
        let trusted = bound.blocks.ends[b] > begin && trusted_color_block(&gray, b)?;
        out[b * 16 + 13] = f32::from(u8::from(trusted));
    }
    Ok(OrdinaryPending {
        boundary: bound,
        gray,
        history: old.history.clone(),
        first,
    })
}
fn ordinary_gains(pending: &OrdinaryPending, sums: &[f32]) -> Result<CompensationBlockGains> {
    // Each of the 16 planes has already been summed in increasing column order
    // inside the true dynamic bounds. Each block is now one observation.
    let OrdinaryPending {
        boundary: bound,
        gray,
        history,
        ..
    } = pending;
    let packed = CompensationBlocks {
        ends: (1..=64).collect(),
        ..Default::default()
    };
    let color = CompensationColorStatistics {
        counts: sums[0..256].iter().map(|&v| v as i32).collect(),
        y: sums[256..512].to_vec(),
        cr: sums[512..768].to_vec(),
        cb: sums[768..1024].to_vec(),
    };
    let factors = adjust_gain_factors(
        gray,
        &bound.areas,
        &CompensationGainFactorOptions::default(),
    )?;
    calculate_gains(
        &color,
        gray,
        &packed,
        &bound.areas,
        &factors,
        &history.gains,
        &CompensationGainOptions::default(),
    )
}

fn ordinary_final(
    pending: &OrdinaryPending,
    gains: &CompensationBlockGains,
    post: &[f32],
    out: &mut [f32],
) -> Result<OrdinaryState> {
    let bound = &pending.boundary;
    let gray = &pending.gray;
    let filtered = CompensationBlockGains {
        classes: gains.classes.clone(),
        values: read_planes(post, FINAL),
    };
    let means = read_planes(post, MEANS);
    let spatial = smooth_spatial_gains(&filtered, &means, &bound.blocks)?;
    for b in 0..64 {
        let block = &mut out[16 * b..][..16];
        block[0] = bound.blocks.ends[b] as f32;
        block[1] = bound.blocks.peak_groups[b] as f32;
        block[2] = bound.areas.coverage[b];
        block[3] = bound.areas.overlap_valid[b] as f32;
        block[4] = spatial.gains.classes[b] as f32;
        for c in 0..6 {
            block[5 + c] = spatial.gains.values[c][b];
        }
        for eye in 0..2 {
            block[11 + eye] = spatial.means[eye][b];
        }
    }
    for eye in 0..2 {
        out[1024 + eye * DSP..1024 + (eye + 1) * DSP].copy_from_slice(&bound.filtered.gray[eye]);
    }
    Ok(OrdinaryState {
        centers: bound.blocks.centers.clone(),
        means: spatial.means.clone(),
        history: CompensationHistory {
            gains: spatial.gains,
            means: spatial.means,
            normalized_histogram: gray.normalized_histogram.clone(),
            similarity: gray.similarity.clone(),
        },
    })
}
struct EdgePending {
    interpolation_stats: EdgeCompensationSpatialStatistics,
    searched: EdgeSearchedBoundary,
    gray: EdgeGrayStatistics,
    options: EdgeFrameOptions,
    state: EdgeFrameState,
}
fn edge_begin(
    fixed: &[u32],
    out: &mut [f32],
    w: usize,
    roi: usize,
    lsc: bool,
    preceding: i32,
    old: Option<&EdgeFrameState>,
) -> Result<EdgePending> {
    let init = initialize_edge_compensation(w, roi)?;
    let mut op = init.options;
    op.preceding_overlap = preceding;
    op.solver.disable_brightness_boost = lsc;
    let state = old.cloned().unwrap_or(init.state);
    let peaks = prepared_peaks(fixed, 1);
    let boundary = update_edge_boundary(&peaks, &state.centers, DSP, op.block_width)?;
    let areas = edge_areas_from_columns(&boundary.ends, |x| {
        let i = COLUMN_TERMS + 3 * DSP + x * 2;
        (fixed[i], f32::from_bits(fixed[i + 1]))
    });
    let searched = EdgeSearchedBoundary {
        curves: Default::default(),
        peaks,
        boundary,
        areas,
    };
    let shapes =
        unsafe { slice::from_raw_parts(fixed.as_ptr().add(EDGE_SHAPES).cast::<f32>(), 64 * 35) };
    let gray = EdgeGrayStatistics {
        histogram: core::array::from_fn(|eye| shapes[eye * 1024..(eye + 1) * 1024].to_vec()),
        similarity: shapes[2048..2112].to_vec(),
        peak_mass: shapes[2112..2176].to_vec(),
        spread: shapes[2176..2240].to_vec(),
    };
    for b in 0..64 {
        out[16 * b] = searched.boundary.ends[b] as f32;
        out[16 * b + 3] = searched.areas.overlap_valid[b] as f32;
        out[16 * b + 4] = searched.areas.classes[b] as f32;
    }
    Ok(EdgePending {
        interpolation_stats: EdgeCompensationSpatialStatistics {
            histogram: gray.histogram.clone(),
            groups: searched.boundary.groups.clone(),
        },
        searched,
        gray,
        options: op,
        state,
    })
}
fn edge_gains(p: &EdgePending, regions: &[f32]) -> Result<EdgeCompensationBlocks> {
    let EdgePending {
        searched,
        gray,
        options,
        state,
        ..
    } = p;
    let blocks = EdgeCompensationBlocks {
        gains: state.gains.clone(),
        ends: searched.boundary.ends.clone(),
        overlap_valid: searched.areas.overlap_valid.clone(),
        classes: searched.areas.classes.clone(),
    };
    let region = EdgeRegionStatistics {
        means: core::array::from_fn(|k| regions[k * 512..(k + 1) * 512].to_vec()),
        valid: core::array::from_fn(|eye| {
            regions[(6 + eye) * 512..(7 + eye) * 512]
                .iter()
                .map(|&v| v as i32)
                .collect()
        }),
    };
    let solved = solve_edge_regions(
        region,
        &blocks,
        gray,
        &searched.areas.mismatch,
        options.solver,
    )?;
    Ok(solved.blocks)
}

fn edge_final(
    p: &EdgePending,
    gains: &EdgeCompensationBlocks,
    post: &[f32],
    out: &mut [f32],
) -> Result<EdgeFrameState> {
    let EdgePending {
        searched,
        gray,
        options,
        state,
        ..
    } = p;
    let mut clipped = gains.clone();
    clipped.gains = read_planes(post, FINAL);
    let mut history = state.history.clone();
    history.classes.clone_from(&searched.areas.previous_classes);
    let stats = &p.interpolation_stats;
    let temporal = smooth_edge_temporal_gains(
        &clipped,
        &stats,
        &history,
        &gray.peak_mass,
        EdgeCompensationTemporalOptions {
            first_frame: state.first_frame,
            strength: options.temporal_strength,
            preceding_overlap: options.preceding_overlap,
        },
    )?;
    clipped.gains = smooth_edge_with_weights(
        &temporal.gains,
        EDGE_SPATIAL_Y_STRENGTH,
        EDGE_SPATIAL_CHROMA_STRENGTH,
        |b, direction| unsafe {
            post.as_ptr()
                .add(SPATIAL_POWER)
                .cast::<f64>()
                .add(direction * BLOCKS + b)
                .read()
        },
    );
    for b in 0..64 {
        let d = &mut out[b * 16..][..16];
        let blk = &clipped;
        d[0] = blk.ends[b] as f32;
        d[3] = blk.overlap_valid[b] as f32;
        d[4] = blk.classes[b] as f32;
        for eye in 0..2 {
            for c in 0..3 {
                d[5 + eye * 3 + c] = blk.gains[2 * c + eye][b];
            }
        }
    }
    let history = EdgeCompensationHistory {
        y_gains: core::array::from_fn(|eye| clipped.gains[eye].clone()),
        histogram: gray.histogram.clone(),
        similarity: gray.similarity.clone(),
        classes: clipped.classes,
    };
    Ok(EdgeFrameState {
        centers: searched.boundary.centers.clone(),
        gains: clipped.gains,
        history,
        first_frame: false,
    })
}
const FIX: usize = HIST_WORDS;
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn reduce_exposure_histograms(data: *const u32, fixed: *mut u32) {
    unsafe {
        let i = which() * 128 + idx();
        if i >= FIX {
            return;
        }
        if i < 5120 {
            let edge = i >= 3072;
            let n = if edge { 16 } else { 24 };
            let plane = if edge { i - 3072 } else { i };
            let eye = plane / (64 * n);
            let block = plane / n % 64;
            let bin = plane % n;
            let mut sum = 0;
            for x in block * 30..block * 30 + 30 {
                let offset = if edge {
                    126 * DSP + (eye * DSP + x) * 16 + bin
                } else {
                    7 * DSP + x * 48 + eye * 24 + bin
                };
                sum += data.add(offset).read();
            }
            fixed.add(i).write(sum);
        } else {
            let j = i - 5120;
            let x = j % DSP;
            let eye = j / DSP;
            let input = data.add(3 * DSP + x * 4 + 2 * eye);
            let value = (f32::from_bits(input.read()) * 255.)
                / (f32::from_bits(input.add(1).read()) + 1e-5);
            fixed.add(i).write(value.to_bits());
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn exposure_histogram_shapes(fixed: *mut u32) {
    unsafe {
        let b = which();
        if ty() == 1 {
            let first = fixed.add(3072 + b * 16).cast::<i32>();
            let shape = edge_histogram_shape([
                slice::from_raw_parts(first, 16),
                slice::from_raw_parts(first.add(1024), 16),
            ]);
            let dst = fixed.add(EDGE_SHAPES).cast::<f32>();
            for eye in 0..2 {
                core::ptr::copy_nonoverlapping(
                    shape.histogram[eye].as_ptr(),
                    dst.add(eye * 1024 + b * 16),
                    16,
                );
            }
            for (plane, v) in [shape.similarity, shape.peak_mass, shape.spread]
                .into_iter()
                .enumerate()
            {
                dst.add(2048 + plane * 64 + b).write(v);
            }
            return;
        }
        let first = fixed.add(b * 24).cast::<i32>();
        let second = first.add(64 * 24);
        let shape = block_histogram_shape(
            [
                slice::from_raw_parts(first, 24),
                slice::from_raw_parts(second, 24),
            ],
            0.35,
        );
        fixed
            .add(FIX + 8 * DSP)
            .cast::<BlockHistogramShape>()
            .add(b)
            .write(shape);
    }
}

/// Each direction has a loop-carried dependency. Keep its previous sample in a
/// register and process the eight independent eye/direction curves concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn filter_exposure_curves(
    data: *const u32,
    fixed: *mut u32,
    alpha: f32,
) {
    unsafe {
        let plane = which();
        let eye = (plane % 4) / 2;
        let reverse = plane % 2 == 1;
        let input = |i: usize| {
            if plane >= 4 {
                f32::from_bits(data.add((58 + plane - 4) * DSP + i).read())
            } else {
                let x = if reverse { DSP - 1 - i } else { i };
                f32::from_bits(fixed.add(5120 + eye * DSP + x).read())
            }
        };
        let mut previous = input(DSP - 1);
        for i in 0..DSP {
            let current = input(i);
            previous = alpha.mul_add(previous - current, current);
            fixed.add(FIX + plane * DSP + i).write(previous.to_bits());
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn combine_exposure_curves(fixed: *mut u32) {
    unsafe {
        let x = which() * 128 + idx();
        if x >= DSP {
            return;
        }
        for k in 0..4 {
            let left = fixed.add(FIX + k * 2 * DSP + x);
            let right = fixed.add(FIX + (k * 2 + 1) * DSP + DSP - 1 - x);
            left.write(
                ((f32::from_bits(left.read()) + f32::from_bits(right.read())) * 0.5).to_bits(),
            );
        }
    }
}
/// Compact candidates in increasing column order before the reference tie-sensitive sort.
fn prepared_peaks(fixed: &[u32], branch: usize) -> Vec<i32> {
    let mut candidates = Vec::new();
    for tile in 0..64 {
        let offset = PEAK_TILES + (branch * 64 + tile) * TILE_WORDS;
        let count = fixed[offset] as usize;
        for pair in fixed[offset + 1..offset + 1 + count * 2].chunks_exact(2) {
            candidates.push((pair[0] as i32, f32::from_bits(pair[1])));
        }
    }
    select_boundary_peaks(DSP, 30, candidates)
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prepare_exposure_columns(
    data: *const u32,
    fixed: *mut u32,
    height: u32,
    edge_threshold: f32,
) {
    unsafe {
        let branch = ty();
        let tile = which() * 32 + idx();
        if tile >= 64 {
            return;
        }
        let peaks = fixed.add(PEAK_TILES + (branch * 64 + tile) * TILE_WORDS);
        let curve = fixed.add(FIX + branch * 4 * DSP).cast::<f32>();
        let input = data.add(branch * 55 * DSP);
        let mut count = 0;
        for x in tile * 30..(tile + 1) * 30 {
            if x + 1 < DSP {
                let strength = (curve.add(x + 1).read() - curve.add(x).read()).abs();
                if strength > 0.7 {
                    peaks.add(1 + 2 * count).write(x as u32);
                    peaks.add(2 + 2 * count).write(strength.to_bits());
                    count += 1;
                }
            }
            let left = input.add(x).read() as i32;
            let right = input.add(DSP + x).read() as i32;
            let matches = input.add(2 * DSP + x).read() as i32;
            if branch == 0 {
                let (valid, cover, mismatch) = area_column(left, right, matches, height as i32);
                let dst = fixed.add(COLUMN_TERMS + 3 * x);
                dst.write(valid as u32);
                dst.add(1).write(cover.to_bits());
                dst.add(2).write(mismatch.to_bits());
            } else {
                let (valid, mismatch) =
                    edge_area_column(left, right, matches, height as i32, edge_threshold);
                let dst = fixed.add(COLUMN_TERMS + 3 * DSP + 2 * x);
                dst.write(valid);
                dst.add(1).write(mismatch.to_bits());
            }
        }
        peaks.write(count as u32);
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn reduce_exposure_regions(
    data: *const u32,
    meta: *const f32,
    stats: *mut f32,
    h: u32,
) {
    unsafe {
        let b = which();
        let region = idx();
        if ty() == 1 {
            let plane = region;
            let lo = if b == 0 {
                0
            } else {
                meta.add((b - 1) * 16).read() as usize
            };
            let hi = meta.add(b * 16).read() as usize;
            let trusted = meta.add(b * 16 + 13).read() != 0.;
            let src = data.add((158 + 16 * usize::from(trusted) + plane) * DSP);
            let mut sum = 0.0f32;
            for x in lo..hi {
                let raw = src.add(x).read();
                sum += if plane < 4 {
                    raw as f32
                } else {
                    f32::from_bits(raw)
                };
            }
            stats.add(4096 + plane * 64 + b).write(sum);
            return;
        }
        if region >= 8 {
            return;
        }
        let base = meta.add(EDGE);
        let lo = if b == 0 {
            0
        } else {
            base.add((b - 1) * 16).read() as usize
        };
        let hi = base.add(b * 16).read() as usize;
        let class = base.add(b * 16 + 4).read() as i32;
        let capacity = if base.add(b * 16 + 3).read() != 0. {
            h as usize * 30 / 16
        } else {
            120
        };
        let threshold = capacity.min((hi - lo) * 4) as f32;
        let mut sums = [[0f32; 4]; 2];
        for eye in 0..2 {
            for plane in 0..4 {
                let src = data.add((62 + eye * 32 + plane * 8 + region) * DSP);
                for x in lo..hi {
                    sums[eye][plane] += f32::from_bits(src.add(x).read());
                }
            }
        }
        let populated = sums[0][3] != 0. && sums[1][3] != 0.;
        let i = b * 8 + region;
        for eye in 0..2 {
            for c in 0..3 {
                let mean = if populated {
                    (sums[eye][c] / (sums[eye][3] + 1e-4)) * 255.0
                } else {
                    1.0
                };
                stats.add((2 * c + eye) * 512 + i).write(mean);
            }
            stats
                .add((6 + eye) * 512 + i)
                .write(u32::from(sums[eye][3] > threshold && class == 1) as f32);
        }
    }
}
// Two independent 64-lane workgroups reuse the region workspace after the
// block gains have consumed it. Each lane owns one block in every output plane.
const BLOCKS: usize = 64;
const MEANS: usize = 6 * BLOCKS;
const FINAL: usize = MEANS + 2 * BLOCKS;
const SPATIAL_POWER: usize = FINAL + 6 * BLOCKS;
const POST_WORDS: usize = SPATIAL_POWER + 4 * BLOCKS;

fn read_planes<const N: usize>(data: &[f32], offset: usize) -> [Vec<f32>; N] {
    core::array::from_fn(|i| data[offset + i * BLOCKS..offset + (i + 1) * BLOCKS].to_vec())
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prepare_exposure_gains(
    work: *mut u8,
    regions: *const f32,
    arena: usize,
) {
    unsafe {
        let branch = which();
        let dst = work.add(branch * arena);
        if branch == 0 {
            let gains =
                ordinary_gains(prior(dst), slice::from_raw_parts(regions.add(4096), 1024)).unwrap();
            store(dst.add(8), gains);
        } else {
            let gains = edge_gains(prior(dst), slice::from_raw_parts(regions, 4096)).unwrap();
            store(dst.add(8), gains);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn postprocess_exposure_blocks(
    work: *const u8,
    post: *mut f32,
    arena: usize,
) {
    unsafe {
        let branch = which();
        let b = idx();
        let base = work.add(branch * arena);
        let post = post.add(branch * POST_WORDS);
        if branch == 0 {
            let p = prior::<OrdinaryPending>(base);
            let g = prior::<CompensationBlockGains>(base.add(8));
            let (y, means) =
                interpolated_block(g, &p.gray, &p.boundary.blocks, &p.boundary.areas, DSP, b);
            for c in 0..6 {
                post.add(c * 64 + b)
                    .write(if c % 3 == 0 { y[c / 3] } else { g.values[c][b] });
            }
            for eye in 0..2 {
                post.add(MEANS + eye * 64 + b).write(means[eye]);
            }
            core::arch::nvptx::_syncthreads();
            if b < 2 {
                let v = post.add(3 * b * 64);
                let a = v.add(1).read();
                let z = v.add(62).read();
                v.write(a.mul_add(0.65, z * 0.35));
                v.add(63).write(a.mul_add(0.35, z * 0.65));
            }
            core::arch::nvptx::_syncthreads();
            let values = &*post.cast::<[[f32; 64]; 6]>();
            let overlap = p.boundary.areas.overlap_valid[b] != 0;
            let mut row = gain_outlier_block(values, g.classes[b], overlap, b);
            if !p.first {
                row = temporal_block(
                    row,
                    &p.gray,
                    overlap,
                    &p.history.gains,
                    &p.history.normalized_histogram,
                    CompensationTemporalOptions {
                        first_frame: false,
                        y_scale: 0.7,
                        chroma_scale: 0.4,
                    },
                    b,
                );
            }
            for c in 0..6 {
                post.add(FINAL + c * 64 + b).write(row[c]);
            }
        } else {
            let p = prior::<EdgePending>(base);
            let g = prior::<EdgeCompensationBlocks>(base.add(8));
            for direction in 0..2 {
                post.add(SPATIAL_POWER)
                    .cast::<f64>()
                    .add(direction * BLOCKS + b)
                    .write(edge_spatial_power(&p.interpolation_stats, b, direction));
            }
            let v = interpolated_edge_block(
                g,
                &p.interpolation_stats,
                &p.searched.areas.previous_classes,
                &p.searched.boundary.centers,
                DSP,
                b,
            );
            for c in 0..6 {
                post.add(c * 64 + b).write(v[c]);
            }
            core::arch::nvptx::_syncthreads();
            let values = &*post.cast::<[[f32; 64]; 6]>();
            let row = edge_outlier_block(values, g.classes[b], g.overlap_valid[b] != 0, b);
            for c in 0..6 {
                post.add(FINAL + c * 64 + b).write(row[c]);
            }
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn finish_exposure_blocks(
    work: *mut u8,
    meta: *mut f32,
    regions: *const f32,
    arena_size: usize,
) {
    unsafe {
        if which() == 0 {
            let pending = prior::<OrdinaryPending>(work);
            let next = ordinary_final(
                pending,
                prior(work.add(8)),
                slice::from_raw_parts(regions, POST_WORDS),
                slice::from_raw_parts_mut(meta, EDGE),
            )
            .unwrap();
            let mut next = next;
            let destinations = HistoryPlanes {
                means: core::array::from_fn(|eye| next.history.means[eye].as_mut_ptr()),
                histograms: core::array::from_fn(|eye| {
                    next.history.normalized_histogram[eye].as_mut_ptr()
                }),
            };
            work.add(16).cast::<HistoryPlanes>().write(destinations);
            store(work, next);
            return;
        }
        let dst = work.add(arena_size);
        let p = prior::<EdgePending>(dst);
        let next = edge_final(
            p,
            prior(dst.add(8)),
            slice::from_raw_parts(regions.add(POST_WORDS), POST_WORDS),
            slice::from_raw_parts_mut(meta.add(EDGE), 1024),
        )
        .unwrap();
        let mut next = next;
        let histograms: [*mut f32; 2] =
            core::array::from_fn(|eye| next.history.histogram[eye].as_mut_ptr());
        dst.add(16).cast::<[*mut f32; 2]>().write(histograms);
        store(dst, next);
    }
}
#[repr(C)]
struct HistoryPlanes {
    means: [*mut f32; 2],
    histograms: [*mut f32; 2],
}
/// The block mean is updated in the original 24-bin loop. Each block/eye pair
/// runs that recurrence in order while the other 127 pairs run independently.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn update_exposure_history(
    work: *mut u8,
    previous: *const u8,
    arena: usize,
) {
    unsafe {
        let b = idx();
        let eye = which();
        if ty() == 1 {
            let prior = &prior::<EdgeFrameState>(previous.add(arena))
                .history
                .histogram[eye];
            let pointers = &*work.add(arena + 16).cast::<[*mut f32; 2]>();
            for k in b * 16..(b + 1) * 16 {
                let p = pointers[eye].add(k);
                let current = p.read();
                p.write(f64::from(prior[k] - current).mul_add(0.75, f64::from(current)) as f32);
            }
            return;
        }
        let old = &prior::<OrdinaryState>(previous).history;
        let dst = &*work.add(16).cast::<HistoryPlanes>();
        let mean = dst.means[eye].add(b).read();
        let mut prior_mean = old.means[eye][b];
        for bin in 0..24 {
            let i = b * 24 + bin;
            let p = dst.histograms[eye].add(i);
            let current = p.read();
            p.write(
                f64::from(old.normalized_histogram[eye][i] - current)
                    .mul_add(0.75, f64::from(current)) as f32,
            );
            prior_mean = f64::from(prior_mean - mean).mul_add(0.8, f64::from(mean)) as f32;
        }
        dst.means[eye].add(b).write(prior_mean);
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn solve_exposure(
    fixed: *const u32,
    out: *mut f32,
    work: *mut u8,
    prev: *const u8,
    arena_size: usize,
    w: u32,
    roi: u32,
    first: u32,
    lsc: u32,
    preceding: i32,
) {
    unsafe {
        let id = which();
        let dst = work.add(arena_size * id);
        let previous = prev.add(arena_size * id);
        (*(&raw mut CURSORS))[id] = Cursor {
            at: dst as usize + 128,
            end: dst as usize + arena_size,
        };

        let w = w as usize;
        if id == 0 {
            let start: OrdinaryState;
            let old = if first != 0 {
                start = initial();
                &start
            } else {
                prior(previous)
            };
            let next = ordinary_begin(
                slice::from_raw_parts(fixed, FIXED_WORDS),
                slice::from_raw_parts_mut(out, 1024 + 2 * DSP),
                old,
                first != 0,
            )
            .unwrap();
            store(dst, next);
        } else {
            let old = if first != 0 {
                None
            } else {
                Some(prior(previous))
            };
            let next = edge_begin(
                slice::from_raw_parts(fixed, FIXED_WORDS),
                slice::from_raw_parts_mut(out.add(1024 + 2 * DSP), 1024),
                w,
                roi as usize,
                lsc != 0,
                preceding,
                old,
            )
            .unwrap();
            store(dst, next);
        }
    }
}

// Sixteen floats per ordinary/edge block. Ordinary column means follow its
// 64 block records; the edge records follow the two DSP-width mean planes.
const EDGE: usize = 1024 + 2 * DSP;
fn idx() -> usize {
    unsafe { core::arch::nvptx::_thread_idx_x() as usize }
}
fn ty() -> usize {
    unsafe { core::arch::nvptx::_block_idx_y() as usize }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn expand_exposure(meta: *const f32, expanded: *mut f32, w: u32) {
    unsafe {
        let w = w as usize;
        let b = which();
        let edge = ty() != 0;
        let base = if edge { meta.add(EDGE) } else { meta };
        let end = |b: usize| {
            if b == 63 {
                w
            } else {
                (base.add(16 * b).read() * (w as f32 / DSP as f32)) as usize
            }
        };
        let low = if b == 0 { 0 } else { end(b - 1) };
        let high = end(b);
        let blk = base.add(16 * b);
        let weight: f32 = if b < 2 || b >= 62 { 0.1 } else { 0.75 };
        let mut x = low + idx();
        while x < high {
            for eye in 0..2 {
                let stride = if edge { 3 } else { 4 };
                let ch = if edge { 8 + eye * 3 } else { eye * 4 };
                for c in 0..stride {
                    let val = if c < 3 {
                        blk.add(5 + eye * 3 + c).read()
                    } else {
                        let pos = (DSP as f32 / w as f32)
                            .mul_add(x as f32 + 0.5, -0.5)
                            .clamp(0.0, DSP as f32);
                        let i = pos as usize;
                        let frac = pos - i as f32;
                        let gray = meta.add(1024 + eye * DSP);
                        let g = (1.0 - frac)
                            .mul_add(gray.add(i).read(), frac * gray.add((i + 1) % DSP).read());
                        let m = blk.add(11 + eye).read();
                        weight.mul_add(g / 255.0 - m, m)
                    };
                    expanded.add((ch + c) * w + x).write(val);
                }
            }
            x += 128;
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn filter_exposure(
    meta: *const f32,
    expanded: *const f32,
    filtered: *mut f32,
    w: u32,
) {
    unsafe {
        let w = w as usize;
        let ch = which();
        let rev = ty() != 0;
        let edge = ch >= 8;
        let base = if edge { meta.add(EDGE) } else { meta };
        let span = if edge {
            w as f32 * 0.013_020_833
        } else {
            w as f32 * 0.007_812_5
        };
        let same = (if edge {
            -2.590_267_2_f32
        } else {
            -1.897_12_f32
        } / span.max(20.))
        .exp();
        let different = (if edge {
            -2.995_732_3_f32
        } else {
            -1.609_438_f32
        } / span.max(25.))
        .exp();
        let src = expanded.add(ch * w);
        let dst = filtered.add((14 * usize::from(rev) + ch) * w);
        let mut previous = src.add(if rev { 0 } else { w - 1 }).read();
        let end = |b: usize| {
            if b == 63 {
                w
            } else {
                (base.add(16 * b).read() * (w as f32 / DSP as f32)) as usize
            }
        };
        for k in 0..64 {
            let b = if rev { 63 - k } else { k };
            let neighbor = (if rev { b + 1 } else { b + 63 }) % 64;
            let a = base.add(b * 16);
            let n = base.add(neighbor * 16);
            let related = a.add(3).read() == n.add(3).read()
                && a.add(4).read() == n.add(4).read()
                && (edge || a.add(1).read() == n.add(1).read());
            let enabled = edge || (a.add(2).read() >= 0.01 && n.add(2).read() >= 0.01);
            let weight = if related { same } else { different };
            let lo = if b == 0 { 0 } else { end(b - 1) };
            let hi = end(b);
            for j in 0..hi - lo {
                let x = if rev { hi - 1 - j } else { lo + j };
                let v = src.add(x).read();
                previous = if enabled {
                    weight.mul_add(previous - v, v)
                } else {
                    v
                };
                dst.add(x).write(previous);
            }
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn publish_exposure(filtered: *const f32, out: *mut f32, w: u32) {
    unsafe {
        let w = w as usize;
        let x = which() * 128 + idx();
        if x >= w {
            return;
        }
        for ch in 0..14 {
            let first = filtered.add(ch * w + x).read();
            let second = filtered.add((14 + ch) * w + x).read();
            let index = if ch < 8 {
                (ch / 4) * 4 * w + x * 4 + ch % 4
            } else {
                8 * w + ((ch - 8) / 3) * 3 * w + x * 3 + (ch - 8) % 3
            };
            out.add(index).write((first + second) * 0.5);
        }
    }
}
