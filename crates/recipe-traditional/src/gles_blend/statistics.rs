// SPDX-License-Identifier: LicenseRef-Proprietary

use super::*;
use pano_contracts::ImageDescriptor;
use pano_recipe_studio1211::exposure_field::{
    ExposureColumnStatistics, ExposureHistogramColumnStatistics, ExposurePipelineOptions,
    solve_exposure_from_columns,
};

pub(super) const SHADER: &str = include_str!("../../shaders/gles_statistics.glsl");

fn read_words(api: &GlApi, buffer: GlUint, count: usize) -> Result<Vec<u32>> {
    let mut words = vec![0u32; count];
    // SAFETY: u32 has no padding or invalid bit patterns, and the slice is exclusively borrowed.
    let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), count * 4) };
    read_packed_image(api, buffer, bytes)?;
    Ok(words)
}

impl GlesBlend {
    pub(super) fn resident_statistics(
        &mut self,
        d: ImageDescriptor,
        buffers: [GlUint; 2],
        coverage: f32,
        exposure: &mut ExposurePipelineOptions<'_>,
    ) -> Result<(ExposureGainField, WarpedMaskBoundaries)> {
        let _profile =
            pano_core::profile::ProfileScope::new("PISFlowAB GPU exposure solver and statistics");
        let mut context = self.context.lock().map_err(|_| context_error())?;
        let api = &self.api;
        let _restore = RestoreBinding {
            api,
            binding: api.current_binding(),
            context_display: context.display(),
        };
        context.make_current()?;
        let program = context.compute_program("traditional.statistics", SHADER)?;
        let cache = self.cache.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "GLES statistics cache unavailable",
            )
        })?;
        let (w, h) = (d.width as usize, d.height as usize);
        let target = GL_SHADER_STORAGE_BUFFER;
        let mask = cache.buffer("statistics.mask", target, w * h.div_ceil(32) * 4)?;
        let summary = cache.buffer("statistics.summary", target, w * 57 * 4)?;
        api.use_program(program);
        for (i, object) in [buffers[0], buffers[1], mask, summary]
            .into_iter()
            .enumerate()
        {
            api.bind_buffer_base(target, i as u32, object);
        }
        let loc = |name| api.get_uniform_location(program, name);
        api.uniform_2i(loc("size"), d.width as i32, d.height as i32);
        api.uniform_1i(loc("mode"), 0);
        api.uniform_1i(loc("bgra"), i32::from(d.channels == ChannelOrder::Bgra));
        let min_byte = (0..=255)
            .find(|&b| b as f32 / 255.0 >= coverage)
            .unwrap_or(255);
        api.uniform_1i(loc("coverage_byte"), min_byte);
        api.uniform_1f(
            loc("valid_difference"),
            exposure.histogram_prepass.valid_difference_threshold,
        );
        api.uniform_1f(
            loc("masked_difference"),
            exposure.histogram_prepass.masked_difference_threshold,
        );
        api.uniform_1f(loc("zero"), 0.0);
        let dispatch = || {
            api.dispatch_compute(d.width.div_ceil(64), 1, 1);
            api.memory_barrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            check_gl_error(api, "PIS exposure statistics")
        };
        dispatch()?;
        let mut histograms = Vec::with_capacity(w);
        let mut boundaries = WarpedMaskBoundaries {
            first_image_last_valid_row: Vec::with_capacity(w),
            second_image_first_valid_row: Vec::with_capacity(w),
        };
        for col in read_words(api, summary, w * 57)?.chunks_exact(57) {
            histograms.push(ExposureHistogramColumnStatistics {
                upper_valid_height: col[0] as i32,
                lower_valid_height: col[1] as i32,
                valid_pair_count: col[2] as i32,
                gray_info: std::array::from_fn(|i| f32::from_bits(col[3 + i])),
                upper_histogram: std::array::from_fn(|i| col[7 + i] as i32),
                lower_histogram: std::array::from_fn(|i| col[31 + i] as i32),
            });
            boundaries.first_image_last_valid_row.push(col[55] as i32);
            boundaries.second_image_first_valid_row.push(col[56] as i32);
        }
        let gains = solve_exposure_from_columns(
            h,
            &histograms,
            exposure.block_analysis,
            exposure.device_type,
            exposure.temporal_state.as_deref_mut(),
            |options| {
                let mut config = Vec::with_capacity(w * 4);
                for x in 0..w {
                    let b = &options.histogram_blocks[options.column_to_block[x] as usize];
                    let begin = h as i32 - options.lower_valid_height[x];
                    let end = options.upper_valid_height[x];
                    let trusted = b.peak >= 0.99
                        && b.cosine_similarity >= 0.75
                        && (b.mean_upper - b.mean_lower).abs() < 0.3
                        && (end - begin) as f32 / h as f32 > 0.95
                        && b.valid != 4;
                    config.extend([begin, end, i32::from(trusted), 0]);
                }
                cache.upload_buffer("statistics.geometry", target, &config)?;
                api.bind_buffer_base(
                    target,
                    4,
                    cache.buffer("statistics.geometry", target, w * 16)?,
                );
                api.uniform_1i(loc("mode"), 1);
                dispatch()?;
                Ok(read_words(api, summary, w * 16)?
                    .chunks_exact(16)
                    .map(|col| ExposureColumnStatistics {
                        sample_count: std::array::from_fn(|i| col[i] as i32),
                        sum_y: std::array::from_fn(|i| f32::from_bits(col[4 + i])),
                        sum_cr: std::array::from_fn(|i| f32::from_bits(col[8 + i])),
                        sum_cb: std::array::from_fn(|i| f32::from_bits(col[12 + i])),
                    })
                    .collect())
            },
        )?;
        Ok((gains, boundaries))
    }
}
