// SPDX-License-Identifier: LicenseRef-Proprietary
//! Ordered FP32 accumulation for dense layers with FP16 storage.
use super::*;

// Limit the extra im2col workspace. Other geometries use the direct convolution kernel.
const MAX_COLUMN_BYTES: usize = 64 * 1024 * 1024;
fn window_span(output_channels: usize, width: usize) -> usize {
    if width % 8 == 0 && output_channels >= 192 {
        8
    } else {
        4
    }
}

pub(super) fn prepare_convolutions(
    context: &Arc<CudaContext>,
    graph: &MilGraph,
) -> Result<(Option<DeviceBuffer>, BTreeMap<String, DeviceBuffer>)> {
    let mut max_bytes = 0;
    let mut weights = BTreeMap::new();
    for op in graph.ops.iter().filter(|op| op.kind == "conv") {
        let activation = &graph.values[op.reference("x")?];
        let weight = op.reference("weight")?;
        let filter = &graph.values[weight];
        let output = &op.outputs[0];
        let ([batch, oc, oh, ow], [_, ic, kh, kw]) =
            (output.shape.as_slice(), filter.shape.as_slice())
        else {
            continue;
        };
        if activation.shape.len() != 4
            || activation.shape[1] != *ic
            || output.dtype != MilDType::Fp16
            || (*oc < 16 && *oc != 2)
        {
            continue;
        }
        let k = ic * kh * kw;
        let packed = (*kh, *kw) == (3, 3)
            && oc % 2 == 0
            && ow % 4 == 0
            && (oh * ow <= 4096 || (*oc <= 32 && *oh % 3 == 0 && oh * ow <= 96 * 768))
            && graph.constants.contains_key(weight);
        let span = window_span(*oc, *ow);
        let row_bytes = if packed {
            (ow / span) * (span + 2).div_ceil(4) * 16 * (3 * ic)
        } else {
            0
        };
        let bytes = [*batch, *oh, row_bytes.max(ow * k * 2)]
            .into_iter()
            .try_fold(1usize, usize::checked_mul);
        let Some(bytes) = bytes.filter(|&n| n <= MAX_COLUMN_BYTES) else {
            continue;
        };
        max_bytes = max_bytes.max(bytes);
        if packed && !weights.contains_key(weight) {
            let original = &graph.constants[weight];
            let mut packed_values = vec![0f32; (k / 3) * oc * 4];
            for ch in 0..*oc {
                for i in 0..k {
                    let v = original.f32_at(ch * k + i)?;
                    packed_values[(i / 3 * oc + ch) * 4 + i % 3] =
                        pano_core::half::decode_binary16(encode_binary16(v));
                }
            }
            // SAFETY: the initialized contiguous f32 array is live throughout the upload.
            let bytes = unsafe {
                std::slice::from_raw_parts(packed_values.as_ptr().cast(), packed_values.len() * 4)
            };
            weights.insert(weight.to_owned(), DeviceBuffer::from_host(context, bytes)?);
        }
    }
    let columns = if max_bytes > 0 {
        Some(DeviceBuffer::alloc(context, max_bytes)?)
    } else {
        None
    };
    Ok((columns, weights))
}

impl MilProgram {
    pub(super) fn compiled_convolution(
        &self,
        stream: pano_sys_nvidia::CUstream,
        runtime: &Runtime,
        x: &str,
        w: &str,
        out: &crate::mil::MilValue,
        bias: u64,
        xshape: &[usize],
        wshape: &[usize],
        [oh, ow]: [usize; 2],
        [sy, sx]: [usize; 2],
        [dy, dx]: [usize; 2],
        [pt, pl]: [i32; 2],
        scratch: &DeviceBuffer,
        leaky_slope: Option<f32>,
    ) -> Result<bool> {
        let (kh, kw) = (wshape[2], wshape[3]);
        let reduction = xshape[1] * kh * kw;

        let channels = wshape[0];
        let positions = oh * ow;
        let span = window_span(channels, ow);
        let filter_rows = xshape[1] * 3;
        let window_vectors = (positions / span) * (span + 2).div_ceil(4);
        if let Some(weights) = self.packed_weights.get(w)
            && (sx, dx) == (1, 1)
            && ow % span == 0
            && xshape[0] * filter_rows * window_vectors <= scratch.bytes() / 16
        {
            if oh >= 6
                && oh % 3 == 0
                && ow % 2 == 0
                && (channels <= 128 || positions <= 4096)
                && (oh, ow) == (xshape[2], xshape[3])
                && (sy, dy) == (1, 1)
            {
                // Small maps need more independent output blocks; deep reductions
                // reuse each weight across six adjacent rows.
                let (kernel, rows, tile_groups, tile_channels, threads) = if oh == 6 {
                    ("conv_patches_short", 3, 4, 8, 32)
                } else if xshape[1] >= 192 && oh % 6 == 0 && channels >= 96 {
                    ("conv_patches_6x2", 6, 16, 4, 64)
                } else {
                    ("conv_patches_3x2", 3, 16, 8, 64)
                };
                let groups = positions / (2 * rows);
                let mut a = Args::default();
                args_reserve(&mut a);
                let mut args = [
                    a.ptr(self.slot_ptr(runtime, x)?),
                    a.ptr(scratch.pointer()),
                    a.int(xshape[1] as i32),
                    a.int(oh as i32),
                    a.int(ow as i32),
                    a.int(pl),
                    a.int(pt),
                    a.int(rows as i32),
                ];
                // SAFETY: (rows+2) float4s per 2*rows outputs fit the checked window workspace.
                unsafe {
                    self.function("pack_patches_3x3")?.launch_on(
                        stream,
                        [
                            (groups * (rows + 2)).div_ceil(128) as u32,
                            xshape[1] as u32,
                            xshape[0] as u32,
                        ],
                        [128, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
                let mut a = Args::default();
                args_reserve(&mut a);
                let mut args = [
                    a.ptr(weights.pointer()),
                    a.ptr(scratch.pointer()),
                    a.ptr(bias),
                    a.ptr(self.slot_ptr(runtime, &out.name)?),
                    a.int(channels as i32),
                    a.int(oh as i32),
                    a.int(ow as i32),
                    a.int(xshape[1] as i32),
                    a.float(leaky_slope.unwrap_or(1.0)),
                ];
                // SAFETY: even channel count, complete 3x2 patches and same-stream producer.
                return unsafe {
                    self.function(kernel)?.launch_on(
                        stream,
                        [
                            groups.div_ceil(tile_groups) as u32,
                            channels.div_ceil(tile_channels) as u32,
                            xshape[0] as u32,
                        ],
                        [threads, 1, 1],
                        0,
                        &mut args,
                    )
                }
                .map(|_| true);
            }
            if leaky_slope.is_some() {
                return Ok(false);
            }
            let mut args = Args::default();
            args_reserve(&mut args);
            let mut pack = [
                args.ptr(self.slot_ptr(runtime, x)?),
                args.ptr(scratch.pointer()),
                args.int(xshape[1] as i32),
                args.int(xshape[2] as i32),
                args.int(xshape[3] as i32),
                args.int(oh as i32),
                args.int(ow as i32),
                args.int(sy as i32),
                args.int(dy as i32),
                args.int(pl),
                args.int(pt),
                args.int(span as i32),
            ];
            // SAFETY: each block packs one checked slice of the window workspace.
            unsafe {
                self.function("pack_windows_3x3")?.launch_on(
                    stream,
                    [
                        window_vectors.div_ceil(128) as u32,
                        filter_rows as u32,
                        xshape[0] as u32,
                    ],
                    [128, 1, 1],
                    0,
                    &mut pack,
                )?;
            }
            let mut args = Args::default();
            args_reserve(&mut args);
            let mut apply = [
                args.ptr(weights.pointer()),
                args.ptr(scratch.pointer()),
                args.ptr(bias),
                args.ptr(self.slot_ptr(runtime, &out.name)?),
                args.int(channels as i32),
                args.int(positions as i32),
                args.int(filter_rows as i32),
            ];
            let (kernel, tile_width, tile_channels, threads) = if span == 8 {
                ("conv_windows_8", 128, 8, 64)
            } else {
                ("conv_windows_4", 16, 16, 32)
            };
            // SAFETY: channels are paired, span divides the row width, and the same
            // stream orders packing before all reads of the batch's windows.
            return unsafe {
                self.function(kernel)?.launch_on(
                    stream,
                    [
                        positions.div_ceil(tile_width) as u32,
                        channels.div_ceil(tile_channels) as u32,
                        xshape[0] as u32,
                    ],
                    [threads, 1, 1],
                    0,
                    &mut apply,
                )
            }
            .map(|_| true);
        }
        if leaky_slope.is_some() {
            return Ok(false);
        }
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(self.slot_ptr(runtime, x)?),
            args.ptr(scratch.pointer()),
            args.int(xshape[1] as i32),
            args.int(xshape[2] as i32),
            args.int(xshape[3] as i32),
            args.int(oh as i32),
            args.int(ow as i32),
            args.int(kh as i32),
            args.int(kw as i32),
            args.int(sy as i32),
            args.int(sx as i32),
            args.int(dy as i32),
            args.int(dx as i32),
            args.int(pl),
            args.int(pt),
        ];
        let contiguous = kh == 1
            && kw == 1
            && sy == 1
            && sx == 1
            && pl == 0
            && pt == 0
            && (oh, ow) == (xshape[2], xshape[3]);
        let cols = if contiguous {
            self.slot_ptr(runtime, x)?
        } else {
            let (name, rows) = if (kh, kw) == (3, 3) {
                ("columns_3x3_h", xshape[1])
            } else {
                ("mil_im2col", reduction)
            };
            // SAFETY: scratch holds N*K*OH*OW half values; stream orders its use and reuse.
            unsafe {
                self.function(name)?.launch_on(
                    stream,
                    [
                        (oh * ow).div_ceil(128) as u32,
                        rows as u32,
                        xshape[0] as u32,
                    ],
                    [128, 1, 1],
                    0,
                    &mut list,
                )?;
            }
            scratch.pointer()
        };
        self.tiled_gemm(
            stream,
            [
                self.slot_ptr(runtime, w)?,
                cols,
                bias,
                self.slot_ptr(runtime, &out.name)?,
            ],
            [wshape[0], oh * ow, reduction],
            [0, reduction * oh * ow],
            xshape[0],
            "gemm_nn",
            true,
        )
        .map(|_| true)
    }
    pub(super) fn tiled_gemm(
        &self,
        stream: pano_sys_nvidia::CUstream,
        ptrs: [u64; 4],
        mnk: [usize; 3],
        strides: [usize; 2],
        batch: usize,
        kernel: &'static str,
        bias_rows: bool,
    ) -> Result<()> {
        let [m, n, k] = mnk;
        let mut args = Args::default();
        args_reserve(&mut args);
        let mut list = [
            args.ptr(ptrs[0]),
            args.ptr(ptrs[1]),
            args.ptr(ptrs[2]),
            args.ptr(ptrs[3]),
            args.int(m as i32),
            args.int(n as i32),
            args.int(k as i32),
            args.int(strides[0] as i32),
            args.int(strides[1] as i32),
            args.int(i32::from(bias_rows)),
        ];
        let f = self.function(kernel)?;
        // SAFETY: input/output shapes and batch strides come from the checked MIL op.
        unsafe {
            f.launch_on(
                stream,
                [n.div_ceil(64) as u32, m.div_ceil(64) as u32, batch as u32],
                [256, 1, 1],
                0,
                &mut list,
            )
        }
    }
}
