// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 光流的后处理与时域滤波。
//!
//! 后处理分两步：先做一次固定的 5×5 可分离滤波，再把左右两条边的 10 列接起来平滑一次
//! ——全景图的左右边界在球面上是同一条缝，不接起来会在成片正后方留下一道折线。
//!
//! 时域滤波按像素的运动量决定信任多少上一帧：静止区域强平滑、运动区域几乎不平滑。它是
//! **有状态**的，状态就是上一帧的两路图像与输出光流。

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::flow_field::{FlowBuffer, FlowSpan};
use crate::half_rounding::{self, HalfRounding, round_to_half};
use crate::image_view::{ImageBuffer, ImageSpan, channel_index};
use crate::parallel_for::parallel_for_each_row_mut;

/// 边界接合的列数。取值来自参考实现的 edgeProcess 构造参数。
pub const FLOW_EDGE_WIDTH: usize = 10;
/// 边界接合的均值核边长。
pub const FLOW_EDGE_KERNEL: usize = 5;

const MAXIMUM_SIDE: usize = 16384;

/// 运动量的缩放，着色器烘焙值。
#[expect(clippy::excessive_precision, reason = "系数与着色器源码逐字一致")]
const MOTION_SCALE: f32 = 0.637_499_988_079_071;

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// `OpenCV` 的 `BORDER_REFLECT_101`：边界像素本身不重复。
fn reflect101(mut index: i64, size: usize) -> usize {
    if size <= 1 {
        return 0;
    }
    let last = (size - 1) as i64;
    while index < 0 || index > last {
        index = if index < 0 { -index } else { 2 * last - index };
    }
    index as usize
}

fn copy_flow(source: &FlowSpan<'_>) -> FlowBuffer {
    let mut output = FlowBuffer::zeroed(source.width, source.height);
    for y in 0..source.height {
        let length = source.width * 2;
        output.values[y * output.row_stride..y * output.row_stride + length]
            .copy_from_slice(&source.row(y)[..length]);
    }
    output
}

fn validate_finite(flow: &FlowSpan<'_>, what: &str) -> Status {
    for y in 0..flow.height {
        if flow.row(y)[..flow.width * 2]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(invalid(what));
        }
    }
    Ok(())
}

/// 把左右两条边的 [`FLOW_EDGE_WIDTH`] 列接起来平滑。
///
/// 顺序是：拼接 → 中间 10 列取均值抹平 → 5×5 均值滤波（边界用 reflect101）→ 写回两侧。
///
/// # Errors
///
/// 布局非法时透传；宽度不足 10 返回 [`ErrorCode::Unsupported`]。
pub fn wrap_flow_edges(source: &FlowSpan<'_>) -> Result<FlowBuffer> {
    const EDGE: usize = FLOW_EDGE_WIDTH;
    const SPAN: usize = EDGE * 2;
    const RADIUS: i64 = (FLOW_EDGE_KERNEL / 2) as i64;
    source.validate()?;
    if source.width < EDGE {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "边界接合要求光流宽度至少为 10",
        ));
    }

    let index = |y: usize, x: usize, channel: usize| (y * SPAN + x) * 2 + channel;
    let mut raw = vec![0.0f32; source.height * SPAN * 2];
    let mut smoothed = vec![0.0f32; raw.len()];

    // 把右端 10 列接在左端 10 列之前：拼出来的 20 列里，第 10 列就是全景图的那条缝。
    for y in 0..source.height {
        for x in 0..EDGE {
            for channel in 0..2 {
                raw[index(y, x, channel)] = source.at(source.width - EDGE + x, y, channel);
                raw[index(y, EDGE + x, channel)] = source.at(x, y, channel);
            }
        }
    }

    // 缝两侧各 5 列取同一个均值。不做这一步，后面的平滑只会把台阶抹圆，不会把它抹平。
    let center_begin = EDGE / 2;
    let center_end = (EDGE * 3) / 2;
    for y in 0..source.height {
        for channel in 0..2 {
            let mut average = 0.0f32;
            for x in center_begin..center_end {
                average += raw[index(y, x, channel)];
            }
            average /= EDGE as f32;
            for x in center_begin..center_end {
                raw[index(y, x, channel)] = average;
            }
        }
    }

    let denominator = (FLOW_EDGE_KERNEL * FLOW_EDGE_KERNEL) as f32;
    for y in 0..source.height {
        for x in 0..SPAN {
            for channel in 0..2 {
                let mut sum = 0.0f32;
                for dy in -RADIUS..=RADIUS {
                    let sy = reflect101(y as i64 + dy, source.height);
                    for dx in -RADIUS..=RADIUS {
                        let sx = reflect101(x as i64 + dx, SPAN);
                        sum += raw[index(sy, sx, channel)];
                    }
                }
                smoothed[index(y, x, channel)] = sum / denominator;
            }
        }
    }

    let mut output = copy_flow(source);
    for y in 0..source.height {
        for x in 0..EDGE {
            for channel in 0..2 {
                output.values[y * output.row_stride + (source.width - EDGE + x) * 2 + channel] =
                    smoothed[index(y, x, channel)];
                output.values[y * output.row_stride + x * 2 + channel] =
                    smoothed[index(y, EDGE + x, channel)];
            }
        }
    }
    Ok(output)
}

/// 固定的 5×5 可分离滤波再接边界接合。
///
/// 两个方向的系数**不相等**：垂直方向比水平方向低一个 ulp。这是从 MPS 的 k5x1/k1x5 核
/// 实测出来的，不是笔误。
///
/// # Errors
///
/// 尺寸或输入非法返回 [`ErrorCode::InvalidArgument`]；输出含非有限值返回
/// [`ErrorCode::InvalidFormat`]。
pub fn finish_fused_flow(flow: &FlowSpan<'_>) -> Result<FlowBuffer> {
    // 实测的 MPS k5x1RGBA1X1Yf / k1x5RGBA1X12Yf 系数（十六进制浮点 0x1.99999ap-3 与
    // 0x1.999998p-3）。垂直方向低一个 ulp。
    const HORIZONTAL: f32 = f32::from_bits(0x3e4c_cccd);
    const VERTICAL: f32 = f32::from_bits(0x3e4c_cccc);
    flow.validate()?;
    if flow.width < 10 || flow.height < 3 || flow.width > MAXIMUM_SIDE || flow.height > MAXIMUM_SIDE
    {
        return Err(invalid("后处理要求宽度 >=10、高度 >=3，且都不超过 16384"));
    }
    validate_finite(flow, "后处理的输入含非有限值")?;

    let width = flow.width;
    let height = flow.height;

    let mut horizontal = FlowBuffer::zeroed(width, height);
    let mut filtered = FlowBuffer::zeroed(width, height);
    let stride = width * 2;

    parallel_for_each_row_mut(&mut horizontal.values, stride, height, |y, row| {
        for x in 0..width {
            for channel in 0..2 {
                let mut sum = 0.0f32;
                for dx in -2i32..=2 {
                    let ix = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                    // 顺序累加的 fma，不是一次性求和：中间量保持 float32。
                    sum = flow.at(ix, y, channel).mul_add(HORIZONTAL, sum);
                }
                row[x * 2 + channel] = sum;
            }
        }
    });
    let horizontal_values = &horizontal.values;
    parallel_for_each_row_mut(&mut filtered.values, stride, height, |y, row| {
        for x in 0..width {
            for channel in 0..2 {
                let mut sum = 0.0f32;
                for dy in -2i32..=2 {
                    let iy = (y as i32 + dy).clamp(0, height as i32 - 1) as usize;
                    sum = horizontal_values[iy * stride + x * 2 + channel].mul_add(VERTICAL, sum);
                }
                row[x * 2 + channel] = sum;
            }
        }
    });

    if filtered.values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "后处理的输出含非有限值",
        ));
    }
    wrap_flow_edges(&filtered.span())
}

#[derive(Clone, Debug)]
struct TemporalState {
    first: ImageBuffer,
    second: ImageBuffer,
    previous: FlowBuffer,
    frames: usize,
}

/// 逐帧的时域滤波。状态是上一帧的两路图像与上一帧的输出光流。
///
/// 第一帧直接透传。之后每一帧按运动量算 alpha，上下四分之一的区域上限更低（0.5 vs 0.8）
/// ——那里是天顶与天底，拼接误差本来就大，过度平滑会把真实的形变一起抹掉。
#[derive(Clone, Debug, Default)]
pub struct FusedTemporalFilter {
    state: Option<TemporalState>,
}

fn copy_image(source: &ImageSpan<'_>) -> Result<ImageBuffer> {
    let mut out = ImageBuffer::allocate(source.descriptor)?;
    let stride = out.row_stride;
    for y in 0..source.descriptor.height as usize {
        out.row_mut(y)[..stride].copy_from_slice(&source.row(y)[..stride]);
    }
    Ok(out)
}

impl FusedTemporalFilter {
    /// 没有历史的滤波器。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 清空历史。换片段时必须调用——尺寸或格式变了会被拒绝。
    pub fn reset(&mut self) {
        self.state = None;
    }

    /// 已处理的帧数。
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.state.as_ref().map_or(0, |state| state.frames)
    }

    /// 处理一帧。
    ///
    /// # Errors
    ///
    /// 输入非法、尺寸不一致、含非有限值或片段切换而未 reset 时返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn process(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        fused: &FlowSpan<'_>,
        rounding: HalfRounding,
    ) -> Result<FlowBuffer> {
        first.validate()?;
        second.validate()?;
        fused.validate()?;
        let a = first.descriptor;
        let b = second.descriptor;
        if a.sample != SampleType::Unorm8
            || (a.channels != ChannelOrder::Rgba && a.channels != ChannelOrder::Bgra)
            || b.sample != a.sample
            || b.channels != a.channels
            || a.width != b.width
            || a.height != b.height
            || a.width as usize != fused.width
            || a.height as usize != fused.height
            || a.width as usize > MAXIMUM_SIDE
            || a.height as usize > MAXIMUM_SIDE
        {
            return Err(invalid("时域滤波的图像与光流必须同尺寸且格式受支持"));
        }
        validate_finite(fused, "时域滤波的输入含非有限值")?;
        // 换片段必须显式 reset：把两个片段的历史混在一起，接缝会拖着上一段的形变走好几帧。
        if let Some(state) = &self.state {
            if state.frames != 0
                && (state.first.descriptor.width != a.width
                    || state.first.descriptor.height != a.height
                    || state.first.descriptor.channels != a.channels)
            {
                return Err(invalid("片段已切换，需要先 reset"));
            }
        }

        let width = a.width as usize;
        let height = a.height as usize;
        let next_first = copy_image(first)?;
        let next_second = copy_image(second)?;

        let mut output = FlowBuffer::zeroed(width, height);
        let stride = output.row_stride;

        match self.state.as_ref().filter(|state| state.frames != 0) {
            None => {
                // 第一帧透传：没有历史可混合。
                for y in 0..height {
                    output.values[y * stride..y * stride + width * 2]
                        .copy_from_slice(&fused.row(y)[..width * 2]);
                }
            }
            Some(state) => {
                // 每个运动像素读 12 个 UNORM 值。它们的 half 取值只取决于字节，所以整次调用
                // 只算一遍表。
                let mut normalized = [0.0f32; 256];
                for (index, value) in normalized.iter_mut().enumerate() {
                    *value = round_to_half(index as f32 / 255.0);
                }
                let previous_first = state.first.span();
                let previous_second = state.second.span();
                let red = channel_index(a.channels, 0);
                let blue = channel_index(a.channels, 2);
                let previous_flow = &state.previous;

                parallel_for_each_row_mut(&mut output.values, stride, height, |y, row| {
                    let round_half = half_rounding::select(rounding);
                    for x in 0..width {
                        let difference = |current: &ImageSpan<'_>, previous: &ImageSpan<'_>| {
                            let now = current.pixel(x, y);
                            let before = previous.pixel(x, y);
                            let r = round_half(
                                normalized[now[red] as usize] - normalized[before[red] as usize],
                            )
                            .abs();
                            let g = round_half(
                                normalized[now[1] as usize] - normalized[before[1] as usize],
                            )
                            .abs();
                            let bl = round_half(
                                normalized[now[blue] as usize] - normalized[before[blue] as usize],
                            )
                            .abs();
                            // 求和顺序是 (g + r) + b，每一步都过 half。
                            round_half(round_half(g + r) + bl)
                        };
                        let motion = 1.0f32.min(
                            (difference(first, &previous_first) * MOTION_SCALE)
                                .max(difference(second, &previous_second) * MOTION_SCALE),
                        );
                        // 天顶与天底的上限更低。
                        let cap = if y < height / 4 || y > (height * 3) / 4 {
                            0.5
                        } else {
                            0.8
                        };
                        let alpha = (-(motion * 4.0))
                            .mul_add(fused.at(x, y, 1).abs(), 1.0)
                            .clamp(0.1, cap);
                        for channel in 0..2 {
                            let current = (1.0 - alpha) * fused.at(x, y, channel);
                            row[x * 2 + channel] = previous_flow.values
                                [y * previous_flow.row_stride + x * 2 + channel]
                                .mul_add(alpha, current);
                        }
                    }
                });
            }
        }

        let frames = self.frame_count() + 1;
        self.state = Some(TemporalState {
            first: next_first,
            second: next_second,
            previous: output.clone(),
            frames,
        });
        Ok(output)
    }
}
