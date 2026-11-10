// SPDX-License-Identifier: LicenseRef-Proprietary

//! 卷帘快门的逐切片姿态采样。
//!
//! 传感器不是一瞬间曝光完的：每一行的读出时刻都不同，因此每一行看到的世界姿态也不同。
//! 这里为输出图像的每一条切片求出它对应的那一刻姿态。
//!
//! 时间轴的原点与刻度由四个量决定：行读出时长（LRO × 传感器高度）、ITD 偏置、曝光时长
//! 的一半、以及 vsync 相位。四者的**减加顺序**和中间量的精度都是契约——参考实现刻意让
//! 一部分运算停在 `f32` 上，只在特定位置转 `f64`。改成全 `f64` 会得到"更准"但与原版
//! 不同的姿态。
//!
//! 输入是纯数值：ITD/LRO/vsync 从哪个字段来是相机插件的事，这里不关心。
//!
//! C++ 源文件没有关闭浮点收缩，本模块允许最低有效位级别的差异；C++ 显式的 `std::fma`
//! 写成 `mul_add`，运算顺序与中间类型与 C++ 一致。

use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, domain};

/// 逐切片的输出几何。
///
/// 切片索引从 0 开始，减去 `slice_start` 后除以 `slice_extent` 得到归一化的行位置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceTiming {
    /// 切片数。
    pub slice_count: usize,
    /// 行位置的起点切片。
    pub slice_start: i32,
    /// 行位置的跨度。必须为正。
    pub slice_extent: i32,
    /// 1 选择居中读出公式；此时 `video_mode == 2` 还要再减去半个曝光时长。
    pub calculation_mode: i32,
    /// 视频模式。
    pub video_mode: i32,
}

/// 采样需要的时序量。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SliceSamplingInputs {
    /// IMU 采样率，1..1000000 Hz。
    pub imu_sampling_rate: u32,
    /// 已经过产品修正的 ITD（部分机型的 wire 值符号与实际相反）。
    pub itd_value: i32,
    /// 行读出时长（LRO）。
    pub lro_value: u32,
    /// 传感器高度。
    pub sensor_height: u32,
    /// 传感器帧率。只有 `special_product` 为真时才需要，且必须是正的有限值。
    pub sensor_frame_rate: Option<f32>,
    /// 产品名 "53.0.0" 的特殊时序分支。
    pub special_product: bool,
    /// 0..7 的 vsync 相位。
    pub vsync_position: u32,
    /// 曝光时长的分子。
    pub exposure_numerator: i64,
    /// 曝光时长的分母，不得为零。
    pub exposure_denominator: i64,
}

/// 三组姿态缓冲。`previous` 可以为空；`next` 为空表示调用方不保留后续姿态。
#[derive(Clone, Copy, Debug, Default)]
pub struct AttitudeBuffers<'a> {
    /// 上一帧的姿态。
    pub previous: &'a [Quaternion],
    /// 本帧的姿态。
    pub current: &'a [Quaternion],
    /// 下一帧的姿态。
    pub next: &'a [Quaternion],
}

/// Studio 1.1.45 build 26798 的 Pano 卷帘固定布局：旋转表张数。
///
/// 2400 张旋转表 = 上下各 240 张保护切片 + 中间 1920 张对应实际全景高度。保护切片存在
/// 的理由是采样位置会落到可见区之外：直接按 1920 张采样，边缘那几行会夹取到端点，成片
/// 顶底出现一圈不随运动变化的死区。
pub const PANO_ROLLING_SLICE_COUNT: usize = 2400;
/// 卷帘固定布局：可见区的起始切片。
pub const PANO_ROLLING_SLICE_START: i32 = 240;
/// 卷帘固定布局：可见区的切片跨度。
pub const PANO_ROLLING_SLICE_EXTENT: i32 = 1920;
/// 中心参考项：240 + (1920 - 1) / 2。
pub const PANO_ROLLING_REFERENCE_INDEX: usize = 1199;

/// 卷帘切片的完整配置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RollingSliceProfile {
    /// 切片几何。
    pub timing: SliceTiming,
    /// 是否把后一帧的姿态也接进采样缓冲。只有 `video_mode` 3 与 4 需要。
    pub include_next_attitudes: bool,
}

/// 完整的 2400 张表。C++ 的两个参数默认值都是 0。
#[must_use]
pub fn pano_rolling_slice_profile(calculation_mode: i32, video_mode: i32) -> RollingSliceProfile {
    RollingSliceProfile {
        timing: SliceTiming {
            slice_count: PANO_ROLLING_SLICE_COUNT,
            slice_start: PANO_ROLLING_SLICE_START,
            slice_extent: PANO_ROLLING_SLICE_EXTENT,
            calculation_mode,
            video_mode,
        },
        include_next_attitudes: video_mode == 3 || video_mode == 4,
    }
}

/// 完整表中 `[240, 2160)` 的等价活动区。
///
/// 输出 1920 张，第 y 张与完整表第 240+y 张严格使用同一个公式。最终的等经纬回退路径用
/// 它，避免把上下的保护切片拉伸进可见画面。C++ 的两个参数默认值都是 0。
#[must_use]
pub fn pano_rolling_active_slice_profile(
    calculation_mode: i32,
    video_mode: i32,
) -> RollingSliceProfile {
    // 活动区的 slice_start 是 0，但 slice_extent 仍是 1920——这样第 y 张的行位置与完整表
    // 第 240+y 张一致。改 extent 会让公式整体变形。
    RollingSliceProfile {
        timing: SliceTiming {
            slice_count: PANO_ROLLING_SLICE_EXTENT.unsigned_abs() as usize,
            slice_start: 0,
            slice_extent: PANO_ROLLING_SLICE_EXTENT,
            calculation_mode,
            video_mode,
        },
        include_next_attitudes: video_mode == 3 || video_mode == 4,
    }
}

/// 夹角余弦超过这个值就退化为线性插值：再算 atan2 只会放大舍入误差。
const LINEAR_THRESHOLD: f64 = 0.999_999;

fn invalid(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

fn malformed(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

fn out_of_bounds(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::OutOfBounds, message)
}

fn usable_quaternion(value: &Quaternion) -> bool {
    value.x.is_finite()
        && value.y.is_finite()
        && value.z.is_finite()
        && value.w.is_finite()
        && value.norm() > 1.0e-12
}

/// 逐位复刻的四元数球面插值。
///
/// 点积与最终的加权和都用**指定顺序**的 fma，中间量停在 `f32`：y 积 → x → z → w。依赖
/// 编译器自行选择乘加融合会得到不同的低位。
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "参考实现刻意把余弦、正弦、角度与权重落到 float 上"
)]
pub fn quaternion_slerp(first: &Quaternion, second: &Quaternion, interpolation: f64) -> Quaternion {
    let mut adjusted = *second;
    // 1.1.45 arm64 的顺序是 y 积 → FMA(x) → FMA(z) → FMA(w)。显式写出来，不依赖编译器
    // 自行选择乘加融合。
    let mut cosine = first.w.mul_add(
        second.w,
        first
            .z
            .mul_add(second.z, first.x.mul_add(second.x, first.y * second.y)),
    ) as f32;
    // 取短弧：夹角大于 90° 时翻转一端，否则会绕远路。
    if cosine < 0.0 {
        adjusted = Quaternion::new(-second.x, -second.y, -second.z, -second.w);
        cosine = -cosine;
    }

    let (first_weight, second_weight) = if f64::from(cosine) > LINEAR_THRESHOLD {
        (1.0 - interpolation, interpolation)
    } else {
        // cosine * cosine 在 float 上算，再转 double。
        let sine = (1.0 - f64::from(cosine * cosine)).sqrt() as f32;
        let angle = sine.atan2(cosine);
        (
            ((1.0 - interpolation) * f64::from(angle)).sin() / f64::from(sine),
            (interpolation * f64::from(angle)).sin() / f64::from(sine),
        )
    };

    let first_weight = f64::from(first_weight as f32);
    let second_weight = f64::from(second_weight as f32);
    let result = Quaternion::new(
        first.x.mul_add(first_weight, adjusted.x * second_weight),
        first.y.mul_add(first_weight, adjusted.y * second_weight),
        first.z.mul_add(first_weight, adjusted.z * second_weight),
        first.w.mul_add(first_weight, adjusted.w * second_weight),
    );
    let length = result
        .w
        .mul_add(
            result.w,
            result
                .z
                .mul_add(result.z, result.x.mul_add(result.x, result.y * result.y)),
        )
        .sqrt();
    Quaternion::new(
        result.x / length,
        result.y / length,
        result.z / length,
        result.w / length,
    )
}

/// 把三组姿态拼成一条连续的采样缓冲。
///
/// 前缀长度固定为 33 毫秒对应的采样数——参考实现假定 `previous` 至少这么长，不够时它
/// 会越界读。这里改为向左延展最早的可用姿态：既不越界，又保持后续索引的对齐关系不变。
///
/// # Errors
///
/// 采样率不在 1..1000000 Hz、本帧没有姿态或拼接结果含非法四元数时返回
/// [`ErrorCode::InvalidFormat`]；总长度溢出时返回 [`ErrorCode::OutOfBounds`]。
pub fn combine_attitude_buffers(
    buffers: &AttitudeBuffers<'_>,
    imu_sampling_rate: u32,
) -> Result<Vec<Quaternion>> {
    if imu_sampling_rate == 0 || imu_sampling_rate > 1_000_000 {
        return Err(malformed("IMU 采样率必须在 1..1000000 Hz"));
    }
    let Some(&current_front) = buffers.current.first() else {
        return Err(malformed("本帧没有姿态可用"));
    };

    // 33 毫秒的前缀。整数除法先取每毫秒的采样数，与参考实现一致。
    let previous_prefix = 33 * (imu_sampling_rate / 1000) as usize;
    let total = previous_prefix
        .checked_add(buffers.current.len())
        .and_then(|value| value.checked_add(buffers.next.len()));
    let Some(total) = total else {
        return Err(out_of_bounds("姿态缓冲长度溢出"));
    };

    let mut combined: Vec<Quaternion> = Vec::with_capacity(total);
    if previous_prefix != 0 {
        match buffers.previous {
            [] => {
                // 没有上一帧就用本帧的第一条铺满前缀：索引对齐不能变。
                combined.resize(previous_prefix, current_front);
            }
            previous if previous.len() >= previous_prefix => {
                combined.extend_from_slice(&previous[previous.len() - previous_prefix..]);
            }
            previous @ [front, ..] => {
                // 参考实现假定这里足够长，不够时会越界读。向左延展最早的可用姿态，既不
                // 越界又保持后续索引的对齐关系。
                combined.resize(previous_prefix - previous.len(), *front);
                combined.extend_from_slice(previous);
            }
        }
    }
    combined.extend_from_slice(buffers.current);
    combined.extend_from_slice(buffers.next);

    if !combined.iter().all(usable_quaternion) {
        return Err(malformed("姿态缓冲里有非法四元数"));
    }
    Ok(combined)
}

/// 为每一条切片求出对应时刻的姿态。
///
/// # Errors
///
/// 切片几何非法或曝光时长非有限时返回 [`ErrorCode::InvalidArgument`]；姿态缓冲为空、
/// 采样率越界、LRO/传感器高度超出 `i32`、曝光分母为零、缺少 53.0.0 所需帧率或算出的
/// 采样位置非有限时返回 [`ErrorCode::InvalidFormat`]；各中间量超出 32 位范围时返回
/// [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "逐位复刻 C++ 的 float/double/int32/size_t 转换；各值已做范围检查"
)]
#[expect(
    clippy::too_many_lines,
    reason = "与 C++ 的单一函数逐段对应，便于逐位对照"
)]
pub fn sample_slice_attitudes(
    inputs: &SliceSamplingInputs,
    timing: &SliceTiming,
    combined: &[Quaternion],
) -> Result<Vec<Quaternion>> {
    let int32_max = i32::MAX.unsigned_abs();
    if timing.slice_count == 0
        || timing.slice_extent <= 0
        || timing.slice_count > int32_max as usize
    {
        return Err(invalid("切片时序需要正的数量与正的 32 位跨度"));
    }
    if combined.is_empty() {
        return Err(malformed("姿态缓冲为空"));
    }
    if inputs.imu_sampling_rate == 0 || inputs.imu_sampling_rate > 1_000_000 {
        return Err(malformed("IMU 采样率必须在 1..1000000 Hz"));
    }
    if inputs.lro_value > int32_max || inputs.sensor_height > int32_max {
        return Err(malformed("LRO 与传感器高度必须能放进 32 位有符号数"));
    }
    if inputs.exposure_denominator == 0 {
        return Err(malformed("曝光时长分母为零"));
    }
    if inputs.vsync_position > int32_max {
        return Err(out_of_bounds("vsync 相位超出 32 位有符号范围"));
    }
    let sensor_frame_rate = inputs
        .sensor_frame_rate
        .filter(|rate| rate.is_finite() && *rate > 0.0);
    if inputs.special_product && sensor_frame_rate.is_none() {
        return Err(malformed("53.0.0 的时序需要传感器帧率"));
    }

    let lro = inputs.lro_value as i32;
    let sensor_height = inputs.sensor_height as i32;
    let readout_product = i64::from(lro) * i64::from(sensor_height);
    // 参考实现在 32 位里做这个乘法；超出范围时它的结果没有意义。
    if readout_product > i64::from(i32::MAX) {
        return Err(out_of_bounds("LRO 乘传感器高度超出 32 位范围"));
    }
    let total_readout_us = readout_product as f64 / 1000.0;
    let half_exposure_us =
        0.5 * (inputs.exposure_numerator as f64 / inputs.exposure_denominator as f64) * 1_000_000.0;
    if !half_exposure_us.is_finite() {
        return Err(invalid("曝光时长不是有限值"));
    }

    let sample_period_us = 1_000_000 / inputs.imu_sampling_rate as i32;
    // 采样周期的八分之一，向上取整。vsync 相位以它为单位。
    let subperiod_us = (sample_period_us + 7) >> 3;
    let vsync = inputs.vsync_position as i32;

    let last = combined.len() - 1;
    let mut output = Vec::with_capacity(timing.slice_count);
    for index in 0..timing.slice_count {
        let difference64 = index as i64 - i64::from(timing.slice_start);
        let Ok(difference) = i32::try_from(difference64) else {
            return Err(out_of_bounds("切片索引差超出 32 位范围"));
        };

        // 这几步刻意停在 float，直到参考实现执行 fcvt 为止。
        let mut row_scaled = difference as f32 / timing.slice_extent as f32;
        row_scaled *= lro as f32;
        row_scaled *= sensor_height as f32;
        let row_time_us = f64::from(row_scaled) / 1000.0;

        let sample_position = if let (true, Some(frame_rate)) =
            (inputs.special_product, sensor_frame_rate)
        {
            let rate = f64::from(inputs.imu_sampling_rate);
            let samples_per_frame = (rate / f64::from(frame_rate)).floor() + 1.0;
            let correction_double = samples_per_frame * 32000.0 / rate;
            if correction_double < f64::from(i32::MIN) || correction_double > f64::from(i32::MAX) {
                return Err(out_of_bounds("53.0.0 的时序修正超出 32 位范围"));
            }
            let correction = correction_double as i32;
            let adjusted_itd = -i64::from(inputs.itd_value) - i64::from(correction);
            if i32::try_from(adjusted_itd).is_err() {
                return Err(out_of_bounds("53.0.0 的修正后 ITD 超出 32 位范围"));
            }
            let special_offset_us = (adjusted_itd as f32 / 32000.0).mul_add(1_000_000.0, 33000.0);
            let exact_sample_period = 1_000_000.0 / rate;
            let mut time_us = row_time_us + f64::from(special_offset_us) - half_exposure_us;
            time_us = f64::from(vsync).mul_add(exact_sample_period * 0.125, time_us);
            time_us / exact_sample_period
        } else {
            let mut time_us = if timing.calculation_mode == 1 {
                // 居中读出：先把行时间加倍再减去整幅读出时长，等价于以画面中心为时间
                // 原点。加倍在 float 上做，不能提前转 double。
                let doubled_row_scaled = row_scaled + row_scaled;
                let mut time_us = f64::from(doubled_row_scaled) / 1000.0 - total_readout_us
                    + f64::from(inputs.itd_value) * 125.0;
                if timing.video_mode == 2 {
                    time_us -= half_exposure_us;
                }
                time_us
            } else {
                row_time_us + f64::from(inputs.itd_value) * 125.0 - half_exposure_us
            };
            // vsync 相位以 (8 - phase) 个八分之一周期回退，不是以 phase 前进。
            time_us -= f64::from(subperiod_us) * f64::from(8 - vsync);
            time_us / f64::from(sample_period_us)
        };

        // 采样位置降到 float 之后再定位：参考实现在这里做 fcvt，保留 double 会在边界上
        // 选到相邻的一条姿态。
        let rounded_position = sample_position as f32;
        if !rounded_position.is_finite() {
            return Err(malformed("算出的切片采样位置不是有限值"));
        }
        let (lower, upper) = if rounded_position >= last as f32 {
            (last, last)
        } else if rounded_position > 0.0 {
            // `last as f32` 可能向上舍入；min 只在那种极端长度下生效，防止越界。
            (
                (rounded_position.floor() as usize).min(last),
                (rounded_position.ceil() as usize).min(last),
            )
        } else {
            (0, 0)
        };
        let fraction = if lower == upper {
            0.0
        } else {
            f64::from(rounded_position - lower as f32)
        };
        output.push(quaternion_slerp(
            &combined[lower],
            &combined[upper],
            fraction,
        ));
    }
    Ok(output)
}
