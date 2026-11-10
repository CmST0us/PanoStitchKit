// SPDX-License-Identifier: LicenseRef-Proprietary

//! EIS 的四元数运算、逐切片旋转表与方向锁定。
//!
//! 这里的四元数乘法用标准 Hamilton 记法，而参考实现的 quaternionMul 参数顺序与
//! Hamilton **相反**。迁移时保留了链的语义而不是照抄参数顺序——照抄会让每一处调用都
//! 要在心里做一次转置。
//!
//! 逐位复刻，按机械变换搬运；原有逐处说明"为什么不能整理"的注释全部保留。四元数插值
//! 在 [`crate::slice_sampling`]，这里不重复。
//!
//! C++ 源文件没有关闭浮点收缩；显式的 `std::fma` 写成 `mul_add`，其余保留普通乘加。

use pano_core::math::{Quaternion, Vector3};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::eis_rotation::{
    EisMatrix4, EisRotation3d, oq101_eis_fine_tuning, oq102_eis_fine_tuning,
    three_axis_eis_rotation,
};
use crate::pano_mesh::{DualLensCalibration, LensCalibration};
use crate::quaternion_slerp::rotate_dji_compatible;
use crate::slice_sampling::{PANO_ROLLING_REFERENCE_INDEX, quaternion_slerp};

const EIS_QUATERNION_LENGTH_THRESHOLD: f64 = 1.0e-5;

/// Studio 1.2.11 `getSliceRotations` 的两个外参参数。
///
/// 下方链序使用标准 Hamilton 记法；原版 quaternionMul 的参数顺序与 Hamilton 相反。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisSliceRotationOptions {
    /// 参考样本下标。
    pub reference_index: usize,
    /// 第一个后置旋转。
    pub post_rotation0: Quaternion,
    /// 第二个后置旋转。
    pub post_rotation1: Quaternion,
}

/// 双相机滚动快门路径的独立旋转结果。
///
/// master 和 slave 可以使用不同的姿态样本、参考样本和后置旋转，避免把两颗传感器错误
/// 地绑定到同一行姿态。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EisDualCameraSliceRotations {
    /// 主相机的逐切片矩阵。
    pub master: Vec<EisMatrix4>,
    /// 从相机的逐切片矩阵。
    pub slave: Vec<EisMatrix4>,
}

/// `EisGetMatrixForDirectionLock` 的分发模式。
///
/// DJI Studio 1.1.45 中使用的是 `VideoMode`，不是 `VideoResource`。`EisBase` 的分发字段
/// 位于 +0x8b4；0 进入全景 SQUAD 锚点窗口，3 进入延时摄影 FTR/时序低通。
/// `VideoResource` 位于 +0x8b0，只参与姿态组选择，不能拿来选择这两个状态机。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum DirectionLockVideoMode {
    /// 全景。
    #[default]
    Panoramic = 0,
    /// 延时摄影。
    Hyperlapse = 3,
}

/// 兼容早期头文件中的类型名。名称虽保留，枚举值的真实 ABI 语义是 `VideoMode`；新代码
/// 应使用 [`DirectionLockVideoMode`]。
pub type DirectionLockResource = DirectionLockVideoMode;

/// `DirectionLock` 一次逐帧更新所需的 EIS 输入。
///
/// panoramic 读取 `current_attitudes` 的首项，与产品一致，不使用 `sampled_attitude`；
/// hyperlapse 使用经过前一/当前/后一姿态组与曝光时序采样后的 `sampled_attitude`。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DirectionLockFrame {
    /// 帧号。
    pub frame_index: i32,
    /// 当前帧的姿态组。
    pub current_attitudes: Vec<Quaternion>,
    /// 时序采样后的姿态。
    pub sampled_attitude: Quaternion,
    /// `product_name=="53.0.0"` 使用相反的第二水平参考轴；全景模式的首帧还会强制选中
    /// 该轴。
    pub product53_0_0: bool,
}

/// `DirectionLock` 的完整持久状态。
///
/// `initialized` 对应 `EisBase` 内部 +0xda4 的首次调用标志；Objective-C
/// `EisWrapper.firstDirectionLockFlag` 只是未被此数值路径读取的属性，不能驱动状态机。
///
/// `panoramic_knot_*`、`continuity_anchor`、`hyperlapse_filtered_anchor` 和
/// `last_frame_index` 是产品的跨帧状态镜像。调用方只需设置 `video_mode` 与
/// `output_frame_rate`，不应直接修改其余内部镜像字段。两项配置应在首帧前固定；如需
/// 切换，先 [`reset_direction_lock`]，再写入新配置，以匹配产品对象的生命周期。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionLockState {
    /// 分发模式。
    pub video_mode: DirectionLockVideoMode,
    /// 输出帧率。
    pub output_frame_rate: f32,
    /// 首次调用标志。
    pub initialized: bool,
    /// 最近一次输出的航向（弧度）。
    pub heading_radians: f64,
    /// 最近一次输出的锚点。
    pub anchor: Quaternion,
    /// 更新次数。
    pub update_count: usize,
    /// 全景 SQUAD 的四个锚点帧号。
    pub panoramic_knot_frames: [i32; 4],
    /// 全景 SQUAD 的四个锚点。
    pub panoramic_knots: [Quaternion; 4],
    /// 连续符号修正的参考。
    pub continuity_anchor: Quaternion,
    /// 延时摄影低通后的锚点。
    pub hyperlapse_filtered_anchor: Quaternion,
    /// 最近一次更新的帧号。
    pub last_frame_index: i64,
    /// 延时摄影低通是否已初始化。
    pub hyperlapse_initialized: bool,
    /// 全景模式选中的水平参考轴。
    pub panoramic_horizontal_axis: i32,
    /// 延时摄影模式的回退轴标志。
    pub hyperlapse_horizontal_axis: i32,
}

impl Default for DirectionLockState {
    fn default() -> Self {
        Self {
            video_mode: DirectionLockVideoMode::Panoramic,
            output_frame_rate: 30.0,
            initialized: false,
            heading_radians: 0.0,
            anchor: Quaternion::default(),
            update_count: 0,
            panoramic_knot_frames: [0; 4],
            panoramic_knots: [Quaternion::default(); 4],
            continuity_anchor: Quaternion::default(),
            hyperlapse_filtered_anchor: Quaternion::default(),
            last_frame_index: 0,
            hyperlapse_initialized: false,
            panoramic_horizontal_axis: 0,
            hyperlapse_horizontal_axis: 0,
        }
    }
}

/// 从一帧 DJI 视频元数据直接生成 Pano rolling 使用的两套 2400 张旋转矩阵的选项。
///
/// `reference_index` 固定为产品中心项 1199；两颗相机仍可分别提供两个后置外参四元数。
/// 普通 Osmo 360 视频 `calculation_mode`/`video_mode` 均为 0。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisPanoRollingRotationOptions {
    /// 计算模式。
    pub calculation_mode: i32,
    /// 视频模式。
    pub video_mode: i32,
    /// 主相机第一个后置旋转。
    pub master_post_rotation0: Quaternion,
    /// 主相机第二个后置旋转。
    pub master_post_rotation1: Quaternion,
    /// 从相机第一个后置旋转。
    pub slave_post_rotation0: Quaternion,
    /// 从相机第二个后置旋转。
    pub slave_post_rotation1: Quaternion,
}

fn squared_length(value: &Quaternion) -> f64 {
    value.x * value.x + value.y * value.y + value.z * value.z + value.w * value.w
}

fn is_finite_non_zero(value: &Quaternion) -> bool {
    let length_squared = squared_length(value);
    length_squared.is_finite() && length_squared > 0.0
}

fn quaternion_dot(first: &Quaternion, second: &Quaternion) -> f64 {
    first.x * second.x + first.y * second.y + first.z * second.z + first.w * second.w
}

fn hamilton_product(first: &Quaternion, second: &Quaternion) -> Quaternion {
    Quaternion::new(
        first.w * second.x + first.x * second.w + first.y * second.z - first.z * second.y,
        first.w * second.y - first.x * second.z + first.y * second.w + first.z * second.x,
        first.w * second.z + first.x * second.y - first.y * second.x + first.z * second.w,
        first.w * second.w - first.x * second.x - first.y * second.y - first.z * second.z,
    )
}

fn normalize_without_fallback(value: &Quaternion) -> Quaternion {
    let length = squared_length(value).sqrt();
    Quaternion::new(
        value.x / length,
        value.y / length,
        value.z / length,
        value.w / length,
    )
}

fn negated(value: &Quaternion) -> Quaternion {
    Quaternion::new(-value.x, -value.y, -value.z, -value.w)
}

fn align_sign(value: &mut Quaternion, reference: &Quaternion) {
    if quaternion_dot(value, reference) < 0.0 {
        *value = negated(value);
    }
}

fn make_quaternion_sequence_continuous(
    front: &mut [Quaternion],
    current: &mut Quaternion,
    back: &mut [Quaternion],
    stored_current: &mut Quaternion,
) {
    align_sign(current, stored_current);
    for index in (1..=front.len()).rev() {
        let reference = if index == front.len() {
            *current
        } else {
            front[index]
        };
        align_sign(&mut front[index - 1], &reference);
    }
    for index in 0..back.len() {
        let reference = if index == 0 {
            *current
        } else {
            back[index - 1]
        };
        align_sign(&mut back[index], &reference);
    }
    *stored_current = *current;
}

fn add_into(sum: &mut Quaternion, value: &Quaternion) {
    sum.x += value.x;
    sum.y += value.y;
    sum.z += value.z;
    sum.w += value.w;
}

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "向量长度已校验不超过 i32，下标范围由 max/min 保证非负且不越界"
)]
fn filtered_anchor(
    target_frame: i32,
    current_frame: i32,
    front: &[Quaternion],
    current: &Quaternion,
    back: &[Quaternion],
    radius: i32,
) -> Quaternion {
    let mut combined = Vec::with_capacity(front.len() + 1 + back.len());
    combined.extend_from_slice(front);
    combined.push(*current);
    combined.extend_from_slice(back);

    let center = front.len() as i64 + i64::from(target_frame) - i64::from(current_frame);
    let last = (combined.len() - 1) as i64;
    let left_begin = (center - i64::from(radius)).max(0);
    let left_end = (center - 1).min(last);
    let right_begin = center.max(-1) + 1;
    let right_end = (center + i64::from(radius)).min(last);

    let mut sum = Quaternion::new(0.0, 0.0, 0.0, 0.0);
    let mut count: i32 = 0;
    // 左右两段都是半开区间：中心与两端的最后一项都不计入，这是产品特有的排除中心
    // 均值，不是笔误。
    for index in left_begin..left_end {
        add_into(&mut sum, &combined[index as usize]);
        count += 1;
    }
    for index in right_begin..right_end {
        add_into(&mut sum, &combined[index as usize]);
        count += 1;
    }
    if count == 0 {
        let clamped = center.clamp(0, last);
        return combined[clamped as usize];
    }

    let divisor = f64::from(count);
    normalize_without_fallback(&Quaternion::new(
        sum.x / divisor,
        sum.y / divisor,
        sum.z / divisor,
        sum.w / divisor,
    ))
}

struct HorizontalAxes {
    primary: Vector3,
    secondary: Vector3,
    primary_projection: f64,
    secondary_projection: f64,
}

fn horizontal_axes(input: &Quaternion, product53_0_0: bool) -> HorizontalAxes {
    let camera = eis_gimbal_to_camera(&normalize_without_fallback(input));
    // 同 view_hold：这里要的是 DJI 版的旋转，不是 Core 的。
    let primary = rotate_dji_compatible(&camera, Vector3::new(0.0, 0.0, 1.0));
    let secondary = rotate_dji_compatible(
        &camera,
        Vector3::new(0.0, if product53_0_0 { 1.0 } else { -1.0 }, 0.0),
    );
    HorizontalAxes {
        primary,
        secondary,
        primary_projection: primary.x.hypot(primary.z),
        secondary_projection: secondary.x.hypot(secondary.z),
    }
}

fn cross_product(first: &Vector3, second: &Vector3) -> Vector3 {
    Vector3::new(
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    )
}

fn heading_quaternion(direction: &Vector3) -> Quaternion {
    let heading = direction.x.atan2(direction.z);
    let half = heading * 0.5;
    Quaternion::new(0.0, 0.0, half.sin(), half.cos())
}

fn panoramic_horizontal_quaternion(
    input: &Quaternion,
    selected_axis: &mut i32,
    product53_0_0: bool,
) -> Quaternion {
    const PROJECTION_SWITCH_THRESHOLD: f64 = 0.5;
    let axes = horizontal_axes(input, product53_0_0);
    if *selected_axis == 1 {
        if axes.secondary_projection > PROJECTION_SWITCH_THRESHOLD {
            return heading_quaternion(&axes.secondary);
        }
        *selected_axis = 0;
        return heading_quaternion(&axes.primary);
    }
    if axes.primary_projection > PROJECTION_SWITCH_THRESHOLD {
        return heading_quaternion(&axes.primary);
    }
    *selected_axis = 1;
    heading_quaternion(&axes.secondary)
}

fn hyperlapse_horizontal_quaternion(
    input: &Quaternion,
    fallback_axis: &mut i32,
    product53_0_0: bool,
) -> Quaternion {
    const ENTER_FALLBACK_THRESHOLD: f64 = 0.5;
    const LEAVE_FALLBACK_THRESHOLD: f64 = 0.866_025_403_784_438_6;
    let axes = horizontal_axes(input, product53_0_0);
    let normal = cross_product(&axes.primary, &axes.secondary);
    let projected = cross_product(&normal, &Vector3::new(0.0, 1.0, 0.0));
    let projected_length =
        (projected.x * projected.x + projected.y * projected.y + projected.z * projected.z).sqrt();
    let threshold = if *fallback_axis == 0 {
        ENTER_FALLBACK_THRESHOLD
    } else {
        LEAVE_FALLBACK_THRESHOLD
    };
    if projected_length < threshold {
        *fallback_axis = 1;
        return heading_quaternion(&axes.primary);
    }
    *fallback_axis = 0;
    heading_quaternion(&projected)
}

fn quaternion_log_for_control_point(input: &Quaternion) -> Quaternion {
    let angle = input.w.clamp(-1.0, 1.0).acos();
    let sine = angle.sin();
    if sine.abs() < 1.0e-5 {
        return Quaternion::default();
    }
    let scale = angle / sine;
    Quaternion::new(input.x * scale, input.y * scale, input.z * scale, 1.0)
}

fn quaternion_exp_for_control_point(input: &Quaternion) -> Quaternion {
    let length = (input.x * input.x + input.y * input.y + input.z * input.z).sqrt();
    if length < 1.0e-5 {
        return Quaternion::default();
    }
    let scale = length.sin() / length;
    Quaternion::new(
        input.x * scale,
        input.y * scale,
        input.z * scale,
        length.cos(),
    )
}

fn control_point(previous: &Quaternion, current: &Quaternion, next: &Quaternion) -> Quaternion {
    let inverse_current = eis_quaternion_inverse(current);
    let previous_delta = eis_quaternion_multiply(&inverse_current, previous);
    let next_delta = eis_quaternion_multiply(&inverse_current, next);
    let previous_log = quaternion_log_for_control_point(&previous_delta);
    let next_log = quaternion_log_for_control_point(&next_delta);
    let tangent = Quaternion::new(
        -0.25 * (previous_log.x + next_log.x),
        -0.25 * (previous_log.y + next_log.y),
        -0.25 * (previous_log.z + next_log.z),
        1.0,
    );
    eis_quaternion_multiply(current, &quaternion_exp_for_control_point(&tangent))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "参考实现在 float 上计算插值参数"
)]
fn squad(knots: &[Quaternion; 4], frames: &[i32; 4], frame_index: i32) -> Quaternion {
    let denominator = frames[2].wrapping_sub(frames[1]);
    if denominator == 0 {
        return knots[1];
    }
    let interpolation_float = frame_index.wrapping_sub(frames[1]) as f32 / denominator as f32;
    let interpolation = f64::from(interpolation_float);
    let first_control = control_point(&knots[0], &knots[1], &knots[2]);
    let second_control = control_point(&knots[1], &knots[2], &knots[3]);
    let direct = quaternion_slerp(&knots[1], &knots[2], interpolation);
    let controls = quaternion_slerp(&first_control, &second_control, interpolation);
    quaternion_slerp(
        &direct,
        &controls,
        2.0 * interpolation * (1.0 - interpolation),
    )
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "向量长度已校验不超过 i32；25% 窗口按参考实现在 float 上截断"
)]
fn quaternion_ftr(front: &[Quaternion], back: &[Quaternion], current: &Quaternion) -> Quaternion {
    let mut front = front.to_vec();
    let mut back = back.to_vec();
    let mut current = *current;
    for index in 1..front.len() {
        let reference = front[index - 1];
        align_sign(&mut front[index], &reference);
    }
    if let Some(last) = front.last() {
        align_sign(&mut current, last);
    }
    for index in 0..back.len() {
        let reference = if index == 0 { current } else { back[index - 1] };
        align_sign(&mut back[index], &reference);
    }

    let mut sum = current;
    let mut count: i32 = 1;
    if !front.is_empty() {
        let size = front.len() as i32;
        let selected = (size as f32 * 0.25) as i32;
        let begin = (size - selected).clamp(0, size - 1);
        let end = size - 1;
        for index in begin..end {
            add_into(&mut sum, &front[index as usize]);
            count += 1;
        }
    }
    if !back.is_empty() {
        let size = back.len() as i32;
        let selected = (size as f32 * 0.25) as i32;
        let end = selected.clamp(0, size - 1);
        for index in 0..end {
            add_into(&mut sum, &back[index as usize]);
            count += 1;
        }
    }

    let divisor = f64::from(count);
    normalize_without_fallback(&Quaternion::new(
        sum.x / divisor,
        sum.y / divisor,
        sum.z / divisor,
        sum.w / divisor,
    ))
}

fn validate_quaternion_vector(values: &[Quaternion], message: &str) -> Status {
    if values.iter().all(is_finite_non_zero) {
        Ok(())
    } else {
        Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            message,
        ))
    }
}

fn finish_direction_lock_update(
    state: &mut DirectionLockState,
    horizontal: &Quaternion,
    frame_index: i32,
) -> EisMatrix4 {
    state.anchor = *horizontal;
    state.heading_radians = 2.0 * horizontal.z.atan2(horizontal.w);
    state.last_frame_index = i64::from(frame_index);
    state.initialized = true;
    state.update_count += 1;
    eis_quaternion_to_matrix(horizontal)
}

/// `DJIStudio` 1.1.45 的 Camera -> Gimbal 轴置换：(x,y,z,w) -> (z,x,y,w)。
#[must_use]
pub fn eis_camera_to_gimbal(camera: &Quaternion) -> Quaternion {
    Quaternion::new(camera.z, camera.x, camera.y, camera.w)
}

/// `DJIStudio` 1.1.45 的 Gimbal -> Camera 轴置换：(x,y,z,w) -> (y,z,x,w)。
#[must_use]
pub fn eis_gimbal_to_camera(gimbal: &Quaternion) -> Quaternion {
    Quaternion::new(gimbal.y, gimbal.z, gimbal.x, gimbal.w)
}

/// 复现 EIS quaternionMul：Hamilton 乘法后归一化；长度小于 1e-5 时返回单位四元数。
///
/// 它不同于 [`Quaternion::multiplied`] 那个不归一化的通用乘法。
#[must_use]
pub fn eis_quaternion_multiply(first: &Quaternion, second: &Quaternion) -> Quaternion {
    let product = hamilton_product(first, second);
    let length = squared_length(&product).sqrt();
    if length < EIS_QUATERNION_LENGTH_THRESHOLD {
        return Quaternion::default();
    }
    Quaternion::new(
        product.x / length,
        product.y / length,
        product.z / length,
        product.w / length,
    )
}

/// 复现 EIS quaternionInverse：共轭除以四元数长度（不是长度平方）。
///
/// Studio 不检查零长度；调用方须传入有限且非零的四元数。
#[must_use]
pub fn eis_quaternion_inverse(input: &Quaternion) -> Quaternion {
    let length = squared_length(input).sqrt();
    Quaternion::new(
        -input.x / length,
        -input.y / length,
        -input.z / length,
        input.w / length,
    )
}

/// 复现 EIS quaternionToRotation。
///
/// 函数按 Studio 的有效输入约定直接使用四元数分量，不额外归一化；通常应传入
/// [`eis_quaternion_multiply`] 的结果。EIS 的 quaternionSlerp 在
/// [`crate::slice_sampling::quaternion_slerp`]（切片采样也用它）。
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "GPU 矩阵是 float，参考实现逐项收窄"
)]
pub fn eis_quaternion_to_matrix(input: &Quaternion) -> EisMatrix4 {
    let xx2 = 2.0 * input.x * input.x;
    let yy2 = 2.0 * input.y * input.y;
    let zz2 = 2.0 * input.z * input.z;
    let xy2 = 2.0 * input.x * input.y;
    let xz2 = 2.0 * input.x * input.z;
    let yz2 = 2.0 * input.y * input.z;
    let wx2 = 2.0 * input.w * input.x;
    let wy2 = 2.0 * input.w * input.y;
    let wz2 = 2.0 * input.w * input.z;

    EisMatrix4 {
        values: [
            (1.0 - yy2 - zz2) as f32,
            (xy2 + wz2) as f32,
            (xz2 - wy2) as f32,
            0.0,
            (xy2 - wz2) as f32,
            (1.0 - xx2 - zz2) as f32,
            (yz2 + wx2) as f32,
            0.0,
            (xz2 + wy2) as f32,
            (yz2 - wx2) as f32,
            (1.0 - xx2 - yy2) as f32,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
    }
}

/// Studio 1.2.11 quaternionMul 使用反向的 Hamilton 乘积。这里保留它显式的 FMA 序列：
/// 通用四元数接口是 Hamilton 语义。
fn slice_quaternion_product(a: &Quaternion, b: &Quaternion) -> Quaternion {
    let p = Quaternion::new(
        (-a.y).mul_add(b.z, a.z.mul_add(b.y, a.w.mul_add(b.x, a.x * b.w))),
        (-a.z).mul_add(b.x, a.x.mul_add(b.z, a.w.mul_add(b.y, a.y * b.w))),
        (-a.x).mul_add(b.y, a.y.mul_add(b.x, a.w.mul_add(b.z, a.z * b.w))),
        (-a.z).mul_add(b.z, (-a.y).mul_add(b.y, a.w.mul_add(b.w, -(b.x * a.x)))),
    );
    let length =
        p.w.mul_add(p.w, p.z.mul_add(p.z, p.x.mul_add(p.x, p.y * p.y)))
            .sqrt();
    if length < EIS_QUATERNION_LENGTH_THRESHOLD {
        return Quaternion::default();
    }
    Quaternion::new(p.x / length, p.y / length, p.z / length, p.w / length)
}

fn slice_quaternion_inverse(q: &Quaternion) -> Quaternion {
    let length =
        q.w.mul_add(q.w, q.z.mul_add(q.z, q.x.mul_add(q.x, q.y * q.y)))
            .sqrt();
    Quaternion::new(-q.x / length, -q.y / length, -q.z / length, q.w / length)
}

/// 1.2.11 rotationToQuaternion：结果取共轭，不归一化。
fn slice_rotation_quaternion(rotation: &EisRotation3d) -> Quaternion {
    let m = &rotation.values;
    let trace = (m[0] + m[4]) + m[8];
    let q = if trace > 0.0 {
        let scale = 0.5 / (trace + 1.0).sqrt();
        Quaternion::new(
            scale * (m[7] - m[5]),
            scale * (m[2] - m[6]),
            scale * (m[3] - m[1]),
            0.25 / scale,
        )
    } else if m[0] > m[4] && m[0] > m[8] {
        let root = (((m[0] + 1.0) - m[4]) - m[8]).sqrt();
        let scale = root + root;
        Quaternion::new(
            scale * 0.25,
            (m[1] + m[3]) / scale,
            (m[2] + m[6]) / scale,
            (m[7] - m[5]) / scale,
        )
    } else if m[4] > m[8] {
        let root = (((m[4] + 1.0) - m[0]) - m[8]).sqrt();
        let scale = root + root;
        Quaternion::new(
            (m[1] + m[3]) / scale,
            scale * 0.25,
            (m[5] + m[7]) / scale,
            (m[2] - m[6]) / scale,
        )
    } else {
        let root = (((m[8] + 1.0) - m[0]) - m[4]).sqrt();
        let scale = root + root;
        Quaternion::new(
            (m[2] + m[6]) / scale,
            (m[5] + m[7]) / scale,
            scale * 0.25,
            (m[3] - m[1]) / scale,
        )
    };
    Quaternion::new(-q.x, -q.y, -q.z, q.w)
}

fn pano_rolling_options(
    calibration: &DualLensCalibration,
    oq102: bool,
) -> Result<EisPanoRollingRotationOptions> {
    // 产品里的 π 常量：C++ 写作十六进制浮点 0x1.921fb542fe938p+1，与 `f64::consts::PI`
    // 的最低若干位不同，必须按位保留。
    const PI: f64 = f64::from_bits(0x4009_21FB_542F_E938);
    let tuning = if oq102 {
        oq102_eis_fine_tuning(calibration)?
    } else {
        oq101_eis_fine_tuning(calibration)?
    };
    let mut output = EisPanoRollingRotationOptions {
        master_post_rotation0: tuning.quaternion0810,
        master_post_rotation1: tuning.quaternion0850,
        ..EisPanoRollingRotationOptions::default()
    };
    let master = &calibration.master;
    let slave = &calibration.slave;
    let use_extrinsic = if oq102 {
        master.camera_imu_calibration_enabled && slave.camera_imu_calibration_enabled
    } else {
        master.calibration_temperature >= 1 && slave.calibration_temperature >= 1
    };
    if use_extrinsic {
        output.slave_post_rotation1 = slave.camera_imu_extrinsic;
    } else {
        let lens_quaternion = |lens: &LensCalibration| {
            slice_rotation_quaternion(&three_axis_eis_rotation(
                (lens.pitch / 180.0) * PI,
                (lens.yaw / 180.0) * PI,
                (lens.roll / 180.0) * PI,
            ))
        };
        let q_slave = lens_quaternion(slave);
        let q_master = lens_quaternion(master);
        let q_7a8 = slice_rotation_quaternion(&tuning.rotation07a8);
        let q_760 = slice_rotation_quaternion(&tuning.rotation0760);
        let mut q = slice_quaternion_product(&slice_quaternion_inverse(&q_master), &q_760);
        q = slice_quaternion_product(&q_slave, &q);
        output.slave_post_rotation1 = slice_quaternion_product(&q_7a8, &q);
    }
    if !is_finite_non_zero(&output.slave_post_rotation1) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "OQ101 rolling camera-IMU quaternion is invalid",
        ));
    }
    output.slave_post_rotation0 = slice_quaternion_inverse(&output.slave_post_rotation1);
    Ok(output)
}

/// Studio 1.2.11 OQ101 的 camera/IMU 后置旋转，由标定生成。
///
/// # Errors
///
/// 标定无法生成精调参数，或得到的 camera-IMU 四元数无效时返回错误。
pub fn oq101_pano_rolling_options(
    calibration: &DualLensCalibration,
) -> Result<EisPanoRollingRotationOptions> {
    pano_rolling_options(calibration, false)
}

/// Studio 1.2.11 产品 10.2.0：使用两颗镜头的 camera-IMU 启用标志。
///
/// # Errors
///
/// 同 [`oq101_pano_rolling_options`]。
pub fn oq102_pano_rolling_options(
    calibration: &DualLensCalibration,
) -> Result<EisPanoRollingRotationOptions> {
    pano_rolling_options(calibration, true)
}

/// 复现 `getSliceRotations` 已确认的"采样之后"链。
///
/// `postRotation0 * inverse(reference) * sample * postRotation1`，然后执行
/// Gimbal -> Camera 轴置换并生成 4×4 矩阵。本函数不负责姿态组选择、时间采样或
/// `DirectionLock` 状态机。
///
/// # Errors
///
/// 样本为空、参考下标越界、参考或任一样本不是有限非零四元数时返回错误。
pub fn build_eis_slice_rotations(
    samples: &[Quaternion],
    options: &EisSliceRotationOptions,
) -> Result<Vec<EisMatrix4>> {
    if samples.is_empty() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "EIS 切片姿态样本不能为空",
        ));
    }
    let Some(reference) = samples.get(options.reference_index) else {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "EIS 参考样本索引越界",
        ));
    };
    if !is_finite_non_zero(reference) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "EIS 参考姿态必须为有限非零四元数",
        ));
    }

    let inverse_reference = slice_quaternion_inverse(reference);
    let mut matrices = Vec::with_capacity(samples.len());
    for sample in samples {
        if !is_finite_non_zero(sample) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "EIS 切片姿态必须为有限非零四元数",
            ));
        }
        let mut rotation = slice_quaternion_product(sample, &inverse_reference);
        rotation = slice_quaternion_product(&rotation, &options.post_rotation0);
        rotation = slice_quaternion_product(&options.post_rotation1, &rotation);
        rotation = eis_gimbal_to_camera(&rotation);
        matrices.push(eis_quaternion_to_matrix(&rotation));
    }
    Ok(matrices)
}

/// 可移植的实验扩展：使用序列外的统一参考姿态生成切片旋转。
///
/// `sample * inverse(external_reference) * postRotation0 * postRotation1`。该扩展可在
/// 没有产品后置投影器时，让一张矩阵同时包含本帧逐行去滚动和首帧视角保持，也不要求
/// 参考姿态恰好出现在本帧样本数组中。
///
/// 重要：这不是 DJI Studio 的正式 `DirectionLock` 组合。正式链把 rolling mesh 与全局
/// 视图矩阵分路；后者先算 D*E，再经坐标基变换并在 sphere/cylinder 投影阶段后置。当前
/// 接口既不把 `external_reference` 冒充 D，也不包含 E。C++ 的两个后置旋转默认值是
/// 单位四元数（`Quaternion::default()`）。
///
/// # Errors
///
/// 样本为空、外部参考或任一样本不是有限非零四元数时返回错误。
pub fn build_eis_slice_rotations_with_external_reference(
    samples: &[Quaternion],
    external_reference: &Quaternion,
    post_rotation0: &Quaternion,
    post_rotation1: &Quaternion,
) -> Result<Vec<EisMatrix4>> {
    if samples.is_empty() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "EIS 切片姿态样本不能为空",
        ));
    }
    if !is_finite_non_zero(external_reference) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "EIS 外部参考姿态必须为有限非零四元数",
        ));
    }
    let inverse_reference = eis_quaternion_inverse(external_reference);
    let mut matrices = Vec::with_capacity(samples.len());
    for sample in samples {
        if !is_finite_non_zero(sample) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "EIS 切片姿态必须为有限非零四元数",
            ));
        }
        let mut rotation = eis_quaternion_multiply(sample, &inverse_reference);
        rotation = eis_quaternion_multiply(&rotation, post_rotation0);
        rotation = eis_quaternion_multiply(&rotation, post_rotation1);
        rotation = eis_gimbal_to_camera(&rotation);
        matrices.push(eis_quaternion_to_matrix(&rotation));
    }
    Ok(matrices)
}

/// 分别运行 master/slave 的采样后链，为两颗相机生成互不耦合的滚动快门旋转序列。
///
/// 网格投影层可以据此独立构造两套相机 mesh。
///
/// # Errors
///
/// 任一相机的 [`build_eis_slice_rotations`] 失败时返回其错误。
pub fn build_eis_dual_camera_slice_rotations(
    master_samples: &[Quaternion],
    master_options: &EisSliceRotationOptions,
    slave_samples: &[Quaternion],
    slave_options: &EisSliceRotationOptions,
) -> Result<EisDualCameraSliceRotations> {
    let master = build_eis_slice_rotations(master_samples, master_options)?;
    let slave = build_eis_slice_rotations(slave_samples, slave_options)?;
    Ok(EisDualCameraSliceRotations { master, slave })
}

/// 用已经采样好的逐切片姿态构建两颗相机的旋转表。
///
/// 姿态从哪里来（哪一帧、怎么插值）是组合层的事：这里只做"姿态 → 旋转表"这一步，
/// 因此不依赖任何相机元数据类型。参考项固定为产品中心项 1199。
///
/// # Errors
///
/// 同 [`build_eis_slice_rotations`]。
pub fn build_eis_pano_rolling_rotations(
    samples: &[Quaternion],
    options: &EisPanoRollingRotationOptions,
) -> Result<EisDualCameraSliceRotations> {
    let master = EisSliceRotationOptions {
        reference_index: PANO_ROLLING_REFERENCE_INDEX,
        post_rotation0: options.master_post_rotation0,
        post_rotation1: options.master_post_rotation1,
    };
    let slave = EisSliceRotationOptions {
        reference_index: PANO_ROLLING_REFERENCE_INDEX,
        post_rotation0: options.slave_post_rotation0,
        post_rotation1: options.slave_post_rotation1,
    };
    build_eis_dual_camera_slice_rotations(samples, &master, samples, &slave)
}

/// 与 [`build_eis_pano_rolling_rotations`] 相同的 2400 项 OQ101/Pano 时序，但用片段级
/// 的参考姿态而不是表内参考项。
///
/// 增稳时参考姿态跨帧固定，用表内参考项会让每一帧各自对齐到自己的中心，画面反而抖。
/// 首帧可先用 `sample_slice_attitudes` 配合 `pano_rolling_slice_profile` 取得中心项
/// 1199，后续所有帧复用该值；如此每个切片都直接得到 `sample*inverse(first_center)`。它
/// 是缺少正式 sphere/cylinder 后置矩阵时的可用 fallback，不代表 DJI Studio 1:1
/// `DirectionLock`。
///
/// # Errors
///
/// 同 [`build_eis_slice_rotations_with_external_reference`]。
pub fn build_eis_pano_stabilized_rolling_rotations(
    samples: &[Quaternion],
    clip_reference_imu_to_world: &Quaternion,
    options: &EisPanoRollingRotationOptions,
) -> Result<EisDualCameraSliceRotations> {
    let master = build_eis_slice_rotations_with_external_reference(
        samples,
        clip_reference_imu_to_world,
        &options.master_post_rotation0,
        &options.master_post_rotation1,
    )?;
    let slave = build_eis_slice_rotations_with_external_reference(
        samples,
        clip_reference_imu_to_world,
        &options.slave_post_rotation0,
        &options.slave_post_rotation1,
    )?;
    Ok(EisDualCameraSliceRotations { master, slave })
}

/// 清空 `DirectionLock` 的窗口、最近锚点和更新计数，但保留 `VideoMode` 与帧率。
pub fn reset_direction_lock(state: &mut DirectionLockState) {
    *state = DirectionLockState {
        video_mode: state.video_mode,
        output_frame_rate: state.output_frame_rate,
        ..DirectionLockState::default()
    };
}

/// 复现完整 `DirectionLock` 逐帧状态机。
///
/// panoramic=0：对首帧前/后物理姿态做连续符号修正，以 1.5×fps 间隔维护四个动态锚点，
/// 并以 2×fps 半径进行产品特有的排除中心均值滤波，最后执行 SQUAD。产品会原地修正
/// `first_physical_front`/`first_physical_back` 的符号，本接口同样保留这一可观察行为。
///
/// hyperlapse=3：用 `sampled_attitude` 与前后锚点各 25% 的窗口构造 FTR 四元数，再按帧号
/// 间隔和最大 24 样本窗口执行 0.95 系数的时序低通。
///
/// 从相机元数据取姿态、算中心行时序再调用本函数的便捷入口没有随迁：那是组合层的编排，
/// 不是配方的数学。
///
/// # Errors
///
/// 帧率无效、锚点向量超出 `i32` 或含无效四元数、当前/采样姿态无效时返回错误。
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "帧号与窗口按参考实现在 32 位整数与 float 之间转换，范围已在入口校验"
)]
pub fn update_direction_lock(
    state: &mut DirectionLockState,
    frame: &DirectionLockFrame,
    first_physical_front: &mut [Quaternion],
    first_physical_back: &mut [Quaternion],
) -> Result<EisMatrix4> {
    // C++ 先检查 VideoMode 是否为 0 或 3；Rust 的枚举不可能持有其他值，这一项自然成立。
    if !state.output_frame_rate.is_finite() || state.output_frame_rate <= 0.0 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "DirectionLock 输出帧率必须为有限正数",
        ));
    }
    let int32_max = i32::MAX.unsigned_abs() as usize;
    if first_physical_front.len() > int32_max || first_physical_back.len() > int32_max {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "DirectionLock 锚点向量超出 Studio 的 32 位范围",
        ));
    }
    validate_quaternion_vector(first_physical_front, "DirectionLock 前向锚点包含无效四元数")?;
    validate_quaternion_vector(first_physical_back, "DirectionLock 后向锚点包含无效四元数")?;

    if state.video_mode == DirectionLockVideoMode::Panoramic {
        let Some(front_attitude) = frame.current_attitudes.first() else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "panoramic DirectionLock 缺少当前姿态",
            ));
        };
        if !is_finite_non_zero(front_attitude) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "panoramic 当前姿态必须为有限非零四元数",
            ));
        }

        let mut current = *front_attitude;
        make_quaternion_sequence_continuous(
            first_physical_front,
            &mut current,
            first_physical_back,
            &mut state.continuity_anchor,
        );
        if !state.initialized {
            if frame.product53_0_0 {
                state.panoramic_horizontal_axis = 1;
            } else {
                let current_axes = horizontal_axes(&current, false);
                state.panoramic_horizontal_axis =
                    i32::from(current_axes.primary_projection <= current_axes.secondary_projection);
            }
        }

        let interval_double = f64::from(state.output_frame_rate) * 1.5;
        if interval_double < 1.0 || interval_double > f64::from(i32::MAX) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "DirectionLock 帧率产生了无效锚点间隔",
            ));
        }
        let interval = interval_double as i32;
        let doubled_rate = state.output_frame_rate + state.output_frame_rate;
        if !doubled_rate.is_finite() || doubled_rate < 0.0 || doubled_rate > i32::MAX as f32 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "DirectionLock 帧率产生了无效滤波半径",
            ));
        }
        let radius = doubled_rate as i32;

        let frame64 = i64::from(frame.frame_index);
        let minimum = frame64 - first_physical_front.len() as i64;
        let maximum = frame64 + first_physical_back.len() as i64;
        // C++ 的 static_cast<int32_t> 对超范围值按模截断，`as i32` 相同。
        let clamped_frame = |value: i64| value.clamp(minimum, maximum) as i32;

        let mut initialize_window = !state.initialized;
        if !initialize_window {
            initialize_window = frame.frame_index < state.panoramic_knot_frames[1]
                || frame.frame_index >= state.panoramic_knot_frames[3];
        }
        if initialize_window {
            state.panoramic_knot_frames = [
                clamped_frame(frame64 - i64::from(interval)),
                clamped_frame(frame64),
                clamped_frame(frame64 + i64::from(interval)),
                clamped_frame(frame64 + 2 * i64::from(interval)),
            ];
            for index in 0..4 {
                state.panoramic_knots[index] = panoramic_horizontal_quaternion(
                    &filtered_anchor(
                        state.panoramic_knot_frames[index],
                        frame.frame_index,
                        first_physical_front,
                        &current,
                        first_physical_back,
                        radius,
                    ),
                    &mut state.panoramic_horizontal_axis,
                    frame.product53_0_0,
                );
            }
            let knots = &mut state.panoramic_knots;
            let reference = knots[1];
            align_sign(&mut knots[0], &reference);
            align_sign(&mut knots[2], &reference);
            let reference = knots[2];
            align_sign(&mut knots[3], &reference);
        } else if frame.frame_index >= state.panoramic_knot_frames[2] {
            let frames = &mut state.panoramic_knot_frames;
            frames[0] = frames[1];
            frames[1] = frames[2];
            frames[2] = frames[3];
            let knots = &mut state.panoramic_knots;
            knots[0] = knots[1];
            knots[1] = knots[2];
            knots[2] = knots[3];
            frames[3] = clamped_frame(i64::from(frames[2]) + i64::from(interval));
            knots[3] = panoramic_horizontal_quaternion(
                &filtered_anchor(
                    frames[3],
                    frame.frame_index,
                    first_physical_front,
                    &current,
                    first_physical_back,
                    radius,
                ),
                &mut state.panoramic_horizontal_axis,
                frame.product53_0_0,
            );
            let reference = knots[2];
            align_sign(&mut knots[3], &reference);
        }

        let output = squad(
            &state.panoramic_knots,
            &state.panoramic_knot_frames,
            frame.frame_index,
        );
        return Ok(finish_direction_lock_update(
            state,
            &output,
            frame.frame_index,
        ));
    }

    if !is_finite_non_zero(&frame.sampled_attitude) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "hyperlapse 采样姿态必须为有限非零四元数",
        ));
    }
    let ftr = quaternion_ftr(
        first_physical_front,
        first_physical_back,
        &frame.sampled_attitude,
    );
    let current_horizontal = hyperlapse_horizontal_quaternion(
        &ftr,
        &mut state.hyperlapse_horizontal_axis,
        frame.product53_0_0,
    );
    let maximum_anchor_count = first_physical_front.len().max(first_physical_back.len());
    let temporal_window = ((maximum_anchor_count as f64 * 0.25) as i32).min(24);

    let frame64 = i64::from(frame.frame_index);
    if !state.hyperlapse_initialized {
        state.hyperlapse_filtered_anchor = current_horizontal;
        state.hyperlapse_initialized = true;
    } else if state.last_frame_index != frame64 {
        // C++ 在 uint64 上相减（按模），这里用 wrapping_sub 保持同一语义。
        let distance = if state.last_frame_index < frame64 {
            (frame64 as u64).wrapping_sub(state.last_frame_index as u64)
        } else {
            (state.last_frame_index as u64).wrapping_sub(frame64 as u64)
        };
        let limited_distance = distance.min(10) as f64;
        let distance_factor = (1.0 - limited_distance / 10.0) as f32;
        let alpha = (f64::from(temporal_window) / 24.0) * 0.95 * f64::from(distance_factor);
        state.hyperlapse_filtered_anchor = quaternion_slerp(
            &current_horizontal,
            &state.hyperlapse_filtered_anchor,
            alpha,
        );
    }
    let anchor = state.hyperlapse_filtered_anchor;
    Ok(finish_direction_lock_update(
        state,
        &anchor,
        frame.frame_index,
    ))
}

/// 恒定等价锚点的便捷入口，保留给已有调用方。
///
/// 它以锚点本身作为当前与时序采样姿态，并转交完整状态机；非恒定输入应直接调用
/// [`update_direction_lock`]。
///
/// # Errors
///
/// 锚点无效、前后旋转不等价、帧号超出 `i32` 或状态机失败时返回错误。
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "更新计数已校验不超过 i32"
)]
pub fn update_direction_lock_constant_anchor(
    state: &mut DirectionLockState,
    front_anchor: &Quaternion,
    back_anchor: &Quaternion,
) -> Result<EisMatrix4> {
    const EQUIVALENT_ROTATION_TOLERANCE: f64 = 1.0e-9;
    if !is_finite_non_zero(front_anchor) || !is_finite_non_zero(back_anchor) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "DirectionLock 锚点必须为有限非零四元数",
        ));
    }

    let front = normalize_without_fallback(front_anchor);
    let back = normalize_without_fallback(back_anchor);
    if quaternion_dot(&front, &back).abs() < 1.0 - EQUIVALENT_ROTATION_TOLERANCE {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::Unsupported,
            "恒定锚点便捷接口要求前后旋转等价",
        ));
    }
    if state.update_count > i32::MAX.unsigned_abs() as usize {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "恒定锚点帧号超出 Studio 的 32 位范围",
        ));
    }

    let frame = DirectionLockFrame {
        frame_index: state.update_count as i32,
        current_attitudes: vec![*front_anchor],
        sampled_attitude: *front_anchor,
        product53_0_0: false,
    };
    let mut first_front = [*front_anchor];
    let mut first_back = [*back_anchor];
    update_direction_lock(state, &frame, &mut first_front, &mut first_back)
}
