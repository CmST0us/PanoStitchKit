// SPDX-License-Identifier: LicenseRef-Proprietary

//! EIS 运行时的两件事：**采样姿态**与**合成 Studio 视图矩阵**。
//!
//! 它们都不碰容器——时序与姿态由调用方先取出来（[`EisSamplingFacts`]），与 `ViewHold`
//! 构造那次立的规矩一致。
//!
//! ## 两处数值顺序是契约，不是风格
//!
//! - 合成视图矩阵时，`D * E` 先**收窄到 float** 再用 FMA 相乘；外面那两次乘以基变换
//!   矩阵却是 double、从 +0 逐项累加。混用一种精度会在最低位上分叉，而那个矩阵直接喂
//!   给 GPU 的 dispatch 参数。
//! - 采样位置的算式里，行时间在 **float** 上连乘三次、曝光在 double 上算、周期与相位
//!   是整数除法。把它们统一成 double 会改变落到哪一对姿态之间。
//!
//! C++ 源文件没有关闭浮点收缩；这里显式的 `std::fma` 写成 `mul_add`，其余保留普通的
//! 乘加。

use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::eis_rotation::EisRotation3d;
use crate::slice_sampling::quaternion_slerp;

/// 行主序的 double 3×3。
///
/// 与 [`EisRotation3d`] 分开是因为它是**交给 GPU 的那一份**：已经做完基变换与转置，
/// 不再参与后续的旋转合成。默认是单位矩阵。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EisRuntimeMatrix3 {
    /// 行主序元素：(row, column) 位于 `row_major[row * 3 + column]`。
    pub row_major: [f64; 9],
}

impl Default for EisRuntimeMatrix3 {
    fn default() -> Self {
        Self {
            row_major: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl EisRuntimeMatrix3 {
    /// 元素 (row, column)。
    #[must_use]
    pub fn at(&self, row: usize, column: usize) -> f64 {
        self.row_major[row * 3 + column]
    }
}

/// 计算 `(Cᵀ · (D·E) · C)ᵀ`，其中 `C = [[0,0,1],[0,-1,0],[1,0,0]]`。
///
/// 末尾那次转置来自 wrapper：它把行主序的连续值原样当作 GPU 的**列**去解释。去掉它
/// 不会报错，画面会绕着另一个轴转。
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "参考实现刻意把 D 与 E 收窄到 float 再相乘"
)]
pub fn compose_studio_view_matrix(
    direction: &EisRotation3d,
    eis: &EisRotation3d,
) -> EisRuntimeMatrix3 {
    // D * E：**先收窄到 float**，再用 FMA 累加。这一步与外面两次基变换的精度不同。
    let mut product = EisRotation3d::default();
    for row in 0..3 {
        for column in 0..3 {
            let middle = direction.at(row, 1) as f32 * eis.at(1, column) as f32;
            let head = (direction.at(row, 0) as f32).mul_add(eis.at(0, column) as f32, middle);
            product.values[row * 3 + column] =
                f64::from((direction.at(row, 2) as f32).mul_add(eis.at(2, column) as f32, head));
        }
    }

    let basis = EisRotation3d {
        values: [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
    };
    // 从 +0 开始逐项 double 累加——**包括零的符号**。改成 fma 或改变初值会让含零元素
    // 的那几项翻符号。
    let multiply = |a: &EisRotation3d, b: &EisRotation3d| {
        let mut result = EisRotation3d::default();
        for row in 0..3 {
            for column in 0..3 {
                let mut sum = 0.0_f64;
                for index in 0..3 {
                    sum += a.at(row, index) * b.at(index, column);
                }
                result.values[row * 3 + column] = sum;
            }
        }
        result
    };
    let rows = multiply(&multiply(&basis, &product), &basis);

    let mut result = EisRuntimeMatrix3::default();
    // 末尾转置：wrapper 把行主序的连续值当作 GPU 的列。
    for row in 0..3 {
        for column in 0..3 {
            result.row_major[row * 3 + column] = rows.at(column, row);
        }
    }
    result
}

/// 采样一帧姿态所需的时序事实。调用方从元数据里取出来。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EisSamplingFacts {
    /// IMU 采样率，1..1000000 Hz。
    pub imu_sampling_rate: u32,
    /// 已经过产品修正的 ITD。
    pub itd_value: i32,
    /// LRO。
    pub lro_value: u32,
    /// 传感器高度。
    pub sensor_height: u32,
    /// 曝光时长的有理数分子。
    pub exposure_numerator: i32,
    /// 曝光时长的有理数分母，必须为正。
    pub exposure_denominator: i32,
    /// 0..7 的相位。
    pub vsync_position: u32,
}

/// 校验采样时序。
///
/// 校验 IMU 采样率、LRO、传感器尺寸（适配 Osmo 360 8K/6K/5.7K/4K 等正尺寸模式）以及
/// `ITD × 125` 的 `i32` 范围。
///
/// # Errors
///
/// 时序字段缺失或超范围、传感器尺寸无效、ITD×125 超出 `i32` 时返回错误。
pub fn validate_eis_sampling_facts(
    facts: &EisSamplingFacts,
    sensor_width: u32,
    sensor_height: u32,
) -> Status {
    if facts.imu_sampling_rate == 0
        || facts.imu_sampling_rate > 1_000_000
        || facts.lro_value == 0
        || facts.lro_value > i32::MAX.unsigned_abs()
        || facts.sensor_height == 0
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 的采样时序字段缺失或超范围",
        ));
    }
    if sensor_width < 2
        || sensor_height < 2
        || sensor_width > i32::MAX.unsigned_abs()
        || sensor_height > i32::MAX.unsigned_abs()
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 传感器尺寸无效（需至少 2×2 且不超过 int32 上限）",
        ));
    }
    let itd = i64::from(facts.itd_value) * 125;
    if i32::try_from(itd).is_err() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "ITD×125 超出 int32",
        ));
    }
    Ok(())
}

/// 逐字保留参考实现的 FMA 嵌套顺序：先 x*x + y*y，再套 z、再套 w。
fn valid_quaternion(q: &Quaternion) -> bool {
    let length =
        q.w.mul_add(q.w, q.z.mul_add(q.z, q.x.mul_add(q.x, q.y * q.y)));
    length.is_finite() && length > 0.0
}

/// 在当前帧与上一帧的姿态序列之间取一个时刻。
///
/// `previous` 为空时**复制当前组**——参考实现的 wrapper 就是这么做的，不是补零，也不
/// 是把首个姿态向左延展。
///
/// # Errors
///
/// 姿态、曝光、vsync 或采样率无效，姿态组超出 `i32`，采样位置非有限，或 SLERP 产生
/// 无效四元数时返回错误。
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "采样位置按参考实现在 float 上取整，下标已被钳制到非负范围"
)]
pub fn sample_oq101_eis_attitude(
    facts: &EisSamplingFacts,
    current: &[Quaternion],
    previous: &[Quaternion],
) -> Result<Quaternion> {
    if current.is_empty()
        || facts.exposure_numerator < 0
        || facts.exposure_denominator <= 0
        || facts.vsync_position > 7
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 的姿态、曝光或 vsync 无效",
        ));
    }
    // C++ 在采样率为 0 时做整数除零（未定义行为）；这里如实拒绝。
    let Ok(rate) = i32::try_from(facts.imu_sampling_rate) else {
        return Err(sampling_rate_error());
    };
    if rate == 0 {
        return Err(sampling_rate_error());
    }
    // previous 为空时**复制当前组**。
    let earlier = if previous.is_empty() {
        current
    } else {
        previous
    };
    let int32_max = i32::MAX.unsigned_abs() as usize;
    for group in [earlier, current] {
        if group.len() > int32_max {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "EIS 姿态组超出 int32",
            ));
        }
        if !group.iter().all(valid_quaternion) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "EIS 姿态组含无效四元数",
            ));
        }
    }

    let prefix = 33 * (facts.imu_sampling_rate / 1000) as usize;
    if current.len() > int32_max - prefix {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "EIS 合并姿态组超出 int32",
        ));
    }
    let count = prefix + current.len();
    // 两组长度都不超过 i32::MAX，下标运算不会溢出；earlier 的下标钳制到 0。
    let at = |index: usize| -> &Quaternion {
        if index >= prefix {
            return &current[index - prefix];
        }
        let earlier_index = earlier.len() as i64 - prefix as i64 + index as i64;
        &earlier[earlier_index.max(0) as usize]
    };

    // 行时间在 **float** 上连乘三次。统一成 double 会改变落到哪一对姿态之间。
    let mut row_time = 959.0_f32 / 1920.0_f32;
    row_time *= facts.lro_value as f32;
    row_time *= facts.sensor_height as f32;
    let exposure = (f64::from(facts.exposure_numerator) / f64::from(facts.exposure_denominator))
        * 1_000_000.0
        * 0.5;
    let period = 1_000_000 / rate;
    let phase = facts.vsync_position as i32;
    // C++ 在 int 上算 `itd * 125`；有效输入（已由校验保证不溢出）下与这里的 double
    // 乘积逐位相同。
    let mut position = f64::from(row_time) / 1000.0 + f64::from(facts.itd_value) * 125.0 - exposure;
    // 整数除法在前、乘法在后：`(period / 8) * (8 - phase)`，不是
    // `period * (8 - phase) / 8`。两者在 period 不是 8 的倍数时不同。
    position -= f64::from((period / 8) * (8 - phase));
    let rounded = (position / f64::from(period)) as f32;
    if !rounded.is_finite() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 采样位置非有限",
        ));
    }

    let last = (count - 1) as f64;
    let index = |value: f64| value.clamp(0.0, last) as usize;
    let lower = index(f64::from(rounded.floor()));
    let upper = index(f64::from(rounded.ceil()));
    let fraction = if lower == upper {
        0.0
    } else {
        f64::from(rounded - lower as f32)
    };
    let output = quaternion_slerp(at(lower), at(upper), fraction);
    if !valid_quaternion(&output) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 的 SLERP 产生了无效四元数",
        ));
    }
    Ok(output)
}

fn sampling_rate_error() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::InvalidFormat,
        "EIS 的采样时序字段缺失或超范围",
    )
}
