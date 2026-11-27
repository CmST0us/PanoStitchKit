// SPDX-License-Identifier: LicenseRef-Proprietary

//! EIS 姿态矩阵运算。
//!
//! 全程使用原生 `f64`，不经过 `f32` 收窄（除默认方向里刻意保留的 float 长度比较）。
//! 运算顺序、fma 位置与零的符号都是数值契约：增稳的输出是每一帧的全景朝向，最低位的
//! 差异会在长序列上累积成可见的缓慢漂移，而不是某一帧的明显错误。
//!
//! 特别地：`fma(-a, b, -c)` 与 `-fma(a, b, c)` 在零的符号上可能不同，因此下面保留前者
//! 的写法，不做代数化简。
//!
//! ## 浮点收缩
//!
//! C++ 源文件在文件顶部写了 `#pragma clang fp contract(off)`，覆盖整个文件（包括文件
//! 末尾的工厂标定转换），因此本模块逐位一致：只有 C++ 显式的 `std::fma` 写成
//! [`f64::mul_add`]，其余乘、加、减保留各自的舍入。`sin`/`cos` 走平台 libm，与 C++ 的
//! `std::sin`/`std::cos` 相同。

use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::heading_math::{heading_atan2, heading_half_angle_sin};
use crate::pano_mesh::{DualLensCalibration, LensCalibration};

/// 上传给 GPU 的 4×4 变换。
///
/// **列主序** `f32`，与 [`EisRotation3d`] 的行主序 `f64` 不同——两者服务于不同的消费
/// 者，混用会得到转置的结果。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisMatrix4 {
    /// 列主序元素：(row, column) 位于 `values[row + 4 * column]`。
    pub values: [f32; 16],
}

impl EisMatrix4 {
    /// 元素 (row, column)。
    #[must_use]
    pub fn at(&self, row: usize, column: usize) -> f32 {
        self.values[row + 4 * column]
    }
}

/// 行主序 3×3 `f64` 矩阵。默认是单位矩阵。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EisRotation3d {
    /// 行主序元素：(row, column) 位于 `values[row * 3 + column]`。
    pub values: [f64; 9],
}

impl Default for EisRotation3d {
    fn default() -> Self {
        Self {
            values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl EisRotation3d {
    /// 元素 (row, column)。
    #[must_use]
    pub fn at(&self, row: usize, column: usize) -> f64 {
        self.values[row * 3 + column]
    }
}

/// 六个全局校准字段。
///
/// 这些值必须由已验证的初始化映射提供；默认的单位值只是结构初值，不代表已经完成真实
/// 相机标定。字段名沿用参考实现中的偏移量。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisFineTuningParameters {
    /// 偏移 0x0090 的矩阵。
    pub rotation0090: EisRotation3d,
    /// 偏移 0x0120 的矩阵。
    pub rotation0120: EisRotation3d,
    /// 偏移 0x0760 的矩阵。
    pub rotation0760: EisRotation3d,
    /// 偏移 0x07a8 的矩阵。
    pub rotation07a8: EisRotation3d,
    /// 偏移 0x0810 的四元数。
    pub quaternion0810: Quaternion,
    /// 偏移 0x0850 的四元数。
    pub quaternion0850: Quaternion,
}

fn finite(matrix: &EisRotation3d) -> bool {
    matrix.values.iter().all(|value| value.is_finite())
}

fn checked(matrix: EisRotation3d) -> Result<EisRotation3d> {
    if !finite(&matrix) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "EIS double 矩阵包含非有限值或运算溢出",
        ));
    }
    Ok(matrix)
}

fn calibration_basis(parameters: &EisFineTuningParameters) -> EisRotation3d {
    let inner = multiply_eis_rotations(&parameters.rotation0120, &parameters.rotation0760);
    let middle = multiply_eis_rotations(&parameters.rotation0090, &inner);
    multiply_eis_rotations(&parameters.rotation07a8, &middle)
}

fn multiply_vector(matrix: &EisRotation3d, vector: [f64; 3]) -> [f64; 3] {
    let mut output = [0.0_f64; 3];
    for (row, value) in output.iter_mut().enumerate() {
        let middle = matrix.at(row, 1) * vector[1];
        let head = matrix.at(row, 0).mul_add(vector[0], middle);
        *value = matrix.at(row, 2).mul_add(vector[2], head);
    }
    output
}

fn heading_from_axis(axis: [f64; 3]) -> Quaternion {
    // calculateAngle(x,z,0,1)，保留 FMA 对负零的行为。
    let dot = axis[0].mul_add(0.0, axis[2] * 1.0);
    let cross = axis[0].mul_add(1.0, -(0.0 * axis[2]));
    let mut angle = heading_atan2(cross, dot);
    // genQuaternion(0, angle, 0) 是旋转向量入口，并非 Euler 入口。
    let norm = 0.0_f64
        .mul_add(0.0, 0.0_f64.mul_add(0.0, angle * angle))
        .sqrt();
    if norm > 1.0e-9 {
        angle /= norm;
    }
    let sine = heading_half_angle_sin(norm * 0.5);
    let cosine = (norm * 0.5).cos();
    // Camera -> Gimbal：(x,y,z,w) -> (z,x,y,w)。
    Quaternion::new(sine * 0.0, sine * 0.0, sine * angle, cosine)
}

/// 3×3 矩阵乘法 `first · second`。
///
/// 保留参考实现的 middle product → fma(0) → fma(2) 顺序。
#[must_use]
pub fn multiply_eis_rotations(first: &EisRotation3d, second: &EisRotation3d) -> EisRotation3d {
    let mut output = EisRotation3d::default();
    for row in 0..3 {
        for column in 0..3 {
            let middle = first.at(row, 1) * second.at(1, column);
            let head = first.at(row, 0).mul_add(second.at(0, column), middle);
            output.values[row * 3 + column] = first.at(row, 2).mul_add(second.at(2, column), head);
        }
    }
    output
}

/// 求逆。
///
/// 用伴随矩阵除以行列式，**不能**用旋转矩阵的转置替换——参考实现如此，而且输入不保证
/// 是正交的。
///
/// # Errors
///
/// 输入或结果含非有限值、行列式为零或溢出时返回 [`ErrorCode::InvalidArgument`]。
pub fn invert_eis_rotation(input: &EisRotation3d) -> Result<EisRotation3d> {
    if !finite(input) {
        return checked(*input);
    }
    let m = &input.values;
    // 0x1001782ac：包括 fnmul 的独立舍入与 fnmadd 的负乘积/负加数。fnmadd 必须用
    // fma(-a,b,-c)，而非 -fma(a,b,c)：二者的零符号可不同。
    let c20 = m[3].mul_add(m[7], -(m[4] * m[6]));
    let negative_gb = -(m[6] * m[1]);
    let ah_minus_gb = m[0].mul_add(m[7], negative_gb);
    let c21 = (-m[0]).mul_add(m[7], -negative_gb);
    let partial = m[2].mul_add(c20, -(ah_minus_gb * m[5]));
    let c22 = m[4].mul_add(m[0], -(m[3] * m[1]));
    let determinant = m[8].mul_add(c22, partial);
    if !determinant.is_finite() || determinant == 0.0 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "EIS double 矩阵不可逆或行列式溢出",
        ));
    }
    let output = EisRotation3d {
        values: [
            m[4].mul_add(m[8], -(m[5] * m[7])) / determinant,
            (-m[1]).mul_add(m[8], m[2] * m[7]) / determinant,
            m[1].mul_add(m[5], -(m[4] * m[2])) / determinant,
            m[5].mul_add(m[6], -(m[3] * m[8])) / determinant,
            (-m[2]).mul_add(m[6], m[0] * m[8]) / determinant,
            m[2].mul_add(m[3], -(m[5] * m[0])) / determinant,
            c20 / determinant,
            c21 / determinant,
            c22 / determinant,
        ],
    };
    checked(output)
}

/// 四元数转矩阵。
///
/// 保留原生 `f64` 运算顺序与数组方向。不归一化输入。
#[must_use]
pub fn quaternion_to_eis_rotation3d(q: &Quaternion) -> EisRotation3d {
    let x2 = q.x + q.x;
    let y2 = q.y + q.y;
    let z2 = q.z + q.z;
    let xx = q.x * x2;
    let yy = q.y * y2;
    let zz = q.z * z2;
    let xy = q.y * x2;
    let wz = q.w * z2;
    let xz = q.z * x2;
    let wy = q.w * y2;
    let yz = q.z * y2;
    let wx = q.w * x2;
    EisRotation3d {
        values: [
            (1.0 - yy) - zz,
            xy + wz,
            xz - wy,
            xy - wz,
            (1.0 - xx) - zz,
            yz + wx,
            xz + wy,
            yz - wx,
            (1.0 - xx) - yy,
        ],
    }
}

/// `Ry(yaw) · (Rz(roll) · Rx(pitch))`。
///
/// 保留每一次乘法与其中的零项，不能用化简后的 Euler 展开式替换。
#[must_use]
pub fn three_axis_eis_rotation(pitch: f64, yaw: f64, roll: f64) -> EisRotation3d {
    let (sp, cp) = (pitch.sin(), pitch.cos());
    let (sy, cy) = (yaw.sin(), yaw.cos());
    let (sr, cr) = (roll.sin(), roll.cos());
    let x = EisRotation3d {
        values: [1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp],
    };
    let y = EisRotation3d {
        values: [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy],
    };
    let z = EisRotation3d {
        values: [cr, -sr, 0.0, sr, cr, 0.0, 0.0, 0.0, 1.0],
    };
    multiply_eis_rotations(&y, &multiply_eis_rotations(&z, &x))
}

/// 缺省方向。
///
/// 读取所给融合姿态组的**最后一项**，保留双参考轴的 `f32` 长度比较——比较在 float 上
/// 做，用 double 比较会在两轴接近时选到另一根。普通全景传入 frame0 的姿态组，后续帧
/// 重复使用这个方向；本接口不是有状态的 `DirectionLock`。
///
/// C++ 的 `product53_0_0` 默认值为 `false`。
///
/// # Errors
///
/// 姿态组为空或超过 `i32` 项，或矩阵含非有限值时返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::cast_possible_truncation,
    reason = "参考实现刻意把长度落到 float 上比较"
)]
pub fn build_eis_default_direction(
    anchor_attitudes: &[Quaternion],
    product53_0_0: bool,
) -> Result<EisRotation3d> {
    let Some(q) = anchor_attitudes.last() else {
        return Err(default_direction_error());
    };
    if anchor_attitudes.len() > i32::MAX.unsigned_abs() as usize {
        return Err(default_direction_error());
    }
    // 原函数 Gimbal -> Camera 后只共轭 xyz，不执行归一化或 quaternionInverse。
    let rotation = quaternion_to_eis_rotation3d(&Quaternion::new(-q.y, -q.z, -q.x, q.w));
    if !finite(&rotation) {
        return checked(rotation);
    }
    let primary = multiply_vector(&rotation, [0.0, 0.0, 1.0]);
    let secondary = multiply_vector(
        &rotation,
        [0.0, if product53_0_0 { 1.0 } else { -1.0 }, 0.0],
    );
    let primary_length = primary[0]
        .mul_add(primary[0], primary[2] * primary[2])
        .sqrt() as f32;
    let secondary_length = secondary[0]
        .mul_add(secondary[0], secondary[2] * secondary[2])
        .sqrt() as f32;
    let selected = if product53_0_0 || secondary_length > primary_length {
        secondary
    } else {
        primary
    };
    checked(quaternion_to_eis_rotation3d(&heading_from_axis(selected)))
}

fn default_direction_error() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::InvalidArgument,
        "默认 EIS 方向需要非空且不超过 int32 的姿态组",
    )
}

/// 完整的矩阵微调阶段，保留每一次乘法与求逆，不做代数约分。
///
/// # Errors
///
/// 校准基不可逆或结果含非有限值时返回 [`ErrorCode::InvalidArgument`]。
pub fn fine_tune_eis_rotation(
    input: &EisRotation3d,
    parameters: &EisFineTuningParameters,
) -> Result<EisRotation3d> {
    let basis = calibration_basis(parameters);
    let inverse_basis = invert_eis_rotation(&basis)?;
    let q0 = quaternion_to_eis_rotation3d(&parameters.quaternion0810);
    let q1 = quaternion_to_eis_rotation3d(&parameters.quaternion0850);
    let right = multiply_eis_rotations(input, &q0);
    let left = multiply_eis_rotations(&q1, &right);
    let transformed = multiply_eis_rotations(&left, &inverse_basis);
    checked(multiply_eis_rotations(&basis, &transformed))
}

/// `VideoMode=0` 的采样后矩阵链。不含其他 `VideoMode`，也不是完整增稳入口。
///
/// # Errors
///
/// 任一步求逆失败或结果含非有限值时返回 [`ErrorCode::InvalidArgument`]。
pub fn compose_eis_and_horizontal_rotation(
    sampled_attitude: &Quaternion,
    parameters: &EisFineTuningParameters,
) -> Result<EisRotation3d> {
    let tuned =
        fine_tune_eis_rotation(&quaternion_to_eis_rotation3d(sampled_attitude), parameters)?;
    let inverse_tuned = invert_eis_rotation(&tuned)?;
    // 原函数重新计算 basis，不能用符号化简消去任何校准乘法。
    let inverse_basis = invert_eis_rotation(&calibration_basis(parameters))?;
    let q0 = quaternion_to_eis_rotation3d(&parameters.quaternion0810);
    let right = multiply_eis_rotations(&q0, &inverse_basis);
    checked(multiply_eis_rotations(&right, &inverse_tuned))
}

/// 参考实现用的是 `3.141592653`（`0x1.921fb542fe938p+1`），不是系统的 `M_PI`；先
/// `/180` 再乘这个常量。换成 `M_PI` 会在角度换算上差几个 ulp。
const REFERENCE_PI: f64 = f64::from_bits(0x4009_21fb_542f_e938);

fn pano_eis_fine_tuning(
    calibration: &DualLensCalibration,
    oq102: bool,
) -> Result<EisFineTuningParameters> {
    let master = &calibration.master;
    let slave = &calibration.slave;
    let usable = |lens: &LensCalibration| {
        lens.fx.is_finite()
            && lens.fx > 0.0
            && lens.fy.is_finite()
            && lens.fy > 0.0
            && lens.pitch.is_finite()
            && lens.yaw.is_finite()
            && lens.roll.is_finite()
    };
    if !usable(master) || !usable(slave) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 初始化需要有效的工厂内外参",
        ));
    }

    let mut output = EisFineTuningParameters::default();
    let master_rotation = three_axis_eis_rotation(
        (master.pitch / 180.0) * REFERENCE_PI,
        (master.yaw / 180.0) * REFERENCE_PI,
        (master.roll / 180.0) * REFERENCE_PI,
    );
    output.rotation0120 = invert_eis_rotation(&master_rotation)?;
    output.rotation0090 = three_axis_eis_rotation(REFERENCE_PI * 0.5, 0.0, 0.0);
    output.rotation0760.values = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    output.rotation07a8.values = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    // 两个机型的判据读的是**不同字段**：10.2.0 用相机-IMU 标定的布尔位，10.1.0 用两颗
    // 镜头的标定温度是否 >=1。
    let use_extrinsic = if oq102 {
        master.camera_imu_calibration_enabled && slave.camera_imu_calibration_enabled
    } else {
        master.calibration_temperature >= 1 && slave.calibration_temperature >= 1
    };
    if use_extrinsic {
        output.quaternion0850 = master.camera_imu_extrinsic;
    }
    let q = output.quaternion0850;
    let length =
        q.w.mul_add(q.w, q.z.mul_add(q.z, q.x.mul_add(q.x, q.y * q.y)))
            .sqrt();
    if !length.is_finite() || length == 0.0 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "EIS 的相机-IMU 校准四元数无效",
        ));
    }
    output.quaternion0810 =
        Quaternion::new(-q.x / length, -q.y / length, -q.z / length, q.w / length);
    Ok(output)
}

/// 从 10.1.0 的工厂标定重建 EIS 全局校准的六个字段。
///
/// 判据是两颗镜头的标定温度是否都 `>= 1`（与 10.2.0 读的是不同字段，这不是可以统一
/// 的重复）。
///
/// # Errors
///
/// 焦距或外参角非有限、焦距非正，或相机-IMU 四元数长度非有限或为零时返回
/// [`ErrorCode::InvalidFormat`]；主镜头旋转不可逆时返回 [`ErrorCode::InvalidArgument`]。
pub fn oq101_eis_fine_tuning(calibration: &DualLensCalibration) -> Result<EisFineTuningParameters> {
    pano_eis_fine_tuning(calibration, false)
}

/// 从 10.2.0 的工厂标定重建 EIS 全局校准的六个字段。
///
/// 判据是两颗镜头的相机-IMU 标定布尔位是否都为真。
///
/// # Errors
///
/// 同 [`oq101_eis_fine_tuning`]。
pub fn oq102_eis_fine_tuning(calibration: &DualLensCalibration) -> Result<EisFineTuningParameters> {
    pano_eis_fine_tuning(calibration, true)
}
