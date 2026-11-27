// SPDX-License-Identifier: LicenseRef-Proprietary

//! 与 DJI 逐位一致的四元数球面插值，以及 `ViewHold` 链上配套的归一化、求逆与矩阵转换。
//!
//! 放在配方里而不是 `pano-core`：它不是"一个 slerp"，是**DJI 那个 slerp**。三处写法
//! 与教科书不同，而且都影响结果：
//!
//! - **float 中间量**：插值参数以 `f64` 传进来，但角度、正弦与两个权重全部在 **`f32`**
//!   上算。改成 `f64` 会让结果在多数输入上差最后一两位。
//! - **0.999999 阈值**：超过它就退化成线性插值。教科书常用 0.9995；这个阈值不同，过渡
//!   点也就不同。
//! - **先归一化再插**：两端各自归一化之后才判点积符号。顺序换了，接近反向的一对四元数
//!   会走到另一条分支。
//!
//! 通用的插值将来若要进 core，应当是**另一个**函数，而不是把这个改宽——这个的职责是
//! 复现，不是"正确"。
//!
//! C++ 源文件没有关闭浮点收缩，本模块允许最低有效位级别的差异；运算顺序与 `f32`/`f64`
//! 中间类型仍与 C++ 一致。

use pano_core::math::{Matrix3, Quaternion, Vector3};

const QUATERNION_EPSILON: f64 = 1.0e-15;

/// **自带归一化，不用 [`Quaternion::normalized`]。**
///
/// 两者都合法，但不逐位相同：core 那个算的是 `x / magnitude`（一次舍入），旧实现算的是
/// `x * (1.0 / length)`（两次）。退化时的阈值也不同——core 只在 magnitude 恰为零时退回
/// 单位元，旧实现的门槛是 1e-15，还额外挡住非有限值。
///
/// 这个函数的职责是**复现**，所以归一化也要照搬。想要"更好"的那一版时应该调用 core 的，
/// 而不是把这里改宽。
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "NaN 必须落进拒绝分支，与 C++ 的 !(x > y) 一致"
)]
fn normalized_dji_compatible(q: Quaternion) -> Quaternion {
    let length = q.norm();
    if !(length > QUATERNION_EPSILON) || !length.is_finite() {
        return Quaternion::IDENTITY;
    }
    let scale = 1.0 / length;
    Quaternion::new(q.x * scale, q.y * scale, q.z * scale, q.w * scale)
}

/// DJI 兼容的球面插值。
///
/// `t` 落在 `[0, 1]` 之外时不夹取：调用方负责。夹取会掩盖上游的索引错误。
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "参考实现刻意把点积与插值参数落到 float 上"
)]
pub fn slerp_dji_compatible(a: &Quaternion, b: &Quaternion, t: f64) -> Quaternion {
    let first = normalized_dji_compatible(*a);
    let mut second = normalized_dji_compatible(*b);

    // 点积在 double 上算，但立刻落到 float——后面的 acos / sin 全在 float 上，这一步的
    // 精度决定了分支判断与角度。
    let mut cosine =
        (first.x * second.x + first.y * second.y + first.z * second.z + first.w * second.w) as f32;
    if cosine < 0.0 {
        second = Quaternion::new(-second.x, -second.y, -second.z, -second.w);
        cosine = -cosine;
    }
    // std::min(cosine, 1.0F)：cosine 不是 NaN 时与 f32::min 相同。
    cosine = cosine.min(1.0);

    let interpolation = t as f32;
    let (first_weight, second_weight) = if cosine > 0.999_999 {
        (1.0 - interpolation, interpolation)
    } else {
        let angle = cosine.acos();
        let inverse_sine = 1.0 / angle.sin();
        (
            ((1.0 - interpolation) * angle).sin() * inverse_sine,
            (interpolation * angle).sin() * inverse_sine,
        )
    };
    let first_weight = f64::from(first_weight);
    let second_weight = f64::from(second_weight);

    let result = Quaternion::new(
        first.x * first_weight + second.x * second_weight,
        first.y * first_weight + second.y * second_weight,
        first.z * first_weight + second.z * second_weight,
        first.w * first_weight + second.w * second_weight,
    );
    normalized_dji_compatible(result)
}

/// 与 DJI 一致的归一化。
///
/// 与 [`Quaternion::normalized`] **不逐位相同**：core 那个算 `x / magnitude`（一次舍入），
/// 这个算 `x * (1.0 / length)`（两次）；退化阈值也不同（1e-15 加上非有限值检查，而不是
/// 只看是否恰为零）。ViewHold 这条链上每一步都要用它，混用会让姿态在最后一两位上漂开
/// ——而那在长序列上会累积。
#[must_use]
pub fn normalized_for_dji_view_hold(q: &Quaternion) -> Quaternion {
    normalized_dji_compatible(*q)
}

/// 与 DJI 一致的求逆。
///
/// 单位四元数的逆**数学上**等于共轭，但旧实现算的是 `conjugate * (1 / |q|²)`，而归一化
/// 之后的 `|q|²` 并不保证恰为 1.0。
///
/// 实测下来在 `ViewHold` 这条链上两者没有可观测的差异，照搬仍然是对的——差异是否出现
/// 取决于输入，而"这批输入上没差"证不了"所有输入上都没差"。这里的成本只有几行。
#[must_use]
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "NaN 必须落进拒绝分支，与 C++ 的 !(x > y) 一致"
)]
pub fn inverse_for_dji_view_hold(q: &Quaternion) -> Quaternion {
    let length_squared = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if !(length_squared > QUATERNION_EPSILON) || !length_squared.is_finite() {
        return Quaternion::IDENTITY;
    }
    let c = q.conjugate();
    let scale = 1.0 / length_squared;
    Quaternion::new(c.x * scale, c.y * scale, c.z * scale, c.w * scale)
}

/// 旋转矩阵 → 四元数，四分支取最大对角元的那条。
///
/// 分支选择不是优化：迹接近 -1 时第一条分支的 `sqrt(trace + 1)` 会趋零，除法放大舍入。
/// 四条分支的**比较顺序**逐字保留——`r00 > r11 && r00 > r22` 在两者相等时选后一条，
/// 换成 `>=` 会在对称输入上换分支，结果差在最后一两位。
///
/// 收尾用 [`normalized_for_dji_view_hold`]，不是 core 的 [`Quaternion::normalized`]。
#[must_use]
pub fn quaternion_from_rotation_matrix(matrix: &Matrix3) -> Quaternion {
    let r = &matrix.rows;
    let trace = r[0][0] + r[1][1] + r[2][2];
    let output = if trace > 0.0 {
        let scale = (trace + 1.0).sqrt() * 2.0;
        Quaternion::new(
            (r[2][1] - r[1][2]) / scale,
            (r[0][2] - r[2][0]) / scale,
            (r[1][0] - r[0][1]) / scale,
            0.25 * scale,
        )
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let scale = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        Quaternion::new(
            0.25 * scale,
            (r[0][1] + r[1][0]) / scale,
            (r[0][2] + r[2][0]) / scale,
            (r[2][1] - r[1][2]) / scale,
        )
    } else if r[1][1] > r[2][2] {
        let scale = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        Quaternion::new(
            (r[0][1] + r[1][0]) / scale,
            0.25 * scale,
            (r[1][2] + r[2][1]) / scale,
            (r[0][2] - r[2][0]) / scale,
        )
    } else {
        let scale = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        Quaternion::new(
            (r[0][2] + r[2][0]) / scale,
            (r[1][2] + r[2][1]) / scale,
            0.25 * scale,
            (r[1][0] - r[0][1]) / scale,
        )
    };
    normalized_for_dji_view_hold(&output)
}

/// 四元数 → 旋转矩阵，DJI 版。
///
/// 与 [`Quaternion::to_matrix`] **不逐位相同**，差两处：
///
/// 1. 这里**先归一化**（用 [`normalized_for_dji_view_hold`]），core 那个不归一化。输入
///    不是单位四元数时两者差的不是最后一位，是整个尺度。
/// 2. 对角线写作 `1 - 2yy - 2zz`，core 写作 `1 - 2(yy + zz)`。非对角线的 `2a ± 2b` 与
///    `2(a ± b)` 逐位相同（乘 2 是精确的），只有对角线这条不是。
///
/// 那点差异在 `ViewHold` 下游被 float 源坐标吃掉了，但照搬仍然是对的：差异是否浮出来取决
/// 于输入。成本与旧实现相同——它同样是逐像素建一次矩阵。
#[must_use]
pub fn rotation_matrix_dji_compatible(input: &Quaternion) -> Matrix3 {
    let q = normalized_for_dji_view_hold(input);
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let xz = q.x * q.z;
    let yz = q.y * q.z;
    let wx = q.w * q.x;
    let wy = q.w * q.y;
    let wz = q.w * q.z;

    // 对角线的 `1 - 2a - 2b` 不能合成 `1 - 2(a + b)`。
    Matrix3 {
        rows: [
            [
                1.0 - 2.0 * yy - 2.0 * zz,
                2.0 * xy - 2.0 * wz,
                2.0 * xz + 2.0 * wy,
            ],
            [
                2.0 * xy + 2.0 * wz,
                1.0 - 2.0 * xx - 2.0 * zz,
                2.0 * yz - 2.0 * wx,
            ],
            [
                2.0 * xz - 2.0 * wy,
                2.0 * yz + 2.0 * wx,
                1.0 - 2.0 * xx - 2.0 * yy,
            ],
        ],
    }
}

/// 用 [`rotation_matrix_dji_compatible`] 的矩阵旋转一个向量。ViewHold 的射线与 EIS 的
/// 水平轴都走这条。
#[must_use]
pub fn rotate_dji_compatible(q: &Quaternion, v: Vector3) -> Vector3 {
    rotation_matrix_dji_compatible(q).apply(v)
}
