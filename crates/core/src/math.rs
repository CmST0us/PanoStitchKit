// SPDX-License-Identifier: LicenseRef-Proprietary

//! 数学基元。
//!
//! 约定：
//!
//! - 矩阵按 row-major 存储；
//! - 四元数分量顺序为 x/y/z/w；
//! - 旋转单位为弧度；
//! - 变换是列向量的主动变换（把点搬到新位置），不是坐标系的被动重标。

use core::f64::consts::PI;
use core::fmt;

/// `a*b + c*d + e*f`，从左到右求值。
#[inline]
fn sum3(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> f64 {
    a * b + c * d + e * f
}

/// 弧度。带单位的类型，避免把角度值当弧度传进去。
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Radians(f64);

impl Radians {
    /// 以弧度值构造。
    #[must_use]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// 弧度值。
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// 由角度构造。
    #[must_use]
    pub fn from_degrees(degrees: f64) -> Self {
        Self(degrees * (PI / 180.0))
    }

    /// 换算为角度。
    #[must_use]
    pub fn degrees(self) -> f64 {
        self.0 * (180.0 / PI)
    }
}

impl core::ops::Add for Radians {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl core::ops::Sub for Radians {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

/// 二维向量。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector2 {
    /// x 分量。
    pub x: f64,
    /// y 分量。
    pub y: f64,
}

impl Vector2 {
    /// 欧氏长度。
    #[must_use]
    pub fn length(self) -> f64 {
        self.x.hypot(self.y)
    }

    /// 各分量差的绝对值都不超过 `tolerance`。
    #[must_use]
    pub fn nearly_equals(self, other: Self, tolerance: f64) -> bool {
        (self.x - other.x).abs() <= tolerance && (self.y - other.y).abs() <= tolerance
    }
}

/// 三维向量。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector3 {
    /// x 分量。
    pub x: f64,
    /// y 分量。
    pub y: f64,
    /// z 分量。
    pub z: f64,
}

impl Vector3 {
    /// 以分量构造。
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// 点积。
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        sum3(self.x, other.x, self.y, other.y, self.z, other.z)
    }

    /// 叉积。
    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// 欧氏长度。
    #[must_use]
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    /// 单位化。零向量返回零向量。
    #[must_use]
    pub fn normalized(self) -> Self {
        let magnitude = self.length();
        if magnitude == 0.0 {
            return Self::default();
        }
        Self::new(self.x / magnitude, self.y / magnitude, self.z / magnitude)
    }

    /// 各分量差的绝对值都不超过 `tolerance`。
    #[must_use]
    pub fn nearly_equals(self, other: Self, tolerance: f64) -> bool {
        (self.x - other.x).abs() <= tolerance
            && (self.y - other.y).abs() <= tolerance
            && (self.z - other.z).abs() <= tolerance
    }
}

impl core::ops::Add for Vector3 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }
}

impl core::ops::Sub for Vector3 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

impl core::ops::Mul<f64> for Vector3 {
    type Output = Self;

    fn mul(self, scale: f64) -> Self {
        Self::new(self.x * scale, self.y * scale, self.z * scale)
    }
}

impl fmt::Display for Vector3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {}, {})", self.x, self.y, self.z)
    }
}

/// 3×3 矩阵，**row-major**：元素 (r, c) 位于 `rows[r][c]`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix3 {
    /// `rows[0]` 是第一行，不是第一列。
    pub rows: [[f64; 3]; 3],
}

impl Default for Matrix3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Matrix3 {
    /// 单位矩阵。
    pub const IDENTITY: Self = Self {
        rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// 列向量的主动变换：`M · v`。
    #[must_use]
    pub fn apply(&self, v: Vector3) -> Vector3 {
        let [r0, r1, r2] = self.rows;
        Vector3::new(
            sum3(r0[0], v.x, r0[1], v.y, r0[2], v.z),
            sum3(r1[0], v.x, r1[1], v.y, r1[2], v.z),
            sum3(r2[0], v.x, r2[1], v.y, r2[2], v.z),
        )
    }

    /// 转置。对旋转矩阵即为逆。
    #[must_use]
    pub fn transposed(&self) -> Self {
        let mut result = Self::IDENTITY;
        for (row, values) in result.rows.iter_mut().enumerate() {
            for (column, value) in values.iter_mut().enumerate() {
                *value = self.rows[column][row];
            }
        }
        result
    }

    /// `self · inner`。
    #[must_use]
    pub fn multiplied(&self, inner: &Self) -> Self {
        let mut result = Self::IDENTITY;
        for (row, values) in result.rows.iter_mut().enumerate() {
            for (column, value) in values.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for k in 0..3 {
                    sum += self.rows[row][k] * inner.rows[k][column];
                }
                *value = sum;
            }
        }
        result
    }

    /// 各元素差的绝对值都不超过 `tolerance`。
    #[must_use]
    pub fn nearly_equals(&self, other: &Self, tolerance: f64) -> bool {
        self.rows
            .iter()
            .flatten()
            .zip(other.rows.iter().flatten())
            .all(|(a, b)| (a - b).abs() <= tolerance)
    }
}

/// 单位四元数，分量顺序 **x, y, z, w**。
///
/// w 在前还是在后弄反了会得到一个"几乎正确"的旋转，症状是画面缓慢漂移而不是立刻出错。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quaternion {
    /// x 分量。
    pub x: f64,
    /// y 分量。
    pub y: f64,
    /// z 分量。
    pub z: f64,
    /// w 分量。
    pub w: f64,
}

impl Default for Quaternion {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quaternion {
    /// 恒等旋转。
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// 以分量构造。
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    /// 绕单位轴旋转指定角度。
    #[must_use]
    pub fn from_axis_angle(axis: Vector3, angle: Radians) -> Self {
        let unit = axis.normalized();
        let half = angle.value() * 0.5;
        let (sine, cosine) = half.sin_cos();
        Self::new(unit.x * sine, unit.y * sine, unit.z * sine, cosine)
    }

    /// 模长。
    #[must_use]
    pub fn norm(self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt()
    }

    /// 单位化。零四元数返回恒等旋转。
    #[must_use]
    pub fn normalized(self) -> Self {
        let magnitude = self.norm();
        if magnitude == 0.0 {
            return Self::IDENTITY;
        }
        Self::new(
            self.x / magnitude,
            self.y / magnitude,
            self.z / magnitude,
            self.w / magnitude,
        )
    }

    /// 共轭。单位四元数的共轭即逆。
    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    /// 对应的旋转矩阵。
    #[must_use]
    pub fn to_matrix(self) -> Matrix3 {
        let Self { x, y, z, w } = self;
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, xz, yz) = (x * y, x * z, y * z);
        let (wx, wy, wz) = (w * x, w * y, w * z);
        Matrix3 {
            rows: [
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
                [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
                [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
            ],
        }
    }

    /// 旋转一个向量。
    #[must_use]
    pub fn rotate(self, v: Vector3) -> Vector3 {
        self.to_matrix().apply(v)
    }

    /// 先施加 `inner`，再施加本四元数。
    #[must_use]
    pub fn multiplied(self, inner: Self) -> Self {
        let Self { x, y, z, w } = self;
        Self::new(
            w * inner.x + x * inner.w + y * inner.z - z * inner.y,
            w * inner.y - x * inner.z + y * inner.w + z * inner.x,
            w * inner.z + x * inner.y - y * inner.x + z * inner.w,
            w * inner.w - x * inner.x - y * inner.y - z * inner.z,
        )
    }

    /// 各分量差的绝对值都不超过 `tolerance`。
    #[must_use]
    pub fn nearly_equals(self, other: Self, tolerance: f64) -> bool {
        (self.x - other.x).abs() <= tolerance
            && (self.y - other.y).abs() <= tolerance
            && (self.z - other.z).abs() <= tolerance
            && (self.w - other.w).abs() <= tolerance
    }
}

impl fmt::Display for Quaternion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "(x={}, y={}, z={}, w={})",
            self.x, self.y, self.z, self.w
        )
    }
}
