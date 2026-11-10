// SPDX-License-Identifier: LicenseRef-Proprietary

//! 坐标系与变换。
//!
//! 本 SDK 的约定：
//!
//! - 世界 / rig：右手系，+X 向右，+Y 向上，+Z 向后。
//! - 相机光学：+X 向右，+Y 向下，+Z 向前。
//! - 图像：原点在左上，像素中心为 n + 0.5。
//!
//! 注意 rig 与相机光学系在 Y、Z 上都反向——这是两套常见约定的交界处，也是最容易在
//! 某一步忘记翻转的地方。因此变换带坐标系标签：把一个 rig→相机的变换用在世界坐标上，
//! 应当编译不过，而不是产生一张歪掉的图。

use core::fmt;
use core::marker::PhantomData;
use core::ops::Mul;

use pano_core::math::{Matrix3, Quaternion, Vector3};

/// 世界坐标系标签。只作类型区分，没有运行期表示。
pub enum WorldFrame {}
/// rig 的机体坐标系标签。
pub enum RigFrame {}
/// IMU 的传感器坐标系标签。
pub enum ImuFrame {}
/// 单路相机的光学坐标系标签。
pub enum CameraOpticalFrame {}

/// 把 `From` 系中的向量变换到 `To` 系。列向量的主动变换。
pub struct Transform<From, To> {
    rotation: Matrix3,
    translation: Vector3,
    frames: PhantomData<fn(From) -> To>,
}

impl<From, To> Clone for Transform<From, To> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<From, To> Copy for Transform<From, To> {}

impl<From, To> PartialEq for Transform<From, To> {
    fn eq(&self, other: &Self) -> bool {
        self.rotation == other.rotation && self.translation == other.translation
    }
}

impl<From, To> fmt::Debug for Transform<From, To> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transform")
            .field("rotation", &self.rotation)
            .field("translation", &self.translation)
            .finish()
    }
}

impl<From, To> Default for Transform<From, To> {
    fn default() -> Self {
        Self::identity()
    }
}

impl<From, To> Transform<From, To> {
    /// 以旋转矩阵与平移构造。
    #[must_use]
    pub const fn new(rotation: Matrix3, translation: Vector3) -> Self {
        Self {
            rotation,
            translation,
            frames: PhantomData,
        }
    }

    /// 以四元数与平移构造。
    #[must_use]
    pub fn from_quaternion(rotation: Quaternion, translation: Vector3) -> Self {
        Self::new(rotation.to_matrix(), translation)
    }

    /// 恒等变换。
    #[must_use]
    pub const fn identity() -> Self {
        Self::new(Matrix3::IDENTITY, Vector3::new(0.0, 0.0, 0.0))
    }

    /// 旋转部分。
    #[must_use]
    pub fn rotation(&self) -> &Matrix3 {
        &self.rotation
    }

    /// 平移部分。
    #[must_use]
    pub fn translation(&self) -> &Vector3 {
        &self.translation
    }

    /// 变换一个点。
    #[must_use]
    pub fn apply(&self, v: Vector3) -> Vector3 {
        self.rotation.apply(v) + self.translation
    }

    /// 只变换方向，不含平移。射线、光轴用它。
    #[must_use]
    pub fn apply_direction(&self, v: Vector3) -> Vector3 {
        self.rotation.apply(v)
    }

    /// 逆变换。它的类型是 `Transform<To, From>`：方向在类型里，不靠命名约定。
    #[must_use]
    pub fn inverse(&self) -> Transform<To, From> {
        let inverse_rotation = self.rotation.transposed();
        Transform::new(
            inverse_rotation,
            inverse_rotation.apply(self.translation) * -1.0,
        )
    }

    /// 旋转与平移的各元素差都不超过 `tolerance`。
    #[must_use]
    pub fn nearly_equals(&self, other: &Self, tolerance: f64) -> bool {
        self.rotation.nearly_equals(&other.rotation, tolerance)
            && self.translation.nearly_equals(other.translation, tolerance)
    }
}

/// 复合：先施加 inner（A→B），再施加 outer（B→C），得到 A→C。类型不匹配时不存在这个
/// 实现，因此接不上的两个变换连编译都通不过。
impl<A, B, C> Mul<Transform<A, B>> for Transform<B, C> {
    type Output = Transform<A, C>;

    #[expect(
        clippy::suspicious_arithmetic_impl,
        reason = "复合变换的平移项本来就是加法"
    )]
    fn mul(self, inner: Transform<A, B>) -> Transform<A, C> {
        Transform::new(
            self.rotation.multiplied(&inner.rotation),
            self.rotation.apply(inner.translation) + self.translation,
        )
    }
}

/// rig 系与相机光学系之间的固定翻转：+Y 向上 ↔ +Y 向下，+Z 向后 ↔ +Z 向前。
///
/// 它是约定的一部分，不是某个机型的参数。Y 与 Z 取反，X 不变；行列式为 +1，仍是右手系
/// 到右手系。
#[must_use]
pub const fn rig_to_camera_optical_convention() -> Transform<RigFrame, CameraOpticalFrame> {
    Transform::new(
        Matrix3 {
            rows: [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        },
        Vector3::new(0.0, 0.0, 0.0),
    )
}

/// 图像采样约定：像素 (0,0) 的中心位于连续坐标 (0.5, 0.5)。
pub const PIXEL_CENTER_OFFSET: f64 = 0.5;

/// 第 `index` 个像素中心的连续坐标。
#[must_use]
pub fn pixel_center(index: u32) -> f64 {
    f64::from(index) + PIXEL_CENTER_OFFSET
}
