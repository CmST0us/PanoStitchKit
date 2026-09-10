#pragma once

// 坐标系与变换。
//
// 本 SDK 的约定：
//
//   世界 / rig：右手系，+X 向右，+Y 向上，+Z 向后。
//   相机光学：           +X 向右，+Y 向下，+Z 向前。
//   图像：原点在左上，像素中心为 n + 0.5。
//
// 注意 rig 与相机光学系在 Y、Z 上都反向——这是两套常见约定的交界处，
// 也是最容易在某一步忘记翻转的地方。因此变换带坐标系标签：把一个
// rig→相机的变换用在世界坐标上，应当编译不过，而不是产生一张歪掉的图。

#include <string>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano {

// 坐标系标签。只作类型区分，没有运行期表示。
struct WorldFrame;
// rig 的机体坐标系。
struct RigFrame;
// IMU 的传感器坐标系。
struct ImuFrame;
// 单路相机的光学坐标系。
struct CameraOpticalFrame;

// 把 From 系中的向量变换到 To 系。列向量的主动变换。
template <typename From, typename To>
class Transform {
public:
    constexpr Transform() noexcept = default;
    explicit Transform(Matrix3 rotation, Vector3 translation = {}) noexcept
        : rotation_(rotation), translation_(translation) {}
    explicit Transform(const Quaternion& rotation,
                       Vector3 translation = {}) noexcept
        : rotation_(rotation.toMatrix()), translation_(translation) {}

    static Transform identity() noexcept { return Transform{}; }

    const Matrix3& rotation() const noexcept { return rotation_; }
    const Vector3& translation() const noexcept { return translation_; }

    Vector3 apply(const Vector3& v) const noexcept {
        return rotation_.apply(v) + translation_;
    }
    // 只变换方向，不含平移。射线、光轴用它。
    Vector3 applyDirection(const Vector3& v) const noexcept {
        return rotation_.apply(v);
    }

    // 逆变换的类型是 Transform<To, From>：方向在类型里，不靠命名约定。
    Transform<To, From> inverse() const noexcept {
        const Matrix3 inverseRotation = rotation_.transposed();
        return Transform<To, From>{
            inverseRotation, inverseRotation.apply(translation_) * -1.0};
    }

    bool nearlyEquals(const Transform& other, double tolerance = 1e-12) const
        noexcept {
        return rotation_.nearlyEquals(other.rotation_, tolerance) &&
            translation_.nearlyEquals(other.translation_, tolerance);
    }

private:
    Matrix3 rotation_ = Matrix3::identity();
    Vector3 translation_;
};

// 复合：先施加 inner（A→B），再施加 outer（B→C），得到 A→C。
// 类型不匹配时不存在这个重载，因此接不上的两个变换连编译都通不过。
template <typename A, typename B, typename C>
Transform<A, C> operator*(const Transform<B, C>& outer,
                          const Transform<A, B>& inner) noexcept {
    return Transform<A, C>{
        outer.rotation().multiplied(inner.rotation()),
        outer.rotation().apply(inner.translation()) + outer.translation()};
}

// rig 系与相机光学系之间的固定翻转：+Y 向上 ↔ +Y 向下，+Z 向后 ↔ +Z 向前。
// 它是约定的一部分，不是某个机型的参数。
Transform<RigFrame, CameraOpticalFrame> rigToCameraOpticalConvention() noexcept;

// 图像采样约定：像素 (0,0) 的中心位于连续坐标 (0.5, 0.5)。
constexpr double kPixelCenterOffset = 0.5;

constexpr double pixelCenter(std::uint32_t index) noexcept {
    return static_cast<double>(index) + kPixelCenterOffset;
}

}  // namespace pano
