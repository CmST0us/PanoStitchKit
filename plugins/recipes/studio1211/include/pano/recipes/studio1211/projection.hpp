#pragma once

// studio1211 配方的投影与反投影。
//
// 三个函数分别对应三个坐标空间之间的转换：
//
//   相机射线  → 原始鱼眼像素      projectFTheta
//   校正鱼眼像素 → 单位相机射线    backProjectEquidistant
//   等距柱状像素 → 单位射线        equirectangularRay
//
// 像素坐标使用像素中心约定（见 contracts/geometry.hpp）：像素 (0,0) 的中心
// 位于 (0.5, 0.5)。差半个像素在 7680 宽的全景上就是接缝对不齐。

#include <cstdint>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

// f-theta 多项式标定。
struct FThetaCalibration {
    double focalLengthX = 0.0;
    double focalLengthY = 0.0;
    double principalPointX = 0.0;
    double principalPointY = 0.0;
    // 径向系数。标定记录可容纳十项，但本投影**只使用前五项**——
    // 这是参考实现的行为，不是可以顺手放宽的限制：多算一项会改变几何。
    std::vector<double> radial;
    std::vector<double> tangential;
};

// 相机射线 → 原始鱼眼像素。scale 用于在降采样的图像上投影。
Result<Vector2> projectFTheta(const FThetaCalibration& calibration,
                              const Vector3& cameraRay, double scale = 1.0);

struct EquidistantRectifiedCamera {
    double focal = 0.0;
    double principalPointX = 0.0;
    double principalPointY = 0.0;
};

// 校正后的等距鱼眼像素 → 单位相机射线。
Result<Vector3> backProjectEquidistant(
    const EquidistantRectifiedCamera& camera, const Vector2& pixel);

// 等距柱状像素中心 → 单位射线。
// 经度范围 [-pi, pi)；纬度自顶部 -pi/2 增加到底部 +pi/2。
Result<Vector3> equirectangularRay(std::uint32_t x, std::uint32_t y,
                                   std::uint32_t width, std::uint32_t height);

}  // namespace pano::recipes::studio1211
