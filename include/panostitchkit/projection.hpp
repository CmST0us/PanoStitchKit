#pragma once

#include <array>
#include <cstddef>

#include "panostitchkit/math.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct FThetaCalibration {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::array<double, 10> radial{};
    std::size_t radial_count = 0;
    std::array<double, 2> tangential{};
    std::size_t tangential_count = 0;
};

// 相机射线 -> 原始鱼眼像素。多项式和切向项与
// DUALFISHEYEVIDEOEIS::CameraModel::project 一致；标定记录虽可容纳十项，
// 该实现只使用 k0...k4。
Result<Vec2> projectFTheta(const FThetaCalibration& calibration,
                          const Vec3& camera_ray,
                          double scale = 1.0);

struct EquidistantRectifiedCamera {
    double focal = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

// 校正后等距鱼眼像素 -> 单位相机射线，与 Studio CPU 全景/EIS 网格的反投影一致。
Result<Vec3> backProjectEquidistant(const EquidistantRectifiedCamera& camera,
                                    const Vec2& pixel);

// 等距柱状像素中心 -> 单位射线。经度范围为 [-pi, pi)，纬度从顶部 -pi/2
// 增加到底部 +pi/2，与 Studio 全景网格方向一致。
Result<Vec3> equirectangularRay(std::size_t x,
                               std::size_t y,
                               std::size_t width,
                               std::size_t height);

}  // namespace panostitchkit
