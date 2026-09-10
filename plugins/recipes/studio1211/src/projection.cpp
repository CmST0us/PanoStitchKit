#include "pano/recipes/studio1211/projection.hpp"

#include <algorithm>
#include <cmath>

namespace pano::recipes::studio1211 {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

// 参考实现只消费前五项径向系数，尽管标定记录能装十项。
constexpr std::size_t kUsedRadialCoefficients = 5;

bool finite(double value) noexcept { return std::isfinite(value); }

Error invalidArgument(const char* what) {
    return makeError(domain::contracts, ErrorCode::invalidArgument, what);
}

}  // namespace

Result<Vector2> projectFTheta(const FThetaCalibration& calibration,
                              const Vector3& cameraRay, double scale) {
    if (!(calibration.focalLengthX > 0.0) ||
        !(calibration.focalLengthY > 0.0) || !(scale > 0.0) ||
        !finite(calibration.focalLengthX) ||
        !finite(calibration.focalLengthY) || !finite(scale)) {
        return invalidArgument("f-theta 焦距与缩放必须为有限正数");
    }
    if (!finite(cameraRay.x) || !finite(cameraRay.y) || !finite(cameraRay.z)) {
        return invalidArgument("相机射线含非有限分量");
    }

    const double radialRay = std::hypot(cameraRay.x, cameraRay.y);
    if (!(radialRay > 1.0e-15)) {
        // 射线与光轴重合：投影落在主点。此时必须指向前半球，
        // 否则"正后方"会被当成"正前方"投到同一个像素上。
        if (cameraRay.z <= 0.0) {
            return invalidArgument("光轴方向的射线必须指向前半球");
        }
        return Vector2{calibration.principalPointX / scale,
                       calibration.principalPointY / scale};
    }

    const double theta = std::atan2(radialRay, cameraRay.z);
    const double thetaSquared = theta * theta;
    double thetaPower = theta * thetaSquared;  // theta 的三次方
    double rho = theta;
    const std::size_t count =
        std::min(calibration.radial.size(), kUsedRadialCoefficients);
    for (std::size_t index = 0; index < count; ++index) {
        rho += calibration.radial[index] * thetaPower;
        thetaPower *= thetaSquared;
    }

    const double mx = rho * cameraRay.x / radialRay;
    const double my = rho * cameraRay.y / radialRay;
    const double rhoSquared = rho * rho;
    const double p0 =
        calibration.tangential.size() > 0 ? calibration.tangential[0] : 0.0;
    const double p1 =
        calibration.tangential.size() > 1 ? calibration.tangential[1] : 0.0;
    const double xd = mx + 2.0 * p0 * mx * my + p1 * (rhoSquared + 2.0 * mx * mx);
    const double yd = my + p0 * (rhoSquared + 2.0 * my * my) + 2.0 * p1 * mx * my;

    return Vector2{(calibration.focalLengthX * xd +
                    calibration.principalPointX) / scale,
                   (calibration.focalLengthY * yd +
                    calibration.principalPointY) / scale};
}

Result<Vector3> backProjectEquidistant(
    const EquidistantRectifiedCamera& camera, const Vector2& pixel) {
    if (!(camera.focal > 0.0) || !finite(camera.focal) || !finite(pixel.x) ||
        !finite(pixel.y)) {
        return invalidArgument("校正焦距必须为正，且输入必须有限");
    }

    const double dx = pixel.x - camera.principalPointX;
    const double dy = pixel.y - camera.principalPointY;
    const double radius = std::hypot(dx, dy);
    if (!(radius > 1.0e-9)) return Vector3{0.0, 0.0, 1.0};

    const double theta = radius / camera.focal;
    const double sine = std::sin(theta);
    return Vector3{sine * dx / radius, sine * dy / radius, std::cos(theta)};
}

Result<Vector3> equirectangularRay(std::uint32_t x, std::uint32_t y,
                                   std::uint32_t width, std::uint32_t height) {
    if (width == 0 || height == 0 || x >= width || y >= height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "等距柱状坐标超出图像范围")
            .with("x", std::to_string(x))
            .with("y", std::to_string(y))
            .with("size", std::to_string(width) + "x" + std::to_string(height));
    }

    // 像素中心约定：+0.5。
    const double longitude =
        (static_cast<double>(x) + 0.5) / static_cast<double>(width) *
            (2.0 * kPi) - kPi;
    const double latitude =
        -kPi * 0.5 +
        (static_cast<double>(y) + 0.5) / static_cast<double>(height) * kPi;
    const double latitudeCosine = std::cos(latitude);
    return Vector3{latitudeCosine * std::sin(longitude), std::sin(latitude),
                   latitudeCosine * std::cos(longitude)};
}

}  // namespace pano::recipes::studio1211
