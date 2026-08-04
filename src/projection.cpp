#include "panostitchkit/projection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace panostitchkit {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

bool finite(double value) {
    return std::isfinite(value);
}

}  // namespace

Result<Vec2> projectFTheta(const FThetaCalibration& calibration,
                          const Vec3& camera_ray,
                          double scale) {
    if (!(calibration.fx > 0.0) || !(calibration.fy > 0.0) ||
        !(scale > 0.0) || !finite(calibration.fx) ||
        !finite(calibration.fy) || !finite(scale)) {
        return Status::error(ErrorCode::invalid_argument,
                             "f-theta focal lengths and scale must be finite and positive");
    }
    if (!finite(camera_ray.x) || !finite(camera_ray.y) ||
        !finite(camera_ray.z)) {
        return Status::error(ErrorCode::invalid_argument,
                             "camera ray contains a non-finite component");
    }
    if (calibration.radial_count > calibration.radial.size() ||
        calibration.tangential_count > calibration.tangential.size()) {
        return Status::error(ErrorCode::invalid_argument,
                             "distortion coefficient count exceeds calibration capacity");
    }

    const double radial_ray = std::hypot(camera_ray.x, camera_ray.y);
    if (!(radial_ray > 1.0e-15)) {
        if (camera_ray.z <= 0.0) {
            return Status::error(ErrorCode::invalid_argument,
                                 "the optical-axis ray must point into the front hemisphere");
        }
        return Vec2{calibration.cx / scale, calibration.cy / scale};
    }

    const double theta = std::atan2(radial_ray, camera_ray.z);
    const double theta2 = theta * theta;
    double theta_power = theta * theta2;  // theta 的三次方
    double rho = theta;
    const std::size_t count = std::min<std::size_t>(calibration.radial_count, 5);
    for (std::size_t index = 0; index < count; ++index) {
        rho += calibration.radial[index] * theta_power;
        theta_power *= theta2;
    }

    const double mx = rho * camera_ray.x / radial_ray;
    const double my = rho * camera_ray.y / radial_ray;
    const double rho2 = rho * rho;
    const double p0 = calibration.tangential_count > 0
                          ? calibration.tangential[0]
                          : 0.0;
    const double p1 = calibration.tangential_count > 1
                          ? calibration.tangential[1]
                          : 0.0;
    const double xd = mx + 2.0 * p0 * mx * my +
                      p1 * (rho2 + 2.0 * mx * mx);
    const double yd = my + p0 * (rho2 + 2.0 * my * my) +
                      2.0 * p1 * mx * my;

    return Vec2{(calibration.fx * xd + calibration.cx) / scale,
                (calibration.fy * yd + calibration.cy) / scale};
}

Result<Vec3> backProjectEquidistant(const EquidistantRectifiedCamera& camera,
                                    const Vec2& pixel) {
    if (!(camera.focal > 0.0) || !finite(camera.focal) ||
        !finite(pixel.x) || !finite(pixel.y)) {
        return Status::error(ErrorCode::invalid_argument,
                             "rectified focal length must be positive and inputs finite");
    }

    const double dx = pixel.x - camera.cx;
    const double dy = pixel.y - camera.cy;
    const double radius = std::hypot(dx, dy);
    if (!(radius > 1.0e-9)) {
        return Vec3{0.0, 0.0, 1.0};
    }

    const double theta = radius / camera.focal;
    const double sine = std::sin(theta);
    return Vec3{sine * dx / radius,
                sine * dy / radius,
                std::cos(theta)};
}

Result<Vec3> equirectangularRay(std::size_t x,
                               std::size_t y,
                               std::size_t width,
                               std::size_t height) {
    if (width == 0 || height == 0 || x >= width || y >= height) {
        return Status::error(ErrorCode::invalid_argument,
                             "equirectangular coordinate is outside the image");
    }

    const double longitude =
        (static_cast<double>(x) + 0.5) / static_cast<double>(width) *
            (2.0 * kPi) -
        kPi;
    const double latitude =
        -kPi * 0.5 +
        (static_cast<double>(y) + 0.5) / static_cast<double>(height) * kPi;
    const double latitude_cosine = std::cos(latitude);
    return Vec3{latitude_cosine * std::sin(longitude),
                std::sin(latitude),
                latitude_cosine * std::cos(longitude)};
}

}  // namespace panostitchkit
