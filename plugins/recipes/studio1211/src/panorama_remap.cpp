#include "pano/recipes/studio1211/panorama_remap.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "pano/recipes/studio1211/multiband_weights.hpp"
#include "pano/recipes/studio1211/projection.hpp"
#include "pano/recipes/studio1211/quaternion_slerp.hpp"

namespace pano::recipes::studio1211 {
namespace {

constexpr double kDegreesToRadians =
    3.14159265358979323846264338327950288 / 180.0;

bool finiteQuaternion(const Quaternion& value) noexcept {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z) && std::isfinite(value.w);
}

// 工厂标定 → 投影用的 f-theta 参数。
//
// `radialCount` / `tangentialCount` 决定取多少项：标定记录能装十项，但投影只用
// 前 `count` 项。全部拿去用会改变几何——多出来的项在记录里是零填充，而零系数与
// "这一项不存在"在多项式里不是一回事（次数不同）。
FThetaCalibration toFTheta(const LensCalibration& camera) {
    FThetaCalibration output;
    output.focalLengthX = camera.fx;
    output.focalLengthY = camera.fy;
    output.principalPointX = camera.cx;
    output.principalPointY = camera.cy;
    output.radial.assign(camera.radial.begin(),
                         camera.radial.begin() + std::min<std::size_t>(
                                                     camera.radialCount,
                                                     camera.radial.size()));
    output.tangential.assign(
        camera.tangential.begin(),
        camera.tangential.begin() +
            std::min<std::size_t>(camera.tangentialCount, camera.tangential.size()));
    return output;
}

}  // namespace

Matrix3 djiExtrinsicRotation(double pitchDegrees, double yawDegrees,
                            double rollDegrees) noexcept {
    const double pitch = pitchDegrees * kDegreesToRadians;
    const double yaw = yawDegrees * kDegreesToRadians;
    const double roll = rollDegrees * kDegreesToRadians;
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double cr = std::cos(roll);
    const double sr = std::sin(roll);

    Matrix3 output;
    output.rows[0][0] = cy * cr;
    output.rows[0][1] = sy * sp - cy * sr * cp;
    output.rows[0][2] = cy * sr * sp + sy * cp;
    output.rows[1][0] = sr;
    output.rows[1][1] = cr * cp;
    output.rows[1][2] = -cr * sp;
    output.rows[2][0] = -sy * cr;
    output.rows[2][1] = sy * sr * cp + cy * sp;
    output.rows[2][2] = -sy * sr * sp + cy * cp;
    return output;
}

Result<Vector2> remapCameraCoordinate(
    const LensCalibration& camera, const Matrix3& panoramaToRaw,
    const Vector3& panoramaRay, std::size_t sourceWidth, std::size_t sourceHeight) {
    const Vector3 rawRay = panoramaToRaw.apply(panoramaRay);
    auto coordinate = projectFTheta(toFTheta(camera), rawRay);
    if (!coordinate) return std::move(coordinate).error();

    // 标定尺寸为 0 或 1 时退回源图尺寸：那表示这份标定没有记录自己的分辨率，
    // 按源图算等于"标定就是在这个分辨率上做的"。
    const double calibrationWidth = camera.imageWidth > 1
                                        ? static_cast<double>(camera.imageWidth - 1)
                                        : static_cast<double>(sourceWidth - 1);
    const double calibrationHeight =
        camera.imageHeight > 1 ? static_cast<double>(camera.imageHeight - 1)
                               : static_cast<double>(sourceHeight - 1);
    const double widthScale =
        sourceWidth > 1 ? static_cast<double>(sourceWidth - 1) / calibrationWidth : 1.0;
    const double heightScale =
        sourceHeight > 1 ? static_cast<double>(sourceHeight - 1) / calibrationHeight
                         : 1.0;
    const Vector2 scaled{coordinate.value().x * widthScale,
                         coordinate.value().y * heightScale};
    if (!std::isfinite(scaled.x) || !std::isfinite(scaled.y) || scaled.x < 0.0 ||
        scaled.y < 0.0 || scaled.x > static_cast<double>(sourceWidth - 1) ||
        scaled.y > static_cast<double>(sourceHeight - 1)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "投影出的鱼眼坐标落在源图之外");
    }
    return scaled;
}

Result<PanoramaRemap> buildPanoramaRemap(
    const DualLensCalibration& calibration, std::size_t masterWidth,
    std::size_t masterHeight, std::size_t slaveWidth, std::size_t slaveHeight,
    const RemapOptions& options, const ViewHoldOptions& viewHold) {
    if (masterWidth < 2U || masterHeight < 2U || slaveWidth < 2U ||
        slaveHeight < 2U || options.outputWidth == 0U || options.outputHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "源图与输出全景的尺寸必须非空");
    }
    if (!(options.masterOverlapBegin >= 0.0) || !(options.masterOverlapEnd <= 1.0) ||
        !(options.masterOverlapBegin < options.masterOverlapEnd)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "重叠区必须满足 0 <= begin < end <= 1");
    }
    if (!(calibration.master.fx > 0.0) || !(calibration.master.fy > 0.0) ||
        !(calibration.slave.fx > 0.0) || !(calibration.slave.fy > 0.0)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "两颗相机的标定都需要正的焦距");
    }
    if (options.outputWidth >
            std::numeric_limits<std::size_t>::max() / options.outputHeight ||
        options.outputHeight >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "全景 remap 的尺寸溢出");
    }
    if (viewHold.enabled) {
        if (viewHold.currentImuToWorld.empty() ||
            !finiteQuaternion(viewHold.referenceImuToWorld) ||
            !finiteQuaternion(viewHold.panoramaToImu)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "ViewHold 需要有效的参考/当前姿态与 panoramaToImu");
        }
        for (const Quaternion& sample : viewHold.currentImuToWorld) {
            if (!finiteQuaternion(sample)) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "ViewHold 的姿态流含无效四元数");
            }
        }
    }

    PanoramaRemap output;
    output.outputWidth = options.outputWidth;
    output.outputHeight = options.outputHeight;
    output.masterWidth = masterWidth;
    output.masterHeight = masterHeight;
    output.slaveWidth = slaveWidth;
    output.slaveHeight = slaveHeight;
    output.points.resize(options.outputWidth * options.outputHeight);
    // 初值是"整列都没有有效像素"时的答案：slave 的边界在末行，master 在首行。
    output.slaveLastValidRow.assign(
        options.outputWidth, static_cast<std::int32_t>(options.outputHeight - 1U));
    output.masterFirstValidRow.assign(options.outputWidth, 0);

    const Matrix3 masterPanoramaToRaw = djiExtrinsicRotation(
        calibration.master.pitch, calibration.master.yaw, calibration.master.roll);
    const Matrix3 slavePanoramaToRaw = djiExtrinsicRotation(
        calibration.slave.pitch, calibration.slave.yaw, calibration.slave.roll);
    const Quaternion referencePanoramaToWorld =
        viewHold.enabled
            ? normalizedForDjiViewHold(
                  viewHold.referenceImuToWorld.multiplied(viewHold.panoramaToImu))
            : Quaternion{};

    for (std::size_t y = 0; y < options.outputHeight; ++y) {
        const double vertical = (static_cast<double>(y) + 0.5) /
                                static_cast<double>(options.outputHeight);
        Quaternion outputToCurrent;
        if (viewHold.enabled) {
            const Quaternion currentImuToWorld =
                viewHoldAttitudeForRow(viewHold, y, options.outputHeight);
            const Quaternion currentPanoramaToWorld = normalizedForDjiViewHold(
                currentImuToWorld.multiplied(viewHold.panoramaToImu));
            outputToCurrent = normalizedForDjiViewHold(
                inverseForDjiViewHold(currentPanoramaToWorld)
                    .multiplied(referencePanoramaToWorld));
        }

        for (std::size_t x = 0; x < options.outputWidth; ++x) {
            RemapPoint& point = output.points[y * options.outputWidth + x];
            auto rayResult = equirectangularRay(
                static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y),
                static_cast<std::uint32_t>(options.outputWidth),
                static_cast<std::uint32_t>(options.outputHeight));
            if (!rayResult) return std::move(rayResult).error();
            Vector3 ray = rayResult.value();
            if (viewHold.enabled) ray = outputToCurrent.rotate(ray);

            if (vertical >= options.masterOverlapBegin) {
                auto coordinate = remapCameraCoordinate(
                    calibration.master, masterPanoramaToRaw, ray, masterWidth,
                    masterHeight);
                if (coordinate) {
                    point.masterX = static_cast<float>(coordinate.value().x);
                    point.masterY = static_cast<float>(coordinate.value().y);
                    point.valid |= kMasterValid;
                }
            }
            if (vertical <= options.masterOverlapEnd) {
                auto coordinate = remapCameraCoordinate(
                    calibration.slave, slavePanoramaToRaw, ray, slaveWidth,
                    slaveHeight);
                if (coordinate) {
                    point.slaveX = static_cast<float>(coordinate.value().x);
                    point.slaveY = static_cast<float>(coordinate.value().y);
                    point.valid |= kSlaveValid;
                }
            }

            // 第一轮只处理"只有 master"的像素。两眼都有效的要等整列扫完。
            point.masterWeight = ((point.valid & kMasterValid) != 0 &&
                                  (point.valid & kSlaveValid) == 0)
                                     ? 1.0F
                                     : 0.0F;
        }
    }

    // 逐列的有效行边界。**两个方向相反**，对应 initSelfiStickMaskInfoShader：
    // slave 是上方的 seam，从底向顶搜；master 是下方的，从顶向底搜。
    for (std::size_t x = 0; x < options.outputWidth; ++x) {
        for (std::size_t y = options.outputHeight; y-- > 0;) {
            if ((output.points[y * options.outputWidth + x].valid & kSlaveValid) != 0) {
                output.slaveLastValidRow[x] = static_cast<std::int32_t>(y);
                break;
            }
        }
        for (std::size_t y = 0; y < options.outputHeight; ++y) {
            if ((output.points[y * options.outputWidth + x].valid & kMasterValid) != 0) {
                output.masterFirstValidRow[x] = static_cast<std::int32_t>(y);
                break;
            }
        }
        // 第二轮：两眼都有效的像素按整列的边界取线性权重。
        for (std::size_t y = 0; y < options.outputHeight; ++y) {
            RemapPoint& point = output.points[y * options.outputWidth + x];
            if (point.valid == (kMasterValid | kSlaveValid)) {
                point.masterWeight = novelLinearMasterWeight(
                    output.slaveLastValidRow[x], output.masterFirstValidRow[x],
                    options.outputHeight, y);
            }
        }
    }
    return output;
}

}  // namespace pano::recipes::studio1211
