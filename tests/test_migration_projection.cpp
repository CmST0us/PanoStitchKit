// 迁移等价性：studio1211 配方的投影与旧的 panostitchkit::project* 逐位相同。
//
// 投影决定每个像素从哪一路取样。最低位的差异在单帧上看不出来，但在接缝
// 附近会让两路取到相邻的不同像素，长序列上表现为接缝抖动。因此这里比较
// double 的位型，不是数值接近程度。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "panostitchkit/projection.hpp"
#include "pano/recipes/studio1211/projection.hpp"

namespace {

int failures = 0;
int reported = 0;

bool sameBits(double a, double b) {
    std::uint64_t left = 0;
    std::uint64_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

void note(const char* what) {
    if (++reported <= 10) std::cerr << what << " mismatch\n";
    ++failures;
}

panostitchkit::FThetaCalibration legacyCalibration(
    const std::vector<double>& radial, const std::vector<double>& tangential) {
    panostitchkit::FThetaCalibration calibration;
    calibration.fx = 1190.25;
    calibration.fy = 1190.75;
    calibration.cx = 1920.5;
    calibration.cy = 1919.5;
    calibration.radial_count = radial.size();
    for (std::size_t index = 0; index < radial.size(); ++index) {
        calibration.radial[index] = radial[index];
    }
    calibration.tangential_count = tangential.size();
    for (std::size_t index = 0; index < tangential.size(); ++index) {
        calibration.tangential[index] = tangential[index];
    }
    return calibration;
}

pano::recipes::studio1211::FThetaCalibration migratedCalibration(
    const std::vector<double>& radial, const std::vector<double>& tangential) {
    pano::recipes::studio1211::FThetaCalibration calibration;
    calibration.focalLengthX = 1190.25;
    calibration.focalLengthY = 1190.75;
    calibration.principalPointX = 1920.5;
    calibration.principalPointY = 1919.5;
    calibration.radial = radial;
    calibration.tangential = tangential;
    return calibration;
}

void compareProjection(const std::vector<double>& radial,
                       const std::vector<double>& tangential, double x,
                       double y, double z, double scale) {
    const auto legacy = panostitchkit::projectFTheta(
        legacyCalibration(radial, tangential),
        panostitchkit::Vec3{x, y, z}, scale);
    const auto migrated = pano::recipes::studio1211::projectFTheta(
        migratedCalibration(radial, tangential), pano::Vector3{x, y, z}, scale);

    if (legacy.ok() != migrated.hasValue()) {
        note("projectFTheta success/failure");
        return;
    }
    if (!legacy.ok()) return;
    if (!sameBits(legacy.value().x, migrated.value().x) ||
        !sameBits(legacy.value().y, migrated.value().y)) {
        note("projectFTheta value");
    }
}

void compareBackProjection(double focal, double cx, double cy, double px,
                           double py) {
    panostitchkit::EquidistantRectifiedCamera legacyCamera;
    legacyCamera.focal = focal;
    legacyCamera.cx = cx;
    legacyCamera.cy = cy;
    const auto legacy = panostitchkit::backProjectEquidistant(
        legacyCamera, panostitchkit::Vec2{px, py});

    pano::recipes::studio1211::EquidistantRectifiedCamera migratedCamera;
    migratedCamera.focal = focal;
    migratedCamera.principalPointX = cx;
    migratedCamera.principalPointY = cy;
    const auto migrated = pano::recipes::studio1211::backProjectEquidistant(
        migratedCamera, pano::Vector2{px, py});

    if (legacy.ok() != migrated.hasValue()) {
        note("backProjectEquidistant success/failure");
        return;
    }
    if (!legacy.ok()) return;
    if (!sameBits(legacy.value().x, migrated.value().x) ||
        !sameBits(legacy.value().y, migrated.value().y) ||
        !sameBits(legacy.value().z, migrated.value().z)) {
        note("backProjectEquidistant value");
    }
}

void compareEquirectangular(std::uint32_t x, std::uint32_t y,
                            std::uint32_t width, std::uint32_t height) {
    const auto legacy =
        panostitchkit::equirectangularRay(x, y, width, height);
    const auto migrated =
        pano::recipes::studio1211::equirectangularRay(x, y, width, height);
    if (legacy.ok() != migrated.hasValue()) {
        note("equirectangularRay success/failure");
        return;
    }
    if (!legacy.ok()) return;
    if (!sameBits(legacy.value().x, migrated.value().x) ||
        !sameBits(legacy.value().y, migrated.value().y) ||
        !sameBits(legacy.value().z, migrated.value().z)) {
        note("equirectangularRay value");
    }
}

}  // namespace

int main() {
    // 系数个数从 0 到 10：参考实现只消费前五项，超出部分必须同样被忽略。
    std::mt19937 generator{0x50524fa1U};
    std::uniform_real_distribution<double> coefficient(-0.05, 0.05);
    std::vector<std::vector<double>> radialSets;
    for (std::size_t count = 0; count <= 10; ++count) {
        std::vector<double> radial(count);
        for (double& value : radial) value = coefficient(generator);
        radialSets.push_back(radial);
    }
    const std::vector<std::vector<double>> tangentialSets{
        {}, {1e-4}, {1e-4, -2e-4}};

    // 射线覆盖前半球、赤道附近与光轴。
    std::uniform_real_distribution<double> component(-1.0, 1.0);
    for (const auto& radial : radialSets) {
        for (const auto& tangential : tangentialSets) {
            for (double scale : {1.0, 2.0, 0.5}) {
                // 光轴：radialRay 退化分支。
                compareProjection(radial, tangential, 0.0, 0.0, 1.0, scale);
                // 指向后半球的光轴：两边都必须拒绝。
                compareProjection(radial, tangential, 0.0, 0.0, -1.0, scale);
                for (int sample = 0; sample < 200; ++sample) {
                    compareProjection(radial, tangential, component(generator),
                                      component(generator),
                                      std::abs(component(generator)) + 1e-6,
                                      scale);
                }
                // 极接近光轴，刚好跨过 1e-15 阈值两侧。
                compareProjection(radial, tangential, 1e-16, 0.0, 1.0, scale);
                compareProjection(radial, tangential, 1e-14, 0.0, 1.0, scale);
            }
        }
    }
    // 非法输入两边必须同样拒绝。
    compareProjection(radialSets[3], tangentialSets[2], 0.0, 0.0, 1.0, 0.0);
    compareProjection(radialSets[3], tangentialSets[2],
                      std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0);

    // 反投影：中心退化分支与整幅扫描。
    compareBackProjection(1190.25, 1920.5, 1919.5, 1920.5, 1919.5);
    compareBackProjection(1190.25, 1920.5, 1919.5, 1920.5 + 1e-10, 1919.5);
    for (int index = 0; index < 4000; ++index) {
        compareBackProjection(1190.25, 1920.5, 1919.5,
                              component(generator) * 2000.0 + 1920.5,
                              component(generator) * 2000.0 + 1919.5);
    }
    compareBackProjection(0.0, 0.0, 0.0, 1.0, 1.0);

    // 等距柱状：全尺寸的四角、中心与密集扫描，外加越界。
    const std::uint32_t sizes[][2] = {{3840, 1920}, {7680, 3840}, {2, 2}};
    for (const auto& size : sizes) {
        const std::uint32_t width = size[0];
        const std::uint32_t height = size[1];
        compareEquirectangular(0, 0, width, height);
        compareEquirectangular(width - 1, height - 1, width, height);
        compareEquirectangular(width / 2, height / 2, width, height);
        const std::uint32_t stepX = width > 64 ? width / 64 : 1;
        const std::uint32_t stepY = height > 64 ? height / 64 : 1;
        for (std::uint32_t y = 0; y < height; y += stepY) {
            for (std::uint32_t x = 0; x < width; x += stepX) {
                compareEquirectangular(x, y, width, height);
            }
        }
        compareEquirectangular(width, 0, width, height);
        compareEquirectangular(0, height, width, height);
    }
    compareEquirectangular(0, 0, 0, 0);

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 projection is bit-identical to the legacy "
                 "implementation\n";
    return 0;
}
