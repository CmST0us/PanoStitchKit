#pragma once

// djmd 里内置的出厂标定（PanoDewarpParams）。
//
// 这是每台设备**自己的**镜头参数，写在流里随片段走。它决定去畸变与两路
// 的相对姿态；读错一项，成片上是接缝处对不齐或整幅畸变。
//
// 两处兼容性不是可以简化掉的历史包袱，而是真实素材的现状：
//
//   - 径向系数分两段：k1..k4 在字段 5..8，k5..k9 在 15..19。中间项可以
//     缺省为零，但计数必须覆盖**最后一个实际出现的**项——按"连续非零"
//     截断会丢掉高阶项。
//   - 相机外参有新旧两种写法：旧的 packed wxyz 数组（字段 21）与新的
//     嵌套 message（字段 28）。新的优先。两者的分量顺序都是 wxyz，
//     而本 SDK 对外统一 xyzw。

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano::cameras::dji {

struct FactoryLensCalibration {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    // 统一球面模型的镜面偏移。只有 f-theta 多项式模型用得上。
    double xi = 0.0;
    std::array<double, 10> radial{};
    std::uint8_t radialCount = 0;
    std::array<double, 2> tangential{};
    std::uint8_t tangentialCount = 0;

    std::uint16_t imageWidth = 0;
    std::uint16_t imageHeight = 0;

    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;

    Quaternion cameraExtrinsic;
    Quaternion cameraImuExtrinsic;

    // 遮挡轮廓的采样点（旧代码按结构体偏移叫 coefficients_168 / _1d8）。
    std::array<double, 14> occlusionX{};
    std::array<double, 14> occlusionY{};

    bool cameraImuCalibrationEnabled = false;
    bool temperatureCompensationEnabled = false;
    double temperatureCompensationK = 0.0;
    // 标定时的机身温度，摄氏度。超出 int16 时保持 0 而不是截断——
    // 一个被截断的温度比没有温度更糟，它看起来是有效值。
    std::int16_t calibrationTemperature = 0;
};

struct PanoramaCalibration {
    FactoryLensCalibration master;
    FactoryLensCalibration slave;
    // 镜头模型编号，从 master 的字段 24 读出。
    float lensModel = 0.0F;
};

// 解一路的 DewarpParams。
Result<FactoryLensCalibration> parseDewarpParams(
    std::span<const std::uint8_t> data);

// 从 ProductMeta 里取出 native_refine 的两路标定。
//
// 返回 nullopt 表示这份流里没有标定，那是合法的——不是每个机型、每个
// 片段都带内置标定。只有结构存在但内容不合法时才返回错误。
//
// PanoDewarpParams 有 24 组标定（镜头保护罩、水下等），本项目只用
// native_refine 这一组；其余组在这个数据结构里无法表达，见
// docs/validation/djmd-metadata-reference.md。
Result<std::optional<PanoramaCalibration>> parsePanoramaCalibration(
    std::span<const std::uint8_t> productMeta, std::string_view schema);

}  // namespace pano::cameras::dji
