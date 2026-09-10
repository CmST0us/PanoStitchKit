#pragma once

#include <cmath>
#include <cstdint>

#include "panostitchkit/eis_rotation.hpp"

// 同一组确定性输入供只读原版探针与不加载原版的离线回归共用。
// 输入构造不调用待测矩阵实现，避免期望值与实现同源。
namespace eis_rotation_fixture {

struct Input {
    panostitchkit::DjiEisRotation3d first;
    panostitchkit::DjiEisRotation3d second;
    panostitchkit::Quaternion quaternion;
    panostitchkit::DjiEisFineTuningParameters parameters;
};

// 精确单位长度，重复样本通过原版 SLERP 后仍保持原值，可独立验证
// 完整原生 E getter 的采样后阶段，而不引入尚未验收的本地采样器。
inline panostitchkit::Quaternion sampledAttitude(std::uint32_t index) {
    if (index == 0U) return {};
    return {(index & 1U) ? -0.5 : 0.5, (index & 2U) ? -0.5 : 0.5,
            (index & 4U) ? -0.5 : 0.5, (index & 8U) ? -0.5 : 0.5};
}

inline Input make(std::uint32_t index) {
    Input input;
    if (index == 0U) return input;
    std::uint32_t state = index;
    const auto number = [&]() {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        return static_cast<double>(static_cast<int>(state >> 16U) - 32768) /
               65536.0;
    };
    const auto matrix = [&]() {
        panostitchkit::DjiEisRotation3d result;
        for (double& value : result.values) value = number();
        for (int i = 0; i < 3; ++i) result.values[i * 3 + i] += 2.0;
        return result;
    };
    const auto quaternion = [&]() {
        panostitchkit::Quaternion q{number(), number(), number(), 1.0};
        // 同时覆盖单位和非单位输入；原函数不会预先归一化。
        if ((index & 1U) != 0U) {
            const double length = std::sqrt(
                q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            q.x /= length; q.y /= length; q.z /= length; q.w /= length;
        }
        return q;
    };
    input.first = matrix();
    input.second = matrix();
    input.quaternion = quaternion();
    input.parameters.rotation_0090 = matrix();
    input.parameters.rotation_0120 = matrix();
    input.parameters.rotation_0760 = matrix();
    input.parameters.rotation_07a8 = matrix();
    input.parameters.quaternion_0810 = quaternion();
    input.parameters.quaternion_0850 = quaternion();
    // genQuaternion 的 1e-9 分支两侧、负零、轴退化/等长、非单位输入。
    if (index == 1U) input.quaternion = {0.0, 0.0, 0.25e-9, 1.0};
    if (index == 2U) input.quaternion = {0.0, 0.0, 1.0e-9, 1.0};
    if (index == 3U) input.quaternion = {-0.0, 0.0, -0.0, 1.0};
    if (index == 4U) input.quaternion = {0.5, 0.5, 0.5, 0.5};
    if (index == 5U) input.quaternion = {0.0, 0.0, 0.0, 0.0};
    if (index == 6U) input.quaternion = {1.0, 2.0, 3.0, 4.0};
    return input;
}

inline std::vector<panostitchkit::Quaternion> anchors(std::uint32_t index) {
    std::vector<panostitchkit::Quaternion> result;
    for (std::uint32_t i = 0; i < index % 8U; ++i) {
        result.push_back(sampledAttitude(i + 1U));
    }
    result.push_back(make(index).quaternion);
    return result;
}

}  // namespace eis_rotation_fixture
