#pragma once
#include "panostitchkit/video_metadata.hpp"

namespace oq101_eis_fixture {

// 原版采样 oracle 与离线测试共用输入构造，不包含任何预期值计算。
inline panostitchkit::DjiVideoMetadata variation(
    const panostitchkit::DjiVideoMetadata& base, unsigned variant) {
    auto metadata = base;
    metadata.imu_frames.resize(1);
    constexpr std::uint32_t rates[] = {500, 1000, 2000, 3000};
    constexpr std::int32_t denominators[] = {1, 2150, 1000000, 50};
    metadata.imu_sampling_rate = rates[(variant / 8) % 4];
    auto& frame = metadata.imu_frames.front();
    frame.vsync_position = variant % 8;
    frame.exposure_time = {1, denominators[(variant / 8) % 4]};
    if (variant % 3 == 0) frame.multi_previous.reset();
    if (variant % 3 == 1 && frame.multi_previous) frame.multi_previous->imu_to_world.resize(1);
    frame.multi_next.emplace();
    frame.multi_next->imu_to_world = {{0.5, -0.5, 0.5, 0.5}};
    return metadata;
}

}  // namespace oq101_eis_fixture
