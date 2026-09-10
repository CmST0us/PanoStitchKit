#pragma once

// 传感器温度的时间轴。
//
// 温度记录**自己不带时间戳**——时间轴来自曝光记录，两者按序号配对。
// 这是参考实现的做法，不是简化：温度消息里确实没有时间字段。
//
// 因此数量必须严格相等。少一条就说明配对关系已经错位，而错位的温度会让
// 温度补偿把镜头参数往错误的方向修——比没有温度更糟。所以数量不符时整条
// 时间轴作废，而不是截断到较短的那个。

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "pano/cameras/dji/metadata_frames.hpp"
#include "pano/core/result.hpp"

namespace pano::cameras::dji {

class TemperatureTimeline {
public:
    // 只取指定轨道的记录。双 djmd 轨的素材里两条轨道各有自己的时间轴。
    static Result<TemperatureTimeline> build(
        std::span<const ExposureFrame> exposures,
        std::span<const SensorTemperatureFrame> temperatures,
        std::size_t metadataTrack);

    bool valid() const noexcept { return valid_; }

    // 越界返回 -1：调用方据此判断"这一帧没有温度"。
    float atIndex(std::int64_t index) const noexcept;
    // 时间以毫秒计，相对第一条曝光记录。恰好落在两条记录中点时取**后**
    // 一条，与参考实现一致。
    float atTimeMilliseconds(std::int64_t time) const noexcept;

private:
    bool valid_ = false;
    std::vector<std::int64_t> offsets_;
    std::vector<float> values_;
};

}  // namespace pano::cameras::dji
