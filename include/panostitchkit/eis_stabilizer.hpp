#pragma once

#include <cstddef>

#include "panostitchkit/eis_frame_matrices.hpp"
#include "panostitchkit/eis_rotation.hpp"

namespace panostitchkit {

struct DjiVideoMetadata;
struct VideoImuFrame;

// OQ101 / VideoResource=0 / VideoMode=0 / calculationMode=0 的全局 E
// 姿态采样。使用固定 1920 行域中心 959，保留前缀、float 舍入及 SLERP。
// 与 rolling sampler 不同，该路径不拼接 next 姿态组。
Result<Quaternion> sampleDjiOq101EisAttitude(
    const DjiVideoMetadata& metadata, const VideoImuFrame& frame);

// 全部由本库源码执行的 OQ101 普通全景 D/E/Studio view 链。
// 无 DJI 应用、bundle、framework、metallib 或模型依赖。
// 当前对应 direction_lock=false；显式有状态方向锁定另行验收。
// metadata 必须保持有效且不被修改；调用方串行调用，帧从 0 严格递增。
class DjiOq101EisStabilizer {
public:
    Status initialize(const DjiVideoMetadata& metadata);
    Result<DjiEisRuntimeFrameMatrices> matrices(
        const DjiVideoMetadata& metadata, std::size_t frame_index);
    void reset() noexcept;
    bool ready() const noexcept { return metadata_ != nullptr; }
    std::size_t nextFrameIndex() const noexcept { return next_frame_; }

private:
    const DjiVideoMetadata* metadata_ = nullptr;
    DjiEisFineTuningParameters parameters_;
    DjiEisRotation3d direction_;
    std::size_t next_frame_ = 0;
};

}  // namespace panostitchkit
