#pragma once

#include <cstdint>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct VideoImuFrame;

namespace internal {

// 把 OQ101 ImuVsyncPos 规范化为传给 DJI Runtime ABI 的 0..7 相位。
// 该入口独立于私有 bundle，供生产路径和单元测试共同锁定 proto3 缺省语义。
Result<std::int32_t> resolveDjiOq101RuntimeVsyncPhase(
    const VideoImuFrame& frame);

}  // namespace internal
}  // namespace panostitchkit
