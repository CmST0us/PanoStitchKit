#pragma once

// DJI Studio 1.2.11 dInfer 的 Core ML 资源解码。
//
// 这些字节是**模型的图与权重，不是可执行的 DJI 库**。固定的 16 字节 key 与被
// 锁定版本里 `CoremlExecutorWrapper::LoadEncryptModel` 的那把一致，并且在
// 1.2.11 八个 HighPrecision 模型包的全部 40 个文件（解出 33,646,611 字节）上
// 核对过。
//
// 它住在 DJI 这个插件里而不是平台层：资源的封装格式属于产出它的那个产品，
// 而"用 Core ML 跑模型"不该认识任何一家的格式——平台层拿的是注入进去的解码器。
//
// 也不住在某一个配方里：**两条链都要它**（ordinary 的 AI 重叠模型与
// HighPrecision 的三个模型用的是同一种封装）。放在其中一个配方里，另一个就得
// 链它或者抄一份，而抄一份的那天两份会各自漂移。
//
// 配置文件的解码、以及模型的执行与时序状态，是另外的契约。

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::cameras::dji {

Result<std::vector<std::uint8_t>> decodeDInferResource(
    std::span<const std::uint8_t> encoded);

}  // namespace pano::cameras::dji
