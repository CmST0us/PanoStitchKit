// 没有 Core ML 的平台上的这一份。
//
// **它不是空壳**：它的契约是"如实报告不可用"。`open()` 返回 unsupported，
// 调用方据此走别的路，而不是拿到一个会在第一次预测时崩掉的对象。
//
// 它能在 Linux 上编译并被测到，正是为了让"没有 Core ML 时会发生什么"有一条
// 每次 CI 都走的路径。

#include "pano/platforms/apple/coreml.hpp"

namespace pano::platforms::apple {

struct CoreMlModel::State {};

bool coreMlAvailable() noexcept { return false; }

Result<std::unique_ptr<CoreMlModel>> CoreMlModel::open(
    const CoreMlModelRequest&, const CoreMlResourceDecoder&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台上没有 Core ML");
}

CoreMlModel::CoreMlModel(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

CoreMlModel::~CoreMlModel() = default;

std::size_t CoreMlModel::predictionCount() const noexcept { return 0; }

Result<std::vector<std::vector<float>>>
CoreMlModel::predict(std::span<const std::span<const float>>, const CoreMlOutputReader &) const {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台上没有 Core ML");
}

}  // namespace pano::platforms::apple
