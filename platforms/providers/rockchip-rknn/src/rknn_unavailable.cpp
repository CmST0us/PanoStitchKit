// 没有 librknnrt 的平台上的 RKNN provider。
//
// **它不是空壳**：它的契约是"如实报告不可用"。`rknnAvailable()` 返回 false、
// `create()` 返回 unsupported——调用方据此走别的路，而不是拿到一个会在第一帧
// 崩掉的对象。
//
// 这一份能在 macOS 上编译并被测到，正是为了让"没有 NPU 时会发生什么"有一条
// 每次 CI 都走的路径，而不是只有插上板子才知道。

#include "pano/platforms/rockchip/rknn_inference.hpp"

namespace pano::platforms::rockchip {

struct RknnInference::State {};

bool rknnAvailable() noexcept { return false; }

Result<std::unique_ptr<RknnInference>> RknnInference::create(
    std::string, const std::string&, std::shared_ptr<ResourceAccess>,
    ResourceDomainID) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这台机器上没有 RKNN 运行时");
}

RknnInference::RknnInference(std::unique_ptr<State> state,
                             std::string modelIdentity,
                             std::shared_ptr<ResourceAccess> access,
                             ResourceDomainID domain, RknnModelShape shape,
                             std::string_view coreMask)
    : state_(std::move(state)),
      modelIdentity_(std::move(modelIdentity)),
      access_(std::move(access)),
      domain_(domain),
      shape_(shape),
      coreMask_(coreMask) {}

RknnInference::~RknnInference() = default;

bool RknnInference::supports(const InferenceRequest&) const { return false; }

Result<std::vector<ResourceLease>> RknnInference::submit(
    const InferenceRequest&, std::span<const ImageSurface>,
    std::span<WritableLease>) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这台机器上没有 RKNN 运行时");
}

}  // namespace pano::platforms::rockchip
