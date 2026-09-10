#include <sstream>
#include <utility>

#include "pano/kit/session.hpp"

namespace pano {

std::string RecipeID::describe() const {
    std::ostringstream out;
    out << name << " v" << major << '.' << minor;
    return out.str();
}

bool OutputIntent::valid() const noexcept {
    if (width == 0 || height == 0) return false;
    if (!format.valid()) return false;
    // 输出格式的尺寸必须与意图一致：让两者悄悄不同，成片会是裁剪或拉伸的。
    return format.width == width && format.height == height;
}

Status Composition::validate() const {
    if (!recipe.valid()) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "Composition 缺少配方标识");
    }
    if (!output.valid()) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "输出意图不完整或与格式尺寸不一致");
    }
    if (!numerics.valid()) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "reference 数值策略必须指定已验证的 profile");
    }
    return success();
}

PanoramaSession::PanoramaSession(
    ClipID clip, Epoch epoch, std::vector<CameraID> cameras,
    std::shared_ptr<DeviceResourceServices> services, ExecutionPlan plan)
    : joiner_(clip, epoch, std::move(cameras)),
      coordinator_(clip, epoch),
      services_(std::move(services)),
      plan_(std::move(plan)) {}

Status PanoramaSession::submit(CameraObservation observation) {
    if (isTerminal(coordinator_.state())) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "终态会话不可复用；新片段或 seek 需要新的会话")
            .with("state", std::string{describe(coordinator_.state())});
    }
    if (services_->deviceLost()) {
        return makeError(domain::kit, ErrorCode::deviceLost,
                         "设备已丢失，会话必须终止");
    }
    Status accepted = joiner_.submit(std::move(observation));
    if (!accepted) return accepted;

    // 配对成功就交给协调器校验帧序。配不齐时不推进任何状态。
    for (;;) {
        auto joined = joiner_.tryJoin();
        if (!joined) return Status{std::move(joined).error()};
        if (!joined.value()) break;
        FrameSet frames = std::move(*joined.value());
        Status validated = coordinator_.accept(frames);
        if (!validated) return validated;
        ready_.push_back(std::move(frames));
    }
    return success();
}

Result<std::optional<FrameResult>> PanoramaSession::tryReceive() {
    if (ready_.empty()) return std::optional<FrameResult>{};

    FrameSet frames = std::move(ready_.front());
    ready_.erase(ready_.begin());

    // 输出面从设备预算里取。取不到是预算问题，必须如实报告而不是绕过预算。
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(plan_.stages().empty()
                                       ? 0
                                       : plan_.stages().back().outputBytes);
    auto lease = services_->allocator().allocate(
        bytes, Access::deviceRead | Access::deviceWrite);
    if (!lease) {
        Status failed = coordinator_.fail(frames.id(), std::move(lease).error());
        (void)failed;
        return makeError(domain::kit, ErrorCode::insufficientMemory,
                         "无法为输出帧分配资源")
            .at(frames.id());
    }

    // 提交阶段本身不做可失败的设备操作：任务在此之前已经完成。
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();

    Status committed = coordinator_.commit(frames.id());
    if (!committed) return Status{std::move(committed)}.error();

    ImageDescriptor descriptor;
    if (!plan_.stages().empty()) descriptor = plan_.stages().back().output;
    return std::optional<FrameResult>{
        FrameResult{frames.id(), ImageSurface{descriptor,
                                              std::move(published).value()}}};
}

Status PanoramaSession::finish() {
    // 输入结束后先确认两路都排空且没有缺眼，再进入排空。
    Status ended = joiner_.endOfStream();
    if (!ended) {
        Status failed = coordinator_.fail(
            FrameID{}, Error{ended.error()});
        (void)failed;
        return ended;
    }
    Status draining = coordinator_.beginDrain();
    if (!draining) return draining;
    // 仍有已接收未发布的帧时，排空没有真正完成。
    while (!ready_.empty()) {
        auto received = tryReceive();
        if (!received) return Status{std::move(received).error()};
        if (!received.value()) break;
    }
    Status drained = services_->executor().drain();
    if (!drained) return drained;
    return coordinator_.finishDrain();
}

Status PanoramaSession::cancel() {
    Status requested = coordinator_.cancel();
    if (!requested) return requested;
    // 先禁止新提交，再等已提交的设备工作终止。
    services_->executor().cancel();
    Status drained = services_->executor().drain();
    if (!drained) return drained;
    ready_.clear();
    return coordinator_.finishCancel();
}

PreparedComposition::PreparedComposition(
    Asset asset, Composition composition, ExecutionPlan plan,
    std::shared_ptr<DeviceResourceServices> services)
    : asset_(std::move(asset)),
      composition_(std::move(composition)),
      plan_(std::move(plan)),
      services_(std::move(services)) {}

Result<std::unique_ptr<PanoramaSession>> PreparedComposition::makeFrameSession(
    Epoch epoch) const {
    if (services_->deviceLost()) {
        return makeError(domain::kit, ErrorCode::deviceLost,
                         "设备已丢失，不能创建会话");
    }
    std::vector<CameraID> cameras;
    cameras.reserve(asset_.rig().cameraCount());
    for (const CameraDescriptor& camera : asset_.rig().cameras()) {
        cameras.push_back(camera.id);
    }
    // 工厂成功即就绪。
    return std::make_unique<PanoramaSession>(asset_.capture().clip, epoch,
                                             std::move(cameras), services_,
                                             plan_);
}

Context::Context(const DeviceCatalog& catalog, const ProviderRegistry& registry,
                 ResourceInterop& interop,
                 std::shared_ptr<DeviceResourceServices> services)
    : graph_(catalog, registry),
      compiler_(catalog, graph_, interop),
      services_(std::move(services)) {}

Result<PreparedComposition> Context::prepare(const Asset& asset,
                                             const Composition& composition,
                                             const StageGraph& graph) {
    if (!asset.valid()) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "Asset 缺少采集描述或相机装配");
    }
    Status valid = composition.validate();
    if (!valid) return std::move(valid).error();

    auto plan = compiler_.compile(graph, composition.execution);
    if (!plan) return std::move(plan).error();
    return PreparedComposition{asset, composition, std::move(plan).value(),
                               services_};
}

}  // namespace pano
