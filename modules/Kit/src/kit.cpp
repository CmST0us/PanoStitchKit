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
    std::shared_ptr<DeviceResourceServices> services, ExecutionPlan plan,
    const ProviderRegistry& registry)
    : joiner_(clip, epoch, std::move(cameras)),
      coordinator_(clip, epoch),
      services_(std::move(services)),
      plan_(std::move(plan)),
      executor_(plan_, registry, services_),
      registry_(&registry) {
    // 计划的第一个 stage 是解码时，这个会话从**编码样本**开始。
    //
    // 在构造时定下来，不在每次 submit 时判：`PreparedComposition` 编译完计划
    // 的那一刻答案就有了，让它每帧重算一遍只是给两处事实留下分叉的机会。
    if (!plan_.stages().empty() &&
        plan_.stages().front().capability == capabilities::videoDecoding) {
        decodes_ = true;
        decoderProvider_ = plan_.stages().front().provider;
    }
}

Status PanoramaSession::openDecoder(CameraID camera,
                                    VideoDecoderRequest request) {
    if (!decodes_) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划不从解码开始，不需要解码器");
    }
    if (decoders_.find(camera) != decoders_.end()) {
        // 重复开一路会把上一路的在途状态丢掉而不报错。要换流就换会话。
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这一路相机已经开过解码器了");
    }
    // 按**名字**取工厂。计划选定的是哪一个实现，用的就必须是哪一个——
    // 理由与执行器那边相同。
    auto factory =
        registry_->acquireNamed<VideoDecoderFactory>(decoderProvider_);
    if (!factory) return std::move(factory).error();
    // 这里**不再**先问一遍 supports()：`open()` 必须拒绝 supports() 拒绝的
    // 东西，那是 `VideoDecoderFactory` 的契约。多问一遍只会让同一个拒绝有两
    // 种措辞，而两种措辞会慢慢分叉。
    auto decoder = factory.value()->open(std::move(request));
    if (!decoder) return std::move(decoder).error();
    decoders_.emplace(camera, std::move(decoder).value());
    return success();
}

Status PanoramaSession::submit(CameraID camera, EncodedSample sample) {
    if (!decodes_) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划不从解码开始；请提交已解码的观测");
    }
    if (isTerminal(coordinator_.state())) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "终态会话不可复用；新片段或 seek 需要新的会话")
            .with("state", std::string{describe(coordinator_.state())});
    }
    const auto found = decoders_.find(camera);
    if (found == decoders_.end()) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "这一路相机还没有开解码器");
    }
    auto outcome = found->second->submit(std::move(sample));
    if (!outcome) return Status{std::move(outcome).error()};
    if (outcome.value() == SubmitOutcome::wouldBlock) {
        // 背压原样透出去。在这一层吞掉它、把样本攒起来，只是把内存压力挪个
        // 地方——`device_services.hpp` 的抬头写着这一条。
        return makeError(domain::kit, ErrorCode::wouldBlock,
                         "解码器满载，等 credit 后重试");
    }

    // 把这一路已经解出来的帧喂进配对器。
    for (;;) {
        DecodedPicture picture;
        auto received = found->second->receive(&picture);
        if (!received) return Status{std::move(received).error()};
        if (received.value() == ReceiveOutcome::notReady ||
            received.value() == ReceiveOutcome::endOfStream) {
            break;
        }
        if (received.value() == ReceiveOutcome::formatChanged) {
            // **第一次是初次宣告，不是流中途变格式。**
            //
            // 这两件事共用一个返回值：解码器在交出第一帧之前必然报一次
            // formatChanged（在那之前它根本不知道格式）。把它当成"格式变了"
            // 就会让每一路的第一帧都失败——而那正是这条用例抓到的。
            auto format = found->second->currentFormat();
            if (!format) return Status{std::move(format).error()};
            const auto announced = announcedFormats_.find(camera);
            if (announced == announcedFormats_.end()) {
                announcedFormats_.emplace(camera, format.value());
                continue;
            }
            // v1 不支持流中途换格式：下游的池与计划都是按一个尺寸冻结的。
            // **如实失败**，不要拿新尺寸去喂旧池。
            return makeError(domain::kit, ErrorCode::unsupportedCombination,
                             "解码输出的格式在流中途变了；v1 的计划是冻结的")
                .with("camera", std::to_string(camera.value()));
        }
        if (announcedFormats_.find(camera) == announcedFormats_.end()) {
            // 解码器没宣告格式就交出帧，是它违反了协议。
            return makeError(domain::kit, ErrorCode::notReady,
                             "解码器在宣告格式之前就交出了帧");
        }
        CameraObservation observation;
        observation.camera = camera;
        observation.presentationTime = picture.presentationTime;
        observation.image = std::move(picture.image);
        if (Status accepted = submit(std::move(observation)); !accepted) {
            return accepted;
        }
    }
    return success();
}

Status PanoramaSession::bindStage(StageID stage,
                                  std::shared_ptr<StageBinding> binding) {
    return executor_.bindStage(stage, std::move(binding));
}

Status PanoramaSession::submit(CameraObservation observation) {
    // 计划从解码开始时这条口是关着的：直接交已解码的帧会绕过计划里的解码
    // stage，而策略只管得着计划里的东西。
    //
    // **但内部的解码路径要用它。** 那条路径解出帧之后正是通过这里进配对器，
    // 所以判据不能是"decodes_ 为真就拒"，而是"decodes_ 为真且这一路没开过
    // 解码器就拒"——开过解码器说明是内部调用。
    if (decodes_ && decoders_.find(observation.camera) == decoders_.end()) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划从解码开始；请提交编码样本");
    }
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

    // **真的按计划执行。**
    //
    // 这里一度只做三件事：按最后一个 stage 的描述分配一张面、发布、提交，
    // 然后把那张**未初始化**的面当作结果返回。会话的全部测试都过，因为它们
    // 断言的是状态机——accept / commit / drain 的顺序、credit、终态不可复用。
    // 那些都是真的，只是没有一条问过"结果里有没有东西"。
    auto outputs = executor_.run(frames);
    if (!outputs) {
        Status failed = coordinator_.fail(frames.id(), outputs.error());
        (void)failed;
        return std::move(outputs).error();
    }

    // 提交阶段本身不做可失败的设备操作：任务在此之前已经完成。
    Status committed = coordinator_.commit(frames.id());
    if (!committed) return Status{std::move(committed)}.error();

    FrameResult result;
    result.frame = frames.id();
    result.outputs = std::move(outputs).value();
    result.output = result.outputs.front();
    return std::optional<FrameResult>{std::move(result)};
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
    std::shared_ptr<DeviceResourceServices> services,
    const ProviderRegistry& registry)
    : asset_(std::move(asset)),
      composition_(std::move(composition)),
      plan_(std::move(plan)),
      services_(std::move(services)),
      registry_(&registry) {}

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
                                             plan_, *registry_);
}

Context::Context(const DeviceCatalog& catalog, const ProviderRegistry& registry,
                 ResourceInterop& interop,
                 std::shared_ptr<DeviceResourceServices> services)
    : graph_(catalog, registry),
      compiler_(catalog, graph_, interop),
      services_(std::move(services)),
      registry_(&registry) {}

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
                               services_, *registry_};
}

}  // namespace pano
