#include "pano/core/timeline.hpp"
#include <algorithm>
#include <sstream>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#include "pano/kit/session.hpp"

namespace pano {

// Only the worker touches the decoders, announced formats and joiner after start.
// Only the caller touches the coordinator, executor and encoder. Surfaces cross
// the boundary as owning leases, never as unpinned native pointers.
struct PanoramaSession::DecodePipeline {
    struct Packet { CameraID camera; EncodedSample sample; };
    static constexpr std::size_t maxPackets = 4;
    static constexpr std::size_t maxBytes = 32U * 1024U * 1024U;
    static constexpr std::size_t maxFrames = 2;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Packet> packets;
    struct PreparedFrame {
        FrameSet frames;
        std::unique_ptr<PreparedExecution> execution;
    };
    std::deque<PreparedFrame> frames;
    std::size_t bytes = 0;
    bool closing = false, stopped = false, done = false;
    std::optional<Error> failure;
    std::thread worker;

    ~DecodePipeline() { stop(); }
    void stop() {
        {
            std::lock_guard lock(mutex);
            stopped = true;
            packets.clear();
            frames.clear();
            bytes = 0;
        }
        changed.notify_all();
        if (worker.joinable()) worker.join();
    }
    Status push(CameraID camera, EncodedSample sample) {
        std::lock_guard lock(mutex);
        if (failure) return *failure;
        if (closing || stopped) return makeError(domain::kit, ErrorCode::notReady,
                                                  "解码流水线已停止接收");
        const auto size = sample.data.size() +
            (sample.decoderConfiguration ? sample.decoderConfiguration->size() : 0U);
        if (size > maxBytes) return makeError(domain::kit, ErrorCode::insufficientMemory,
                                              "压缩包超过流水线的 32 MiB 上限");
        if (packets.size() == maxPackets || size > maxBytes - bytes)
            return makeError(domain::kit, ErrorCode::wouldBlock, "解码流水线输入队列已满");
        bytes += size;
        packets.push_back({camera, std::move(sample)});
        changed.notify_all();
        return success();
    }
    Status publish(FrameSet frame, PanoramaSession& session) {
        std::unique_lock lock(mutex);
        const auto limit=session.prefetchExecutor_ ? 1U : maxFrames;
        const auto pts = frame.observations().empty() ? MediaTime{} : frame.observations().front().presentationTime;
        Timeline::event("frame.ready", pts, reinterpret_cast<std::uintptr_t>(this));
        TimelineScope room("queue.wait_room", pts, reinterpret_cast<std::uintptr_t>(this));
        changed.wait(lock, [&] { return stopped || frames.size() < limit; });
        room.finish();
        if (stopped) return makeError(domain::kit, ErrorCode::cancelled, "解码流水线已取消");
        lock.unlock();
        std::unique_ptr<PreparedExecution> execution;
        if (session.prefetchExecutor_) {
            auto result=session.prefetchExecutor_->prepareUntil(frame,*session.prefetchIndex_);
            if (!result) return result.error(); execution=std::move(result).value();
        }
        lock.lock();
        if (stopped) return makeError(domain::kit,ErrorCode::cancelled,"Preparation cancelled");
        frames.push_back(PreparedFrame{std::move(frame),std::move(execution)});
        Timeline::event("queue.push", pts, reinterpret_cast<std::uintptr_t>(this), frames.size());
        changed.notify_all();
        return success();
    }
    Result<std::optional<PreparedFrame>> take() {
        std::unique_lock lock(mutex);
        // Bounded wait avoids spinning through the transport's stall budget while
        // VT is working. Before EOF, never wait indefinitely for another eye.
        TimelineScope waiting("queue.wait_frame", {}, reinterpret_cast<std::uintptr_t>(this));
        if (closing) changed.wait(lock, [&] { return stopped || done || failure || !frames.empty(); });
        else changed.wait_for(lock, std::chrono::milliseconds(1),
                              [&] { return stopped || done || failure || !frames.empty(); });
        waiting.finish();
        if (failure) return *failure;
        if (stopped) return makeError(domain::kit, ErrorCode::cancelled, "解码流水线已取消");
        if (frames.empty()) return std::optional<PreparedFrame>{};
        PreparedFrame frame = std::move(frames.front());
        frames.pop_front();
        const auto pts = frame.frames.observations().empty() ? MediaTime{} : frame.frames.observations().front().presentationTime;
        Timeline::event("queue.take", pts, reinterpret_cast<std::uintptr_t>(this), frames.size());
        changed.notify_all();
        return std::optional<PreparedFrame>{std::move(frame)};
    }
    void close() {
        std::lock_guard lock(mutex);
        closing = true;
        changed.notify_all();
    }
    void run(PanoramaSession& session) {
        auto work = [&]() -> Status {
            for (;;) {
                Packet packet;
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&] { return stopped || closing || !packets.empty(); });
                    if (stopped) return success();
                    if (packets.empty()) break;
                    packet = std::move(packets.front());
                    packets.pop_front();
                    bytes -= packet.sample.data.size() + (packet.sample.decoderConfiguration
                        ? packet.sample.decoderConfiguration->size() : 0U);
                    changed.notify_all();
                }
                // Preserve a rejected packet exactly; bounded retries are for a
                // provider that needs polling rather than another input packet.
                std::size_t retries = 0;
                for (;;) {
                    auto status = session.decodeSample(packet.camera, packet.sample);
                    if (status) break;
                    if (status.error().code() != ErrorCode::wouldBlock || ++retries > 4096)
                        return status;
                    std::unique_lock lock(mutex);
                    changed.wait_for(lock, std::chrono::milliseconds(1), [&] { return stopped; });
                    if (stopped) return success();
                }
            }
            for (auto& [camera, decoder] : session.decoders_) {
                if (auto status = decoder->drain(); !status) return status;
                if (auto status = session.pumpDecoder(camera); !status) return status;
            }
            return session.joiner_.endOfStream();
        };
        auto status = [&]() -> Status {
            try { return work(); }
            catch (const std::exception& error) {
                return makeError(domain::kit, ErrorCode::internalError, error.what());
            }
            catch (...) {
                return makeError(domain::kit, ErrorCode::internalError, "解码工作线程异常");
            }
        }();
        std::lock_guard lock(mutex);
        if (!status && !stopped) failure = status.error();
        done = true;
        packets.clear();
        bytes = 0;
        changed.notify_all();
    }
};

PanoramaSession::~PanoramaSession() {
    // Join before any member used by the worker is destroyed.
    if (pipeline_) pipeline_->stop();
}

Status PanoramaSession::enableInferencePrefetch() {
    if (pipeline_ || prefetchExecutor_ || inputStarted_ || !decodes_ || decoders_.empty())
        return makeError(domain::kit,ErrorCode::invalidArgument,"Enable preparation after binding/opening codecs and before decode pipeline");
    std::vector<std::string> isolate;
    for (std::size_t index=0;index<plan_.stages().size();++index) {
        const auto& stage=plan_.stages()[index];
        if (stage.capability==capabilities::videoDecoding) continue;
        if (stage.capability==capabilities::inferenceProviding) {
            auto provider=registry_.acquireNamed<InferenceProviding>(stage.provider);
            if (!provider) return provider.error();
            if (!stage.inferenceProbe || !provider.value()->supportsPreparation(*stage.inferenceProbe))
                return makeError(domain::kit,ErrorCode::unsupported,"First inference does not support isolated preparation");
            auto registry=registry_.isolate(isolate); if (!registry) return registry.error();
            prefetchRegistry_=std::make_unique<ProviderRegistry>(std::move(registry).value());
            prefetchExecutor_=executor_.withRegistry(*prefetchRegistry_); prefetchIndex_=index;
            return success();
        }
        if (stage.capability!=capabilities::computeProviding)
            return makeError(domain::kit,ErrorCode::unsupported,"Preparation prefix must contain only isolated compute stages");
        if (std::find(isolate.begin(),isolate.end(),stage.provider)==isolate.end()) isolate.push_back(stage.provider);
    }
    return makeError(domain::kit,ErrorCode::unsupported,"No preparable inference stage");
}

Status PanoramaSession::enableDecodePipeline() {
    if (pipeline_ || !decodes_ || decoders_.empty() || (encodes_ && !encoder_) || inputStarted_ || coordinator_.acceptedCount() ||
        coordinator_.state() != SessionState::ready || !announcedFormats_.empty()) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "流水线必须在开好解码器后、首次提交前启用一次");
    }
    pipeline_ = std::make_unique<DecodePipeline>();
    try { pipeline_->worker = std::thread([this] { pipeline_->run(*this); }); }
    catch (const std::exception& error) {
        pipeline_.reset();
        return makeError(domain::kit, ErrorCode::internalError, error.what());
    }
    return success();
}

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
    DeviceServicesSet services, ExecutionPlan plan, ProviderRegistry registry)
    : joiner_(clip, epoch, std::move(cameras)),
      coordinator_(clip, epoch),
      services_(std::move(services)),
      plan_(std::move(plan)),
      registry_(std::move(registry)),
      executor_(plan_, registry_, services_) {
    // 计划的第一个 stage 是解码时，这个会话从**编码样本**开始。
    //
    // 在构造时定下来，不在每次 submit 时判：`PreparedComposition` 编译完计划
    // 的那一刻答案就有了，让它每帧重算一遍只是给两处事实留下分叉的机会。
    if (!plan_.stages().empty() &&
        plan_.stages().front().capability == capabilities::videoDecoding) {
        decodes_ = true;
        decoderProvider_ = plan_.stages().front().provider;
    }
    // 输出端同理：最后一个 stage 是编码时，这个会话交出的是**编码样本**。
    if (!plan_.stages().empty() &&
        plan_.stages().back().capability == capabilities::videoEncoding) {
        encodes_ = true;
        encoderProvider_ = plan_.stages().back().provider;
    }
}

Status PanoramaSession::openEncoder(VideoEncoderRequest request) {
    if (pipeline_) return makeError(domain::kit, ErrorCode::notReady, "流水线启用后不能重配编解码器");
    if (!encodes_) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划不以编码结束，不需要编码器");
    }
    if (encoder_ != nullptr) {
        // 重复开一次会把上一次的在途重排序状态丢掉而不报错。
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个会话已经开过编码器了");
    }
    // 按**名字**取工厂，理由与解码那边、与执行器都相同。
    auto factory =
        registry_.acquireNamed<VideoEncoderFactory>(encoderProvider_);
    if (!factory) return std::move(factory).error();
    auto encoder = factory.value()->open(request);
    if (!encoder) return std::move(encoder).error();
    encoder_ = std::move(encoder).value();
    return success();
}

Result<std::optional<EncodedSample>> PanoramaSession::tryReceiveSample() {
    if (!encodes_) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划不以编码结束；请取已拼好的帧");
    }
    if (encoder_ == nullptr) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "还没有开编码器");
    }
    // `finish()` 排空时取出来的那些先交出去，**按产出顺序**。
    if (!finishedSamples_.empty()) {
        EncodedSample sample = std::move(finishedSamples_.front());
        finishedSamples_.pop_front();
        return std::optional<EncodedSample>{std::move(sample)};
    }
    return receiveSampleFromEncoder();
}

Result<std::optional<EncodedSample>>
PanoramaSession::receiveSampleFromEncoder() {

    // 先看编码器手里有没有攒好的。**不要每次都先塞一帧**：那会让重排序窗口
    // 无界增长，而背压就成了谎话。
    const auto poll = [this]() -> Result<std::optional<EncodedSample>> {
        EncodedSample sample;
        auto outcome = encoder_->receive(&sample);
        if (!outcome) return std::move(outcome).error();
        if (outcome.value() == ReceiveOutcome::produced) {
            Timeline::event("encoder.received", sample.presentationTime);
            return std::optional<EncodedSample>{std::move(sample)};
        }
        return std::optional<EncodedSample>{};
    };
    auto pending = poll();
    if (!pending) return pending;
    if (pending.value()) return pending;
    if (encoderDrained_) return std::optional<EncodedSample>{};

    // 手里没有，就跑一帧喂给它。
    auto produced = runFrame();
    if (!produced) return std::move(produced).error();
    if (!produced.value()) return std::optional<EncodedSample>{};

    // **时间随帧走。** 编码器拿不到呈现时间只能按提交顺序编号，那在丢帧或
    // 变帧率时立刻就错——`TimedPicture` 就是为这一条存在的。
    TimedPicture picture;
    picture.image = produced.value()->outputs.front();
    picture.presentationTime = produced.value()->presentationTime;
    picture.duration = produced.value()->duration;
    TimelineScope encoding("encoder.submit", picture.presentationTime);
    auto submitted = encoder_->submit(std::move(picture));
    encoding.finish();
    if (!submitted) return std::move(submitted).error();
    if (submitted.value() == SubmitOutcome::wouldBlock) {
        // 编码器满了。这一帧**没有被接收**，所以不能当它已经处理过——
        // 但它已经跑过了，丢掉就是白跑。留在待发布队列的头部。
        Timeline::event("encoder.backpressure", produced.value()->presentationTime);
        pendingPicture_ = std::move(produced.value());
        return std::optional<EncodedSample>{};
    }
    return poll();
}

Status PanoramaSession::openDecoder(CameraID camera,
                                    VideoDecoderRequest request) {
    if (pipeline_) return makeError(domain::kit, ErrorCode::notReady, "流水线启用后不能重配编解码器");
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
        registry_.acquireNamed<VideoDecoderFactory>(decoderProvider_);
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
    // Configuration is frozen once enabled; the intake thread must not read the
    // coordinator, which belongs exclusively to the output thread.
    if (pipeline_) {
        if (decoders_.find(camera) == decoders_.end())
            return makeError(domain::kit, ErrorCode::notReady, "这一路相机还没有开解码器");
        return pipeline_->push(camera, std::move(sample));
    }
    if (!decodes_) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划不从解码开始；请提交已解码的观测");
    }
    if (isTerminal(coordinator_.state())) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "终态会话不可复用；新片段或 seek 需要新的会话")
            .with("state", std::string{describe(coordinator_.state())});
    }
    if (decoders_.find(camera) == decoders_.end())
        return makeError(domain::kit, ErrorCode::notReady, "这一路相机还没有开解码器");
    inputStarted_ = true;
    return decodeSample(camera, std::move(sample));
}

Status PanoramaSession::decodeSample(CameraID camera, EncodedSample sample) {
    const auto found = decoders_.find(camera);
    if (found == decoders_.end()) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "这一路相机还没有开解码器");
    }
    if (auto status = pumpDecoder(camera); !status) return status;
    auto outcome = found->second->submit(std::move(sample));
    if (!outcome) return Status{std::move(outcome).error()};
    if (outcome.value() == SubmitOutcome::wouldBlock) {
        // 背压原样透出去。在这一层吞掉它、把样本攒起来，只是把内存压力挪个
        // 地方——`device_services.hpp` 的抬头写着这一条。
        return makeError(domain::kit, ErrorCode::wouldBlock,
                         "解码器满载，等 credit 后重试");
    }

    return pumpDecoder(camera);
}

// 把这一路已经解出来的帧喂进配对器。
//
// 它从 `submit(camera, sample)` 里抽出来，因为 **`finish()` 也要用**：解码器的
// 重排序窗口里还压着最后几帧，不 drain 再 pump 就 `endOfStream()`，那几帧永远
// 不会变成观测。而丢帧不报错——文件是合法的，只是短了。
Status PanoramaSession::pumpDecoder(CameraID camera) {
    const auto found = decoders_.find(camera);
    if (found == decoders_.end()) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "这一路相机还没有开解码器");
    }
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
        // 时长跟着帧走。解码器给了它，观测一度把它丢掉。
        observation.duration = picture.duration;
        observation.image = std::move(picture.image);
        if (Status accepted = acceptObservation(std::move(observation)); !accepted) {
            return accepted;
        }
    }
    return success();
}

Status PanoramaSession::bindStage(StageID stage,
                                  std::shared_ptr<StageBinding> binding) {
    if (prefetchExecutor_ || pipeline_) return makeError(domain::kit,ErrorCode::notReady,"Cannot rebind a running/prepared pipeline");
    return executor_.bindStage(stage, std::move(binding));
}

Status PanoramaSession::submit(CameraObservation observation) {
    if (pipeline_) return makeError(domain::kit, ErrorCode::invalidArgument,
                                     "解码流水线只接收编码样本");
    return acceptObservation(std::move(observation));
}

Status PanoramaSession::acceptObservation(CameraObservation observation) {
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
    if (!pipeline_ && isTerminal(coordinator_.state())) {
        return makeError(domain::kit, ErrorCode::notReady,
                         "终态会话不可复用；新片段或 seek 需要新的会话")
            .with("state", std::string{describe(coordinator_.state())});
    }
    if (services_.anyDeviceLost()) {
        return makeError(domain::kit, ErrorCode::deviceLost,
                         "设备已丢失，会话必须终止");
    }
    // **解码的输出域与计划里声明的必须一致，而这里是唯一同时看得见两者的地方。**
    //
    // 计划把解码那一步的域记在 `PlannedStage::domain` 上（`StageRequirement::
    // outputDomain`），而实际落在哪个域由 `VideoDecoderRequest` 决定——两个值来自
    // 同一个调用方，但它们是两处。分叉的后果不是一条错误：计划会把一条
    // `dmabuf → gles` 的原生共享边记成 `host → gles` 的主机搬运，于是预算算错，
    // 而执行器会去搬一块 AFBC——那是搬不动的，报出来的却是"不可主机映射"，
    // 指向 provider 而不是这处不一致。所以在第一帧就比一次。
    if (decodes_ && observation.image.valid() && !plan_.stages().empty()) {
        const ResourceDomainID declared = plan_.stages().front().domain;
        if (observation.image.domain() != declared) {
            return makeError(domain::kit, ErrorCode::incompatibleSurface,
                             "解码交出的帧不在计划声明的域上")
                .with("declared", std::string{declared.name()})
                .with("actual", std::string{observation.image.domain().name()});
        }
    }
    Status accepted = joiner_.submit(std::move(observation));
    if (!accepted) {
        if (pipeline_ && accepted.error().code() == ErrorCode::wouldBlock)
            return makeError(domain::kit, ErrorCode::invalidFormat,
                             "解码后的双目偏移超过配对窗口，不能重交已解码包");
        return accepted;
    }

    // 配对成功就交给协调器校验帧序。配不齐时不推进任何状态。
    for (;;) {
        auto joined = joiner_.tryJoin();
        if (!joined) return Status{std::move(joined).error()};
        if (!joined.value()) break;
        FrameSet frames = std::move(*joined.value());
        if (pipeline_) {
            if (auto status = pipeline_->publish(std::move(frames),*this); !status) return status;
            continue;
        }
        Status validated = coordinator_.accept(frames);
        if (!validated) return validated;
        ready_.push_back(std::move(frames));
    }
    return success();
}

Result<std::optional<FrameResult>> PanoramaSession::tryReceive() {
    if (encodes_) {
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "这个计划以编码结束；请取编码样本");
    }
    // `finish()` 排空时跑出来的那些先交出去，按产出顺序。
    if (!finishedFrames_.empty()) {
        FrameResult frame = std::move(finishedFrames_.front());
        finishedFrames_.pop_front();
        return std::optional<FrameResult>{std::move(frame)};
    }
    return runFrame();
}

Result<std::optional<FrameResult>> PanoramaSession::runFrame() {
    // 上一次跑完但编码器当时满了的那一帧优先。
    if (pendingPicture_.has_value()) {
        std::optional<FrameResult> held = std::move(pendingPicture_);
        pendingPicture_.reset();
        return held;
    }
    if (pipeline_ && ready_.empty()) {
        auto next = pipeline_->take();
        if (!next) return std::move(next).error();
        if (next.value()) {
            if (auto status = coordinator_.accept(next.value()->frames); !status) return std::move(status).error();
            readyPreparation_=std::move(next.value()->execution);
            ready_.push_back(std::move(next.value()->frames));
        }
    }
    if (ready_.empty()) return std::optional<FrameResult>{};

    FrameSet frames = std::move(ready_.front());
    ready_.erase(ready_.begin());

    // **真的按计划执行。**
    //
    // 这里一度只做三件事：按最后一个 stage 的描述分配一张面、发布、提交，
    // 然后把那张**未初始化**的面当作结果返回。会话的全部测试都过，因为它们
    // 断言的是状态机——accept / commit / drain 的顺序、credit、终态不可复用。
    // 那些都是真的，只是没有一条问过"结果里有没有东西"。
    TimelineScope executionScope("frame.execute", frames.observations().empty() ? MediaTime{} : frames.observations().front().presentationTime);
    auto outputs = readyPreparation_ ? executor_.resume(frames,std::move(readyPreparation_))
                                     : executor_.run(frames);
    if (!outputs) {
        if (pipeline_) pipeline_->stop();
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
    // **时间取自配好对的观测。** 帧的时间就是这一刻两眼共同的呈现时间；
    // 用第一路是对的，因为 `FrameJoiner` 正是按时间配对的。
    if (!frames.observations().empty()) {
        result.presentationTime = frames.observations().front().presentationTime;
        result.duration = frames.observations().front().duration;
    }
    return std::optional<FrameResult>{std::move(result)};
}

Status PanoramaSession::finish() {
    if (pipeline_) {
        pipeline_->close();
        // Consume while the worker drains: joining it first would deadlock when
        // the two-frame queue is full. Keep the coordinator running until EOS.
        std::size_t idleRounds = 0;
        for (;;) {
            const auto committedBefore = coordinator_.committedCount();
            bool produced = false;
            if (encodes_) {
                auto sample = receiveSampleFromEncoder();
                if (!sample) return std::move(sample).error();
                produced = sample.value().has_value();
                if (sample.value()) finishedSamples_.push_back(std::move(*sample.value()));
            } else {
                auto frame = runFrame();
                if (!frame) return std::move(frame).error();
                produced = frame.value().has_value();
                if (frame.value()) finishedFrames_.push_back(std::move(*frame.value()));
            }
            if (produced || coordinator_.committedCount() != committedBefore) idleRounds = 0;
            else if (pendingPicture_) {
                if (++idleRounds > 4096) return makeError(domain::kit, ErrorCode::wouldBlock,
                                                        "编码器持续拒收，流水线无法排空");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            std::lock_guard lock(pipeline_->mutex);
            if (pipeline_->failure) return *pipeline_->failure;
            if (pipeline_->done && pipeline_->frames.empty() && !pendingPicture_) break;
        }
        if (pipeline_->worker.joinable()) pipeline_->worker.join();
    }
    if (!pipeline_) {
        // **先把解码器排空。** 它们的重排序窗口里还压着最后几帧；不 drain 就
        // `endOfStream()`，那几帧永远不会变成观测。这一步必须在 `beginDrain()`
        // 之前——之后再提交观测会被协调器如实拒绝。
        for (auto& entry : decoders_) {
            if (Status drained = entry.second->drain(); !drained) return drained;
            if (Status pumped = pumpDecoder(entry.first); !pumped) return pumped;
        }
        // 输入结束后先确认两路都排空且没有缺眼，再进入排空。
        Status ended = joiner_.endOfStream();
        if (!ended) {
            Status failed = coordinator_.fail(
                FrameID{}, Error{ended.error()});
            (void)failed;
            return ended;
        }
    }
    Status draining = coordinator_.beginDrain();
    if (!draining) return draining;
    // 仍有已接收未发布的帧时，排空没有真正完成。
    // 仍有已接收未发布的帧时，排空没有真正完成。两个取口各走自己的那条：
    // 以编码结束的计划要把编码器也排空，否则重排序窗口里的最后几帧会丢。
    if (encodes_) {
        if (encoder_ != nullptr) {
            // **手里还有帧就不能收工。** 编码器可能这一刻满着（重排序窗口
            // 占满），那时 `tryReceiveSample()` 给的是 nullopt 而帧还留在
            // `pendingPicture_` 里——就此 break 那一帧就丢了，而丢帧不会报错。
            //
            // 但也不能无限等：一个永远不收帧的编码器是坏的，而一个不会结束的
            // 循环比一个错误更糟。所以给它一个与剩余帧数成比例的余量，用完就
            // 如实报告。
            std::size_t budget = ready_.size() + 16U;
            while (!ready_.empty() || pendingPicture_.has_value()) {
                auto sample = receiveSampleFromEncoder();
                if (!sample) return Status{std::move(sample).error()};
                if (sample.value()) {
                    // **留下它。** 丢掉就是丢帧，而丢帧不报错。
                    finishedSamples_.push_back(std::move(*sample.value()));
                    continue;
                }
                if (budget-- == 0U) {
                    return makeError(domain::kit, ErrorCode::notReady,
                                     "编码器始终不接收剩下的帧，排空无法完成");
                }
            }
            if (Status drainedEncoder = encoder_->drain(); !drainedEncoder) {
                return drainedEncoder;
            }
            encoderDrained_ = true;
            // 排空之后把重排序窗口里剩下的样本取干净——同样**留下**。
            while (true) {
                auto sample = receiveSampleFromEncoder();
                if (!sample) return Status{std::move(sample).error()};
                if (!sample.value()) break;
                finishedSamples_.push_back(std::move(*sample.value()));
            }
        }
    } else {
        while (!ready_.empty() || pendingPicture_.has_value()) {
            auto received = runFrame();
            if (!received) return Status{std::move(received).error()};
            if (!received.value()) break;
            // **留下它。** `endOfStream()` 之后配对器才配出来的那一帧只在这里
            // 出现过一次；丢掉它，成片就少最后一帧，而文件仍然合法。
            finishedFrames_.push_back(std::move(*received.value()));
        }
    }
    Status drained = services_.drainAll();
    if (!drained) return drained;
    return coordinator_.finishDrain();
}

Status PanoramaSession::cancel() {
    Status requested = coordinator_.cancel();
    if (!requested) return requested;
    if (pipeline_) pipeline_->stop();
    // 先禁止新提交，再等已提交的设备工作终止。
    services_.cancelAll();
    Status drained = services_.drainAll();
    if (!drained) return drained;
    ready_.clear();
    readyPreparation_.reset();
    return coordinator_.finishCancel();
}

PreparedComposition::PreparedComposition(
    Asset asset, Composition composition, ExecutionPlan plan,
    DeviceServicesSet services, const ProviderRegistry& registry)
    : asset_(std::move(asset)),
      composition_(std::move(composition)),
      plan_(std::move(plan)),
      services_(std::move(services)),
      registry_(&registry) {}

Result<std::unique_ptr<PanoramaSession>> PreparedComposition::makeFrameSession(
    Epoch epoch) const {
    if (services_.anyDeviceLost()) {
        return makeError(domain::kit, ErrorCode::deviceLost,
                         "设备已丢失，不能创建会话");
    }
    std::vector<CameraID> cameras;
    cameras.reserve(asset_.rig().cameraCount());
    for (const CameraDescriptor& camera : asset_.rig().cameras()) {
        cameras.push_back(camera.id);
    }
    // 每个会话一份注册表：其中带跨帧状态的 provider 是这个会话独有的实例。
    //
    // 这一步可能失败（工厂第二次造不出来、或者造出来是同一个实例），所以它在
    // 这里而不是在会话构造函数里——构造函数没法返回可解释的失败。
    auto sessionRegistry = registry_->instantiateForSession();
    if (!sessionRegistry) return std::move(sessionRegistry).error();
    // 工厂成功即就绪。
    return std::make_unique<PanoramaSession>(
        asset_.capture().clip, epoch, std::move(cameras), services_, plan_,
        std::move(sessionRegistry).value());
}

Context::Context(const DeviceCatalog& catalog, const ProviderRegistry& registry,
                 ResourceInterop& interop, DeviceServicesSet services)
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
