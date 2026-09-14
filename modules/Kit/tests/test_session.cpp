#include <atomic>
// 端到端最小闭环。
//
// 这是新架构第一次把各层串起来跑：Context 编译计划 → PreparedComposition
// 创建会话 → 按 CameraID 提交观测 → FrameJoiner 配对 → SessionCoordinator
// 校验帧序 → 从设备预算取输出面 → 按帧序提交 → drain 到 completed。
//
// 全程只用替身 provider，没有任何硬件依赖。

#include <iostream>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <vector>

#include "pano/kit/session.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;
using namespace pano::testing;

constexpr BackendDeviceID kDevice{10};
constexpr CameraID kLeft{1};
constexpr CameraID kRight{2};
constexpr ClipID kClip{1};

// 只做 copy，而且**真的看请求**。
//
// 它一度是"supports() 恒真"。恒真的 supports 让探针形同虚设：编译器把
// destination 填错、甚至根本不填，它都说能做。一个诚实的实现会拒绝，
// 于是探针的每一处填写才有人看着。
class CopyOnlyImageProcessing : public ImageProcessing {
public:
    bool supports(const ImageOperationRequest& request) const override {
        if (request.operation != ImageOperation::copy) return false;
        if (!request.source.valid() || !request.destination.valid()) {
            return false;
        }
        // copy 不改尺寸也不改格式。改了就不是 copy 了。
        return request.source.width == request.destination.width &&
            request.source.height == request.destination.height &&
            request.source.sample == request.destination.sample &&
            request.source.channels == request.destination.channels;
    }
    Result<ResourceLease> submit(const ImageOperationRequest&, const ImageSurface&,
                                 WritableLease destination) override {
        // 发布是 submit 的一部分：写租约进来，只读租约出去。
        return std::move(destination).publish(immediateCompletion());
    }
};

// 一个每提交一帧就吐一帧的解码器替身。
//
// 它不解码——这个文件钉的是**会话的两条输入口由计划决定**，不是解码本身。
struct DecoderControl {
    std::mutex mutex;
    std::condition_variable changed;
    bool hold = false;
    std::size_t calls = 0;
    std::thread::id worker;
    bool awaitCalls(std::size_t count) {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(2), [&] { return calls >= count; });
    }
    void release() { std::lock_guard lock(mutex); hold = false; changed.notify_all(); }
};

class EchoDecoder : public VideoDecoding {
public:
    explicit EchoDecoder(std::shared_ptr<DecoderControl> control = {}) : control_(std::move(control)) {}
    Result<SubmitOutcome> submit(EncodedSample sample) override {
        // **背压来自输入侧，不是输出侧。**
        //
        // 第一版按"未取走的帧数"判满，而会话每次 submit 之后都会把解码器
        // 抽干——于是它永远不满，那条背压断言一次都没验到。真实的解码器
        // （MPP 就是）在输入缓冲被在途工作占着时会拒收，即使输出已经取空。
        // 这里照那个来：输入槽位只在 drain 时归还。
        if (control_) {
            std::unique_lock lock(control_->mutex);
            control_->worker = std::this_thread::get_id();
            ++control_->calls;
            control_->changed.notify_all();
            control_->changed.wait(lock, [&] { return !control_->hold; });
            if (!sample.data.empty() && sample.data.front() == 254U)
                throw std::runtime_error("injected decode exception");
            if (!sample.data.empty() && sample.data.front() == 255U)
                return makeError(domain::platform, ErrorCode::ioError, "injected decode failure");
        }
        if (!control_ && inputSlots_ == 0U) return SubmitOutcome::wouldBlock;
        --inputSlots_;
        ++pending_;
        (void)sample;
        return SubmitOutcome::accepted;
    }
    Result<ReceiveOutcome> receive(DecodedPicture* output) override {
        if (pending_ == 0U) {
            return drained_ ? ReceiveOutcome::endOfStream
                            : ReceiveOutcome::notReady;
        }
        if (!announced_) {
            announced_ = true;
            // 那一帧留在队列里，与真实实现一致。
            return ReceiveOutcome::formatChanged;
        }
        --pending_;
        output->image = ImageSurface{};
        // **时间要给。** 下游按呈现时间配对；不给的话这一帧配不起来，
        // 而失败会出现在离这里很远的地方。
        output->presentationTime = MediaTime::makeUnchecked(
            static_cast<std::int64_t>(delivered_) * 1800, 90000,
            clocks::presentation);
        ++delivered_;
        return ReceiveOutcome::produced;
    }
    Status drain() override {
        drained_ = true;
        inputSlots_ = kInputSlots;
        return success();
    }
    Status flush() override {
        pending_ = 0U;
        announced_ = false;
        inputSlots_ = kInputSlots;
        return success();
    }
    Result<ImageDescriptor> currentFormat() const override {
        return makeTestImage(128, 64);
    }

private:
    std::shared_ptr<DecoderControl> control_;
    static constexpr std::size_t kInputSlots = 3U;
    std::size_t inputSlots_ = kInputSlots;
    std::size_t pending_ = 0;
    std::size_t delivered_ = 0;
    bool announced_ = false;
    bool drained_ = false;
};

class EchoDecoderFactory : public VideoDecoderFactory {
public:
    std::shared_ptr<DecoderControl> control;
    bool supports(const VideoDecoderRequest& request) const override {
        return request.codec == "test.echo";
    }
    Result<std::unique_ptr<VideoDecoding>> open(
        const VideoDecoderRequest& request) override {
        if (!supports(request)) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "这个替身只认 test.echo");
        }
        ++opened_;
        return std::unique_ptr<VideoDecoding>{new EchoDecoder{control}};
    }
    // 开了几路。解码器每条流一个——两路相机必须开出两个。
    std::size_t openedCount() const noexcept { return opened_; }

private:
    std::size_t opened_ = 0;
};

// 编码替身：收一帧、还一个样本。
//
// 它不编码——这个文件钉的是**会话的两条输出口由计划决定**，以及"时间不能在中途
// 丢掉"。背压同样来自输入侧：真实的编码器在重排序窗口占满时会拒收新帧，即使
// 输出已经取空。
class EchoEncoder : public VideoEncoding {
public:
    static constexpr std::size_t kInputSlots = 2;

    Result<SubmitOutcome> submit(TimedPicture picture) override {
        // **每第三次拒收一次。**
        //
        // 真实的编码器会在重排序窗口占满时**暂时**拒收，取走几个样本之后又能
        // 收。会话在那一刻必须留住已经跑过的那一帧——丢掉是白跑一整帧，重跑会
        // 让有跨帧状态的 provider 多走一次历史。写成"只有 drain 才归还槽位"
        // 的话（解码替身是那样）这条路会死等，而那验的是另一件事。
        if (++attempts_ % 3U == 0U) return SubmitOutcome::wouldBlock;
        // **时间原样留下。** 编码器拿不到呈现时间就只能按提交顺序编号，
        // 而那在丢帧或变帧率时立刻就错——这个替身把它记下来，让那件事可观测。
        queued_.push_back(picture.presentationTime);
        durations_.push_back(picture.duration);
        ++accepted_;
        return SubmitOutcome::accepted;
    }
    Result<ReceiveOutcome> receive(EncodedSample* output) override {
        if (output == nullptr) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "receive 需要一个可写的目标");
        }
        if (queued_.empty()) {
            return drained_ ? ReceiveOutcome::endOfStream
                            : ReceiveOutcome::notReady;
        }
        // 非空的字节：空样本会让"取到了一个样本"与"什么都没取到"分不开。
        output->data = std::vector<std::uint8_t>{1, 2, 3};
        output->presentationTime = queued_.front();
        output->duration = durations_.front();
        output->keyframe = delivered_ == 0U;
        if (output->keyframe) {
            // 同步帧上带配置，非同步帧上**根本没有**。
            output->decoderConfiguration = std::vector<std::uint8_t>{9, 9};
        }
        queued_.erase(queued_.begin());
        durations_.erase(durations_.begin());
        ++delivered_;
        return ReceiveOutcome::produced;
    }
    Status drain() override {
        drained_ = true;
        return success();
    }
    Result<ImageDescriptor> acceptedInputFormat() const override {
        return makeTestImage(128, 64);
    }

    std::size_t acceptedCount() const noexcept { return accepted_; }
    std::size_t deliveredCount() const noexcept { return delivered_; }

private:
    std::vector<MediaTime> queued_;
    std::vector<MediaTime> durations_;
    std::size_t attempts_ = 0;
    std::size_t accepted_ = 0;
    std::size_t delivered_ = 0;
    bool drained_ = false;
};

class EchoEncoderFactory : public VideoEncoderFactory {
public:
    bool supports(const VideoEncoderRequest& request) const override {
        return request.codec == "test.echo";
    }
    Result<std::unique_ptr<VideoEncoding>> open(
        const VideoEncoderRequest& request) override {
        if (!supports(request)) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "这个替身只认 test.echo");
        }
        ++opened_;
        auto encoder = new EchoEncoder{};
        last_ = encoder;
        return std::unique_ptr<VideoEncoding>{encoder};
    }
    std::size_t openedCount() const noexcept { return opened_; }
    // 最近开出来的那一个。**只用于断言，不持有所有权**——会话持有它。
    EchoEncoder* last() const noexcept { return last_; }

private:
    std::size_t opened_ = 0;
    EchoEncoder* last_ = nullptr;
};

// 两张输出的 kernel 派发替身。用它把"多输出的结果要完整交出去"钉住——
// 固定功能 2D 是单输出的，光靠它验不了。
class TwoOutputCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest& request) const override {
        return request.kernel == "test.two_outputs" &&
            request.outputCount == 2U && request.imageInputCount == 1U;
    }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest&, std::span<const ImageSurface>,
        std::span<const BufferSurface>, std::span<const std::byte>,
        std::span<WritableLease> outputs) override {
        std::vector<ResourceLease> published;
        for (WritableLease& target : outputs) {
            auto lease = std::move(target).publish(immediateCompletion());
            if (!lease) return std::move(lease).error();
            published.push_back(std::move(lease).value());
        }
        return published;
    }
};

struct Fixture {
    DeviceCatalog catalog;
    ProviderRegistry registry;
    std::shared_ptr<EchoDecoderFactory> decoderFactory;
    std::shared_ptr<EchoEncoderFactory> encoderFactory;
    FakeInterop interop;
    std::shared_ptr<FakeResourcePool> pool;
    std::shared_ptr<FakeDeviceServices> services;

    explicit Fixture(std::uint64_t budgetBytes = 0) {
        DeviceDescriptor device;
        device.physical = PhysicalDeviceID{1};
        device.backend = kDevice;
        device.name = "Fake device";
        device.domains = {kDeviceShared};
        (void)catalog.add(device);
        (void)registry.add<ImageProcessing>(
            "fake.image", kDevice, std::make_shared<CopyOnlyImageProcessing>());
        (void)registry.add<ComputeProviding>(
            "fake.compute", kDevice, std::make_shared<TwoOutputCompute>());
        decoderFactory = std::make_shared<EchoDecoderFactory>();
        (void)registry.add<VideoDecoderFactory>("fake.decode", kDevice,
                                                decoderFactory);
        encoderFactory = std::make_shared<EchoEncoderFactory>();
        (void)registry.add<VideoEncoderFactory>("fake.encode", kDevice,
                                                encoderFactory);
        pool = FakeResourcePool::make(kDeviceShared,
                                      Access::deviceRead | Access::deviceWrite);
        services = std::make_shared<FakeDeviceServices>(pool, budgetBytes, 4);
    }

    Context makeContext() {
        return Context{catalog, registry, interop, kDevice, services};
    }
};

CameraDescriptor makeCamera(CameraID id, double yawDegrees) {
    CameraDescriptor camera;
    camera.id = id;
    camera.width = 64;
    camera.height = 64;
    camera.intrinsics.model = LensModel::fisheyeEquidistant;
    camera.intrinsics.focalLengthX = 32.0;
    camera.intrinsics.focalLengthY = 32.0;
    camera.intrinsics.principalPointX = 32.0;
    camera.intrinsics.principalPointY = 32.0;
    camera.cameraToRig = Transform<CameraOpticalFrame, RigFrame>{
        Quaternion::fromAxisAngle(Vector3{0, 1, 0},
                                  Radians::fromDegrees(yawDegrees))};
    return camera;
}

Asset makeAsset() {
    auto rig = CameraRig::make({makeCamera(kLeft, 0.0), makeCamera(kRight, 180.0)},
                               Transform<ImuFrame, RigFrame>::identity());
    CaptureDescriptor capture;
    capture.clip = kClip;
    capture.productSchema = "oq101";
    capture.timescale = 90000;
    capture.frameCount = 8;
    capture.hasCalibration = true;
    return Asset{capture, rig ? std::move(rig).value() : CameraRig{}};
}

Composition makeComposition() {
    Composition composition;
    composition.recipe = RecipeID{"studio1211.ordinary", 1, 0};
    composition.output.projection = Projection::equirectangular;
    composition.output.width = 128;
    composition.output.height = 64;
    composition.output.format = makeTestImage(128, 64);
    composition.numerics.kind = NumericalPolicy::Kind::native;
    return composition;
}

StageGraph makeGraph() {
    StageGraph graph;
    StageRequirement stage;
    stage.stage = StageID{1};
    stage.name = "render";
    stage.capability = capabilities::imageProcessing;
    stage.output = makeTestImage(128, 64);
    // 探针：编译期据此问候选"这一步你能不能做"。`destination` 由编译器按
    // stage 填，这里只说操作与源格式。
    ImageOperationRequest probe;
    probe.operation = ImageOperation::copy;
    probe.source = makeTestImage(128, 64);
    stage.imageProbe = probe;
    graph.stages.push_back(stage);
    return graph;
}

// 这一步的每帧输入。测试里的观测面是空的，provider 也不读它——
// 这个测试钉的是状态机，不是像素。但**绑定必须存在**：会话不再替调用方
// 编一张结果出来。
class CopyBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs&) override {
        if (frames.cameraCount() == 0U) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧没有任何观测");
        }
        StageInputs inputs;
        inputs.images = {frames.observations().front().image};
        return inputs;
    }
};

CameraObservation observation(CameraID camera, std::int64_t time) {
    return CameraObservation{
        camera, MediaTime::makeUnchecked(time, 90000, clocks::presentation),
        ImageSurface{}};
}

void testCompositionValidation() {
    Composition composition = makeComposition();
    CHECK(composition.validate().hasValue());

    // 输出格式尺寸与意图不一致时必须拒绝：让两者悄悄不同，成片会被裁剪或
    // 拉伸，而且没有任何地方会报错。
    Composition mismatched = composition;
    mismatched.output.format = makeTestImage(64, 64);
    CHECK(!mismatched.validate().hasValue());

    // reference 数值策略必须指定已验证的 profile，不能是"尽量准"。
    Composition unnamedReference = composition;
    unnamedReference.numerics.kind = NumericalPolicy::Kind::reference;
    CHECK(!unnamedReference.validate().hasValue());
    unnamedReference.numerics.referenceProfile = "studio1211.macos.arm64";
    CHECK(unnamedReference.validate().hasValue());

    // boundedError 必须带上界。**没有上界的"有界误差"比 native 更糟**：选它什么
    // 也不承诺，而这个词让人以为有。
    Composition unboundedError = composition;
    unboundedError.numerics.kind = NumericalPolicy::Kind::boundedError;
    CHECK(!unboundedError.validate().hasValue());
    unboundedError.numerics.envelope = ErrorEnvelope{};
    CHECK(unboundedError.validate().hasValue());
    // 两个字段都要有意义：0 ulp 等于"逐位相同"，那是 reference 的承诺，不是这条；
    // 比例为 0 同理。
    unboundedError.numerics.envelope = ErrorEnvelope{0U, 0.003};
    CHECK(!unboundedError.validate().hasValue());
    unboundedError.numerics.envelope = ErrorEnvelope{1U, 0.0};
    CHECK(!unboundedError.validate().hasValue());
    unboundedError.numerics.envelope = ErrorEnvelope{1U, 1.5};
    CHECK(!unboundedError.validate().hasValue());

    // native **不该**带这两样：带了说明调用方以为它有承诺。
    Composition confusedNative = composition;
    confusedNative.numerics.kind = NumericalPolicy::Kind::native;
    confusedNative.numerics.envelope = ErrorEnvelope{};
    CHECK(!confusedNative.validate().hasValue());
    Composition namedNative = composition;
    namedNative.numerics.referenceProfile = "studio1211.macos.arm64";
    CHECK(!namedNative.validate().hasValue());

    Composition noRecipe = composition;
    noRecipe.recipe = RecipeID{};
    CHECK(!noRecipe.validate().hasValue());
}

void testEndToEndMinimalLoop() {
    Fixture fixture;
    Context context = fixture.makeContext();
    auto prepared =
        context.prepare(makeAsset(), makeComposition(), makeGraph());
    CHECK(prepared.hasValue());
    if (!prepared) {
        std::cerr << context.lastFailure().summary << '\n';
        return;
    }
    // 计划已冻结：创建会话不会再失败于"缺能力"。
    CHECK(prepared.value().plan().stages().size() == 1);

    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;
    PanoramaSession& active = *session.value();
    CHECK(active.state() == SessionState::ready);
    CHECK(active.bindStage(StageID{1}, std::make_shared<CopyBinding>())
              .hasValue());

    constexpr int kFrames = 6;
    for (int frame = 0; frame < kFrames; ++frame) {
        const std::int64_t time = frame * 1800;
        // 解码乱序：右路先到。配对按时间而不是到达顺序。
        CHECK(active.submit(observation(kRight, time)).hasValue());
        auto tooEarly = active.tryReceive();
        CHECK(tooEarly.hasValue());
        if (tooEarly) CHECK(!tooEarly.value().has_value());

        CHECK(active.submit(observation(kLeft, time)).hasValue());
        auto received = active.tryReceive();
        CHECK(received.hasValue());
        if (received && received.value()) {
            // 帧序严格递增，输出描述来自计划的最后一个 stage。
            CHECK(received.value()->frame.sequence ==
                  static_cast<std::uint64_t>(frame));
            CHECK(received.value()->output.valid());
            CHECK(received.value()->output.descriptor().width == 128);
        } else {
            CHECK(false);
        }
    }
    CHECK(active.acceptedCount() == kFrames);
    CHECK(active.committedCount() == kFrames);

    CHECK(active.finish().hasValue());
    CHECK(active.state() == SessionState::completed);
    // 终态不可复用。
    CHECK(!active.submit(observation(kLeft, 99999)).hasValue());
}

void testMissingEyeAtEndOfStreamFails() {
    Fixture fixture;
    Context context = fixture.makeContext();
    auto prepared =
        context.prepare(makeAsset(), makeComposition(), makeGraph());
    CHECK(prepared.hasValue());
    if (!prepared) return;
    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;
    PanoramaSession& active = *session.value();

    CHECK(active.submit(observation(kRight, 0)).hasValue());
    // 只有一路：EOS 时必须报缺眼，而不是当作正常结束。
    auto ended = active.finish();
    CHECK(!ended.hasValue());
    if (!ended) CHECK(ended.error().code() == ErrorCode::invalidFormat);
}

// 没有绑定的会话不能交出结果。
//
// 这一条钉的是"`tryReceive()` 真的执行了计划"。它曾经不执行：分配一张面、
// 发布、提交，把**未初始化的字节**当结果返回——而会话的全部测试都过，因为
// 它们断言的是状态机。没有这条断言，退回那个行为不会被任何东西发现。
// 多输出的 stage，结果要**完整**交出去。
//
// `FrameResult::output` 只是第一张的便利入口；只交它就等于把 PanoRect 的另一只
// 眼默默扔掉——而 `output.valid()` 照样为真，没有任何断言会发现。
void testMultipleOutputsReachTheCaller() {
    Fixture fixture;
    Context context = fixture.makeContext();

    StageGraph graph;
    StageRequirement stage;
    stage.stage = StageID{1};
    stage.name = "two outputs";
    stage.capability = capabilities::computeProviding;
    stage.output = makeTestImage(128, 64);
    stage.outputCount = 2;
    ComputeRequest probe;
    probe.kernel = "test.two_outputs";
    probe.imageInputCount = 1;
    stage.computeProbe = probe;
    graph.stages.push_back(stage);

    auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
    CHECK(prepared.hasValue());
    if (!prepared) return;
    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;
    PanoramaSession& active = *session.value();
    CHECK(active.bindStage(StageID{1}, std::make_shared<CopyBinding>())
              .hasValue());

    CHECK(active.submit(observation(kLeft, 0)).hasValue());
    CHECK(active.submit(observation(kRight, 0)).hasValue());
    auto received = active.tryReceive();
    CHECK(received.hasValue());
    if (received && received.value()) {
        CHECK(received.value()->outputs.size() == 2);
        CHECK(received.value()->output.valid());
        // 便利入口指向的就是第一张，不是另造的一张。
        if (received.value()->outputs.size() == 2) {
            CHECK(received.value()->output.lease().descriptor().allocation ==
                  received.value()->outputs.front().lease().descriptor().allocation);
        }
    } else {
        CHECK(false);
    }
}

// 固定功能 2D 的形状约束由执行器把住。
void testImageStageShapeIsEnforced() {
    Fixture fixture;
    Context context = fixture.makeContext();

    // 一、声明两张输出：ImageProcessing 本来就是一张进一张出。
    //
    // **这是图的性质，所以在编译期就该失败**，而不是等到第一帧由执行器
    // 发现 provider 少还了租约——那时的诊断会指向 provider，而错的是图。
    {
        StageGraph graph = makeGraph();
        graph.stages.front().outputCount = 2;
        auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
        CHECK(!prepared);
        if (!prepared) {
            CHECK(prepared.error().code() == ErrorCode::invalidArgument);
        }
    }

    // 二、绑定给两张输入：同样是一张进。
    {
        class TwoInputBinding : public StageBinding {
        public:
            Result<StageInputs> bind(const FrameSet& frames,
                                     const StageOutputs&) override {
                StageInputs inputs;
                inputs.images = {frames.observations().front().image,
                                 frames.observations().back().image};
                return inputs;
            }
        };
        auto prepared =
            context.prepare(makeAsset(), makeComposition(), makeGraph());
        if (prepared) {
            auto session = prepared.value().makeFrameSession();
            if (session) {
                PanoramaSession& active = *session.value();
                (void)active.bindStage(StageID{1},
                                       std::make_shared<TwoInputBinding>());
                CHECK(active.submit(observation(kLeft, 0)).hasValue());
                CHECK(active.submit(observation(kRight, 0)).hasValue());
                CHECK(!active.tryReceive());
            }
        }
    }

    // 三、没有探针：编译期没问过候选，执行必须拒绝。
    {
        StageGraph graph = makeGraph();
        graph.stages.front().imageProbe.reset();
        auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
        CHECK(prepared.hasValue());
        if (prepared) {
            auto session = prepared.value().makeFrameSession();
            if (session) {
                PanoramaSession& active = *session.value();
                (void)active.bindStage(StageID{1},
                                       std::make_shared<CopyBinding>());
                CHECK(active.submit(observation(kLeft, 0)).hasValue());
                CHECK(active.submit(observation(kRight, 0)).hasValue());
                auto received = active.tryReceive();
                CHECK(!received);
                if (!received) {
                    CHECK(received.error().code() == ErrorCode::notReady);
                }
            }
        }
    }
}

// 会话的两条输入口由**计划**决定，不是两套并行 API。
//
// 这是 ROADMAP §7 的 0.5：`PanoramaSession` 的边界包含编解码，但走哪条口由已
// 冻结的计划挑。走错口不是运行时惊喜——编译完计划的那一刻答案就有了。
void testTheInputMouthIsChosenByThePlan() {
    Fixture fixture;
    Context context = fixture.makeContext();

    // 一、不含解码 stage 的计划：收已解码的观测，拒绝编码样本。
    {
        auto prepared =
            context.prepare(makeAsset(), makeComposition(), makeGraph());
        CHECK(prepared.hasValue());
        if (!prepared) return;
        auto session = prepared.value().makeFrameSession();
        if (!session) return;
        PanoramaSession& active = *session.value();
        CHECK(!active.decodesInput());

        VideoDecoderRequest request;
        request.codec = "test.echo";
        // 不从解码开始的计划里开解码器是没有意义的，如实拒绝。
        CHECK(!active.openDecoder(kLeft, request));
        auto wrongMouth = active.submit(kLeft, EncodedSample{});
        CHECK(!wrongMouth);
        if (!wrongMouth) {
            // **理由要说清是"走错口了"。** 去掉那条判断的话，它会落到
            // "这一路还没开解码器"（notReady）——而那是误导：这个计划里
            // 根本开不了解码器。
            CHECK(wrongMouth.error().code() == ErrorCode::invalidArgument);
        }
        // 这一条是它该收的。
        CHECK(active.submit(observation(kLeft, 0)).hasValue());
    }

    // 二、含解码 stage 的计划：收编码样本，拒绝已解码的观测。
    {
        StageGraph graph;
        StageRequirement decode;
        decode.stage = StageID{1};
        decode.name = "decode";
        decode.capability = capabilities::videoDecoding;
        decode.output = makeTestImage(128, 64);
        graph.stages.push_back(decode);
        StageRequirement render;
        render.stage = StageID{2};
        render.name = "render";
        render.capability = capabilities::imageProcessing;
        render.output = makeTestImage(128, 64);
        ImageOperationRequest probe;
        probe.operation = ImageOperation::copy;
        probe.source = makeTestImage(128, 64);
        render.imageProbe = probe;
        graph.stages.push_back(render);

        auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
        CHECK(prepared.hasValue());
        if (!prepared) return;
        auto session = prepared.value().makeFrameSession();
        if (!session) return;
        PanoramaSession& active = *session.value();
        CHECK(active.decodesInput());

        // **没开解码器就交样本要失败。** 会话不替调用方猜用哪份参数集。
        CHECK(!active.submit(kLeft, EncodedSample{}));
        // 已解码的观测这条口是关着的：直接交会绕过计划里的解码 stage，
        // 而策略只管得着计划里的东西。
        CHECK(!active.submit(observation(kLeft, 0)));

        VideoDecoderRequest wrong;
        wrong.codec = "test.unknown";
        // 计划选定的 provider 不接这份请求时如实拒绝，不换一个顶上。
        // （拒绝来自工厂本身——会话不再多问一遍 supports，那只会让同一个
        // 拒绝有两种措辞。）
        CHECK(!active.openDecoder(kLeft, wrong));

        VideoDecoderRequest request;
        request.codec = "test.echo";
        CHECK(active.openDecoder(kLeft, request).hasValue());
        // 重复开一路会把上一路的在途状态丢掉而不报错。
        CHECK(!active.openDecoder(kLeft, request));
        CHECK(active.openDecoder(kRight, request).hasValue());
        // **每条流一个。** 共用一个会把两条流的重排序缓冲混在一起。
        CHECK(fixture.decoderFactory->openedCount() == 2);

        CHECK(active.submit(kLeft, EncodedSample{}).hasValue());
        CHECK(active.submit(kRight, EncodedSample{}).hasValue());

        // 背压要原样透出去，不在这一层攒着。替身有 3 个输入槽位。
        //
        // **先断言它失败，再断言理由。** 第一版写成了
        // `if (!blocked) { CHECK(code == wouldBlock); }`——那条断言被它自己
        // 要检验的条件守着：吞掉背压的话 blocked 有值，整个 if 都不进，
        // 于是什么都没验到。
        (void)active.submit(kLeft, EncodedSample{});
        (void)active.submit(kLeft, EncodedSample{});
        auto blocked = active.submit(kLeft, EncodedSample{});
        CHECK(!blocked);
        if (!blocked) {
            CHECK(blocked.error().code() == ErrorCode::wouldBlock);
        }
    }
}

// 输出口同理：计划以编码结束时交出的是**编码样本**，不是拼好的帧。
//
// 这是 §7 的 0.5 的另一半。与输入口一样，它不是两套并行的 API：走错口拿到的是
// 一条说得清的错误，而不是一份绕过了计划里编码 stage 的输出——策略（禁用、偏好、
// 拒绝主机搬运）恰恰只管得着计划里的东西。
void testBoundedDecodePipeline() {
    for (int scenario = 0; scenario < 5; ++scenario) {
        Fixture fixture;
        auto control = std::make_shared<DecoderControl>();
        control->hold = scenario == 0;
        fixture.decoderFactory->control = control;
        auto context = fixture.makeContext();
        auto graph = makeGraph();
        graph.stages.front().stage = StageID{2};
        StageRequirement decode;
        decode.stage = StageID{1};
        decode.name = "decode";
        decode.capability = capabilities::videoDecoding;
        decode.output = makeTestImage(128, 64);
        graph.stages.insert(graph.stages.begin(), decode);
        auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
        CHECK(prepared.hasValue());
        if (!prepared) continue;
        auto session = prepared.value().makeFrameSession();
        CHECK(session.hasValue());
        if (!session) continue;
        auto& active = *session.value();
        CHECK(!active.enableDecodePipeline());
        VideoDecoderRequest request;
        request.codec = "test.echo";
        CHECK(active.openDecoder(kLeft, request).hasValue());
        CHECK(active.openDecoder(kRight, request).hasValue());
        CHECK(active.bindStage(StageID{2}, std::make_shared<CopyBinding>()).hasValue());
        CHECK(active.enableDecodePipeline().hasValue());
        CHECK(!active.enableDecodePipeline());
        CHECK(!active.openDecoder(CameraID{3}, request));
        CHECK(!active.submit(observation(kLeft, 0)));
        EncodedSample oversized;
        oversized.data.resize(32U * 1024U * 1024U + 1U);
        auto rejected = active.submit(kLeft, std::move(oversized));
        CHECK(!rejected && rejected.error().code() == ErrorCode::insufficientMemory);

        if (scenario == 0) {
            CHECK(active.submit(kLeft, EncodedSample{}).hasValue());
            CHECK(control->awaitCalls(1)); // worker holds one packet; exactly four queue slots remain
            for (auto camera : {kRight, kLeft, kRight, kLeft})
                CHECK(active.submit(camera, EncodedSample{}).hasValue());
            auto full = active.submit(kRight, EncodedSample{});
            CHECK(!full && full.error().code() == ErrorCode::wouldBlock);
            control->release();
            CHECK(control->awaitCalls(5));
            CHECK(active.submit(kRight, EncodedSample{}).hasValue());
            // The worker blocks publishing its third pair. finish must consume
            // before joining, preserve all frames and leave their timestamps intact.
            CHECK(active.finish().hasValue());
            for (std::uint64_t index = 0; index < 3; ++index) {
                auto frame = active.tryReceive();
                CHECK(frame.hasValue() && frame.value().has_value());
                if (frame && frame.value()) {
                    CHECK(frame.value()->frame.sequence == index);
                    CHECK(frame.value()->presentationTime.value() == static_cast<std::int64_t>(index * 1800));
                }
            }
            CHECK(active.committedCount() == 3);
            CHECK(active.state() == SessionState::completed);
            CHECK(!active.submit(kLeft, EncodedSample{}));
        } else if (scenario == 1) {
            // No output consumer: cancellation must wake a producer blocked on a
            // full frame queue, then join it before releasing the session.
            for (int index = 0; index < 6; ++index) {
                for (int retry = 0; retry < 2000; ++retry) {
                    auto status = active.submit(index % 2 ? kRight : kLeft, EncodedSample{});
                    if (status) break;
                    CHECK(status.error().code() == ErrorCode::wouldBlock);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            CHECK(control->awaitCalls(6));
            CHECK(active.cancel().hasValue());
            CHECK(active.state() == SessionState::cancelled);
            CHECK(!active.submit(kLeft, EncodedSample{}));
        } else if (scenario == 2 || scenario == 4) {
            EncodedSample bad; bad.data = {static_cast<std::uint8_t>(scenario == 2 ? 255 : 254)};
            CHECK(active.submit(kLeft, std::move(bad)).hasValue());
            auto status = active.finish();
            CHECK(!status && status.error().code() == (scenario == 2 ? ErrorCode::ioError : ErrorCode::internalError));
        } else {
            CHECK(active.submit(kLeft, EncodedSample{}).hasValue());
            auto status = active.finish();
            CHECK(!status && status.error().code() == ErrorCode::invalidFormat);
        }
        CHECK(control->worker != std::this_thread::get_id());
    }
}

void testInferencePrefetchLifecycle() {
    struct Token : InferencePreparation {
        std::atomic<int>* live;
        explicit Token(std::atomic<int>* n):live(n){++*live;}
        ~Token(){--*live;}
    };
    struct Model : InferenceProviding {
        std::atomic<int> live{0}; bool fail=false;
        bool supports(const InferenceRequest&) const override {return true;}
        bool supportsPreparation(const InferenceRequest&) const override {return true;}
        Result<std::unique_ptr<InferencePreparation>> prepare(const InferenceRequest&,std::span<const ImageSurface>) override {
            if(fail)return makeError(domain::kit,ErrorCode::ioError,"injected prepare failure");
            return std::unique_ptr<InferencePreparation>(new Token(&live));
        }
        Result<std::vector<ResourceLease>> submit(const InferenceRequest&,std::span<const ImageSurface>,std::span<WritableLease>) override {
            return makeError(domain::kit,ErrorCode::internalError,"preparation bypassed");
        }
        Result<std::vector<ResourceLease>> submitPrepared(const InferenceRequest&,std::span<const ImageSurface>,std::span<WritableLease> outputs,std::unique_ptr<InferencePreparation> token) override {
            if(!dynamic_cast<Token*>(token.get()))return makeError(domain::kit,ErrorCode::invalidArgument,"missing token");
            std::vector<ResourceLease> result;
            for(auto& output:outputs){auto lease=std::move(output).publish(immediateCompletion());if(!lease)return lease.error();result.push_back(std::move(lease).value());}return result;
        }
    };
    for(int scenario=0;scenario<4;++scenario) {
        Fixture fixture;auto control=std::make_shared<DecoderControl>();fixture.decoderFactory->control=control;
        auto model=std::make_shared<Model>();model->fail=scenario==2;
        CHECK(fixture.registry.add<InferenceProviding>("prefetch.model",kDevice,model));
        auto graph=makeGraph();auto& inference=graph.stages.front();inference.stage=StageID{2};
        inference.capability=capabilities::inferenceProviding;inference.imageProbe.reset();
        InferenceRequest probe;probe.model="prefetch";probe.input=makeTestImage(128,64);probe.output=probe.input;inference.inferenceProbe=probe;
        StageRequirement decode;decode.stage=StageID{1};decode.name="decode";decode.capability=capabilities::videoDecoding;decode.output=probe.input;
        graph.stages.insert(graph.stages.begin(),decode);
        auto context=fixture.makeContext();auto prepared=context.prepare(makeAsset(),makeComposition(),graph);CHECK(prepared);if(!prepared)continue;
        auto session=prepared.value().makeFrameSession();CHECK(session);if(!session)continue;auto& active=*session.value();
        VideoDecoderRequest request;request.codec="test.echo";
        CHECK(active.openDecoder(kLeft,request));CHECK(active.openDecoder(kRight,request));
        CHECK(active.bindStage(StageID{2},std::make_shared<CopyBinding>()));
        CHECK(active.enableInferencePrefetch());CHECK(!active.enableInferencePrefetch());CHECK(active.enableDecodePipeline());
        for(auto camera:{kLeft,kRight,kLeft,kRight})CHECK(active.submit(camera,EncodedSample{}));
        if(scenario==0) {
            CHECK(active.finish());CHECK(active.committedCount()==2);
            for(unsigned i=0;i<2;++i){auto result=active.tryReceive();CHECK(result&&result.value());if(result&&result.value())CHECK(result.value()->frame.sequence==i);}
        } else if(scenario==2) {
            auto status=active.finish();CHECK(!status&&status.error().code()==ErrorCode::ioError);
        } else {
            CHECK(control->awaitCalls(4));
            if(scenario==1)CHECK(active.cancel());else session.value().reset();
        }
        CHECK(model->live==0);
    }
}

void testTheOutputMouthIsChosenByThePlan() {
    Fixture fixture;
    Context context = fixture.makeContext();

    // 一、不含编码 stage 的计划：交出帧，拒绝取样本。
    {
        auto prepared =
            context.prepare(makeAsset(), makeComposition(), makeGraph());
        CHECK(prepared.hasValue());
        if (!prepared) return;
        auto session = prepared.value().makeFrameSession();
        if (!session) return;
        PanoramaSession& active = *session.value();
        CHECK(!active.encodesOutput());
        VideoEncoderRequest request;
        request.codec = "test.echo";
        request.input = makeTestImage(128, 64);
        CHECK(!active.openEncoder(request));
        auto wrongMouth = active.tryReceiveSample();
        CHECK(!wrongMouth);
        if (!wrongMouth) {
            CHECK(wrongMouth.error().code() == ErrorCode::invalidArgument);
        }
    }

    // 二、以编码结束的计划。
    {
        StageGraph graph;
        StageRequirement render;
        render.stage = StageID{1};
        render.name = "render";
        render.capability = capabilities::imageProcessing;
        render.output = makeTestImage(128, 64);
        ImageOperationRequest probe;
        probe.operation = ImageOperation::copy;
        probe.source = makeTestImage(128, 64);
        render.imageProbe = probe;
        graph.stages.push_back(render);
        StageRequirement encode;
        encode.stage = StageID{2};
        encode.name = "encode";
        encode.capability = capabilities::videoEncoding;
        encode.output = makeTestImage(128, 64);
        graph.stages.push_back(encode);

        auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
        CHECK(prepared.hasValue());
        if (!prepared) return;
        auto session = prepared.value().makeFrameSession();
        if (!session) return;
        PanoramaSession& active = *session.value();
        CHECK(active.encodesOutput());
        // 拼好的帧这条口是关着的。
        CHECK(!active.tryReceive());

        // **没开编码器就取样本要失败。** 会话不替调用方猜码率与 GOP。
        auto unopened = active.tryReceiveSample();
        CHECK(!unopened);
        if (!unopened) CHECK(unopened.error().code() == ErrorCode::notReady);

        VideoEncoderRequest wrong;
        wrong.codec = "test.unknown";
        wrong.input = makeTestImage(128, 64);
        CHECK(!active.openEncoder(wrong));

        VideoEncoderRequest request;
        request.codec = "test.echo";
        request.input = makeTestImage(128, 64);
        CHECK(active.openEncoder(request).hasValue());
        // 重复开会把在途的重排序状态丢掉而不报错。
        CHECK(!active.openEncoder(request));
        CHECK(fixture.encoderFactory->openedCount() == 1);

        CHECK(active.bindStage(StageID{1}, std::make_shared<CopyBinding>())
                  .hasValue());

        // 还没有配好对的帧时，取样本给的是 nullopt，不是错误。
        auto idle = active.tryReceiveSample();
        CHECK(idle.hasValue());
        if (idle) CHECK(!idle.value());

        // 一帧进、一个样本出。
        const MediaTime expected =
            MediaTime::makeUnchecked(2, 90000, clocks::presentation);
        CHECK(active.submit(observation(kLeft, 2)).hasValue());
        CHECK(active.submit(observation(kRight, 2)).hasValue());
        auto sample = active.tryReceiveSample();
        CHECK(sample.hasValue());
        if (sample && sample.value()) {
            CHECK(!sample.value()->data.empty());
            // **时间没在中途丢掉。** MediaTime 没有 operator==：不同时基的
            // 相等要先换算，而换算可能失败，所以比较是一个可失败的操作。
            auto same = equals(sample.value()->presentationTime, expected);
            CHECK(same.hasValue());
            if (same) CHECK(same.value());
            // 第一个样本是同步帧，同步帧上带配置。
            CHECK(sample.value()->keyframe);
            CHECK(sample.value()->decoderConfiguration.has_value());
        } else {
            CHECK(false);
        }
        CHECK(active.committedCount() == 1);

        // ---- 背压：编码器满了时那一帧不能被丢掉 ----
        //
        // 替身每第三次提交拒收一次。被拒的那一帧**已经跑过了**：丢掉是白跑
        // 一整帧，重跑会让有跨帧状态的 provider 多走一次历史。所以下面断言
        // 接收数与交付数相等——既不能丢，也不能把同一帧交两次。
        for (int index = 3; index <= 5; ++index) {
            CHECK(active.submit(observation(kLeft, index)).hasValue());
            CHECK(active.submit(observation(kRight, index)).hasValue());
        }
        std::size_t collected = 0;
        for (int attempt = 0; attempt < 8; ++attempt) {
            auto next = active.tryReceiveSample();
            CHECK(next.hasValue());
            if (!next) break;
            if (next.value()) ++collected;
        }
        // 攒下来的帧数与编码器接收的数量必须对得上：会话不能在背压时把帧
        // 悄悄丢掉，也不能把同一帧交两次。
        CHECK(fixture.encoderFactory->last() != nullptr);
        if (fixture.encoderFactory->last() != nullptr) {
            CHECK(fixture.encoderFactory->last()->acceptedCount() ==
                  fixture.encoderFactory->last()->deliveredCount());
        }
        CHECK(collected >= 1U);

        // ---- finish 要把编码器也排空 ----
        //
        // 不排空的话重排序窗口里的最后几帧会丢，而那不会报错。
        CHECK(active.finish().hasValue());
        CHECK(active.state() == SessionState::completed);
        if (fixture.encoderFactory->last() != nullptr) {
            CHECK(fixture.encoderFactory->last()->deliveredCount() ==
                  fixture.encoderFactory->last()->acceptedCount());
            // 四帧全都被交过。少一帧说明排空漏了重排序窗口。
            CHECK(fixture.encoderFactory->last()->acceptedCount() == 4U);
        }
    }
}

void testUnboundSessionCannotProduceAFrame() {
    Fixture fixture;
    Context context = fixture.makeContext();
    auto prepared =
        context.prepare(makeAsset(), makeComposition(), makeGraph());
    CHECK(prepared.hasValue());
    if (!prepared) return;
    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;
    PanoramaSession& active = *session.value();
    // 故意不 bindStage。

    CHECK(active.submit(observation(kLeft, 0)).hasValue());
    CHECK(active.submit(observation(kRight, 0)).hasValue());
    auto received = active.tryReceive();
    CHECK(!received);
    if (!received) CHECK(received.error().code() == ErrorCode::notReady);
    // 失败后会话停止推进，和其它失败路径一致。
    CHECK(active.state() == SessionState::failing);
    CHECK(active.committedCount() == 0);
}

void testBudgetExhaustionIsReported() {
    // 预算只够一帧输出面。第二帧必须如实报告预算不足，
    // 而不是绕过预算继续分配。
    const std::uint64_t frameBytes = 128ULL * 64ULL * 4ULL;
    Fixture fixture{frameBytes};
    Context context = fixture.makeContext();
    auto prepared =
        context.prepare(makeAsset(), makeComposition(), makeGraph());
    CHECK(prepared.hasValue());
    if (!prepared) return;
    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;
    PanoramaSession& active = *session.value();
    CHECK(active.bindStage(StageID{1}, std::make_shared<CopyBinding>())
              .hasValue());

    CHECK(active.submit(observation(kLeft, 0)).hasValue());
    CHECK(active.submit(observation(kRight, 0)).hasValue());
    auto first = active.tryReceive();
    CHECK(first.hasValue() && first.value().has_value());

    CHECK(active.submit(observation(kLeft, 1800)).hasValue());
    CHECK(active.submit(observation(kRight, 1800)).hasValue());
    auto second = active.tryReceive();
    CHECK(!second);
    if (!second) {
        CHECK(second.error().code() == ErrorCode::insufficientMemory);
    }
    // 失败后会话停止推进。
    CHECK(active.state() == SessionState::failing);
}

void testDeviceLossStopsTheSession() {
    Fixture fixture;
    Context context = fixture.makeContext();
    auto prepared =
        context.prepare(makeAsset(), makeComposition(), makeGraph());
    CHECK(prepared.hasValue());
    if (!prepared) return;
    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;

    fixture.services->loseDevice();
    auto rejected = session.value()->submit(observation(kLeft, 0));
    CHECK(!rejected.hasValue());
    if (!rejected) CHECK(rejected.error().code() == ErrorCode::deviceLost);
    // 设备丢失后也不能再创建新会话。
    CHECK(!prepared.value().makeFrameSession());
}

void testPrepareExplainsMissingCapability() {
    Fixture fixture;
    // 计划需要**推理**能力，但没有注册任何推理 provider。
    //
    // 这里原先用的是编码能力。夹具后来注册了一个编码工厂（输出口那半的用例
    // 要它），于是这条"缺能力"就不再缺了——而它照样会通过，因为 prepare 失败
    // 的原因换成了别的。用一个夹具里确实没有的能力，这条才验的是它要验的事。
    StageGraph graph = makeGraph();
    StageRequirement infer;
    infer.stage = StageID{2};
    infer.name = "infer";
    infer.capability = capabilities::inferenceProviding;
    infer.output = makeTestImage(128, 64);
    graph.stages.push_back(infer);

    Context context = fixture.makeContext();
    auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
    CHECK(!prepared);
    // 诊断要说明是哪个 stage 缺什么，而不是一个空指针或泛泛的失败。
    const PlanFailure& failure = context.lastFailure();
    CHECK(failure.report.missing.size() == 1);
    if (!failure.report.missing.empty()) {
        CHECK(failure.report.missing.front().stage == StageID{2});
        CHECK(failure.report.missing.front().capability ==
              capabilities::inferenceProviding);
    }
}

void testCancellation() {
    Fixture fixture;
    Context context = fixture.makeContext();
    auto prepared =
        context.prepare(makeAsset(), makeComposition(), makeGraph());
    CHECK(prepared.hasValue());
    if (!prepared) return;
    auto session = prepared.value().makeFrameSession();
    CHECK(session.hasValue());
    if (!session) return;
    PanoramaSession& active = *session.value();
    CHECK(active.bindStage(StageID{1}, std::make_shared<CopyBinding>())
              .hasValue());

    CHECK(active.submit(observation(kLeft, 0)).hasValue());
    CHECK(active.submit(observation(kRight, 0)).hasValue());
    CHECK(active.cancel().hasValue());
    CHECK(active.state() == SessionState::cancelled);
    CHECK(!active.submit(observation(kLeft, 1800)).hasValue());
}

}  // namespace

int main() {
    testCompositionValidation();
    testEndToEndMinimalLoop();
    testMissingEyeAtEndOfStreamFails();
    testTheInputMouthIsChosenByThePlan();
    testBoundedDecodePipeline();
    testInferencePrefetchLifecycle();
    testTheOutputMouthIsChosenByThePlan();
    testMultipleOutputsReachTheCaller();
    testImageStageShapeIsEnforced();
    testUnboundSessionCannotProduceAFrame();
    testBudgetExhaustionIsReported();
    testDeviceLossStopsTheSession();
    testPrepareExplainsMissingCapability();
    testCancellation();

    if (failures != 0) {
        std::cerr << failures << " kit assertion(s) failed\n";
        return 1;
    }
    std::cout << "PanoKit end-to-end minimal loop passed\n";
    return 0;
}
