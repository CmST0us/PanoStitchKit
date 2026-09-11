// 端到端最小闭环。
//
// 这是新架构第一次把各层串起来跑：Context 编译计划 → PreparedComposition
// 创建会话 → 按 CameraID 提交观测 → FrameJoiner 配对 → SessionCoordinator
// 校验帧序 → 从设备预算取输出面 → 按帧序提交 → drain 到 completed。
//
// 全程只用替身 provider，没有任何硬件依赖。

#include <iostream>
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
        pool = FakeResourcePool::make(kDeviceShared,
                                      Access::deviceRead | Access::deviceWrite);
        services = std::make_shared<FakeDeviceServices>(pool, budgetBytes, 4);
    }

    Context makeContext() {
        return Context{catalog, registry, interop, services};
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
                             std::span<const ImageSurface>) override {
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
                                     std::span<const ImageSurface>) override {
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
    // 计划需要编码能力，但没有注册任何编码器。
    StageGraph graph = makeGraph();
    StageRequirement encode;
    encode.stage = StageID{2};
    encode.name = "encode";
    encode.capability = capabilities::videoEncoding;
    encode.output = makeTestImage(128, 64);
    graph.stages.push_back(encode);

    Context context = fixture.makeContext();
    auto prepared = context.prepare(makeAsset(), makeComposition(), graph);
    CHECK(!prepared);
    // 诊断要说明是哪个 stage 缺什么，而不是一个空指针或泛泛的失败。
    const PlanFailure& failure = context.lastFailure();
    CHECK(failure.report.missing.size() == 1);
    if (!failure.report.missing.empty()) {
        CHECK(failure.report.missing.front().stage == StageID{2});
        CHECK(failure.report.missing.front().capability ==
              capabilities::videoEncoding);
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
