// 计划编译契约：缺能力给出可执行诊断、策略只筛选不放宽、传输显式计量、
// 预算超限给出最小需求、同输入同指纹。

#include <iostream>

#include "pano/runtime/plan_compiler.hpp"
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

constexpr BackendDeviceID kGpu{10};
constexpr BackendDeviceID kHost{20};

class NoopImageProcessing : public ImageProcessing {
public:
    bool supports(const ImageOperationRequest&) const override { return true; }
    Result<ResourceLease> submit(const ImageOperationRequest&, const ImageSurface&,
                                 WritableLease destination) override {
        // 发布是 submit 的一部分：写租约进来，只读租约出去。
        return std::move(destination).publish(immediateCompletion());
    }
};

// 什么请求都接。用它构造多输出的 stage——固定功能 2D 是单输入单输出，
// 编译器现在会直接拒绝多输出的 imageProcessing 图（那是图的性质）。
class AnyCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest&) const override { return true; }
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

class NoopEncoder : public VideoEncoding {
public:
    Result<SubmitOutcome> submit(TimedPicture) override {
        return SubmitOutcome::accepted;
    }
    Result<ReceiveOutcome> receive(EncodedSample*) override {
        return ReceiveOutcome::notReady;
    }
    Status drain() override { return success(); }
    Result<ImageDescriptor> acceptedInputFormat() const override {
        return makeTestImage(64, 64);
    }
};

// 注册的是**工厂**，不是编码器本身——编码器每一路一个。
class NoopEncoderFactory : public VideoEncoderFactory {
public:
    bool supports(const VideoEncoderRequest&) const override { return true; }
    Result<std::unique_ptr<VideoEncoding>> open(
        const VideoEncoderRequest&) override {
        return std::unique_ptr<VideoEncoding>{new NoopEncoder{}};
    }
};

DeviceCatalog makeCatalog() {
    DeviceCatalog catalog;
    DeviceDescriptor gpu;
    gpu.physical = PhysicalDeviceID{1};
    gpu.backend = kGpu;
    gpu.name = "Fake GPU";
    gpu.domains = {kDeviceShared};
    (void)catalog.add(gpu);

    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{2};
    host.backend = kHost;
    host.name = "Host CPU";
    host.domains = {domains::host};
    (void)catalog.add(host);
    return catalog;
}

StageGraph makeGraph(bool requireAcceleration = false) {
    StageGraph graph;
    StageRequirement project;
    project.stage = StageID{1};
    project.name = "projection";
    project.capability = capabilities::imageProcessing;
    project.output = makeTestImage(64, 64);
    project.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(project);

    StageRequirement encode;
    encode.stage = StageID{2};
    encode.name = "encode";
    encode.capability = capabilities::videoEncoding;
    encode.output = makeTestImage(64, 64);
    graph.stages.push_back(encode);
    return graph;
}

void testMissingCapabilityIsExplained() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    // 没有任何编码器：诊断要说明是哪个 stage 缺哪项能力，而不是一句
    // "不支持"。
    auto plan = compiler.compile(makeGraph(), ExecutionPolicy{});
    CHECK(!plan);
    if (!plan) {
        CHECK(plan.error().code() == ErrorCode::unsupportedCombination);
        CHECK(plan.error().stage().has_value());
        if (plan.error().stage()) CHECK(*plan.error().stage() == StageID{2});
    }
    const PlanFailure& failure = compiler.lastFailure();
    CHECK(failure.report.missing.size() == 1);
    if (!failure.report.missing.empty()) {
        CHECK(failure.report.missing.front().capability ==
              capabilities::videoEncoding);
        CHECK(failure.report.missing.front().requirement == "encode");
    }
}

void testCompilesWhenEverythingIsAvailable() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.gpu.encode", kGpu,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    auto plan = compiler.compile(makeGraph(), ExecutionPolicy{});
    CHECK(plan.hasValue());
    if (!plan) return;
    CHECK(plan.value().stages().size() == 2);
    CHECK(plan.value().transfers().size() == 1);
    // 两个 stage 都在同一资源域：原生共享，零传输。
    CHECK(plan.value().transfers().front().kind == InteropKind::nativeShare);
    CHECK(plan.value().hostTransferBytes() == 0);
    CHECK(plan.value().deviceCopyBytes() == 0);
    CHECK(plan.value().reservedBytes() == 64 * 64 * 4 * 2);

    const std::string described = plan.value().describe();
    CHECK(described.find("fake.gpu.image") != std::string::npos);
    CHECK(described.find("accelerated") != std::string::npos);
    // 计划不谎报性能：它没测过。
    CHECK(described.find("not measured") != std::string::npos);
}

void testHostTransferRequiresPolicy() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    // 投影在 GPU 上，编码在 host 上：两个资源域之间没有登记过的边。
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.host.encode", kHost,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    // 默认禁止主机传输：必须失败，而不是悄悄插一次 readback。
    ExecutionPolicy strict;
    strict.allowHostTransfer = false;
    auto refused = compiler.compile(makeGraph(), strict);
    CHECK(!refused);
    if (!refused) {
        CHECK(refused.error().code() == ErrorCode::incompatibleSurface);
    }

    // 允许之后才编译成功，并且这次传输必须出现在计划里、被计量。
    ExecutionPolicy permissive;
    permissive.allowHostTransfer = true;
    auto plan = compiler.compile(makeGraph(), permissive);
    CHECK(plan.hasValue());
    if (plan) {
        CHECK(plan.value().transfers().size() == 1);
        CHECK(plan.value().transfers().front().kind ==
              InteropKind::hostTransfer);
        CHECK(plan.value().hasHostTransfer());
        CHECK(plan.value().hostTransferBytes() == 64 * 64 * 4);
        // 主机传输与设备内复制是不同的结论，分别报告。
        CHECK(plan.value().deviceCopyBytes() == 0);
    }

    // **一条边上搬的是上一步的全部输出，不是一张。**
    //
    // 协商只回答"这种面能不能从这个域到那个域、一张多少字节"——张数是计划的知识。
    // 产品链上的 PanoRect 是双 MRT，所以这条边原先记的是真实字节数的一半；预算
    // 偏小不会报错，只会让一条其实超预算的计划通过。
    // 双输出的那一步必须是 compute：固定功能 2D 是一张进一张出，编译器会直接
    // 拒绝多输出的 imageProcessing 图（那是图的性质，上面另有一条守着）。
    (void)registry.add<ComputeProviding>("fake.gpu.compute", kGpu,
                                         std::make_shared<AnyCompute>());
    const CapabilityGraph withCompute{catalog, registry};
    PlanCompiler computeCompiler{catalog, withCompute, interop};
    StageGraph twoOutputs;
    StageRequirement produce;
    produce.stage = StageID{1};
    produce.name = "two outputs";
    produce.capability = capabilities::computeProviding;
    produce.output = makeTestImage(64, 64);
    produce.outputCount = 2;
    produce.computeProbe = ComputeRequest{};
    twoOutputs.stages.push_back(produce);
    StageRequirement consume;
    consume.stage = StageID{2};
    consume.name = "encode";
    consume.capability = capabilities::videoEncoding;
    consume.output = makeTestImage(64, 64);
    twoOutputs.stages.push_back(consume);
    auto doubled = computeCompiler.compile(twoOutputs, permissive);
    StageGraph oneOutput = twoOutputs;
    oneOutput.stages.front().outputCount = 1;
    auto single = computeCompiler.compile(oneOutput, permissive);
    CHECK(doubled.hasValue());
    CHECK(single.hasValue());
    if (doubled && single) {
        CHECK(doubled.value().transfers().size() == 1);
        CHECK(doubled.value().hostTransferBytes() ==
              single.value().hostTransferBytes() * 2);
        // 非空性守卫：单张那一条不能是 0，否则"乘二"由 0 == 0 平凡满足。
        CHECK(single.value().hostTransferBytes() != 0);
    }
}

void testStrictAccelerationRefusesSoftware() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    // 只有 host 上的实现。
    (void)registry.add<ImageProcessing>("fake.host.image", kHost,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.host.encode", kHost,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    // 允许软件替代时可以编译。
    CHECK(compiler.compile(makeGraph(), ExecutionPolicy{}).hasValue());

    // 该 stage 要求加速：必须失败，而不是降级后仍报告成功。
    auto strict = compiler.compile(makeGraph(true), ExecutionPolicy{});
    CHECK(!strict);
    CHECK(!compiler.lastFailure().report.excluded.empty());
    if (!compiler.lastFailure().report.excluded.empty()) {
        CHECK(compiler.lastFailure().report.excluded.front().reason.find(
                  "host") != std::string::npos);
    }

    // 整体禁止软件替代同样失败。
    ExecutionPolicy hardware_only;
    hardware_only.allowSoftwareFallback = false;
    CHECK(!compiler.compile(makeGraph(), hardware_only));
}

void testSoftwareIsVisibleInThePlan() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.host.image", kHost,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.host.encode", kHost,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    auto plan = compiler.compile(makeGraph(), ExecutionPolicy{});
    CHECK(plan.hasValue());
    if (plan) {
        // 软件替代必须能被看见，不能只在成片里体现为"慢一点"。
        for (const PlannedStage& stage : plan.value().stages()) {
            CHECK(!stage.accelerated);
        }
        CHECK(plan.value().describe().find("software") != std::string::npos);
    }
}

void testPreferredDeviceOnlySelectsAmongLegalCandidates() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    auto image = std::make_shared<NoopImageProcessing>();
    (void)registry.add<ImageProcessing>("fake.image", kGpu, image);
    (void)registry.add<ImageProcessing>("fake.image", kHost, image);
    (void)registry.add<VideoEncoderFactory>("fake.host.encode", kHost,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    interop.allowDeviceCopy(kDeviceShared, domains::host);
    PlanCompiler compiler{catalog, graph, interop};

    ExecutionPolicy prefer_host;
    prefer_host.preferredDevice = kHost;
    auto plan = compiler.compile(makeGraph(), prefer_host);
    CHECK(plan.hasValue());
    if (plan) {
        CHECK(plan.value().stages().front().device == kHost);
        // 偏好只是在合法候选里挑选，它没有放宽任何硬约束。
        CHECK(plan.value().transfers().front().kind ==
              InteropKind::nativeShare);
    }

    // 没有偏好时优先加速实现，此时需要一条 GPU → host 的边。
    auto accelerated = compiler.compile(makeGraph(), ExecutionPolicy{});
    CHECK(accelerated.hasValue());
    if (accelerated) {
        CHECK(accelerated.value().stages().front().device == kGpu);
        CHECK(accelerated.value().transfers().front().kind ==
              InteropKind::deviceCopy);
        CHECK(accelerated.value().deviceCopyBytes() == 64 * 64 * 4);
    }
}

void testBudgetFailureNamesTheMinimum() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.gpu.encode", kGpu,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    ExecutionPolicy tight;
    tight.memoryBudgetBytes = 1024;
    auto plan = compiler.compile(makeGraph(), tight);
    CHECK(!plan);
    if (!plan) CHECK(plan.error().code() == ErrorCode::insufficientMemory);
    // 给出最小需求，调用方据此调整而不是盲试。
    CHECK(compiler.lastFailure().minimumBytes.has_value());
    if (compiler.lastFailure().minimumBytes) {
        CHECK(*compiler.lastFailure().minimumBytes == 64 * 64 * 4 * 2);
    }
}

void testFingerprintTracksTheWholePlan() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.gpu.encode", kGpu,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    auto first = compiler.compile(makeGraph(), ExecutionPolicy{});
    auto second = compiler.compile(makeGraph(), ExecutionPolicy{});
    CHECK(first.hasValue() && second.hasValue());
    if (first && second) {
        // 同样的图、策略与 provider 集合：同一个指纹，因此"这次跑的还是不是
        // 同一套计划"是可判定的。
        CHECK(first.value().fingerprint() == second.value().fingerprint());
    }

    auto crossDevice = makeGraph();
    crossDevice.stages.back().inputDevice = kHost;
    ExecutionPolicy transferPolicy;
    transferPolicy.allowHostTransfer = true;
    auto crossPlan = compiler.compile(crossDevice, transferPolicy);
    CHECK(crossPlan.hasValue());
    if (crossPlan && first) {
        CHECK(crossPlan.value().stages().back().consumingDevice() == kHost);
        CHECK(crossPlan.value().stages().back().consumingDomain() == domains::host);
        CHECK(crossPlan.value().hostTransferBytes() > 0);
        CHECK(crossPlan.value().fingerprint() != first.value().fingerprint());
    }
    crossDevice.stages.back().inputDevice = BackendDeviceID{999};
    CHECK(!compiler.compile(crossDevice, transferPolicy));

    StageGraph larger = makeGraph();
    larger.stages.front().output = makeTestImage(128, 128);
    auto changed = compiler.compile(larger, ExecutionPolicy{});
    CHECK(changed.hasValue());
    if (first && changed) {
        CHECK(first.value().fingerprint() != changed.value().fingerprint());
    }
}

// 禁用是**硬过滤**，不是"不偏好"：被禁的候选一律排除，剩下的仍要各自合法。
// 这条是 P3 出口门 `--disable rga` 的策略层实质——"走合法替代路径，输出语义不变"。
void testDisabledProvidersAreExcludedWithAReason() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    auto image = std::make_shared<NoopImageProcessing>();
    (void)registry.add<ImageProcessing>("fake.accel", kGpu, image);
    (void)registry.add<ImageProcessing>("fake.host", kHost, image);
    (void)registry.add<VideoEncoderFactory>("fake.host.encode", kHost,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    interop.allowDeviceCopy(kDeviceShared, domains::host);
    PlanCompiler compiler{catalog, graph, interop};

    // 不禁用时选的是加速实现。
    auto baseline = compiler.compile(makeGraph(), ExecutionPolicy{});
    CHECK(baseline.hasValue());
    if (baseline) CHECK(baseline.value().stages().front().provider == "fake.accel");

    // 禁掉它之后**仍然编译得出计划**，只是换了一条合法的路。
    ExecutionPolicy disableAccel;
    disableAccel.disabledProviders = {"fake.accel"};
    auto alternative = compiler.compile(makeGraph(), disableAccel);
    CHECK(alternative.hasValue());
    if (alternative) {
        CHECK(alternative.value().stages().front().provider == "fake.host");
        // 输出语义不变：同一份 stage 输出描述。
        CHECK(alternative.value().stages().front().output.width ==
              baseline.value().stages().front().output.width);
    }
    // 被排除的候选要带**理由**出现在诊断里，而不是默默消失。
    {
        bool named = false;
        for (const ExcludedCandidate& candidate :
             compiler.lastFailure().report.excluded) {
            if (candidate.provider == "fake.accel" && !candidate.reason.empty()) {
                named = true;
            }
        }
        CHECK(named);
    }

    // 全禁掉时必须失败，而且诊断要说对是哪一种失败——"都被你自己禁了"和
    // "都不满足加速要求"对调用方是完全不同的下一步。
    ExecutionPolicy disableAll;
    disableAll.disabledProviders = {"fake.accel", "fake.host"};
    auto none = compiler.compile(makeGraph(), disableAll);
    CHECK(!none);
    CHECK(compiler.lastFailure().summary == "所有候选都被调用方显式禁用");
    {
        std::size_t named = 0;
        for (const ExcludedCandidate& candidate :
             compiler.lastFailure().report.excluded) {
            if (!candidate.reason.empty()) ++named;
        }
        // 两个候选都要各自给出理由。
        CHECK(named >= 2U);
    }

    // 禁用不放宽硬约束：严格加速模式下禁掉加速实现，剩下的 host 候选仍然
    // 不合法，此时的诊断不能说成"都被禁用了"。
    ExecutionPolicy strictAndDisabled;
    strictAndDisabled.allowSoftwareFallback = false;
    strictAndDisabled.disabledProviders = {"fake.accel"};
    auto strict = compiler.compile(makeGraph(), strictAndDisabled);
    CHECK(!strict);
    CHECK(compiler.lastFailure().summary ==
          "剩余候选都不满足加速要求（另有候选被显式禁用）");
}

// 多输出的 stage 必须按张数占预算、按张数进指纹。
//
// 把它按一张算不会报错，只会让预算**系统性低估**——PanoRect 一次出两张 8K
// MRT，少算的那张是 225 MiB。这类错误在小分辨率上永远不会暴露。
void testMultipleOutputsCostAndFingerprintMore() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ComputeProviding>("fake.gpu.compute", kGpu,
                                         std::make_shared<AnyCompute>());
    (void)registry.add<VideoEncoderFactory>("fake.gpu.encode", kGpu,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    interop.allowNativeShare(domains::host, domains::host, {});
    PlanCompiler compiler{catalog, graph, interop};

    // 用 computeProviding 的 stage：固定功能 2D 是单输出的，多输出的
    // imageProcessing 图现在会被编译器直接拒绝（见 testImageStagesAreSingleOutput）。
    StageGraph single = makeGraph();
    single.stages.front().capability = capabilities::computeProviding;
    StageGraph doubled = single;
    doubled.stages.front().outputCount = 2;

    ExecutionPolicy policy;
    auto onePlan = compiler.compile(single, policy);
    auto twoPlan = compiler.compile(doubled, policy);
    CHECK(onePlan.hasValue());
    CHECK(twoPlan.hasValue());
    if (onePlan && twoPlan) {
        const std::uint64_t oneBytes =
            onePlan.value().stages().front().outputBytes;
        const std::uint64_t twoBytes =
            twoPlan.value().stages().front().outputBytes;
        CHECK(oneBytes != 0);
        CHECK(twoBytes == oneBytes * 2);
        // 同样的描述出一张还是两张，是两份不同的计划。
        CHECK(onePlan.value().fingerprint() != twoPlan.value().fingerprint());
    }

    // 上面那条其实也能由 reservedBytes 的差别成立——总预算进了指纹。
    // **只有这一组能证明张数本身进了指纹**：两份计划的总张数相同（3 张），
    // 只是分布不同，于是 reservedBytes 完全一致。它们仍然是两份不同的计划：
    // 哪一个 stage 要同时持有两张面，决定了峰值出现在哪里。
    StageGraph frontHeavy = single;
    frontHeavy.stages.front().outputCount = 2;
    StageGraph backHeavy = single;
    backHeavy.stages.back().outputCount = 2;
    auto frontPlan = compiler.compile(frontHeavy, policy);
    auto backPlan = compiler.compile(backHeavy, policy);
    CHECK(frontPlan.hasValue());
    CHECK(backPlan.hasValue());
    if (frontPlan && backPlan) {
        CHECK(frontPlan.value().reservedBytes() ==
              backPlan.value().reservedBytes());
        CHECK(frontPlan.value().fingerprint() !=
              backPlan.value().fingerprint());
    }

    // 预算刚好够一张、不够两张时必须失败，而不是悄悄按一张过。
    ExecutionPolicy tight;
    // 单输出图要 2 张的字节（两个 stage 各一张）；双输出图要 3 张。
    // 预算给 2.5 张：单输出够，双输出不够。
    tight.memoryBudgetBytes = 64 * 64 * 4 * 5 / 2;
    CHECK(compiler.compile(single, tight).hasValue());
    CHECK(!compiler.compile(doubled, tight));

    // 一张都不出的 stage 是无意义的，如实拒绝而不是当成一张。
    StageGraph none = single;
    none.stages.front().outputCount = 0;
    CHECK(!compiler.compile(none, policy));
}

// 固定功能 2D 的 stage 只能有一张输出，而这是**图的性质**。
//
// 在编译期拒绝，不是留给执行器。等到第 N 帧由执行器发现 provider 少还了
// 租约时，诊断会指向 provider，而错的是图。
void testImageStagesAreSingleOutput() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.gpu.encode", kGpu,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    interop.allowNativeShare(domains::host, domains::host, {});
    PlanCompiler compiler{catalog, graph, interop};

    ExecutionPolicy policy;
    CHECK(compiler.compile(makeGraph(), policy).hasValue());

    StageGraph doubled = makeGraph();
    doubled.stages.front().outputCount = 2;
    auto refused = compiler.compile(doubled, policy);
    CHECK(!refused);
    if (!refused) CHECK(refused.error().code() == ErrorCode::invalidArgument);
}

void testEmptyAndInvalidGraphs() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    CHECK(!compiler.compile(StageGraph{}, ExecutionPolicy{}));

    StageGraph invalid;
    StageRequirement stage;
    stage.stage = StageID{1};
    stage.name = "broken";
    stage.capability = capabilities::imageProcessing;
    // 位深超过容器：非法输出必须在筛选实现之前就被拒绝。
    stage.output = makeTestImage(64, 64);
    stage.output.bitsPerSample = 99;
    invalid.stages.push_back(stage);
    auto rejected = compiler.compile(invalid, ExecutionPolicy{});
    CHECK(!rejected);
    if (!rejected) CHECK(rejected.error().code() == ErrorCode::invalidFormat);
}


// `dependsOn` 在**编译期**核对，不是到执行期才发现。
//
// 为什么要它：有些顺序约束不体现在数据流上。HighPrecision 的 `blend` 要用 `warp`
// 留下的遮罩，而那是张量、`ImageDescriptor` 表达不了，于是它不出现在 blend 的输入
// 里。此前这条约束只在 provider 内部检查，图搭反了要到第一帧才失败——而那时诊断
// 说的是"没有待定帧"，指向一个看起来与顺序无关的原因。
void testStageOrderPreconditionIsChecked() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("fake.gpu.image", kGpu,
                                        std::make_shared<NoopImageProcessing>());
    (void)registry.add<VideoEncoderFactory>("fake.gpu.encode", kGpu,
                                      std::make_shared<NoopEncoderFactory>());
    const CapabilityGraph graph{catalog, registry};
    FakeInterop interop;
    PlanCompiler compiler{catalog, graph, interop};

    // 正面对照：声明了一条**满足**的前置条件，照样编得出来。少了它，"永远拒绝"
    // 也能让下面两条通过。
    StageGraph ordered = makeGraph();
    if (ordered.stages.size() >= 2U) {
        ordered.stages[1].dependsOn = {ordered.stages[0].stage};
        CHECK(compiler.compile(ordered, ExecutionPolicy{}).hasValue());
    }

    // 前置 stage 在它**之后**：拒绝。
    StageGraph reversed = makeGraph();
    if (reversed.stages.size() >= 2U) {
        reversed.stages[0].dependsOn = {reversed.stages[1].stage};
        auto refused = compiler.compile(reversed, ExecutionPolicy{});
        CHECK(!refused);
        if (!refused) {
            CHECK(refused.error().code() == ErrorCode::invalidArgument);
            // 诊断要说出缺的是哪一个。只说"顺序不对"得靠人去比。
            CHECK(refused.error().describe().find("requires") !=
                  std::string::npos);
        }
    }

    // 依赖一个**根本不在图里**的 stage：同样拒绝。写错 StageID 是最常见的那种
    // 错，而它与"顺序反了"的后果相同。
    StageGraph missing = makeGraph();
    if (!missing.stages.empty()) {
        missing.stages.back().dependsOn = {StageID{9999}};
        CHECK(!compiler.compile(missing, ExecutionPolicy{}));
    }

    // 依赖自己：拒绝。它走的是同一条规则（本 stage 还没进"已见过"的集合），
    // 所以编译器里**没有**单独一条自依赖检查——加过一条，变异实测它是死代码。
    StageGraph selfDependent = makeGraph();
    if (!selfDependent.stages.empty()) {
        selfDependent.stages.front().dependsOn = {
            selfDependent.stages.front().stage};
        CHECK(!compiler.compile(selfDependent, ExecutionPolicy{}));
    }
}
}  // namespace

int main() {
    testMissingCapabilityIsExplained();
    testCompilesWhenEverythingIsAvailable();
    testHostTransferRequiresPolicy();
    testStrictAccelerationRefusesSoftware();
    testSoftwareIsVisibleInThePlan();
    testPreferredDeviceOnlySelectsAmongLegalCandidates();
    testBudgetFailureNamesTheMinimum();
    testFingerprintTracksTheWholePlan();
    testDisabledProvidersAreExcludedWithAReason();
    testMultipleOutputsCostAndFingerprintMore();
    testImageStagesAreSingleOutput();
    testEmptyAndInvalidGraphs();
    testStageOrderPreconditionIsChecked();

    if (failures != 0) {
        std::cerr << failures << " plan compiler assertion(s) failed\n";
        return 1;
    }
    std::cout << "plan compiler contracts passed\n";
    return 0;
}
