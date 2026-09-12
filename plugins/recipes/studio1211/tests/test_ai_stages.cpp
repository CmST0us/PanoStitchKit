// 拆开的 AI 四步**真的按计划跑起来**。
//
// stage 图上把它们写成四步、每步带探针，只证明"图能构造"。这个用例证明的是
// 另一件事：这四步能被 `PlanCompiler` 选出实现、被 `StageExecutor` 依次派发、
// 并且跑出来的东西与直接调 `stitchAiFlowSeams` 一致。
//
// 中间那一步是**推理**，走的是执行器新加的那条路（此前它只跑 compute 与固定
// 功能 2D）。它与 compute 的区别不是形式上的：推理不收缓冲、不收参数字节，
// 形状来自模型而不是每帧一组标量。
//
// ## 这里出现了第一次"隔一步"的接法
//
// 推理那一步要的是**降采样**的输出（隔着 motion 那一步），合成那一步要的是
// 原始 seam（隔着三步）加上推理的输出。执行器原先只把"上一个 stage 的输出"
// 交给绑定，那种接法根本表达不了——配方只能自己偷偷把看过的东西存下来，
// 于是"这一步的输入是什么"就从绑定里消失了。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/ai_stitch.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/runtime/plan_compiler.hpp"
#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::HostDeviceServices;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::platforms::host::ImageBuffer;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr BackendDeviceID kHostDevice{20};
constexpr CameraID kUpperSeam{0};
constexpr CameraID kLowerSeam{1};
// seam 的比例决定产品网格：960×96 给出 480×48，正好是模型网格。
constexpr std::uint32_t kSeamWidth = 960;
constexpr std::uint32_t kSeamHeight = 96;

// seam 的描述必须与 stage 图里那一步**完全一致**——包括颜色学。合成那一步
// 会比对它与请求的输出描述，不一致时如实拒绝：拼好的 seam 与输入 seam 是同一
// 张图的两个版本，描述不同就说明中间有人换了口径。
//
// PanoRect 的 MRT 是 **BGRA8**，所以这里也是 BGRA8——下游的 AI 拼接链要 rgba，
// 那次通道置换正是合成 kernel 里显式做的那一步。
ImageDescriptor seamDescriptor(ChannelOrder order) {
    ImageDescriptor descriptor;
    descriptor.width = kSeamWidth;
    descriptor.height = kSeamHeight;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = order;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, kSeamWidth, kSeamHeight};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

// 非周期的平滑纹理，整体横移 shift 像素，一端带一片无效区。
//
// 无效区在两张图的**相反**一端：逐列阈值正是从一端找无效像素算出来的，
// 两张都处处有效时那一步恒等，它的变异就成了惰性的。
std::uint8_t sample(std::uint32_t x, std::uint32_t y, std::uint32_t shift,
                    unsigned channel) {
    const std::uint32_t u = x + shift;
    const std::uint32_t base = (u * 7U + y * 13U + (u / 29U) * 31U) % 251U;
    if (channel == 0U) return static_cast<std::uint8_t>(base);
    if (channel == 1U) return static_cast<std::uint8_t>(255U - base);
    return static_cast<std::uint8_t>((base * 3U) % 256U);
}

ImageBuffer makeSeamBuffer(std::uint32_t shift, bool holeAtBottom,
                           ChannelOrder order) {
    ImageBuffer image = ImageBuffer::allocate(seamDescriptor(order)).value();
    const bool bgra = order == ChannelOrder::bgra;
    for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
        std::uint8_t* row = image.pixels.data() +
            static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            for (unsigned channel = 0; channel < 3U; ++channel) {
                // 逻辑 R/G/B 的**数值相同**，只是物理位置不同：两个版本因此
                // 是同一张图，参考路径与执行路径比的才是同一件事。
                const unsigned slot = bgra ? (2U - channel) : channel;
                row[x * 4U + slot] = sample(x, y, shift, channel);
            }
            const bool invalid = holeAtBottom
                ? (y + 6U >= kSeamHeight && (x / 64U) % 3U == 0U)
                : (y < 6U && (x / 64U) % 3U == 0U);
            row[x * 4U + 3U] = invalid ? 0U : 255U;
        }
    }
    return image;
}

Result<ImageSurface> upload(HostResourcePool& pool, HostResourceAccess& access,
                            const ImageBuffer& source) {
    auto lease = pool.acquireImage(source.descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), source.descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < source.descriptor.height; ++y) {
            std::memcpy(plane.value().data + y * plane.value().rowStride,
                        source.pixels.data() +
                            static_cast<std::size_t>(y) * source.rowStride,
                        static_cast<std::size_t>(source.descriptor.width) * 4U);
        }
    }
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{source.descriptor, std::move(published).value()};
}

// 四个绑定。它们知道 kernel 名、参数布局、哪张图接到哪个输入位；
// 它们**不知道**计划把这一步排到了哪个 provider。
class PrepareBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        if (!produced.previous().empty()) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "降采样是第一个 stage，不该有上游输出");
        }
        const CameraObservation* upper = frames.observation(kUpperSeam);
        const CameraObservation* lower = frames.observation(kLowerSeam);
        if (upper == nullptr || lower == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧缺一条带");
        }
        AiPrepareKernelParameters params{};
        StageInputs inputs;
        inputs.images = {upper->image, lower->image};
        inputs.parameters.resize(sizeof(params));
        std::memcpy(inputs.parameters.data(), &params, sizeof(params));
        return inputs;
    }
};

class MotionBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto models = produced.of(kOq101AiPrepareStage);
        if (models.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "降采样还没有产出两张模型输入");
        }
        StageInputs inputs;
        inputs.images = {models[0], models[1]};
        return inputs;
    }
};

// **推理接的是降采样，不是上一个 stage。** 上一个是 motion，形状完全不同；
// 接错了不会报错，只会让模型吃到 480×48 的图。
class ModelBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto models = produced.of(kOq101AiPrepareStage);
        if (models.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "降采样还没有产出两张模型输入");
        }
        StageInputs inputs;
        inputs.images = {models[0], models[1]};
        return inputs;
    }
};

class ComposeBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        const CameraObservation* upper = frames.observation(kUpperSeam);
        const CameraObservation* lower = frames.observation(kLowerSeam);
        const auto motion = produced.of(kOq101AiMotionStage);
        const auto flows = produced.of(kOq101SeamStage);
        if (upper == nullptr || lower == nullptr || motion.size() != 2U ||
            flows.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "合成的输入不齐");
        }
        AiComposeKernelParameters params{};
        params.motionWidth = motion[0].descriptor().width;
        params.motionHeight = motion[0].descriptor().height;
        StageInputs inputs;
        inputs.images = {upper->image, lower->image, motion[0], motion[1],
                         flows[0], flows[1]};
        inputs.parameters.resize(sizeof(params));
        std::memcpy(inputs.parameters.data(), &params, sizeof(params));
        return inputs;
    }
};

DeviceCatalog makeCatalog() {
    DeviceCatalog catalog;
    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{1};
    host.backend = kHostDevice;
    host.name = "Host CPU";
    host.domains = {domains::host};
    (void)catalog.add(host);
    return catalog;
}

// 只要 AI 那四步的子图。PanoRect 与 Cylinder 各自有自己的用例；把它们也拉进来
// 只会让这个用例的夹具淹没它要证明的事。
Result<StageGraph> makeAiGraph() {
    Oq101Configuration configuration;
    configuration.seamWidth = kSeamWidth;
    configuration.seamHeight = kSeamHeight;
    configuration.outputWidth = kSeamWidth;
    configuration.outputHeight = kSeamHeight;
    auto full = buildOq101StageGraph(configuration);
    if (!full) return std::move(full).error();
    StageGraph graph;
    for (const StageRequirement& stage : full.value().stages) {
        if (stage.stage == kOq101AiPrepareStage ||
            stage.stage == kOq101AiMotionStage ||
            stage.stage == kOq101SeamStage ||
            stage.stage == kOq101AiComposeStage) {
            graph.stages.push_back(stage);
        }
    }
    return graph;
}

}  // namespace

int main() {
    std::printf("拆开的 AI 四步按计划执行\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto sharedAccess = std::make_shared<HostResourceAccess>(pool);
    auto services = std::make_shared<HostDeviceServices>(pool, 0);

    // 执行路径吃 BGRA8（与 PanoRect 的 MRT 一致）；参考路径吃 RGBA8，因为
    // `stitchAiFlowSeams` 只接 rgba。两份是同一张图的两个通道顺序。
    const ImageBuffer upperBgra =
        makeSeamBuffer(0U, false, ChannelOrder::bgra);
    const ImageBuffer lowerBgra = makeSeamBuffer(5U, true, ChannelOrder::bgra);
    const ImageBuffer upperBuffer =
        makeSeamBuffer(0U, false, ChannelOrder::rgba);
    const ImageBuffer lowerBuffer = makeSeamBuffer(5U, true, ChannelOrder::rgba);
    auto upper = upload(*pool, access, upperBgra);
    auto lower = upload(*pool, access, lowerBgra);
    if (!upper || !lower) {
        std::printf("  [FAIL] 夹具上传失败\n");
        return 1;
    }
    const FrameSet frames{
        FrameID{ClipID{1}, Epoch{1}, 1},
        {CameraObservation{kUpperSeam, MediaTime{}, upper.value()},
         CameraObservation{kLowerSeam, MediaTime{}, lower.value()}}};

    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    // AI kernel 带跨帧状态（时序历史、动态接缝约束），所以是**每会话一个**。
    // 用 `add()` 注册它会被注册表拒绝——那正是它该做的。
    check(registry
              .addPerSession<ComputeProviding>(
                  "host.studio1211.ai", kHostDevice,
                  [sharedAccess] {
                      return std::make_shared<Studio1211AiCompute>(
                          sharedAccess, domains::host);
                  })
              .operator bool(),
          "注册 AI 的三个 kernel");
    auto inference =
        std::make_shared<Studio1211HostInference>(sharedAccess, domains::host);
    check(registry.add<InferenceProviding>("host.studio1211.model", kHostDevice,
                                           inference)
              .operator bool(),
          "注册 host 上的模型");

    const CapabilityGraph capabilityGraph{catalog, registry};
    testing::FakeInterop interop;
    PlanCompiler compiler{catalog, capabilityGraph, interop};

    auto graph = makeAiGraph();
    if (!graph) {
        std::printf("  [FAIL] 子图构造失败\n");
        return 1;
    }
    ExecutionPolicy policy;
    auto plan = compiler.compile(graph.value(), policy);
    check(plan.hasValue(), "四步的计划编译成功");
    if (!plan) {
        std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
        return 1;
    }
    check(plan.value().stages().size() == 4U, "计划里四个 stage");
    // 推理那一步选中的必须是**推理** provider，不是那个 compute 的。
    // 两者注册在同一块设备上，只按能力+设备找会挑到先注册的那个。
    for (const PlannedStage& stage : plan.value().stages()) {
        if (stage.stage == kOq101SeamStage) {
            check(stage.provider == "host.studio1211.model",
                  "推理那一步选中的是模型 provider");
            check(stage.capability == capabilities::inferenceProviding,
                  "推理那一步的能力是推理");
        } else {
            check(stage.provider == "host.studio1211.ai",
                  "另外三步选中的是 AI kernel provider");
        }
    }

    StageExecutor executor{plan.value(), registry, kHostDevice, services};
    check(executor.bindStage(kOq101AiPrepareStage,
                             std::make_shared<PrepareBinding>())
              .operator bool(),
          "绑定降采样");
    check(executor.bindStage(kOq101AiMotionStage,
                             std::make_shared<MotionBinding>())
              .operator bool(),
          "绑定 motion");
    check(executor.bindStage(kOq101SeamStage, std::make_shared<ModelBinding>())
              .operator bool(),
          "绑定推理");
    check(executor.bindStage(kOq101AiComposeStage,
                             std::make_shared<ComposeBinding>())
              .operator bool(),
          "绑定合成");

    auto ran = executor.run(frames);
    if (!ran) {
        std::printf("  [FAIL] 执行失败：%s\n", ran.error().message().c_str());
        return 1;
    }
    check(executor.dispatchCount() == 4U, "四步都派发了");
    check(ran.value().size() == 1U, "最后一步出一张 seam");
    if (ran.value().size() != 1U) return 1;
    check(ran.value().front().descriptor().width == kSeamWidth &&
              ran.value().front().descriptor().height == kSeamHeight,
          "拼好的 seam 是 seam 尺寸");

    // ---- 跑出来的东西对不对 ----
    //
    // 与直接调 `stitchAiFlowSeams` 比。**逐位相同**：四步串起来与一次调用走的
    // 是同一条数值链，差一点就是换了一条链，而那不会报错。
    auto reference = stitchAiFlowSeams(upperBuffer.span(), lowerBuffer.span(),
                                       AiFlowStitchOptions{});
    if (!reference) {
        std::printf("  [FAIL] 参考路径失败：%s\n",
                    reference.error().message().c_str());
        return 1;
    }
    auto view = access.mapRead(ran.value().front());
    if (!view) {
        std::printf("  [FAIL] 输出面读不出来\n");
        return 1;
    }
    auto plane = view.value()->plane(0U);
    if (!plane) return 1;
    const ImageBuffer& expected = reference.value().seam;
    check(expected.descriptor.width == kSeamWidth &&
              expected.descriptor.height == kSeamHeight,
          "参考的 seam 尺寸一致");
    std::size_t differing = 0;
    bool varies = false;
    for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
        const std::uint8_t* got =
            plane.value().data + static_cast<std::size_t>(y) *
                plane.value().rowStride;
        const std::uint8_t* want = expected.pixels.data() +
            static_cast<std::size_t>(y) * expected.rowStride;
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            // 执行路径给的是 BGRA8，参考是 RGBA8：逐**逻辑**通道比。
            const unsigned mapping[4] = {2U, 1U, 0U, 3U};
            for (unsigned channel = 0; channel < 4U; ++channel) {
                const std::uint8_t g = got[x * 4U + mapping[channel]];
                const std::uint8_t w = want[x * 4U + channel];
                if (g != w) ++differing;
                if (g != want[0]) varies = true;
            }
        }
    }
    std::printf("  与一次调用相比不同的字节：%zu / %u\n", differing,
                kSeamWidth * kSeamHeight * 4U);
    // **非空性守卫**：一张纯色的 seam 也"逐位相同"，而那什么都没证明。
    check(varies, "拼好的 seam 不是一片常数");
    check(differing == 0U, "四步串起来与一次调用逐位相同");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
