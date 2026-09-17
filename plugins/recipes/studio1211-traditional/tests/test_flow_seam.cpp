// 传统（PISFlowAB）接缝 kernel 的契约，以及它按计划跑一遍。
//
// 两件事：
//
//   1. **拒绝什么。** 接受非 AI 融合与动态边界；需要模型或逐列 seamRow 的
//      模式、缺少逐列数据的静态边界必须在提交时拒绝。
//   2. **按计划跑一遍的结果与直接调 `stitchFlowSeams` 逐位相同。** 一个新配方
//      接进这套执行链，只有在数值不变的时候才算接对了。
//
// 顺带它也是"新增配方不需要修改导出主流程"的一份证据：这个目录里没有一行改到
// `modules/Runtime`、`modules/Kit` 或 `modules/Contracts`。

#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/parallel_for.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/traditional/compute.hpp"
#include "pano/runtime/plan_compiler.hpp"
#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::traditional;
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
constexpr CameraID kUpper{0};
constexpr CameraID kLower{1};
// 接近真实比例的一条窄带。太小的话金字塔层数不够，估流退化成常数场，
// "逐位相同"就没有内容了。
constexpr std::uint32_t kSeamWidth = 256;
constexpr std::uint32_t kSeamHeight = 64;

ImageDescriptor seamDescriptor() {
    ImageDescriptor descriptor;
    descriptor.width = kSeamWidth;
    descriptor.height = kSeamHeight;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, kSeamWidth, kSeamHeight};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

// 非周期纹理，整体横移。周期图案平移之后对应关系是多义的，估流给出的会是
// 噪声——那时"逐位相同"比的是两份噪声，仍然成立，但什么也没证明。
ImageBuffer makeSeam(std::uint32_t shift, bool holeAtBottom) {
    ImageBuffer image = ImageBuffer::allocate(seamDescriptor()).value();
    for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
        std::uint8_t* row = image.pixels.data() +
            static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            const std::uint32_t u = x + shift;
            const std::uint32_t base = (u * 11U + y * 7U + (u / 23U) * 29U) % 251U;
            row[x * 4U + 0U] = static_cast<std::uint8_t>(255U - base);
            row[x * 4U + 1U] = static_cast<std::uint8_t>((base * 3U) % 256U);
            row[x * 4U + 2U] = static_cast<std::uint8_t>(base);
            // 无效区在两张图的**相反**一端：覆盖扫描从 alpha 来，两张都处处
            // 有效时那一步恒等。
            const bool invalid = holeAtBottom
                ? (y + 4U >= kSeamHeight && (x / 32U) % 3U == 0U)
                : (y < 4U && (x / 32U) % 3U == 0U);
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

FlowSeamKernelParameters defaults() {
    FlowSeamKernelParameters params;
    params.blendMode = static_cast<std::uint32_t>(BlendMode::multibandLowHigh);
    return params;
}

ComputeRequest request() {
    ComputeRequest value;
    value.kernel = kFlowSeamKernel;
    value.imageInputCount = 2;
    value.bufferInputCount = 0;
    value.outputCount = 1;
    value.parameterBytes = sizeof(FlowSeamKernelParameters);
    value.output = seamDescriptor();
    return value;
}

class SeamBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs&) override {
        const CameraObservation* upper = frames.observation(kUpper);
        const CameraObservation* lower = frames.observation(kLower);
        if (upper == nullptr || lower == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧缺一条带");
        }
        const FlowSeamKernelParameters params = defaults();
        StageInputs inputs;
        inputs.images = {upper->image, lower->image};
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

}  // namespace

int main() {
    std::printf("传统光流接缝的契约\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto sharedAccess = std::make_shared<HostResourceAccess>(pool);
    auto services = std::make_shared<HostDeviceServices>(pool, 0);

    const ImageBuffer upperBuffer = makeSeam(0U, false);
    const ImageBuffer lowerBuffer = makeSeam(3U, true);
    auto upper = upload(*pool, access, upperBuffer);
    auto lower = upload(*pool, access, lowerBuffer);
    if (!upper || !lower) {
        std::printf("  [FAIL] 夹具上传失败\n");
        return 1;
    }

    // ---- stage 图 ----
    {
        auto graph = buildTraditionalStageGraph(kSeamWidth, kSeamHeight, 512, 256);
        check(graph.operator bool(), "stage 图构造成功");
        if (graph) {
            const auto& stages = graph.value().stages;
            check(stages.size() == 3U, "三个 stage");
            if (stages.size() == 3U) {
                check(stages[1].stage == kFlowSeamStage, "中间那一步是光流接缝");
                // **不是推理。** 传统链没有模型：PISFlowAB 是金字塔上的迭代。
                check(stages[1].capability == capabilities::computeProviding,
                      "光流接缝要的是 kernel 派发能力，不是推理");
                check(stages[1].computeProbe.has_value() &&
                          stages[1].computeProbe->kernel == kFlowSeamKernel,
                      "它带着自己的 kernel 探针");
                // 投影与圆柱用的是 studio1211 的 kernel——同一个投影。
                check(stages[0].computeProbe.has_value() &&
                          stages[0].computeProbe->kernel ==
                              pano::recipes::studio1211::kPanoRectKernel,
                      "投影用的是同一个 kernel，没有换名字");
                check(stages[0].outputCount == 2U, "投影声明两张 MRT");
            }
        }
        check(!buildTraditionalStageGraph(0, kSeamHeight, 512, 256),
              "尺寸为零被拒绝");
    }

    // ---- 拒绝什么 ----
    {
        TraditionalHostCompute compute{sharedAccess, domains::host};
        check(compute.supports(request()), "合法请求被接受（非空性守卫）");

        ComputeRequest wrongKernel = request();
        wrongKernel.kernel = "studio1211.pano_rect";
        check(!compute.supports(wrongKernel), "不认识的 kernel 名被拒绝");

        ComputeRequest withBuffers = request();
        withBuffers.bufferInputCount = 2;
        check(!compute.supports(withBuffers),
              "这一步不用网格，带缓冲输入的请求被拒绝");

        ComputeRequest twoOutputs = request();
        twoOutputs.outputCount = 2;
        check(!compute.supports(twoOutputs), "一张进两张出的请求被拒绝");

        ComputeRequest halfFloat = request();
        halfFloat.output.sample = SampleType::float16;
        halfFloat.output.bitsPerSample = 16;
        check(!compute.supports(halfFloat), "输出不是 8 位 seam 时被拒绝");

        ComputeRequest noAlpha = request();
        noAlpha.output.hasAlpha = false;
        check(!compute.supports(noAlpha),
              "输出不带 alpha 时被拒绝：alpha 是有效性掩码");
    }

    // ---- 参数块里的两条 ----
    //
    // 它们只能在 submit 里拦：`supports()` 看的是请求的形状，而这两条在字节里。
    {
        TraditionalHostCompute compute{sharedAccess, domains::host};
        const auto run = [&](const FlowSeamKernelParameters& params) {
            auto target = pool->acquireImage(seamDescriptor());
            if (!target) return Result<std::vector<ResourceLease>>{
                std::move(target).error()};
            WritableLease outputs[1];
            outputs[0] = std::move(target).value();
            const ImageSurface sources[2] = {upper.value(), lower.value()};
            std::vector<std::byte> bytes(sizeof(params));
            std::memcpy(bytes.data(), &params, sizeof(params));
            return compute.submit(request(), std::span{sources, 2},
                                  std::span<const BufferSurface>{}, bytes,
                                  std::span{outputs, 1});
        };

        // 产品默认的非 AI multiband 可以直接跑，不调用模型。
        FlowSeamKernelParameters multiband = defaults();
        multiband.blendMode =
            static_cast<std::uint32_t>(BlendMode::multibandLowHigh);
        check(run(multiband).hasValue(), "非 AI multiband 融合模式被接受");

        FlowSeamKernelParameters aiColor = defaults();
        aiColor.blendMode =
            static_cast<std::uint32_t>(BlendMode::multibandAiColor);
        check(!run(aiColor), "AI-color 融合模式被拒绝");

        // 枚举范围之外的值。
        FlowSeamKernelParameters garbage = defaults();
        garbage.blendMode = 99;
        check(!run(garbage), "枚举范围之外的融合模式被拒绝");

        // 静态边界：要每列一个整数，参数块放不下。悄悄改用动态会让"这一帧
        // 固定用上一次的几何"这个意图失效，而画面看起来仍然合理。
        FlowSeamKernelParameters staticBoundaries = defaults();
        staticBoundaries.updateDynamicBoundaries = 0;
        check(!run(staticBoundaries), "要求静态边界时被拒绝");

        // 开关只能是 0 或 1。
        FlowSeamKernelParameters oddBoolean = defaults();
        oddBoolean.enableSunGlare = 7;
        check(!run(oddBoolean), "开关不是 0/1 时被拒绝");

        FlowSeamKernelParameters badStep = defaults();
        badStep.multibandStep = 0;
        check(!run(badStep), "multibandStep 非正时被拒绝");

        // 非空性守卫：默认参数必须真的跑通，否则上面每一条"被拒绝"都可能只是
        // 因为这条路压根跑不起来。
        auto accepted = run(defaults());
        check(accepted.hasValue(), "默认参数真的跑通了");
        check(compute.dispatchCount() == 2U, "派发计数只计成功的两次");
    }

    // ---- 按计划跑一遍，与直接调 `stitchFlowSeams` 逐位相同 ----
    {
        const DeviceCatalog catalog = makeCatalog();
        ProviderRegistry registry;
        // 传统链的 `PisTemporalState` 住在 provider 里，所以是**每会话一个**。
        check(registry
                  .addPerSession<ComputeProviding>(
                      "host.traditional", kHostDevice,
                      [sharedAccess] {
                          return std::make_shared<TraditionalHostCompute>(
                              sharedAccess, domains::host);
                      })
                  .operator bool(),
              "注册传统 kernel");
        const CapabilityGraph capabilityGraph{catalog, registry};
        testing::FakeInterop interop;
        PlanCompiler compiler{catalog, capabilityGraph, interop};

        // 只要中间那一步的子图：投影与圆柱各有自己的用例，把它们拉进来只会让
        // 夹具淹没这个用例要证明的事。
        StageGraph graph;
        auto full = buildTraditionalStageGraph(kSeamWidth, kSeamHeight,
                                               kSeamWidth, kSeamHeight);
        if (!full) return 1;
        for (const StageRequirement& stage : full.value().stages) {
            if (stage.stage == kFlowSeamStage) graph.stages.push_back(stage);
        }

        ExecutionPolicy policy;
        auto plan = compiler.compile(graph, policy);
        check(plan.hasValue(), "计划编译成功");
        if (!plan) {
            std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
            return 1;
        }
        StageExecutor executor{plan.value(), registry, kHostDevice, services};
        check(executor.bindStage(kFlowSeamStage,
                                 std::make_shared<SeamBinding>())
                  .operator bool(),
              "绑定光流接缝");

        const FrameSet frames{
            FrameID{ClipID{1}, Epoch{1}, 1},
            {CameraObservation{kUpper, MediaTime{}, upper.value()},
             CameraObservation{kLower, MediaTime{}, lower.value()}}};
        auto ran = executor.run(frames);
        if (!ran) {
            std::printf("  [FAIL] 执行失败：%s\n", ran.error().message().c_str());
            return 1;
        }
        check(ran.value().size() == 1U, "出一张 seam");

        // 参考路径。**新开一个 provider 实例**：时序状态属于实例，用跑过一帧的
        // 那个去比会比到"第二帧"。
        pano::recipes::studio1211::PisTemporalState temporal;
        pano::recipes::studio1211::FlowStitchOptions options;
        options.temporalState = &temporal;
        // 参考路径吃 RGBA8：`stitchFlowSeams` 只接 rgba（曝光补偿那一路按逻辑
        // 通道算）。kernel 里那次置换就是为这一条做的，所以这里也要做一次，
        // 比的才是同一件事。
        auto upperRgba = pano::platforms::host::reorderRedBlue(
            upperBuffer.span(), pano::ChannelOrder::rgba);
        auto lowerRgba = pano::platforms::host::reorderRedBlue(
            lowerBuffer.span(), pano::ChannelOrder::rgba);
        if (!upperRgba || !lowerRgba) return 1;
        auto reference = pano::recipes::studio1211::stitchFlowSeams(
            upperRgba.value().span(), lowerRgba.value().span(), options);
        if (!reference) {
            std::printf("  [FAIL] 参考路径失败：%s\n",
                        reference.error().message().c_str());
            return 1;
        }

        auto view = access.mapRead(ran.value().front());
        if (!view) return 1;
        auto plane = view.value()->plane(0U);
        if (!plane) return 1;
        const ImageBuffer& expected = reference.value().seam;
        std::size_t differing = 0;
        bool varies = false;
        for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
            const std::uint8_t* got = plane.value().data +
                static_cast<std::size_t>(y) * plane.value().rowStride;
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
        std::printf("  与直接调用相比不同的字节：%zu / %u\n", differing,
                    kSeamWidth * kSeamHeight * 4U);
        // **非空性守卫**：一张纯色的 seam 也"逐位相同"。
        check(varies, "拼好的 seam 不是一片常数");
        check(differing == 0U, "按计划跑与直接调用逐位相同");

        // The worker pool executes nested parallelForRows calls inline on both
        // Apple and Linux. Run one whole stitch inside a worker to exercise the
        // serial path, and compare against normal row/column scheduling.
        pano::recipes::studio1211::PisTemporalState serialState;
        pano::recipes::studio1211::PisTemporalState parallelState;
        options.compensate = true;
        for (unsigned frame = 0; frame < 3; ++frame) {
            for (std::size_t i = 0; i < upperRgba.value().pixels.size(); i += 4) {
                upperRgba.value().pixels[i] ^= static_cast<std::uint8_t>(frame * 7);
            }
            options.temporalState = &parallelState;
            options.flow.materializeDiagnosticFields = false;
            auto parallel = pano::recipes::studio1211::stitchFlowSeams(
                upperRgba.value().span(), lowerRgba.value().span(), options);
            if (!parallel) return 1;
            check(parallel.value().flow.alignment.values.empty() &&
                      parallel.value().flow.firstToSecond.values.empty() &&
                      parallel.value().flow.secondToFirst.values.empty(),
                  "产品路径不物化全尺寸诊断光流");
            options.temporalState = &serialState;
            options.flow.materializeDiagnosticFields = true;
            std::optional<pano::recipes::studio1211::FlowSeamStitchResult> serial;
            pano::platforms::host::parallelForRows(8, [&](std::size_t begin, std::size_t) {
                if (begin != 0) return;
                auto value = pano::recipes::studio1211::stitchFlowSeams(
                    upperRgba.value().span(), lowerRgba.value().span(), options);
                if (value) serial = std::move(value).value();
            });
            check(serial.has_value(), "串行参考路径成功");
            if (!serial) return 1;
            check(serial->seam.pixels == parallel.value().seam.pixels,
                  "多帧串行/并行补偿与 multiband 输出逐位相同");
            const auto& a = serial->flow.alignmentGrid.values;
            const auto& b = parallel.value().flow.alignmentGrid.values;
            check(a.size() == b.size() &&
                      std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
                  "多帧光流时序结果逐位相同");
            check(serial->boundaries.firstImageLastValidRow ==
                      parallel.value().boundaries.firstImageLastValidRow &&
                      serial->boundaries.secondImageFirstValidRow ==
                      parallel.value().boundaries.secondImageFirstValidRow,
                  "串行/并行覆盖边界相同");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
