// 迁进来的 HighPrecision 推理与被替换的那条流水线对照。
//
// 被替换的是 `DjiHighPrecisionPipeline`（`src/high_precision_pipeline.cpp` 加三份
// 各自约 150 行的 ObjC++）。新的那边是：一份通用的 Core ML 执行器
// （`platforms/providers/apple-coreml`）加三张**表**，外面套一个
// `InferenceProviding` 的两步适配。
//
// 机制收成一份的代价必须是零：**逐位相同**，否则就是换了一条数值链。三份近乎
// 重复的 ObjC++ 会各自漂移，而漂移的地方正好是最难看出来的那些（某一份忘了按
// stride 读回、某一份漏了非有限值检查）——所以收成一份是有价值的，但只有在
// 结果不变的时候。
//
// ## 跑两帧
//
// 首帧的 `isFirstFrame` 是 1，模型不信任上一帧的流场；第二帧才真的读历史。
// 只跑一帧的话 `prepareFlowInputs` 的三帧滚动一次都没被走到。

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "panostitchkit/high_precision_pipeline.hpp"

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/highprecision/inference.hpp"
#include "pano/runtime/plan_compiler.hpp"
#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::highprecision;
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
constexpr CameraID kFirstEye{0};
constexpr CameraID kSecondEye{1};
// 最小的那一套 PostProcesser 包。三套的几何都是模型包本身，不能缩放。
constexpr std::size_t kWidth = 3840;
constexpr std::size_t kHeight = 384;

ImageDescriptor chainDescriptor() {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(kWidth);
    descriptor.height = static_cast<std::uint32_t>(kHeight);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

// 非周期纹理，整体横移。**带一片无效区**：遮罩就是从 alpha 算出来的，
// 处处有效时那一路恒等，它的变异全是惰性的。
ImageBuffer makeEye(std::uint32_t shift, bool holeAtBottom) {
    ImageBuffer image = ImageBuffer::allocate(chainDescriptor()).value();
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        std::uint8_t* row = image.pixels.data() +
            static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::uint32_t u = x + shift;
            const std::uint32_t base =
                (u * 13U + y * 29U + (u / 137U) * 71U) % 251U;
            row[x * 4U + 0U] = static_cast<std::uint8_t>(255U - base);
            row[x * 4U + 1U] = static_cast<std::uint8_t>((base * 5U) % 256U);
            row[x * 4U + 2U] = static_cast<std::uint8_t>(base);
            const bool invalid = holeAtBottom
                ? (y + 24U >= kHeight && (x / 256U) % 3U == 0U)
                : (y < 24U && (x / 256U) % 3U == 0U);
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

// 读回一张面。
Result<ImageBuffer> download(HostResourceAccess& access,
                             const ImageSurface& surface) {
    auto view = access.mapRead(surface);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    auto allocated = ImageBuffer::allocate(surface.descriptor());
    if (!allocated) return std::move(allocated).error();
    ImageBuffer image = std::move(allocated).value();
    for (std::uint32_t y = 0; y < surface.descriptor().height; ++y) {
        std::memcpy(image.pixels.data() +
                        static_cast<std::size_t>(y) * image.rowStride,
                    plane.value().data +
                        static_cast<std::size_t>(y) * plane.value().rowStride,
                    static_cast<std::size_t>(surface.descriptor().width) * 4U);
    }
    return image;
}

std::size_t differingBytes(const ImageBuffer& a, const ImageBuffer& b) {
    std::size_t count = 0;
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        const std::uint8_t* left =
            a.pixels.data() + static_cast<std::size_t>(y) * a.rowStride;
        const std::uint8_t* right =
            b.pixels.data() + static_cast<std::size_t>(y) * b.rowStride;
        for (std::uint32_t x = 0; x < kWidth * 4U; ++x) {
            if (left[x] != right[x]) ++count;
        }
    }
    return count;
}

bool varies(const ImageBuffer& image) {
    const std::uint8_t first = image.pixels.empty() ? 0U : image.pixels[0];
    for (std::uint8_t byte : image.pixels) {
        if (byte != first) return true;
    }
    return false;
}

// 直接用 provider 跑一步。
Result<std::vector<ImageBuffer>> runStep(
    HighPrecisionInference& inference, HostResourcePool& pool,
    HostResourceAccess& access, const char* model, unsigned outputCount,
    const ImageSurface& first, const ImageSurface& second) {
    InferenceRequest request;
    request.model = model;
    request.input = chainDescriptor();
    request.inputCount = 2;
    request.output = chainDescriptor();
    request.outputCount = outputCount;

    std::vector<WritableLease> targets;
    targets.reserve(outputCount);
    for (unsigned slot = 0; slot < outputCount; ++slot) {
        auto acquired = pool.acquireImage(request.output);
        if (!acquired) return std::move(acquired).error();
        targets.push_back(std::move(acquired).value());
    }
    const ImageSurface sources[2] = {first, second};
    auto leases = inference.submit(request, std::span{sources, 2},
                                    std::span<WritableLease>{targets});
    if (!leases) return std::move(leases).error();

    std::vector<ImageBuffer> results;
    for (ResourceLease& lease : leases.value()) {
        const ImageSurface surface{request.output, lease};
        auto image = download(access, surface);
        if (!image) return std::move(image).error();
        results.push_back(std::move(image).value());
    }
    return results;
}

}  // namespace

int main() {
    std::printf("HighPrecision 推理与被替换的流水线对照\n");

    const std::filesystem::path modelRoot =
        std::filesystem::path{PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT} /
        "ml_fis.framework" / "Resources" / "model";
    if (!std::filesystem::is_directory(modelRoot)) {
        std::printf("  没有 HighPrecision 的模型包，跳过\n");
        return 77;
    }
    std::printf("  模型根：%s\n", modelRoot.c_str());

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto sharedAccess = std::make_shared<HostResourceAccess>(pool);
    auto services = std::make_shared<HostDeviceServices>(pool, 0);

    const ImageBuffer eyes[2] = {makeEye(0U, false), makeEye(9U, true)};
    const ImageBuffer moved[2] = {makeEye(4U, false), makeEye(17U, true)};
    auto firstSurface = upload(*pool, access, eyes[0]);
    auto secondSurface = upload(*pool, access, eyes[1]);
    auto movedFirst = upload(*pool, access, moved[0]);
    auto movedSecond = upload(*pool, access, moved[1]);
    if (!firstSurface || !secondSurface || !movedFirst || !movedSecond) {
        std::printf("  [FAIL] 夹具上传失败\n");
        return 1;
    }

    // ---- 被替换的那条流水线 ----
    //
    // 两个计算单元策略与产品一致：CNN 用 all，后处理用 cpu_and_gpu。
    // 合成一个会让"这份证据是在哪种策略下取的"不可知。
    panostitchkit::DjiHighPrecisionPipeline legacy;
    panostitchkit::DjiHighPrecisionPipelineOptions options;
    options.model_root = modelRoot.string();
    options.width = kWidth;
    options.height = kHeight;
    options.cnn_units = panostitchkit::DjiCoreMlComputeUnits::all;
    options.post_units = panostitchkit::DjiCoreMlComputeUnits::cpu_and_gpu;
    if (auto status = legacy.initialize(options); !status) {
        std::printf("  [FAIL] 遗留流水线初始化失败：%s\n",
                    status.message.c_str());
        return 1;
    }

    auto newInference = HighPrecisionInference::create(
        modelRoot.string(), kWidth, kHeight, CoreMlComputeUnits::all,
        CoreMlComputeUnits::cpuAndGpu, sharedAccess, domains::host);
    if (!newInference) {
        std::printf("  [FAIL] 新适配初始化失败：%s\n",
                    newInference.error().message().c_str());
        return 1;
    }
    HighPrecisionInference& migrated = *newInference.value();

    // ---- 两帧 ----
    const ImageBuffer* frames[2][2] = {{&eyes[0], &eyes[1]},
                                       {&moved[0], &moved[1]}};
    const ImageSurface* surfaces[2][2] = {
        {&firstSurface.value(), &secondSurface.value()},
        {&movedFirst.value(), &movedSecond.value()}};

    for (unsigned frame = 0; frame < 2U; ++frame) {
        const panostitchkit::ConstImageView legacyFirst{
            frames[frame][0]->pixels.data(), kWidth, kHeight,
            frames[frame][0]->rowStride,
            panostitchkit::PixelFormat::bgra8};
        const panostitchkit::ConstImageView legacySecond{
            frames[frame][1]->pixels.data(), kWidth, kHeight,
            frames[frame][1]->rowStride,
            panostitchkit::PixelFormat::bgra8};

        auto legacyWarped = legacy.stepA(legacyFirst, legacySecond);
        if (!legacyWarped) {
            std::printf("  [FAIL] 第 %u 帧遗留 stepA 失败\n", frame);
            return 1;
        }
        auto warped = runStep(migrated, *pool, access, kWarpModel, 2,
                              *surfaces[frame][0], *surfaces[frame][1]);
        if (!warped) {
            std::printf("  [FAIL] 第 %u 帧新适配 warp 失败：%s\n", frame,
                        warped.error().message().c_str());
            return 1;
        }
        check(warped.value().size() == 2U, "warp 出两张");
        check(migrated.pending(), "warp 之后有一个待定帧");
        for (unsigned eye = 0; eye < 2U; ++eye) {
            ImageBuffer expected =
                ImageBuffer::allocate(chainDescriptor()).value();
            for (std::uint32_t y = 0; y < kHeight; ++y) {
                std::memcpy(expected.pixels.data() +
                                static_cast<std::size_t>(y) * expected.rowStride,
                            legacyWarped.value()[eye].pixels.data() +
                                static_cast<std::size_t>(y) *
                                    legacyWarped.value()[eye].row_stride,
                            kWidth * 4U);
            }
            // **非空性守卫**：一张纯色的图也"逐位相同"。
            check(varies(expected),
                  "遗留 warp 的输出不是一片常数（第 " +
                      std::to_string(frame) + " 帧，第 " +
                      std::to_string(eye) + " 眼）");
            const std::size_t differing =
                differingBytes(expected, warped.value()[eye]);
            std::printf("  第 %u 帧 warp 第 %u 眼不同的字节：%zu / %zu\n", frame,
                        eye, differing, kWidth * kHeight * 4U);
            check(differing == 0U, "warp 逐位相同");
        }

        // blend 吃的是 warp 的输出（产品在这两者之间施加补偿；这里不施加，
        // 因为对照的是推理本身，补偿是另一条已经迁过的链）。
        const panostitchkit::ConstImageView blendFirst{
            legacyWarped.value()[0].pixels.data(), kWidth, kHeight,
            legacyWarped.value()[0].row_stride,
            panostitchkit::PixelFormat::bgra8};
        const panostitchkit::ConstImageView blendSecond{
            legacyWarped.value()[1].pixels.data(), kWidth, kHeight,
            legacyWarped.value()[1].row_stride,
            panostitchkit::PixelFormat::bgra8};
        auto legacyStitched = legacy.stepB(blendFirst, blendSecond);
        if (!legacyStitched) {
            std::printf("  [FAIL] 第 %u 帧遗留 stepB 失败\n", frame);
            return 1;
        }

        auto warpedFirst = upload(*pool, access, warped.value()[0]);
        auto warpedSecond = upload(*pool, access, warped.value()[1]);
        if (!warpedFirst || !warpedSecond) return 1;
        auto stitched = runStep(migrated, *pool, access, kBlendModel, 1,
                                warpedFirst.value(), warpedSecond.value());
        if (!stitched) {
            std::printf("  [FAIL] 第 %u 帧新适配 blend 失败：%s\n", frame,
                        stitched.error().message().c_str());
            return 1;
        }
        check(!migrated.pending(), "blend 之后待定帧被清掉");
        check(migrated.frameCount() == frame + 1U, "帧计数只在 blend 之后增长");

        ImageBuffer expected = ImageBuffer::allocate(chainDescriptor()).value();
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            std::memcpy(expected.pixels.data() +
                            static_cast<std::size_t>(y) * expected.rowStride,
                        legacyStitched.value().pixels.data() +
                            static_cast<std::size_t>(y) *
                                legacyStitched.value().row_stride,
                        kWidth * 4U);
        }
        check(varies(expected), "遗留 blend 的输出不是一片常数");
        const std::size_t differing =
            differingBytes(expected, stitched.value()[0]);
        std::printf("  第 %u 帧 blend 不同的字节：%zu / %zu\n", frame, differing,
                    kWidth * kHeight * 4U);
        check(differing == 0U, "blend 逐位相同");
    }

    // ---- 顺序被检查 ----
    {
        // blend 之前必须有一次成功的 warp：遮罩来自那一步。
        auto refused = runStep(migrated, *pool, access, kBlendModel, 1,
                               firstSurface.value(), secondSurface.value());
        check(!refused, "没有待定帧时 blend 被拒绝");
        // 两次连续的 warp 同样被拒绝：第一次的遮罩会被悄悄丢掉，而那一帧的
        // 补偿已经按它算过了。
        auto once = runStep(migrated, *pool, access, kWarpModel, 2,
                            firstSurface.value(), secondSurface.value());
        check(once.hasValue(), "第一次 warp 成功");
        auto twice = runStep(migrated, *pool, access, kWarpModel, 2,
                             firstSurface.value(), secondSurface.value());
        check(!twice, "连续两次 warp 被拒绝");
        migrated.resetHistory();
        check(!migrated.pending(), "resetHistory 清掉待定帧");
        check(migrated.frameCount() == 0U, "resetHistory 把帧计数也清掉");
    }

    // ---- 两步真的能按计划跑 ----
    {
        const DeviceCatalog catalog = [] {
            DeviceCatalog value;
            DeviceDescriptor host;
            host.physical = PhysicalDeviceID{1};
            host.backend = kHostDevice;
            host.name = "Host CPU";
            host.domains = {domains::host};
            (void)value.add(host);
            return value;
        }();
        ProviderRegistry registry;
        // **每会话一个**：它带遮罩与三帧特征历史，两条流共用会把两段历史混在
        // 一起。同一个会话内的两步仍然共用一个实例——那是必须的，遮罩就来自
        // 上一步——注册表按会话隔离，不按 stage 隔离。
        check(registry
                  .addPerSession<InferenceProviding>(
                      "host.highprecision", kHostDevice,
                      [&] {
                          auto made = HighPrecisionInference::create(
                              modelRoot.string(), kWidth, kHeight,
                              CoreMlComputeUnits::all,
                              CoreMlComputeUnits::cpuAndGpu, sharedAccess,
                              domains::host);
                          return made ? std::shared_ptr<InferenceProviding>{
                                            made.value().release()}
                                      : std::shared_ptr<InferenceProviding>{};
                      })
                  .operator bool(),
              "注册 HighPrecision 的两个模型");
        const CapabilityGraph capabilityGraph{catalog, registry};
        testing::FakeInterop interop;
        PlanCompiler compiler{catalog, capabilityGraph, interop};
        auto graph = buildHighPrecisionStageGraph(kWidth, kHeight);
        check(graph.operator bool(), "stage 图构造成功");
        if (graph) {
            ExecutionPolicy policy;
            auto plan = compiler.compile(graph.value(), policy);
            check(plan.hasValue(), "两步的计划编译成功");
            if (!plan) {
                std::printf("  [调试] %s\n",
                            compiler.lastFailure().summary.c_str());
            } else {
                check(plan.value().stages().size() == 2U, "计划里两个 stage");
                for (const PlannedStage& stage : plan.value().stages()) {
                    check(stage.capability ==
                              capabilities::inferenceProviding,
                          "两步都要推理能力");
                    check(stage.provider == "host.highprecision",
                          "两步都落到同一个 provider 上");
                }
            }
        }
        check(!buildHighPrecisionStageGraph(4096, 384),
              "不在三套包里的几何被拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
