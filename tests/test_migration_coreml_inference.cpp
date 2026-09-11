// 迁进来的 ordinary AI 重叠推理（Core ML）与被替换的那份对照，顺带给 D-7 加一个
// 数据点。
//
// 两件事：
//
//   1. **与遗留的 `DjiPisFlowAiCoreMlModel` 逐位相同。** 机制收成一份通用的
//      Core ML 执行器（`platforms/providers/apple-coreml`）之后，这个模型只剩
//      一张表——收得对不对只有这一条能证明。
//   2. **它与 CPU 复刻一致吗。** D-7 记的是"RK3588 上的 .rknn 与同一份权重的
//      CPU 复刻不相关"，但那时缺一个判据：到底是复刻错了，还是那份 .rknn 的
//      转换错了。Core ML 跑的是**转换之前**的那个模型。它与复刻一致，就说明
//      复刻是对的、问题在转换；不一致，就说明复刻要重查。
//
// 这个用例只在 Apple 上跑：那个模型包是 Core ML 的。

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "panostitchkit/pis_flow_ai_coreml.hpp"

#include "pano/core/half.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/coreml_inference.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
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

ImageDescriptor modelInput() {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(kAiFlowInputWidth);
    descriptor.height = static_cast<std::uint32_t>(kAiFlowInputHeight);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

ImageDescriptor flowSurface() {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(kAiFlowOutputWidth);
    descriptor.height = static_cast<std::uint32_t>(kAiFlowOutputHeight);
    descriptor.sample = SampleType::float32;
    descriptor.channels = ChannelOrder::rg;
    descriptor.bitsPerSample = 32;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

// 非周期的平滑纹理，整体横移。周期图案平移之后对应关系是多义的，模型给出的
// 会是噪声——那时"两条噪声不相关"什么也说明不了。
std::uint8_t sample(std::uint32_t x, std::uint32_t y, std::uint32_t shift,
                    unsigned channel) {
    const double u = static_cast<double>(x + shift);
    const double v = static_cast<double>(y);
    const double base = 128.0 + 60.0 * std::sin(u * 0.0131) +
        40.0 * std::sin(v * 0.071 + u * 0.0053) +
        50.0 * std::sin(u * 0.0031 + 1.7);
    const double value = channel == 0U ? base
        : channel == 1U                ? base * 0.8 + 30.0
                                       : 255.0 - base;
    return static_cast<std::uint8_t>(
        value < 0.0 ? 0.0 : (value > 255.0 ? 255.0 : value));
}

ImageBuffer makeBand(std::uint32_t shift) {
    ImageBuffer image = ImageBuffer::allocate(modelInput()).value();
    for (std::uint32_t y = 0; y < kAiFlowInputHeight; ++y) {
        std::uint8_t* row = image.pixels.data() +
            static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < kAiFlowInputWidth; ++x) {
            for (unsigned channel = 0; channel < 3U; ++channel) {
                row[x * 4U + channel] = sample(x, y, shift, channel);
            }
            row[x * 4U + 3U] = 255U;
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

struct FlowPair {
    std::vector<float> first;
    std::vector<float> second;
};

Result<FlowPair> runProvider(InferenceProviding& provider,
                             HostResourcePool& pool,
                             HostResourceAccess& access,
                             const ImageSurface& a, const ImageSurface& b) {
    InferenceRequest request;
    request.model = kAiOverlapModel;
    request.input = modelInput();
    request.inputCount = 2;
    request.output = flowSurface();
    request.outputCount = 2;

    WritableLease targets[2];
    for (unsigned slot = 0; slot < 2U; ++slot) {
        auto acquired = pool.acquireImage(request.output);
        if (!acquired) return std::move(acquired).error();
        targets[slot] = std::move(acquired).value();
    }
    const ImageSurface sources[2] = {a, b};
    auto leases = provider.submit(request, std::span{sources, 2},
                                   std::span{targets, 2});
    if (!leases) return std::move(leases).error();

    FlowPair pair;
    std::vector<float>* into[2] = {&pair.first, &pair.second};
    const std::size_t elements =
        static_cast<std::size_t>(kAiFlowOutputWidth) * kAiFlowOutputHeight * 2U;
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const ImageSurface surface{request.output, leases.value()[slot]};
        auto view = access.mapRead(surface);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        into[slot]->resize(elements);
        for (std::uint32_t y = 0; y < kAiFlowOutputHeight; ++y) {
            std::memcpy(into[slot]->data() +
                            static_cast<std::size_t>(y) * kAiFlowOutputWidth * 2U,
                        plane.value().data +
                            static_cast<std::size_t>(y) *
                                plane.value().rowStride,
                        static_cast<std::size_t>(kAiFlowOutputWidth) * 2U *
                            sizeof(float));
        }
    }
    return pair;
}

// 遗留实现交出的是 NCHW 的半精度位型。转成与新适配同一种表示才能逐位比。
std::vector<float> interleave(const std::vector<std::uint16_t>& planar) {
    const std::size_t plane =
        static_cast<std::size_t>(kAiFlowOutputHeight) * kAiFlowOutputWidth;
    std::vector<float> flow(plane * 2U);
    for (std::size_t at = 0; at < plane; ++at) {
        flow[at * 2U] = decodeBinary16(planar[at]);
        flow[at * 2U + 1U] = decodeBinary16(planar[plane + at]);
    }
    return flow;
}

double correlation(const std::vector<float>& a, const std::vector<float>& b) {
    const double count = static_cast<double>(a.size());
    double meanA = 0.0;
    double meanB = 0.0;
    for (std::size_t at = 0; at < a.size(); ++at) {
        meanA += a[at];
        meanB += b[at];
    }
    meanA /= count;
    meanB /= count;
    double covariance = 0.0;
    double varianceA = 0.0;
    double varianceB = 0.0;
    for (std::size_t at = 0; at < a.size(); ++at) {
        covariance += (a[at] - meanA) * (b[at] - meanB);
        varianceA += (a[at] - meanA) * (a[at] - meanA);
        varianceB += (b[at] - meanB) * (b[at] - meanB);
    }
    const double denominator = std::sqrt(varianceA) * std::sqrt(varianceB);
    return denominator > 0.0 ? covariance / denominator : 0.0;
}

double peakAbs(const std::vector<float>& values) {
    double peak = 0.0;
    for (float value : values) peak = std::max(peak, std::fabs(double(value)));
    return peak;
}

std::size_t differing(const std::vector<float>& a,
                      const std::vector<float>& b) {
    std::size_t count = 0;
    for (std::size_t at = 0; at < a.size(); ++at) {
        if (a[at] != b[at]) ++count;
    }
    return count;
}

}  // namespace

int main() {
    std::printf("ordinary AI 重叠推理（Core ML）与被替换的那份对照\n");

    const std::filesystem::path modelDirectory =
        std::filesystem::path{PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT} /
        "Stitcher-Mac.bundle" / "case_00" / "ai_stitcher_model" /
        "abc023476389def0.mlmodelc";
    if (!coreMlInferenceAvailable() ||
        !std::filesystem::is_directory(modelDirectory)) {
        std::printf("  没有 Core ML 或没有模型包，跳过\n");
        return 77;
    }

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto sharedAccess = std::make_shared<HostResourceAccess>(pool);

    const ImageBuffer bands[2] = {makeBand(0U), makeBand(8U)};
    auto first = upload(*pool, access, bands[0]);
    auto second = upload(*pool, access, bands[1]);
    if (!first || !second) {
        std::printf("  [FAIL] 夹具上传失败\n");
        return 1;
    }

    // ---- 新适配 ----
    auto migrated = Studio1211CoreMlInference::create(
        modelDirectory.string(), sharedAccess, domains::host);
    if (!migrated) {
        std::printf("  [FAIL] 新适配初始化失败：%s\n",
                    migrated.error().message().c_str());
        return 1;
    }
    auto flows = runProvider(*migrated.value(), *pool, access, first.value(),
                             second.value());
    if (!flows) {
        std::printf("  [FAIL] 新适配推理失败：%s\n",
                    flows.error().message().c_str());
        return 1;
    }
    check(migrated.value()->inferenceCount() == 1U, "推理计数加一");

    // ---- 被替换的那份 ----
    panostitchkit::DjiPisFlowAiCoreMlModel legacy;
    if (auto status = legacy.initialize(
            modelDirectory.string(),
            panostitchkit::DjiCoreMlComputeUnits::all);
        !status) {
        std::printf("  [FAIL] 遗留实现初始化失败：%s\n", status.message.c_str());
        return 1;
    }
    const panostitchkit::ConstImageView legacyFirst{
        bands[0].pixels.data(), kAiFlowInputWidth, kAiFlowInputHeight,
        bands[0].rowStride, panostitchkit::PixelFormat::rgba8};
    const panostitchkit::ConstImageView legacySecond{
        bands[1].pixels.data(), kAiFlowInputWidth, kAiFlowInputHeight,
        bands[1].rowStride, panostitchkit::PixelFormat::rgba8};
    auto legacyOutput = legacy.predictImages(legacyFirst, legacySecond);
    if (!legacyOutput) {
        std::printf("  [FAIL] 遗留实现推理失败\n");
        return 1;
    }
    const std::vector<float> legacyFlows[2] = {
        interleave(legacyOutput.value().half_bits[0]),
        interleave(legacyOutput.value().half_bits[1]),
    };

    // ---- 逐位相同 ----
    const std::vector<float>* migratedFlows[2] = {&flows.value().first,
                                                  &flows.value().second};
    const char* names[2] = {"firstToSecond", "secondToFirst"};
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const std::size_t count =
            differing(legacyFlows[slot], *migratedFlows[slot]);
        std::printf("  %-14s 峰值 %.4f，与遗留实现不同的元素 %zu / %zu\n",
                    names[slot], peakAbs(legacyFlows[slot]), count,
                    legacyFlows[slot].size());
        // **非空性守卫**：两条全零的流场也"逐位相同"。
        check(peakAbs(legacyFlows[slot]) > 0.01,
              std::string{names[slot]} + " 的遗留输出不是平的");
        check(count == 0U, std::string{names[slot]} + " 与遗留实现逐位相同");
    }
    check(differing(legacyFlows[0], legacyFlows[1]) != 0U,
          "两个方向的流场彼此不同");

    // ---- D-7 的判据：Core ML 与 CPU 复刻一致吗 ----
    //
    // Core ML 跑的是**转换之前**的那个模型。它与复刻一致，就说明复刻是对的、
    // 问题在 .rknn 的转换；不一致，就说明复刻要重查。
    {
        Studio1211HostInference cpu{sharedAccess, domains::host};
        auto reference = runProvider(cpu, *pool, access, first.value(),
                                     second.value());
        if (!reference) {
            std::printf("  [FAIL] CPU 复刻失败：%s\n",
                        reference.error().message().c_str());
            return 1;
        }
        const double agreement =
            correlation(reference.value().first, flows.value().first);
        std::printf("  D-7 判据：CPU 复刻峰值 %.4f，Core ML 峰值 %.4f，相关 %.4f\n",
                    peakAbs(reference.value().first),
                    peakAbs(flows.value().first), agreement);
        check(peakAbs(reference.value().first) > 1.0,
              "CPU 复刻给出了一个有幅度的流场");
        // **这条断言的是复刻与原模型一致。** 它红了说明复刻要重查，而那比
        // "某个后端不一致"严重得多——复刻是所有对照的基准。
        check(agreement > 0.98,
              "CPU 复刻与 Core ML（转换之前的那个模型）高度相关");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
