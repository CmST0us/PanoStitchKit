// RKNN 适配器的等价性对照，外加 D-7 的验收。
//
// 这是三步迁移法的第二步。被替换的是 `src/internal/ordinary_rknn.hpp`（经由
// `DjiPisFlowAiCoreMlModel::initializeRknn`），所以**预言器是它**，不是模型的
// CPU 复刻：同一块 NPU、同一个 .rknn、同一套预处理，逐位相同才算迁对。
//
// ## 为什么不拿 CPU 复刻当预言器
//
// 第一版就是那么写的，结果四条断言全红。追下去查明了三件事，都在这台板子上
// 量过：
//
//   遗留 RKNN  vs 新适配器          相关 1.0000（逐位相同）
//   遗留 portable CPU vs 新 host provider  相关 1.0000
//   遗留 RKNN  vs 遗留 portable CPU  相关 −0.2001，峰值 1.14 对 19.34
//
// 也就是说：迁移的两侧各自都对，**分歧在 NPU 这条路本身**，而且早于这次重构。
// 那条分歧就是 D-7，它现在**修好了**：模型里四个 `align_corners` 的上采样在
// RKNN 2.3.2 里没有 NPU 目标，编译器把它们放到 CPU 上还返回成功，而板子上一个
// 夹在两个 NPU 算子之间的 CPU 算子交出来的是零（三算子最小图上量到）。重新导出
// 时那四步写成了两次常量矩阵乘（等价、且留在 NPU 上），板子上与 ONNX 参考相关
// 0.999999。
//
// 所以最后那一段从"断言缺陷仍在"改成了**正向验收**，而且断言两件事：相关高，
// **以及峰值同量级**——相关对整体缩放不敏感，而当初那个缺陷正是把峰值从 19.34
// 压到 1.14。只看相关会漏掉它。预言器仍然是遗留实现；CPU 复刻只在这一段出场。

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/rockchip/rknn_inference.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"

namespace {

using namespace pano;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::platforms::rockchip::RknnInference;
using pano::recipes::studio1211::kAiOverlapModel;
using pano::recipes::studio1211::Studio1211HostInference;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kInputWidth = 960;
constexpr std::uint32_t kInputHeight = 96;
constexpr std::uint32_t kOutputWidth = 480;
constexpr std::uint32_t kOutputHeight = 48;
constexpr std::size_t kFlowElements =
    static_cast<std::size_t>(kOutputWidth) * kOutputHeight * 2U;

ImageDescriptor rgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

ImageDescriptor flowDescriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::float32;
    descriptor.channels = ChannelOrder::rg;
    descriptor.bitsPerSample = 32;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

// 非周期的平滑纹理，整体横移 shift 像素。
//
// **不用竖条纹。** 周期图案平移之后对应关系是多义的（孔径问题），两条路径都会
// 给出各自的噪声，对照也就失去意义。三个不可公度的正弦在 960 像素内不重复。
std::uint8_t textureSample(std::uint32_t x, std::uint32_t y, std::uint32_t shift,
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

std::vector<std::uint8_t> makePixels(std::uint32_t shift) {
    std::vector<std::uint8_t> pixels(
        static_cast<std::size_t>(kInputWidth) * kInputHeight * 4U);
    for (std::uint32_t y = 0; y < kInputHeight; ++y) {
        for (std::uint32_t x = 0; x < kInputWidth; ++x) {
            std::uint8_t* pixel =
                pixels.data() + (static_cast<std::size_t>(y) * kInputWidth + x) * 4U;
            for (unsigned channel = 0; channel < 3U; ++channel) {
                pixel[channel] = textureSample(x, y, shift, channel);
            }
            pixel[3] = 255U;
        }
    }
    return pixels;
}

// 把同一批像素搬进资源域，交出一张只读面。
Result<ImageSurface> upload(const std::shared_ptr<HostResourcePool>& pool,
                            HostResourceAccess& access,
                            const ImageDescriptor& descriptor,
                            const std::vector<std::uint8_t>& pixels) {
    auto acquired = pool->acquireImage(descriptor);
    if (!acquired) return std::move(acquired).error();
    WritableLease lease = std::move(acquired).value();
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        std::memcpy(plane.value().data +
                        static_cast<std::size_t>(y) * plane.value().rowStride,
                    pixels.data() +
                        static_cast<std::size_t>(y) * descriptor.width * 4U,
                    static_cast<std::size_t>(descriptor.width) * 4U);
    }
    view.value().reset();
    auto published = std::move(lease).publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

struct FlowPair {
    std::vector<float> first;
    std::vector<float> second;
};

Result<FlowPair> runProvider(InferenceProviding& provider,
                             const std::shared_ptr<HostResourcePool>& pool,
                             HostResourceAccess& access,
                             const InferenceRequest& request,
                             const ImageSurface& a, const ImageSurface& b) {
    WritableLease targets[2];
    for (unsigned slot = 0; slot < 2U; ++slot) {
        auto acquired = pool->acquireImage(request.output);
        if (!acquired) return std::move(acquired).error();
        targets[slot] = std::move(acquired).value();
    }
    const ImageSurface sources[2] = {a, b};
    auto leases = provider.submit(request, std::span{sources, 2},
                                  std::span{targets, 2});
    if (!leases) return std::move(leases).error();

    FlowPair pair;
    std::vector<float>* into[2] = {&pair.first, &pair.second};
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const ImageSurface surface{request.output, leases.value()[slot]};
        auto view = access.mapRead(surface);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        into[slot]->resize(kFlowElements);
        for (std::uint32_t y = 0; y < request.output.height; ++y) {
            std::memcpy(into[slot]->data() +
                            static_cast<std::size_t>(y) * request.output.width * 2U,
                        plane.value().data +
                            static_cast<std::size_t>(y) * plane.value().rowStride,
                        static_cast<std::size_t>(request.output.width) * 2U *
                            sizeof(float));
        }
    }
    return pair;
}

// 遗留实现交出的是 NCHW 的半精度位型。转成与新适配器同一种表示，才能逐位比。
//
// 这一步**必须**写出来：遗留那边一整张 x 分量在前、一整张 y 分量在后，而这一侧
// 的面是交错的。省掉这一步的比较会"发现"两边不同，然后让人去改本来正确的代码。
std::vector<float> interleave(const std::vector<std::uint16_t>& planar) {
    std::vector<float> flow(kFlowElements);
    const std::size_t plane =
        static_cast<std::size_t>(kOutputHeight) * kOutputWidth;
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

std::size_t differingElements(const std::vector<float>& a,
                              const std::vector<float>& b) {
    std::size_t count = 0;
    for (std::size_t at = 0; at < a.size(); ++at) {
        if (a[at] != b[at]) ++count;
    }
    return count;
}

}  // namespace

int main() {
    std::printf("RKNN 适配器与遗留实现的等价性对照\n");

#ifdef PANO_RKNN_TEST_MODEL
    const std::string modelPath = PANO_RKNN_TEST_MODEL;
#else
    const std::string modelPath;
#endif
    if (!pano::platforms::rockchip::rknnAvailable() || modelPath.empty()) {
        std::printf("  这台机器上没有 RKNN 运行时或没有模型，跳过\n");
        return 77;
    }

    auto pool = HostResourcePool::create();
    auto access = std::make_shared<HostResourceAccess>(pool);
    HostResourceAccess reader{pool};

    const std::vector<std::uint8_t> firstPixels = makePixels(0U);
    const std::vector<std::uint8_t> secondPixels = makePixels(8U);
    const ImageDescriptor inputDescriptor = rgba8(kInputWidth, kInputHeight);
    auto first = upload(pool, reader, inputDescriptor, firstPixels);
    auto second = upload(pool, reader, inputDescriptor, secondPixels);
    if (!first || !second) {
        std::printf("  [FAIL] 构造输入失败\n");
        return 1;
    }

    InferenceRequest request;
    request.model = kAiOverlapModel;
    request.input = inputDescriptor;
    request.inputCount = 2;
    request.output = flowDescriptor(kOutputWidth, kOutputHeight);
    request.outputCount = 2;

    // ---- 新适配器 ----
    auto opened = RknnInference::create(kAiOverlapModel, modelPath, access,
                                        domains::host);
    if (!opened) {
        std::printf("  [FAIL] 打开模型失败：%s\n",
                    opened.error().message().c_str());
        return 1;
    }
    check(opened.value()->shape().inputWidth == kInputWidth &&
              opened.value()->shape().outputWidth == kOutputWidth,
          "从 .rknn 查出来的几何与这个用例假定的一致");
    auto migrated = runProvider(*opened.value(), pool, reader, request,
                                first.value(), second.value());
    if (!migrated) {
        std::printf("  [FAIL] 新适配器推理失败：%s\n",
                    migrated.error().message().c_str());
        return 1;
    }

    // ---- 被替换的遗留实现 ----
    const panostitchkit::ConstImageView legacyFirst{
        firstPixels.data(), kInputWidth, kInputHeight,
        static_cast<std::size_t>(kInputWidth) * 4U,
        panostitchkit::PixelFormat::rgba8};
    const panostitchkit::ConstImageView legacySecond{
        secondPixels.data(), kInputWidth, kInputHeight,
        static_cast<std::size_t>(kInputWidth) * 4U,
        panostitchkit::PixelFormat::rgba8};
    panostitchkit::DjiPisFlowAiCoreMlModel legacy;
    if (auto init = legacy.initializeRknn(modelPath); !init) {
        std::printf("  [FAIL] 遗留实现初始化失败：%s\n", init.message.c_str());
        return 1;
    }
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
    //
    // 同一块 NPU、同一个 .rknn、同一套预处理，没有任何理由不逐位相同。
    // 放宽成"接近"会让这条对照以后拦不住 alpha 阈值、通道顺序、NCHW 转置
    // 这三类改动中的任何一类——它们都只让结果"差一点"。
    const std::vector<float>* migratedFlows[2] = {&migrated.value().first,
                                                  &migrated.value().second};
    const char* names[2] = {"firstToSecond", "secondToFirst"};
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const std::size_t differing =
            differingElements(legacyFlows[slot], *migratedFlows[slot]);
        std::printf("  %-14s 峰值 %.4f，与遗留实现不同的元素 %zu / %zu\n",
                    names[slot], peakAbs(legacyFlows[slot]), differing,
                    kFlowElements);
        // **非空断言。** 两张全零的流场也"逐位相同"，而那什么都没证明。
        check(peakAbs(legacyFlows[slot]) > 0.01,
              std::string{names[slot]} + " 的遗留输出不是平的");
        check(differing == 0U,
              std::string{names[slot]} + " 与遗留实现逐位相同");
    }
    // 两个方向不是同一张：都为 0 或两路输出接到同一块时上面两条仍会通过。
    check(differingElements(legacyFlows[0], legacyFlows[1]) != 0U,
          "两个方向的流场彼此不同");
    // 交叉比对必须不成立，否则"逐位相同"只是因为两张碰巧一样。
    check(differingElements(legacyFlows[0], *migratedFlows[1]) != 0U,
          "第一个方向不与另一个方向的迁移结果相同");

    // ---- D-7 的验收 ----
    //
    // 同一份权重的 CPU 复刻。新 host provider 与遗留 portable CPU 后端一致
    // （量到相关 1.0000），所以下面这两条说的是 NPU 这条路本身。
    Studio1211HostInference cpu{access, domains::host};
    auto reference = runProvider(cpu, pool, reader, request, first.value(),
                                 second.value());
    if (!reference) {
        std::printf("  [FAIL] CPU 复刻失败：%s\n",
                    reference.error().message().c_str());
        return 1;
    }
    const double agreement =
        correlation(reference.value().first, legacyFlows[0]);
    const double cpuPeak = peakAbs(reference.value().first);
    const double npuPeak = peakAbs(legacyFlows[0]);
    std::printf("  D-7 验收：CPU 复刻峰值 %.4f，NPU 峰值 %.4f，相关 %.4f\n",
                cpuPeak, npuPeak, agreement);
    check(cpuPeak > 1.0, "CPU 复刻给出了一个有幅度的流场");
    check(agreement > 0.98,
          "NPU 的输出与同一份权重的 CPU 复刻相关");
    // 峰值这一条不是重复：相关对整体缩放不敏感，而 D-7 的旧行为正是峰值 1.14
    // 对 19.34。NPU 是 fp16、复刻是 fp32 累加，所以允许百分之几的差。
    check(npuPeak > 0.9 * cpuPeak && npuPeak < 1.1 * cpuPeak,
          "NPU 与 CPU 复刻的流场峰值同量级");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
