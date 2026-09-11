// RKNN 与 CPU 复刻跑同一份权重：等价性对照。
//
// 这是三步迁移法的第二步。第一步（新实现 + 契约测试）在
// `platforms/providers/rockchip-rknn/tests/test_rknn_inference.cpp`，但那个用例
// 手里**没有模型的预言器**：它能验"跑通了""不是全零""换掉一路输入结果会变"，
// 却无法判断 NCHW → 交错 rg 的转置、两路输入的槽位映射、alpha 门控的阈值是不是
// 都对——那些错法都不会崩，只会给出一个看起来仍然像流场的东西。
//
// 预言器是 `Studio1211HostInference`：同一个模型的 CPU 复刻，权重是同一批提取
// 出来的数据。**这一条对照才是"RKNN 这条路走对了"的证据。**
//
// ## 不要求逐位相同
//
// NPU 跑的是 FP16，CPU 复刻跑的是 FP32，两者的卷积累加顺序也不同。所以这里比
// 的是**相对误差**，而门限是量出来的、写在下面的，不是随手定的。
//
// 这一点与 `migration` 标签下其它对照不同，那些是同一精度的两份代码，要求逐位
// 一致。这里如实降级，并且把理由写出来——悄悄放宽门限而不说，等于让这条对照
// 以后再也拦不住任何东西。

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/rockchip/rknn_inference.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"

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

// 非周期的平滑纹理，整体横移 shift 像素。周期图案在平移之后对应关系是多义的，
// 那样两条路径都会给出各自的噪声，对照也就失去意义。
Result<ImageSurface> makeTexture(const std::shared_ptr<HostResourcePool>& pool,
                                 HostResourceAccess& access,
                                 const ImageDescriptor& descriptor,
                                 std::uint32_t shift) {
    auto acquired = pool->acquireImage(descriptor);
    if (!acquired) return std::move(acquired).error();
    WritableLease lease = std::move(acquired).value();
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        std::uint8_t* row = plane.value().data +
            static_cast<std::size_t>(y) * plane.value().rowStride;
        for (std::uint32_t x = 0; x < descriptor.width; ++x) {
            const double u = static_cast<double>(x + shift);
            const double v = static_cast<double>(y);
            const double base = 128.0 + 60.0 * std::sin(u * 0.0131) +
                40.0 * std::sin(v * 0.071 + u * 0.0053) +
                50.0 * std::sin(u * 0.0031 + 1.7);
            const auto clamp = [](double value) {
                return static_cast<std::uint8_t>(
                    value < 0.0 ? 0.0 : (value > 255.0 ? 255.0 : value));
            };
            row[x * 4U + 0U] = clamp(base);
            row[x * 4U + 1U] = clamp(base * 0.8 + 30.0);
            row[x * 4U + 2U] = clamp(255.0 - base);
            row[x * 4U + 3U] = 255U;
        }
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

Result<FlowPair> runOnce(InferenceProviding& provider,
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
        into[slot]->resize(static_cast<std::size_t>(request.output.width) *
                           request.output.height * 2U);
        for (std::uint32_t y = 0; y < request.output.height; ++y) {
            std::memcpy(into[slot]->data() +
                            static_cast<std::size_t>(y) *
                                request.output.width * 2U,
                        plane.value().data +
                            static_cast<std::size_t>(y) *
                                plane.value().rowStride,
                        static_cast<std::size_t>(request.output.width) * 2U *
                            sizeof(float));
        }
    }
    return pair;
}

struct Agreement {
    double maxAbsolute = 0.0;
    double meanAbsolute = 0.0;
    double referenceMaxAbsolute = 0.0;
    // 相关系数。**它才是"方向对不对"的判据**：一个被转置错的输出仍然可以有
    // 很小的平均差，但它与参考的相关性会塌掉。
    double correlation = 0.0;
};

Agreement compare(const std::vector<float>& reference,
                  const std::vector<float>& candidate) {
    Agreement result;
    double sumReference = 0.0;
    double sumCandidate = 0.0;
    const double count = static_cast<double>(reference.size());
    for (std::size_t at = 0; at < reference.size(); ++at) {
        const double difference = std::fabs(static_cast<double>(candidate[at]) -
                                            static_cast<double>(reference[at]));
        result.maxAbsolute = std::max(result.maxAbsolute, difference);
        result.meanAbsolute += difference;
        result.referenceMaxAbsolute = std::max(
            result.referenceMaxAbsolute, std::fabs(double(reference[at])));
        sumReference += reference[at];
        sumCandidate += candidate[at];
    }
    result.meanAbsolute /= count;
    const double meanReference = sumReference / count;
    const double meanCandidate = sumCandidate / count;
    double covariance = 0.0;
    double varianceReference = 0.0;
    double varianceCandidate = 0.0;
    for (std::size_t at = 0; at < reference.size(); ++at) {
        const double a = reference[at] - meanReference;
        const double b = candidate[at] - meanCandidate;
        covariance += a * b;
        varianceReference += a * a;
        varianceCandidate += b * b;
    }
    const double denominator =
        std::sqrt(varianceReference) * std::sqrt(varianceCandidate);
    result.correlation = denominator > 0.0 ? covariance / denominator : 0.0;
    return result;
}

}  // namespace

int main() {
    std::printf("RKNN 与 CPU 复刻的等价性对照\n");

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

    auto opened = RknnInference::create(kAiOverlapModel, modelPath, access,
                                        domains::host);
    if (!opened) {
        std::printf("  [FAIL] 打开模型失败：%s\n",
                    opened.error().message().c_str());
        return 1;
    }
    RknnInference& npu = *opened.value();
    Studio1211HostInference cpu{access, domains::host};

    InferenceRequest request;
    request.model = kAiOverlapModel;
    request.input = rgba8(npu.shape().inputWidth, npu.shape().inputHeight);
    request.inputCount = 2;
    request.output =
        flowDescriptor(npu.shape().outputWidth, npu.shape().outputHeight);
    request.outputCount = 2;
    // 两个 provider 必须对同一份请求给出同一个答案。一方接、另一方拒，
    // 说明同一个契约有两种解释——那时下面的数值对照比的就不是同一件事。
    check(npu.supports(request), "NPU 接受这份请求");
    check(cpu.supports(request), "CPU 复刻接受同一份请求");

    auto first = makeTexture(pool, reader, request.input, 0U);
    auto second = makeTexture(pool, reader, request.input, 8U);
    if (!first || !second) {
        std::printf("  [FAIL] 构造输入失败\n");
        return 1;
    }

    auto reference = runOnce(cpu, pool, reader, request, first.value(),
                             second.value());
    if (!reference) {
        std::printf("  [FAIL] CPU 复刻失败：%s\n",
                    reference.error().message().c_str());
        return 1;
    }
    auto candidate =
        runOnce(npu, pool, reader, request, first.value(), second.value());
    if (!candidate) {
        std::printf("  [FAIL] NPU 推理失败：%s\n",
                    candidate.error().message().c_str());
        return 1;
    }

    const std::pair<const char*, std::pair<const std::vector<float>*,
                                           const std::vector<float>*>>
        directions[2] = {
            {"firstToSecond",
             {&reference.value().first, &candidate.value().first}},
            {"secondToFirst",
             {&reference.value().second, &candidate.value().second}},
        };
    for (const auto& direction : directions) {
        const Agreement agreement =
            compare(*direction.second.first, *direction.second.second);
        std::printf(
            "  %-14s 参考峰值 %.4f，最大差 %.4f，平均差 %.4f，相关 %.4f\n",
            direction.first, agreement.referenceMaxAbsolute,
            agreement.maxAbsolute, agreement.meanAbsolute,
            agreement.correlation);
        // **非空断言。** 两条全零的流场彼此"完全一致"，而那什么也没证明。
        check(agreement.referenceMaxAbsolute > 0.01,
              std::string{direction.first} + " 的参考流场不是平的");
        // 相关性是方向的判据：转置错、槽位接反、分量互换，平均差都可能不大，
        // 但相关性会塌掉。
        check(agreement.correlation > 0.98,
              std::string{direction.first} + " 与 CPU 复刻高度相关");
        // 幅度的判据。FP16 与 FP32 的差落在参考峰值的百分之几，不是零。
        check(agreement.meanAbsolute < agreement.referenceMaxAbsolute * 0.05,
              std::string{direction.first} + " 的平均差在参考峰值的 5% 以内");
    }

    // 两个方向不能互换：把 NPU 的第一张拿去比 CPU 的第二张，相关性必须明显更差。
    // 没有这一条，上面两条对照在"两路输出接反了"时仍然会通过——因为它是按同样
    // 的顺序取的两对。
    {
        const Agreement crossed =
            compare(reference.value().first, candidate.value().second);
        std::printf("  交叉对照的相关：%.4f\n", crossed.correlation);
        check(crossed.correlation < 0.98,
              "两个方向不是同一张：交叉比对不该同样吻合");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
