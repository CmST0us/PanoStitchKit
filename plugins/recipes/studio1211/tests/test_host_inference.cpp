// 第一个真实的 `InferenceProviding` 的契约。
//
// 与 kernel 派发那一套同样的规矩：钉的是**推理这件事本身**，不是模型的数值
// （那由 ai_flow 自己的逐位对照管着）。
//
//   * 不认识的模型标识、错的张量尺寸、一进一出的请求，都要被拒绝；
//   * 两条带进、两张流场出，**一次模型运行**；
//   * 写租约真的被 publish，发布出来的租约真的是只读的；
//   * outputs[0] 与 outputs[1] 的方向不能接反。
//
// 最后一条需要一个判据：夹具里第二条带相对第一条整体右移，于是正向流场的 x
// 分量与反向流场的 x 分量**符号相反**。两条带一模一样的话两个流场都是零，
// 那条断言就恒真——所以位移是这个夹具的关键，不是装饰。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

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
    descriptor.hasAlpha = false;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

// 一条带。竖条纹按 shift 平移，且**上下半幅的方向相反**。
//
// 位移随 y 变号不是花样：它让流场在纵向有一个已知的结构，于是"这一行的值真的
// 来自这一行"变得可观测。位移处处相同的话，把行跨度算错（字节 vs float）读到的
// 是另一行的值——而另一行的值和本行一模一样，整个错位完全看不出来。
Result<ImageSurface> makeStrip(HostResourcePool& pool,
                               HostResourceAccess& access, int shift) {
    const ImageDescriptor descriptor = modelInput();
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < descriptor.width; ++x) {
                const int signedShift =
                    y < descriptor.height / 2U ? shift : -shift;
                const int source = static_cast<int>(x) - signedShift;
                // 高对比竖条纹 + 一点纵向变化，避免整列相同导致纵向无梯度。
                const bool stripe = ((source / 12) & 1) != 0;
                const auto base = static_cast<std::uint8_t>(
                    stripe ? 220 - static_cast<int>(y % 8) * 4
                           : 30 + static_cast<int>(y % 8) * 4);
                row[x * 4U + 0U] = base;
                row[x * 4U + 1U] = base;
                row[x * 4U + 2U] = base;
                // alpha ≥ 129 表示有效；小于则该像素 RGB 按无效清零。
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

InferenceRequest makeRequest() {
    InferenceRequest request;
    request.model = kAiOverlapModel;
    request.input = modelInput();
    request.inputCount = 2;
    request.output = flowSurface();
    request.outputCount = 2;
    return request;
}

// 一张流场上下半幅各自的 x 分量和。
//
// 分上下两半是为了让**行位置**进入断言：夹具的位移上半幅为正、下半幅为负，
// 所以正确读出来的流场必须一半正一半负。整幅求和会把这个结构抹掉。
struct FlowHalves {
    double top = 0.0;
    double bottom = 0.0;
};

Result<FlowHalves> flowXSum(HostResourceAccess& access,
                            const ResourceLease& lease) {
    if (contains(lease.access(), Access::deviceWrite)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "submit 返回的租约仍然可写");
    }
    const ImageDescriptor descriptor = flowSurface();
    const ImageSurface surface{descriptor, lease};
    auto view = access.mapRead(surface);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    FlowHalves halves;
    // 跳开中间那条过渡带：位移在那里变号，模型给出的是两侧的混合，
    // 把它算进任何一半都会稀释符号。
    const std::uint32_t margin = descriptor.height / 8U;
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        const auto* row = reinterpret_cast<const float*>(
            plane.value().data + y * plane.value().rowStride);
        double rowSum = 0.0;
        for (std::uint32_t x = 0; x < descriptor.width; ++x) {
            rowSum += row[x * 2U];
        }
        if (y + margin < descriptor.height / 2U) {
            halves.top += rowSum;
        } else if (y > descriptor.height / 2U + margin) {
            halves.bottom += rowSum;
        }
    }
    return halves;
}

}  // namespace

int main() {
    std::printf("host AI 重叠推理的契约\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    Studio1211HostInference inference{
        std::make_shared<HostResourceAccess>(pool), domains::host};

    auto first = makeStrip(*pool, access, 0);
    auto second = makeStrip(*pool, access, 6);
    check(first.hasValue() && second.hasValue(), "夹具建起来了");
    if (!first || !second) return 1;
    const std::vector<ImageSurface> inputs{first.value(), second.value()};

    auto acquireTargets = [&](std::uint32_t count) {
        std::vector<WritableLease> targets;
        for (std::uint32_t index = 0; index < count; ++index) {
            auto target = pool->acquireImage(flowSurface());
            if (target) targets.push_back(std::move(target).value());
        }
        return targets;
    };

    // ---- supports() 要真的会说不 ----
    {
        check(inference.supports(makeRequest()), "认得自己的模型");

        InferenceRequest other = makeRequest();
        other.model = "studio1211.ai_overlap.v2";
        check(!inference.supports(other), "不认识的模型标识被拒绝");

        other = makeRequest();
        other.input.width = kAiFlowInputWidth / 2;
        check(!inference.supports(other),
              "输入张量尺寸不对被拒绝（provider 不替调用方缩放）");

        other = makeRequest();
        other.output.channels = ChannelOrder::rgba;
        check(!inference.supports(other), "输出不是两分量流场被拒绝");

        other = makeRequest();
        other.output.sample = SampleType::float16;
        other.output.bitsPerSample = 16;
        check(!inference.supports(other), "半精度流场被拒绝（不退化精度）");

        // 一进一出的请求必须在 supports() 就被拒：它即使跑通也是把模型跑两遍。
        other = makeRequest();
        other.inputCount = 1;
        check(!inference.supports(other), "一条带的请求被拒绝");
        other = makeRequest();
        other.outputCount = 1;
        check(!inference.supports(other), "只要一张流场的请求被拒绝");

        other = makeRequest();
        other.batch = 2;
        check(!inference.supports(other), "batch != 1 被拒绝");
    }

    // ---- 数量核对 ----
    {
        auto targets = acquireTargets(2);
        auto shorted = inference.submit(
            makeRequest(), std::span<const ImageSurface>{inputs.data(), 1U},
            std::span<WritableLease>{targets});
        check(!shorted, "输入少给一条被拒绝");

        auto single = acquireTargets(1);
        auto shortOut = inference.submit(makeRequest(), inputs,
                                         std::span<WritableLease>{single});
        check(!shortOut, "输出少给一张被拒绝");
    }

    // ---- 两条带格式必须相同 ----
    {
        ImageDescriptor bgra = modelInput();
        bgra.channels = ChannelOrder::bgra;
        auto lease = pool->acquireImage(bgra);
        auto publishedStrip = std::move(lease).value().publish(Completion{});
        if (publishedStrip) {
            const ImageSurface other{bgra, std::move(publishedStrip).value()};
            const std::vector<ImageSurface> mixed{first.value(), other};
            auto targets = acquireTargets(2);
            check(!inference.submit(makeRequest(), mixed,
                                    std::span<WritableLease>{targets}),
                  "两条带通道顺序不同被拒绝");
        }
    }

    // ---- 真推理：一次运行，两张流场，方向相反 ----
    {
        auto targets = acquireTargets(2);
        check(targets.size() == 2U, "申请两张流场");
        auto published = inference.submit(makeRequest(), inputs,
                                          std::span<WritableLease>{targets});
        check(published.hasValue(), "推理成功");
        if (published) {
            check(published.value().size() == 2U, "拿回两张流场");
            auto forward = flowXSum(access, published.value()[0]);
            auto backward = flowXSum(access, published.value()[1]);
            check(forward.hasValue() && backward.hasValue(), "两张都读得回来");
            if (forward && backward) {
                // 非空性守卫：两条带之间有真实位移，流场不能是零。
                check(forward.value().top != 0.0 &&
                          forward.value().bottom != 0.0,
                      "正向流场上下半幅都不是零");
                check(backward.value().top != 0.0 &&
                          backward.value().bottom != 0.0,
                      "反向流场上下半幅都不是零");

                // **符号要写死，不能写成"两者相反"。**
                // `(a>0) != (b>0)` 在交换 a、b 之下恒等——它检测不了自己
                // 声称要检测的那个交换。第一版就是这么写的，于是"把两张输出
                // 接反"那条变异完全惰性。这里直接钉每一张该是什么符号。
                check(forward.value().top > 0.0,
                      "outputs[0]（firstToSecond）上半幅 x 位移为正");
                check(backward.value().top < 0.0,
                      "outputs[1]（secondToFirst）上半幅 x 位移为负");

                // 位移在夹具里随 y 变号，所以同一张流场的上下半幅也必须变号。
                // 这条同时钉住行跨度：把以 float 计的跨度当字节用，读到的是
                // 别的行，上下结构随之消失。
                check((forward.value().top > 0.0) !=
                          (forward.value().bottom > 0.0),
                      "正向流场上下半幅符号相反（行跨度换算正确）");
                check((backward.value().top > 0.0) !=
                          (backward.value().bottom > 0.0),
                      "反向流场上下半幅符号相反");
            }
        }
        check(inference.inferenceCount() == 1U,
              "一次提交只跑一次模型（两张流场是同一次运行的产物）");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
