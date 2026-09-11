// RKNN 的 `InferenceProviding` 契约。
//
// 这个用例分成两半，**两半都必须有断言**：
//
//   * 没有 NPU 的机器上跑"不可用"那一份的契约——`create()` 拒绝、理由是
//     unsupported。这一半在 macOS 上每次都跑，所以"没有 NPU 时会发生什么"
//     不是只有插上板子才知道的事。
//   * 有 NPU 的机器上打开真模型，核对**从文件里查出来的**几何，跑一次真的
//     推理，并验证拒绝路径。
//
// 一个只在板子上有断言、在别处直接 return 0 的用例，等于在 macOS 上报了一次
// 假的通过。所以这里没有 `SKIP`：两边都有要验的东西。

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/rockchip/rknn_inference.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::rockchip;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr const char* kIdentity = "studio1211.ai_overlap";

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

ImageDescriptor flow(std::uint32_t width, std::uint32_t height) {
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
// **不用竖条纹。** 周期图案平移半个周期之后对应关系是多义的（孔径问题），
// 模型给出的会是噪声而不是一个方向明确的流场——第一版正是这么写的，于是
// "有位移"与"两张相同"的流场量级几乎一样，看起来像是代码错了。这里用三个
// 不可公度的正弦叠加，在 960 像素内不重复，横向梯度处处非零。
//
// opaque=false 时把 alpha 压到阈值以下，用来检验 alpha 门控是不是真的承重。
Result<ImageSurface> makeStripes(const std::shared_ptr<HostResourcePool>& pool,
                                 HostResourceAccess& access,
                                 const ImageDescriptor& descriptor,
                                 std::uint32_t shift, bool opaque) {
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
            row[x * 4U + 3U] = opaque ? 255U : 0U;
        }
    }
    view.value().reset();
    auto published = std::move(lease).publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

// 一次推理 + 把两张流场读回主机。
struct FlowPair {
    std::vector<float> first;
    std::vector<float> second;
};

Result<FlowPair> runOnce(RknnInference& inference,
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
    auto leases = inference.submit(request, std::span{sources, 2},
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

bool anyNonZero(const std::vector<float>& values) {
    for (float value : values) {
        if (value != 0.0F) return true;
    }
    return false;
}

// 交错 rg 面里某一个分量的平均绝对值。
double meanAbsComponent(const std::vector<float>& flow, std::size_t component) {
    double total = 0.0;
    std::size_t count = 0;
    for (std::size_t at = component; at < flow.size(); at += 2U) {
        total += std::fabs(static_cast<double>(flow[at]));
        ++count;
    }
    return count == 0U ? 0.0 : total / static_cast<double>(count);
}

}  // namespace

int main() {
    std::printf("RKNN 的推理契约\n");

    auto pool = HostResourcePool::create();
    auto access = std::make_shared<HostResourceAccess>(pool);
    HostResourceAccess reader{pool};

#ifdef PANO_RKNN_TEST_MODEL
    const std::string modelPath = PANO_RKNN_TEST_MODEL;
#else
    const std::string modelPath;
#endif
    const bool available = rknnAvailable();
    std::printf("  RKNN 运行时：%s；模型：%s\n", available ? "有" : "没有",
                modelPath.empty() ? "(未配置)" : modelPath.c_str());

    // ---- 到处都成立：读不到的模型文件一定失败 ----
    {
        auto refused = RknnInference::create(
            kIdentity, "/nonexistent/definitely-not-a-model.rknn", access,
            domains::host);
        check(!refused, "打不开的模型文件被拒绝");
    }
    // 访问器缺失时同样失败。没有它就没有地方读输入、写输出——拿到一个能
    // 构造却在第一帧崩掉的对象，比构造失败更糟。
    {
        auto refused =
            RknnInference::create(kIdentity, modelPath, nullptr, domains::host);
        check(!refused, "没有资源访问器时被拒绝");
    }

    if (!available) {
        // "不可用"那一份的契约：理由必须是 unsupported，而不是 ioError。
        // 两者的区别对调用方是实的：前者说"换条路"，后者说"这个文件有问题"。
        auto refused =
            RknnInference::create(kIdentity, modelPath, access, domains::host);
        check(!refused, "没有 RKNN 运行时时 create() 失败");
        if (!refused) {
            check(refused.error().code() == ErrorCode::unsupported,
                  "理由是 unsupported：这台机器没有 NPU，不是模型有问题");
            check(refused.error().domain() == domain::platform,
                  "错误归属 platform 域");
        }
        if (failures != 0) {
            std::printf("\n%d 处不满足\n", failures);
            return 1;
        }
        std::printf("\n全部通过（没有 NPU 的那一半）\n");
        return 0;
    }

    if (modelPath.empty()) {
        std::printf("  [FAIL] 有 RKNN 运行时却没有配置模型路径\n");
        return 1;
    }

    // ---- 有 NPU：打开真模型 ----
    auto opened =
        RknnInference::create(kIdentity, modelPath, access, domains::host);
    if (!opened) {
        std::printf("  [FAIL] 打开模型失败：%s\n",
                    opened.error().message().c_str());
        return 1;
    }
    RknnInference& inference = *opened.value();
    const RknnModelShape shape = inference.shape();
    std::printf("  模型几何：%ux%u → %ux%u，核 %.*s\n", shape.inputWidth,
                shape.inputHeight, shape.outputWidth, shape.outputHeight,
                int(inference.coreMask().size()), inference.coreMask().data());
    // 几何是从文件里查出来的，不是写死的常量——但它必须与这个模型的事实一致。
    check(shape.inputWidth == 960 && shape.inputHeight == 96,
          "查出来的输入几何是 960x96");
    check(shape.outputWidth == 480 && shape.outputHeight == 48,
          "查出来的输出几何是 480x48");
    check(!inference.coreMask().empty(), "报告了实际生效的核");

    InferenceRequest request;
    request.model = kIdentity;
    request.input = rgba8(shape.inputWidth, shape.inputHeight);
    request.inputCount = 2;
    request.output = flow(shape.outputWidth, shape.outputHeight);
    request.outputCount = 2;

    // ---- supports()：接什么、拒什么 ----
    check(inference.supports(request), "接受声明正确的请求");
    {
        InferenceRequest other = request;
        other.model = "someone.else";
        check(!inference.supports(other), "模型标识不同的请求被拒绝");
    }
    {
        InferenceRequest single = request;
        single.outputCount = 1;
        check(!inference.supports(single),
              "只要一张输出的请求被拒绝：那是把模型跑两遍");
    }
    {
        InferenceRequest batched = request;
        batched.batch = 2;
        check(!inference.supports(batched), "batch 不是 1 的请求被拒绝");
    }
    {
        InferenceRequest resized = request;
        resized.input = rgba8(shape.inputWidth / 2U, shape.inputHeight);
        check(!inference.supports(resized),
              "输入尺寸不是模型尺寸时拒绝，而不是自己缩放");
    }
    {
        InferenceRequest wrongFlow = request;
        wrongFlow.output.channels = ChannelOrder::rgba;
        check(!inference.supports(wrongFlow), "输出不是两分量流场时拒绝");
    }
    {
        InferenceRequest halfFlow = request;
        halfFlow.output.sample = SampleType::float16;
        halfFlow.output.bitsPerSample = 16;
        check(!inference.supports(halfFlow), "输出不是 float32 时拒绝");
    }

    // ---- 真的跑一次 ----
    auto first = makeStripes(pool, reader, request.input, 0U, true);
    auto second = makeStripes(pool, reader, request.input, 8U, true);
    if (!first || !second) {
        std::printf("  [FAIL] 构造输入失败\n");
        return 1;
    }

    auto flows =
        runOnce(inference, pool, reader, request, first.value(), second.value());
    if (!flows) {
        std::printf("  [FAIL] 推理失败：%s\n", flows.error().message().c_str());
        return 1;
    }
    check(inference.inferenceCount() == 1, "推理计数加一");
    check(flows.value().first.size() ==
              static_cast<std::size_t>(shape.outputWidth) * shape.outputHeight *
                  2U,
          "第一张流场的元素数正确");
    // **非空断言。** 全零的输出会让下面所有"两张不同"的比较都毫无意义。
    check(anyNonZero(flows.value().first), "第一张流场不是全零");
    check(anyNonZero(flows.value().second), "第二张流场不是全零");
    // 两个方向是两次不同的结果。相等意味着两路输出接到了同一块，
    // 或者两路输入被喂成了同一张——两种错都不会报错。
    check(flows.value().first != flows.value().second,
          "两个方向的流场不相同");
    for (float value : flows.value().first) {
        if (!std::isfinite(value)) {
            check(false, "流场里出现了非有限值");
            break;
        }
    }

    // **两路输入不能接到同一块。** 喂两张完全相同的图，结果必须与一张有位移时
    // 不同——两路都读同一个缓冲时这两次会给出完全一样的流场。
    //
    // 这里刻意**不**断言"静止时流场接近零"或"横移给出以 x 为主的流场"。那两条
    // 听起来像物理常识，但它们是对**模型行为**的断言，而这个用例手里没有模型的
    // 预言器——第一版写了这两条，量级确实对不上（|x|=0.04 而 |y|=0.13），却无法
    // 判断是转置写错了还是模型对合成纹理本来就不这么反应。真正的预言器是同一
    // 份权重的 CPU 复刻，那条对照在 `tests/test_migration_rknn_inference.cpp`。
    {
        auto still = runOnce(inference, pool, reader, request, first.value(),
                             first.value());
        check(bool(still), "两张相同的输入也能跑完");
        if (still) {
            std::printf("  |x| 均值：有位移 %.4f，两张相同 %.4f\n",
                        meanAbsComponent(flows.value().first, 0U),
                        meanAbsComponent(still.value().first, 0U));
            check(still.value().first != flows.value().first,
                  "第二路输入确实参与了推理：换掉它结果就变了");
        }
    }

    // alpha 门控承重吗：把两张输入都压成透明，结果必须与不透明时不同。
    {
        auto blankA = makeStripes(pool, reader, request.input, 0U, false);
        auto blankB = makeStripes(pool, reader, request.input, 8U, false);
        if (blankA && blankB) {
            auto blanked = runOnce(inference, pool, reader, request,
                                   blankA.value(), blankB.value());
            check(bool(blanked), "透明输入也能跑完");
            if (blanked) {
                check(blanked.value().first != flows.value().first,
                      "alpha 低于阈值的像素确实被当成黑色喂进去了");
            }
        }
    }

    // ---- 提交期的拒绝 ----
    {
        // 两路输出是同一块：第二次会覆盖第一次，下游拿到的两个方向完全相同。
        auto acquired = pool->acquireImage(request.output);
        auto spare = pool->acquireImage(request.output);
        if (acquired && spare) {
            WritableLease targets[2];
            targets[0] = std::move(acquired).value();
            // 用同一个 allocation 造第二个写租约。这正是 `WritableLease`
            // 要排除的情形，所以这里只能手工构造出来验它被拦下。
            targets[1] = WritableLease{targets[0].descriptor(), pool};
            const ImageSurface sources[2] = {first.value(), second.value()};
            auto refused = inference.submit(request, std::span{sources, 2},
                                            std::span{targets, 2});
            check(!refused, "两路输出是同一块分配时被拒绝");
            if (!refused) {
                check(refused.error().code() == ErrorCode::invalidArgument,
                      "理由是参数不对");
            }
        }
    }
    {
        // 提交的描述与请求不一致：请求是筛候选时用的那份事实，换一份就等于
        // 绕过了筛选。
        ImageDescriptor smaller = request.input;
        smaller.validRegion = Rect{0, 0, smaller.width / 2U, smaller.height};
        const ImageSurface mismatched{smaller, first.value().lease()};
        const ImageSurface sources[2] = {mismatched, second.value()};
        WritableLease targets[2];
        auto a = pool->acquireImage(request.output);
        auto b = pool->acquireImage(request.output);
        if (a && b) {
            targets[0] = std::move(a).value();
            targets[1] = std::move(b).value();
            auto refused = inference.submit(request, std::span{sources, 2},
                                            std::span{targets, 2});
            check(!refused, "提交的输入描述与请求不一致时被拒绝");
        }
    }
    {
        // 数量不一致：只给一张输入。
        const ImageSurface sources[1] = {first.value()};
        WritableLease targets[2];
        auto a = pool->acquireImage(request.output);
        auto b = pool->acquireImage(request.output);
        if (a && b) {
            targets[0] = std::move(a).value();
            targets[1] = std::move(b).value();
            auto refused = inference.submit(request, std::span{sources, 1},
                                            std::span{targets, 2});
            check(!refused, "输入数量与请求声明不一致时被拒绝");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
