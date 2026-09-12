// P4 出口门的证据：**新增配方不需要修改导出主流程**。
//
// 这个文件把 HighPrecision 这个**全新的配方**接到 `studio1211` 已经在用的那条
// 链上——同一个 `ComputeProviding` 协议、同一个 `PlanCompiler`、同一个
// `StageExecutor`、同一个主机资源域——**Runtime 与 Kit 一行都没改**。
//
// 它跑得通这件事本身就是那句话的证明。所以这里的断言不只是"渲染对不对"，
// 更是"这条路走得通而且没有为它开后门"：
//
//   * 计划编译走的是同一个 `PlanCompiler`，探针也是同一套机制；
//   * 派发走的是同一个 `StageExecutor`，按名字解析 provider；
//   * 两个配方的 kernel 名互不认识——把 studio1211 的请求喂给它要被拒绝。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/highprecision/compute.hpp"
#include "pano/recipes/highprecision/prepare.hpp"
#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::highprecision;
using pano::platforms::host::HostDeviceServices;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr BackendDeviceID kHostDevice{20};
constexpr CameraID kEye{0};
constexpr std::uint32_t kSourceWidth = 1536;
constexpr std::uint32_t kSourceHeight = 192;
constexpr std::uint32_t kOutWidth = 768;
constexpr std::uint32_t kOutHeight = 96;

ImageDescriptor bgra8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

Result<ImageSurface> makeEye(HostResourcePool& pool,
                             HostResourceAccess& access) {
    const ImageDescriptor descriptor = bgra8(kSourceWidth, kSourceHeight);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kSourceHeight; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < kSourceWidth; ++x) {
                // 边缘给强梯度——REFLECT_101 只在边界附近体现。
                const bool edge = x < 3U || y < 3U || x + 3U >= kSourceWidth ||
                                  y + 3U >= kSourceHeight;
                row[x * 4U + 0U] = edge
                    ? static_cast<std::uint8_t>(250U - (x * 13U) % 256U)
                    : static_cast<std::uint8_t>((x * 7U + y * 3U) % 256U);
                row[x * 4U + 1U] =
                    edge ? 7U : static_cast<std::uint8_t>((x * 11U + y) % 256U);
                row[x * 4U + 2U] =
                    static_cast<std::uint8_t>((x + y * 29U) % 256U);
                row[x * 4U + 3U] =
                    static_cast<std::uint8_t>(255U - (x * 5U) % 256U);
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

// 配方侧的绑定：它知道参数布局，不知道计划把这一步排到了哪里。
class PrepareBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        const std::span<const ImageSurface> previous = produced.previous();
        if (!previous.empty()) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "预处理是第一个 stage，不该有上游输出");
        }
        const CameraObservation* eye = frames.observation(kEye);
        if (eye == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧没有这一路");
        }
        PrepareKernelParameters params;
        params.outputWidth = kOutWidth;
        params.outputHeight = kOutHeight;
        StageInputs inputs;
        inputs.images = {eye->image};
        inputs.parameters.resize(sizeof(params));
        std::memcpy(inputs.parameters.data(), &params, sizeof(params));
        return inputs;
    }
};

}  // namespace

int main() {
    std::printf("P4：新增配方接到现有执行链上\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto services = std::make_shared<HostDeviceServices>(pool, 0);

    auto eye = makeEye(*pool, access);
    check(eye.hasValue(), "夹具");
    if (!eye) return 1;

    DeviceCatalog catalog;
    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{1};
    host.backend = kHostDevice;
    host.name = "Host CPU";
    host.domains = {domains::host};
    (void)catalog.add(host);

    ProviderRegistry registry;
    auto compute = std::make_shared<HighPrecisionHostCompute>(
        std::make_shared<HostResourceAccess>(pool), domains::host);
    check(registry.add<ComputeProviding>("host.highprecision", kHostDevice,
                                         compute)
              .operator bool(),
          "注册 HighPrecision 的 host kernel");

    // ---- supports 的每一条判据各有一个用例 ----
    //
    // **每条拒绝都要从一份合法请求改一个字段。** 拿一份处处不同的请求去验
    // "名字不对被拒"，会被别的字段顺带挡住——那样名字那条检查怎么改都测不出来。
    const auto validRequest = [&] {
        ComputeRequest request;
        request.kernel = kPrepareKernel;
        request.imageInputCount = 1;
        request.bufferInputCount = 0;
        request.outputCount = 1;
        request.output = bgra8(kOutWidth, kOutHeight);
        request.parameterBytes = sizeof(PrepareKernelParameters);
        return request;
    };
    {
        check(compute->supports(validRequest()), "合法请求被接受（非空性守卫）");

        // 两个配方的 kernel 名互不认识。**其余字段与合法请求完全一致**，
        // 所以只有名字那条检查能拦住它。
        ComputeRequest other = validRequest();
        other.kernel = "studio1211.pano_rect";
        check(!compute->supports(other),
              "HighPrecision 的 provider 不认 studio1211 的 kernel");

        other = validRequest();
        other.imageInputCount = 2;
        check(!compute->supports(other), "多给一张输入被拒绝");
        other = validRequest();
        other.bufferInputCount = 1;
        check(!compute->supports(other), "给缓冲输入被拒绝（这个 kernel 不要）");
        other = validRequest();
        other.outputCount = 2;
        check(!compute->supports(other), "要两张输出被拒绝");
        other = validRequest();
        other.parameterBytes = sizeof(PrepareKernelParameters) - 1U;
        check(!compute->supports(other), "参数字节数不对被拒绝");
        other = validRequest();
        other.output.sample = SampleType::float16;
        other.output.bitsPerSample = 16;
        check(!compute->supports(other), "非 8 位输出被拒绝");
    }

    // ---- 计划编译：同一个 PlanCompiler，同一套探针机制 ----
    auto graph = buildStageGraph(kOutWidth, kOutHeight);
    check(graph.hasValue(), "配方产出自己的 stage 图");
    if (!graph) return 1;
    check(graph.value().stages.size() == 1U, "一个 stage");
    check(graph.value().stages.front().computeProbe.has_value(),
          "带着自己的 kernel 探针");

    const CapabilityGraph capabilityGraph{catalog, registry};
    pano::testing::FakeInterop interop;
    PlanCompiler compiler{catalog, capabilityGraph, interop};
    ExecutionPolicy policy;
    auto plan = compiler.compile(graph.value(), policy);
    check(plan.hasValue(), "计划编译成功（用的是同一个 PlanCompiler）");
    if (!plan) {
        std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
        return 1;
    }
    check(plan.value().stages().front().provider == "host.highprecision",
          "选中了这个配方注册的那个 provider");

    // ---- 派发：同一个 StageExecutor ----
    const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1},
                          {CameraObservation{kEye, MediaTime{}, eye.value()}}};
    StageExecutor executor{plan.value(), registry, kHostDevice, services};
    check(executor.bindStage(kPrepareStage, std::make_shared<PrepareBinding>())
              .operator bool(),
          "绑定预处理 stage");
    auto outputs = executor.run(frames);
    check(outputs.hasValue(), "执行成功（用的是同一个 StageExecutor）");
    if (!outputs) {
        std::printf("  [调试] %s\n", outputs.error().message().c_str());
        return 1;
    }
    check(outputs.value().size() == 1U, "一张输出");
    check(compute->dispatchCount() == 1U, "派发了一次");

    // ---- submit 的每一条校验 ----
    {
        const auto targets = [&](std::uint32_t count) {
            std::vector<WritableLease> leases;
            for (std::uint32_t i = 0; i < count; ++i) {
                auto lease = pool->acquireImage(bgra8(kOutWidth, kOutHeight));
                if (lease) leases.push_back(std::move(lease).value());
            }
            return leases;
        };
        PrepareKernelParameters params;
        params.outputWidth = kOutWidth;
        params.outputHeight = kOutHeight;
        const auto bytesOf = [](const PrepareKernelParameters& value) {
            return std::span<const std::byte>{
                reinterpret_cast<const std::byte*>(&value), sizeof(value)};
        };
        const std::vector<ImageSurface> images{eye.value()};

        // 参数块里的尺寸必须与输出描述对得上。
        //
        // **要用比输出描述更小的尺寸。** 更大的会被下游的"只做缩小"顺带挡住，
        // 于是这条检查怎么改都测不出来；更小的下游照跑，只会往一张 768×96 的
        // 面里写进一张 384×48 的图——**不报错**，剩下的行是未初始化的。
        PrepareKernelParameters wrongSize = params;
        wrongSize.outputWidth = kOutWidth / 2U;
        wrongSize.outputHeight = kOutHeight / 2U;
        auto one = targets(1);
        check(!compute->submit(validRequest(), images, {}, bytesOf(wrongSize),
                               std::span<WritableLease>{one}),
              "参数尺寸小于输出描述同样被拒绝");

        // 输入与输出的通道顺序必须一致——混了会让红蓝互换而不报错。
        ComputeRequest swapped = validRequest();
        swapped.output.channels = ChannelOrder::rgba;
        auto two = targets(1);
        check(!compute->submit(swapped, images, {}, bytesOf(params),
                               std::span<WritableLease>{two}),
              "输入与输出通道顺序不一致被拒绝");

        // 别的资源域的输入要被拒绝——这个 adapter 不做跨域搬运。
        auto foreignPool = pano::testing::FakeResourcePool::make(
            ResourceDomainID{"test.foreign"},
            Access::deviceRead | Access::hostMappable);
        auto foreignLease = foreignPool->acquire(
            static_cast<std::uint64_t>(kSourceWidth) * kSourceHeight * 4U, {});
        if (foreignLease) {
            auto publishedForeign =
                std::move(foreignLease).value().publish(Completion{});
            if (publishedForeign) {
                const ImageSurface foreign{bgra8(kSourceWidth, kSourceHeight),
                                           std::move(publishedForeign).value()};
                const std::vector<ImageSurface> elsewhere{foreign};
                auto three = targets(1);
                auto refused = compute->submit(validRequest(), elsewhere, {},
                                               bytesOf(params),
                                               std::span<WritableLease>{three});
                check(!refused, "别的资源域的输入被拒绝");
                if (!refused) {
                    // **错误码要说清是跨域。** 资源池查表时也会拒绝别的域的
                    // 描述符，但它报的是 invalidArgument（"池里没有这个分配"）
                    // ——那对跨域错误是误导，会让人去查生命周期。
                    check(refused.error().code() ==
                              ErrorCode::incompatibleSurface,
                          "理由是面不兼容（跨域），不是查不到");
                }
            }
        }
    }

    // ---- 结果与直接调用配方函数**逐字节相同** ----
    //
    // 这一条是"链路没有偷偷改数值"的判据：经过计划编译、租约、映射之后出来的
    // 像素，必须与直接调 downsamplePyramid + resizeArea 完全一样。
    {
        auto view = access.mapRead(outputs.value().front());
        check(view.hasValue(), "输出可读");
        auto source = access.mapRead(eye.value());
        check(source.hasValue(), "输入可读");
        if (view && source) {
            auto plane = view.value()->plane(0U);
            auto sourcePlane = source.value()->plane(0U);
            if (plane && sourcePlane) {
                const platforms::host::ImageSpan span{
                    sourcePlane.value().data, sourcePlane.value().rowStride,
                    eye.value().descriptor()};
                auto pyramid = downsamplePyramid(span);
                check(pyramid.hasValue(), "直接调金字塔");
                if (pyramid) {
                    auto direct = resizeArea(pyramid.value().span(), kOutWidth,
                                             kOutHeight);
                    check(direct.hasValue(), "直接调 INTER_AREA");
                    if (direct) {
                        bool same = true;
                        bool anyNonZero = false;
                        for (std::uint32_t y = 0; y < kOutHeight && same; ++y) {
                            same = std::memcmp(
                                       plane.value().data +
                                           y * plane.value().rowStride,
                                       direct.value().row(y),
                                       static_cast<std::size_t>(kOutWidth) *
                                           4U) == 0;
                        }
                        for (std::uint32_t x = 0; x < kOutWidth; ++x) {
                            if (plane.value().data[x * 4U] != 0U) {
                                anyNonZero = true;
                                break;
                            }
                        }
                        check(anyNonZero, "输出不是全零");
                        check(same, "经过整条链出来的像素与直接调用逐字节相同");
                    }
                }
            }
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
