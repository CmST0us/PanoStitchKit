// P3 出口门的三条**负面路径**，走真实的协商方。
//
// 三条都是"本来能跑的链，因为一条策略或一样缺失而必须失败"，而失败必须是**可解释
// 的**，不是退到一条别的路上：
//
//   1. `--deny-host-transfer`：两端没有原生共享边时，禁止主机搬运就没有合法连接；
//   2. `--disable rga`：显式禁用一个 provider，剩下的候选仍要各自合法，不能绕开；
//   3. **没有 DMA-BUF**：那个域根本没登记时，协商的结果是"未登记"而不是"被拒绝"。
//
// 每一条都配一个**正面**对照。少了对照，"永远失败"也能让三条全绿，而那时新链是
// 一条都跑不通的。
//
// 这里用替身 provider 而不是真实的 RGA / GLES：要验的是**策略与协商**，而它们与
// 硬件无关。真实 adapter 说的是不是真话由 `test_real_domains.cpp` 验，那一条在两
// 个平台上断言的东西不同。

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "pano/interop/dmabuf/domain_interop.hpp"
#include "pano/interop/negotiator.hpp"
#include "pano/platforms/host/domain_interop.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace {

using namespace pano;
using namespace pano::interop;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr BackendDeviceID kHostDevice{40};
constexpr BackendDeviceID kDmaBufDevice{41};
constexpr StageID kFirst{1};
constexpr StageID kSecond{2};
constexpr const char* kHostProvider = "test.host.image";
constexpr const char* kRgaProvider = "rockchip.rga";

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

// 固定功能 2D 替身。**两个只在支持的操作上不同**，那是把两步分别钉在两个域上
// 的唯一办法：`requiresAcceleration` 能把第二步赶出 host，但反过来没有
// "requiresSoftware"，所以第一步要靠"只有 host 那个认这个操作"来定。
//
// 不这么做的话编译器会把两步都排到 DMA-BUF 上（两个候选都认 copy，而它偏好加速
// 实现），于是根本没有跨域边可协商——这条用例就成了空的。
class FixedFunction2d : public ImageProcessing {
public:
    explicit FixedFunction2d(bool alsoConvert) : alsoConvert_(alsoConvert) {}

    bool supports(const ImageOperationRequest& request) const override {
        if (!request.source.valid() || !request.destination.valid()) return false;
        if (request.operation == ImageOperation::copy) return true;
        return alsoConvert_ && request.operation == ImageOperation::convert;
    }
    Result<ResourceLease> submit(const ImageOperationRequest&,
                                 const ImageSurface&,
                                 WritableLease destination) override {
        return std::move(destination).publish(immediateCompletion());
    }

private:
    bool alsoConvert_ = false;
};

DeviceCatalog makeCatalog() {
    DeviceCatalog catalog;
    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{1};
    host.backend = kHostDevice;
    host.name = "Host CPU";
    host.domains = {domains::host};
    (void)catalog.add(host);

    DeviceDescriptor dma;
    dma.physical = PhysicalDeviceID{2};
    dma.backend = kDmaBufDevice;
    dma.name = "RGA over DMA-BUF";
    dma.domains = {dmabuf::kDmaBufDomain};
    (void)catalog.add(dma);
    return catalog;
}

ProviderRegistry makeRegistry() {
    ProviderRegistry registry;
    // host 那个多认一个 convert；DMA-BUF 那个只认 copy。见 `FixedFunction2d`。
    (void)registry.add<ImageProcessing>(
        kHostProvider, kHostDevice,
        std::make_shared<FixedFunction2d>(/*alsoConvert=*/true));
    (void)registry.add<ImageProcessing>(
        kRgaProvider, kDmaBufDevice,
        std::make_shared<FixedFunction2d>(/*alsoConvert=*/false));
    return registry;
}

// 两步：第一步落在 host 上，第二步落在 DMA-BUF 上。**两个域之间没有原生共享边**
// ——主机内存不能被原生共享（"导入主机内存"是另一端的能力，而 DMA-BUF 这条路里
// 没有导入方），所以唯一可能的连接是主机搬运。
StageGraph makeCrossDomainGraph() {
    StageGraph graph;
    const auto step = [](StageID stage, const char* name,
                         ImageOperation operation) {
        StageRequirement requirement;
        requirement.stage = stage;
        requirement.name = name;
        requirement.capability = capabilities::imageProcessing;
        requirement.output = rgba8(64, 32);
        requirement.outputCount = 1;
        ImageOperationRequest probe;
        probe.operation = operation;
        probe.source = rgba8(64, 32);
        probe.destination = rgba8(64, 32);
        requirement.imageProbe = probe;
        return requirement;
    };
    // 第一步用 convert：只有 host 那个候选认它。
    graph.stages.push_back(
        step(kFirst, "host convert", ImageOperation::convert));
    StageRequirement accelerated =
        step(kSecond, "dmabuf copy", ImageOperation::copy);
    // **第二步必须落在 DMA-BUF 上**，否则编译器会把两步都排到 host 上（两个候选
    // 都认 copy），于是根本没有跨域边可协商——这条用例就成了空的。
    // `requiresAcceleration` 正是那个硬过滤：host 域的实现算软件替代。
    accelerated.requiresAcceleration = true;
    graph.stages.push_back(std::move(accelerated));
    return graph;
}

// 登记哪些域由调用方说。`withDmaBuf` 为假就是"这台机器上没有 DMA-BUF"。
Negotiator makeNegotiator(bool withDmaBuf) {
    Negotiator negotiator;
    (void)negotiator.add(std::make_shared<platforms::host::HostDomainInterop>());
    if (withDmaBuf) {
        (void)negotiator.add(std::make_shared<dmabuf::DmaBufDomainInterop>());
    }
    return negotiator;
}

}  // namespace

int main() {
    std::printf("P3 出口门的三条负面路径\n");

    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry = makeRegistry();
    const CapabilityGraph capabilityGraph{catalog, registry};
    const StageGraph graph = makeCrossDomainGraph();

    // ---- 一、--deny-host-transfer ----
    {
        Negotiator negotiator = makeNegotiator(/*withDmaBuf=*/true);
        PlanCompiler compiler{catalog, capabilityGraph, negotiator};

        // **正面对照先跑**：允许主机搬运时这条链是能编出来的。少了它，下面那条
        // "被拒绝"可能只是在证明这条链本来就编不出来。
        ExecutionPolicy allowed;
        allowed.allowHostTransfer = true;
        auto plan = compiler.compile(graph, allowed);
        check(plan.hasValue(), "允许主机搬运时这条跨域链能编出来");
        if (!plan) {
            std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
        } else {
            // 两步真的落在两个域上。这一条是上面那些断言的前提：都排到同一个
            // 域时根本没有跨域边，"禁止主机搬运会被拒绝"就无从谈起。
            check(plan.value().stages().size() == 2U, "计划里两个 stage");
            if (plan.value().stages().size() == 2U) {
                check(plan.value().stages()[0].domain == domains::host,
                      "第一步在主机域");
                check(plan.value().stages()[1].domain == dmabuf::kDmaBufDomain,
                      "第二步在 DMA-BUF 域");
            }
            check(plan.value().transfers().size() == 1U, "计划里有一条传输");
            if (plan.value().transfers().size() == 1U) {
                const PlannedTransfer& transfer = plan.value().transfers()[0];
                check(transfer.kind == InteropKind::hostTransfer,
                      "那条边是主机搬运");
                // 主机搬运按**两遍**字节计：读出来一遍、写进去一遍。
                const std::uint64_t onePass = 64ULL * 32ULL * 4ULL;
                check(transfer.bytes == 2U * onePass,
                      "主机搬运计的是两遍字节");
            }
        }

        ExecutionPolicy denied;
        denied.allowHostTransfer = false;
        auto refused = compiler.compile(graph, denied);
        check(!refused, "禁止主机搬运时这条链被拒绝");
        if (!refused) {
            check(refused.error().code() == ErrorCode::incompatibleSurface,
                  "理由是两端的面不兼容");
            // 诊断要说出是哪两个域之间断了。只说"编译失败"的话，调用方得靠猜。
            const std::string described = refused.error().describe();
            check(described.find("host") != std::string::npos &&
                      described.find("dmabuf") != std::string::npos,
                  "诊断里点名了两个资源域");
        }
    }

    // ---- 二、--disable rga ----
    {
        Negotiator negotiator = makeNegotiator(/*withDmaBuf=*/true);
        PlanCompiler compiler{catalog, capabilityGraph, negotiator};
        ExecutionPolicy policy;
        policy.allowHostTransfer = true;
        policy.disabledProviders = {kRgaProvider};

        auto refused = compiler.compile(graph, policy);
        check(!refused, "禁用 RGA 之后这条链被拒绝");
        if (!refused) {
            // **禁用不会放宽任何硬约束。** 剩下的候选仍然要各自合法；这里第二步
            // 只有 RGA 一个候选，禁掉就没有了——而不是退回 host 上那个同名能力
            // 的实现（那会让"禁用"变成一句空话）。
            const std::string described = refused.error().describe();
            check(described.find(kRgaProvider) != std::string::npos ||
                      compiler.lastFailure().summary.find("禁用") !=
                          std::string::npos,
                  "诊断说得出是被显式禁用的");
        }

        // 对照：不禁用时同一份策略能编出来。
        ExecutionPolicy enabled;
        enabled.allowHostTransfer = true;
        check(compiler.compile(graph, enabled).hasValue(),
              "不禁用时同一条链能编出来");
    }

    // ---- 三、没有 DMA-BUF ----
    {
        Negotiator negotiator = makeNegotiator(/*withDmaBuf=*/false);
        check(negotiator.domains().size() == 1U, "只登记了主机域");

        // **"没登记"与"被拒绝"是两件事。** 前者说明组合层漏装了一个 adapter，
        // 后者说明这条边真的不成立；合成一个错误码会让诊断说不清是哪种。
        InteropRequest request;
        request.source = domains::host;
        request.target = dmabuf::kDmaBufDomain;
        request.image = rgba8(64, 32);
        request.intendedUse = Access::deviceRead;
        request.allowHostTransfer = true;
        auto edge = negotiator.negotiate(request);
        check(!edge, "目标域没登记时协商失败");
        if (!edge) {
            check(edge.error().code() == ErrorCode::notReady,
                  "理由是未就绪（没登记），不是不支持（被拒绝）");
        }

        PlanCompiler compiler{catalog, capabilityGraph, negotiator};
        ExecutionPolicy policy;
        policy.allowHostTransfer = true;
        auto refused = compiler.compile(graph, policy);
        check(!refused, "没有 DMA-BUF 时这条链编不出来");

        // 对照：只用主机那一步的单步链仍然能编出来——缺的是那一个域，不是全部。
        StageGraph hostOnly;
        hostOnly.stages.push_back(makeCrossDomainGraph().stages.front());
        check(compiler.compile(hostOnly, policy).hasValue(),
              "只用主机域的单步链仍然能编出来");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
