// 平台层契约：三层设备身份互不蕴含、注册表是局部的、缺能力给出可执行诊断。

#include <iostream>

#include "pano/platform/catalog.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

// 只声明支持 copy 的最小 provider。真实的 RGA / VPP 也只支持它们实际
// 实现的那几种操作，这正是 supports() 属于接口的原因。
class CopyOnlyImageProcessing : public ImageProcessing {
public:
    bool supports(const ImageOperationRequest& request) const override {
        return request.operation == ImageOperation::copy;
    }
    Result<ResourceLease> submit(const ImageOperationRequest&, const ImageSurface&,
                                 WritableLease destination) override {
        // 发布是 submit 的一部分：写租约进来，只读租约出去。
        return std::move(destination).publish(immediateCompletion());
    }
};

constexpr ResourceDomainID kCudaDomain{"test.cuda"};
constexpr ResourceDomainID kVaapiDomain{"test.vaapi"};

DeviceCatalog makeCatalog() {
    DeviceCatalog catalog;
    // 同一块物理 GPU，通过两套 API 看到两个 backend device，各自有独立的
    // 资源域。这是真实存在的情况，也是"都有 GPU 所以能共享"最容易出错的
    // 地方。
    DeviceCatalog result;
    DeviceDescriptor cuda;
    cuda.physical = PhysicalDeviceID{1};
    cuda.backend = BackendDeviceID{10};
    cuda.name = "GPU via CUDA";
    cuda.domains = {kCudaDomain};
    (void)result.add(cuda);

    DeviceDescriptor vaapi;
    vaapi.physical = PhysicalDeviceID{1};
    vaapi.backend = BackendDeviceID{11};
    vaapi.name = "GPU via VAAPI";
    vaapi.domains = {kVaapiDomain};
    (void)result.add(vaapi);

    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{2};
    host.backend = BackendDeviceID{20};
    host.name = "Host CPU";
    host.domains = {domains::host};
    (void)result.add(host);
    return result;
}

void testThreeIdentityLayersAreDistinct() {
    const DeviceCatalog catalog = makeCatalog();
    CHECK(catalog.devices().size() == 3);

    // 同一块物理硬件。
    CHECK(catalog.sameHardware(BackendDeviceID{10}, BackendDeviceID{11}));
    CHECK(!catalog.sameHardware(BackendDeviceID{10}, BackendDeviceID{20}));

    // 但资源域不同：同一块卡的 CUDA 域与 VAAPI 域不能默认互通。
    // "是同一块硬件"与"共享内存"是两个结论，目录只回答前者。
    const auto cuda = catalog.device(BackendDeviceID{10});
    const auto vaapi = catalog.device(BackendDeviceID{11});
    CHECK(cuda.hasValue() && vaapi.hasValue());
    if (cuda && vaapi) {
        CHECK(cuda.value().hasDomain(kCudaDomain));
        CHECK(!cuda.value().hasDomain(kVaapiDomain));
        CHECK(!vaapi.value().hasDomain(kCudaDomain));
    }

    CHECK(catalog.devicesWithDomain(kCudaDomain).size() == 1);
    CHECK(catalog.devicesWithDomain(domains::host).size() == 1);
    // 未知资源域不属于任何设备，而不是默认落到 host。
    CHECK(catalog.devicesWithDomain(ResourceDomainID{"unknown"}).empty());
}

void testUnknownDeviceIsRejected() {
    const DeviceCatalog catalog = makeCatalog();
    auto missing = catalog.device(BackendDeviceID{99});
    CHECK(!missing);
    if (!missing) CHECK(missing.error().code() == ErrorCode::invalidArgument);
    CHECK(!catalog.sameHardware(BackendDeviceID{99}, BackendDeviceID{10}));
}

void testRegistryIsLocal() {
    ProviderRegistry first;
    ProviderRegistry second;
    CHECK(first.add<ImageProcessing>("test.copy", BackendDeviceID{20},
                                     std::make_shared<CopyOnlyImageProcessing>())
              .hasValue());
    CHECK(first.size() == 1);
    // 另一个 Registry 看不见它：这不是全局服务定位器。
    CHECK(second.size() == 0);
    CHECK(!second.acquire<ImageProcessing>(BackendDeviceID{20}));
}

// 如实拒绝一切的 kernel 派发实现。
class RefusingCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest&) const override { return false; }
    Result<std::vector<ResourceLease>> submit(const ComputeRequest&,
                                              std::span<const ImageSurface>,
                                              std::span<const BufferSurface>,
                                              std::span<const std::byte>,
                                              std::span<WritableLease>)
        override {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "测试替身不执行 kernel");
    }
};

// 如实拒绝一切的推理实现：这里要验的是注册与取用，不是推理本身。
class RefusingInference : public InferenceProviding {
public:
    bool supports(const InferenceRequest&) const override { return false; }
    Result<std::vector<ResourceLease>> submit(
        const InferenceRequest&, std::span<const ImageSurface>,
        std::span<WritableLease>) override {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "测试替身不执行推理");
    }
};

void testCapabilityIsTypeChecked() {
    ProviderRegistry registry;
    auto provider = std::make_shared<CopyOnlyImageProcessing>();
    CHECK(registry.add<ImageProcessing>("test.copy", BackendDeviceID{20},
                                        provider).hasValue());

    auto acquired = registry.acquire<ImageProcessing>(BackendDeviceID{20});
    CHECK(acquired.hasValue());
    if (acquired) CHECK(acquired.value().get() == provider.get());

    // 注册的是 ImageProcessing，就取不出 VideoDecoding——能力由类型决定，
    // 注册方无法把它声明成别的东西。
    CHECK(!registry.acquire<VideoDecoderFactory>(BackendDeviceID{20}));
    // 也不会在别的设备上凭空出现。
    CHECK(!registry.acquire<ImageProcessing>(BackendDeviceID{10}));
}

// 推理与图像处理是两种能力，注册表必须把它们分开。
//
// 这条不是形式主义：只有 NPU 的设备不提供通用图像处理，如果两者共用一个能力
// 标识，它会被整条排除；反过来，一块能做 2D 但不能做推理的 GPU 会被错误选中，
// 然后在第一帧失败。两种错法都不会在编译期暴露，所以要在这里挡住。
// 按名字取用时，名字对上了但能力对不上是**另一种错误**。
//
// 执行计划记的是名字。如果 `acquireNamed` 只按名字找、不核对能力，一个把
// provider 名字写重了的注册表就会让调用方拿到一个指向别的协议的指针，然后
// 按错误的虚表调用——那不会报错，会崩，或者更糟，不会崩。
void testNamedLookupChecksTheCapability() {
    ProviderRegistry registry;
    CHECK(registry.add<InferenceProviding>("shared.name", BackendDeviceID{1},
                                           std::make_shared<RefusingInference>())
              .operator bool());

    // 同一个名字确实注册着，但它提供的是推理，不是 kernel 派发。
    auto wrong = registry.acquireNamed<ComputeProviding>("shared.name");
    CHECK(!wrong);
    if (!wrong) {
        // 与"没注册这个名字"要能分开：前者是调用方拿错了协议，
        // 后者是计划与注册表不一致。合并成一个码就说不清该查哪边。
        CHECK(wrong.error().code() == ErrorCode::incompatibleSurface);
    }
    auto missing = registry.acquireNamed<ComputeProviding>("no.such.provider");
    CHECK(!missing);
    if (!missing) CHECK(missing.error().code() == ErrorCode::unsupported);

    // 对上的那一个照常取得到。
    CHECK(registry.acquireNamed<InferenceProviding>("shared.name").hasValue());
}

void testInferenceIsADistinctCapability() {
    ProviderRegistry registry;
    auto image = std::make_shared<CopyOnlyImageProcessing>();
    auto inference = std::make_shared<RefusingInference>();
    const BackendDeviceID device{20};

    CHECK(registry.add<ImageProcessing>("test.image", device, image).hasValue());
    // 同一台设备上注册推理**不算重复**——能力不同。
    CHECK(registry.add<InferenceProviding>("test.infer", device, inference)
              .hasValue());

    CHECK(registry.acquire<ImageProcessing>(device).hasValue());
    CHECK(registry.acquire<InferenceProviding>(device).hasValue());

    // 只有推理的设备上取不出图像处理，反之亦然。
    ProviderRegistry inferenceOnly;
    const BackendDeviceID npu{30};
    CHECK(inferenceOnly.add<InferenceProviding>("test.npu", npu, inference)
              .hasValue());
    CHECK(inferenceOnly.acquire<InferenceProviding>(npu).hasValue());
    CHECK(!inferenceOnly.acquire<ImageProcessing>(npu));

    // 能力标识必须两两分开。三种协议对应三种能力，任意两个相等都会让某一类
    // 设备被错误排除或错误选中。
    CHECK(ProtocolTraits<InferenceProviding>::capability ==
          capabilities::inferenceProviding);
    CHECK(ProtocolTraits<ComputeProviding>::capability ==
          capabilities::computeProviding);
    CHECK(!(ProtocolTraits<InferenceProviding>::capability ==
            ProtocolTraits<ImageProcessing>::capability));
    CHECK(!(ProtocolTraits<ComputeProviding>::capability ==
            ProtocolTraits<ImageProcessing>::capability));
    CHECK(!(ProtocolTraits<ComputeProviding>::capability ==
            ProtocolTraits<InferenceProviding>::capability));

    // 配方 kernel 的派发也要能独立注册：一台只跑 kernel、不做推理的 GPU
    // 必须能被表达出来。
    ProviderRegistry computeOnly;
    const BackendDeviceID gpu{40};
    CHECK(computeOnly
              .add<ComputeProviding>("test.kernels", gpu,
                                     std::make_shared<RefusingCompute>())
              .hasValue());
    CHECK(computeOnly.acquire<ComputeProviding>(gpu).hasValue());
    CHECK(!computeOnly.acquire<InferenceProviding>(gpu));
    CHECK(!computeOnly.acquire<ImageProcessing>(gpu));
}

void testDuplicateRegistrationRejected() {
    ProviderRegistry registry;
    auto provider = std::make_shared<CopyOnlyImageProcessing>();
    CHECK(registry.add<ImageProcessing>("test.copy", BackendDeviceID{20},
                                        provider).hasValue());
    CHECK(!registry.add<ImageProcessing>("test.copy", BackendDeviceID{20},
                                         provider).hasValue());
    // 不同设备上的同名 provider 是合法的。
    CHECK(registry.add<ImageProcessing>("test.copy", BackendDeviceID{10},
                                        provider).hasValue());
}

void testMissingCapabilityIsExplained() {
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    (void)registry.add<ImageProcessing>("test.copy", BackendDeviceID{20},
                                        std::make_shared<CopyOnlyImageProcessing>());
    const CapabilityGraph graph{catalog, registry};

    CHECK(graph.provides(capabilities::imageProcessing));
    CHECK(!graph.provides(capabilities::videoEncoding));

    // 完全缺失的能力：诊断要说明是哪个 stage 需要它、具体要求是什么。
    const MissingCapabilityReport absent = graph.check({
        {StageID{3}, capabilities::videoEncoding, "HEVC Main10 编码", {}},
    });
    CHECK(!absent.empty());
    CHECK(absent.missing.size() == 1);
    if (!absent.missing.empty()) {
        CHECK(absent.missing.front().stage == StageID{3});
        CHECK(absent.missing.front().requirement == "HEVC Main10 编码");
    }
    const std::string described = absent.describe();
    CHECK(described.find("VideoEncoding") != std::string::npos);
    CHECK(described.find("Main10") != std::string::npos);

    // 能力存在但被设备约束排除：必须说清楚是"在别的设备上有"，
    // 而不是让调用方以为这项能力根本不存在。
    const MissingCapabilityReport wrong_device = graph.check({
        {StageID{1}, capabilities::imageProcessing, "NV12 转换",
         BackendDeviceID{10}},
    });
    CHECK(!wrong_device.empty());
    CHECK(wrong_device.excluded.size() == 1);
    if (!wrong_device.excluded.empty()) {
        CHECK(wrong_device.excluded.front().provider == "test.copy");
        CHECK(wrong_device.excluded.front().reason.find("20") !=
              std::string::npos);
    }

    // 满足要求时报告为空。
    CHECK(graph.check({{StageID{1}, capabilities::imageProcessing, "copy",
                        BackendDeviceID{20}}})
              .empty());
}

void testProviderDeclaresItsOwnLimits() {
    CopyOnlyImageProcessing provider;
    ImageOperationRequest copy;
    copy.operation = ImageOperation::copy;
    CHECK(provider.supports(copy));

    // 固定功能 2D 硬件不会因为"是图像处理"就支持任意变换。缺能力时
    // 如实拒绝，由计划编译去找别的合法实现。
    ImageOperationRequest resize;
    resize.operation = ImageOperation::resize;
    CHECK(!provider.supports(resize));
}


// 带跨帧状态的 kernel 派发。真实的对应物是 AI 合成的时序历史、传统链的
// `PisTemporalState`、HighPrecision 的遮罩缓存——它们都只在注释里写着
// "一个会话一个实例"。
class StatefulCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest& request) const override {
        return request.kernel == "test.stateful";
    }
    bool requiresPerSessionInstance() const noexcept override { return true; }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest&, std::span<const ImageSurface>,
        std::span<const BufferSurface>, std::span<const std::byte>,
        std::span<WritableLease>) override {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "测试用，不执行");
    }
};

// 无状态的 kernel 派发：一份实例服务所有会话。
class StatelessCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest& request) const override {
        return request.kernel == "test.stateless";
    }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest&, std::span<const ImageSurface>,
        std::span<const BufferSurface>, std::span<const std::byte>,
        std::span<WritableLease>) override {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "测试用，不执行");
    }
};

// 有状态的实现不能当共享实例注册。
//
// 之前拦着这件事的只有头文件里那行注释。两条流共用一个这样的实例不会报错，
// 只会让某几帧的接缝跳一下——最难查的那类缺陷。
void testStatefulProviderRefusesSharedRegistration() {
    ProviderRegistry registry;
    Status added = registry.add<ComputeProviding>(
        "test.stateful", BackendDeviceID{10},
        std::make_shared<StatefulCompute>());
    CHECK(!added);
    if (!added) {
        CHECK(added.error().code() == ErrorCode::invalidArgument);
        // 诊断必须说出该改用什么，否则调用方只知道"不行"。
        CHECK(added.error().message().find("addPerSession") !=
              std::string::npos);
    }
    CHECK(registry.size() == 0);

    // 非空对照：无状态的实现走同一条路，必须通过。否则这个断言可能只是在
    // 证明 add() 坏了。
    CHECK(registry.add<ComputeProviding>("test.stateless", BackendDeviceID{10},
                                         std::make_shared<StatelessCompute>()));
    CHECK(registry.size() == 1);
}

// 每会话注册的 provider，每个会话拿到的是**不同**的实例；共享注册的仍是同一个。
void testPerSessionInstancesAreDistinct() {
    ProviderRegistry registry;
    CHECK(registry.addPerSession<ComputeProviding>(
        "test.stateful", BackendDeviceID{10},
        [] { return std::make_shared<StatefulCompute>(); }));
    CHECK(registry.add<ComputeProviding>("test.stateless", BackendDeviceID{11},
                                         std::make_shared<StatelessCompute>()));

    // 计划编译在会话之前发生，那时它要问样板实例的 supports()。所以注册表本身
    // 必须已经有一个能回答的实例，不能只有工厂。
    auto prototype =
        registry.acquireNamed<ComputeProviding>("test.stateful");
    CHECK(prototype.hasValue());
    if (prototype) {
        ComputeRequest request;
        request.kernel = "test.stateful";
        CHECK(prototype.value()->supports(request));
    }

    auto first = registry.instantiateForSession();
    auto second = registry.instantiateForSession();
    CHECK(first.hasValue());
    CHECK(second.hasValue());
    if (!first || !second) return;

    auto firstStateful =
        first.value().acquireNamed<ComputeProviding>("test.stateful");
    auto secondStateful =
        second.value().acquireNamed<ComputeProviding>("test.stateful");
    CHECK(firstStateful.hasValue());
    CHECK(secondStateful.hasValue());
    if (firstStateful && secondStateful) {
        // 两个会话各有一个。
        CHECK(firstStateful.value() != secondStateful.value());
        // 也都不是注册表里那个样板——样板被计划编译用过，它的状态不属于任何会话。
        if (prototype) {
            CHECK(firstStateful.value() != prototype.value());
            CHECK(secondStateful.value() != prototype.value());
        }
    }

    // 对照：共享的那个必须**仍是同一个**。少了这条，把所有实例都复制一遍
    // 也能让上面全绿，而那会让无状态 provider 的池、缓存、已编译 kernel
    // 按会话数翻倍。
    auto firstShared =
        first.value().acquireNamed<ComputeProviding>("test.stateless");
    auto secondShared =
        second.value().acquireNamed<ComputeProviding>("test.stateless");
    CHECK(firstShared.hasValue());
    CHECK(secondShared.hasValue());
    if (firstShared && secondShared) {
        CHECK(firstShared.value() == secondShared.value());
    }
}

// 工厂每次返回同一个实例时，会话创建必须失败。
//
// 这种写法编译得过、注册得过、跑得过——只有画面会出错。它和"没有工厂"是同一
// 个后果（两个会话共用一段历史），所以要在同一个地方拦住。
void testPerSessionFactoryMustMakeFreshInstances() {
    ProviderRegistry registry;
    auto shared = std::make_shared<StatefulCompute>();
    CHECK(registry.addPerSession<ComputeProviding>(
        "test.stateful", BackendDeviceID{10},
        [shared] { return shared; }));

    auto session = registry.instantiateForSession();
    CHECK(!session.hasValue());
    if (!session) {
        CHECK(session.error().code() == ErrorCode::invalidArgument);
    }
}

// 工厂造不出实例时，注册就失败——而不是留下一条没有实例的注册。
void testPerSessionFactoryFailureIsRejectedAtRegistration() {
    ProviderRegistry registry;
    Status added = registry.addPerSession<ComputeProviding>(
        "test.stateful", BackendDeviceID{10},
        [] { return std::shared_ptr<StatefulCompute>(); });
    CHECK(!added);
    CHECK(registry.size() == 0);
}
}  // namespace

int main() {
    testThreeIdentityLayersAreDistinct();
    testUnknownDeviceIsRejected();
    testRegistryIsLocal();
    testCapabilityIsTypeChecked();
    testInferenceIsADistinctCapability();
    testNamedLookupChecksTheCapability();
    testDuplicateRegistrationRejected();
    testMissingCapabilityIsExplained();
    testProviderDeclaresItsOwnLimits();
    testStatefulProviderRefusesSharedRegistration();
    testPerSessionInstancesAreDistinct();
    testPerSessionFactoryMustMakeFreshInstances();
    testPerSessionFactoryFailureIsRejectedAtRegistration();

    if (failures != 0) {
        std::cerr << failures << " platform assertion(s) failed\n";
        return 1;
    }
    std::cout << "platform contracts passed\n";
    return 0;
}
