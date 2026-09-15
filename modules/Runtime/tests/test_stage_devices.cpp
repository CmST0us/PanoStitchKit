// 每个 stage 的输出面来自**它自己那台设备**的分配器。
//
// 在此之前执行器只有一份 `DeviceResourceServices`，于是所有 stage 的输出都从同
// 一个域里分配。一个 Metal 或 GLES 的 stage 因此拿到的是主机内存的租约——
// provider 只能拒绝，**新链上不存在能跑的 GPU 路径**，而这一点一直看不出来：
// 在此之前只有主机域有 `ResourceAllocator` 的真实实现，一台设备的计划里"按设备
// 取分配器"与"只有一个分配器"完全等价。
//
// 这里的计划是手搭的，不是编译出来的：要证明的是执行器按 `PlannedStage::device`
// 取分配器，而 `PlanCompiler` 选设备那一段有它自己的用例。

#include <cstdio>
#include <string>
#include <vector>

#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

using namespace pano;
using pano::testing::FakeDeviceServices;
using pano::testing::FakeResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr BackendDeviceID kHostDevice{10};
constexpr BackendDeviceID kGpuDevice{11};
constexpr BackendDeviceID kUnservicedDevice{12};
constexpr ResourceDomainID kHostDomain{"test.host"};
constexpr ResourceDomainID kGpuDomain{"test.gpu"};
constexpr StageID kFirst{1};
constexpr StageID kSecond{2};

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

// 记下每次拿到的输出面在哪个域。它不算像素——这个用例问的不是"算得对不对"，
// 而是"这张面是从哪个分配器出来的"。
class RecordingCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest& request) const override {
        return request.kernel == "test.record";
    }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest&, std::span<const ImageSurface>,
        std::span<const BufferSurface>, std::span<const std::byte>,
        std::span<WritableLease> outputs) override {
        std::vector<ResourceLease> published;
        published.reserve(outputs.size());
        for (WritableLease& output : outputs) {
            domains.push_back(output.descriptor().domain);
            auto lease = std::move(output).publish(immediateCompletion());
            if (!lease) return std::move(lease).error();
            published.push_back(std::move(lease).value());
        }
        return published;
    }

    std::vector<ResourceDomainID> domains;
};

// 不需要任何输入：这个用例问的是输出从哪儿来。
class EmptyBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&, const StageOutputs&) override {
        return StageInputs{};
    }
};

PlannedStage recordStage(StageID stage, const char* name,
                         const std::string& provider, BackendDeviceID device,
                         ResourceDomainID domain) {
    PlannedStage planned;
    planned.stage = stage;
    planned.name = name;
    planned.capability = capabilities::computeProviding;
    planned.provider = provider;
    planned.device = device;
    planned.domain = domain;
    planned.output = rgba8(8, 4);
    planned.outputCount = 1;
    ComputeRequest probe;
    probe.kernel = "test.record";
    probe.output = planned.output;
    probe.imageInputCount = 0;
    planned.computeProbe = probe;
    return planned;
}

struct Fixture {
    std::shared_ptr<FakeResourcePool> hostPool = FakeResourcePool::make(
        kHostDomain, Access::deviceRead | Access::deviceWrite);
    std::shared_ptr<FakeResourcePool> gpuPool = FakeResourcePool::make(
        kGpuDomain, Access::deviceRead | Access::deviceWrite);
    std::shared_ptr<FakeDeviceServices> hostServices =
        std::make_shared<FakeDeviceServices>(hostPool, 0U, 4U);
    std::shared_ptr<FakeDeviceServices> gpuServices =
        std::make_shared<FakeDeviceServices>(gpuPool, 0U, 4U);
    std::shared_ptr<RecordingCompute> onHost =
        std::make_shared<RecordingCompute>();
    std::shared_ptr<RecordingCompute> onGpu =
        std::make_shared<RecordingCompute>();
    ProviderRegistry registry;

    Fixture() {
        (void)registry.add<ComputeProviding>("test.host.compute", kHostDevice,
                                             onHost);
        (void)registry.add<ComputeProviding>("test.gpu.compute", kGpuDevice,
                                             onGpu);
    }

    DeviceServicesSet bothDevices() const {
        DeviceServicesSet services;
        (void)services.add(kHostDevice, hostServices);
        (void)services.add(kGpuDevice, gpuServices);
        return services;
    }

    // 同样两台设备，但**先登记 GPU**，于是主设备是 GPU。
    //
    // 这个顺序不是装饰：验"任何一台丢失都算丢失"时，丢的必须是**非**主设备，
    // 而且它要出现在计划的后面一步——否则只问主设备的那种写法照样会失败（第一
    // 步就分配不出来），断言分不出是哪种原因。
    DeviceServicesSet gpuFirst() const {
        DeviceServicesSet services;
        (void)services.add(kGpuDevice, gpuServices);
        (void)services.add(kHostDevice, hostServices);
        return services;
    }
};

ExecutionPlan twoDevicePlan() {
    return ExecutionPlan{
        {recordStage(kFirst, "gpu step", "test.gpu.compute", kGpuDevice,
                     kGpuDomain),
         recordStage(kSecond, "host step", "test.host.compute", kHostDevice,
                     kHostDomain)},
        {},
        0U};
}

Status bindAll(StageExecutor& executor) {
    for (StageID stage : {kFirst, kSecond}) {
        if (Status ok = executor.bindStage(stage, std::make_shared<EmptyBinding>());
            !ok) {
            return ok;
        }
    }
    return success();
}

// 两台设备的计划里，每一步的输出来自它自己那台设备。
void testEachStageAllocatesFromItsOwnDevice() {
    Fixture fixture;
    const ExecutionPlan plan = twoDevicePlan();
    StageExecutor executor{plan, fixture.registry, fixture.bothDevices()};
    check(bindAll(executor).hasValue(), "两步都绑上了");

    const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1}, {}};
    auto outputs = executor.run(frames);
    check(outputs.hasValue(), "两台设备的计划跑通了");
    if (!outputs) {
        std::printf("  [调试] %s\n", outputs.error().describe().c_str());
        return;
    }
    check(executor.dispatchCount() == 2U, "两步都派发了");

    // GPU 那一步拿到的是 GPU 域的面。**这是整个改动的要点**：之前它拿到的是
    // 主机域的面，而 GPU provider 对那样的租约只能拒绝。
    check(fixture.onGpu->domains.size() == 1U, "GPU 那一步只跑了一次");
    if (fixture.onGpu->domains.size() == 1U) {
        check(fixture.onGpu->domains[0] == kGpuDomain,
              "GPU 那一步的输出面在 GPU 域");
    }
    // 对照：主机那一步仍然在主机域。少了这条，把所有输出都从 GPU 域分配也能
    // 让上面那条通过，而那同样是错的——只是错在另一边。
    check(fixture.onHost->domains.size() == 1U, "主机那一步只跑了一次");
    if (fixture.onHost->domains.size() == 1U) {
        check(fixture.onHost->domains[0] == kHostDomain,
              "主机那一步的输出面在主机域");
    }
    // 最后一步的输出交出去时也还在它自己的域里。
    check(outputs.value().size() == 1U, "交出最后一步的一张面");
    if (outputs.value().size() == 1U) {
        check(outputs.value()[0].domain() == kHostDomain,
              "交出去的面在最后一步的域里");
    }
}

// 计划里的设备没有登记服务时，如实失败——**不是**退回到第一台。
//
// 退回会让一个 GPU stage 悄悄拿到主机内存的输出面，而那只表现为 provider 拒绝
// 或者画面不对，不表现为"少登记了一台设备"。
void testSeparateInputDeviceAvoidsHostTransfer() {
    Fixture fixture;
    auto first = recordStage(kFirst, "producer", "test.gpu.compute", kGpuDevice, kGpuDomain);
    auto second = recordStage(kSecond, "cross-device consumer", "test.host.compute", kHostDevice, kHostDomain);
    second.inputDevice = kGpuDevice;
    second.inputDomain = kGpuDomain;
    second.computeProbe->imageInputCount = 1;
    ExecutionPlan plan{{first, second}, {}, 0};
    StageExecutor executor{plan, fixture.registry, fixture.bothDevices()};
    struct Previous final : StageBinding {
        Result<StageInputs> bind(const FrameSet&, const StageOutputs& produced) override {
            StageInputs inputs;
            inputs.images.push_back(produced.previous()[0]);
            return inputs;
        }
    };
    (void)executor.bindStage(kFirst, std::make_shared<EmptyBinding>());
    (void)executor.bindStage(kSecond, std::make_shared<Previous>());
    auto out = executor.run(FrameSet{FrameID{ClipID{1}, Epoch{1}, 0}, {}});
    // No access adapters exist in this fixture: an implicit transfer must fail.
    check(bool(out), "different input/output devices execute without a host transfer");
    check(executor.transferredBytes() == 0, "cross-device kernel input is not copied");
    if (out) check(out.value()[0].domain() == kHostDomain, "output still uses provider allocator");
}

void testMissingDeviceServicesIsExplained() {
    Fixture fixture;
    const ExecutionPlan plan{
        {recordStage(kFirst, "unserviced step", "test.gpu.compute",
                     kUnservicedDevice, kGpuDomain)},
        {},
        0U};
    // provider 按名字解析，所以注册在哪台设备上不影响这一条；这里要验的是
    // **分配器**按设备取不到。
    StageExecutor executor{plan, fixture.registry, fixture.bothDevices()};
    check(executor.bindStage(kFirst, std::make_shared<EmptyBinding>()).hasValue(),
          "绑上了那一步");
    const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1}, {}};
    auto outputs = executor.run(frames);
    check(!outputs, "没登记服务的设备上的 stage 被拒绝");
    if (!outputs) {
        check(outputs.error().code() == ErrorCode::unsupported,
              "失败是 unsupported");
        // 诊断要说出是哪一步——只说"某台设备没服务"还得靠人去猜。
        const std::string described = outputs.error().describe();
        check(described.find("unserviced step") != std::string::npos,
              "诊断里有 stage 名");
    }
    check(fixture.onGpu->domains.empty(), "那一步没有被派发");
}

// 任何一台设备丢失都算丢失。
//
// 之前只问主设备的 `deviceLost()`。第二台设备掉了的时候，计划照样开跑，然后在
// 那一步失败——而"掉了一块 GPU"和"某个 kernel 拒绝了一次请求"在诊断里是两件
// 完全不同的事。
void testAnyLostDeviceStopsTheRun() {
    Fixture fixture;
    const ExecutionPlan plan = twoDevicePlan();
    // 主设备是 GPU，计划的第一步也在 GPU 上；丢的是主机——**非**主设备，
    // 而且是第二步。见 `gpuFirst()` 的注释。
    StageExecutor executor{plan, fixture.registry, fixture.gpuFirst()};
    check(bindAll(executor).hasValue(), "两步都绑上了");
    fixture.hostServices->loseDevice();

    const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1}, {}};
    auto outputs = executor.run(frames);
    check(!outputs, "非主设备丢失时也不开跑");
    if (!outputs) {
        check(outputs.error().code() == ErrorCode::deviceLost,
              "失败是 deviceLost");
    }
    check(fixture.onHost->domains.empty() && fixture.onGpu->domains.empty(),
          "一步也没派发");
}

// 一台设备都没登记时如实失败，而不是在第一次分配时才空指针。
void testEmptyServicesSetIsRefused() {
    Fixture fixture;
    const ExecutionPlan plan = twoDevicePlan();
    StageExecutor executor{plan, fixture.registry, DeviceServicesSet{}};
    check(bindAll(executor).hasValue(), "两步都绑上了");
    const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1}, {}};
    auto outputs = executor.run(frames);
    check(!outputs, "空的服务集被拒绝");
    if (!outputs) {
        check(outputs.error().code() == ErrorCode::notReady,
              "失败是 notReady");
    }
}

// 同一台设备登记两份服务被拒绝：那多半是组合层写重了，而"用哪一份"没有正确答案。
void testDuplicateDeviceIsRejected() {
    Fixture fixture;
    DeviceServicesSet services;
    check(services.add(kHostDevice, fixture.hostServices).hasValue(),
          "第一份登记成功");
    check(!services.add(kHostDevice, fixture.gpuServices),
          "同一台设备的第二份被拒绝");
    check(services.size() == 1U, "被拒绝的那份没有进去");
    // 对照：另一台设备可以登记。否则上面那条可能只是在证明 add() 坏了。
    check(services.add(kGpuDevice, fixture.gpuServices).hasValue(),
          "另一台设备登记成功");
    check(services.size() == 2U, "两台设备都在");
}

// 单设备的简写与显式登记一台设备完全等价。
void testSingleDeviceShorthandMatchesExplicitSet() {
    Fixture fixture;
    const DeviceServicesSet shorthand{kHostDevice, fixture.hostServices};
    check(shorthand.size() == 1U, "简写登记了一台设备");
    auto found = shorthand.forDevice(kHostDevice);
    check(found.hasValue(), "简写登记的设备能取到");
    // 简写**不**等于"所有设备都用这一份"：别的设备取不到。
    check(!shorthand.forDevice(kGpuDevice),
          "简写不会把这一份发给别的设备");
}


// 编解码 stage 由会话驱动，所以执行器负责的 stage 数**少于**计划里的 stage 数。
//
// 这两件事此前在同一个数字里分不开：`dispatchCount()` 比计划少，可能是设计
// （那两种由会话开），也可能是缺陷（循环漏了一步）。前者要能被说出来，剩下的
// 差额才只能是后者。
void testCodecStagesAreNotThisExecutorsToRun() {
    Fixture fixture;
    PlannedStage decode;
    decode.stage = StageID{9};
    decode.name = "decode";
    decode.capability = capabilities::videoDecoding;
    decode.provider = "test.decoder";
    decode.device = kHostDevice;
    decode.domain = kHostDomain;
    decode.output = rgba8(8, 4);
    decode.outputCount = 1;

    const ExecutionPlan plan{
        {decode,
         recordStage(kFirst, "gpu step", "test.gpu.compute", kGpuDevice,
                     kGpuDomain),
         recordStage(kSecond, "host step", "test.host.compute", kHostDevice,
                     kHostDomain)},
        {},
        0U};
    StageExecutor executor{plan, fixture.registry, fixture.bothDevices()};
    check(plan.stages().size() == 3U, "计划里三个 stage");
    check(executor.executableStageCount() == 2U,
          "其中两个由这个执行器负责");
    check(bindAll(executor).hasValue(), "两个计算步都绑上了");

    const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1}, {}};
    auto outputs = executor.run(frames);
    check(outputs.hasValue(), "带编解码 stage 的计划跑通了");
    if (!outputs) {
        std::printf("  [调试] %s\n", outputs.error().describe().c_str());
        return;
    }
    // 不变量：一次成功的 run 正好派发 `executableStageCount()` 次。
    check(executor.dispatchCount() == executor.executableStageCount(),
          "派发次数等于本执行器负责的 stage 数");
    // 耗时仍然记了**三**笔：那一步是被谁跑的要在诊断里看得见，而不是从计划里
    // 消失。少了这条，"跳过"与"漏掉"在诊断里又分不开了。
    check(executor.timings().size() == 3U, "三个 stage 都记了耗时");
    if (executor.timings().size() == 3U) {
        check(executor.timings().front().stage == StageID{9},
              "第一笔耗时是那个编解码 stage");
    }
}

void testOneFrameTransferReuse() {
    auto hostPool=FakeResourcePool::make(domains::host, Access::deviceRead|Access::deviceWrite|Access::hostMappable|Access::deviceCopySource);
    auto gpuPool=FakeResourcePool::make(kGpuDomain, Access::deviceRead|Access::deviceWrite|Access::deviceCopySource);
    auto host=std::make_shared<FakeDeviceServices>(hostPool,0,4);
    auto gpu=std::make_shared<FakeDeviceServices>(gpuPool,0,4);
    auto hostAccess=std::make_shared<testing::FakeResourceAccess>();
    auto gpuAccess=std::make_shared<testing::FakeResourceAccess>();
    DeviceServicesSet services;
    (void)services.add(kHostDevice,host,hostAccess);(void)services.add(kGpuDevice,gpu,gpuAccess);
    ProviderRegistry registry;
    (void)registry.add<ComputeProviding>("gpu",kGpuDevice,std::make_shared<RecordingCompute>());
    (void)registry.add<ComputeProviding>("host",kHostDevice,std::make_shared<RecordingCompute>());
    auto first=recordStage(kFirst,"source","gpu",kGpuDevice,kGpuDomain);
    auto second=recordStage(kSecond,"consumer 1","host",kHostDevice,domains::host);
    auto third=recordStage(StageID{3},"consumer 2","host",kHostDevice,domains::host);
    second.computeProbe->imageInputCount=1;third.computeProbe->imageInputCount=1;
    ExecutionPlan plan{{first,second,third},{},0};StageExecutor executor{plan,registry,services};
    struct ReadFirst final:StageBinding {
        Result<StageInputs> bind(const FrameSet&,const StageOutputs& outputs) override {
            StageInputs inputs;inputs.images.push_back(outputs.of(kFirst)[0]);return inputs;
        }
    };
    (void)executor.bindStage(kFirst,std::make_shared<EmptyBinding>());
    (void)executor.bindStage(kSecond,std::make_shared<ReadFirst>());
    (void)executor.bindStage(StageID{3},std::make_shared<ReadFirst>());
    for(unsigned frame=0;frame<2;frame++) {
        auto out=executor.run(FrameSet{FrameID{ClipID{1},Epoch{1},frame},{}});
        check(bool(out),"transfer reuse graph runs");
        if(!out)std::puts(out.error().describe().c_str());
        check(gpuAccess->hostTransferCount()==frame+1,"one copy per source publication per frame");
        check(executor.transferredBytes()==(frame+1)*128,"actual transferred bytes exclude reuse");
    }
    auto a=gpuPool->acquire(128),b=FakeResourcePool::make(kGpuDomain,Access::deviceRead)->acquire(128);
    check(a && b,"identity fixtures allocated");
    if(a&&b){auto x=std::move(a).value().publish(immediateCompletion());auto y=std::move(b).value().publish(immediateCompletion());
      check(x&&y&&!x.value().samePublication(y.value()),"different owners never share publication");
      if(x){auto copied=x.value();check(x.value().samePublication(copied),"copied read lease shares identity");}}
}
}  // namespace

int main() {
    std::printf("每个 stage 的输出来自它自己那台设备\n");
    testEachStageAllocatesFromItsOwnDevice();
    testSeparateInputDeviceAvoidsHostTransfer();
    testMissingDeviceServicesIsExplained();
    testAnyLostDeviceStopsTheRun();
    testEmptyServicesSetIsRefused();
    testDuplicateDeviceIsRejected();
    testSingleDeviceShorthandMatchesExplicitSet();
    testCodecStagesAreNotThisExecutorsToRun();
    testOneFrameTransferReuse();

    if (failures != 0) {
        std::printf("%d 条断言失败\n", failures);
        return 1;
    }
    std::printf("全部通过\n");
    return 0;
}
