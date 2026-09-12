// 一条编译好的计划**真的跑起来**。
//
// 这是第一次把四层串在一起：配方声明 stage 图 → PlanCompiler 选实现 →
// StageExecutor 按计划派发 → host provider 真的渲染。在它之前，
// `PanoramaSession::tryReceive()` 从来没有调用过任何 provider：它分配一张输出面、
// 发布、提交，返回的那张面里是**未初始化的字节**。
//
// 所以这里最重要的一条断言是最朴素的那条：**输出里有东西，而且是对的东西**。
// "计划编译成功"什么也不证明。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/runtime/plan_compiler.hpp"
#include "pano/runtime/stage_executor.hpp"
#include "pano/testing/fake_providers.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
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
constexpr StageID kPanoRect{1};
constexpr CameraID kMasterCamera{1};
constexpr CameraID kSlaveCamera{2};
constexpr std::uint32_t kSourceSize = 16;
constexpr std::uint32_t kOutWidth = 8;
constexpr std::uint32_t kOutHeight = 4;
constexpr std::uint32_t kMeshWidth = 8;
constexpr std::uint32_t kMeshHeight = 8;
constexpr CameraID kMasterMaskId{10};
constexpr CameraID kSlaveMaskId{11};

ImageDescriptor rgba16Float(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::float16;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 16;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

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

std::uint16_t toHalf(float value) {
    if (value <= 0.0F) return 0U;
    if (value >= 1.0F) return 0x3C00U;
    int exponent = -1;
    float mantissa = value;
    while (mantissa < 1.0F) {
        mantissa *= 2.0F;
        ++exponent;
    }
    const int biased = 15 - exponent;
    const auto fraction =
        static_cast<std::uint16_t>((mantissa - 1.0F) * 1024.0F + 0.5F);
    return static_cast<std::uint16_t>((biased << 10) | (fraction & 0x3FFU));
}

Result<ImageSurface> makeEye(HostResourcePool& pool, HostResourceAccess& access,
                             float level) {
    const ImageDescriptor descriptor = rgba16Float(kSourceSize, kSourceSize);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kSourceSize; ++y) {
            auto* row = reinterpret_cast<std::uint16_t*>(
                plane.value().data + y * plane.value().rowStride);
            for (std::uint32_t x = 0; x < kSourceSize; ++x) {
                const float shade = level *
                    (0.5F + 0.5F * static_cast<float>(x) /
                                static_cast<float>(kSourceSize));
                row[x * 4U + 0U] = toHalf(shade);
                row[x * 4U + 1U] = toHalf(shade);
                row[x * 4U + 2U] = toHalf(shade);
                row[x * 4U + 3U] = toHalf(1.0F);
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

// 遮罩：4 通道 8 位，编码方式写在 transfer 里。GL ES 核心没有单通道 sRGB
// 格式，所以遮罩必须以 4 通道到达，由驱动做硬件 EOTF。
ImageDescriptor maskDescriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.color.transfer = ColorSpec::Transfer::sRgb;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

Result<ImageSurface> makeMask(HostResourcePool& pool,
                              HostResourceAccess& access,
                              std::uint8_t coverage) {
    const ImageDescriptor descriptor =
        maskDescriptor(kSourceSize, kSourceSize);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            // 四个通道装同一个码值；着色器读 `.r`。
            for (std::uint32_t x = 0; x < descriptor.width; ++x) {
                row[x * 4U + 0U] = coverage;
                row[x * 4U + 1U] = coverage;
                row[x * 4U + 2U] = coverage;
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<BufferSurface> makeMesh(HostResourcePool& pool,
                               HostResourceAccess& access, bool uReversed) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
    descriptor.byteSize = static_cast<std::uint64_t>(descriptor.elementStride) *
        kMeshWidth * kMeshHeight;
    auto lease = pool.acquireBuffer(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutputBuffer(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto* points =
            reinterpret_cast<PanoMeshTexCoord*>(view.value()->data());
        for (std::uint32_t y = 0; y < kMeshHeight; ++y) {
            for (std::uint32_t x = 0; x < kMeshWidth; ++x) {
                const float ramp = static_cast<float>(x) /
                    static_cast<float>(kMeshWidth - 1U);
                PanoMeshTexCoord point;
                point.u = uReversed ? (0.9F - 0.8F * ramp)
                                    : (0.1F + 0.8F * ramp);
                point.v = static_cast<float>(y) /
                    static_cast<float>(kMeshHeight - 1U);
                points[y * kMeshWidth + x] = point;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

// 配方侧的绑定。它知道 kernel 名、参数布局、哪张图接到哪个输入位；
// 它**不知道**计划把这一步排到了哪个 provider。
class PanoRectBinding : public StageBinding {
public:
    // 网格与遮罩是**每片段**的（EIS 每帧会更新网格，但在这个测试里不变），
    // 两眼是**每帧**的。所以前者在构造时传进来，两眼从 FrameSet 按相机号取。
    PanoRectBinding(BufferSurface masterMesh, BufferSurface slaveMesh,
                    ImageSurface masterMask, ImageSurface slaveMask)
        : masterMesh_(std::move(masterMesh)),
          slaveMesh_(std::move(slaveMesh)),
          masterMask_(std::move(masterMask)),
          slaveMask_(std::move(slaveMask)) {}

    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        const std::span<const ImageSurface> previous = produced.previous();
        // 第一个 stage 没有上游输出。收到非空就是执行器接错了链。
        if (!previous.empty()) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "PanoRect 是第一个 stage，不该有上游输出");
        }
        // **按相机号取，不按下标。** 少一只眼时 observation() 返回 nullptr
        // 而不是"第 0 路"，正是为了不让缺一路变成静默地用错一路。
        const CameraObservation* master = frames.observation(kMasterCamera);
        const CameraObservation* slave = frames.observation(kSlaveCamera);
        if (master == nullptr || slave == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧缺一只眼");
        }

        PanoRectKernelParameters params;
        params.outputWidth = kOutWidth;
        params.outputHeight = kOutHeight;
        params.meshWidth = kMeshWidth;
        params.meshHeight = kMeshHeight;
        params.slaveRowBegin = 0;
        params.slaveRowEnd = kMeshHeight * 65U / 100U;
        params.masterRowBegin = kMeshHeight * 35U / 100U;
        params.masterRowEnd = kMeshHeight;

        StageInputs inputs;
        inputs.images = {master->image, slave->image, masterMask_,
                         slaveMask_};
        inputs.buffers = {masterMesh_, slaveMesh_};
        inputs.parameters.resize(sizeof(params));
        std::memcpy(inputs.parameters.data(), &params, sizeof(params));
        return inputs;
    }

private:
    BufferSurface masterMesh_;
    BufferSurface slaveMesh_;
    ImageSurface masterMask_;
    ImageSurface slaveMask_;
};

// 同一设备上的**另一个** computeProviding，什么都不会做。
//
// 它存在的唯一目的是让"按名字解析"变得可观测：注册在真实实现**之前**，于是
// 按能力+设备去找会先撞上它。计划选的是名字，执行的必须也是那个名字。
class RefusingCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest&) const override { return false; }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest&, std::span<const ImageSurface>,
        std::span<const BufferSurface>, std::span<const std::byte>,
        std::span<WritableLease>) override {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 不执行任何 kernel");
    }
};

// 接受请求，但只还**一张**租约。
//
// 真实的 host provider 永远还对数量，所以这个缺陷只能由替身暴露。少还一张不会
// 报错，只会让下一个 stage 拿到一张不存在的输入——那时错误已经离现场很远了。
class ShortLeaseCompute : public ComputeProviding {
public:
    bool supports(const ComputeRequest&) const override { return true; }
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest&, std::span<const ImageSurface>,
        std::span<const BufferSurface>, std::span<const std::byte>,
        std::span<WritableLease> outputs) override {
        std::vector<ResourceLease> published;
        auto lease = std::move(outputs[0]).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
        return published;
    }
};

DeviceCatalog makeCatalog() {
    DeviceCatalog catalog;
    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{1};
    host.backend = kHostDevice;
    host.name = "Host CPU";
    host.domains = {domains::host};
    (void)catalog.add(host);
    return catalog;
}

StageRequirement makePanoRectStage(StageID id) {
    StageRequirement panoRect;
    panoRect.stage = id;
    panoRect.name = "OQ101 PanoRect";
    panoRect.capability = capabilities::computeProviding;
    panoRect.output = bgra8(kOutWidth, kOutHeight);
    panoRect.outputCount = 2;
    ComputeRequest probe;
    probe.kernel = kPanoRectKernel;
    probe.imageInputCount = 4;
    probe.bufferInputCount = 2;
    probe.parameterBytes = sizeof(PanoRectKernelParameters);
    panoRect.computeProbe = probe;
    return panoRect;
}

StageGraph makeGraph() {
    StageGraph graph;
    StageRequirement panoRect;
    panoRect.stage = kPanoRect;
    panoRect.name = "OQ101 PanoRect";
    panoRect.capability = capabilities::computeProviding;
    panoRect.output = bgra8(kOutWidth, kOutHeight);
    panoRect.outputCount = 2;
    // 探针：编译期据此问每个候选"这一步你能不能做"。输出形状由上面两行说了算，
    // 探针里不重复写——编译器会填。
    ComputeRequest probe;
    probe.kernel = kPanoRectKernel;
    probe.imageInputCount = 4;
    probe.bufferInputCount = 2;
    probe.parameterBytes = sizeof(PanoRectKernelParameters);
    panoRect.computeProbe = probe;
    graph.stages.push_back(panoRect);
    return graph;
}

}  // namespace

int main() {
    std::printf("按计划执行一条链\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto services = std::make_shared<HostDeviceServices>(pool, 0);

    auto master = makeEye(*pool, access, 0.25F);
    auto slave = makeEye(*pool, access, 0.75F);
    auto masterMask = makeMask(*pool, access, 255U);
    auto slaveMask = makeMask(*pool, access, 128U);
    auto masterMesh = makeMesh(*pool, access, /*uReversed=*/false);
    auto slaveMesh = makeMesh(*pool, access, /*uReversed=*/true);
    check(master.hasValue() && slave.hasValue() && masterMask.hasValue() &&
              slaveMask.hasValue() && masterMesh.hasValue() &&
              slaveMesh.hasValue(),
          "夹具建起来了");
    if (!master || !slave || !masterMask || !slaveMask || !masterMesh ||
        !slaveMesh) {
        return 1;
    }

    // 本帧的两路观测。相机号是绑定用来取眼的键。
    const FrameSet frames{
        FrameID{ClipID{1}, Epoch{1}, 1},
        {CameraObservation{kMasterCamera, MediaTime{}, master.value()},
         CameraObservation{kSlaveCamera, MediaTime{}, slave.value()}}};

    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    // **先**注册那个什么都不做的。计划编译会把它过滤掉（它的 supports() 说
    // 不），而执行器若按能力+设备解析就会先撞上它。
    check(registry.add<ComputeProviding>("host.refusing", kHostDevice,
                                         std::make_shared<RefusingCompute>())
              .operator bool(),
          "先注册一个什么都不做的同能力 provider");
    auto compute = std::make_shared<Studio1211HostCompute>(
        std::make_shared<HostResourceAccess>(pool), domains::host);
    check(registry.add<ComputeProviding>("host.studio1211", kHostDevice,
                                         compute)
              .operator bool(),
          "注册 host 配方 kernel");

    const CapabilityGraph capabilityGraph{catalog, registry};
    testing::FakeInterop interop;
    PlanCompiler compiler{catalog, capabilityGraph, interop};

    ExecutionPolicy policy;
    auto plan = compiler.compile(makeGraph(), policy);
    check(plan.hasValue(), "计划编译成功");
    if (!plan) {
        std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
        return 1;
    }
    check(plan.value().stages().size() == 1U, "计划里一个 stage");
    check(plan.value().stages().front().provider == "host.studio1211",
          "选中了注册的那个 provider");

    // ---- 漏绑必须失败，而不是跳过那一步 ----
    {
        StageExecutor bare{plan.value(), registry, kHostDevice, services};
        auto ran = bare.run(frames);
        check(!ran, "没有绑定的 stage 不执行，如实失败");
        check(bare.dispatchCount() == 0U, "失败时没有派发过");
    }

    // ---- 链条中间漏绑：跳过它会得到一个"成功"的错结果 ----
    {
        // 单 stage 的计划里，跳过唯一那一步会落到"没有产出任何输出面"，
        // 于是 run() 照样失败——**上面那条用例区分不出"拒绝"和"跳过"**。
        // 两级链才行：跳过第二级会让第一级的输出被当成最终结果返回，
        // run() 成功，而少跑了一整步。
        StageGraph twoStage;
        twoStage.stages.push_back(makePanoRectStage(kPanoRect));
        twoStage.stages.push_back(makePanoRectStage(StageID{2}));
        auto chain = compiler.compile(twoStage, policy);
        check(chain.hasValue(), "两级链编译成功");
        if (chain) {
            StageExecutor executor{chain.value(), registry, kHostDevice, services};
            (void)executor.bindStage(
                kPanoRect, std::make_shared<PanoRectBinding>(
                    masterMesh.value(), slaveMesh.value(), masterMask.value(),
                    slaveMask.value()));
            auto ran = executor.run(frames);
            check(!ran, "第二级没绑定时整条链失败，而不是跳过它");
            check(executor.dispatchCount() == 1U,
                  "第一级跑过了，第二级没有");
            // **失败的那一次也要留下耗时。** 中止发生在哪一步之后，只有这份
            // 记录说得出来；清空它等于把"第一级跑过了"这件事也一起丢掉。
            check(executor.timings().size() == 2U,
                  "两步都记了耗时：跑成功的那步与中止的那步");
            if (executor.timings().size() == 2U) {
                check(executor.timings()[0].stage == kPanoRect &&
                          executor.timings()[1].stage == StageID{2},
                      "顺序就是执行顺序");
            }
        }
    }

    // ---- provider 少还一张租约 ----
    {
        ProviderRegistry shortRegistry;
        check(shortRegistry
                  .add<ComputeProviding>("host.short", kHostDevice,
                                         std::make_shared<ShortLeaseCompute>())
                  .operator bool(),
              "注册一个会少还租约的 provider");
        const CapabilityGraph shortGraph{catalog, shortRegistry};
        PlanCompiler shortCompiler{catalog, shortGraph, interop};
        auto shortPlan = shortCompiler.compile(makeGraph(), policy);
        check(shortPlan.hasValue(), "它接受探针，所以计划编译得出来");
        if (shortPlan) {
            StageExecutor executor{shortPlan.value(), shortRegistry, kHostDevice,
                                   services};
            (void)executor.bindStage(
                kPanoRect, std::make_shared<PanoRectBinding>(
                    masterMesh.value(), slaveMesh.value(), masterMask.value(),
                    slaveMask.value()));
            check(!executor.run(frames),
                  "返回的租约数与计划的输出张数不符被拒绝");
        }
    }

    // ---- 绑一个计划里不存在的 stage ----
    {
        StageExecutor executor{plan.value(), registry, kHostDevice, services};
        auto binding = std::make_shared<PanoRectBinding>(
                    masterMesh.value(), slaveMesh.value(), masterMask.value(),
                    slaveMask.value());
        check(!executor.bindStage(StageID{99}, binding),
              "绑定计划里没有的 stage 被拒绝");
    }

    // ---- 没有探针的 stage 不能执行 ----
    {
        // 没探针意味着编译期根本没问过候选能不能做这一步——选中的实现可能
        // 一个 kernel 都不认。这时候执行必须失败，而不是拿一个猜出来的请求
        // 去派发。
        StageGraph blind = makeGraph();
        blind.stages.front().computeProbe.reset();
        auto blindPlan = compiler.compile(blind, policy);
        check(blindPlan.hasValue(), "没有探针时计划仍然能编译出来");
        if (blindPlan) {
            StageExecutor executor{blindPlan.value(), registry, kHostDevice,
                                   services};
            (void)executor.bindStage(
                kPanoRect, std::make_shared<PanoRectBinding>(
                    masterMesh.value(), slaveMesh.value(), masterMask.value(),
                    slaveMask.value()));
            auto ran = executor.run(frames);
            check(!ran, "没有探针的 stage 拒绝执行");
            // **错误码要分得开。** 只断言"失败了"的话，"因为没探针而拒绝"
            // 与"因为 provider 说不支持而拒绝"是同一个结果——而后者恰恰是
            // 去掉这条检查之后会发生的事（拿一个空请求去问 supports）。
            if (!ran) {
                check(ran.error().code() == ErrorCode::notReady,
                      "拒绝的理由是\"没有探针\"，不是\"provider 不支持\"");
            }
        }
    }

    // ---- 探针要真的把不认识这个 kernel 的候选筛掉 ----
    {
        // 这一条才是"按名字解析"之外的另一半：没有探针时，编译器会挑到先
        // 注册的 host.refusing——它注册了能力，但一个 kernel 都不认。
        StageGraph blind = makeGraph();
        blind.stages.front().computeProbe.reset();
        auto blindPlan = compiler.compile(blind, policy);
        if (blindPlan) {
            check(blindPlan.value().stages().front().provider ==
                      "host.refusing",
                  "没有探针时确实会挑到那个什么都不认的 provider"
                  "（这就是探针要解决的问题）");
        }
    }

    // ---- 真执行 ----
    {
        StageExecutor executor{plan.value(), registry, kHostDevice, services};
        auto binding = std::make_shared<PanoRectBinding>(
                    masterMesh.value(), slaveMesh.value(), masterMask.value(),
                    slaveMask.value());
        check(executor.bindStage(kPanoRect, binding).operator bool(),
              "绑定 PanoRect");

        const std::uint64_t before = services->allocator().reservedBytes();
        auto outputs = executor.run(frames);
        check(outputs.hasValue(), "执行成功");
        check(executor.dispatchCount() == 1U, "派发了一次");

        // ---- 每一步花了多久 ----
        //
        // 调度要做的第一件事是知道时间花在哪儿。只有整帧总时长的话，
        // "这一帧慢了"对任何决定都没有用。
        check(executor.timings().size() == 1U, "记下了这一步的耗时");
        if (!executor.timings().empty()) {
            const StageTiming& timing = executor.timings().front();
            check(timing.stage == kPanoRect, "耗时挂在正确的 stage 上");
            check(timing.provider == "host.studio1211",
                  "耗时带着实际跑它的那个 provider 的名字");
            // **不是零。** 一个把 milliseconds 恒置成 0 的实现会让上面两条
            // 全部通过，而它记的是一件没有内容的事。
            check(timing.milliseconds > 0.0, "耗时是真的时间，不是零");
            check(timing.name == "OQ101 PanoRect", "耗时带着 stage 名");
        }
        if (outputs) {
            check(outputs.value().size() == 2U, "拿回两张 MRT");

            // **这条是整个文件的要点。** 在执行器之前，会话返回的是一张
            // 分配完就交出去的面——里面是未初始化的字节。输出里真的有渲染
            // 结果，才说明这条链真的跑通了。
            bool anyNonZero = false;
            std::uint64_t sums[2] = {0, 0};
            for (std::size_t index = 0; index < outputs.value().size();
                 ++index) {
                auto view = access.mapRead(outputs.value()[index]);
                check(view.hasValue(), "输出面可读");
                if (!view) continue;
                auto plane = view.value()->plane(0U);
                if (!plane) continue;
                for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                    const std::uint8_t* row =
                        plane.value().data + y * plane.value().rowStride;
                    for (std::uint32_t x = 0; x < kOutWidth; ++x) {
                        if (row[x * 4U + 2U] != 0U) anyNonZero = true;
                        sums[index] += row[x * 4U + 2U];
                    }
                }
            }
            check(anyNonZero, "输出里有渲染结果（不是未初始化的字节）");
            // 顺序有判据：master 眼 0.25、slave 眼 0.75。
            check(sums[0] < sums[1],
                  "outputs[0] 比 outputs[1] 暗（master 在前）");
        }
        // 输出从预算里取，所以占用必须增加——绕过预算分配不会被看见。
        check(services->allocator().reservedBytes() > before,
              "输出面计入了设备预算");
    }

    // ---- 释放了的帧要把预算还回来 ----
    {
        // 预算只够两张输出面——正好一帧。连跑五帧，每帧的结果在下一帧之前
        // 释放。**只增不减的预算会在第二帧就耗尽**，而那与"内存不够"无关：
        // 内存早就还回池里了，只是没人告诉预算。
        // provider 绑的是这个 pool，所以预算实验也必须在同一个 pool 上做。
        // 换一个池会让 mapRead 直接说"池里没有这个分配"——那是另一个失败，
        // 会把预算这条断言变成空转。
        const std::uint64_t frameBytes =
            static_cast<std::uint64_t>(kOutWidth) * kOutHeight * 4U * 2U;
        // 夹具本身也占着内存，预算要在"当前在用"之上再留一帧。
        auto bounded = std::make_shared<HostDeviceServices>(
            pool, pool->liveBytes() + frameBytes);
        check(bounded->allocator().reservedBytes() == pool->liveBytes(),
              "预算报的是当前在用的字节");

        bool allFramesRan = true;
        int ranFrames = 0;
        for (int frame = 0; frame < 5; ++frame) {
            StageExecutor executor{plan.value(), registry, kHostDevice, bounded};
            (void)executor.bindStage(
                kPanoRect, std::make_shared<PanoRectBinding>(
                    masterMesh.value(), slaveMesh.value(), masterMask.value(),
                    slaveMask.value()));
            auto outputs = executor.run(frames);
            if (!outputs) { allFramesRan = false; break; }
            ++ranFrames;
            // outputs 在这里析构 → 两张面回池 → 预算该降回夹具那一档。
        }
        check(allFramesRan,
              "连跑五帧都成功：释放了的输出面把预算还了回来");
        check(ranFrames == 5, "五帧都跑到了");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
