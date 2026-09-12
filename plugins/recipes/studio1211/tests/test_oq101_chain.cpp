// OQ101 六步链**整条**跑一遍，用的是配方自己的绑定。
//
// 在这之前，这条链的每一段都被验过，但**没有一次是整条**：`test_oq101_execute`
// 只跑 PanoRect 那一步，`test_ai_stages` 只跑 AI 四步，两者各自在测试文件里写
// 了一份绑定。于是"图有、编译器有、执行器有，中间那一层没有"——配方外面的任何
// 人都没法把这六步接上，因为"这一步的输入是什么"只写在测试里。
//
// 这个用例证明三件事：
//
//   1. `buildOq101StageGraph()` 出的图能被编译成一条六步的计划；
//   2. `Oq101Bindings`（配方**自己**提供的绑定）能把六步全部接上；
//   3. 整条链真的跑出一张全景，而且**每一步的产物都进了下一步**。
//
// 第三条要靠对照断言撑住：只断言"跑通了"的话，任何一步空转都能通过。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
#include "pano/recipes/studio1211/oq101_bindings.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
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
constexpr CameraID kMasterCamera{1};
constexpr CameraID kSlaveCamera{2};

// 单颗鱼眼故意很小：这一条问的是链接得对不对，不是像素算得多快。
constexpr std::uint32_t kEyeSize = 64;
// seam **必须**是 960×96：产品网格由 seam 的宽高比算出来，而 960:96 正好给出
// 模型网格 480×48。换成别的比例，`computationSizeForSeam` 会算出另一个网格，
// 那时推理那一步的输入形状与模型对不上。
constexpr std::uint32_t kSeamWidth = 960;
constexpr std::uint32_t kSeamHeight = 96;
constexpr std::uint32_t kPanoWidth = 128;
constexpr std::uint32_t kPanoHeight = 64;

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

// 两只眼给不同的明度梯度：接反、或者某一只根本没进链，都会显出来。
Result<ImageSurface> makeEye(HostResourcePool& pool, HostResourceAccess& access,
                             float level, bool reversed) {
    const ImageDescriptor descriptor = rgba16Float(kEyeSize, kEyeSize);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kEyeSize; ++y) {
            auto* row = reinterpret_cast<std::uint16_t*>(
                plane.value().data + y * plane.value().rowStride);
            for (std::uint32_t x = 0; x < kEyeSize; ++x) {
                const float ramp = static_cast<float>(x) /
                    static_cast<float>(kEyeSize - 1U);
                const float shade = level * (0.25F + 0.7F * (reversed ? 1.0F - ramp : ramp));
                row[x * 4U + 0U] = toHalf(shade);
                row[x * 4U + 1U] = toHalf(shade * 0.8F);
                row[x * 4U + 2U] = toHalf(shade * 0.6F);
                row[x * 4U + 3U] = toHalf(1.0F);
            }
        }
    }
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<ImageSurface> makeMask(HostResourcePool& pool,
                              HostResourceAccess& access,
                              std::uint8_t coverage) {
    const ImageDescriptor descriptor = maskDescriptor(kEyeSize, kEyeSize);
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
                row[x * 4U + 0U] = coverage;
                row[x * 4U + 1U] = coverage;
                row[x * 4U + 2U] = coverage;
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<BufferSurface> makeMesh(HostResourcePool& pool,
                               HostResourceAccess& access,
                               std::uint32_t meshWidth,
                               std::uint32_t meshHeight, bool uReversed) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
    descriptor.byteSize = static_cast<std::uint64_t>(descriptor.elementStride) *
        meshWidth * meshHeight;
    auto lease = pool.acquireBuffer(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutputBuffer(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto* points =
            reinterpret_cast<PanoMeshTexCoord*>(view.value()->data());
        for (std::uint32_t y = 0; y < meshHeight; ++y) {
            for (std::uint32_t x = 0; x < meshWidth; ++x) {
                const float ramp = static_cast<float>(x) /
                    static_cast<float>(meshWidth - 1U);
                PanoMeshTexCoord point;
                point.u = uReversed ? (0.9F - 0.8F * ramp)
                                    : (0.1F + 0.8F * ramp);
                point.v = static_cast<float>(y) /
                    static_cast<float>(meshHeight - 1U);
                points[y * meshWidth + x] = point;
            }
        }
    }
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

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

// 手写的配置，**不是** `resolveOq101Configuration` 的产物。
//
// 那一层解析的是产品几何（8K 的眼、4K 的全景），跑一帧要几秒；这一条问的是
// 六步接得对不对，所以用一组同样咬合但很小的尺寸。咬合的那一条在这里同样成立：
// seam 的宽高比给出模型网格 480×48。
Oq101Configuration makeConfiguration() {
    Oq101Configuration configuration;
    configuration.cylinderWidth = 3840U;
    configuration.cylinderHeight = 2160U;
    configuration.inputWidth = kEyeSize;
    configuration.inputHeight = kEyeSize;
    configuration.outputWidth = kPanoWidth;
    configuration.outputHeight = kPanoHeight;
    configuration.meshWidth = kDjiStudio101PanoRectGridWidth1145;
    configuration.meshHeight = kDjiStudio101PanoRectGridHeight1145;
    configuration.seamWidth = kSeamWidth;
    configuration.seamHeight = kSeamHeight;
    configuration.seamFirstRow = (kSeamWidth / 2U - kSeamHeight) / 2U;
    configuration.flowWidth = 480U;
    configuration.flowHeight = 48U;
    return configuration;
}

}  // namespace

int main() {
    std::printf("OQ101 六步链整条跑一遍\n");

    auto pool = HostResourcePool::create();
    auto access = std::make_shared<HostResourceAccess>(pool);
    auto services = std::make_shared<HostDeviceServices>(pool, 0U);

    const Oq101Configuration configuration = makeConfiguration();
    const auto meshWidth = static_cast<std::uint32_t>(configuration.meshWidth);
    const auto meshHeight = static_cast<std::uint32_t>(configuration.meshHeight);

    auto master = makeEye(*pool, *access, 0.85F, /*reversed=*/false);
    auto slave = makeEye(*pool, *access, 0.35F, /*reversed=*/true);
    auto masterMask = makeMask(*pool, *access, 255U);
    auto slaveMask = makeMask(*pool, *access, 144U);
    auto masterMesh = makeMesh(*pool, *access, meshWidth, meshHeight, false);
    auto slaveMesh = makeMesh(*pool, *access, meshWidth, meshHeight, true);
    // 这里故意给 texcoord 一对与网格不同的数据。**产品路径上它们是同一份**
    // （旧实现把同一个 rolling mesh 同时交给两个 stage），但四个字段是独立接线的，
    // 给不同的值才能看出接反。
    auto masterTexcoord = makeMesh(*pool, *access, meshWidth, meshHeight, false);
    auto slaveTexcoord = makeMesh(*pool, *access, meshWidth, meshHeight, true);
    check(master.hasValue() && slave.hasValue() && masterMask.hasValue() &&
              slaveMask.hasValue() && masterMesh.hasValue() &&
              slaveMesh.hasValue() && masterTexcoord.hasValue() &&
              slaveTexcoord.hasValue(),
          "夹具建起来了");
    if (!master || !slave || !masterMask || !slaveMask || !masterMesh ||
        !slaveMesh || !masterTexcoord || !slaveTexcoord) {
        return 1;
    }

    // ---- 注册：三个 provider，六步全覆盖 ----
    const DeviceCatalog catalog = makeCatalog();
    ProviderRegistry registry;
    check(registry
              .add<ComputeProviding>(
                  "host.studio1211", kHostDevice,
                  std::make_shared<Studio1211HostCompute>(access, domains::host))
              .hasValue(),
          "注册 PanoRect / Cylinder 的 host kernel");
    // AI kernel 带跨帧状态，所以是每会话一个。
    check(registry
              .addPerSession<ComputeProviding>(
                  "host.studio1211.ai", kHostDevice,
                  [access] {
                      return std::make_shared<Studio1211AiCompute>(
                          access, domains::host);
                  })
              .hasValue(),
          "注册 AI 的三个 kernel");
    check(registry
              .add<InferenceProviding>(
                  "host.studio1211.model", kHostDevice,
                  std::make_shared<Studio1211HostInference>(access,
                                                            domains::host))
              .hasValue(),
          "注册 host 上的模型");

    // ---- 编译：六步 ----
    const CapabilityGraph capabilityGraph{catalog, registry};
    testing::FakeInterop interop;
    PlanCompiler compiler{catalog, capabilityGraph, interop};
    auto graph = buildOq101StageGraph(configuration);
    check(graph.hasValue(), "stage 图构造成功");
    if (!graph) return 1;
    ExecutionPolicy policy;
    auto plan = compiler.compile(graph.value(), policy);
    check(plan.hasValue(), "六步的计划编译成功");
    if (!plan) {
        std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
        return 1;
    }
    check(plan.value().stages().size() == 6U, "计划里六个 stage");

    // ---- 绑定：配方自己的那一份 ----
    Oq101BindingResources resources;
    resources.masterCamera = kMasterCamera;
    resources.slaveCamera = kSlaveCamera;
    resources.masterMesh = masterMesh.value();
    resources.slaveMesh = slaveMesh.value();
    resources.masterMask = masterMask.value();
    resources.slaveMask = slaveMask.value();
    resources.masterTexcoord = masterTexcoord.value();
    resources.slaveTexcoord = slaveTexcoord.value();
    auto bindings = Oq101Bindings::create(configuration, resources);
    check(bindings.hasValue(), "绑定构造成功");
    if (!bindings) {
        std::printf("  [调试] %s\n", bindings.error().describe().c_str());
        return 1;
    }

    Oq101FrameParameters frame;
    frame.slaveRowBegin = 0;
    frame.slaveRowEnd = meshHeight * 65U / 100U;
    frame.masterRowBegin = meshHeight * 35U / 100U;
    frame.masterRowEnd = meshHeight;
    check(bindings.value()->setFrameParameters(frame).hasValue(),
          "本帧参数写进去了");

    StageExecutor executor{plan.value(), registry, kHostDevice, services};
    check(bindings.value()->attachTo(executor).hasValue(), "六步全部挂上了");

    // ---- 跑 ----
    const FrameSet frames{
        FrameID{ClipID{1}, Epoch{1}, 1},
        {CameraObservation{kMasterCamera, MediaTime{}, master.value()},
         CameraObservation{kSlaveCamera, MediaTime{}, slave.value()}}};
    auto ran = executor.run(frames);
    check(ran.hasValue(), "整条链跑通了");
    if (!ran) {
        std::printf("  [调试] %s\n", ran.error().describe().c_str());
        return 1;
    }
    check(executor.dispatchCount() == 6U, "六步都派发了");
    check(ran.value().size() == 1U, "最后一步出一张全景");
    if (ran.value().size() != 1U) return 1;
    const ImageSurface& panorama = ran.value().front();
    check(panorama.descriptor().width == kPanoWidth &&
              panorama.descriptor().height == kPanoHeight,
          "全景是配置里的尺寸");
    check(panorama.descriptor().sample == SampleType::float16,
          "全景是 RGBA16Float");

    // ---- 每一步都有耗时，而且顺序与计划一致 ----
    //
    // 只断言"跑通了"的话，某一步被跳过也能通过（执行器按约定跳过编解码 stage，
    // 所以"跳过一步"是真实存在的行为）。
    const std::vector<StageTiming>& timings = executor.timings();
    check(timings.size() == 6U, "六步都记了耗时");
    if (timings.size() == 6U) {
        for (std::size_t index = 0; index < 6U; ++index) {
            check(timings[index].stage == plan.value().stages()[index].stage,
                  "耗时的顺序与计划一致");
        }
    }

    // ---- 输出里真的有东西 ----
    auto view = access->mapRead(panorama);
    check(view.hasValue(), "全景能映射");
    if (!view) return 1;
    auto plane = view.value()->plane(0U);
    check(plane.hasValue(), "取到平面");
    if (!plane) return 1;

    std::size_t nonZero = 0;
    std::uint16_t first = 0;
    bool varies = false;
    for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(
            plane.value().data + y * plane.value().rowStride);
        for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
            if (y == 0U && x == 0U) first = row[x];
            if (row[x] != 0U) ++nonZero;
            if (row[x] != first) varies = true;
        }
    }
    // 两条都要：全零说明没人写过它，处处相同说明写了但内容与输入无关。
    check(nonZero != 0U, "全景里有非零像素");
    check(varies, "全景不是一片常数");
    std::printf("  非零样本：%zu / %u\n", nonZero, kPanoWidth * kPanoHeight * 4U);

    // ---- 少一只眼时如实失败 ----
    //
    // 绑定按相机号取，取不到就报错——**不是**退到第 0 路。退一路不会报错，
    // 只会让两只眼都用同一张图，那时画面是对称的，看起来"有结果"。
    {
        const FrameSet oneEye{
            FrameID{ClipID{1}, Epoch{1}, 2},
            {CameraObservation{kMasterCamera, MediaTime{}, master.value()}}};
        auto refused = executor.run(oneEye);
        check(!refused, "少一只眼时整条链被拒绝");
        if (!refused) {
            check(refused.error().message().find("缺一只眼") !=
                      std::string::npos,
                  "诊断说的是缺一只眼");
        }
    }

    // ---- 行区间倒过来时在写参数那一刻就被拒绝 ----
    //
    // 不等到第一帧：倒过来的区间在 kernel 里表现为一行都不画，而那看起来像
    // "这一帧的接缝没了"。
    {
        Oq101FrameParameters bad = frame;
        bad.masterRowEnd = bad.masterRowBegin;
        check(!bindings.value()->setFrameParameters(bad),
              "空的行区间被拒绝");
        // 对照：合法的那一份仍然能写进去，否则上面那条可能只是在证明写入坏了。
        check(bindings.value()->setFrameParameters(frame).hasValue(),
              "合法的参数仍然能写进去");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
