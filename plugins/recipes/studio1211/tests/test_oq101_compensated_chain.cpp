// OQ101 **带颜色补偿**的那条链整条跑一遍。
//
// 这一条与 `recipe.studio1211.oq101_chain` 的差别只有一个开关（colorAdjust），
// 但它跨过的是另一条缝：七张逐列补偿表。那七张表以前只能在用例里写死，因为
// 它们是**这一帧**重叠带的统计解出来的，而那一次分析发生在 ai.compose 那一步
// 中途——也就是执行器一次 `run()` 的内部。
//
// 所以这一条证明的是那条缝真的通了：
//
//   1. ai.compose 那一步做了**一次**补偿分析，用它的参数那一半做了补偿融合；
//   2. 七张表那一半按帧号交到柱面那一步，被打包、上传、绑成第 4..10 张输入；
//   3. 整条链跑出一张全景，而且它与**不带补偿**那一条的结果不同——否则"补偿
//      接上了"可以由"补偿是恒等的"意外满足。
//
// 第 3 条是这个用例的非空性守卫。少了它，把 `columnCompensation` 恒设为 0 也能
// 让前两条全绿。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platform/catalog.hpp"
#include "pano/platform/upload.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"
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
    std::printf("OQ101 带颜色补偿的链整条跑一遍\n");

    auto pool = HostResourcePool::create();
    auto access = std::make_shared<HostResourceAccess>(pool);
    auto services = std::make_shared<HostDeviceServices>(pool, 0U);
    // **上传口要 access。** 七张表每帧都要送进柱面那一步所在的域，而
    // `DomainUploader` 要同时握住那个域的 allocator 与 access——这正是
    // `DeviceServicesEntry::access` 存在的理由。
    DeviceServicesSet servicesSet{kHostDevice, services, access};
    auto uploader = DomainUploader::create(servicesSet, kHostDevice, kHostDevice);
    check(uploader.hasValue(),
          "建上传口" +
              (uploader ? std::string() : "：" + uploader.error().message()));
    if (!uploader) return 1;

    const Oq101Configuration configuration = makeConfiguration();
    const auto meshWidth = static_cast<std::uint32_t>(configuration.meshWidth);
    const auto meshHeight = static_cast<std::uint32_t>(configuration.meshHeight);

    auto master = makeEye(*pool, *access, 0.85F, /*reversed=*/false);
    auto slave = makeEye(*pool, *access, 0.35F, /*reversed=*/true);
    auto masterMask = makeMask(*pool, *access, 255U);
    auto slaveMask = makeMask(*pool, *access, 144U);
    auto masterMesh = makeMesh(*pool, *access, meshWidth, meshHeight, false);
    auto slaveMesh = makeMesh(*pool, *access, meshWidth, meshHeight, true);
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

    const DeviceCatalog catalog = makeCatalog();

    // 两条链各跑一遍：带补偿与不带补偿。**同一批夹具**，只差那个开关。
    struct Outcome {
        bool ran = false;
        std::vector<std::uint16_t> samples;
        std::size_t dispatches = 0;
    };
    Outcome outcomes[2];

    for (unsigned pass = 0; pass < 2U; ++pass) {
        const bool colorAdjust = pass == 0U;
        const std::string label = colorAdjust ? "带补偿" : "不带补偿";

        ProviderRegistry registry;
        check(registry
                  .add<ComputeProviding>("host.studio1211", kHostDevice,
                                         std::make_shared<Studio1211HostCompute>(
                                             access, domains::host))
                  .hasValue(),
              label + "：注册 host kernel");
        check(registry
                  .addPerSession<ComputeProviding>(
                      "host.studio1211.ai", kHostDevice,
                      [access] {
                          return std::make_shared<Studio1211AiCompute>(
                              access, domains::host);
                      })
                  .hasValue(),
              label + "：注册 AI kernel");
        check(registry
                  .add<InferenceProviding>(
                      "host.studio1211.model", kHostDevice,
                      std::make_shared<Studio1211HostInference>(access,
                                                                domains::host))
                  .hasValue(),
              label + "：注册模型");

        const CapabilityGraph capabilityGraph{catalog, registry};
        testing::FakeInterop interop;
        PlanCompiler compiler{catalog, capabilityGraph, interop};
        Oq101GraphOptions graphOptions;
        graphOptions.colorAdjust = colorAdjust;
        // 全局旋转那一步与这一条无关，关掉它让链保持六步——**默认是开的**，
        // 不显式关会多一步，而那一步要一份本帧的旋转矩阵。
        graphOptions.globalRotation = false;
        auto graph = buildOq101StageGraph(configuration, graphOptions);
        check(graph.hasValue(), label + "：图构造成功");
        if (!graph) return 1;
        ExecutionPolicy policy;
        auto plan = compiler.compile(graph.value(), policy);
        check(plan.hasValue(), label + "：计划编译成功");
        if (!plan) {
            std::printf("  [调试] %s\n", compiler.lastFailure().summary.c_str());
            return 1;
        }

        // **交接口取自这个注册表里的那个实例。** 每会话一个的 provider 与绑定
        // 必须共用同一份交接口；从别处新造一份会让柱面那一步永远取不到表。
        auto aiProvider =
            registry.acquireNamed<ComputeProviding>("host.studio1211.ai");
        check(aiProvider.hasValue(), label + "：按名字取到 AI provider");
        if (!aiProvider) return 1;
        auto ai = std::dynamic_pointer_cast<Studio1211AiCompute>(
            aiProvider.value());
        check(ai != nullptr, label + "：那个实例就是配方的 AI 实现");
        if (ai == nullptr) return 1;

        Oq101BindingResources resources;
        resources.masterCamera = kMasterCamera;
        resources.slaveCamera = kSlaveCamera;
        resources.masterMesh = masterMesh.value();
        resources.slaveMesh = slaveMesh.value();
        resources.masterMask = masterMask.value();
        resources.slaveMask = slaveMask.value();
        resources.masterTexcoord = masterTexcoord.value();
        resources.slaveTexcoord = slaveTexcoord.value();
        if (colorAdjust) {
            resources.compensationExchange = ai->compensationTables();
            resources.compensationUploader =
                std::make_shared<const DomainUploader>(uploader.value());
        }
        auto bindings =
            Oq101Bindings::create(configuration, resources, colorAdjust);
        check(bindings.hasValue(), label + "：绑定构造成功");
        if (!bindings) {
            std::printf("  [调试] %s\n", bindings.error().describe().c_str());
            return 1;
        }

        Oq101FrameParameters frame;
        frame.slaveRowBegin = 0;
        frame.slaveRowEnd = meshHeight * 65U / 100U;
        frame.masterRowBegin = meshHeight * 35U / 100U;
        frame.masterRowEnd = meshHeight;
        // CPST 那三个高度：源图高度**不能**从输入面推，见
        // `CylinderCpstKernelParameters`。
        frame.cpstSourceHeight = static_cast<std::int32_t>(kSeamHeight);
        frame.extAlphaHeight = 0;
        frame.edgeExtAlphaHeight = 0;
        check(bindings.value()->setFrameParameters(frame).hasValue(),
              label + "：本帧参数写进去了");

        StageExecutor executor{plan.value(), registry, kHostDevice, services};
        check(bindings.value()->attachTo(executor).hasValue(),
              label + "：六步全部挂上了");

        const FrameSet frames{
            FrameID{ClipID{1}, Epoch{1}, 1},
            {CameraObservation{kMasterCamera, MediaTime{}, master.value()},
             CameraObservation{kSlaveCamera, MediaTime{}, slave.value()}}};
        auto ran = executor.run(frames);
        check(ran.hasValue(),
              label + "：整条链跑通了" +
                  (ran ? std::string() : "：" + ran.error().describe()));
        if (!ran) return 1;
        outcomes[pass].ran = true;
        outcomes[pass].dispatches = executor.dispatchCount();
        check(ran.value().size() == 1U, label + "：出一张全景");
        if (ran.value().size() != 1U) return 1;

        // 补偿那一条跑完之后交接口必须是**空的**：取走即清空。留着东西说明
        // 柱面那一步没取（也就是没接上），而那时画面仍然会出来。
        if (colorAdjust) {
            check(!resources.compensationExchange->pending(),
                  "本帧的七张表被取走了（交接口已清空）");
            check(ai->compensationFrameCount() == 1U,
                  "补偿分析真的跑了一帧（" +
                      std::to_string(ai->compensationFrameCount()) + "）");
        }

        auto view = access->mapRead(ran.value().front());
        check(view.hasValue(), label + "：全景能映射");
        if (!view) return 1;
        auto plane = view.value()->plane(0U);
        if (!plane) return 1;
        outcomes[pass].samples.reserve(
            static_cast<std::size_t>(kPanoWidth) * kPanoHeight * 4U);
        for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
            const auto* row = reinterpret_cast<const std::uint16_t*>(
                plane.value().data + y * plane.value().rowStride);
            for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
                outcomes[pass].samples.push_back(row[x]);
            }
        }
    }

    // ---- 两条链都跑出了东西，而且**不一样** ----
    check(outcomes[0].ran && outcomes[1].ran, "两条链都跑通了");
    check(outcomes[0].dispatches == outcomes[1].dispatches,
          "两条链的派发次数相同（差的只是 kernel，不是步数）");
    std::size_t nonZero = 0;
    for (const std::uint16_t sample : outcomes[0].samples) {
        if (sample != 0U) ++nonZero;
    }
    check(nonZero != 0U, "带补偿的全景里有非零像素");
    std::size_t differing = 0;
    check(outcomes[0].samples.size() == outcomes[1].samples.size(),
          "两张全景的样本数相同");
    if (outcomes[0].samples.size() == outcomes[1].samples.size()) {
        for (std::size_t index = 0; index < outcomes[0].samples.size();
             ++index) {
            if (outcomes[0].samples[index] != outcomes[1].samples[index]) {
                ++differing;
            }
        }
    }
    // **非空性守卫。** 补偿恒等（或者根本没接上）时这个数是 0。
    check(differing != 0U,
          "带补偿与不带补偿的全景不同（" + std::to_string(differing) + " / " +
              std::to_string(outcomes[0].samples.size()) + " 个样本）");
    std::printf("  非零样本 %zu，两条链相差 %zu 个样本\n", nonZero, differing);

    if (failures == 0) {
        std::printf("  补偿分析 → 七张表 → 柱面那一步，这条缝通了\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
