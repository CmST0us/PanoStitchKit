// OQ101 六步链跑在**产品路径上**。
//
// `recipe.studio1211.oq101_chain` 已经证明这六步接得对，但它自己建目录、自己建
// 注册表、自己写六份资源。这一条问的是不同的问题：**从 `Machine` 出发，不写一行
// 夹具注册**，走 `registerStudio1211` → `Context::prepare` → `makeFrameSession`
// → 装配好的绑定，能不能跑出一张全景。
//
// 那条路上每一段都已经单独验过了。这一条验的是它们连起来——而这个仓库反复撞到的
// 形状正是"每一段都好了，段与段之间那条缝没人穿过"。
//
// 用真的遮罩（3840×3840，从资源根读）配很小的眼（64×64）：遮罩是按 UV 采的，
// 尺寸不必与眼一致，而用真遮罩才说明这条路真的不需要旧库读素材了。

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pano/assembly/studio1211.hpp"
#include "pano/assembly/studio1211_bindings.hpp"
#include "pano/core/half.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr CameraID kMaster{1};
constexpr CameraID kSlave{2};
constexpr std::uint32_t kEyeSize = 64;
// seam **必须**是 960×96：产品网格由 seam 的宽高比算出来，960:96 正好给出模型
// 网格 480×48。换成别的比例，推理那一步的输入形状与模型对不上。
constexpr std::uint32_t kSeamWidth = 960;
constexpr std::uint32_t kSeamHeight = 96;
constexpr std::uint32_t kPanoWidth = 128;
constexpr std::uint32_t kPanoHeight = 64;

std::string resourceRoot() {
#if defined(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)
    return PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT;
#else
    return {};
#endif
}

recipe::Oq101Configuration makeConfiguration() {
    recipe::Oq101Configuration configuration;
    configuration.cylinderWidth = 3840U;
    configuration.cylinderHeight = 2160U;
    configuration.inputWidth = kEyeSize;
    configuration.inputHeight = kEyeSize;
    configuration.outputWidth = kPanoWidth;
    configuration.outputHeight = kPanoHeight;
    configuration.meshWidth = recipe::kDjiStudio101PanoRectGridWidth1145;
    configuration.meshHeight = recipe::kDjiStudio101PanoRectGridHeight1145;
    configuration.seamWidth = kSeamWidth;
    configuration.seamHeight = kSeamHeight;
    configuration.seamFirstRow = (kSeamWidth / 2U - kSeamHeight) / 2U;
    configuration.flowWidth = 480U;
    configuration.flowHeight = 48U;
    return configuration;
}

CameraDescriptor makeCamera(CameraID id, double yawDegrees) {
    CameraDescriptor camera;
    camera.id = id;
    camera.width = kEyeSize;
    camera.height = kEyeSize;
    camera.intrinsics.model = LensModel::fisheyeEquidistant;
    camera.intrinsics.focalLengthX = 32.0;
    camera.intrinsics.focalLengthY = 32.0;
    camera.intrinsics.principalPointX = 32.0;
    camera.intrinsics.principalPointY = 32.0;
    camera.cameraToRig = Transform<CameraOpticalFrame, RigFrame>{
        Quaternion::fromAxisAngle(Vector3{0, 1, 0},
                                  Radians::fromDegrees(yawDegrees))};
    return camera;
}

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

// 两只眼给不同的明度梯度：接反、或者某一只根本没进链，都会显出来。
Result<ImageSurface> makeEye(const DomainUploader& uploader, float level,
                            bool reversed) {
    const ImageDescriptor descriptor = rgba16Float(kEyeSize, kEyeSize);
    std::vector<std::uint16_t> pixels(
        static_cast<std::size_t>(kEyeSize) * kEyeSize * 4U);
    for (std::uint32_t y = 0; y < kEyeSize; ++y) {
        for (std::uint32_t x = 0; x < kEyeSize; ++x) {
            const float ramp =
                static_cast<float>(x) / static_cast<float>(kEyeSize - 1U);
            const float shade =
                level * (0.25F + 0.7F * (reversed ? 1.0F - ramp : ramp));
            const std::size_t base =
                (static_cast<std::size_t>(y) * kEyeSize + x) * 4U;
            pixels[base + 0U] = encodeBinary16(shade);
            pixels[base + 1U] = encodeBinary16(shade * 0.8F);
            pixels[base + 2U] = encodeBinary16(shade * 0.6F);
            pixels[base + 3U] = encodeBinary16(1.0F);
        }
    }
    return uploader.image(
        descriptor,
        std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(pixels.data()),
            pixels.size() * sizeof(std::uint16_t)});
}

recipe::EisDualCameraCpuMesh makeMesh(std::size_t width, std::size_t height) {
    recipe::EisDualCameraCpuMesh mesh;
    mesh.width = width;
    mesh.height = height;
    mesh.master.resize(width * height);
    mesh.slave.resize(width * height);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const float ramp =
                static_cast<float>(x) / static_cast<float>(width - 1U);
            const float v =
                static_cast<float>(y) / static_cast<float>(height - 1U);
            recipe::PanoMeshTexCoord master;
            master.u = 0.1F + 0.8F * ramp;
            master.v = v;
            recipe::PanoMeshTexCoord slave;
            slave.u = 0.9F - 0.8F * ramp;
            slave.v = v;
            mesh.master[y * width + x] = master;
            mesh.slave[y * width + x] = slave;
        }
    }
    mesh.masterRowBegin = height * 35U / 100U;
    mesh.masterRowEnd = height;
    mesh.slaveRowBegin = 0;
    mesh.slaveRowEnd = height * 65U / 100U;
    return mesh;
}

}  // namespace

int main() {
    std::printf("OQ101 六步链跑在产品路径上\n");

    const std::string root = resourceRoot();
    if (root.empty() || !std::filesystem::is_directory(root)) {
        std::printf("\n这台机器上没有 1.2.11 资源根，跳过\n");
        return 77;
    }

    // ---- 一、装机器，登记配方 ----
    MachineOptions options;
    // **只要主机域。** 六步的 host kernel 都在，而 GPU 那条路由
    // `recipe.studio1211.{metal,gles}_cylinder` 覆盖。开着 GPU 会让计划把某几步
    // 放到 GPU 上，那时这一条测的就不是"六步接得上"而是"跨域协商对不对"。
    options.enableGpu = false;
    options.enableRga = false;
    options.enableDmaBuf = false;
    options.enableHardwareCodec = false;
    auto probed = Machine::probe(options);
    check(probed.hasValue(), "探测机器");
    if (!probed) return 1;
    Machine& machine = *probed.value();

    Studio1211Assets assets;
    assets.resourceRoot = root;
    check(registerStudio1211(machine, assets).hasValue(), "登记配方的 provider");

    // ---- 二、编计划 ----
    const recipe::Oq101Configuration configuration = makeConfiguration();
    // **带上全局旋转那一步。** 它是产品链的一部分——旧实现在 Cylinder 之后无条件
    // 做它，而新链此前整个缺着（`cylinder_cpst` 的参数块里没有旋转矩阵）。
    recipe::Oq101GraphOptions graphOptions;
    graphOptions.globalRotation = true;
    auto graph = recipe::buildOq101StageGraph(configuration, graphOptions);
    check(graph.hasValue(), "六步的图");
    if (!graph) return 1;

    auto rig = CameraRig::make({makeCamera(kMaster, 0.0), makeCamera(kSlave, 180.0)},
                               Transform<ImuFrame, RigFrame>::identity());
    check(rig.hasValue(), "相机装配");
    if (!rig) return 1;
    CaptureDescriptor capture;
    capture.clip = ClipID{7U};
    capture.productSchema = "oq101";
    capture.timescale = 90000;
    capture.frameCount = 2;
    capture.hasCalibration = true;
    const Asset asset{capture, std::move(rig).value()};
    check(asset.valid(), "资产合法");

    Composition composition;
    composition.recipe = RecipeID{"studio1211", 1};
    composition.output.projection = Projection::equirectangular;
    composition.output.width = kPanoWidth;
    composition.output.height = kPanoHeight;
    // 输出格式的尺寸必须与意图一致——`OutputIntent::valid()` 要求这一条，理由是
    // 悄悄不同的两者会让成片是裁剪或拉伸的。Cylinder 交出的是 RGBA16Float。
    composition.output.format = rgba16Float(kPanoWidth, kPanoHeight);

    Context context = machine.makeContext();
    auto prepared = context.prepare(asset, composition, graph.value());
    check(prepared.hasValue(),
          "计划编译成功" +
              (prepared ? std::string()
                        : "：" + prepared.error().describe()));
    if (!prepared) return 1;

    auto session = prepared.value().makeFrameSession();
    check(session.hasValue(),
          "会话建起来" +
              (session ? std::string() : "：" + session.error().message()));
    if (!session) return 1;
    check(!session.value()->decodesInput(),
          "这条计划不从解码开始（图里没有 videoDecoding）");
    check(!session.value()->encodesOutput(), "也不以编码结束");

    // ---- 三、装绑定资源：遮罩来自资源根，网格来自几何 ----
    const BackendDeviceID host = machine.hostDevice();
    auto resources =
        uploadOq101ClipResources(machine, host, root, "oq101", kMaster, kSlave);
    check(resources.hasValue(),
          "片段资源（两张真遮罩）" +
              (resources ? std::string() : "：" + resources.error().message()));
    if (!resources) return 1;
    const recipe::EisDualCameraCpuMesh mesh =
        makeMesh(configuration.meshWidth, configuration.meshHeight);
    const Status frameUploaded = uploadOq101FrameResources(
        machine, host, mesh, {}, resources.value());
    check(frameUploaded.operator bool(),
          "逐帧资源（网格）" +
              (frameUploaded ? std::string()
                             : "：" + frameUploaded.error().message()));
    if (!frameUploaded) return 1;
    check(resources.value().valid(), "绑定资源齐了");

    // ---- 四、绑定挂到会话上 ----
    auto bindings = recipe::Oq101Bindings::create(configuration,
                                                 resources.value(),
                                                 /*colorAdjust=*/false,
                                                 /*transcode=*/false,
                                                 /*globalRotation=*/true);
    check(bindings.hasValue(),
          "绑定建起来" +
              (bindings ? std::string() : "：" + bindings.error().message()));
    if (!bindings) return 1;

    recipe::Oq101FrameParameters frame;
    frame.masterRowBegin = static_cast<std::uint32_t>(mesh.masterRowBegin);
    frame.masterRowEnd = static_cast<std::uint32_t>(mesh.masterRowEnd);
    frame.slaveRowBegin = static_cast<std::uint32_t>(mesh.slaveRowBegin);
    frame.slaveRowEnd = static_cast<std::uint32_t>(mesh.slaveRowEnd);
    frame.stitchWidth = 0.2F;
    frame.meshContainsIntraFrameStabilization = true;
    frame.cpstSourceHeight = static_cast<std::int32_t>(kEyeSize);
    // 单位矩阵是**合法但错**的值：它不报错，画面只是没有增稳。第一帧就用它当对照。
    check(bindings.value()->setFrameParameters(frame).operator bool(),
          "本帧参数写进去了");

    for (const auto& attachment : bindings.value()->attachments()) {
        check(session.value()->bindStage(attachment.stage, attachment.binding)
                  .operator bool(),
              "挂上 stage " + std::to_string(attachment.stage.value()));
    }

    // ---- 五、跑一帧 ----
    auto uploader = machine.uploaderFor(host);
    check(uploader.hasValue(), "取 uploader");
    if (!uploader) return 1;
    auto master = makeEye(uploader.value(), 0.85F, /*reversed=*/false);
    auto slave = makeEye(uploader.value(), 0.35F, /*reversed=*/true);
    check(master.hasValue() && slave.hasValue(), "两只眼建起来");
    if (!master || !slave) return 1;

    const MediaTime presentation =
        MediaTime::makeUnchecked(0, 90000, clocks::presentation);
    const MediaTime duration =
        MediaTime::makeUnchecked(3000, 90000, clocks::presentation);
    for (const auto& eye : {std::make_pair(kMaster, master.value()),
                            std::make_pair(kSlave, slave.value())}) {
        CameraObservation observation;
        observation.camera = eye.first;
        observation.image = eye.second;
        observation.presentationTime = presentation;
        observation.duration = duration;
        check(session.value()->submit(observation).operator bool(),
              "提交一路观测");
    }

    auto received = session.value()->tryReceive();
    check(received.hasValue(),
          "跑出一帧" +
              (received ? std::string() : "：" + received.error().describe()));
    if (!received || !received.value().has_value()) {
        check(false, "这一帧没有结果");
        return 1;
    }
    const FrameResult& result = *received.value();
    check(result.output.descriptor().width == kPanoWidth &&
              result.output.descriptor().height == kPanoHeight,
          "全景尺寸");

    // **非空性守卫**：一张常数图也"跑通了"。
    //
    // 顺便把这一帧**抄一份**出来：下面 colorAdjust 那一段要拿它当对照，而那时
    // 这一帧的租约可能已经回池了。
    std::vector<std::uint16_t> baseline;
    {
        ResourceAccess& access = *machine.hostAccess();
        auto view = access.mapRead(result.output);
        check(view.hasValue(), "读回全景");
        if (view) {
            auto plane = view.value()->plane(0U);
            check(plane.hasValue(), "取平面");
            if (plane) {
                baseline.reserve(static_cast<std::size_t>(kPanoWidth) *
                                 kPanoHeight * 4U);
                for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
                    const auto* row = reinterpret_cast<const std::uint16_t*>(
                        plane.value().data + y * plane.value().rowStride);
                    for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
                        baseline.push_back(row[x]);
                    }
                }
                const auto* first =
                    reinterpret_cast<const std::uint16_t*>(plane.value().data);
                bool varies = false;
                bool nonZero = false;
                for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
                    const auto* row = reinterpret_cast<const std::uint16_t*>(
                        plane.value().data + y * plane.value().rowStride);
                    for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
                        if (row[x] != first[0]) varies = true;
                        if (row[x] != 0U) nonZero = true;
                    }
                }
                check(nonZero, "全景不是全零");
                check(varies, "全景不是一片常数");
            }
        }
    }

    // ---- 全局旋转那一步真的在起作用 ----
    //
    // 同一对眼睛再跑一帧，只把旋转矩阵换掉：输出必须不同。少了这一条，"那一步
    // 压根没接上"或者"矩阵没进参数块"都不可观测——两者都不报错，画面只是朝向不对。
    {
        recipe::Oq101FrameParameters turned = frame;
        // 绕 z 轴转 90°：行主序。
        turned.globalRotation.values = {{0.0F, -1.0F, 0.0F,
                                         1.0F, 0.0F, 0.0F,
                                         0.0F, 0.0F, 1.0F}};
        check(bindings.value()->setFrameParameters(turned).operator bool(),
              "换一个旋转矩阵");
        const MediaTime second =
            MediaTime::makeUnchecked(3000, 90000, clocks::presentation);
        for (const auto& eye : {std::make_pair(kMaster, master.value()),
                                std::make_pair(kSlave, slave.value())}) {
            CameraObservation observation;
            observation.camera = eye.first;
            observation.image = eye.second;
            observation.presentationTime = second;
            observation.duration = duration;
            check(session.value()->submit(observation).operator bool(),
                  "提交第二帧的一路观测");
        }
        auto rotated = session.value()->tryReceive();
        check(rotated.hasValue() && rotated.value().has_value(),
              "第二帧跑出来了");
        if (rotated && rotated.value()) {
            ResourceAccess& access = *machine.hostAccess();
            auto before = access.mapRead(result.output);
            auto after = access.mapRead(rotated.value()->output);
            check(before.hasValue() && after.hasValue(), "两帧都读得回");
            if (before && after) {
                auto firstPlane = before.value()->plane(0U);
                auto secondPlane = after.value()->plane(0U);
                check(firstPlane.hasValue() && secondPlane.hasValue(),
                      "两个平面");
                if (firstPlane && secondPlane) {
                    std::size_t differing = 0;
                    for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
                        const auto* a = reinterpret_cast<const std::uint16_t*>(
                            firstPlane.value().data +
                            y * firstPlane.value().rowStride);
                        const auto* b = reinterpret_cast<const std::uint16_t*>(
                            secondPlane.value().data +
                            y * secondPlane.value().rowStride);
                        for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
                            if (a[x] != b[x]) ++differing;
                        }
                    }
                    // 过半的半字都不同，不是个别舍入差。
                    check(differing >
                              static_cast<std::size_t>(kPanoWidth) * kPanoHeight *
                                  4U / 2U,
                          "换了旋转矩阵之后过半的半字不同（" +
                              std::to_string(differing) + "）");
                }
            }
        }
    }

    check(session.value()->finish().operator bool(), "收尾");

    // ---- 六、colorAdjust 那条链，同样走产品路径 ----
    //
    // 七张逐列补偿表在这条路上是**每帧现算的**：分析在 ai.compose 那一步中途做，
    // 表按帧号交到柱面那一步。`attachOq101Compensation` 是那条缝在组合根这一侧的
    // 接法，而它必须从**会话自己的**注册表里取那个每会话一个的 AI 实例——取错了
    // 不会报错，只会让柱面那一步每帧都说"没有可用的分析结果"。
    {
        recipe::Oq101GraphOptions cpstOptions;
        cpstOptions.colorAdjust = true;
        cpstOptions.globalRotation = true;
        auto cpstGraph = recipe::buildOq101StageGraph(configuration, cpstOptions);
        check(cpstGraph.hasValue(), "colorAdjust 那条图");
        if (!cpstGraph) return 1;
        auto cpstPrepared = context.prepare(asset, composition, cpstGraph.value());
        check(cpstPrepared.hasValue(),
              "colorAdjust 的计划编得出来" +
                  (cpstPrepared ? std::string()
                                : "：" + cpstPrepared.error().describe()));
        if (!cpstPrepared) return 1;
        auto cpstSession = cpstPrepared.value().makeFrameSession();
        check(cpstSession.hasValue(), "colorAdjust 的会话建起来");
        if (!cpstSession) return 1;

        auto cpstResources = uploadOq101ClipResources(machine, host, root,
                                                      "oq101", kMaster, kSlave);
        check(cpstResources.hasValue(), "colorAdjust 的片段资源");
        if (!cpstResources) return 1;
        check(uploadOq101FrameResources(machine, host, mesh, {},
                                        cpstResources.value())
                  .operator bool(),
              "colorAdjust 的逐帧网格");
        // **这一步是这一段的主角。**
        const Status attached = attachOq101Compensation(
            machine, host, *cpstSession.value(), cpstResources.value());
        check(attached.operator bool(),
              "接上补偿交接口" +
                  (attached ? std::string() : "：" + attached.error().message()));
        if (!attached) return 1;
        check(cpstResources.value().compensationTables.empty(),
              "写死的那七张被清掉了（两条来路互斥）");

        auto cpstBindings = recipe::Oq101Bindings::create(
            configuration, cpstResources.value(), /*colorAdjust=*/true,
            /*transcode=*/false, /*globalRotation=*/true);
        check(cpstBindings.hasValue(),
              "colorAdjust 的绑定" +
                  (cpstBindings ? std::string()
                                : "：" + cpstBindings.error().message()));
        if (!cpstBindings) return 1;
        recipe::Oq101FrameParameters cpstFrame = frame;
        // alpha 帽的高度**不在这里写**：它来自本帧的分析，柱面那一步自己填。
        // 源图高度仍然是两眼原图的高度——`ext_alpha_ratio` 是相对它算的。
        cpstFrame.cpstSourceHeight = static_cast<std::int32_t>(kEyeSize);
        check(cpstBindings.value()->setFrameParameters(cpstFrame).operator bool(),
              "colorAdjust 的本帧参数");
        for (const auto& attachment : cpstBindings.value()->attachments()) {
            check(cpstSession.value()
                      ->bindStage(attachment.stage, attachment.binding)
                      .operator bool(),
                  "挂上 colorAdjust 的 stage " +
                      std::to_string(attachment.stage.value()));
        }
        for (const auto& eye : {std::make_pair(kMaster, master.value()),
                                std::make_pair(kSlave, slave.value())}) {
            CameraObservation observation;
            observation.camera = eye.first;
            observation.image = eye.second;
            observation.presentationTime = presentation;
            observation.duration = duration;
            check(cpstSession.value()->submit(observation).operator bool(),
                  "提交一路观测（colorAdjust）");
        }
        auto compensated = cpstSession.value()->tryReceive();
        check(compensated.hasValue(),
              "colorAdjust 跑出一帧" +
                  (compensated ? std::string()
                               : "：" + compensated.error().describe()));
        if (compensated && compensated.value()) {
            ResourceAccess& access = *machine.hostAccess();
            auto view = access.mapRead(compensated.value()->output);
            check(view.hasValue(), "读回补偿后的全景");
            if (view) {
                auto plane = view.value()->plane(0U);
                check(plane.hasValue(), "取平面");
                if (plane && baseline.size() ==
                                 static_cast<std::size_t>(kPanoWidth) *
                                     kPanoHeight * 4U) {
                    std::size_t differing = 0;
                    std::size_t index = 0;
                    for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
                        const auto* row = reinterpret_cast<const std::uint16_t*>(
                            plane.value().data + y * plane.value().rowStride);
                        for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
                            if (row[x] != baseline[index]) ++differing;
                            ++index;
                        }
                    }
                    // **非空性守卫。** 补偿没接上（或者恒等）时这个数是 0，而
                    // 上面每一条断言仍然全绿。
                    check(differing != 0U,
                          "带补偿的全景与不带补偿的不同（" +
                              std::to_string(differing) + " / " +
                              std::to_string(baseline.size()) + "）");
                    std::printf("  颜色补偿改了 %zu / %zu 个半字\n", differing,
                                baseline.size());
                }
            }
        }
        check(cpstSession.value()->finish().operator bool(),
              "colorAdjust 的会话收尾");
    }

    // ---- 七、转码那条图：会话的形态 ----
    //
    // `transportClip` 要的正是"从解码开始、到编码结束"的那种会话，而会话的形态由
    // **计划的第一步与最后一步**决定。这一段验的就是那条计划编得出来、而且形态对。
    // 真素材那一趟（真的 HEVC 字节进、真的 MP4 出）还要一份码流夹具，那是下一步。
    {
        MachineOptions withCodec;
        withCodec.enableGpu = false;
        withCodec.enableRga = false;
        withCodec.enableDmaBuf = false;
        // 硬件编解码要开：没有它这条计划会如实说"缺 videoDecoding"。
        withCodec.enableHardwareCodec = true;
        auto codecMachine = Machine::probe(withCodec);
        check(codecMachine.hasValue(), "再探一台开着编解码的机器");
        if (codecMachine) {
            Machine& coded = *codecMachine.value();
            check(registerStudio1211(coded, assets).hasValue(),
                  "在这台上也登记配方");
            recipe::Oq101GraphOptions transcodeOptions;
            transcodeOptions.transcode = true;
            auto transcodeGraph =
                recipe::buildOq101StageGraph(configuration, transcodeOptions);
            check(transcodeGraph.hasValue(), "转码那条图");
            if (transcodeGraph) {
                Context codedContext = coded.makeContext();
                auto transcodePlan = codedContext.prepare(asset, composition,
                                                          transcodeGraph.value());
                if (!transcodePlan) {
                    // 这台机器上没有编解码 provider 时如实说明，而不是让
                    // "形态不对"与"根本没编出来"混在一起。
                    std::printf("  [说明] 转码计划编不出来：%s\n",
                                transcodePlan.error().describe().c_str());
                    const std::string described =
                        transcodePlan.error().describe();
                    check(described.find("VideoDecoding") != std::string::npos ||
                              described.find("VideoEncoding") !=
                                  std::string::npos,
                          "编不出来的理由是缺编解码能力，不是别的");
                } else {
                    auto transcodeSession =
                        transcodePlan.value().makeFrameSession();
                    check(transcodeSession.hasValue(), "转码会话建起来");
                    if (transcodeSession) {
                        check(transcodeSession.value()->decodesInput(),
                              "转码会话从解码开始");
                        check(transcodeSession.value()->encodesOutput(),
                              "转码会话以编码结束");
                        // **反向**：交已解码的观测那条口是关着的。这一条说明形态
                        // 真的改变了行为，而不只是两个布尔翻了一下。
                        CameraObservation observation;
                        observation.camera = kMaster;
                        observation.image = master.value();
                        observation.presentationTime = presentation;
                        observation.duration = duration;
                        check(!transcodeSession.value()->submit(observation),
                              "转码会话拒绝已解码的观测");
                        check(!transcodeSession.value()->tryReceive(),
                              "转码会话也不给拼好的帧");
                    }
                }
            }
        }
    }

    if (failures == 0) {
        std::printf("  从 Machine 到一张全景，中间没有一行夹具注册\n");
    }
    return failures == 0 ? 0 : 1;
}
