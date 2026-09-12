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
#include "pano/assembly/studio1211_geometry.hpp"
#include "pano/core/half.hpp"
#include "pano/platforms/host/global_rotation.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/recipes/studio1211/global_rotation.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace recipe = pano::recipes::studio1211;
namespace dji = pano::cameras::dji;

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

// ---- 元数据夹具 ----
//
// 逐字取自 `assembly.studio1211_geometry` 的那一份（那里还验了取字段的每一条细节）。
// 这里要的只是"一段合法的元数据"，用来让绑定自己推进每帧几何。**量级本身是前提**：
// LRO 是每行读出的纳秒数，8594 让整帧读出接近 33 ms；随手写个小数会让 2400 条切片
// 全部落在同一对姿态之间，"采样位置算错了"因此不可观测。
constexpr std::uint32_t kImuRate = 1000;
constexpr std::size_t kAttitudesPerFrame = 240;

dji::FactoryLensCalibration makeLens(double seed) {
    dji::FactoryLensCalibration lens;
    lens.fx = 1200.0 + seed;
    lens.fy = 1201.5 + seed;
    lens.cx = 960.25 + seed;
    lens.cy = 960.75 - seed;
    lens.xi = 0.35 + seed * 0.01;
    for (unsigned index = 0; index < 7U; ++index) {
        lens.radial[index] = 0.001 * (index + 1U) + seed * 0.0001;
    }
    lens.radialCount = 7;
    lens.tangential[0] = 0.0002 + seed * 1e-5;
    lens.tangential[1] = -0.0003 - seed * 1e-5;
    lens.tangentialCount = 2;
    lens.yaw = 0.02 + seed * 0.001;
    lens.pitch = -0.015 + seed * 0.001;
    lens.roll = 0.005 - seed * 0.001;
    lens.imageWidth = 3840;
    lens.imageHeight = 3840;
    lens.calibrationTemperature = static_cast<std::int16_t>(40 + seed);
    lens.temperatureCompensationEnabled = true;
    lens.temperatureCompensationK = 0.0021 + seed * 1e-5;
    lens.cameraImuCalibrationEnabled = true;
    lens.cameraImuExtrinsic =
        Quaternion::fromAxisAngle(Vector3{0, 1, 0}, Radians{0.02 + seed * 0.01});
    return lens;
}

std::vector<Quaternion> makeAttitudes(std::size_t count, double turn) {
    std::vector<Quaternion> samples(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double angle =
            turn * (0.01 + 0.02 * static_cast<double>(index) /
                               static_cast<double>(count));
        samples[index] =
            Quaternion::fromAxisAngle(Vector3{0.3, 0.2, 0.93}, Radians{angle});
    }
    return samples;
}

dji::VideoMetadata makeMetadata(int frames) {
    dji::VideoMetadata metadata;
    metadata.productSchema = "oq101";
    metadata.clip.productName = "Osmo 360";
    metadata.clip.productProtoVersion = "10.1.0";
    metadata.clip.imuSamplingRate = kImuRate;
    metadata.clip.lroValue = 8594;
    metadata.clip.sensorWidth = 3840;
    metadata.clip.sensorHeight = 3840;
    metadata.clip.itdValue = 7;
    metadata.eisItdValue = 11;
    dji::PanoramaCalibration calibration;
    calibration.master = makeLens(0.0);
    calibration.slave = makeLens(1.0);
    metadata.calibration = calibration;
    for (int index = 0; index < frames; ++index) {
        dji::ImuFrame frame;
        frame.frameSequence = static_cast<std::uint64_t>(index);
        frame.frameTimestamp =
            1000000ULL + 33000ULL * static_cast<unsigned>(index);
        dji::TimedAttitude current;
        current.timestamp = static_cast<std::uint32_t>(frame.frameTimestamp);
        current.imuToWorld = makeAttitudes(kAttitudesPerFrame, 1.0 + 0.5 * index);
        frame.multiCurrent = current;
        if (index != 0) {
            dji::TimedAttitude previous;
            previous.imuToWorld =
                makeAttitudes(kAttitudesPerFrame, 0.5 + 0.5 * index);
            frame.multiPrevious = previous;
        }
        frame.exposureTime = {1, 1000 + index * 250};
        frame.exposureTimePresent = true;
        frame.vsyncPosition = static_cast<std::uint32_t>(index % 8);
        metadata.imuFrames.push_back(std::move(frame));
        for (std::size_t track = 0; track < 2U; ++track) {
            dji::ExposureFrame exposure;
            exposure.metadataTrack = track;
            exposure.frameTimestamp =
                1000000ULL + 33000ULL * static_cast<unsigned>(index);
            exposure.exposureTime = {1, 1000};
            metadata.exposureFrames.push_back(exposure);
            dji::SensorTemperatureFrame temperature;
            temperature.metadataTrack = track;
            temperature.value = track == 0U ? 20.0F + index : 60.0F + index;
            metadata.temperatureFrames.push_back(temperature);
        }
    }
    return metadata;
}

recipe::Oq101Configuration makeConfiguration() {
    recipe::Oq101Configuration configuration;
    // **柱面的画布按产品那条链的比例缩到夹具尺寸上。** 产品是输出 7680×3840、
    // 柱面 3840×2160：柱面宽是输出宽的一半、16:9。夹具此前照抄了产品的
    // 3840×2160，而输出只有 128×64——在柱面渲在输出尺寸上的那一版里这两个数
    // 不参与渲染，所以照抄没有后果；现在它们是柱面的画布，照抄会让一个单元
    // 用例去渲一张 66 MB 的纹理。
    configuration.cylinderWidth = kPanoWidth / 2U;
    configuration.cylinderHeight = kPanoHeight * 9U / 16U;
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

    // ---- 七、每帧几何由绑定自己推进 ----
    //
    // 产品那条路上调用方**没法**在两次 submit 之间写本帧参数：解码驱动的会话里
    // 重排序缓冲在解码器里，一次 submit 可能吐零帧也可能吐好几帧，"下一帧是哪一帧"
    // 不可知。所以网格、四个行区间与全局旋转矩阵由绑定按它手里的 `FrameSet` 去取
    // （`Oq101AttitudeSource`）。这一段验的是那条路真的通，而且**每帧真的在变**。
    {
        // 传感器尺寸要与元数据一致：网格的 texcoord 是按 `sensorWidth-1` 归一化的，
        // 所以眼睛本身仍然可以很小（采样用的是归一化坐标）。
        recipe::Oq101Configuration geometryConfiguration = configuration;
        geometryConfiguration.inputWidth = 3840;
        geometryConfiguration.inputHeight = 3840;
        const dji::VideoMetadata metadata = makeMetadata(/*frames=*/3);

        recipe::Oq101GraphOptions options;
        options.globalRotation = true;
        auto geometryGraph =
            recipe::buildOq101StageGraph(geometryConfiguration, options);
        check(geometryGraph.hasValue(), "几何驱动那条图");
        if (!geometryGraph) return 1;
        auto geometryPrepared =
            context.prepare(asset, composition, geometryGraph.value());
        check(geometryPrepared.hasValue(),
              "几何驱动的计划" +
                  (geometryPrepared ? std::string()
                                    : "：" + geometryPrepared.error().describe()));
        if (!geometryPrepared) return 1;
        auto geometrySession = geometryPrepared.value().makeFrameSession();
        check(geometrySession.hasValue(), "几何驱动的会话");
        if (!geometrySession) return 1;

        auto geometryResources = uploadOq101ClipResources(
            machine, host, root, "oq101", kMaster, kSlave);
        check(geometryResources.hasValue(), "几何驱动的片段资源");
        if (!geometryResources) return 1;
        // **不装网格**：它每帧现算。装了也会被顶掉，但那样就看不出"现算的真的
        // 被用上了"。
        const Status geometryAttached = attachOq101Geometry(
            machine, host, metadata, geometryConfiguration,
            geometryResources.value());
        check(geometryAttached.operator bool(),
              "接上每帧几何" +
                  (geometryAttached ? std::string()
                                    : "：" + geometryAttached.error().message()));
        if (!geometryAttached) return 1;
        check(geometryResources.value().valid(),
              "没有片段级网格也算齐了（网格每帧现算）");

        auto geometryBindings = recipe::Oq101Bindings::create(
            geometryConfiguration, geometryResources.value(),
            /*colorAdjust=*/false, /*transcode=*/false, /*globalRotation=*/true);
        check(geometryBindings.hasValue(),
              "几何驱动的绑定" +
                  (geometryBindings ? std::string()
                                    : "：" + geometryBindings.error().message()));
        if (!geometryBindings) return 1;
        recipe::Oq101FrameParameters geometryFrame;
        // 四个行区间**不写**：它们来自本帧的网格。但 `valid()` 仍然要求非空有序，
        // 所以这里写一份合法的占位，下面用"两帧输出不同"证明用的不是它。
        geometryFrame.masterRowBegin = 0;
        geometryFrame.masterRowEnd = 1;
        geometryFrame.slaveRowBegin = 0;
        geometryFrame.slaveRowEnd = 1;
        geometryFrame.stitchWidth = 0.2F;
        geometryFrame.cpstSourceHeight = static_cast<std::int32_t>(kEyeSize);
        check(geometryBindings.value()
                  ->setFrameParameters(geometryFrame)
                  .operator bool(),
              "几何驱动的本帧参数");
        for (const auto& attachment : geometryBindings.value()->attachments()) {
            check(geometrySession.value()
                      ->bindStage(attachment.stage, attachment.binding)
                      .operator bool(),
                  "挂上几何驱动的 stage " +
                      std::to_string(attachment.stage.value()));
        }

        // 跑两帧。两帧的姿态不同（夹具里逐帧变），所以网格、旋转矩阵与成片都该不同。
        std::vector<std::vector<std::uint16_t>> frames;
        for (unsigned pass = 0; pass < 2U; ++pass) {
            const MediaTime stamp = MediaTime::makeUnchecked(
                static_cast<std::int64_t>(3000 * pass), 90000,
                clocks::presentation);
            for (const auto& eye : {std::make_pair(kMaster, master.value()),
                                    std::make_pair(kSlave, slave.value())}) {
                CameraObservation observation;
                observation.camera = eye.first;
                observation.image = eye.second;
                observation.presentationTime = stamp;
                observation.duration = duration;
                check(geometrySession.value()->submit(observation).operator bool(),
                      "提交一路观测（几何驱动，第 " + std::to_string(pass + 1U) +
                          " 帧）");
            }
            auto produced = geometrySession.value()->tryReceive();
            check(produced.hasValue() && produced.value().has_value(),
                  "几何驱动跑出第 " + std::to_string(pass + 1U) + " 帧" +
                      (produced ? std::string()
                                : "：" + produced.error().describe()));
            if (!produced || !produced.value()) break;
            ResourceAccess& access = *machine.hostAccess();
            auto view = access.mapRead(produced.value()->output);
            check(view.hasValue(), "读回几何驱动的全景");
            if (!view) break;
            auto plane = view.value()->plane(0U);
            if (!plane) break;
            std::vector<std::uint16_t> samples;
            samples.reserve(static_cast<std::size_t>(kPanoWidth) * kPanoHeight *
                            4U);
            for (std::uint32_t y = 0; y < kPanoHeight; ++y) {
                const auto* row = reinterpret_cast<const std::uint16_t*>(
                    plane.value().data + y * plane.value().rowStride);
                for (std::uint32_t x = 0; x < kPanoWidth * 4U; ++x) {
                    samples.push_back(row[x]);
                }
            }
            frames.push_back(std::move(samples));
        }
        check(frames.size() == 2U, "两帧都跑出来了");

        // ---- 旋转矩阵真的是本帧算出来的那一个 ----
        //
        // 成片上只看得出"两帧不同"，而那由网格在动就能满足。所以这里直接比矩阵：
        // 在测试里用同一份元数据**另建一条驱动**，算出第 2 帧（会话跑到的最后一帧）
        // 的期望值，要求逐位相同。
        {
            const recipe::Oq101Bindings::FrameGeometrySnapshot snapshot =
                geometryBindings.value()->frameGeometry();
            check(snapshot.valid, "绑定留下了本帧几何的快照");
            check(snapshot.sequence == 1U,
                  "快照是最后那一帧的（sequence " +
                      std::to_string(snapshot.sequence) + "）");
            auto sources =
                makeOq101GeometrySources(metadata, geometryConfiguration);
            check(sources.hasValue(), "对照：建几何来源");
            if (sources && snapshot.valid) {
                auto reference =
                    recipe::Oq101GeometryDriver::create(sources.value().setup);
                check(reference.hasValue(), "对照：建驱动");
                if (reference) {
                    recipe::Oq101GeometryDriver driver =
                        std::move(reference).value();
                    bool matched = false;
                    bool identity = true;
                    for (std::size_t index = 0; index < 2U; ++index) {
                        auto attitudes = makeOq101FrameAttitudes(
                            metadata, sources.value(), index);
                        check(attitudes.hasValue(),
                              "对照：第 " + std::to_string(index) + " 帧的姿态");
                        if (!attitudes) break;
                        auto advanced = driver.advance(attitudes.value());
                        check(advanced.hasValue(),
                              "对照：推进第 " + std::to_string(index) + " 帧");
                        if (!advanced) break;
                        if (index != 1U) continue;
                        auto expected = recipe::makeOsmo360GlobalRotation(
                            advanced.value().studioView,
                            geometryFrame.globalRotation);
                        check(expected.hasValue(), "对照：合成旋转矩阵");
                        if (!expected) break;
                        matched = expected.value().values == snapshot.rotation.values;
                        const recipe::GlobalRotation3 unit;
                        identity = expected.value().values == unit.values;
                        check(snapshot.masterRowBegin ==
                                  static_cast<std::uint32_t>(
                                      advanced.value().mesh.masterRowBegin) &&
                                  snapshot.slaveRowEnd ==
                                      static_cast<std::uint32_t>(
                                          advanced.value().mesh.slaveRowEnd),
                              "行区间也是本帧网格给的");
                    }
                    check(matched, "旋转矩阵与另建驱动算出来的逐位相同");
                    // **非空性守卫。** 期望值恰好是单位阵时，"用了调用方那一份
                    // （默认单位阵）"与"用了算出来的"分不开。
                    check(!identity, "期望的旋转矩阵不是单位阵（断言不是空的）");
                }
            }
        }
        if (frames.size() == 2U) {
            std::size_t differing = 0;
            for (std::size_t index = 0; index < frames[0].size(); ++index) {
                if (frames[0][index] != frames[1][index]) ++differing;
            }
            // **非空性守卫。** 网格没在推进（比如驱动每帧都拿第 0 帧的姿态）时
            // 这个数是 0，而上面每一条断言仍然全绿。
            check(differing != 0U,
                  "两帧的成片不同，说明几何真的逐帧推进（" +
                      std::to_string(differing) + " / " +
                      std::to_string(frames[0].size()) + "）");
            std::printf("  几何逐帧推进：两帧相差 %zu / %zu 个半字\n", differing,
                        frames[0].size());
        }
        check(geometrySession.value()->finish().operator bool(),
              "几何驱动的会话收尾");

        // ---- 那个矩阵真的被**用上**了 ----
        //
        // 上面比的是快照里的矩阵算得对；这一条比的是它有没有进到参数块里。两者是
        // 两件事：把 `params.rowMajor = slot->rotation.values` 那一行删掉之后，快照
        // 仍然是对的，成片也仍然逐帧变（网格在动）——只是整片没有增稳。
        //
        // 做法：同一份元数据再跑一条**不带全局旋转那一步**的链（六步，止于
        // Cylinder）。两条链的网格逐帧相同，所以差别只能来自那一步。带上它之后
        // 过半的半字都该不同；用单位阵去转会让它几乎原样通过，那时这个数是个位数。
        //
        // **不带旋转那条要渲在柱面自己的画布上**，否则它交出来的不是带旋转那条链
        // 喂给旋转的那张图，两者没法逐位比。带旋转时柱面渲在 `cylinderWidth ×
        // cylinderHeight` 上、由旋转放大到输出（见 `oq101_graph.cpp` 里那一段）；
        // 所以这里把不带旋转那条的**输出**就设成柱面的画布。
        recipe::Oq101GraphOptions withoutRotation;
        withoutRotation.globalRotation = false;
        recipe::Oq101Configuration plainConfiguration = geometryConfiguration;
        plainConfiguration.outputWidth = geometryConfiguration.cylinderWidth;
        plainConfiguration.outputHeight = geometryConfiguration.cylinderHeight;
        const auto plainWidth =
            static_cast<std::uint32_t>(plainConfiguration.outputWidth);
        const auto plainHeight =
            static_cast<std::uint32_t>(plainConfiguration.outputHeight);
        Composition plainComposition = composition;
        plainComposition.output.width = plainWidth;
        plainComposition.output.height = plainHeight;
        plainComposition.output.format = rgba16Float(plainWidth, plainHeight);
        auto plainGraph =
            recipe::buildOq101StageGraph(plainConfiguration, withoutRotation);
        check(plainGraph.hasValue(), "不带旋转那条图");
        auto plainPrepared = plainGraph.hasValue()
            ? context.prepare(asset, plainComposition, plainGraph.value())
            : Result<PreparedComposition>{
                  makeError(domain::runtime, ErrorCode::internalError, "no graph")};
        check(plainPrepared.hasValue(), "不带旋转的计划");
        if (plainPrepared) {
            auto plainSession = plainPrepared.value().makeFrameSession();
            check(plainSession.hasValue(), "不带旋转的会话");
            auto plainResources = uploadOq101ClipResources(
                machine, host, root, "oq101", kMaster, kSlave);
            check(plainResources.hasValue(), "不带旋转的片段资源");
            if (plainSession && plainResources) {
                check(attachOq101Geometry(machine, host, metadata,
                                          plainConfiguration,
                                          plainResources.value())
                          .operator bool(),
                      "不带旋转那条也接上每帧几何");
                auto plainBindings = recipe::Oq101Bindings::create(
                    plainConfiguration, plainResources.value(),
                    /*colorAdjust=*/false, /*transcode=*/false,
                    /*globalRotation=*/false);
                check(plainBindings.hasValue(), "不带旋转的绑定");
                if (plainBindings) {
                    check(plainBindings.value()
                              ->setFrameParameters(geometryFrame)
                              .operator bool(),
                          "不带旋转的本帧参数");
                    for (const auto& attachment :
                         plainBindings.value()->attachments()) {
                        check(plainSession.value()
                                  ->bindStage(attachment.stage,
                                              attachment.binding)
                                  .operator bool(),
                              "挂上不带旋转的 stage " +
                                  std::to_string(attachment.stage.value()));
                    }
                    // 只要第一帧：上面那条链的第一帧已经抄在 frames[0] 里。
                    for (const auto& eye :
                         {std::make_pair(kMaster, master.value()),
                          std::make_pair(kSlave, slave.value())}) {
                        CameraObservation observation;
                        observation.camera = eye.first;
                        observation.image = eye.second;
                        observation.presentationTime =
                            MediaTime::makeUnchecked(0, 90000,
                                                     clocks::presentation);
                        observation.duration = duration;
                        check(plainSession.value()
                                  ->submit(observation)
                                  .operator bool(),
                              "提交一路观测（不带旋转）");
                    }
                    auto plain = plainSession.value()->tryReceive();
                    check(plain.hasValue() && plain.value().has_value(),
                          "不带旋转跑出一帧");
                    if (plain && plain.value() && frames.size() == 2U) {
                        ResourceAccess& access = *machine.hostAccess();
                        auto view = access.mapRead(plain.value()->output);
                        check(view.hasValue(), "读回不带旋转的全景");
                        if (view) {
                            auto plane = view.value()->plane(0U);
                            if (plane) {
                                // **拿"差了多少"是分不开的。** 用单位阵去转同样会
                                // 改掉四成的半字（球面反算的往返不是恒等映射），
                                // 实测 6824 对 13362——两个都"很大"。所以这里直接
                                // 用 host 那条 kernel 按**期望矩阵**转一遍，要求与
                                // 链上那一步的输出逐位相同。
                                const recipe::Oq101Bindings::
                                    FrameGeometrySnapshot snapshot =
                                        plainBindings.value()->frameGeometry();
                                check(snapshot.valid,
                                      "不带旋转那条也留下了几何快照");
                                pano::platforms::host::Rgba16FloatSpan source;
                                source.data =
                                    reinterpret_cast<const std::uint16_t*>(
                                        plane.value().data);
                                source.width = plainWidth;
                                source.height = plainHeight;
                                source.rowStride = plane.value().rowStride;
                                auto rotated = pano::platforms::host::
                                    renderGlobalRotationRgba16Float(
                                        source, snapshot.rotation, kPanoWidth,
                                        kPanoHeight);
                                check(rotated.hasValue(),
                                      "对照：host kernel 按期望矩阵转一遍");
                                if (rotated) {
                                    std::size_t differing = 0;
                                    for (std::size_t index = 0;
                                         index < frames[0].size() &&
                                         index < rotated.value().half_bits.size();
                                         ++index) {
                                        if (rotated.value().half_bits[index] !=
                                            frames[0][index]) {
                                            ++differing;
                                        }
                                    }
                                    check(differing == 0U,
                                          "链上那一步的输出与按期望矩阵转的逐位"
                                          "相同（差 " + std::to_string(differing) +
                                              "）");
                                    std::printf(
                                        "  旋转那一步与对照逐位相同（%zu 个半字）"
                                        "\n",
                                        frames[0].size());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- 八、转码那条图：会话的形态 ----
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
