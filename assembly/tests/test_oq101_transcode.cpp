// 真码流走完整条转码计划：HEVC 字节进、MP4 出。
//
// 这是 P5 第 4 项的那一趟。之前每一段都验过了：
//
//   `assembly.oq101_end_to_end`   六步跑在产品路径上（观测进、帧出）；
//   `assembly.clip_transport`     搬运的背压、排干与音频前缀（用替身）；
//   `recipe.studio1211.oq101_graph` 转码那条图的形状。
//
// **缺的一直是把它们连起来。** 而连起来之后立刻暴露了两件此前没人问过的事：
// 硬件解码器交出的是 P010、硬件编码器只收 P010，而这条链中间全是 RGBA16Float——
// 于是转码那条图必须自己带上解包与打包两步。旧实现里这两次转换在 stitcher 之外，
// 由驱动解码器的那一层做（`DjiOq101Main10StitcherOptions` 写着"单颗鱼眼的
// RGBA16Float 尺寸"）；新架构把解码放进了计划，转换也就必须在计划里有位置。
//
// 码流是这里**现编的**：两只眼各自用 VideoToolbox 编出几帧 HEVC，再喂回去。这样
// 不依赖外部素材，而 hvcC、参数集、时间戳都是真的。

#include <cstdio>
#include <deque>
#include <unistd.h>
#include <filesystem>
#include <string>
#include <vector>

#include "pano/assembly/clip_transport.hpp"
#include "pano/assembly/studio1211.hpp"
#include "pano/assembly/studio1211_bindings.hpp"
#include "pano/platforms/apple/hevc_encoder.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace recipe = pano::recipes::studio1211;
namespace osv = pano::containers::osv;
namespace mp4 = pano::containers::mp4;
namespace apple = pano::platforms::apple;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr CameraID kMaster{1};
constexpr CameraID kSlave{2};
// 眼睛小一点：这一条问的是链接得上不上，不是像素算得多快。HEVC 对 64×64 没问题。
constexpr std::uint32_t kEyeSize = 64;
constexpr std::uint32_t kSeamWidth = 960;
constexpr std::uint32_t kSeamHeight = 96;
constexpr std::uint32_t kPanoWidth = 128;
constexpr std::uint32_t kPanoHeight = 64;
constexpr std::int32_t kTimescale = 30000;
constexpr std::int64_t kFrameDuration = 1001;
constexpr int kFrameCount = 4;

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

ColorSpec bt709Limited() {
    ColorSpec color;
    color.primaries = ColorSpec::Primaries::bt709;
    color.transfer = ColorSpec::Transfer::bt709;
    color.matrix = ColorSpec::Matrix::bt709;
    color.range = ColorSpec::Range::limited;
    return color;
}

// 逐帧变化、两眼不同的 P010 内容。常数内容会让"两路接反"与"某一路没进链"都不可
// 观测；不变的内容还会让编码器把后面几帧压成几乎空的 P 帧。
void fillEye(std::vector<std::uint16_t>& luma,
             std::vector<std::uint16_t>& chroma, int frame, bool second) {
    for (std::uint32_t y = 0; y < kEyeSize; ++y) {
        for (std::uint32_t x = 0; x < kEyeSize; ++x) {
            const std::uint32_t base = second ? 300U : 700U;
            const std::uint32_t code =
                base + (x * 4U + y * 2U + static_cast<std::uint32_t>(frame) * 17U) % 200U;
            luma[y * kEyeSize + x] = static_cast<std::uint16_t>(code << 6);
        }
    }
    for (std::uint32_t y = 0; y < kEyeSize / 2U; ++y) {
        for (std::uint32_t x = 0; x < kEyeSize; ++x) {
            const std::uint32_t code =
                512U + ((second ? 40U : 200U) + x * 3U + y) % 120U;
            chroma[y * kEyeSize + x] = static_cast<std::uint16_t>(code << 6);
        }
    }
}

// 一只眼的 HEVC 样本。**两个编码器完全串行地跑**：硬件 session 之间会互相影响，
// 交替提交时两边看到的不是同一条件（`sdk.migration_apple_hevc_encoder` 记着这一条）。
Result<std::vector<containers::hevc::Sample>> encodeEye(bool second) {
    apple::HevcEncoderConfig config;
    config.width = kEyeSize;
    config.height = kEyeSize;
    config.averageBitrate = 2'000'000;
    config.keyframeInterval = 2;
    config.frameRateNumerator = kTimescale;
    config.frameRateDenominator = static_cast<std::uint32_t>(kFrameDuration);
    config.color = bt709Limited();
    config.allowFrameReordering = false;
    // 这一条用例要的是"链接得上"，不是硬件性能，所以允许软件编码器。
    config.requireHardware = false;

    auto encoder = apple::HevcEncoder::create(config);
    if (!encoder) return std::move(encoder).error();
    std::vector<std::uint16_t> luma(static_cast<std::size_t>(kEyeSize) * kEyeSize);
    std::vector<std::uint16_t> chroma(static_cast<std::size_t>(kEyeSize) *
                                      (kEyeSize / 2U));
    const std::size_t rowStride = static_cast<std::size_t>(kEyeSize) *
                                  sizeof(std::uint16_t);
    std::vector<containers::hevc::Sample> samples;
    for (int frame = 0; frame < kFrameCount; ++frame) {
        fillEye(luma, chroma, frame, second);
        ConstP010Image image;
        image.width = kEyeSize;
        image.height = kEyeSize;
        image.luma = {luma, rowStride};
        image.chroma = {chroma, rowStride};
        const auto pts = MediaTime::makeUnchecked(
            static_cast<std::int64_t>(frame) * kFrameDuration, kTimescale,
            clocks::presentation);
        const auto duration = MediaTime::makeUnchecked(
            kFrameDuration, kTimescale, clocks::presentation);
        if (Status ok = encoder.value()->encode(image, pts, duration, samples);
            !ok) {
            return std::move(ok).error();
        }
    }
    if (Status ok = encoder.value()->finish(samples); !ok) {
        return std::move(ok).error();
    }
    return samples;
}

// 把两只眼的样本按 OSV 的顺序（slave 在前）排成 packet 流。
class SampleSource final : public ClipPacketSource {
public:
    std::deque<osv::DemuxedPacket> packets;
    osv::DemuxInfo demuxInfo;

    const osv::DemuxInfo& info() const override { return demuxInfo; }
    Result<std::optional<osv::DemuxedPacket>> readPacket() override {
        if (packets.empty()) return std::optional<osv::DemuxedPacket>{};
        osv::DemuxedPacket packet = std::move(packets.front());
        packets.pop_front();
        return std::optional<osv::DemuxedPacket>{std::move(packet)};
    }
};

class SessionPort final : public ClipSessionPort {
public:
    explicit SessionPort(PanoramaSession& session) : session_(&session) {}
    bool decodesInput() const override { return session_->decodesInput(); }
    bool encodesOutput() const override { return session_->encodesOutput(); }
    bool supportsConcurrentInput() const override { return session_->decodePipelineEnabled(); }
    Status submit(CameraID camera, EncodedSample sample) override {
        return session_->submit(camera, std::move(sample));
    }
    Result<std::optional<EncodedSample>> tryReceiveSample() override {
        return session_->tryReceiveSample();
    }
    Status finish() override { return session_->finish(); }

private:
    PanoramaSession* session_;
};

class MuxerSink final : public ClipSampleSink {
public:
    explicit MuxerSink(std::unique_ptr<mp4::HevcMuxer> muxer)
        : muxer_(std::move(muxer)) {}
    Status writeSample(mp4::VideoSample sample) override {
        return muxer_->writeSample(sample);
    }
    Status writeAudioPacket(const osv::OpaquePacket& packet) override {
        return muxer_->writeAudioPacket(packet);
    }
    Status finish() override { return muxer_->finish(); }
    std::size_t sampleCount() const { return muxer_->sampleCount(); }

private:
    std::unique_ptr<mp4::HevcMuxer> muxer_;
};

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
            mesh.master[y * width + x] = {0.1F + 0.8F * ramp, v};
            mesh.slave[y * width + x] = {0.9F - 0.8F * ramp, v};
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
    std::printf("OQ101 转码：HEVC 进、MP4 出\n");

    const std::string root = resourceRoot();
    if (root.empty() || !std::filesystem::is_directory(root)) {
        std::printf("\n这台机器上没有 1.2.11 资源根，跳过\n");
        return 77;
    }
    if (!apple::videoToolboxEncoderAvailable() || !mp4::available()) {
        std::printf("\n这台机器上没有 VideoToolbox 编码器或 MP4 封装，跳过\n");
        return 77;
    }

    // ---- 一、现编两只眼的码流 ----
    auto slaveSamples = encodeEye(/*second=*/true);
    auto masterSamples = encodeEye(/*second=*/false);
    if (!slaveSamples || !masterSamples) {
        std::printf("\n这台机器上编不出 HEVC（%s），跳过\n",
                    (slaveSamples ? masterSamples.error() : slaveSamples.error())
                        .message()
                        .c_str());
        return 77;
    }
    check(!slaveSamples.value().empty() && !masterSamples.value().empty(),
          "两只眼都编出了样本");
    check(slaveSamples.value().front().decoderConfigurationRecord.has_value(),
          "首个样本带 hvcC");
    if (slaveSamples.value().empty() || masterSamples.value().empty() ||
        !slaveSamples.value().front().decoderConfigurationRecord) {
        return 1;
    }
    // 两眼的内容不同，所以码流也该不同——否则"某一路没进链"不可观测。
    check(slaveSamples.value().front().data != masterSamples.value().front().data,
          "两只眼的码流不同");

    // ---- 二、装机器、编转码计划 ----
    MachineOptions options;
    options.enableGpu = false;
    options.enableRga = false;
    options.enableDmaBuf = false;
    options.enableHardwareCodec = true;
    auto probed = Machine::probe(options);
    check(probed.hasValue(), "探测机器");
    if (!probed) return 1;
    Machine& machine = *probed.value();
    Studio1211Assets assets;
    assets.resourceRoot = root;
    check(registerStudio1211(machine, assets).hasValue(), "登记配方");

    const recipe::Oq101Configuration configuration = makeConfiguration();
    recipe::Oq101GraphOptions graphOptions;
    graphOptions.transcode = true;
    // 全局旋转默认为真，这里显式写出来：它是产品链的一部分，转码那条也要带它。
    graphOptions.globalRotation = true;
    auto graph = recipe::buildOq101StageGraph(configuration, graphOptions);
    check(graph.hasValue(), "转码那条图");
    if (!graph) return 1;

    auto rig = CameraRig::make(
        {makeCamera(kMaster, 0.0), makeCamera(kSlave, 180.0)},
        Transform<ImuFrame, RigFrame>::identity());
    check(rig.hasValue(), "相机装配");
    if (!rig) return 1;
    CaptureDescriptor capture;
    capture.clip = ClipID{11U};
    capture.productSchema = "oq101";
    capture.timescale = kTimescale;
    capture.frameCount = kFrameCount;
    capture.hasCalibration = true;
    const Asset asset{capture, std::move(rig).value()};

    Composition composition;
    composition.recipe = RecipeID{"studio1211", 1};
    composition.output.projection = Projection::equirectangular;
    composition.output.width = kPanoWidth;
    composition.output.height = kPanoHeight;
    // 输出格式是**编码之前那张 P010**：计划的最后一步是编码，它吃 P010。
    ImageDescriptor outputFormat;
    outputFormat.width = kPanoWidth;
    outputFormat.height = kPanoHeight;
    outputFormat.sample = SampleType::unorm16;
    outputFormat.channels = ChannelOrder::yuv420SemiPlanar;
    outputFormat.bitsPerSample = 10;
    outputFormat.validRegion = Rect{0, 0, kPanoWidth, kPanoHeight};
    outputFormat.color = bt709Limited();
    composition.output.format = outputFormat;

    Context context = machine.makeContext();
    const BackendDeviceID host = machine.hostDevice();
    const recipe::EisDualCameraCpuMesh mesh =
        makeMesh(configuration.meshWidth, configuration.meshHeight);

    // OSV 的固定顺序：第一路是 slave。`swapEyes` 把两只眼的码流对调。
    const auto fillSource = [&](SampleSource& into, bool swapEyes) {
        for (std::size_t index = 0;
             index < slaveSamples.value().size() &&
             index < masterSamples.value().size();
             ++index) {
            for (const bool isSlave : {true, false}) {
                osv::CameraVideoPacket packet;
                packet.camera = isSlave ? osv::Camera::camera01Slave
                                        : osv::Camera::camera00Master;
                packet.streamIndex = isSlave ? 0 : 1;
                const bool takeSlaveStream = swapEyes ? !isSlave : isSlave;
                packet.sample =
                    (takeSlaveStream ? slaveSamples : masterSamples)
                        .value()[index];
                into.packets.push_back(packet);
            }
        }
    };

    // 整趟搬运包成一个闭包：**要跑两遍。** 第二遍把两只眼的码流对调，两次的
    // MP4 字节必须不同——否则"两眼接到哪一路"在这条用例里不可观测，而接反不会
    // 报错，只会让成片的两半互换。会话是一次性的（终态不可复用），所以每一遍
    // 都要新的会话、新的解码器与编码器。
    const auto runOnce = [&](bool swapEyes, std::size_t& samplesOut,
                             std::vector<std::uint8_t>& bytes, bool pipeline = false) -> Status {
        auto prepared = context.prepare(asset, composition, graph.value());
        if (!prepared) {
            return makeError(domain::runtime, ErrorCode::internalError,
                             "转码计划编译失败：" + prepared.error().describe());
        }
        auto session = prepared.value().makeFrameSession();
        if (!session) return Status{std::move(session).error()};
        if (!session.value()->decodesInput() ||
            !session.value()->encodesOutput()) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "会话的形态不是从解码开始、到编码结束");
        }

        for (const CameraID camera : {kMaster, kSlave}) {
            VideoDecoderRequest request;
            request.codec = "hevc";
            // 两只眼的码流都是同一套编码参数，所以 hvcC 用哪一份都行；
            // 对调时也一样。
            request.configuration =
                *slaveSamples.value().front().decoderConfigurationRecord;
            request.outputDomain = domains::host;
            if (Status ok = session.value()->openDecoder(camera, request); !ok) {
                return ok;
            }
        }
        {
            VideoEncoderRequest request;
            request.codec = "hevc";
            request.input = outputFormat;
            request.inputDomain = domains::host;
            request.averageBitrate = 4'000'000;
            request.keyframeInterval = 2;
            request.frameRateNumerator = kTimescale;
            request.frameRateDenominator =
                static_cast<std::uint32_t>(kFrameDuration);
            // 软件编码器也接受：这一条不是性能验收。
            request.requireHardware = false;
            if (Status ok = session.value()->openEncoder(request); !ok) return ok;
        }

        auto resources = uploadOq101ClipResources(machine, host, root, "oq101",
                                                  kMaster, kSlave);
        if (!resources) return Status{std::move(resources).error()};
        if (Status ok = uploadOq101FrameResources(machine, host, mesh, {},
                                                 resources.value());
            !ok) {
            return ok;
        }
        auto bindings = recipe::Oq101Bindings::create(configuration,
                                                     resources.value(),
                                                     /*colorAdjust=*/false,
                                                     /*transcode=*/true,
                                                     /*globalRotation=*/true);
        if (!bindings) return Status{std::move(bindings).error()};
        recipe::Oq101FrameParameters frame;
        frame.masterRowBegin = static_cast<std::uint32_t>(mesh.masterRowBegin);
        frame.masterRowEnd = static_cast<std::uint32_t>(mesh.masterRowEnd);
        frame.slaveRowBegin = static_cast<std::uint32_t>(mesh.slaveRowBegin);
        frame.slaveRowEnd = static_cast<std::uint32_t>(mesh.slaveRowEnd);
        frame.stitchWidth = 0.2F;
        frame.meshContainsIntraFrameStabilization = true;
        frame.cpstSourceHeight = static_cast<std::int32_t>(kEyeSize);
        // 绕 z 轴 90°，行主序。**单位矩阵是合法但错的值**，所以这里给一个真的旋转。
        frame.globalRotation.values = {{0.0F, -1.0F, 0.0F,
                                       1.0F, 0.0F, 0.0F,
                                       0.0F, 0.0F, 1.0F}};
        if (Status ok = bindings.value()->setFrameParameters(frame); !ok) {
            return ok;
        }
        const auto attachments = bindings.value()->attachments();
        // 九个：六步 + 解包 + 全局旋转 + 打包。解码与编码由会话跑，不在这张表里。
        if (attachments.size() != 9U) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "转码那条要挂九个绑定，实际 " +
                                 std::to_string(attachments.size()));
        }
        for (const auto& attachment : attachments) {
            if (Status ok = session.value()->bindStage(attachment.stage,
                                                       attachment.binding);
                !ok) {
                return ok;
            }
        }

        if (pipeline) {
            if (auto status = session.value()->enableDecodePipeline(); !status) return status;
        }

        const std::filesystem::path outputPath =
            std::filesystem::temp_directory_path() /
            ("psk-transcode-" + std::to_string(::getpid()) +
             (swapEyes ? "-swapped" : "") + ".mp4");
        std::error_code ignored;
        std::filesystem::remove(outputPath, ignored);

        SampleSource source;
        fillSource(source, swapEyes);

        mp4::MuxerConfig muxerConfig;
        muxerConfig.outputPath = outputPath.string();
        muxerConfig.overwriteExisting = true;
        muxerConfig.width = kPanoWidth;
        muxerConfig.height = kPanoHeight;
        muxerConfig.timeBase = mp4::Rational{1, kTimescale};
        muxerConfig.frameRate =
            mp4::Rational{kTimescale, static_cast<std::int32_t>(kFrameDuration)};
        muxerConfig.pixelRange = osv::PixelRange::videoRange;
        muxerConfig.color = bt709Limited();
        auto muxer = mp4::HevcMuxer::create(muxerConfig);
        if (!muxer) return Status{std::move(muxer).error()};

        SessionPort port{*session.value()};
        MuxerSink sink{std::move(muxer).value()};
        ClipTransportOptions transportOptions;
        transportOptions.outputPath = outputPath.string();
        transportOptions.overwriteExisting = true;
        transportOptions.width = kPanoWidth;
        transportOptions.height = kPanoHeight;
        transportOptions.masterCamera = kMaster;
        transportOptions.slaveCamera = kSlave;
        auto report = transportClip(source, port, sink, {}, transportOptions);
        if (!report) {
            return makeError(domain::runtime, ErrorCode::internalError,
                             "搬运失败：" + report.error().describe());
        }
        if (report.value().videoPacketsIn !=
            slaveSamples.value().size() + masterSamples.value().size()) {
            return makeError(domain::runtime, ErrorCode::internalError,
                             "读进去的视频包数不对");
        }
        samplesOut = report.value().samplesOut;
        if (!std::filesystem::exists(outputPath)) {
            return makeError(domain::runtime, ErrorCode::ioError,
                             "MP4 没落地");
        }
        const auto size = std::filesystem::file_size(outputPath, ignored);
        bytes.resize(static_cast<std::size_t>(size));
        std::FILE* file = std::fopen(outputPath.c_str(), "rb");
        if (file == nullptr) {
            return makeError(domain::runtime, ErrorCode::ioError,
                             "读不回刚写的 MP4");
        }
        const std::size_t read = std::fread(bytes.data(), 1U, bytes.size(), file);
        std::fclose(file);
        bytes.resize(read);
        std::filesystem::remove(outputPath, ignored);
        return success();
    };

    // ---- 先直接问那个绑定：两只眼接到了哪一路 ----
    //
    // **这条必须是绝对的，不能只靠"对调之后字节不同"。** 在 P010 解包那一步里把
    // 两只眼互换，等价于在源头互换，于是两次运行仍然互不相同——相对比较对这类
    // 错误是盲的。所以这里直接调那个绑定，按 allocation 号认面。
    {
        auto resources = uploadOq101ClipResources(machine, host, root, "oq101",
                                                  kMaster, kSlave);
        check(resources.hasValue(), "为绑定检查装一份资源");
        if (resources &&
            uploadOq101FrameResources(machine, host, mesh, {}, resources.value())) {
            auto bindings = recipe::Oq101Bindings::create(
                configuration, resources.value(), /*colorAdjust=*/false,
                /*transcode=*/true, /*globalRotation=*/true);
            check(bindings.hasValue(), "建转码绑定");
            if (bindings) {
                // 拿两张遮罩当"两只眼"：这一条问的是**接线**，不是格式。
                std::vector<CameraObservation> observations;
                CameraObservation masterObservation;
                masterObservation.camera = kMaster;
                masterObservation.image = resources.value().masterMask;
                CameraObservation slaveObservation;
                slaveObservation.camera = kSlave;
                slaveObservation.image = resources.value().slaveMask;
                // 顺序故意反着放：绑定必须**按相机号取**，不按下标。
                observations.push_back(slaveObservation);
                observations.push_back(masterObservation);
                const FrameSet frames{FrameID{ClipID{11U}, Epoch{1}, 1},
                                      std::move(observations)};
                const StageOutputs empty;
                std::shared_ptr<StageBinding> unpack;
                for (const auto& attachment :
                     bindings.value()->attachments()) {
                    if (attachment.stage == recipe::kOq101P010DecodeStage) {
                        unpack = attachment.binding;
                    }
                }
                check(unpack != nullptr, "找到 P010 解包那一步的绑定");
                if (unpack != nullptr) {
                    auto inputs = unpack->bind(frames, empty);
                    check(inputs.hasValue(),
                          "解包绑定接得上" +
                              (inputs ? std::string()
                                      : "：" + inputs.error().message()));
                    if (inputs) {
                        check(inputs.value().images.size() == 2U,
                              "解包收两只眼");
                        if (inputs.value().images.size() == 2U) {
                            const auto first = inputs.value()
                                                   .images[0]
                                                   .lease()
                                                   .descriptor()
                                                   .allocation;
                            const auto masterId = resources.value()
                                                      .masterMask.lease()
                                                      .descriptor()
                                                      .allocation;
                            const auto slaveId = resources.value()
                                                     .slaveMask.lease()
                                                     .descriptor()
                                                     .allocation;
                            check(masterId != slaveId,
                                  "两张面的 allocation 号不同（这条断言不是空的）");
                            check(first == masterId,
                                  "解包的第一路是 master，不是 slave");
                            check(inputs.value()
                                          .images[1]
                                          .lease()
                                          .descriptor()
                                          .allocation == slaveId,
                                  "解包的第二路是 slave");
                        }
                    }
                }
            }
        }
    }

    std::size_t samplesOut = 0;
    std::vector<std::uint8_t> plain;
    const Status first = runOnce(/*swapEyes=*/false, samplesOut, plain);
    check(first.operator bool(),
          "搬完一趟" + (first ? std::string() : "：" + first.error().describe()));
    if (!first) return 1;
    // **每一帧都要出来。** 只断言"非零"会让"丢了最后几帧"过关——而那正是这条用例
    // 第一次跑出来的样子：四帧进去、两个样本出来，因为
    // `PanoramaSession::finish()` 为了完成排空自己把管道推到底，却把取出来的样本
    // 扔掉了；而解码器压根没被 drain，最后一帧从来没变成观测。丢帧不报错：文件
    // 是合法的，只是短了。
    check(samplesOut == static_cast<std::size_t>(kFrameCount),
          "四帧进、四个样本出，实际 " + std::to_string(samplesOut));
    check(plain.size() > 512U,
          "MP4 不是个空壳（" + std::to_string(plain.size()) + " 字节）");
    std::printf("  产物：%zu 字节，%zu 个样本\n", plain.size(), samplesOut);

    // 两眼对调：**两次的字节必须不同**。相同说明某一路根本没进链，或者两路在
    // 中间某处被接成了同一个来源——那两种错都不报错。
    std::size_t swappedSamples = 0;
    std::vector<std::uint8_t> swapped;
    const Status second = runOnce(/*swapEyes=*/true, swappedSamples, swapped);
    check(second.operator bool(),
          "对调那一趟也搬得完" +
              (second ? std::string() : "：" + second.error().describe()));
    if (second) {
        check(swappedSamples == static_cast<std::size_t>(kFrameCount),
              "对调那一趟也是四个样本");
        check(plain != swapped, "两眼对调之后 MP4 的字节不同");
    }

    std::size_t pipelineSamples = 0;
    std::vector<std::uint8_t> pipelined;
    const auto parallel = runOnce(false, pipelineSamples, pipelined, true);
    check(parallel.hasValue(), "有界流水线完成" +
          (parallel ? std::string{} : parallel.error().describe()));
    check(pipelineSamples == static_cast<std::size_t>(kFrameCount), "流水线排空保留所有帧");

    if (failures == 0) {
        std::printf("  HEVC 进、MP4 出，中间是新架构的九步计划\n");
    }
    return failures == 0 ? 0 : 1;
}
