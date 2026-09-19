// 新架构的产品入口：一条 OSV 片段进，一个 MP4 出。
//
// 与 `pano-stitch` 的区别不是命令行，是**走的是哪条链**：那一个走的是重构前的
// `oq101_main10_stitcher`（整条链在一个类里），这一个走 Machine → 计划 → 会话 →
// 配方绑定，也就是 P1–P5 建起来的那条。它存在的理由很具体：在它之前，新链**从未
// 在真素材上整条跑过**——`assembly.oq101_transcode` 用的是现编的码流，那只能证明
// 链路通，证明不了数值。
//
// ## 每帧的量从哪来
//
// 网格、四个行区间、全局旋转矩阵与七张逐列补偿表**都不由这里逐帧写**：
//
//   * 几何由绑定按它手里的 `FrameSet` 自己推进（`attachOq101Geometry`）；
//   * 七张表是 ai.compose 那一步补偿分析的第二个产物，按帧号交给柱面那一步
//     （`attachOq101Compensation`）。
//
// 原因见 `Oq101AttitudeSource` 的抬头：解码驱动的会话里"下一帧是哪一帧"不可知，
// 所以每帧的量只能由绑定去拉，不能由调用方在两次 submit 之间推。
//
// ## 它不做什么
//
// 不做 seek、不做多片段、不做进度回调。这些属于宿主，而这条命令的职责是**把新链
// 在真素材上跑完一遍**，好让它的输出能与重构前的导出逐字节对照。

#include <filesystem>
#include <future>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pano/assembly/clip_transport.hpp"
#include "pano/assembly/studio1211.hpp"
#include "pano/assembly/studio1211_bindings.hpp"
#include "pano/assembly/studio1211_geometry.hpp"
#include "pano/cameras/dji/video_metadata.hpp"
#include "pano/core/half.hpp"
#include "pano/core/timeline.hpp"
#include "pano/containers/osv/demuxer.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/assembly/high_precision.hpp"
#include "pano/assembly/traditional.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/resources.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace recipe = pano::recipes::studio1211;
namespace dji = pano::cameras::dji;
namespace osv = pano::containers::osv;

constexpr CameraID kMaster{1};
constexpr CameraID kSlave{2};

struct Options {
    std::string input;
    std::string output;
    std::string resourceRoot;
    std::string rknnModel;
    std::string coreMlModel;
    // 走 HighPrecision 那条链：中间四步换成 warp + blend（Core ML 的三个模型包）。
    // **它现在不做逐列颜色补偿**，见 `assembly/high_precision.hpp` 的抬头。
    bool highPrecision = false;
    // DJI 内部 AI_FLOW/PISFlowAi_Sep。默认为假：不加参数时对齐
    // Studio UI 的“普通拼接”，即传统 PISFlowAB。
    bool aiFlow = false;
    bool cpuOrdinaryImages = false;
    bool hostOrdinaryStages = false;
    bool cpuPreparation = false;
    bool cpuModelIO = false;
    bool serialModelPreparation = false;
    bool nativeMetalPost = false;
    bool fuseMetalPost = false;
    bool inferencePrefetch = false;
    bool gatherFlowResamples = false;
    bool flowComputeSpecified = false;
    platforms::apple::CoreMlComputeUnits flowUnits = platforms::apple::CoreMlComputeUnits::all;
    bool unbatchedMetal = false;
    bool colorAdjust = true;
    // 关掉 Cylinder 之后那一步全局旋转。**诊断用**：它是产品链的一部分，关掉
    // 之后成片没有增稳与朝向修正。
    bool globalRotation = true;
    // 只用 host：把整条链压到主机域上。**诊断用**——它是功能基线，用来把
    // "算错了"与"GPU 那一侧算得不一样"分开。
    bool hostOnly = false;
    bool serial = false;
    bool cpuCompensation = false;
    bool cpuCompensationStatistics = false;
    bool requireHardwareEncoder = true;
    bool overwrite = false;
    // 允许经由主机内存连接两个域。**默认允许**，理由见 run() 里那段。
    bool allowHostTransfer = true;
    std::uint32_t bitrate = 60'000'000U;
    platforms::apple::AppleEncoderPolicy appleEncoderPolicy;
    std::string encoderPolicyName = "default";
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;
    std::size_t seamWidth = 0;
    std::size_t fisheyeSize = 0;
    std::size_t framePairs = 0;
    // 把每一步收到的输入落成 PPM（只第 0 帧）。空串表示不落。
    std::string dumpDirectory;
    // 每多少帧报一次进度。0 表示不报。
    std::size_t progressEvery = 0;
};

// —— 诊断：把每一步收到的输入落成 PPM ——
//
// 新链第一次跑真素材时，"哪一步开始不对"只能靠看中间产物。执行器不交出中间面，
// 但**绑定看得见**：它每帧回答"这一步的输入是哪几张面"。所以这里把绑定包一层，
// 在它给出输入之后原样抄一份下来。
//
// 只认 8 位四通道与 RGBA16Float 两种；别的（P010、流场）跳过并说明。PPM 是故意
// 选的：不需要任何库，而这是诊断而不是产品输出。
class DumpingBinding : public pano::StageBinding {
public:
    DumpingBinding(std::shared_ptr<pano::StageBinding> inner, std::string label,
                   std::string directory,
                   std::shared_ptr<pano::ResourceAccess> access)
        : inner_(std::move(inner)),
          label_(std::move(label)),
          directory_(std::move(directory)),
          access_(std::move(access)) {}

    pano::Result<pano::StageInputs> bind(const pano::FrameSet& frames,
                                         const pano::StageOutputs& produced) override {
        auto inputs = inner_->bind(frames, produced);
        if (!inputs) return inputs;
        if (frames.id().sequence != 0U) return inputs;
        std::size_t index = 0;
        for (const pano::ImageSurface& image : inputs.value().images) {
            dump(image, index++);
        }
        return inputs;
    }

private:
    void dump(const pano::ImageSurface& image, std::size_t index) {
        if (!image.valid()) return;
        const pano::ImageDescriptor& descriptor = image.descriptor();
        // 只有主机域的面能直接映射读；别的域这里不搬（搬要上下文，而这是诊断）。
        if (image.domain() != pano::domains::host) return;
        const bool rgba16f = descriptor.sample == pano::SampleType::float16;
        const bool eightBit = descriptor.sample == pano::SampleType::unorm8;
        if (!rgba16f && !eightBit) return;
        auto view = access_->mapRead(image);
        if (!view) return;
        auto plane = view.value()->plane(0U);
        if (!plane) return;
        // 大图按整数步长抽样，落一张不超过 1200 宽的缩略图。
        const std::uint32_t step =
            descriptor.width > 1200U ? (descriptor.width + 1199U) / 1200U : 1U;
        const std::uint32_t outWidth = descriptor.width / step;
        const std::uint32_t outHeight = descriptor.height / step;
        const std::string path = directory_ + "/" + label_ + "-" +
            std::to_string(index) + "-" + std::to_string(descriptor.width) + "x" +
            std::to_string(descriptor.height) + ".ppm";
        std::FILE* file = std::fopen(path.c_str(), "wb");
        if (file == nullptr) return;
        std::fprintf(file, "P6\n%u %u\n255\n", outWidth, outHeight);
        const bool bgr = descriptor.channels == pano::ChannelOrder::bgra;
        std::vector<std::uint8_t> row(static_cast<std::size_t>(outWidth) * 3U);
        for (std::uint32_t y = 0; y < outHeight; ++y) {
            const std::uint8_t* source =
                plane.value().data + static_cast<std::size_t>(y) * step *
                                         plane.value().rowStride;
            for (std::uint32_t x = 0; x < outWidth; ++x) {
                for (unsigned channel = 0; channel < 3U; ++channel) {
                    const unsigned taken = bgr ? 2U - channel : channel;
                    std::uint8_t value = 0;
                    if (eightBit) {
                        value = source[(x * step) * 4U + taken];
                    } else {
                        std::uint16_t bits = 0;
                        std::memcpy(&bits,
                                    source + ((x * step) * 4U + taken) * 2U,
                                    sizeof(bits));
                        const float sample = pano::decodeBinary16(bits);
                        const float clamped = sample < 0.0F ? 0.0F
                            : sample > 1.0F                 ? 1.0F
                                                            : sample;
                        value = static_cast<std::uint8_t>(clamped * 255.0F + 0.5F);
                    }
                    row[x * 3U + channel] = value;
                }
            }
            std::fwrite(row.data(), 1U, row.size(), file);
        }
        std::fclose(file);
        std::printf("  dump %s\n", path.c_str());
    }

    std::shared_ptr<pano::StageBinding> inner_;
    std::string label_;
    std::string directory_;
    std::shared_ptr<pano::ResourceAccess> access_;
};

void usage() {
    std::printf("用法：pano-export <输入.osv> <输出.mp4> --resources <DIR> [选项]\n"
                "\n"
                "选项：\n"
                "  --resources DIR     已提取的算法资源根（遮罩、标定及可选模型）。必须给。\n"
                "  --rknn-model FILE    RK3588 上的 NPU 模型（.rknn）\n"
                "  --coreml-model DIR   macOS 上的 Core ML 模型包（.mlmodelc）\n"
                "  --ai-flow           显式使用内部 AI 光流链（PISFlowAi）\n"
                "  --high-precision     走高精度链（Core ML 的三个模型包，只在 Apple 上）\n"
                "  --no-color-adjust    不做逐列颜色补偿（默认做）\n"
                "  --no-global-rotation 不做 Cylinder 之后那一步全局旋转（诊断用）\n"
                "  --host-only          不用 GPU，整条链跑在主机域上（诊断用）\n"
                "  --allow-software     允许软件编码器（默认要求硬件）\n"
                "  --overwrite          覆盖已存在的输出\n"
                "  --deny-host-transfer 不允许经由主机内存连接两个域（见下）\n"
                "  --encoder-policy P    macOS: default / speed（均启用 RealTime；兼容 realtime / speed-realtime）\n"
                "  --bitrate BPS        平均码率，默认 60000000\n"
                "  --output WxH         输出全景尺寸，默认由元数据推\n"
                "  --fisheye-size N     普通 GLES：解码后把每眼缩到 NxN，再拼接（保留原始解码成本）\n"
                "  --seam-width N       AI 重叠带宽度（960/1920/3840/7680），0 = 沿用源\n"
                "  --unbatched-metal    逐阶段提交旋转与P010（性能对照）\n"
                "  --flow-resample-gather  实验性 NNFlow 大批量采样改写（存在数值差异）\n"
                "  --cpu-compensation-statistics  普通拼接仅统计扫描用 CPU（对照）\n"
                "  --inference-prefetch    跨帧预处理与 NN 推理流水线\n"
                "  --fuse-metal-post       合并 Metal 颜色校正与 Blend 提交（需原生后处理）\n"
                "  --native-metal-post     实验性 Metal Warp/Blend（存在数值差异）\n"
                "  --serial-model-preparation  等待 NNFlow 后再打包（性能对照）\n"
                "  --flow-compute <all|gpu|ane|cpu>  NNFlow 计算策略（默认 all；数值可能不同）\n"
                "  --cpu-model-io   使用主机模型张量转换（性能对照）\n"
                "  --host-ordinary-stages 普通AI阶段放在host（GPU图像处理对照）\n"
                "  --cpu-ordinary-images  使用主机普通 NN 图像处理（性能对照）\n"
                "  --cpu-preparation    使用主机高精度前处理（性能对照）\n"
                "  --cpu-compensation   使用主机颜色补偿（性能对照）\n"
                "  --serial             关闭有界解码流水线（性能对照）\n"
                "  --frames N           只导出前 N 帧（诊断用），0 = 整片\n"
                "  --dump-inputs DIR    把第 0 帧每一步的输入落成 PPM（诊断用）\n"
                "  --progress-every N   每 N 帧报一次进度（frame=i/n 到 stderr）\n");
}

bool parseSize(const std::string& text, std::size_t& width,
               std::size_t& height) {
    const auto cross = text.find('x');
    if (cross == std::string::npos) return false;
    width = std::strtoull(text.substr(0, cross).c_str(), nullptr, 10);
    height = std::strtoull(text.substr(cross + 1U).c_str(), nullptr, 10);
    return width != 0U && height != 0U;
}

Result<Options> parseOptions(int argc, char** argv) {
    Options options;
    std::vector<std::string> positional;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const auto next = [&]() -> std::string {
            if (index + 1 >= argc) return {};
            return argv[++index];
        };
        if (argument == "--resources") {
            options.resourceRoot = next();
        } else if (argument == "--rknn-model") {
            options.rknnModel = next();
        } else if (argument == "--coreml-model") {
            options.coreMlModel = next();
        } else if (argument == "--ai-flow") {
            options.aiFlow = true;
        } else if (argument == "--host-ordinary-stages") {
            options.hostOrdinaryStages = true;
        } else if (argument == "--cpu-ordinary-images") {
            options.cpuOrdinaryImages = true;
        } else if (argument == "--high-precision") {
            options.highPrecision = true;
        } else if (argument == "--no-color-adjust") {
            options.colorAdjust = false;
        } else if (argument == "--no-global-rotation") {
            options.globalRotation = false;
        } else if (argument == "--host-only") {
            options.hostOnly = true;
        } else if (argument == "--allow-software") {
            options.requireHardwareEncoder = false;
        } else if (argument == "--overwrite") {
            options.overwrite = true;
        } else if (argument == "--deny-host-transfer") {
            options.allowHostTransfer = false;
        } else if (argument == "--encoder-policy") {
            options.encoderPolicyName = next();
            options.appleEncoderPolicy = {};
            if (options.encoderPolicyName == "speed") options.appleEncoderPolicy.prioritizeSpeedOverQuality = true;
            else if (options.encoderPolicyName == "realtime") options.appleEncoderPolicy.realTime = true;
            else if (options.encoderPolicyName == "speed-realtime")
                options.appleEncoderPolicy.realTime = options.appleEncoderPolicy.prioritizeSpeedOverQuality = true;
            else if (options.encoderPolicyName != "default")
                return makeError(domain::runtime, ErrorCode::invalidArgument, "Unknown encoder policy");
        } else if (argument == "--bitrate") {
            options.bitrate = static_cast<std::uint32_t>(
                std::strtoul(next().c_str(), nullptr, 10));
        } else if (argument == "--output") {
            if (!parseSize(next(), options.outputWidth, options.outputHeight)) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "--output 要写成 WxH");
            }
        } else if (argument == "--fisheye-size") {
            const auto value = next();
            char* end = nullptr;
            const auto size = std::strtoul(value.c_str(), &end, 10);
            if (value.empty() || end != value.c_str() + value.size() || size < 256 || size > 8192)
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "--fisheye-size requires an integer from 256 to 8192");
            options.fisheyeSize = size;
        } else if (argument == "--dump-inputs") {
            options.dumpDirectory = next();
        } else if (argument == "--unbatched-metal") {
            options.unbatchedMetal = true;
        } else if (argument == "--flow-resample-gather") {
            options.gatherFlowResamples = true;
        } else if (argument == "--fuse-metal-post") {
            options.fuseMetalPost = true;
        } else if (argument == "--inference-prefetch") {
            options.inferencePrefetch = true;
        } else if (argument == "--native-metal-post") {
            options.nativeMetalPost = true;
        } else if (argument == "--serial-model-preparation") {
            options.serialModelPreparation = true;
        } else if (argument == "--flow-compute") {
            const auto mode = next();
            options.flowComputeSpecified = true;
            using Units = platforms::apple::CoreMlComputeUnits;
            if (mode == "all") options.flowUnits = Units::all;
            else if (mode == "gpu") options.flowUnits = Units::cpuAndGpu;
            else if (mode == "ane") options.flowUnits = Units::cpuAndNeuralEngine;
            else if (mode == "cpu") options.flowUnits = Units::cpuOnly;
            else return makeError(domain::runtime, ErrorCode::invalidArgument,
                                  "--flow-compute 只接受 all、gpu、ane 或 cpu");
        } else if (argument == "--cpu-model-io") {
            options.cpuModelIO = true;
        } else if (argument == "--cpu-preparation") {
            options.cpuPreparation = true;
        } else if (argument == "--cpu-compensation-statistics") {
            options.cpuCompensationStatistics = true;
        } else if (argument == "--cpu-compensation") {
            options.cpuCompensation = true;
        } else if (argument == "--serial") {
            options.serial = true;
        } else if (argument == "--frames") {
            options.framePairs = std::strtoull(next().c_str(), nullptr, 10);
        } else if (argument == "--seam-width") {
            options.seamWidth = std::strtoull(next().c_str(), nullptr, 10);
        } else if (argument == "--progress-every") {
            options.progressEvery = std::strtoull(next().c_str(), nullptr, 10);
        } else if (argument == "-h" || argument == "--help") {
            usage();
            std::exit(0);
        } else if (!argument.empty() && argument[0] == '-') {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "认不出的选项：" + argument);
        } else {
            positional.push_back(argument);
        }
    }
    if ((options.nativeMetalPost || options.gatherFlowResamples) && !options.highPrecision)
        return makeError(domain::kit,ErrorCode::invalidArgument,"Experimental inference options require --high-precision");
    if (options.fuseMetalPost && (!options.highPrecision || !options.nativeMetalPost ||
            !options.colorAdjust || options.cpuCompensation || options.hostOnly))
        return makeError(domain::kit, ErrorCode::invalidArgument,
                         "--fuse-metal-post requires --high-precision --native-metal-post and GPU color compensation");
    if (options.inferencePrefetch && options.serial)
        return makeError(domain::kit,ErrorCode::invalidArgument,"--inference-prefetch requires the decode pipeline");
    if (options.flowComputeSpecified && !options.highPrecision) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "--flow-compute 需要 --high-precision");
    }
    if (options.aiFlow && options.highPrecision) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "--ai-flow 与 --high-precision 不能同时给");
    }
    if ((!options.rknnModel.empty() || !options.coreMlModel.empty()) &&
        !options.aiFlow) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "普通 PISFlowAB 不使用模型；模型参数需要显式给 --ai-flow");
    }
    if (options.seamWidth != 0U && !options.aiFlow) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "--seam-width 是 AI 重叠带性能选项，需要 --ai-flow");
    }
    if ((options.hostOrdinaryStages || options.cpuOrdinaryImages) &&
        !options.aiFlow) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "普通 AI 阶段的对照选项需要 --ai-flow");
    }
    if (options.inferencePrefetch &&
        !options.aiFlow && !options.highPrecision) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "--inference-prefetch 只适用于含模型的拼接链");
    }
    if (positional.size() != 2U) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "要给输入与输出两个路径");
    }
    if (options.resourceRoot.empty()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "--resources 必须给：算法资源根没有默认搜索路径");
    }
    options.input = positional[0];
    options.output = positional[1];
    return options;
}

// 元数据里的事实，摆成配方要的形状。
recipe::Oq101MetadataFacts factsOf(const dji::VideoMetadata& metadata) {
    recipe::Oq101MetadataFacts facts;
    facts.productSchema = metadata.productSchema;
    facts.productName = metadata.clip.productName;
    facts.sensorWidth = metadata.clip.sensorWidth.value_or(0U);
    facts.sensorHeight = metadata.clip.sensorHeight.value_or(0U);
    facts.hasCalibration = metadata.calibration.has_value();
    facts.hasImuFrames = !metadata.imuFrames.empty();
    // 采样要的三个时序字段。缺一不可，具体缺哪个由 `makeOq101GeometrySources`
    // 报告——这里只回答"齐没齐"。
    facts.hasEisTiming = metadata.clip.imuSamplingRate.has_value() &&
        metadata.clip.lroValue.has_value() && metadata.eisItdValue.has_value();
    return facts;
}

// 半平面的输出描述。`bits` 是**有效位**（10 或 8），不是容器位宽——
// 见 `ImageDescriptor::bitsPerSample`。
ImageDescriptor semiPlanar(std::size_t width, std::size_t height,
                           std::uint32_t bits, const ColorSpec& color) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = bits == 10U ? SampleType::unorm16 : SampleType::unorm8;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = bits;
    descriptor.validRegion =
        Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color = color;
    return descriptor;
}

// 鱼眼相机的描述。OQ101 的几何用的是元数据里的 DJI 标定，不是这里的 intrinsics
// ——这一份只供 `CameraRig` 校验与诊断，所以写的是真实尺寸与朝向，不编造焦距。
CameraDescriptor makeCamera(CameraID id, std::size_t side,
                            const dji::FactoryLensCalibration& lens,
                            double yawDegrees) {
    CameraDescriptor camera;
    camera.id = id;
    camera.width = static_cast<std::uint32_t>(side);
    camera.height = static_cast<std::uint32_t>(side);
    camera.intrinsics.model = LensModel::fisheyeEquidistant;
    camera.intrinsics.focalLengthX = lens.fx;
    camera.intrinsics.focalLengthY = lens.fy;
    camera.intrinsics.principalPointX = lens.cx;
    camera.intrinsics.principalPointY = lens.cy;
    camera.cameraToRig = Transform<CameraOpticalFrame, RigFrame>{
        Quaternion::fromAxisAngle(Vector3{0, 1, 0},
                                  Radians::fromDegrees(yawDegrees))};
    return camera;
}

// 计划里某一步落在哪台设备上。上传口要的是**那一台**——七张表与网格必须送进
// 跑那一步的域，猜一台会让它们进错域而不报错。
Result<BackendDeviceID> deviceOfStage(const ExecutionPlan& plan, StageID stage) {
    for (const PlannedStage& planned : plan.stages()) {
        if (planned.stage == stage) return planned.device;
    }
    return makeError(domain::runtime, ErrorCode::invalidArgument,
                     "计划里没有这一步")
        .with("stage", std::to_string(stage.value()));
}

Status run(const Options& options) {
    TimelineScope startup{"export.startup"};
    // Metadata parsing uses independent file handles; keep GPU discovery on
    // the calling thread for backends with thread-affine contexts.
    auto metadataFuture = std::async(std::launch::async, [&options] {
        TimelineScope metadataPhase{"export.metadata"};
        return dji::readVideoMetadata(options.input);
    });
    // ---- 二、这台机器 ----
    //
    // **探测排在几何之前**：几何要声明计算后端（重叠带的降分辨率是 GLES 那条链的
    // 产品限制），而"这台机器上是哪个后端"只有探测回答得了。探测本身不依赖几何。
    MachineOptions machineOptions;
    machineOptions.enableGpu = !options.hostOnly;
    machineOptions.appleEncoderPolicy = options.appleEncoderPolicy;
    std::printf("编码策略：%s\n", options.encoderPolicyName.c_str());
    TimelineScope probePhase{"export.probe"};
    TimelineScope machineLifetime{"export.machine_lifetime"};
    auto probed = Machine::probe(machineOptions);
    if (!probed) return Status{std::move(probed).error()};
    Machine& machine = *probed.value();
    probePhase.finish();
    TimelineScope sourcePhase{"export.source_wait"};
    auto metadata = metadataFuture.get();
    if (!metadata) return Status{std::move(metadata).error()};
    TimelineScope demuxPhase{"export.demux"};
    auto demuxer = osv::Demuxer::open(options.input);
    if (!demuxer) return Status{std::move(demuxer).error()};
    demuxPhase.finish();
    const osv::DemuxInfo& info = demuxer.value()->info();
    // **两路码流与几何角色的对应关系由 schema 定**，见
    // `studio1211EyeRolesSwapped`：oq102 上容器的 camera00 在几何上是 slave。
    // 弄反不会报错，只会让一个半球上下颠倒——真素材上第一次跑就是这个样子。
    const bool swapEyes = studio1211EyeRolesSwapped(metadata.value().productSchema);
    const osv::CameraStreamInfo& slaveStream =
        info.cameraStreams[swapEyes ? 1U : 0U];
    const osv::CameraStreamInfo& masterStream =
        info.cameraStreams[swapEyes ? 0U : 1U];

    sourcePhase.finish();
    TimelineScope configurationPhase{"export.configuration"};

    // ---- 三、几何 ----
    recipe::Oq101Requirements requested;
    requested.inputWidth = masterStream.width;
    requested.inputHeight = masterStream.height;
    requested.outputWidth = options.outputWidth;
    requested.outputHeight = options.outputHeight;
    requested.resourceRoot = options.resourceRoot;
    requested.rknnModel = options.rknnModel;
    requested.stitchMode = options.highPrecision
        ? recipe::Oq101StitchMode::highPrecision
        : options.aiFlow ? recipe::Oq101StitchMode::aiFlow
                         : recipe::Oq101StitchMode::traditionalFlow;
    requested.seamWidth = options.seamWidth;
    requested.fisheyeSize = options.fisheyeSize;
    // **重叠带的降分辨率是 GLES 那条链的产品限制**（`oq101Limits`：只在普通 GLES
    // 链上开放、只接受四个取值）。这里把后端声明成这台机器上的那个，否则给了
    // `--seam-width` 会被那条限制拒掉——而拒绝的理由听起来像"这个值不合法"，
    // 其实是"你声明的后端不是 GLES"。
    //
    // 旧实现的 Linux CLI 默认就是 `--seam-width 960`，所以**要与它对拍就得能表达
    // 同一个值**：两侧的 AI 重叠在不同分辨率上跑出来的成片差的是整幅的低频
    // （补偿的增益按另一个网格解出来），而那与任何一步的实现都无关。
    if (const Machine::GpuHandles* handles = machine.gpu();
        handles != nullptr && handles->usingGles) {
        requested.computeBackend = recipe::Oq101ComputeBackend::openglEs;
    } else if (options.hostOnly) {
        requested.computeBackend = recipe::Oq101ComputeBackend::cpu;
    }
    if (!options.rknnModel.empty()) {
        requested.inferenceBackend = recipe::Oq101InferenceBackend::rknnFp16;
    }
    auto resolved = resolveOq101Configuration(requested, factsOf(metadata.value()));
    if (!resolved) return Status{std::move(resolved).error()};
    const recipe::Oq101Configuration configuration =
        resolved.value().configuration;

    // ---- 四、provider ----
    configurationPhase.finish();
    TimelineScope providersPhase{"export.providers"};
    Studio1211Assets assets;
    assets.resourceRoot = options.resourceRoot;
    assets.fisheyeSize = static_cast<std::uint32_t>(options.fisheyeSize);
    if (options.fisheyeSize) {
        if (masterStream.width != slaveStream.width || masterStream.height != slaveStream.height ||
            !machine.gpu() || !machine.gpu()->usingGles)
            return makeError(domain::runtime, ErrorCode::unsupported,
                             "Fish-eye resize needs matching eyes and GLES");
        std::printf("GPU fish-eye resize: each %ux%u -> %zux%zu; original decode retained; seam=%zux%zu\n",
                    masterStream.width, masterStream.height, options.fisheyeSize, options.fisheyeSize,
                    configuration.seamWidth, configuration.seamHeight);
    }
    assets.gpuCompensation = !options.cpuCompensation;
    assets.gpuCompensationStatistics = !options.cpuCompensationStatistics;
    assets.enableAiFlow = options.aiFlow;
    assets.gpuOrdinaryImages = options.aiFlow && !options.cpuOrdinaryImages;
    assets.batchMetalCommands = !options.unbatchedMetal;
    assets.residentOrdinaryImages = options.aiFlow && options.colorAdjust && !options.cpuCompensation && !options.hostOnly && !options.hostOrdinaryStages;
    assets.rknnModel = options.rknnModel;
    assets.coreMlModelDirectory = options.coreMlModel;
    if (!assets.coreMlModelDirectory.empty()) {
        std::error_code error;
        auto path = std::filesystem::canonical(assets.coreMlModelDirectory, error);
        if (error) return Status{makeError(domain::contracts, ErrorCode::ioError,
            "无法解析 Core ML 模型目录").with("reason", error.message())};
        assets.coreMlModelDirectory = path.string();
    }
#if defined(__APPLE__)
    if (options.aiFlow && assets.coreMlModelDirectory.empty() &&
        !options.hostOnly && options.rknnModel.empty()) {
        auto model = recipe::resolveStudio1211OrdinaryModel(options.resourceRoot);
        if (!model) return Status{std::move(model).error()};
        assets.coreMlModelDirectory = std::move(model).value();
    }
#endif
    if (Status ok = registerStudio1211(machine, assets); !ok) return ok;
    if (!options.aiFlow && !options.highPrecision) {
        if (Status ok = registerTraditional(machine); !ok) return ok;
    }
    providersPhase.finish();
    if (options.highPrecision) {
        // 模型根由资源布局给出，不在这里拼字符串：那份布局是被锁定的版本事实
        // （`resolveStudio1211Resources`），拼一遍就是第二份说法。
        auto paths = recipe::resolveStudio1211Resources(options.resourceRoot);
        if (!paths) return Status{std::move(paths).error()};
        HighPrecisionAssets highPrecision;
        highPrecision.modelRoot = paths.value().highPrecisionModelRoot;
        // 带的几何就是重叠带的几何。**由已解析的配置给**，不再推一遍：
        // `resolveOq101Configuration` 已经把 highPrecision 的三种全景宽度校验过。
        highPrecision.bandWidth = configuration.seamWidth;
        highPrecision.bandHeight = configuration.seamHeight;
        highPrecision.metalPreparation = !options.cpuPreparation;
        highPrecision.metalTensorIO = !options.cpuModelIO;
        highPrecision.overlapModelPreparation = !options.serialModelPreparation;
        highPrecision.nativeMetalPost = options.nativeMetalPost;
        highPrecision.gatherFlowResamples = options.gatherFlowResamples;
        highPrecision.flowUnits = options.flowUnits;
        const char* flowPolicy[] = {"cpu", "gpu", "all", "ane"};
        std::printf("  NNFlow compute=%s\n", flowPolicy[static_cast<unsigned>(options.flowUnits)]);
        if (Status ok = registerHighPrecision(machine, highPrecision); !ok) {
            return ok;
        }
    }
    // **这台机器上装起来了什么，导出前就说清楚。**
    //
    // `Machine::report()` 的抬头写着它"是这一层的主要产出，不是调试辅助"——而在
    // 此之前没有谁打印它。后果不是少了点信息：`--coreml-model` 给了而 Core ML
    // 没装起来（模型目录不对、或者那份包读不动）时，计划会**静静**落到 host 那份
    // 可移植模型上，成片照样出来，只是接缝一带的内容不是产品那份。我为此把
    // "推理后端换成 Core ML 毫无变化"写进过 ROADMAP——那条结论根本没测到。
    for (const BackendReport& backend : machine.report()) {
        std::printf("  后端 %-22s %s%s%s\n", backend.id.c_str(),
                    backend.available ? "有" : "无",
                    backend.detail.empty() ? "" : "：",
                    backend.detail.c_str());
    }

    // ---- 四、计划 ----
    recipe::Oq101GraphOptions graphOptions;
    // 解码与编码都在会话里：这是产品那条形态，`transportClip` 要的也是它。
    graphOptions.transcode = true;
    graphOptions.colorAdjust = options.colorAdjust;
    graphOptions.globalRotation = options.globalRotation;
    // **出口格式问编码器，不按平台猜。**
    //
    // Apple 的编码器收 P010、出 Main10；RK3588 的硬件编码器只出 8 bit（配了
    // Main10 也没用，MPP 交回来仍是 profileIdc 1），所以那条路要先转 NV12——旧实现
    // 的 Linux CLI 正是这么做的。这里拿两份请求去问注册表里的工厂：**谁接就用谁**，
    // 都不接时如实失败，而不是编一条编不出来的计划。
    //
    // 问的是"工厂接不接"，不是"这是什么平台"：同一台机器上换一个编码器 provider
    // 就会换答案，而平台名不会。
    {
        const auto accepted = [&](const ImageDescriptor& input) {
            VideoEncoderRequest probe;
            probe.codec = "hevc";
            probe.input = input;
            probe.inputDomain = domains::host;
            probe.averageBitrate = options.bitrate;
            probe.frameRateNumerator = 30;
            probe.frameRateDenominator = 1;
            probe.requireHardware = options.requireHardwareEncoder;
            for (const ProviderRegistration& registration :
                 machine.registry().candidates(capabilities::videoEncoding)) {
                auto factory = std::static_pointer_cast<VideoEncoderFactory>(
                    registration.instance);
                if (factory != nullptr && factory->supports(probe)) return true;
            }
            return false;
        };
        ImageDescriptor p010 = semiPlanar(configuration.outputWidth,
                                          configuration.outputHeight, 10U,
                                          slaveStream.color);
        ImageDescriptor nv12 = semiPlanar(configuration.outputWidth,
                                          configuration.outputHeight, 8U,
                                          slaveStream.color);
        if (accepted(p010)) {
            graphOptions.encodeInput = recipe::Oq101EncodeInput::p010;
        } else if (accepted(nv12)) {
            graphOptions.encodeInput = recipe::Oq101EncodeInput::nv12;
            std::printf("编码器不接 P010，出口改成 NV12（8 bit）\n");
        } else {
            return makeError(domain::runtime, ErrorCode::unsupported,
                             "没有编码器接受 P010 或 NV12 的输入");
        }
    }
    // ---- 入口形态也问 provider，不按平台猜 ----
    //
    // **两条入口的数值不同，不是一条的降级。** 零拷贝那条把解码器的 DMA-BUF 直接
    // 绑成外部纹理采样，YUV→RGB 由**驱动**做；host 那条走我们精确复刻的 BT.709
    // limited。旧实现在板子上走的正是前者，而我们复刻不了驱动那一条——所以想与它
    // 对上就必须走同一条。它顺带省掉每帧一次 8K P010 的搬运（60 MiB）。
    //
    // 三个条件都要成立：有收养表（GLES 那一侧才收得下外来 fd）、有解码器工厂接
    // DMA-BUF 域、而且 GPU 真的在跑 GLES。少任何一条就退回 host 那条——那是功能
    // 基线，任何机器上都能跑。
    ResourceDomainID decodeDomain = domains::host;
    if (machine.dmaBufSource() != nullptr && machine.gpu() &&
        !machine.gpu()->usingMetal) {
        VideoDecoderRequest probe;
        probe.codec = "hevc";
        probe.configuration = slaveStream.hvcc;
        probe.outputDomain = interop::dmabuf::kDmaBufDomain;
        for (const ProviderRegistration& registration :
             machine.registry().candidates(capabilities::videoDecoding)) {
            auto factory = std::static_pointer_cast<VideoDecoderFactory>(
                registration.instance);
            if (factory != nullptr && factory->supports(probe)) {
                decodeDomain = interop::dmabuf::kDmaBufDomain;
                break;
            }
        }
    }
    if (decodeDomain == domains::host) {
        VideoDecoderRequest probe;
        probe.codec = "hevc";
        probe.configuration = slaveStream.hvcc;
        probe.outputDomain = ResourceDomainID{"metal"};
        for (const auto& registration : machine.registry().candidates(capabilities::videoDecoding)) {
            auto factory = std::static_pointer_cast<VideoDecoderFactory>(registration.instance);
            if (factory && factory->supports(probe)) { decodeDomain = probe.outputDomain; break; }
        }
    }
    graphOptions.decodeDomain = decodeDomain;
    if (decodeDomain == interop::dmabuf::kDmaBufDomain) {
        graphOptions.decodeOutput = recipe::Oq101DecodeOutput::nativeDmaBuf;
        graphOptions.decodeDomain = decodeDomain;
        std::printf("解码走零拷贝：DMA-BUF 直接喂 PanoRect（没有 host P010 那一步）\n");
    }

    const bool traditionalFlow = !options.aiFlow && !options.highPrecision;
    auto graph = options.highPrecision
        ? buildHighPrecisionChainGraph(configuration, graphOptions, options.fuseMetalPost)
        : traditionalFlow
            ? buildTraditionalChainGraph(configuration, graphOptions)
            : recipe::buildOq101StageGraph(configuration, graphOptions);
    if (!graph) return Status{std::move(graph).error()};

    if (Status ok = enableStudio1211RgaOutput(machine, graph.value()); !ok) return ok;

    const dji::PanoramaCalibration& calibration = *metadata.value().calibration;
    auto rig = CameraRig::make(
        {makeCamera(kMaster, configuration.inputWidth, calibration.master, 0.0),
         makeCamera(kSlave, configuration.inputWidth, calibration.slave, 180.0)},
        Transform<ImuFrame, RigFrame>::identity());
    if (!rig) return Status{std::move(rig).error()};
    CaptureDescriptor capture;
    capture.clip = ClipID{1U};
    capture.productSchema = metadata.value().productSchema;
    capture.timescale = static_cast<std::uint32_t>(masterStream.timeBase.denominator);
    capture.frameCount = metadata.value().imuFrames.size();
    capture.hasCalibration = true;
    const Asset asset{capture, std::move(rig).value()};

    Composition composition;
    composition.recipe = RecipeID{"studio1211", 1};
    composition.output.projection = Projection::equirectangular;
    composition.output.width = static_cast<std::uint32_t>(configuration.outputWidth);
    composition.output.height =
        static_cast<std::uint32_t>(configuration.outputHeight);
    // 输出格式是**编码之前那张半平面**：计划的最后一步是编码，它吃它。
    // P010 还是 NV12 由上面那次探问定。颜色学沿用源的第一路——这条链不做色彩转换。
    const ImageDescriptor outputFormat = semiPlanar(
        composition.output.width, composition.output.height,
        graphOptions.encodeInput == recipe::Oq101EncodeInput::p010 ? 10U : 8U,
        slaveStream.color);
    composition.output.format = outputFormat;
    // **经由主机内存的连接默认允许，而它有代价。**
    //
    // 现在还没有 GPU 上的 P010 转换（两个 GPU 池都不分配半平面面），所以转码那条
    // 图的第一步落在 host 上，而 PanoRect 落在 GLES 上——两者之间只有"经主机"
    // 这一条路。禁掉它的后果不是慢一点，是**计划根本编不出来**：板子上实测报的
    // 就是"相邻 stage 之间没有合法的资源连接 [sourceDomain=host]
    // [targetDomain=gles]"。
    //
    // 所以这里默认允许，并把每一条这样的连接**逐条打出来**——代价要看得见，
    // 而不是藏在一个默认值里。`--deny-host-transfer` 留着，用来确认"哪一步还缺
    // 设备侧实现"。
    composition.execution.allowHostTransfer = options.allowHostTransfer;
    // **给了 `--rknn-model` 就是要用它。**
    //
    // NPU 的推理 provider 登记在**主机设备**上（它的输出落在主机域），所以计划
    // 编译不会把它当成"加速"而优先挑它——两个候选打平时先注册的那个赢，而先注册
    // 的是 host 那份可移植模型。于是"给了 .rknn 却跑了 CPU"是静默的。
    // 显式禁用 host 那一份，让计划只剩 NPU 那条；它编不出来时如实失败。
    // **给了 `--coreml-model` 同理。** 两个候选都登记在主机设备上，打平时按名字
    // 排序——"studio1211.coreml.model" 排在 "studio1211.host.model" 前面，所以这
    // 一条在 Core ML 真的装起来时是多余的；它防的是**没装起来**那一半：那时禁用
    // host 那份会让计划编不出来并如实说原因，而不是静静换一份模型。
    if (options.aiFlow &&
        (!options.rknnModel.empty() || !assets.coreMlModelDirectory.empty())) {
        composition.execution.disabledProviders.push_back(
            kStudio1211HostModel);
    }

    Context context = machine.makeContext();
    TimelineScope preparePhase{"export.prepare_plan"};
    auto prepared = context.prepare(asset, composition, graph.value());
    if (!prepared) return Status{std::move(prepared).error()};
    // 计划落在哪儿、哪几条边经过主机：**导出前就说清楚**。
    std::printf("计划：\n");
    for (const PlannedStage& planned : prepared.value().plan().stages()) {
        std::printf("  %-28s %-34s device=%u domain=%s%s\n",
                    planned.name.c_str(), planned.provider.c_str(),
                    static_cast<unsigned>(planned.device.value()),
                    std::string{planned.domain.name()}.c_str(),
                    planned.accelerated ? "" : "（软件替代）");
    }
    std::uint64_t hostBytes = 0;
    for (const PlannedTransfer& transfer : prepared.value().plan().transfers()) {
        if (transfer.kind != InteropKind::hostTransfer) continue;
        hostBytes += transfer.bytes;
        std::printf("  经主机的连接：stage %u → %u，每帧 %llu 字节\n",
                    transfer.from.value(), transfer.to.value(),
                    static_cast<unsigned long long>(transfer.bytes));
    }
    if (hostBytes != 0U) {
        std::printf("  经主机搬运合计：每帧 %llu 字节\n",
                    static_cast<unsigned long long>(hostBytes));
    }

    preparePhase.finish();
    TimelineScope sessionPhase{"export.session"};
    TimelineScope sessionLifetime{"export.session_lifetime"};
    auto session = prepared.value().makeFrameSession();
    if (!session) return Status{std::move(session).error()};
    if (!session.value()->decodesInput() || !session.value()->encodesOutput()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "会话的形态不是从解码开始、到编码结束");
    }

    sessionPhase.finish();
    TimelineScope codecsPhase{"export.codecs"};
    // ---- 五、解码器与编码器 ----
    for (const auto& eye : {std::make_pair(kMaster, &masterStream),
                            std::make_pair(kSlave, &slaveStream)}) {
        VideoDecoderRequest request;
        request.codec = "hevc";
        request.configuration = eye.second->hvcc;
        // 与图里声明的那个是**同一个值**：会话在第一帧会比一次（见
        // `PanoramaSession::submit(CameraObservation)`）。
        request.outputDomain = decodeDomain;
        if (Status ok = session.value()->openDecoder(eye.first, request); !ok) {
            return ok;
        }
    }
    {
        VideoEncoderRequest request;
        request.codec = "hevc";
        request.input = outputFormat;
        for (const auto& stage : prepared.value().plan().stages()) {
            if (stage.capability == capabilities::videoEncoding) request.inputDomain = stage.domain;
        }
        request.averageBitrate = options.bitrate;
        request.frameRateNumerator =
            static_cast<std::uint32_t>(masterStream.averageFrameRate.numerator);
        request.frameRateDenominator = static_cast<std::uint32_t>(
            masterStream.averageFrameRate.denominator);
        request.requireHardware = options.requireHardwareEncoder;
        if (Status ok = session.value()->openEncoder(request); !ok) return ok;
    }

    // ---- 六、绑定资源 ----
    //
    // 三样都按**那一步落在的设备**取上传口：遮罩与网格给 PanoRect，七张表给
    // Cylinder。同一台机器上它们通常是同一台设备，但那是计划的结论，不是前提。
    codecsPhase.finish();
    TimelineScope bindingsPhase{"export.bindings"};
    auto panoRectDevice =
        deviceOfStage(prepared.value().plan(), recipe::kOq101PanoRectStage);
    if (!panoRectDevice) return Status{std::move(panoRectDevice).error()};
    auto cylinderDevice =
        deviceOfStage(prepared.value().plan(), recipe::kOq101CylinderStage);
    if (!cylinderDevice) return Status{std::move(cylinderDevice).error()};

    auto resources = uploadOq101ClipResources(
        machine, panoRectDevice.value(), options.resourceRoot,
        metadata.value().productSchema, kMaster, kSlave);
    if (!resources) return Status{std::move(resources).error()};
    if (Status ok = attachOq101Geometry(machine, panoRectDevice.value(),
                                       metadata.value(), configuration,
                                       resources.value());
        !ok) {
        return ok;
    }
    if (options.colorAdjust && !traditionalFlow) {
        // 七张表由哪一步交出来跟着链走：ordinary 是 `ai_compose` 里那一次分析，
        // 高精度是 warp 与 blend 之间那一步。**两条链共用同一个交接口**，接错的
        // 后果是柱面每帧都取不到表——那一条会如实报出来。
        const Status attached = options.highPrecision
            ? attachHighPrecisionCompensation(machine, cylinderDevice.value(),
                                              *session.value(),
                                              resources.value(), options.fuseMetalPost)
            : attachOq101Compensation(machine, cylinderDevice.value(),
                                      *session.value(), resources.value());
        if (!attached) return attached;
    }

    auto bindings = recipe::Oq101Bindings::create(
        configuration, resources.value(), options.colorAdjust && !traditionalFlow,
        /*transcode=*/true, options.globalRotation, graphOptions.encodeInput,
        graphOptions.decodeOutput,
        // 重叠带由哪一步产出。高精度链里是 blend；给错了 Cylinder 会去找一个
        // 不存在的上游输出，而那句话指得出原因。
        options.highPrecision ? kHighPrecisionBlendStage
                              : traditionalFlow ? kTraditionalFlowStage
                                                : recipe::kOq101AiComposeStage);
    if (!bindings) return Status{std::move(bindings).error()};
    recipe::Oq101FrameParameters frame;
    // 四个行区间来自本帧的网格（几何驱动已接上），这里写一份合法的占位——
    // `valid()` 要求非空有序。
    frame.masterRowBegin = 0;
    frame.masterRowEnd = 1;
    frame.slaveRowBegin = 0;
    frame.slaveRowEnd = 1;
    // Cylinder 要的是 seam 占全景高度的比例。AI/high-precision 恰好
    // 是 0.2，传统 PISFlowAB 是 2*0.038=0.076；写死 0.2 会让普通
    // seam 被 Cylinder 按 AI 高度回填。
    frame.stitchWidth = static_cast<float>(configuration.seamHeight) /
        static_cast<float>(configuration.seamWidth / 2U);
    frame.meshContainsIntraFrameStabilization = true;
    // CPST 的源图高度是**两眼原图**的高度（`ext_alpha_ratio` 相对它算）。
    frame.cpstSourceHeight = static_cast<std::int32_t>(configuration.inputHeight);
    if (Status ok = bindings.value()->setFrameParameters(frame); !ok) return ok;
    for (const auto& attachment : bindings.value()->attachments()) {
        std::shared_ptr<StageBinding> binding = attachment.binding;
        if (!options.dumpDirectory.empty()) {
            // 名字用计划里那一步的名字：dump 出来的文件要能对上计划。
            std::string label = "stage" + std::to_string(attachment.stage.value());
            for (const PlannedStage& planned : prepared.value().plan().stages()) {
                if (planned.stage != attachment.stage) continue;
                label += "-" + planned.provider;
                break;
            }
            binding = std::make_shared<DumpingBinding>(
                std::move(binding), std::move(label), options.dumpDirectory,
                machine.hostAccess());
        }
        if (Status ok = session.value()->bindStage(attachment.stage,
                                                  std::move(binding));
            !ok) {
            return ok;
        }
    }

    if (traditionalFlow) {
        for (const TraditionalAttachment& attachment :
             traditionalAttachments(options.colorAdjust)) {
            if (Status ok = session.value()->bindStage(attachment.stage,
                                                       attachment.binding);
                !ok) {
                return ok;
            }
        }
    }

    if (options.highPrecision) {
        // 补偿的交接口从**会话自己的**注册表取，与上面那一步是同一个对象。
        // 不做补偿时是空指针，那时补偿那一步既不在图里、绑定也不挂。
        auto exchange = options.colorAdjust
            ? highPrecisionCompensationExchange(*session.value())
            : nullptr;
        if (options.colorAdjust && exchange == nullptr) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "会话里没有补偿那一步的交接口");
        }
        for (const HighPrecisionAttachment& attachment :
             highPrecisionAttachments(std::move(exchange), options.fuseMetalPost)) {
            if (Status ok = session.value()->bindStage(attachment.stage,
                                                      attachment.binding);
                !ok) {
                return ok;
            }
        }
    }

    bindingsPhase.finish();
    TimelineScope pipelinePhase{"export.pipeline"};
    // Enable on the verified native Apple path; other backends retain their
    // existing thread-affinity and scheduling behavior.
    if (!options.serial && graphOptions.decodeDomain == ResourceDomainID{"metal"}) {
        if (options.inferencePrefetch)
            if (auto status = session.value()->enableInferencePrefetch(); !status) return status;
        if (auto status = session.value()->enableDecodePipeline(); !status) return status;
    }

    // ---- 七、搬运 ----
    ClipTransportOptions transport;
    transport.outputPath = options.output;
    transport.overwriteExisting = options.overwrite;
    transport.width = composition.output.width;
    transport.height = composition.output.height;
    transport.color = slaveStream.color;
    // 搬运按容器的 camera00/01 分派，所以这里也要按 schema 对调。
    transport.masterCamera = swapEyes ? kSlave : kMaster;
    transport.slaveCamera = swapEyes ? kMaster : kSlave;
    transport.maxFramePairs = options.framePairs;
    if (options.progressEvery != 0U) {
        // 写到 stderr 并且刷掉：进度是给盯着它的人或外面的壳看的，而 stdout 上是
        // 计划与后端报告。总数只有给了 `--frames` 时才知道，否则报 0——**不要猜**，
        // 从包数推帧数会在丢帧或 B 帧重排时给出一个看起来精确的错数。
        const std::size_t every = options.progressEvery;
        const std::size_t total = options.framePairs;
        transport.progress = [every, total](std::size_t done) {
            if (done % every != 0U) return;
            std::fprintf(stderr, "frame=%zu/%zu\n", done, total);
            std::fflush(stderr);
        };
    }
    // 档次跟着出口格式走：NV12 那条出来的是 Main 8 bit。封装器不做位深转换，
    // 写错时它如实拒绝，而那句拒绝指向 hvcC，不指向这里。
    transport.streamFormat =
        graphOptions.encodeInput == recipe::Oq101EncodeInput::p010
        ? containers::mp4::StreamFormat::main10_420
        : containers::mp4::StreamFormat::main_420_8bit;
    pipelinePhase.finish();
    startup.finish();
    TimelineScope transportPhase{"export.transport"};
    auto report = transportClip(*demuxer.value(), *session.value(), transport);
    transportPhase.finish();
    if (!report) return Status{std::move(report).error()};

    std::printf(
        "导出完成：视频包 %zu、音频包 %zu、丢弃的 opaque 包 %zu、出样本 %zu、"
        "背压轮数 %zu\n",
        report.value().videoPacketsIn, report.value().audioPacketsIn,
        report.value().droppedOpaquePackets, report.value().samplesOut,
        report.value().stalls);
    return success();
}

}  // namespace

int main(int argc, char** argv) {
    TimelineScope lifecycle{"export.lifecycle"};
    auto options = parseOptions(argc, argv);
    if (!options) {
        std::fprintf(stderr, "%s\n", options.error().message().c_str());
        usage();
        return 2;
    }
    if (Status ok = run(options.value()); !ok) {
        std::fprintf(stderr, "导出失败：%s\n", std::move(ok).error().describe().c_str());
        return 1;
    }
    return 0;
}
