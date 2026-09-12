#include "pano/recipes/studio1211/oq101_graph.hpp"

#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"

namespace pano::recipes::studio1211 {
namespace {

ImageDescriptor makeBgra8(std::size_t width, std::size_t height) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

ImageDescriptor makeRgba16Float(std::size_t width, std::size_t height) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = SampleType::float16;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 16;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    // 中间与输出面都在**线性光**里，这一项必须显式标出来——混合与补偿是否在
    // 线性域进行不能靠约定俗成。
    descriptor.color.transfer = ColorSpec::Transfer::linear;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

// 模型的固定输入张量。**尺寸来自模型，不是配置**——这一步不缩放，
// 降采样才是缩放的地方。
ImageDescriptor makeModelInput() {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(kAiFlowInputWidth);
    descriptor.height = static_cast<std::uint32_t>(kAiFlowInputHeight);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

ImageDescriptor makeRgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor = makeModelInput();
    descriptor.width = width;
    descriptor.height = height;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

// 流场：两分量 float32，在模型网格上。不为它另起一个面类型——它在资源域、
// 租约、跨域协商上与图像没有任何区别，另起一套只会多一个交界处。
ImageDescriptor makeFlowField() {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(kAiFlowOutputWidth);
    descriptor.height = static_cast<std::uint32_t>(kAiFlowOutputHeight);
    descriptor.sample = SampleType::float32;
    descriptor.channels = ChannelOrder::rg;
    descriptor.bitsPerSample = 32;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

}  // namespace

Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        bool requireAcceleration,
                                        bool colorAdjust) {
    Oq101GraphOptions options;
    options.requireAcceleration = requireAcceleration;
    options.colorAdjust = colorAdjust;
    return buildOq101StageGraph(configuration, options);
}

Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        const Oq101GraphOptions& options) {
    const bool requireAcceleration = options.requireAcceleration;
    const bool colorAdjust = options.colorAdjust;
    if (configuration.seamWidth == 0U || configuration.seamHeight == 0U ||
        configuration.outputWidth == 0U || configuration.outputHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "stage 图需要一份已解析的配置；尺寸不能为零");
    }
    if (options.transcode &&
        (configuration.inputWidth == 0U || configuration.inputHeight == 0U)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "转码那条图需要单眼输入尺寸——解码那一步交出的就是它");
    }

    StageGraph graph;

    if (options.transcode) {
        StageRequirement decode;
        decode.stage = kOq101DecodeStage;
        decode.name = "OQ101 decode";
        decode.capability = capabilities::videoDecoding;
        // 解码交出的是**一只眼**。两路各有自己的解码器（会话按相机号开），所以
        // 这里是 1 而不是 2——写成 2 会让预算按两倍算，而它算的是同一块面两次。
        decode.output = makeRgba16Float(configuration.inputWidth,
                                        configuration.inputHeight);
        decode.outputCount = 1;
        // **没有探针。** 编解码 stage 由会话按已冻结的计划开出来，它们的输入是
        // 字节流而不是本帧的观测，所以这条链里根本没有"绑定"可言
        // （见 `StageExecutor` 里跳过它们的那一段）。
        graph.stages.push_back(std::move(decode));
    }

    StageRequirement panoRect;
    panoRect.stage = kOq101PanoRectStage;
    panoRect.name = "OQ101 PanoRect";
    // **不是 `imageProcessing`。** 那个协议描述的是固定功能 2D，它的
    // supports() 明写要如实拒绝全景投影与网格 warp。配方的 kernel 走
    // computeProviding。
    panoRect.capability = capabilities::computeProviding;
    panoRect.output = makeBgra8(configuration.seamWidth, configuration.seamHeight);
    // 两张 MRT：upper=slave、lower=master。产品是一次光栅出两个 MRT，声明成
    // 一张会让预算少算一半，也会让下游以为只有一眼。
    panoRect.outputCount = 2;
    // 探针：编译期据此问候选"这一步你到底能不能做"。只按能力筛会挑到一个
    // 注册了 computeProviding 但一个 kernel 都不认的实现。
    // 输出形状不在这里重复写——编译器按 stage 填。
    ComputeRequest panoRectProbe;
    panoRectProbe.kernel = kPanoRectKernel;
    // 两眼 + 两张遮罩；两块网格 texcoord 缓冲。
    panoRectProbe.imageInputCount = 4;
    panoRectProbe.bufferInputCount = 2;
    panoRectProbe.parameterBytes = sizeof(PanoRectKernelParameters);
    panoRect.computeProbe = panoRectProbe;
    panoRect.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(panoRect));

    // 产品网格：motion 图与方向流被裁到的那个网格，由 seam 的宽高比决定。
    // **只在这里算一次**，后面三步都用它——各算各的就等于同一个事实有三份
    // 可以分叉的推导。
    auto grid = aiFlowComputationSize(configuration.seamWidth,
                                      configuration.seamHeight);
    if (!grid) return std::move(grid).error();
    const auto gridWidth = static_cast<std::uint32_t>(grid.value().first);
    const auto gridHeight = static_cast<std::uint32_t>(grid.value().second);

    StageRequirement prepare;
    prepare.stage = kOq101AiPrepareStage;
    prepare.name = "OQ101 AI 降采样";
    prepare.capability = capabilities::computeProviding;
    prepare.output = makeModelInput();
    prepare.outputCount = 2;
    ComputeRequest prepareProbe;
    prepareProbe.kernel = kAiPrepareKernel;
    prepareProbe.imageInputCount = 2;
    prepareProbe.bufferInputCount = 0;
    prepareProbe.parameterBytes = sizeof(AiPrepareKernelParameters);
    prepare.computeProbe = prepareProbe;
    prepare.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(prepare));

    StageRequirement motion;
    motion.stage = kOq101AiMotionStage;
    motion.name = "OQ101 AI motion 图";
    motion.capability = capabilities::computeProviding;
    motion.output = makeRgba8(gridWidth, gridHeight);
    motion.outputCount = 2;
    ComputeRequest motionProbe;
    motionProbe.kernel = kAiMotionKernel;
    motionProbe.imageInputCount = 2;
    motionProbe.bufferInputCount = 0;
    // **没有参数字节**：目标尺寸就在输出描述里，再传一遍就是给同一件事留了
    // 两份可以分叉的事实。
    motionProbe.parameterBytes = 0;
    motion.computeProbe = motionProbe;
    motion.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(motion));

    StageRequirement seam;
    seam.stage = kOq101SeamStage;
    seam.name = "OQ101 AI 重叠推理";
    // 这一步要的是**推理**能力，不是通用的图像处理——同一个 provider 可能两样
    // 都提供，但声明成 imageProcessing 会让只有 NPU 的设备被错误地排除，
    // 也会让没有推理能力的 GPU 被错误地选中。
    seam.capability = capabilities::inferenceProviding;
    seam.output = makeFlowField();
    // 一次推理出两张流场（正反两向）。拆成两次提交就是把模型跑两遍。
    seam.outputCount = 2;
    InferenceRequest seamProbe;
    seamProbe.model = kAiOverlapModel;
    seamProbe.input = makeModelInput();
    seamProbe.inputCount = 2;
    seam.inferenceProbe = seamProbe;
    seam.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(seam));

    StageRequirement compose;
    compose.stage = kOq101AiComposeStage;
    compose.name = "OQ101 AI 合成";
    compose.capability = capabilities::computeProviding;
    compose.output = makeBgra8(configuration.seamWidth, configuration.seamHeight);
    ComputeRequest composeProbe;
    composeProbe.kernel = kAiComposeKernel;
    // 两张 seam + 两张 motion + 两张流场。
    composeProbe.imageInputCount = 6;
    composeProbe.bufferInputCount = 0;
    composeProbe.parameterBytes = sizeof(AiComposeKernelParameters);
    compose.computeProbe = composeProbe;
    compose.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(compose));

    StageRequirement cylinder;
    cylinder.stage = kOq101CylinderStage;
    cylinder.name = "OQ101 Cylinder + 全局旋转";
    cylinder.capability = capabilities::computeProviding;
    cylinder.output =
        makeRgba16Float(configuration.outputWidth, configuration.outputHeight);
    ComputeRequest cylinderProbe;
    if (colorAdjust) {
        // 三张图加**七张逐列补偿表**。Metal 那条着色器只有这一个变体，所以这
        // 也是"这一步能不能落到 GPU 上"的开关。
        cylinderProbe.kernel = kCylinderCpstKernel;
        cylinderProbe.imageInputCount = 10;
        cylinderProbe.parameterBytes = sizeof(CylinderCpstKernelParameters);
    } else {
        cylinderProbe.kernel = kCylinderKernel;
        // 三张图：slave 原图、master 原图、AI 拼好的 seam。
        cylinderProbe.imageInputCount = 3;
        cylinderProbe.parameterBytes = sizeof(CylinderKernelParameters);
    }
    // 两块缓冲：网格的 master / slave texcoord 表。两个变体都要。
    cylinderProbe.bufferInputCount = 2;
    cylinder.computeProbe = cylinderProbe;
    cylinder.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(cylinder));

    if (options.transcode) {
        StageRequirement encode;
        encode.stage = kOq101EncodeStage;
        encode.name = "OQ101 encode";
        encode.capability = capabilities::videoEncoding;
        // 编码吃的是 Cylinder 交出来的那张全景，所以描述符与它相同。
        encode.output = makeRgba16Float(configuration.outputWidth,
                                        configuration.outputHeight);
        encode.outputCount = 1;
        graph.stages.push_back(std::move(encode));
    }

    return graph;
}

}  // namespace pano::recipes::studio1211
