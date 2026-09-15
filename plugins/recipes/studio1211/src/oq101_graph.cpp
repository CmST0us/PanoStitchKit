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
// 硬件解码器交出来的那种面。`bitsPerSample` 是 **10**，不是 16：`ImageDescriptor`
// 的注释写着「unorm16 容器里的 10 bit 样本记 10」——容器宽度由 `sample` 说，
// 这一项说的是有效位深。`AppleVideoEncoding::isHostP010` 也是 10。
// NV12：8 位半平面。与 `makeP010` 只差样本类型与有效位，写两个函数而不是一个带
// 位深参数的，是因为**有效位不是"参数"**：10 与 8 各自对应一条产品路径。
ImageDescriptor makeNv12(std::size_t width, std::size_t height) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 8;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::bt709;
    // **video range**，与 P010 那一条同理：NV12 的 Y 在 [16,235]。
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

ImageDescriptor makeP010(std::size_t width, std::size_t height) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = SampleType::unorm16;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 10;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::bt709;
    // **video range**，不是 full：P010 的 Y 在 [64,940]。写成 full 会让转换把
    // 黑位当成 0，整幅偏亮。
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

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
    // 位置参数的旧入口**保持原来的形状**（六步，不带全局旋转）：它的调用方与用例
    // 都按六步写的，默认给它加一步会静默改掉那些计划。想要那一步的用结构体入口。
    options.globalRotation = false;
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

    if (configuration.inputScale != 1U &&
        (configuration.inputScale != 2U || !options.transcode ||
         options.decodeOutput == Oq101DecodeOutput::nativeDmaBuf ||
         configuration.computeBackend != Oq101ComputeBackend::metal ||
         configuration.highPrecision || configuration.inputWidth % 4U ||
         configuration.inputHeight % 4U)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "Half-size eyes require the ordinary Metal P010 graph");
    }
    if (options.transcode) {
        StageRequirement decode;
        decode.stage = kOq101DecodeStage;
        decode.name = "OQ101 decode";
        decode.capability = capabilities::videoDecoding;
        // 解码交出的是**一只眼的 P010**。两路各有自己的解码器（会话按相机号开），
        // 所以 outputCount 是 1 而不是 2——写成 2 会让预算按两倍算，而它算的是
        // 同一块面两次。
        //
        // **格式是 P010 而不是 RGBA16Float**：硬件解码器交出来的就是它
        // （`AppleVideoDecoding` 与 `MppVideoDecoding` 都是）。写成 RGBA16Float
        // 会让这个描述符与解码器实际宣告的格式不符，而计划里那个描述符是下游
        // 唯一能核对的东西。
        decode.output = makeP010(configuration.inputWidth,
                                 configuration.inputHeight);
        decode.outputCount = 1;
        decode.outputDomain = options.decodeDomain;
        // **没有探针。** 编解码 stage 由会话按已冻结的计划开出来，它们的输入是
        // 字节流而不是本帧的观测，所以这条链里根本没有"绑定"可言
        // （见 `StageExecutor` 里跳过它们的那一段）。

        // **零拷贝那条入口没有这一步。** 解码器的 DMA-BUF 直接被 PanoRect 绑成
        // 外部纹理采样，YUV→RGB 由驱动做——见 `Oq101DecodeOutput`。插一步 host
        // 转换会让那条路多走一次 8K 搬运，而且**换掉数值**。
        if (options.decodeOutput == Oq101DecodeOutput::nativeDmaBuf) {
            // 域必须显式给，而且不能是主机域：零拷贝那条的整个意义就是帧不落在
            // 主机上。给错了这条图会把一条原生共享的边记成主机搬运。
            if (!options.decodeDomain.valid() ||
                options.decodeDomain == domains::host) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "零拷贝那条入口要一个非主机的解码输出域");
            }
            decode.outputDomain = options.decodeDomain;
            graph.stages.push_back(std::move(decode));
        } else {
            StageRequirement convert;
            convert.stage = kOq101P010DecodeStage;
            convert.name = "OQ101 P010 → RGBA16Float";
            convert.capability = capabilities::computeProviding;
            convert.output = makeRgba16Float(configuration.inputWidth / configuration.inputScale,
                                             configuration.inputHeight / configuration.inputScale);
            // 一次两只眼。分两次派发也行，但那样这一步的输出就不是"一对眼睛"，
            // 下游要自己把两次结果配起来。
            convert.outputCount = 2;
            ComputeRequest convertProbe;
            convertProbe.kernel = configuration.inputScale == 2U ? kP010DecodeHalfKernel : kP010DecodeKernel;
            convertProbe.imageInputCount = 2;
            convertProbe.bufferInputCount = 0;
            convertProbe.parameterBytes = sizeof(P010DecodeKernelParameters);
            convert.computeProbe = convertProbe;
            convert.requiresAcceleration = requireAcceleration;
            graph.stages.push_back(std::move(decode));
            graph.stages.push_back(std::move(convert));
        }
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
    // 中间那四步由别人产出时整块跳过，见 `Oq101GraphOptions::externalSeam`。
    if (!options.externalSeam) {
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
    }  // !externalSeam

    StageRequirement cylinder;
    cylinder.stage = kOq101CylinderStage;
    cylinder.name = "OQ101 Cylinder";
    cylinder.capability = capabilities::computeProviding;
    // **柱面渲在它自己的分辨率上（3840×2160），不是输出分辨率。**
    //
    // 这一条我曾经**分析上排除过**，而那个排除是错的。当时的推理是：柱面按归一化
    // 坐标采样、全局旋转按 `outputHeight / (outputWidth/2)` 做纵向 aspect 修正、
    // 输入一侧按归一化读，所以两者"几何等价，差别只有分辨率"。几何是等价的，
    // **采样不是**：渲在 7680×3840 上的柱面比渲在 3840×2160 再由旋转放大的那一版
    // 多一倍采样、少一次双线性放大，于是成片比产品**更清晰**——而"更清晰"在对拍上
    // 就是整幅的宽带差异。真素材上量到的是十帧一律 `mse_y ≈ 300`（37 dB）；改成
    // 产品那个分辨率之后第 0 帧 `mse_y 13.8`（50.1 dB），其余帧 50–60（~44 dB）。
    //
    // 教训写在这里而不只在 ROADMAP 里：**"几何等价"不蕴含"逐像素等价"**，而此前
    // 那几条真素材对照喂的是**全白**两眼——全白对任何采样偏移都是不变的，所以它们
    // 一条都测不到这件事。
    //
    // 关掉全局旋转时没有人再放大，柱面只能直接渲在输出尺寸上。那是诊断路径
    // （`--no-global-rotation`），它本来就不是产品那条链。
    cylinder.output = options.globalRotation
        ? makeRgba16Float(configuration.cylinderWidth,
                          configuration.cylinderHeight)
        : makeRgba16Float(configuration.outputWidth, configuration.outputHeight);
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

    if (options.globalRotation) {
        StageRequirement rotate;
        rotate.stage = kOq101GlobalRotationStage;
        rotate.name = "OQ101 global rotation";
        rotate.capability = capabilities::computeProviding;
        rotate.output = makeRgba16Float(configuration.outputWidth,
                                        configuration.outputHeight);
        rotate.outputCount = 1;
        ComputeRequest rotateProbe;
        rotateProbe.kernel = kGlobalRotationKernel;
        rotateProbe.imageInputCount = 1;
        rotateProbe.bufferInputCount = 0;
        rotateProbe.parameterBytes = sizeof(GlobalRotationKernelParameters);
        rotate.computeProbe = rotateProbe;
        rotate.requiresAcceleration = requireAcceleration;
        graph.stages.push_back(std::move(rotate));
    }

    if (options.transcode) {
        const bool tenBit = options.encodeInput == Oq101EncodeInput::p010;
        const ImageDescriptor encoded = tenBit
            ? makeP010(configuration.outputWidth, configuration.outputHeight)
            : makeNv12(configuration.outputWidth, configuration.outputHeight);
        StageRequirement pack;
        pack.stage = tenBit ? kOq101P010EncodeStage : kOq101Nv12EncodeStage;
        pack.name = tenBit ? "OQ101 RGBA16Float → P010"
                           : "OQ101 RGBA16Float → NV12";
        pack.capability = capabilities::computeProviding;
        pack.output = encoded;
        pack.outputCount = 1;
        ComputeRequest packProbe;
        packProbe.kernel = tenBit ? kP010EncodeKernel : kNv12EncodeKernel;
        packProbe.imageInputCount = 1;
        packProbe.bufferInputCount = 0;
        packProbe.parameterBytes = tenBit
            ? sizeof(P010EncodeKernelParameters)
            : sizeof(Nv12EncodeKernelParameters);
        pack.computeProbe = packProbe;
        pack.requiresAcceleration = requireAcceleration;
        graph.stages.push_back(std::move(pack));

        StageRequirement encode;
        encode.stage = kOq101EncodeStage;
        encode.name = "OQ101 encode";
        encode.capability = capabilities::videoEncoding;
        // 编码吃的是上一步打包出来的那张半平面。**不是 Cylinder 那张
        // RGBA16Float**：硬件编码器只收半平面，而这一步声明的描述符正是
        // `openEncoder` 要核对的。P010 还是 NV12 由 `encodeInput` 定，见它的抬头。
        encode.output = encoded;
        encode.outputCount = 1;
        graph.stages.push_back(std::move(encode));
    }

    return graph;
}

}  // namespace pano::recipes::studio1211
