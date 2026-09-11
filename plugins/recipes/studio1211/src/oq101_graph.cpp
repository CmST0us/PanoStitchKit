#include "pano/recipes/studio1211/oq101_graph.hpp"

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

}  // namespace

Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        bool requireAcceleration) {
    if (configuration.seamWidth == 0U || configuration.seamHeight == 0U ||
        configuration.outputWidth == 0U || configuration.outputHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "stage 图需要一份已解析的配置；尺寸不能为零");
    }

    StageGraph graph;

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

    StageRequirement seam;
    seam.stage = kOq101SeamStage;
    seam.name = "OQ101 AI 重叠推理";
    // 这一步要的是**推理**能力，不是通用的图像处理——同一个 provider 可能两样
    // 都提供，但声明成 imageProcessing 会让只有 NPU 的设备被错误地排除，
    // 也会让没有推理能力的 GPU 被错误地选中。
    seam.capability = capabilities::inferenceProviding;
    seam.output = makeBgra8(configuration.seamWidth, configuration.seamHeight);
    // **这一步没有探针，而这是一处已知的粗粒度，不是遗漏。**
    //
    // 真实的 AI seam 是：降采样（compute）→ 模型（NPU）→ 融合/滤波/warp/合成
    // （compute）。只有中间那段是推理，而它的张量是 960×96 进、480×48 的两张
    // 流场出——与这里声明的"seam 尺寸 BGRA8 进出"对不上。现在给它编一个探针
    // 就是编一个没有实现者的形状，编译会直接失败。
    //
    // 正确的做法是把这一步拆成三个以上 stage，但那要先定「组合层是否管编解码」
    // （ROADMAP §7 的 0.5），否则会拆出一个随后又要重排的形状。
    seam.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(seam));

    StageRequirement cylinder;
    cylinder.stage = kOq101CylinderStage;
    cylinder.name = "OQ101 Cylinder + 全局旋转";
    cylinder.capability = capabilities::computeProviding;
    cylinder.output =
        makeRgba16Float(configuration.outputWidth, configuration.outputHeight);
    ComputeRequest cylinderProbe;
    cylinderProbe.kernel = kCylinderKernel;
    // 三张图：slave 原图、master 原图、AI 拼好的 seam。两块缓冲：网格的
    // master / slave texcoord 表。
    cylinderProbe.imageInputCount = 3;
    cylinderProbe.bufferInputCount = 2;
    cylinderProbe.parameterBytes = sizeof(CylinderKernelParameters);
    cylinder.computeProbe = cylinderProbe;
    cylinder.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(cylinder));

    return graph;
}

}  // namespace pano::recipes::studio1211
