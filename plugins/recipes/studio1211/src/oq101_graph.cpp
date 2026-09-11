#include "pano/recipes/studio1211/oq101_graph.hpp"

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
    seam.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(seam));

    StageRequirement cylinder;
    cylinder.stage = kOq101CylinderStage;
    cylinder.name = "OQ101 Cylinder + 全局旋转";
    cylinder.capability = capabilities::computeProviding;
    cylinder.output =
        makeRgba16Float(configuration.outputWidth, configuration.outputHeight);
    cylinder.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(cylinder));

    return graph;
}

}  // namespace pano::recipes::studio1211
