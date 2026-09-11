#include "pano/recipes/studio1211/host_inference.hpp"

#include <cstring>

#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::studio1211 {
namespace {

// 模型的输入张量是固定尺寸。**不接受别的尺寸，也不在这里缩放**——
// 降采样是 `prepareAiFlowInputs` 的职责，由调用方在提交之前做完。
// 在 provider 里偷偷缩一次会让"模型吃到的是什么"变得不可知。
bool isModelInput(const ImageDescriptor& descriptor) {
    if (descriptor.width != kAiFlowInputWidth ||
        descriptor.height != kAiFlowInputHeight) {
        return false;
    }
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8) {
        return false;
    }
    switch (descriptor.channels) {
        case ChannelOrder::r:
        case ChannelOrder::rgb:
        case ChannelOrder::rgba:
        case ChannelOrder::bgra:
            return true;
        default:
            return false;
    }
}

// 流场面：两分量 float32。
bool isFlowSurface(const ImageDescriptor& descriptor) {
    return descriptor.width == kAiFlowOutputWidth &&
        descriptor.height == kAiFlowOutputHeight &&
        descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rg &&
        descriptor.bitsPerSample == 32;
}

}  // namespace

bool Studio1211HostInference::supports(const InferenceRequest& request) const {
    // 模型标识不做宽松匹配，理由与 kernel 名相同。
    if (request.model != kAiOverlapModel) return false;
    // 两条带进、两张流场出。声明成一进一出的请求如实拒绝：那种请求即使跑通，
    // 也是把同一个模型跑了两遍。
    if (request.inputCount != 2U || request.outputCount != 2U) return false;
    if (request.batch != 1U) return false;
    return isModelInput(request.input) && isFlowSurface(request.output);
}

Result<std::vector<ResourceLease>> Studio1211HostInference::submit(
    const InferenceRequest& request, std::span<const ImageSurface> inputs,
    std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "host 推理不支持这次请求：" + request.model);
    }
    if (inputs.size() != request.inputCount ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    // 这里**不再**自己比两条带的通道顺序。`runAiFlowModelFromViews` 比的就是
    // 同一个 ChannelOrder 字段（ai_flow.cpp:1471），语义完全一致，找不出任何
    // 只有适配器能拦的输入——那就是重复校验，删掉。测试里那条用例保留着，
    // 它现在钉的是下游的契约。
    for (const ImageSurface& input : inputs) {
        if (!input.valid() || input.domain() != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入面无效或不在本 provider 的资源域上");
        }
        if (!isModelInput(input.descriptor())) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入不是模型的固定输入张量尺寸/格式");
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在本 provider 的资源域上");
        }
    }

    auto firstView = access_->mapRead(inputs[0]);
    if (!firstView) return std::move(firstView).error();
    auto secondView = access_->mapRead(inputs[1]);
    if (!secondView) return std::move(secondView).error();
    auto firstPlane = firstView.value()->plane(0U);
    if (!firstPlane) return std::move(firstPlane).error();
    auto secondPlane = secondView.value()->plane(0U);
    if (!secondPlane) return std::move(secondPlane).error();

    const platforms::host::ImageSpan first{firstPlane.value().data,
                                           firstPlane.value().rowStride,
                                           inputs[0].descriptor()};
    const platforms::host::ImageSpan second{secondPlane.value().data,
                                            secondPlane.value().rowStride,
                                            inputs[1].descriptor()};

    auto flows = runAiFlowModel(first, second);
    if (!flows) return std::move(flows).error();

    // 顺序显式写出来：outputs[0] = firstToSecond，outputs[1] = secondToFirst。
    // 接反不会报错，只会让后续的融合把两个方向弄颠倒。
    const platforms::host::FlowBuffer* const ordered[2] = {
        &flows.value().firstToSecond,
        &flows.value().secondToFirst,
    };

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        const platforms::host::FlowBuffer& flow = *ordered[index];
        if (flow.width != request.output.width ||
            flow.height != request.output.height) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "模型输出的流场尺寸与请求的输出描述不一致");
        }
        auto target = access_->mapOutput(outputs[index], request.output);
        if (!target) return std::move(target).error();
        auto plane = target.value()->plane(0U);
        if (!plane) return std::move(plane).error();

        // **单位换算在这里。** FlowSpan/FlowBuffer 的 rowStride 以 float 计
        // （一行 width*2 个 float），而 Plane::rowStride 以字节计。
        // 直接把两者相加或相比就会让整个流场错位半行。
        const std::size_t rowBytes =
            static_cast<std::size_t>(flow.width) * 2U * sizeof(float);
        const std::size_t sourceRowBytes = flow.rowStride * sizeof(float);
        for (std::size_t row = 0; row < flow.height; ++row) {
            std::memcpy(plane.value().data + row * plane.value().rowStride,
                        reinterpret_cast<const std::uint8_t*>(
                            flow.values.data()) + row * sourceRowBytes,
                        rowBytes);
        }
        target.value().reset();
        auto lease = std::move(outputs[index]).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }

    ++inferences_;
    return published;
}

}  // namespace pano::recipes::studio1211
