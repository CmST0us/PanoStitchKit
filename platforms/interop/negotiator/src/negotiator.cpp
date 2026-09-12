#include "pano/interop/negotiator.hpp"

#include <string>
#include <utility>

namespace pano::interop {
namespace {

std::size_t bytesPerPixel(const ImageDescriptor& image) {
    std::size_t channels = 0;
    switch (image.channels) {
        case ChannelOrder::r: channels = 1; break;
        case ChannelOrder::rg: channels = 2; break;
        case ChannelOrder::rgb: channels = 3; break;
        case ChannelOrder::rgba:
        case ChannelOrder::bgra: channels = 4; break;
        case ChannelOrder::yuv420SemiPlanar:
            // 半平面：亮度 W×H 加色度 W×(H/2)，等效每像素 1.5 个样本。
            // 按 4 通道算会把一次传输的预算高估 2.7 倍。
            channels = 0;
            break;
    }
    std::size_t perSample = 1;
    switch (image.sample) {
        case SampleType::unorm8: perSample = 1; break;
        case SampleType::unorm16:
        case SampleType::float16: perSample = 2; break;
        case SampleType::float32: perSample = 4; break;
    }
    if (channels == 0) {
        // yuv420SemiPlanar：3 个样本 / 2 个像素。
        return perSample * 3U / 2U;
    }
    return channels * perSample;
}

}  // namespace

std::uint64_t DomainInterop::hostTransferBytes(
    const ImageDescriptor& image) const {
    return static_cast<std::uint64_t>(image.width) * image.height *
        bytesPerPixel(image);
}

Status Negotiator::add(std::shared_ptr<DomainInterop> adapter) {
    if (adapter == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "域 adapter 不能为空");
    }
    if (!adapter->domain().valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "域 adapter 必须声明它属于哪个资源域");
    }
    if (find(adapter->domain()) != nullptr) {
        // 两份不同的回答会让协商结果取决于登记顺序。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这个资源域已经登记过 adapter 了")
            .with("domain", std::string{adapter->domain().name()});
    }
    adapters_.push_back(std::move(adapter));
    return success();
}

std::vector<ResourceDomainID> Negotiator::domains() const {
    std::vector<ResourceDomainID> names;
    names.reserve(adapters_.size());
    for (const auto& adapter : adapters_) names.push_back(adapter->domain());
    return names;
}

const DomainInterop* Negotiator::find(ResourceDomainID domain) const {
    for (const auto& adapter : adapters_) {
        if (adapter->domain() == domain) return adapter.get();
    }
    return nullptr;
}

Result<InteropEdge> Negotiator::negotiate(const InteropRequest& request) {
    if (!request.source.valid() || !request.target.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "协商需要两个有效的资源域");
    }
    if (!request.image.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "协商需要一份有效的图像描述");
    }
    const DomainInterop* source = find(request.source);
    const DomainInterop* target = find(request.target);
    if (source == nullptr || target == nullptr) {
        // **没登记不等于不支持。** 说清是哪一端没人回答，否则调用方会以为
        // 那条边被拒绝了，而实际上是这台机器上根本没装那个域的 adapter。
        return makeError(domain::platform, ErrorCode::notReady,
                         "有一端的资源域没有登记 adapter，无法协商")
            .with("source", std::string{request.source.name()})
            .with("target", std::string{request.target.name()})
            .with("missing", std::string{source == nullptr
                                             ? request.source.name()
                                             : request.target.name()});
    }

    InteropEdge edge;
    // ---- 同域 ----
    if (request.source == request.target) {
        edge.kind = InteropKind::nativeShare;
        edge.estimatedBytes = 0;
        edge.resultLayout = request.layout;
        return edge;
    }

    // ---- 原生共享：**两端都要说能** ----
    const bool exports =
        source->canExport(request.image, request.layout, request.intendedUse);
    const bool imports =
        target->canImport(request.image, request.layout, request.intendedUse);
    if (exports && imports) {
        edge.kind = InteropKind::nativeShare;
        edge.estimatedBytes = 0;
        // 原生共享时目标拿到的**仍然是源的布局**：tiled 的东西不会因为换了个
        // 域就变成线性的。
        edge.resultLayout = request.layout;
        return edge;
    }

    // ---- 设备内复制 ----
    if (source->canDeviceCopyTo(request.target, request.image)) {
        edge.kind = InteropKind::deviceCopy;
        edge.estimatedBytes = source->hostTransferBytes(request.image);
        // 复制之后目标按自己的布局存放，所以结果布局是线性（由目标解释）。
        edge.resultLayout = NativeLayoutToken{};
        return edge;
    }

    // ---- 主机搬运：**必须由策略显式允许** ----
    const bool readable = source->canReadToHost(request.image);
    const bool writable = target->canWriteFromHost(request.image);
    if (!request.allowHostTransfer) {
        edge.kind = InteropKind::unsupported;
        edge.reason = "没有原生共享或设备内复制的路径，而策略不允许经由主机内存"
                      "（源" + std::string{exports ? "可导出" : "不可导出"} +
                      "，目标" + std::string{imports ? "可导入" : "不可导入"} +
                      "）";
        return edge;
    }
    if (!readable || !writable) {
        edge.kind = InteropKind::unsupported;
        edge.reason = std::string{"连主机搬运也不可行："} +
            (readable ? "" : "源读不到主机内存") +
            (!readable && !writable ? "，且" : "") +
            (writable ? "" : "目标写不进去");
        return edge;
    }
    edge.kind = InteropKind::hostTransfer;
    // **一次搬运算两遍字节**：读出来一遍、写进去一遍。只算一遍会让预算低估
    // 一半，而这条边正是最需要被预算看见的那条。
    edge.estimatedBytes = source->hostTransferBytes(request.image) +
        target->hostTransferBytes(request.image);
    edge.resultLayout = NativeLayoutToken{};
    return edge;
}

}  // namespace pano::interop
