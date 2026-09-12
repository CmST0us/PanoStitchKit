#include "pano/interop/negotiator.hpp"

#include <string>
#include <utility>

namespace pano::interop {

std::uint64_t DomainInterop::hostTransferBytes(
    const ImageDescriptor& image) const {
    // 字节数只有一处算法：`pano::imageByteSize`（Contracts），见那里的抬头。
    //
    // 这里原来自己算一遍，而那一份对 **NV12** 是错的：它按"每像素几个样本"算，
    // 半平面走 `perSample * 3 / 2`——P010（perSample=2）得 3 是对的，NV12
    // （perSample=1）整除成 1，少算三分之一。板子那条产品路径的出口正是 NV12，
    // 所以那条边的预算一直偏小；预算偏小不会报错，只会让一条其实超预算的计划通过。
    return imageByteSize(image);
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
