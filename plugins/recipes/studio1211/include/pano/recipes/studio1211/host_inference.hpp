#pragma once

// OQ101 的 AI 重叠推理在 host 上的实现：第一个真实的 `InferenceProviding`。
//
// 模型是**无运行时依赖的 CPU 复刻**，权重作为提取出来的数据资产编进
// `src/ai_flow_model_data.inc`。这条路径不 dlopen 任何厂商库，也不需要调用方
// 提供模型文件路径——`InferenceRequest` 用模型**标识**而不是路径，正是为了不让
// 调用方替 provider 选后端。
//
// ## 两进两出
//
//   inputs[0]  第一条带（960×96，unorm8）
//   inputs[1]  第二条带（同尺寸同格式）
//   outputs[0] firstToSecond 流场（480×48，float32 × 2 分量）
//   outputs[1] secondToFirst 流场（同上）
//
// 两张输出是**同一次模型运行**的两个产物。拆成两次提交就是把模型跑两遍——
// `InferenceRequest::outputCount` 就是为这件事加的。
//
// ## 流场用 rg/float32 表达
//
// `ImageDescriptor` 能表达它：两通道、每通道 32 位浮点。不为流场另起一个面
// 类型，是因为它在资源域、租约、跨域协商上与图像没有任何区别——另起一套只会
// 多一个交界处。
//
// 但**行跨度的单位不一样**：`FlowSpan::rowStride` 以 float 计（一行 width*2 个
// float），而 `MappedImageView::Plane::rowStride` 以字节计。这两处的换算必须
// 显式写出来；`flow_field.hpp` 的抬头专门警告过混淆会让整个流场错位半行。

#include <cstdint>
#include <memory>
#include <vector>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"

namespace pano::recipes::studio1211 {

// 模型标识。出现在 `InferenceRequest::model` 与诊断里，是契约的一部分。
inline constexpr const char* kAiOverlapModel = "studio1211.ai_overlap";

class Studio1211HostInference : public InferenceProviding {
public:
    Studio1211HostInference(std::shared_ptr<ResourceAccess> access,
                            ResourceDomainID domain)
        : access_(std::move(access)), domain_(domain) {}

    bool supports(const InferenceRequest& request) const override;
    Result<std::vector<ResourceLease>> submit(
        const InferenceRequest& request, std::span<const ImageSurface> inputs,
        std::span<WritableLease> outputs) override;

    std::size_t inferenceCount() const noexcept { return inferences_; }

private:
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    std::size_t inferences_ = 0;
};

}  // namespace pano::recipes::studio1211
