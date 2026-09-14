#pragma once

// OQ101 的 AI 重叠推理在 Core ML 上的实现。
//
// 与 `Studio1211HostInference`（CPU 复刻）实现的是**同一个 `InferenceRequest`**：
// 同一个模型标识、同一组形状、同一套预处理。区别只在谁来跑那张图。
//
// 这也是 `platforms/providers/apple-coreml` 的**第二个**消费者，而那正是它要
// 证明的事：第一个实现证明机制能跑，第二个（而且是另一套形状与另一种输出类型
// ——这个模型的输出是 float16，HighPrecision 的三个模型全是 float32）才证明它
// 是一层机制，不是第一个模型的形状。
//
// ## 权重是提取出来的数据
//
// 模型包在 `Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc`，
// 指纹锁在实现里。执行用的是**系统的** Core ML，不装载任何 DJI 的二进制。
// 解码器来自 `plugins/cameras/dji`——两条链共用同一种封装。
//
// ## 预处理必须与 CPU 复刻一致
//
// 同一个模型的两个 provider 在预处理上不一致，就等于换后端换了结果。alpha 门控
// 的阈值、通道的取法、喂进去的是 [0,255] 的原始像素值——三条都与那一份相同，
// 而不是"差不多"。

#include <cstddef>
#include <memory>
#include <string>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"

namespace pano::recipes::studio1211 {

// 这台机器上能不能用 Core ML 跑这个模型。
bool coreMlInferenceAvailable() noexcept;

class Studio1211CoreMlInference : public InferenceProviding {
public:
    // `modelDirectory` 是含 `<path>.eng.enc` 的 .mlmodelc 目录。
    // **不接受"资源根 + 猜名字"**：让 provider 去某个目录里按名字找，等于让它
    // 替调用方决定用哪个模型。
    static Result<std::unique_ptr<Studio1211CoreMlInference>> create(
        const std::string& modelDirectory,
        std::shared_ptr<ResourceAccess> access, ResourceDomainID domain);

    ~Studio1211CoreMlInference() override;

    bool supports(const InferenceRequest& request) const override;
    Result<std::vector<ResourceLease>> submit(
        const InferenceRequest& request, std::span<const ImageSurface> inputs,
        std::span<WritableLease> outputs) override;

    bool supportsPreparation(const InferenceRequest& request) const override;
    Result<std::unique_ptr<InferencePreparation>> prepare(
        const InferenceRequest&, std::span<const ImageSurface>) override;
    Result<std::vector<ResourceLease>> submitPrepared(
        const InferenceRequest&, std::span<const ImageSurface>,
        std::span<WritableLease>, std::unique_ptr<InferencePreparation>) override;

    std::size_t inferenceCount() const noexcept;

private:
    struct State;
    explicit Studio1211CoreMlInference(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::recipes::studio1211
