#pragma once

// RKNN 的 `InferenceProviding` 适配：NPU 上跑两进两出的光流模型。
//
// 与 MPP / RGA 同一套模式：有 librknnrt 就编真实实现，没有就编"诚实报告不可用"
// 的那一份，两者产出同一个 target。**"这台机器上没有 NPU"是一个可以返回的结果，
// 不是链接期的失败。**
//
// ## 这里没有任何一个配方的名字
//
// 模型标识（`InferenceRequest::model` 里那个字符串）由构造方传入，**不写死在
// provider 里**。写死就等于让 `platforms/` 认识 `plugins/` 里某个配方的模型——
// 而依赖方向是反的：配方可以选后端，后端不该认识配方。同理，权重文件的路径也
// 由构造方给：让 provider 去某个目录里按名字找文件，等于让它替调用方决定用哪
// 个模型。
//
// ## 形状是模型的，不是请求的，也不是这个头文件的
//
// 输入/输出的宽高在 `create()` 里**从 .rknn 文件查出来**，不是常量。`supports()`
// 拿请求的形状去比查出来的形状：对不上就如实拒绝，不 resize、不 pad。悄悄适配
// 的后果是模型吃到一张几何错位的图，而它不会报错，只会给出没有意义的流场。
//
// 这一版固定的只有"几通道"：输入 3 通道图像、输出 2 通道流场。这两个数不是
// 随便定的——它们正是 `ImageDescriptor` 能表达的那一类（rgba/bgra 取 RGB、
// 输出 `ChannelOrder::rg` + float32），换成别的通道数就不再是同一个协议了。
//
// ## 工厂 + 会话
//
// 与解码器同理：RKNN 的 context 持有输入/输出张量的内存与形状，**每个模型一个**。
// 注册表发的是共享实例，所以按 `capabilities::inferenceProviding` 注册的是工厂。
//
// 与解码器不同的是，推理会话**可以**被多帧复用（张量形状不变），所以一个模型
// 一个会话就够了——不像解码器那样每条流一个。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"

namespace pano::platforms::rockchip {

// 这台机器上有没有 RKNN 运行时。
bool rknnAvailable() noexcept;

// 从 .rknn 文件查出来的张量几何。**不是期望值，是事实。**
struct RknnModelShape {
    std::uint32_t inputWidth = 0;
    std::uint32_t inputHeight = 0;
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
};

class RknnInference : public InferenceProviding {
public:
    // `modelIdentity` 是 `InferenceRequest::model` 要匹配的那个字符串；
    // `modelPath` 是 .rknn 文件。两者都由调用方给，理由见抬头。
    static Result<std::unique_ptr<RknnInference>> create(
        std::string modelIdentity, const std::string& modelPath,
        std::shared_ptr<ResourceAccess> access, ResourceDomainID domain);

    ~RknnInference() override;

    bool supports(const InferenceRequest& request) const override;
    Result<std::vector<ResourceLease>> submit(
        const InferenceRequest& request, std::span<const ImageSurface> inputs,
        std::span<WritableLease> outputs) override;

    const RknnModelShape& shape() const noexcept { return shape_; }
    std::size_t inferenceCount() const noexcept { return inferences_; }
    // 实际生效的 NPU 核。0_1_2 要不到时会退到 AUTO——退了就要说出来，
    // 否则一块单核片子上的性能差异看起来会像是模型变慢了。
    std::string_view coreMask() const noexcept { return coreMask_; }

private:
    struct State;
    RknnInference(std::unique_ptr<State> state, std::string modelIdentity,
                  std::shared_ptr<ResourceAccess> access,
                  ResourceDomainID domain, RknnModelShape shape,
                  std::string_view coreMask);

    std::unique_ptr<State> state_;
    std::string modelIdentity_;
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    RknnModelShape shape_;
    std::string_view coreMask_;
    std::size_t inferences_ = 0;
};

// 按 `capabilities::inferenceProviding` 注册的工厂。
class RknnInferenceFactory {
public:
    RknnInferenceFactory(std::string modelIdentity, std::string modelPath,
                         std::shared_ptr<ResourceAccess> access,
                         ResourceDomainID domain)
        : modelIdentity_(std::move(modelIdentity)),
          modelPath_(std::move(modelPath)),
          access_(std::move(access)),
          domain_(domain) {}

    Result<std::unique_ptr<RknnInference>> open() const {
        return RknnInference::create(modelIdentity_, modelPath_, access_,
                                     domain_);
    }

private:
    std::string modelIdentity_;
    std::string modelPath_;
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
};

}  // namespace pano::platforms::rockchip
