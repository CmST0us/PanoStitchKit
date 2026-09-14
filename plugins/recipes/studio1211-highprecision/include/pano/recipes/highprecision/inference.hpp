#pragma once

// HighPrecision 的 `InferenceProviding` 适配：两步推理。
//
//   highprecision.warp   2 张全尺寸 BGRA8 → 2 张已对齐的 BGRA8
//   highprecision.blend  2 张全尺寸 BGRA8 → 1 张成片 BGRA8
//
// ## 为什么是**两个** stage，而不是一个、也不是六个
//
// 一个不行：两步之间**必须让调用方插手**。产品在 warp 之后、blend 之前施加
// 光度补偿——Cylinder 在这条带之外用的是同一组增益，两侧要接到同一片颜色场上，
// 所以补偿必须发生在 blend 之前。合成一个 stage 就把那个插入点关掉了。
//
// 六个也不行：链里真实的步骤是 预处理 → NNBackbone → 时序 → NNFlow → 打包 →
// warp → 解包（这是第一步），以及 打包 → blend → 解包（第二步）。中间每一个
// 产物都是**张量**——192 通道的特征、64 通道的迭代上下文——而 `ImageDescriptor`
// 表达不了它们，也没有别的 provider 能接手其中任何一步：它们全都跑在同一个
// Core ML 实例上。在能力不变、产物无法表达、也无人可接手的地方切开，得到的
// 不是调度自由度，是一串只能按顺序跑在同一个 provider 上的假 stage。
//
// 这与 OQ101 那条链拆开的理由**恰好互补**：那里中间一步要的是另一种能力
// （NPU），两端是通用计算，而边界上的东西（960×96 的图、480×48 的流场）都能
// 表达。所以那里该拆，这里该合到两步。
//
// ## 遮罩与时序历史住在 provider 里
//
// `warp` 产出的两张遮罩是 `blend` 的输入，但它们是 `[1,3,96,768]` 的张量，
// 不是图像面。三帧特征历史同理。所以它们是 provider 的状态，而这意味着
// **一个会话一个实例**——注册表发的是共享实例，两路共用会把两条流的历史混在
// 一起，而那不会报错，只会让某几帧的接缝跳一下。
//
// ## 两步之间有顺序，而且它是被检查的
//
// `blend` 之前必须有一次成功的 `warp`，否则它手里没有遮罩。历史只在 `blend`
// 成功之后才提交——中途失败时丢掉待定帧，而不是让下一帧拿一个半成品当历史。

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/highprecision/models.hpp"
#include "pano/recipes/highprecision/metal_post.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano::recipes::highprecision {

inline constexpr const char* kWarpModel = "highprecision.warp";
inline constexpr const char* kBlendModel = "highprecision.blend";
inline constexpr const char* kCompensatedBlendModel = "highprecision.compensated_blend";

// 生产链的两个 stage 标识。与 `kPrepareStage` 分开编号：那一步是独立验过的
// 金字塔下采样 kernel，不是这条链的一环（warp 自己做预处理，与产品的 StepA
// 一样）。
inline constexpr StageID kWarpStage{10};
inline constexpr StageID kBlendStage{11};

class HighPrecisionInference : public InferenceProviding {
public:
    // `modelRoot` 是含 NNBackbone / NNFlow / PostProcesser 三套包的目录。
    //
    // 两个计算单元策略分开给：产品对 CNN 与后处理用的**不是同一档**，而数值
    // 一致性是策略相关的——合成一个会让"这份证据是在哪种策略下取的"不可知。
    // flowUnits 只覆盖 NNFlow；未指定时沿用 cnnUnits，保留已有调用的数值策略。
  static Result<std::unique_ptr<HighPrecisionInference>>
  create(const std::string &modelRoot, std::size_t width, std::size_t height,
         CoreMlComputeUnits cnnUnits, CoreMlComputeUnits postUnits,
         std::shared_ptr<ResourceAccess> access, ResourceDomainID domain,
         bool metalPreparation = true, bool metalTensorIO = true,
         std::optional<CoreMlComputeUnits> flowUnits = std::nullopt,
         bool overlapModelPreparation = true, bool nativeMetalPost = false, bool gatherFlowResamples = false);

  ~HighPrecisionInference() override;
  using CompensatedBlend = std::function<Status(MetalPost&,
      const std::array<platforms::host::ImageSpan, 2>&, const ImageTensors&,
      std::span<std::uint8_t>, std::size_t)>;
  // Configure before submission. Only the explicit compensated-blend model uses
  // this synchronous callback; normal blend preserves its original contract.
  Status setCompensatedBlend(CompensatedBlend);

  bool supports(const InferenceRequest &request) const override;
  // 见上：这个实现有跨帧状态。注册表据此拒绝把它当共享实例注册。
  bool requiresPerSessionInstance() const noexcept override { return true; }
  Result<std::vector<ResourceLease>> submit(const InferenceRequest &request,
                                            std::span<const ImageSurface> inputs,
                                            std::span<WritableLease> outputs) override;

  bool supportsPreparation(const InferenceRequest&) const override;
  Result<std::unique_ptr<InferencePreparation>> prepare(
      const InferenceRequest&, std::span<const ImageSurface>) override;
  Result<std::vector<ResourceLease>> submitPrepared(const InferenceRequest&,
      std::span<const ImageSurface>, std::span<WritableLease>,
      std::unique_ptr<InferencePreparation>) override;

  // 已经提交成功的帧数。只在 `blend` 成功之后增长。
  std::uint64_t frameCount() const noexcept;
  // 有没有一个等着 `blend` 的待定帧。
  bool pending() const noexcept;
  // seek 或几何变化之后必须调用。
  void resetHistory() noexcept;

private:
    struct State;
    explicit HighPrecisionInference(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

// 生产链的 stage 图：warp → blend。
//
// 尺寸只接受 PostProcesser 的三套几何（见 `postGeometries()`），因为那三套就是
// 模型包本身。别的尺寸如实拒绝——补一个缩放会让模型吃到它没被训练过的几何。
Result<StageGraph> buildHighPrecisionStageGraph(
    std::size_t width, std::size_t height, bool requireAcceleration = false);

}  // namespace pano::recipes::highprecision
