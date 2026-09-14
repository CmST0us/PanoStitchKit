#pragma once

// HighPrecision 的三个 Core ML 模型：NNBackbone、NNFlow、PostProcesser。
//
// 权重是**提取出来的数据资产**，指纹锁在这个文件里。运行时不装载任何 DJI 的
// 二进制——`no-dji-runtime` 边界检查守着这一条，而这三个模型正是那条检查最关心
// 的地方：它们是 Core ML 的包，由**系统的** Core ML 执行。
//
// ## 机制在 `platforms/providers/apple-coreml`，这里只有表
//
// 迁进来之前这三个模型各有一份近 150 行的 ObjC++，三份只在名字与形状上不同。
// 现在三份塌成三张表：资源清单（相对路径 + SHA-256）、输入张量、输出张量。
// 资源的**封装格式**由这一层给出解码器（那是 DJI Studio 1.2.11 的知识，不是
// 平台的），执行由平台层做。
//
// ## 为什么形状写死在这里
//
// 它们由权重决定，不由配置决定。写成参数会让"这个模型吃多大的张量"变成调用方
// 可以说错的事；写死在这里，模型描述对不上时 `open()` 当场失败。
//
// PostProcesser 是**三套**包（384×3840 / 600×6000 / 768×7680），各两个阶段
// （WithoutBlending 的 warp 与 OnlyBlending 的 blend）。那三个尺寸就是
// `oq101Limits().highPrecisionOutputWidths` 的三个宽度，不是巧合。

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/apple/coreml.hpp"
#include "pano/recipes/highprecision/temporal.hpp"

namespace pano::recipes::highprecision {

using platforms::apple::CoreMlComputeUnits;

// 模型的固定张量几何。
inline constexpr std::size_t kModelWidth = 768;
inline constexpr std::size_t kModelHeight = 96;
inline constexpr std::size_t kModelChannels = 3;
inline constexpr std::size_t kModelElements =
    kModelChannels * kModelHeight * kModelWidth;

// PostProcesser 支持的三套几何。**声明出来**，理由与 `oq101Limits()` 相同：
// 调用方需要在挑尺寸之前就知道有哪些合法值。
struct PostGeometry {
    std::size_t width = 0;
    std::size_t height = 0;
};
std::vector<PostGeometry> postGeometries();

// 两张归一化的 RGB [1,3,96,768] 进，四张特征出。
class BackboneModel {
public:
    static Result<std::unique_ptr<BackboneModel>> open(
        const std::string& modelRoot, CoreMlComputeUnits units);

    Result<Features> predict(const std::vector<float>& first,
                             const std::vector<float>& second) const;
    std::size_t predictionCount() const noexcept;

private:
    explicit BackboneModel(
        std::unique_ptr<platforms::apple::CoreMlModel> model);
    std::unique_ptr<platforms::apple::CoreMlModel> model_;
};

// 两张图 + 三帧历史特征 + 上一帧流场 + 迭代上下文 + 首帧标志 → 两张流场。
class FlowModel {
public:
    static Result<std::unique_ptr<FlowModel>> open(
        const std::string& modelRoot, CoreMlComputeUnits units, bool gatherResamples = false);

    Result<Flows> predict(const std::vector<float>& first,
                          const std::vector<float>& second,
                          const FlowInputs& history) const;
    Result<Flows> predict(const std::vector<float>& first, const std::vector<float>& second,
                          const FlowInputViews& history) const;
    std::size_t predictionCount() const noexcept;

private:
    explicit FlowModel(std::unique_ptr<platforms::apple::CoreMlModel> model);
    std::unique_ptr<platforms::apple::CoreMlModel> model_;
};

using ImageTensorViews = std::array<std::span<const float>, 2>;
using ImageTensors = std::array<std::vector<float>, 2>;

struct WarpOutput {
    ImageTensors images;
    ImageTensors masks;
};

// 成对的 WithoutBlending / OnlyBlending 两个包。
class PostModels {
public:
    static Result<std::unique_ptr<PostModels>> open(
        const std::string& modelRoot, std::size_t width, std::size_t height,
        CoreMlComputeUnits units);

    Result<WarpOutput> warp(const ImageTensors &images, const Flows &flows,
                            const ImageTensors &masks,
                            const platforms::apple::CoreMlOutputReader &reader = {}) const;
    Result<std::vector<float>> blend(const ImageTensors &images, const ImageTensors &masks,
                                     const platforms::apple::CoreMlOutputReader &reader = {}) const;

    Result<WarpOutput> warpViews(const ImageTensorViews &images, const Flows &flows,
                                 const ImageTensors &masks,
                                 const platforms::apple::CoreMlOutputReader &reader = {}) const;
    Result<std::vector<float>>
    blendViews(const ImageTensorViews &images, const ImageTensors &masks,
               const platforms::apple::CoreMlOutputReader &reader = {}) const;

    std::size_t width() const noexcept { return width_; }
    std::size_t height() const noexcept { return height_; }
    std::size_t predictionCount() const noexcept;

private:
    PostModels(std::unique_ptr<platforms::apple::CoreMlModel> warp,
               std::unique_ptr<platforms::apple::CoreMlModel> blend,
               std::size_t width, std::size_t height);

    std::unique_ptr<platforms::apple::CoreMlModel> warp_;
    std::unique_ptr<platforms::apple::CoreMlModel> blend_;
    std::size_t width_ = 0;
    std::size_t height_ = 0;
};

}  // namespace pano::recipes::highprecision
