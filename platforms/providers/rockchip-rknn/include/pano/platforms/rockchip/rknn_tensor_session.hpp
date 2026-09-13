#pragma once

// 按名字喂张量、按名字取张量的 RKNN 会话，以及把若干段串起来的链。
//
// ## 为什么不是 `RknnInference`
//
// 那一个是 `InferenceProviding` 的适配：**图像**进、流场出，两进两出，形状由
// `ImageDescriptor` 表达。NNFlow 是 **19 进 2 出**，输入里有 192 通道的特征与 64 通道
// 的迭代上下文——`ImageDescriptor` 表达不了它们。把那个类放宽到能装这些，等于让它同时
// 承担两种契约，而"两进两出、按名字定槽位"那几条检查正是它的价值。
//
// ## 布局这一层必须在这里，不在调用方
//
// 产物里 4 维输入的 dims 是**被 permute 过的 NHWC**（`[2,192,6,48]` 存成
// `[2,6,48,192]`）。`rknn_input::fmt` 文档上说的是"buf 里的字节怎么排、转换由运行时
// 做"，但在 RK3588 / librknnrt 2.3.2 上把它填成 `RKNN_TENSOR_NCHW` 的结果是**算子收到
// 全零**，而 `rknn_inputs_set` 与 `rknn_run` 都返回 0（量过，见 behavior-baseline
// §4.6）。所以这里收**逻辑 NCHW**、自己排成 NHWC；把这件事留给调用方的代价是一张乱掉
// 的图而没有任何报错。
//
// ## 链是干什么的
//
// RKNN 2.3.2 在一件事上算错：对由 NPU 算子产出的 `[N,3,192]` fp16 张量沿轴 0 做排列，
// `N ≥ 144` 就错（`N ≤ 72` 精确，同一次排列作用在图的输入上也精确）。NNFlow 的时序
// 注意力里有四处这样的排列，所以它不能编成一个 .rknn。`scripts/models/split_nnflow.py`
// 把图在那四处切开，排列交给主机——`RknnTensorChain` 就是"按顺序跑各段、段间做那次
// 排列"这件事，manifest 是它的契约。
//
// **排列写成"块"而不是下标数组**：split+concat 产生的排列一定是若干整块的重排，
// 写成块之后 manifest 是可读的，而一个 576 项的下标数组不是。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::platforms::rockchip {

// 一路张量在产物里的样子。
struct RknnTensorInfo {
    std::string name;
    // **逻辑形状**：ONNX 声明的那个顺序（4 维时是 NCHW）。不是产物里的 dims。
    std::vector<std::size_t> shape;
    std::size_t elements = 0;
    // 产物里是不是按 NHWC 存的（4 维时才可能为真）。
    bool packedNhwc = false;
};

class RknnTensorSession {
public:
    // `maxBytes` 与 `RknnInference` 同一个理由：没有上限时一个被换成几百 MB 的文件会
    // 在读取时就 OOM，而那看起来像"模型太大"，不像"文件不对"。切开之后每段都远小于它。
    static Result<std::unique_ptr<RknnTensorSession>> open(
        const std::string& modelPath,
        std::uintmax_t maxBytes = 256U * 1024U * 1024U);

    ~RknnTensorSession();
    RknnTensorSession(const RknnTensorSession&) = delete;
    RknnTensorSession& operator=(const RknnTensorSession&) = delete;

    std::span<const RknnTensorInfo> inputs() const noexcept;
    std::span<const RknnTensorInfo> outputs() const noexcept;

    // 按名字设一路输入。`values` 是**逻辑 NCHW** 的 float32，元素数必须精确相符。
    Status setInput(std::string_view name, std::span<const float> values);
    // 跑一次。**每一路输入都必须先设过**——少设一路不会报错，只会让模型吃到上一帧
    // 或全零，所以这里如实拒绝。
    Status run();
    // 按名字取一路输出，**逻辑 NCHW** 的 float32。只在 `run()` 成功之后有效。
    Result<std::span<const float>> output(std::string_view name) const;

private:
    struct State;
    explicit RknnTensorSession(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

// 一次"把轴 0 的若干整块重排"。`blocks` 是输出顺序上的 (起始行, 行数)。
struct RknnRowPermutation {
    std::string source;
    std::string result;
    std::size_t rows = 0;
    // 每一行有多少个元素（后面所有轴的积）。
    std::size_t stride = 0;
    std::vector<std::pair<std::size_t, std::size_t>> blocks;
};

// 一次在主机上算的"对应场注意力"。
//
// **为什么它不留在 NPU 上。** 这一块是
// `flow[i] = Σ_j softmax(<X_i, Y_j>·scale)[j]·value[j] − grid[i]`，而 `value` 与 `grid`
// 是坐标常量：softmax 权重上的误差会被坐标的臂长（±47）放大成光流误差。板子实测——整块
// 留在 fp16 上，`flow_1` 最大差 **0.4046 px**（RMS 0.0947）；同一份板子产出的输入交给
// 主机按 double 算，最大差 **0.0144 px**（RMS 0.0019）。而那个光流正是用来采样相关体的，
// 相关体沿采样方向变化很快，于是 0.4 px 被放大成值上几倍均值，再经六次递归精化累积——
// 这就是整条链此前停在 0.986 的原因。见 behavior-baseline §4.6。
//
// `left` / `right` 都是 `[1, channels, rows]`，结果是 `rows × components` 个元素。
struct RknnHostAttention {
    std::string left;
    std::string right;
    std::string result;
    std::size_t rows = 0;
    std::size_t channels = 0;
    std::size_t components = 0;
    float scale = 0.0F;
    // 两个坐标常量的文件名（相对清单所在目录），各 `rows × components` 个 float32。
    std::string valueFile;
    std::string gridFile;
};

// 一条链的清单。由 `scripts/models/split_nnflow.py` 生成（`chain.txt`）。
struct RknnChainManifest {
    std::vector<std::string> segments;
    std::vector<RknnRowPermutation> permutations;
    std::vector<RknnHostAttention> attentions;
};

// 解析 `chain.txt`。格式是面向行的，见 `split_nnflow.py` 的抬头：
//
//     segment <文件名>
//     permute <源> <结果> <行数> <每行元素数> <起始> <行数> [<起始> <行数> ...]
//     attention <左> <右> <结果> <行数> <通道数> <分量数> <scale> <value 文件> <grid 文件>
//
// 空行与 `#` 开头的行忽略。**不认的行是一次失败**，不是忽略——清单少一行的后果是
// 少跑一段或少做一次排列，而那不会报错。
Result<RknnChainManifest> parseChainManifest(const std::string& text);

class RknnTensorChain {
public:
    // `directory` 是清单里那些文件所在的目录。
    static Result<std::unique_ptr<RknnTensorChain>> open(
        const std::string& manifestPath, const std::string& directory);

    ~RknnTensorChain();

    // 整条链要外部提供的张量（各段的输入里，不由任何一段或任何一次排列产生的那些）。
    std::span<const RknnTensorInfo> inputs() const noexcept;
    // 整条链的输出（最后一段的输出）。
    std::span<const RknnTensorInfo> outputs() const noexcept;

    Status setInput(std::string_view name, std::span<const float> values);
    Status run();
    Result<std::span<const float>> output(std::string_view name) const;

    // 跑过几段。诊断用：一条链跑通不区分"每段都跑了"与"少跑了一段"。
    std::size_t segmentsRun() const noexcept;

private:
    struct State;
    explicit RknnTensorChain(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::rockchip
