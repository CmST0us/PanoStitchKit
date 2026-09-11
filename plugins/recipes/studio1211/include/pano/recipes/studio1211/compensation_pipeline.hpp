#pragma once

// 传统补偿（CPST）的一帧编排。
//
// **这里只有顺序，没有算法。** 直方图采集、颜色统计两个像素核在 host provider；
// 归约、边界搜索、灰度统计、块可信度、求解与后处理都在本配方的其他文件里，
// 每一个都已逐位对照过。这个文件负责把它们按参考实现的顺序串起来，并在两处
// 做**类型转接**——那两处不是自由发挥，而是新旧分层不同的必然结果：
//
//   1. `collectHistogramStatistics()` 连比较图一起返回；归约只吃向量部分。
//      比较图接着要交给颜色统计当掩码用，所以它单独留着，不进 `CompensationHistogram`。
//   2. 颜色统计的像素核不认识"块可信度"——那是分析，由 `trustedColorBlocks()`
//      从灰度统计的 metadata 推出，再连同逐列几何一起传进去。
//
// ## 跨帧状态必须整份换出去
//
// `analyzeCompensationImages()` 不改调用方的 state，而是在结果里给出**新的**一份。
// 失败时调用方手里那份原封不动——半更新的历史比没更新更难查。

#include <array>
#include <cstddef>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"
#include "pano/recipes/studio1211/compensation_histogram.hpp"
#include "pano/recipes/studio1211/compensation_postprocess.hpp"

namespace pano::recipes::studio1211 {

struct CompensationImageState {
    std::vector<std::int32_t> centers;
    // 与 history.means 不同：这是**未经滤波**的当帧块均值，参考实现里它们
    // 存在两个不同的缓冲区里。混用会让时域滤波少一帧延迟。
    std::array<std::vector<float>, 2> currentMeans;
    CompensationHistory history;
    bool firstFrame = true;
};

struct CompensationImageOptions {
    std::size_t blockWidth = 0;
    std::size_t renderWidth = 0;
    float maskedThreshold = 0.18F;
    float validThreshold = 0.22F;
    float curveAlpha = 0.0F;
    float extent = 0.0F;
    // 构造时为 false；AI 分析那条路要置 true。
    bool includeDsp = false;
};

struct CompensationInitialization {
    CompensationImageState state;
    CompensationImageOptions options;
    std::size_t dspWidth = 1920;
    std::size_t dspHeight = 0;
};

// 参考实现构造器里那套 CPU 状态与分析配置。
//
// `extentHeight` 为 0 时用 `renderHeight` 参与 extent 的计算；给了非零值只改
// extent，**不改 DSP 几何**。extent 必须大于 1——参考实现会把非正的 cap 长度
// 当成分配尺寸，然后通过未检查的指针写进去；这里直接拒绝那种几何，而不是提供
// 一个构造不安全的入口。
Result<CompensationInitialization> initializeCompensation(
    std::size_t renderWidth, std::size_t renderHeight,
    std::size_t extentHeight = 0);

struct CompensationAnalyzedImages {
    CompensationImageState state;
    CompensationBoundary boundary;
    CompensationSolvedFrame frame;
};

// 输入是**已经准备好的 DSP 统计图**，不是原始鱼眼。
Result<CompensationAnalyzedImages> analyzeCompensationImages(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second,
    const CompensationImageState& state,
    const CompensationImageOptions& options);

}  // namespace pano::recipes::studio1211
