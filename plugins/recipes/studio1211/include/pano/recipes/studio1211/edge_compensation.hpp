#pragma once

// 边缘补偿的块级链路。
//
// 与常规补偿的关键差别：这里的增益是**有符号偏移**，不是乘性增益。
// 因此中性值是 0 而不是 1，extent <= 1 时导出零偏移而不是单位增益。
//
// 本头只覆盖不需要图像视图的块级部分；需要逐像素采样的入口仍在旧实现里。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/edge_light.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::studio1211 {

// 1.2.11 intiRndShader 的一个 R32Float texel。坐标作为原生三轮 Loki
// 生成器的种子；**uint32 运算的回绕是有意的**，不是溢出缺陷。
float edgeCompensationRandomTexel(std::uint32_t x, std::uint32_t y) noexcept;

// 六个块偏移：左 Y、右 Y、左 Cr、右 Cr、左 Cb、右 Cb。
struct EdgeCompensationBlocks {
    std::array<std::vector<float>, 6> gains;
    std::vector<std::int32_t> ends;
    std::vector<std::int32_t> overlapValid;
    std::vector<std::int32_t> classes;
};

struct EdgeCompensationColumns {
    // 交错的 Y/Cr/Cb：左/右正向，左/右反向。
    std::array<std::vector<float>, 4> expanded;
    std::array<std::vector<float>, 4> filtered;
    // 与块偏移同样的六平面顺序；extent <= 1 时导出零偏移。
    std::array<std::vector<float>, 6> gains;
};

Result<EdgeCompensationColumns> extendEdgeGains(
    const EdgeCompensationBlocks& blocks, std::size_t dspWidth,
    std::size_t renderWidth, float extent);

// 以下两个例程**总是处理恰好 64 个块**——这是参考实现的固定几何，
// 不是可配置的参数。
Result<std::array<std::vector<float>, 6>> removeEdgeOutliers(
    const EdgeCompensationBlocks& blocks);

struct EdgeCompensationSpatialStatistics {
    // 64 块 × 16 个归一化 bin。
    std::array<std::vector<float>, 2> histogram;
    std::vector<std::int32_t> groups;
};

Result<std::array<std::vector<float>, 6>> smoothEdgeBlocks(
    const std::array<std::vector<float>, 6>& gains,
    const EdgeCompensationSpatialStatistics& statistics,
    float yStrength = 0.8F, float chromaStrength = 0.35F);

struct EdgeCompensationHistory {
    std::array<std::vector<float>, 2> yGains;
    std::array<std::vector<float>, 2> histogram;
    std::vector<float> similarity;
    std::vector<std::int32_t> classes;
};

struct EdgeCompensationScratch {
    std::vector<float> similarity;
    // 只清空前 64 × 16 个 word。
    std::array<std::vector<std::uint32_t>, 2> histogram;
    std::array<std::vector<std::uint32_t>, 3> columns;
};

// 先保存历史，再重置逐帧统计。不推进调用方的首帧标志。
// 校验失败时不修改任何输入。
Status refreshEdgeHistory(EdgeCompensationBlocks& blocks,
                          EdgeCompensationSpatialStatistics& statistics,
                          EdgeCompensationScratch& scratch,
                          EdgeCompensationHistory& history, bool firstFrame);

struct EdgeCompensationTemporalOptions {
    bool firstFrame = false;
    float strength = 0.8F;
    // 参考实现在回绕候选直方图下标之前会读取 overlapValid[-1]。
    // 显式的哨兵值让这次本来未定义的读取可复现。
    std::int32_t precedingOverlap = 0;
};

struct EdgeCompensationTemporalGains {
    std::array<std::vector<float>, 6> gains;
    EdgeCompensationHistory history;
};

Result<EdgeCompensationTemporalGains> smoothEdgeTemporalGains(
    const EdgeCompensationBlocks& blocks,
    const EdgeCompensationSpatialStatistics& statistics,
    const EdgeCompensationHistory& history, const std::vector<float>& peakMass,
    EdgeCompensationTemporalOptions options = {});

Result<std::array<std::vector<float>, 6>> interpolateEdgeGains(
    const EdgeCompensationBlocks& blocks,
    const EdgeCompensationSpatialStatistics& statistics,
    const std::vector<std::int32_t>& previousClasses,
    const std::vector<std::int32_t>& centers, std::size_t dspWidth);

struct EdgeCompensationPostprocessed {
    EdgeCompensationBlocks blocks;
    EdgeCompensationHistory history;
    EdgeCompensationColumns columns;
};

Result<EdgeCompensationPostprocessed> postprocessEdgeGains(
    const EdgeCompensationBlocks& blocks,
    const EdgeCompensationSpatialStatistics& statistics,
    const EdgeCompensationHistory& history,
    const std::vector<std::int32_t>& centers,
    const std::vector<float>& peakMass, std::size_t dspWidth,
    std::size_t renderWidth, float extent,
    EdgeCompensationTemporalOptions options = {});

struct EdgeCompensationAreas {
    std::vector<std::int32_t> overlapValid;
    std::vector<std::int32_t> classes;
    std::vector<std::int32_t> previousClasses;
    std::vector<float> mismatch;
};

// 64 个块结束位置，三个有符号的列计数缓冲。
// **退化的除法会在 mismatch 里产生 NaN，这是保留的行为**——参考实现如此，
// 下游据此判断该块不可用。
Result<EdgeCompensationAreas> classifyEdgeAreas(
    const std::array<std::vector<std::int32_t>, 3>& columns,
    const std::vector<std::int32_t>& ends, std::size_t dspHeight,
    float maskedThreshold = 0.3F);


// —— 这一段是 P2 第二批迁入的：边界搜索、灰度直方图统计、区域归约与增益求解，
// 以及把它们串起来的整帧入口。
//
// 它们全是**纯向量运算**，不碰图像：`EdgeMaskStatistics` 与 `EdgeLightStatistics`
// 这两个结构体在这里只作为数据形状存在，产生它们的逐像素入口属于
// `platforms/providers/host`（`collectEdgeMask` / `collectEdgeLight`）。清单里
// 一度写成"需要图像视图的逐像素入口待迁"，那条是错的——真正需要图像视图的
// `analyzeDjiEdgeCompensationImages` 在 `compensation_images.cpp`，是另一个文件。

struct EdgeGrayStatistics {
 std::array<std::vector<float>,2> histogram;
 std::vector<float> similarity,peakMass,spread;
};
Result<EdgeGrayStatistics> calculateEdgeGrayStatistics(
 const std::array<std::vector<std::int32_t>,2>& histogram);

struct EdgeBoundary {
 std::vector<std::int32_t> ends,centers,groups;
};
Result<EdgeBoundary> updateEdgeBoundary(
 const std::vector<std::int32_t>& peaks,const std::vector<std::int32_t>& previousCenters,
 std::size_t dspWidth,std::size_t blockWidth);

struct EdgeSearchedBoundary {
 std::array<std::vector<float>,4> curves; // Left forward/reverse, right forward/reverse.
 std::vector<std::int32_t> peaks;
 EdgeBoundary boundary;
 EdgeCompensationAreas areas;
};
Result<EdgeSearchedBoundary> searchEdgeBoundary(
 const std::array<std::vector<float>,4>& curves,
 const std::array<std::vector<std::int32_t>,3>& columns,
 const std::vector<std::int32_t>& previousCenters,std::size_t height,
 std::size_t blockWidth,float alpha,float maskedThreshold=0.3f);

// `EdgeMaskStatistics` 与 `EdgeLightStatistics` 两个结构体**不在这里**：产生
// 它们的逐像素入口属于 host provider（`collectEdgeMask` / `collectEdgeLight`），
// 而且其中一个还带一张 RGBA8 图像。配方这一侧只消费它们的**列统计**，所以下面
// 的入口直接收 `std::array<std::vector<...>,N>`，不引用那两个类型——否则配方就
// 会为了一个纯数据形状去依赖 provider。

// Width <= 1920, counts in [0,height]; mask is RGBA8 and only red is sampled.
// Adds initialization synchronization absent in native multi-SIMD dispatch;
// parity is validated against the original kernel with one SIMD group.

struct EdgeRegionStatistics {
 // Six planes: left Y, right Y, left Cr, right Cr, left Cb, right Cb.
 // Each plane is 64 blocks x 8 regions; values are in the native 0..255 scale.
 std::array<std::vector<float>,6> means;
 std::array<std::vector<std::int32_t>,2> valid;
};
// Reduction phase of native calcGains. Does not yet select or solve offsets.
Result<EdgeRegionStatistics> reduceEdgeLightStatistics(
 const std::array<std::vector<float>,2>& lightInfos,
 const std::vector<std::int32_t>& ends,const std::vector<std::int32_t>& overlapValid,
 const std::vector<std::int32_t>& classes,std::size_t height,std::size_t blockWidth);

struct EdgeSolverOptions {
 float differenceThreshold=10.0f,interiorThreshold=2.0f;
 // Native host flag +0xa2 (second calc boolean), not the temporal first-frame flag.
 bool disableBrightnessBoost=false;
};
struct EdgeSolved {
 EdgeCompensationBlocks blocks; // Includes gain and class mutations.
 EdgeRegionStatistics regions;
};
Result<EdgeSolved> solveEdgeGains(
 const std::array<std::vector<float>,2>& lightInfos,
 const EdgeCompensationBlocks& previous,const EdgeGrayStatistics& gray,
 const std::vector<float>& mismatch,std::size_t height,std::size_t blockWidth,
 EdgeSolverOptions options={});

struct EdgeFrameInput {
 std::array<std::vector<float>,4> curves;
 std::array<std::vector<std::int32_t>,3> columns;
 std::array<std::vector<std::int32_t>,2> histogram;
 std::array<std::vector<float>,2> lightInfos;
};
// Optional statistics collected from the same prepared image pair. The caller
// owns the values; geometry and threshold must match the consuming analyzer.
struct PreparedEdgeStatistics {
 std::size_t width=0,height=0;
 float differenceThreshold=0;
 EdgeFrameInput input;
};
struct EdgeFrameState {
 std::vector<std::int32_t> centers;
 std::array<std::vector<float>,6> gains;
 EdgeCompensationHistory history;
 bool firstFrame=true;
};
struct EdgeFrameOptions {
 std::size_t height=0,blockWidth=30,renderWidth=0;
 float curve_alpha=0,maskedThreshold=.3f,extent=2,temporal_strength=.8f;
 std::int32_t preceding_overlap=0; // Explicit native out-of-bounds predecessor.
 EdgeSolverOptions solver;
};
struct EdgeInitialization {
 EdgeFrameState state;
 EdgeFrameOptions options;
 std::size_t dspWidth=1920;
 float image_difference_threshold=.08f;
};
// CPU state and analysis defaults from the 1.2.11 constructor, for render-sized
// seam images. History is zero-initialized; native leaves its first histogram
// unspecified, skips temporal filtering on the first frame, then replaces it.
// GPU resources and input image preparation are separate operations.
Result<EdgeInitialization> initializeEdgeCompensation(
 std::size_t renderWidth,std::size_t renderHeight);

struct EdgeFrame {
 EdgeSearchedBoundary searched;
 EdgeGrayStatistics gray;
 EdgeSolved solved;
 EdgeCompensationPostprocessed postprocessed;
 EdgeFrameState next;
};
// Native CPU frame sequence after GPU statistics, with immutable caller inputs.
Result<EdgeFrame> analyzeEdgeFrame(
 const EdgeFrameInput& input,const EdgeFrameState& state,
 EdgeFrameOptions options);


// —— 整帧编排：从两张 DSP 图直接算到补偿结果 ——
//
// 它跨两层：统计收集在 host provider（`collectEdgeFrameInput` /
// `collectEdgeMask` / `collectEdgeLight`），求解在本配方。按架构这属于**配方**
// ——配方编排 stage 并使用 provider，provider 不反过来认识配方。
//
// 两条路由算出的是同一个结果，区别只在中间步骤是否融合：
//
//   fused     一次收集直接产出整帧输入。产品路径。
//   separate  分别调用遮罩收集与逐路光度收集，再自己拼起来。它的价值是每个
//             公开 kernel 都还能单独调用，便于对照单步结果。
//
// **路由由参数给出，不再读环境变量。** 旧实现用 `PSK_FUSED_EDGE_STATISTICS`
// 选路由；配方读环境变量会让同一份输入在不同 shell 下算出不同东西，而调用方
// 无从知道。诊断开关属于调用方，不属于算法。

enum class EdgeAnalysisRoute : std::uint8_t {
    // 一次收集直接产出整帧输入。产品路径。
    fused,
    // 分步收集后自己拼装。诊断用，结果与 fused 相同。
    separate,
};

Result<EdgeFrame> analyzeEdgeImages(
    const pano::platforms::host::ImageSpan& first,
    const pano::platforms::host::ImageSpan& second, const EdgeFrameState& state,
    EdgeFrameOptions options, float differenceThreshold = 0.08F,
    EdgeAnalysisRoute route = EdgeAnalysisRoute::fused);

}  // namespace pano::recipes::studio1211
