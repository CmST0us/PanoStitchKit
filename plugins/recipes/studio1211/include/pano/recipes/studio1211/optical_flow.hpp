#pragma once

// 传统 PISFlowAB 光流。
//
// 它在两路重叠区上解出一张双向位移场，用来把两路对齐后再混合。与 AI 路径
// 的区别不只是"用不用模型"：这条路径的金字塔层数、边框处理与对称化方式
// 都是版本化的配方，改动等同于改成片。
//
// 光流场与图像视图都来自 host provider——像素与位移的可寻址表示属于
// provider，配方只负责怎么用它们。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/flow_field.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/seam_blend.hpp"

namespace pano::recipes::studio1211 {

// 传统 PIS 的固定几何。patch 是 8×8、步进 5，因此相邻 patch 重叠——
// 这不是笔误：重叠让位移场在 patch 边界上连续，改成不重叠会出现网格状
// 的接缝。掩码阈值 200/255 也是烘焙值。
inline constexpr std::size_t kPisPatchSize = 8;
inline constexpr std::size_t kPisPatchStride = 5;
inline constexpr std::size_t kPisDefaultFlowHeight = 30;
inline constexpr std::size_t kPisLargeFlowHeight = 60;
inline constexpr float kPisMaskThreshold = 200.0F / 255.0F;


struct BidirectionalFlow;
struct PisFlowOptions;
class PisTemporalState;

// 新状态复现首帧只缓存不滤波的行为，后续调用应用运动自适应 EMA。
// 改变视频流几何前必须 reset。
class PisTemporalState {
public:
    struct Impl;

    PisTemporalState();
    ~PisTemporalState();
    PisTemporalState(PisTemporalState&&) noexcept;
    PisTemporalState& operator=(PisTemporalState&&) noexcept;
    PisTemporalState(const PisTemporalState&) = delete;
    PisTemporalState& operator=(const PisTemporalState&) = delete;

    void reset();
    bool initialized() const noexcept;

private:
    std::unique_ptr<Impl> impl_;

    // 只开一个受控入口，而不是把每个公开函数都声明成 friend：
    // 后者的签名一改就悄悄不是 friend 了，编译器只会说"私有成员"。
    friend struct PisTemporalAccess;
};

struct PisFlowOptions {
    // Studio 通常取 1，得到高 30 像素的最细光流网格和一层半分辨率金字塔；
    // 已恢复的备选值 2 使用高 60 像素网格和两层半分辨率。
    int coarsestScale = 1;

    // RGBA/BGRA alpha 是 Studio 有效性掩码；RGB 和灰度输入视为完全有效。
    bool useAlphaMask = true;

    // Studio 移除两路方向场边框，形成 (l2r-r2l)/2，再对该对称对齐场应用
    // 可分离 5×5 box filter。仅在数值研究和诊断时关闭。
    bool applyProductFilter = true;
    // Export warps sample alignmentGrid directly. Full-size flow fields are
    // diagnostic outputs; omit their allocation/resampling in the product path.
    bool materializeDiagnosticFields = true;
};

struct BidirectionalFlow {
    // 去边框并重采样到输入尺寸的方向 PIS 估计。它们是诊断场，Studio 不会把
    // 任一路直接传给 FlowResizeWithRGBAWarpFragment；分量单位为输入图像像素。
    // materializeDiagnosticFields=false 时这三张全尺寸诊断场为空。
    platforms::host::FlowBuffer firstToSecond;
    platforms::host::FlowBuffer secondToFirst;

    // Studio 的 bidir_flow：(firstToSecond-secondToFirst)/2 后接产品
    // 5×5 滤波。这是全景 warp 使用的场，分量单位为输入图像像素。
    platforms::host::FlowBuffer alignment;

    // 同三张场的产品网格版本，分量单位仍为网格像素。warp shader 采样
    // alignmentGrid；两路方向网格用于诊断。
    platforms::host::FlowBuffer firstToSecondGrid;
    platforms::host::FlowBuffer secondToFirstGrid;
    platforms::host::FlowBuffer alignmentGrid;

    // Studio 光流网格缩放回输入前的几何尺寸。
    std::size_t computationWidth = 0;
    std::size_t computationHeight = 0;
    std::size_t horizontalBorder = 0;

    // PISFlowAB 日志中的 flowScaleW/flowScaleH。产品 warp 对上图应用
    // scaleFactorH，对下图应用 scaleFactorW；每个标量都同时乘两个分量。
    float flowScaleW = 1.0F;
    float flowScaleH = 1.0F;
};

struct FlowWarpOptions {
    // FlowResizeWithRGBAWarpFragment 的精确缓冲区参数。所给光流已用完整分辨率
    // 图像像素表示时使用 1/1。
    float scaleFactorW = 1.0F;
    float scaleFactorH = 1.0F;
};

struct FlowWarpedPair {
    platforms::host::ImageBuffer upper;
    platforms::host::ImageBuffer lower;
};

// DJI Studio 传统 PISFlowAB 路径的无依赖 CPU 重建。输入尺寸和像素格式必须
// 一致，返回位移使用原始输入的像素坐标系。
Result<BidirectionalFlow> estimatePisFlow(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second,
    PisFlowOptions options = {},
    PisTemporalState* temporalState = nullptr);

// 传统 calcBidirection 在 SunGlare 前生成 computation-size low 纹理，随后
// 即使 full U/D 被防眩光修改，光流仍复用原 low。该入口显式接收这两张产品
// low，跳过二次 antiAliasingDownsample；full 图仍决定位移尺度和时域状态几何。
// low 必须与 full 同为 RGBA8/BGRA8，并精确匹配 coarsestScale 对应的网格。
Result<BidirectionalFlow> estimatePisFlowWithPreparedLow(
    const platforms::host::ImageSpan& first,
    const platforms::host::ImageSpan& second,
    const platforms::host::ImageSpan& firstLow,
    const platforms::host::ImageSpan& secondLow,
    PisFlowOptions options = {},
    PisTemporalState* temporalState = nullptr);

// FlowResizeWithRGBAWarpFragment 的 CPU 翻译。光流 texture 在归一化坐标中
// 线性采样，X 跨全景边界环绕一次，Y 越界样本变为透明黑。归一化行 t 上，
// 上图在 p-tF 采样，下图在 p+(1-t)F 采样，并使用上面记录的两个产品 scale。
Result<FlowWarpedPair> warpFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::FlowSpan& upperToLower,
    FlowWarpOptions options = {});

// 便捷重载：使用 Studio 产品分辨率的对称 alignment 网格和
// estimatePisFlow 返回的精确 scale。
Result<FlowWarpedPair> warpFlowAlignedPair(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const BidirectionalFlow& flow);


// updateSelfiStickMaskInfoShader 的精确 alpha 扫描。Studio 在无曝光补偿时
// 传 0.5，补偿后传 0.99。
Result<platforms::host::WarpedMaskBoundaries> updateWarpedMaskBoundaries(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    float coverageThreshold = 0.5F);


}  // namespace pano::recipes::studio1211
