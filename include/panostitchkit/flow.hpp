#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "panostitchkit/image.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/seam.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 从 PISFlowAB 构造点和 Metal 内核中恢复的产品常量。
// 它们属于算法定义，并非建议用户调节的经验参数。
inline constexpr std::size_t kDjiPisPatchSize = 8;
inline constexpr std::size_t kDjiPisPatchStride = 5;
inline constexpr std::size_t kDjiPisDefaultFlowHeight = 30;
inline constexpr std::size_t kDjiPisLargeFlowHeight = 60;
inline constexpr float kDjiPisMaskThreshold = 200.0F / 255.0F;

// 自持有的双通道浮点光流。row_stride 以 float 元素计数而不是字节；
// 每个像素交错存放（水平位移、垂直位移）。
struct FlowField {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<float> values;

    FlowFieldView view() const noexcept {
        return {values.data(), width, height, row_stride};
    }

    Status validate() const;
};

// DJI Studio 常规 PISFlowAi MNN 模型的固定张量尺寸。
inline constexpr std::size_t kDjiPisFlowAiInputWidth = 960;
inline constexpr std::size_t kDjiPisFlowAiInputHeight = 96;
inline constexpr std::size_t kDjiPisFlowAiOutputWidth = 480;
inline constexpr std::size_t kDjiPisFlowAiOutputHeight = 48;

// PISFlowAi 宿主后处理的产品常量。数值分别来自 FusionMaxFlowShader 的
// maxclip 参数、edgeProcess 构造参数以及 calFlowThreShader 的重叠下限。
inline constexpr int kDjiPisFlowAiFusionMaxClip = 7;
inline constexpr std::size_t kDjiPisFlowAiEdgeWidth = 10;
inline constexpr std::size_t kDjiPisFlowAiEdgeKernel = 5;
inline constexpr std::size_t kDjiPisFlowAiMinimumOverlap = 45;

// 模型的两路原始双向光流输出。数值仍处在 480×48 模型网格坐标系中，
// 未经过融合、平滑、边缘处理或缩放。
struct DjiPisFlowAiModelOutput {
    FlowField first_to_second;
    FlowField second_to_first;
};

// nnDownsample 产生的两套纹理：model_* 是固定 960×96 MNN 输入；
// motion_* 是从 model_* 再经同一 5×5 Gaussian render shader 得到的
// 最终光流网格图，供 prepareMotionAiShader 计算帧间运动量。为让 CPU 模型只处理
// 一种明确布局，这四张诊断图统一规范化为物理 RGBA8；BGRA8 输入不会在这里保留
// 原物理通道顺序，但逻辑 R/G/B/A 数值保持不变。
struct DjiPisFlowAiPreparedInputs {
    Image first_model;
    Image second_model;
    Image first_motion;
    Image second_motion;
};

// 无 MNN 运行时依赖的 PISFlowAi CPU 推理。两张输入必须同为固定的
// 960×96 且像素格式相同，支持 Gray8、RGB8、RGBA8 和 BGRA8。四通道输入的
// alpha 小于 129 时，
// 对应 RGB 会按 Studio 的有效性规则清零；其余输入按完全有效处理。
// RGB 输入按 R、G、B 顺序送入网络，与 Studio 的 is_bgr=true 路径一致。
Result<DjiPisFlowAiModelOutput> runDjiPisFlowAiModel(
    const ConstImageView& first,
    const ConstImageView& second);

// Studio 的 antiAliasingDownsampleNnIn + nnDownsample CPU 翻译。高度相对
// 96 大于四倍时先反复二分，末级用固定 sigma=1.5 的 5×5 核重采样；RGB
// 参与 Gaussian，alpha 只取中心线性样本，与 AIR 的非模糊 alpha 语义一致。
// filter_vertical_alpha_edges 对应默认关闭的 FilterBgraShader 产品开关。
Result<DjiPisFlowAiPreparedInputs> prepareDjiPisFlowAiInputs(
    const ConstImageView& first,
    const ConstImageView& second,
    std::size_t motion_width,
    std::size_t motion_height,
    bool filter_vertical_alpha_edges = false);

// FusionMaxFlowShader 的逐分量翻译。它会先以 maxclip 限制相反方向候选，
// 再按绝对值选择较强方向；这并不等价于简单的 (l2r-r2l)/2。
Result<FlowField> fuseDjiPisFlowAiFlows(
    const FlowFieldView& first_to_second,
    const FlowFieldView& second_to_first,
    int maxclip = kDjiPisFlowAiFusionMaxClip);

// Studio AI 路径的 MPSImageConvolution：完整 25 次累加、每项 0.04，且
// edgeMode=clamp。保留完整二维累加顺序，不改写成两次可分离滤波。
Result<FlowField> filterDjiPisFlowAiBox5x5(
    const FlowFieldView& source);

// edgeProcess 的 CPU 翻译：拼接全景右侧/左侧各 10 列，先压平中心接缝带，
// 再用 5×5 reflect-101 边界滤波并写回两端。
Result<FlowField> processDjiPisFlowAiWrapEdges(
    const FlowFieldView& source);

// calFlowThreShader 的逐列 alpha 扫描。第一张图从顶端寻找无效像素，
// 第二张图从底端寻找无效像素，结果供 AI 专用 warp 限制垂直位移。
Result<std::vector<float>> calculateDjiPisFlowAiThresholds(
    const ConstImageView& first,
    const ConstImageView& second);

struct DjiPisFlowOptions;
struct DjiBidirectionalFlow;
struct DjiPisFlowAiOptions;
struct DjiPisFlowAiResult;

// Studio prepareMotionNewShader + EMAMotionFilterNewShader 序列的可复用状态。
// 新状态复现首帧只缓存不滤波的行为，后续调用应用运动自适应 EMA。
// 改变视频流几何前必须 reset。
class DjiPisTemporalState {
public:
    struct Impl;

    DjiPisTemporalState();
    ~DjiPisTemporalState();
    DjiPisTemporalState(DjiPisTemporalState&&) noexcept;
    DjiPisTemporalState& operator=(DjiPisTemporalState&&) noexcept;
    DjiPisTemporalState(const DjiPisTemporalState&) = delete;
    DjiPisTemporalState& operator=(const DjiPisTemporalState&) = delete;

    void reset();
    bool initialized() const noexcept;

private:
    std::unique_ptr<Impl> impl_;

    friend Result<DjiBidirectionalFlow> estimateDjiPisFlow(
        const ConstImageView& first,
        const ConstImageView& second,
        DjiPisFlowOptions options,
        DjiPisTemporalState* temporal_state);
    friend Result<DjiBidirectionalFlow> estimateDjiPisFlowWithPreparedLow(
        const ConstImageView& first,
        const ConstImageView& second,
        const ConstImageView& first_low,
        const ConstImageView& second_low,
        DjiPisFlowOptions options,
        DjiPisTemporalState* temporal_state);
};

// prepareMotionAiShader + EMAMotionFilterFusedShader 的可复用状态。首帧只
// 缓存两张 motion 图和融合流；后续帧按 RGB 变化与当前垂直流自适应融合。
class DjiPisFlowAiTemporalState {
public:
    struct Impl;

    DjiPisFlowAiTemporalState();
    ~DjiPisFlowAiTemporalState();
    DjiPisFlowAiTemporalState(DjiPisFlowAiTemporalState&&) noexcept;
    DjiPisFlowAiTemporalState& operator=(
        DjiPisFlowAiTemporalState&&) noexcept;
    DjiPisFlowAiTemporalState(const DjiPisFlowAiTemporalState&) = delete;
    DjiPisFlowAiTemporalState& operator=(
        const DjiPisFlowAiTemporalState&) = delete;

    void reset();
    bool initialized() const noexcept;

private:
    std::unique_ptr<Impl> impl_;

    friend Result<FlowField> applyDjiPisFlowAiTemporalFilter(
        const ConstImageView& first_motion,
        const ConstImageView& second_motion,
        const FlowFieldView& current_fusion,
        DjiPisFlowAiTemporalState* temporal_state);
    friend Result<DjiPisFlowAiResult> estimateDjiPisFlowAi(
        const ConstImageView& first_seam,
        const ConstImageView& second_seam,
        DjiPisFlowAiOptions options,
        DjiPisFlowAiTemporalState* temporal_state);
};

// 对已经融合但尚未做 box/edgeProcess 的流应用 AI 产品时序滤波。
// motion 图必须与 current_fusion 同尺寸；状态几何变化时需先 reset。
Result<FlowField> applyDjiPisFlowAiTemporalFilter(
    const ConstImageView& first_motion,
    const ConstImageView& second_motion,
    const FlowFieldView& current_fusion,
    DjiPisFlowAiTemporalState* temporal_state);

struct DjiPisFlowOptions {
    // Studio 通常取 1，得到高 30 像素的最细光流网格和一层半分辨率金字塔；
    // 已恢复的备选值 2 使用高 60 像素网格和两层半分辨率。
    int coarsest_scale = 1;

    // RGBA/BGRA alpha 是 Studio 有效性掩码；RGB 和灰度输入视为完全有效。
    bool use_alpha_mask = true;

    // Studio 移除两路方向场边框，形成 (l2r-r2l)/2，再对该对称对齐场应用
    // 可分离 5×5 box filter。仅在数值研究和诊断时关闭。
    bool apply_product_filter = true;
};

struct DjiBidirectionalFlow {
    // 去边框并重采样到输入尺寸的方向 PIS 估计。它们是诊断场，Studio 不会把
    // 任一路直接传给 FlowResizeWithRGBAWarpFragment；分量单位为输入图像像素。
    FlowField first_to_second;
    FlowField second_to_first;

    // Studio 的 bidir_flow：(first_to_second-second_to_first)/2 后接产品
    // 5×5 滤波。这是全景 warp 使用的场，分量单位为输入图像像素。
    FlowField alignment;

    // 同三张场的产品网格版本，分量单位仍为网格像素。warp shader 采样
    // alignment_grid；两路方向网格用于诊断。
    FlowField first_to_second_grid;
    FlowField second_to_first_grid;
    FlowField alignment_grid;

    // Studio 光流网格缩放回输入前的几何尺寸。
    std::size_t computation_width = 0;
    std::size_t computation_height = 0;
    std::size_t horizontal_border = 0;

    // PISFlowAB 日志中的 flow_scale_w/flow_scale_h。产品 warp 对上图应用
    // scale_factor_h，对下图应用 scale_factor_w；每个标量都同时乘两个分量。
    float flow_scale_w = 1.0F;
    float flow_scale_h = 1.0F;
};

struct DjiPisFlowAiOptions {
    // 对 FusionMaxFlowShader 输出应用 Studio 的 MPS 5×5 卷积。
    bool apply_product_filter = true;

    // Studio 总会在 box filter 后执行 edgeProcess。仅供数值研究关闭。
    bool apply_wrap_edge_process = true;

    // 对应 PISFlowAi 对象中默认值为 false 的 FilterBgraShader 开关：开启时
    // 第一张图底部 19 行、第二张图顶部 20 行的 alpha 被清零。
    bool filter_vertical_alpha_edges = false;
};

// PISFlowAi 的宿主结果。model_output 保留固定模型网格；*_grid 是 Studio
// 执行 seam、融合、时序、box 和 edgeProcess 的产品网格；不带后缀的三张场
// 仅是按产品位移比例换算到输入 seam 尺寸的便捷诊断副本。
struct DjiPisFlowAiResult {
    DjiPisFlowAiModelOutput model_output;
    FlowField first_to_second_grid;
    FlowField second_to_first_grid;
    FlowField alignment_grid;
    FlowField first_to_second;
    FlowField second_to_first;
    FlowField alignment;

    std::size_t computation_width = 0;
    std::size_t computation_height = 0;
    float flow_scale_w = 1.0F;
    float flow_scale_h = 1.0F;

    // calFlowThreShader 为每个输入 X 列生成的垂直位移上限。
    std::vector<float> flow_thresholds;

    // 为 true 时，便捷 warp 会再次应用 FilterBgraShader 的 alpha 边界，
    // 确保推理、threshold 与最终图像采样使用同一对产品输入。
    bool filtered_vertical_alpha_edges = false;
};

// 便捷的 AI seam 光流入口：先将两张同尺寸 seam 图半像素线性缩放到模型输入，
// 再执行嵌入网络并把结果恢复到原尺寸。若已经准备好固定张量，请直接调用
// runDjiPisFlowAiModel，以避免重复缩放并获得最容易做数值对照的原始输出。
Result<DjiPisFlowAiResult> estimateDjiPisFlowAi(
    const ConstImageView& first_seam,
    const ConstImageView& second_seam,
    DjiPisFlowAiOptions options = {},
    DjiPisFlowAiTemporalState* temporal_state = nullptr);

struct DjiFlowWarpOptions {
    // FlowResizeWithRGBAWarpFragment 的精确缓冲区参数。所给光流已用完整分辨率
    // 图像像素表示时使用 1/1。
    float scale_factor_w = 1.0F;
    float scale_factor_h = 1.0F;
};

struct DjiFlowWarpedPair {
    Image upper;
    Image lower;
};

struct DjiWarpedMaskBoundaries {
    // updateSelfiStickMaskInfoShader 的输出缓冲区。
    std::vector<std::int32_t> imageL_last_valid_row;
    std::vector<std::int32_t> imageR_first_valid_row;
};

// DJI Studio 传统 PISFlowAB 路径的无依赖 CPU 重建。输入尺寸和像素格式必须
// 一致，返回位移使用原始输入的像素坐标系。
Result<DjiBidirectionalFlow> estimateDjiPisFlow(
    const ConstImageView& first,
    const ConstImageView& second,
    DjiPisFlowOptions options = {},
    DjiPisTemporalState* temporal_state = nullptr);

// 传统 calcBidirection 在 SunGlare 前生成 computation-size low 纹理，随后
// 即使 full U/D 被防眩光修改，光流仍复用原 low。该入口显式接收这两张产品
// low，跳过二次 antiAliasingDownsample；full 图仍决定位移尺度和时域状态几何。
// low 必须与 full 同为 RGBA8/BGRA8，并精确匹配 coarsest_scale 对应的网格。
Result<DjiBidirectionalFlow> estimateDjiPisFlowWithPreparedLow(
    const ConstImageView& first,
    const ConstImageView& second,
    const ConstImageView& first_low,
    const ConstImageView& second_low,
    DjiPisFlowOptions options = {},
    DjiPisTemporalState* temporal_state = nullptr);

// FlowResizeWithRGBAWarpFragment 的 CPU 翻译。光流 texture 在归一化坐标中
// 线性采样，X 跨全景边界环绕一次，Y 越界样本变为透明黑。归一化行 t 上，
// 上图在 p-tF 采样，下图在 p+(1-t)F 采样，并使用上面记录的两个产品 scale。
Result<DjiFlowWarpedPair> warpDjiFlowAlignedPair(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const FlowFieldView& upper_to_lower,
    DjiFlowWarpOptions options = {});

// 便捷重载：使用 Studio 产品分辨率的对称 alignment 网格和
// estimateDjiPisFlow 返回的精确 scale。
Result<DjiFlowWarpedPair> warpDjiFlowAlignedPair(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiBidirectionalFlow& flow);

// 8 位 PIS/MNN 代理只负责产生光流几何；本重载把该几何应用到原始 RGBA16
// upper/lower，双线性采样和输出均不经过 8 位。适合 Main10 主链，不能把
// 8 位 proxy 的像素结果升位后冒充高位深输出。
Result<Rgba16WarpedPair> warpDjiFlowAlignedPairRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const FlowFieldView& upper_to_lower,
    DjiFlowWarpOptions options = {});

Result<Rgba16WarpedPair> warpDjiFlowAlignedPairRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const DjiBidirectionalFlow& flow);

// FlowResizeWithRGBAWarpAiFragment 的 CPU 翻译。与传统 warp 相比，它会用
// flow_thresholds 分别限制上/下图的垂直位移，并严格保留 AI shader 的
// 像素中心、右边界单次环绕和 Y 越界透明规则。
Result<DjiFlowWarpedPair> warpDjiPisFlowAiAlignedPair(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const FlowFieldView& alignment,
    const std::vector<float>& flow_thresholds,
    DjiFlowWarpOptions options = {});

// 使用 estimateDjiPisFlowAi 的 alignment 与逐列 flow_thresholds。
Result<DjiFlowWarpedPair> warpDjiFlowAlignedPair(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiPisFlowAiResult& flow);

// PISFlowAi/MNN proxy 的 alignment/threshold 驱动原始 RGBA16 纹理 warp。
// filtered_vertical_alpha_edges 也在 16 位 alpha 上按产品的 19/20 行规则执行。
Result<Rgba16WarpedPair> warpDjiPisFlowAiAlignedPairRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    const DjiPisFlowAiResult& flow);

// updateSelfiStickMaskInfoShader 的精确 alpha 扫描。Studio 在无曝光补偿时
// 传 0.5，补偿后传 0.99。
Result<DjiWarpedMaskBoundaries> updateDjiWarpedMaskBoundaries(
    const ConstImageView& upper,
    const ConstImageView& lower,
    float coverage_threshold = 0.5F);

// 在 RGBA16 warp 图上扫描 0..65535 alpha，供 8 位 proxy flow 后的高位深
// SeamLinear/NovelLinear 融合使用。
Result<DjiWarpedMaskBoundaries> updateDjiWarpedMaskBoundariesRgba16(
    const ConstRgba16ImageView& upper,
    const ConstRgba16ImageView& lower,
    float coverage_threshold = 0.5F);

}  // namespace panostitchkit
