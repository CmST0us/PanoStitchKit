#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 双通道浮点光流。row_stride 以 float 元素而非字节计数；像素交错存为 (u,v)。
struct FlowFieldView {
    const float* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const;
};

struct MaskView {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const;
};

// 从 Studio PISFlowAi/PISFlowAi_Sep 实例化的 FastHorizontalSeamFinder
// 中恢复的默认值。
struct DynamicSeamOptions {
    std::size_t crop_y0 = 6;
    std::size_t crop_y1 = 42;  // 不含该行
    std::size_t seam_width = 120;
    std::size_t seam_height = 36;

    float center_weight = 0.15F;
    float bad_flow_penalty = 6.0F;
    float temporal_weight = 5.0F;
    int temporal_radius = 1;
    int bad_mask_dilation = 2;
    float step_penalty = 0.1F;
    float invalid_cost = 1000000.0F;

    // 恢复实现中硬编码的常量。
    float gradient_weight = 3.0F;
    float vertical_flow_scale = 7.0F;
    float temporal_flow_scale = 4.0F;
    float temporal_min_weight = 0.1F;
    float temporal_tail_fraction = 0.2F;
    float bad_flow_difference_threshold = 3000.0F;
    float bad_flow_gradient_threshold = 2.0F;
    int temporal_step_limit = 1;
};

struct DynamicSeamResult {
    // seam 坐标位于输入光流网格中，且已包含 crop_y0。
    std::vector<std::int32_t> seam_y;
    // 动态规划使用的精确小网格代价图。
    std::vector<float> cost;
    std::size_t cost_width = 0;
    std::size_t cost_height = 0;
};

// Studio 随附 openmcv2 的 CV_8UC1/INTER_LINEAR 缩放。该入口固定复现
// 1.2.11 arm64 的 Carotene 7 位双遍路径，以及小尺寸通用路径的
// 11 位系数、分段整数舍入及末尾标量回退，供 AI seam
// 的 alpha 掩码和接缝内部裁剪共同使用。
Result<std::vector<std::uint8_t>> resizeDjiMcvLinearMask(
    const MaskView& source,
    std::size_t destination_width,
    std::size_t destination_height);

// Studio 使用的精确三邻居动态规划核心。cost 是行主序 height×width 矩阵；
// 除底边前驱分支外，平局保持当前行，与 arm64 实现一致。
Result<std::vector<std::int32_t>> findDjiHorizontalSeam(
    const std::vector<float>& cost,
    std::size_t width,
    std::size_t height,
    float step_penalty = 0.1F);

// Studio 的 upscale_seam_y_precise：X 方向半像素线性插值，随后 Y 方向
// 半像素缩放并最近舍入。
Result<std::vector<std::int32_t>> upscaleDjiSeamYPrecise(
    const std::vector<std::int32_t>& seam_y,
    std::size_t source_width,
    std::size_t source_height,
    std::size_t destination_width,
    std::size_t destination_height);

// 1.2.11 AI Sep render buffer: 120 input coordinates in the 48-row flow grid.
// A missing/non-120 seam fills the center row. Valid coordinates include crop_y0.
Result<std::vector<std::int32_t>> upscaleDjiAiSeamToBuffer(
    const std::vector<std::int32_t>& seam_y,
    std::size_t destination_width, std::size_t destination_height);

class DjiDynamicSeamFinder {
public:
    explicit DjiDynamicSeamFinder(DynamicSeamOptions options = {});

    Result<DynamicSeamResult> compute(const FlowFieldView& flow_upper_to_lower,
                                      const FlowFieldView& flow_lower_to_upper,
                                      const MaskView& cut_mask_upper,
                                      const MaskView& cut_mask_lower);

    void resetTemporalState() noexcept;
    const std::vector<std::int32_t>& previousSmallSeam() const noexcept;
    Status setPreviousSmallSeam(const std::vector<std::int32_t>& seam);

private:
    DynamicSeamOptions options_;
    std::vector<std::int32_t> previous_small_seam_;
};

}  // namespace panostitchkit
