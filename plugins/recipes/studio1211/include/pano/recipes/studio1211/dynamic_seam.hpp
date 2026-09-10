#pragma once

// 动态接缝：掩码缩放与有状态的接缝求解。
//
// 接缝是全景图上两路交接的那条线。这里的求解器是**有状态**的：它把上一帧
// 的接缝作为代价项之一，让接缝跨帧连续。没有这一项，静止画面下接缝也会
// 在等代价的区域里来回跳。
//
// 三段纯函数（动态规划求解与两个放大）在 seam.hpp，那部分先迁的。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/flow_field.hpp"
#include "pano/recipes/studio1211/seam.hpp"

namespace pano::recipes::studio1211 {

// 双通道浮点光流。rowStride 以 float 元素而非字节计数；像素交错存为 (u,v)。

struct MaskSpan {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t rowStride = 0;

    Status validate() const;
};

// 从 Studio PISFlowAi/PISFlowAi_Sep 实例化的 FastHorizontalSeamFinder
// 中恢复的默认值。
struct DynamicSeamOptions {
    std::size_t cropY0 = 6;
    std::size_t crop_y1 = 42;  // 不含该行
    std::size_t seamWidth = 120;
    std::size_t seamHeight = 36;

    float center_weight = 0.15F;
    float bad_flow_penalty = 6.0F;
    float temporalWeight = 5.0F;
    int temporal_radius = 1;
    int bad_mask_dilation = 2;
    float stepPenalty = 0.1F;
    float invalid_cost = 1000000.0F;

    // 恢复实现中硬编码的常量。
    float gradientWeight = 3.0F;
    float vertical_flow_scale = 7.0F;
    float temporal_flow_scale = 4.0F;
    float temporal_min_weight = 0.1F;
    float temporal_tail_fraction = 0.2F;
    float bad_flow_difference_threshold = 3000.0F;
    float bad_flow_gradient_threshold = 2.0F;
    int temporal_step_limit = 1;
};

struct DynamicSeamResult {
    // seam 坐标位于输入光流网格中，且已包含 cropY0。
    std::vector<std::int32_t> seamY;
    // 动态规划使用的精确小网格代价图。
    std::vector<float> cost;
    std::size_t cost_width = 0;
    std::size_t cost_height = 0;
};

// Studio 随附 openmcv2 的 CV_8UC1/INTER_LINEAR 缩放。该入口固定复现
// 1.2.11 arm64 的 Carotene 7 位双遍路径，以及小尺寸通用路径的
// 11 位系数、分段整数舍入及末尾标量回退，供 AI seam
// 的 alpha 掩码和接缝内部裁剪共同使用。
Result<std::vector<std::uint8_t>> resizeMcvLinearMask(
    const MaskSpan& source,
    std::size_t destination_width,
    std::size_t destination_height);

// Studio 使用的精确三邻居动态规划核心。cost 是行主序 height×width 矩阵；
// 除底边前驱分支外，平局保持当前行，与 arm64 实现一致。


// Studio 的 upscale_seam_y_precise：X 方向半像素线性插值，随后 Y 方向
// 半像素缩放并最近舍入。


// 1.2.11 AI Sep render buffer: 120 input coordinates in the 48-row flow grid.
// A missing/non-120 seam fills the center row. Valid coordinates include cropY0.


class DynamicSeamFinder {
public:
    explicit DynamicSeamFinder(DynamicSeamOptions options = {});

    Result<DynamicSeamResult> compute(const platforms::host::FlowSpan& flow_upper_to_lower,
                                      const platforms::host::FlowSpan& flow_lower_to_upper,
                                      const MaskSpan& cut_mask_upper,
                                      const MaskSpan& cut_mask_lower);

    void resetTemporalState() noexcept;
    const std::vector<std::int32_t>& previousSmallSeam() const noexcept;
    Status setPreviousSmallSeam(const std::vector<std::int32_t>& seam);

private:
    DynamicSeamOptions options_;
    std::vector<std::int32_t> previous_small_seam_;
};

}  // namespace pano::recipes::studio1211
