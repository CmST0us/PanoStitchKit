#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "panostitchkit/flow.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/metal_bgra8_frame.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45（build 26798）普通并行 AI 拼接后端的运行状态。
// 该后端是 method=1 下的 PISFlowAi_Sep，不是 product=53.0.0 使用的
// PISFlowAiAB_Sep，也不是非并行 aiStitchSeams 包装。
enum class DjiPisFlowAiSepState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};


// 正式 app 在并行路由完整 seam 宽度计算出 789×394 gamma，并创建
// MTLPixelFormatRGBA16Float/usage=7 纹理。每像素依次保存四个 IEEE
// binary16 位模式；row_stride 以字节计，可大于紧密行宽。
struct DjiPisFlowAiSepGammaView {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const;
};

struct DjiPisFlowAiSepGammaImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint16_t> pixels;

    DjiPisFlowAiSepGammaView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }
};

struct DjiPisFlowAiSepFrameOptions {
    // build 26798 的普通 PISFlowAi_Sep 实现不读这两个参数。但正式
    // app 包装仍会传递 true/false 与有/无 gamma 的四种组合，因此 Host
    // 完整保留 ABI；非空 gamma 必须是正式 789×394 RGBA16Float，并原样返回。
    bool enable_sun_glare = false;
    const DjiPisFlowAiSepGammaView* sun_glare_gamma = nullptr;

    bool compensate = false;
    bool use_lsc = false;
};

// DEVICE_TYPE 2 compensate=true 时 AiCompensateAndSeamBlendShader 使用的
// 六组只读缓冲。HOR_FACTORS 每列依次是 y/cr/cb/m_gray 四个 float；
// EdgeGains 每列依次是 y/cr/cb 三个 float。它们只在版本锁定 Host 严格
// 校验 MTLBuffer 精确长度并读回成功后才设置 valid=true。
struct DjiPisFlowAiSepCompensationReplay {
    std::vector<float> ver_alpha0;
    std::vector<float> ver_alpha1;
    std::vector<float> hor_factors0;
    std::vector<float> hor_factors1;
    std::vector<float> hor_edge_gains0;
    std::vector<float> hor_edge_gains1;
    bool valid = false;
};

// DJI Cylinder color-adjust 使用的逐帧 CPST 原始数据。DualStitcher 返回的是
// 分离的单通道 MTLBuffer；正式 app 再把它们合成 7 张一维 float 纹理：
//
//   0/1: (y, cr, cb, 0)        2: (alpha00, alpha01)
//   3:   (mean_gray00, mean_gray01)
//   4/5: (edge_y, edge_cr, edge_cb, 0)
//   6:   (edge_alpha00, edge_alpha01)
//
// factor_width 是 0/1/3/4/5 的纹理宽度；ext_alpha_h 与
// edge_ext_alpha_h 分别是 2/6 的宽度。字段名保持 getCpstFactorsResult
// 字典的原始 key，避免在 camera0/camera1 与上下 seam 之间再做隐式换序。
// edge_ext_alpha_h==0 时 DJI 字典会省略全部 edge key，对应 edge vectors
// 必须为空。valid 只会在同一帧的所有必需 key、长度和数值都校验通过后置位。
struct DjiPisFlowAiSepCpstPayload {
    std::size_t factor_width = 0;
    std::int32_t ext_alpha_h = 0;
    std::int32_t edge_ext_alpha_h = 0;

    std::vector<float> y00;
    std::vector<float> cr00;
    std::vector<float> cb00;
    std::vector<float> y01;
    std::vector<float> cr01;
    std::vector<float> cb01;
    std::vector<float> alpha00;
    std::vector<float> alpha01;
    std::vector<float> mean_gray00;
    std::vector<float> mean_gray01;

    std::vector<float> edge_y_00;
    std::vector<float> edge_cr_00;
    std::vector<float> edge_cb_00;
    std::vector<float> edge_y_01;
    std::vector<float> edge_cr_01;
    std::vector<float> edge_cb_01;
    std::vector<float> edge_alpha_00;
    std::vector<float> edge_alpha_01;

    bool valid = false;

    // 复核公开 payload 的内部尺寸与数值域；调用方仍须另外确认
    // factor_width 和两个高度标量匹配本次 Cylinder 输入几何。
    Status validate() const;
};

// 校验 Studio getter 返回的两个 CPST alpha 高度是否落在后续 Cylinder
// 源图范围内。该业务校验明确不读取 core seam 高度或 seam_height_wide；
// payload::validate() 仍只负责 payload 自身长度与数值有限性。
Status validateDjiPisFlowAiSepCpstAlphaHeights(
    std::int32_t ext_alpha_h,
    std::int32_t edge_ext_alpha_h,
    std::size_t cpst_source_height);

struct DjiPisFlowAiSepResult {
    Image blended;
    std::optional<DjiPisFlowAiSepGammaImage> sun_glare_gamma;

    // 普通 PISFlowAi_Sep 真正用于 warp 的私有对齐场与 threshold。外部
    // aiStitchCalcFlow 的 flowLr 参数在 build 26798 中只是 ABI 占位纹理，
    // 实测保持全零，绝不能拿它驱动高位深重放。这里的几何来自已经校验版本
    // 指纹的 PISFlowAi_Sep 私有资源；方向与传入的 upper/lower 相同，不执行
    // PISFlowAiAB 的 180 度旋转或上下交换。
    DjiPisFlowAiResult internal_flow;

    // WarpFusion 在无曝光补偿的 DEVICE_TYPE 2 路径中实际交给
    // NovelLinearBlendWithSeam 的三个逐列缓冲。
    DjiWarpedMaskBoundaries warped_boundaries;
    std::vector<std::int32_t> blend_seam_y;
    bool has_replay_geometry = false;

    // Studio 默认 compensate=true 时，单靠上方几何不足以重放产品像素。
    // 该 payload 与同一次 warp 的 boundary/seam_y 配套；valid=false 时禁止
    // 调用方把未补偿 RGBA16 输出冒充产品结果。
    DjiPisFlowAiSepCompensationReplay compensation_replay;
    bool has_compensated_replay = false;

    // compensate=true 时从同一帧 getCpstFactorsResult 复制的 Cylinder
    // color-adjust 数据。has_cylinder_cpst=false 时禁止复用上一帧 payload，
    // 也禁止把 colorAdjust=0 当作等价降级。
    DjiPisFlowAiSepCpstPayload cylinder_cpst;
    bool has_cylinder_cpst = false;

    std::uint64_t stitch_status = 0;
    std::size_t core_seam_height = 0;

    // 两阶段 ABI 仍要求调用方提供该尺寸的外部 RGBA32Float flowLr，
    // 但它不是上方 internal_flow 的来源。
    std::size_t flow_width = 0;
    std::size_t flow_height = 0;
};


}  // panostitchkit 命名空间
