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

// framework、动态库与 metallib 必须由调用方显式传入绝对路径。Host 不搜索
// /Applications，也不会把其他版本当成替代品。model_root 非空时使用其
// canonical 精确副本，为空时使用构建期 1.1.45 资源包；随后校验所有可达的
// ordinary AI 与 NNColor CoreML/MNN 文件指纹。
struct DjiPisFlowAiSepPaths {
    std::string dual_stitcher_library;
    std::string openmcv_library;
    std::string ml_fis_library;
    std::string mnn_library;
    std::string dinfer_library;
    std::string default_metallib;
    std::string model_root;
};

struct DjiPisFlowAiSepOptions {
    DjiPisFlowAiSepPaths paths;

    // 1.1.45 中这三个产品均构造普通 PISFlowAi_Sep：
    // 00.1.0/10.1.0 -> DEVICE_TYPE 2，10.2.0 -> DEVICE_TYPE 4。
    // 53.0.0 会构造 PISFlowAiAB_Sep，因而明确拒绝。
    std::string product_version = "10.1.0";

    // seam_height_wide 是写入 setup +0x48 的裁剪前高度。两个输入纹理
    // 保持 seam_width x seam_height_wide；产品输出高度则是 crop ratio 推导的
    // core seam 高度，可通过 coreSeamHeight() 查询。
    std::size_t seam_width = 0;
    std::size_t seam_height_wide = 0;

    // compensate=true 时，getCpstFactorsResult 返回的 ext_alpha_h 与
    // edge_ext_alpha_h 最终都以 Cylinder 两眼原图高度归一化。调用方必须
    // 传入与后续 Cylinder slave/master 纹理一致的源图高度；Host 用它
    // 在推进私有 selector 前预分配 alpha 读回缓冲，并作为两个高度的业务
    // 上限。该值独立于 core seam 高度和 seam_height_wide，不能互相替代。
    std::size_t cpst_source_height = 0;

    PixelFormat pixel_format = PixelFormat::bgra8;

    // setup 和 StitcherSharedContext 都使用 float 原值计算 core 高度。
    // 注意：上游 seam extraction 另有一次 int 截断，两层不可混为同一公式。
    float crop_ratio_top = 1.0F;
    float crop_ratio_bottom = 1.0F;

    // setup +0x79；普通 PISFlowAi_Sep 的 CalcFlow selector 不读取
    // enableSG/sgGammaTex，但仍保留正式 setup 字段以锁定 ABI。
    bool sun_glare_low_level = false;

    // 两项原样写入 Stitcher Objective-C 属性。10.2.0 在 compensate=true
    // 且 low_level_color_adjust=true 时会尝试 NNColor 路径；其他情况
    // 由产品自行选择 ai_compensateWarpedSeams/普通 blend。
    bool low_level_color_adjust = false;
    bool low_level_color_blend = false;

    // true 是 DJI Studio 1.1.45 的正式路由：优先 dInfer/Core ML，失败时由
    // 产品内部回退 MNN。false 只作为版本锁定的研究入口，强制产品直接加载
    // abc023446689def0.bin；它不会被宣称为 Studio 默认行为。
    bool use_dinfer = true;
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

// GPU 原生 seam 入口的逐帧控制。ordinary PISFlowAi_Sep 已证明不读取
// enableSG/gamma，因此该最小生产入口只保留真正进入 WarpFusion 的两个开关；
// 需要完整 SG/gamma/replay 诊断时继续使用上方 CPU 产品 API。
struct DjiPisFlowAiSepMetalFrameOptions {
    bool compensate = false;
    bool use_lsc = false;
};

// GPU 原生 seam 入口只把当前 OQ101 后段真正需要的数据带回 CPU：同帧 CPST、
// 产品状态与私有最终 flow 的范围诊断。blended 像素由调用方提供的 output lease
// 持有；boundary/seam/replay/full-flow 不复制到该结果。
struct DjiPisFlowAiSepMetalResult {
    DjiPisFlowAiSepCpstPayload cylinder_cpst;
    bool has_cylinder_cpst = false;
    std::uint64_t stitch_status = 0;
    float flow_min = 0.0F;
    float flow_max = 0.0F;
    std::size_t core_seam_height = 0;
    std::size_t flow_width = 0;
    std::size_t flow_height = 0;
};

// 校验 DJI Studio 1.1.45 arm64 的 framework、直接依赖、metallib、
// ordinary AI 的 MNN 备用模型与 dInfer model_a 指纹；10.2.0 NNColor
// 启用时还同时校验其 CoreML 首选模型及 MNN fallback。ordinary model_b
// 在该版本本来就缺失，多出它反而会改变产品初始化语义，因而拒绝。
Status validateDjiPisFlowAiSep1145Resources(
    const DjiPisFlowAiSepOptions& options);

// 版本锁定的两阶段 runtime Host。initialize() 固定写入 method=1；默认
// useDInfer=true，产品先尝试 abc023476389def0.mlmodelc，失败时由产品自身
// 回退 abc023446689def0.bin。显式 use_dinfer=false 是研究入口，要求产品直接
// 使用同一资源目录中的 MNN 模型。每帧严格调用：
//
//   aiStitchCalcFlow(... RGBA32Float flow, MTLFence)
//   aiStitchWarpFusion(... flow, output, MTLFence, compensate, useLSC)
//
// flow_height 固定 48；flow_width 为产品查询值，并与
// floor(seam_width*48/core_seam_height) 相互校验。
// Host 还在进入私有 runtime 前限制已验证的 width/core/flow、Metal 2D 上限和
// NNColor 最小 960x96 core。build 26798 的 active crop 已观察到 GPU flow 越界
// 诊断，当前只开放按产品阈值判定的 non-crop。Sep 两阶段成功后状态仍可保持
// 初始化成功位 0x10；Host 以 Metal FIFO 完成、0x10 存在且 0x20/0x80 均未出现
// 作为成功边界，不再误套同步 ordinary AI 的强制 0x40 条件。
class DjiPisFlowAiSepHost {
public:
    DjiPisFlowAiSepHost();
    ~DjiPisFlowAiSepHost();

    DjiPisFlowAiSepHost(const DjiPisFlowAiSepHost&) = delete;
    DjiPisFlowAiSepHost& operator=(const DjiPisFlowAiSepHost&) = delete;
    DjiPisFlowAiSepHost(DjiPisFlowAiSepHost&&) noexcept;
    DjiPisFlowAiSepHost& operator=(DjiPisFlowAiSepHost&&) noexcept;

    Status initialize(const DjiPisFlowAiSepOptions& options);

    Result<DjiPisFlowAiSepResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        DjiPisFlowAiSepFrameOptions options = {});

    // 严格分发专用：代际检查和 stitch 在同一把锁内完成，拒绝 getter
    // 校验结束后被 reset/initialize 替换的配置。
    Result<DjiPisFlowAiSepResult> stitchAtConfigurationGeneration(
        ConstImageView upper,
        ConstImageView lower,
        std::uint64_t expected_generation,
        DjiPisFlowAiSepFrameOptions options = {});

    // GPU 原生同步入口。upper/lower/output 都是调用方持有的
    // MTLPixelFormatBGRA8Unorm lease；Host 不接管也不缓存它们。三张纹理必须来自
    // initialize() 注入私有 Stitcher 的同一 MTLDevice，并至少声明
    // ShaderRead|ShaderWrite|RenderTarget。upper/lower 几何为 W×Hwide，output 为
    // W×coreH，且 output 不得与输入别名。
    //
    // Host 在内部同一 command queue 上依次提交 CalcFlow/WarpFusion，并在返回前
    // 同步等待完成；成功后 output 可直接交给下游 Metal Cylinder。任何格式、
    // device、usage、几何或 generation 错误都在产品时序推进前失败。
    Result<DjiPisFlowAiSepMetalResult> stitchMetal(
        const MetalBgra8UnormFrame& upper,
        const MetalBgra8UnormFrame& lower,
        MetalBgra8UnormFrame& output,
        DjiPisFlowAiSepMetalFrameOptions options = {});

    Result<DjiPisFlowAiSepMetalResult>
    stitchMetalAtConfigurationGeneration(
        const MetalBgra8UnormFrame& upper,
        const MetalBgra8UnormFrame& lower,
        MetalBgra8UnormFrame& output,
        std::uint64_t expected_generation,
        DjiPisFlowAiSepMetalFrameOptions options = {});

    // DJI 1.1.45 的 resetTemporalState 没有触及 PISFlowAi_Sep 内部指针，
    // 所以本方法返回 unsupported，且不伪造 frameCount 归零。需要
    // 真正的新片段首帧时，调用 reset() 后重新 initialize()。
    Status resetTemporalState();
    void reset() noexcept;

    DjiPisFlowAiSepState state() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::uint64_t stitchStatus() const noexcept;
    std::size_t seamWidth() const noexcept;
    std::size_t seamHeightWide() const noexcept;
    std::size_t coreSeamHeight() const noexcept;
    std::size_t flowWidth() const noexcept;
    std::size_t flowHeight() const noexcept;
    PixelFormat pixelFormat() const noexcept;
    std::string productVersion() const;
    float cropRatioTop() const noexcept;
    float cropRatioBottom() const noexcept;
    bool formalUseDInfer() const noexcept;
    bool sunGlareLowLevel() const noexcept;
    bool lowLevelColorAdjust() const noexcept;
    bool lowLevelColorBlend() const noexcept;
    // 每次重置或重新初始化配置时推进；resetTemporalState() 不推进。
    std::uint64_t configurationGeneration() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // panostitchkit 命名空间
