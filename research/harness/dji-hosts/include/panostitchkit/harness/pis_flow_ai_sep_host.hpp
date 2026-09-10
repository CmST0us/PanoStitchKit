#pragma once

// DJI Studio 1.1.45 PISFlowAi_Sep 对照 Host 的接口。产品 SDK 不安装该头，
// 它只描述研究用的私有 runtime 调用与其资源指纹校验。

#include "panostitchkit/pis_flow_ai_sep.hpp"

namespace panostitchkit {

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
