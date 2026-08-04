#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "panostitchkit/image.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45 中 00.1.0/10.1.0/10.2.0 并行 dynamic 路径的运行状态。
// 只有 enable_parallel_stitch 总开关开启且 mask bit 0 命中时才进入该路径；
// 产品总开关默认是 0。该路径使用 PISFlowAB_Sep，并非非并行 PISFlowAB 包装。
enum class DjiPisFlowAbSepState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

// DualStitcher 的 Mach-O 会直接装载这些依赖。所有路径必须由调用方显式给出
// 且必须是绝对路径；Host 不搜索 /Applications，也不根据当前进程猜测版本。
struct DjiPisFlowAbSepPaths {
    std::string dual_stitcher_library;
    std::string openmcv_library;
    std::string ml_fis_library;
    std::string mnn_library;
    std::string dinfer_library;
    std::string default_metallib;
    // low_level_color_adjust=true 时按正式 setup 传入；只有 10.2.0 实际构造
    // NNColor。非空路径优先解析为 canonical 精确副本，为空则使用构建期
    // 1.1.45 资源包；10.2.0 的可达 NNColor MNN 另做固定 SHA-256 校验。
    std::string model_root;
};

struct DjiPisFlowAbSepOptions {
    DjiPisFlowAbSepPaths paths;

    // 1.1.45 的并行白名单中，这三个产品都由 framework 构造 PISFlowAB_Sep。
    // 00.1.0 与 10.1.0 同为 DEVICE_TYPE 2；二进制中虽保留 PISFlow_Sep，
    // 但公开产品映射与 method=0 分发不会让 00.1.0 进入它。是否启用并行由
    // 上层的 enable_parallel_stitch 与 ParallelStitchingMask 决定。
    std::string product_version = "10.1.0";
    std::size_t seam_width = 0;
    std::size_t seam_height = 0;
    PixelFormat pixel_format = PixelFormat::bgra8;

    float crop_ratio_top = 1.0F;
    float crop_ratio_bottom = 1.0F;

    // setup +0x79：false 使用 kernel_max=8，true 使用 kernel_max=7。
    bool sun_glare_low_level = false;

    // color_adjust 同时写入 setup +0x7b 和公开 Stitcher 属性；这两处是
    // 不同字段，缺任意一处都会偏离正式 NNColor 路由。color_blend 写入对应
    // 属性。主编辑默认均为 false；开启时仍调用产品原实现，不在 SDK 内用
    // 近似颜色算法代替。
    bool low_level_color_adjust = false;
    bool low_level_color_blend = false;
};

struct DjiPisFlowAbSepFrameOptions {
    bool enable_sun_glare = false;

    // gamma==nullptr 与 Objective-C nil 一致：即使 enable=true 也不 render。
    // 非空时必须与 seam 使用相同 RGBA8/BGRA8 物理格式；产品会原地修改它，
    // Host 在结果中返回紧密副本。
    const ConstImageView* sun_glare_gamma = nullptr;

    bool compensate = false;
    bool use_lsc = false;
};

struct DjiPisFlowAbSepResult {
    Image blended;
    std::optional<Image> sun_glare_gamma;
    std::uint64_t stitch_status = 0;

    // 两阶段中间流固定为 RGBA32Float。这里记录产品实际使用的无边框网格
    // 尺寸，便于调用方和 oracle 检查 ABI；最终结果不暴露临时 GPU 纹理。
    std::size_t flow_width = 0;
    std::size_t flow_height = 0;
};

// 校验 DJI Studio 1.1.45（build 26798）arm64 的 framework、直接依赖和
// default.metallib 指纹，并校验 product/几何/格式。未知版本明确 unsupported。
Status validateDjiPisFlowAbSep1145Resources(
    const DjiPisFlowAbSepOptions& options);

// 版本锁定的产品 runtime Host。并行路由启用后，每帧严格执行产品的两阶段
// Sep 协议：
//
//   dynamicStitchCalcFlow(... RGBA32Float flow, MTLFence)
//   dynamicStitchWarpFusion(... flow, output, MTLFence, ...)
//
// 三个白名单产品固定 coarsest_scale=1，因此 flow_height=30，flow_width 使用产品的
// 32 位整数公式 floor(seam_width*30/seam_height)。PISFlowAB_Sep 含跨帧 EMA；
// 同一视频应复用 Host，seek、换片段或重启流时调用 resetTemporalState()。
// 输入、输出、flow 会在私有 runtime 前检查目标 Metal 2D 上限；10.2.0 NNColor
// 只接受不小于已有无诊断 golden 的 960x96 输入。正式 method 0 setup 的 crop
// 固定为 1.0/1.0，Host 不开放应用不存在的比例自由度。
//
// 本类只覆盖 stitch_method=0 的 PISFlowAB_Sep。并行 AI 使用 PISFlowAi_Sep，
// 具有不同流尺寸、模型和两阶段 selector，必须由独立后端处理。
class DjiPisFlowAbSepHost {
public:
    DjiPisFlowAbSepHost();
    ~DjiPisFlowAbSepHost();

    DjiPisFlowAbSepHost(const DjiPisFlowAbSepHost&) = delete;
    DjiPisFlowAbSepHost& operator=(const DjiPisFlowAbSepHost&) = delete;
    DjiPisFlowAbSepHost(DjiPisFlowAbSepHost&&) noexcept;
    DjiPisFlowAbSepHost& operator=(DjiPisFlowAbSepHost&&) noexcept;

    Status initialize(const DjiPisFlowAbSepOptions& options);

    Result<DjiPisFlowAbSepResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        DjiPisFlowAbSepFrameOptions options = {});

    // 严格分发专用：代际检查和 stitch 在同一把锁内完成，拒绝 getter
    // 校验结束后被 reset/initialize 替换的配置。
    Result<DjiPisFlowAbSepResult> stitchAtConfigurationGeneration(
        ConstImageView upper,
        ConstImageView lower,
        std::uint64_t expected_generation,
        DjiPisFlowAbSepFrameOptions options = {});

    Status resetTemporalState();
    void reset() noexcept;

    DjiPisFlowAbSepState state() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::uint64_t stitchStatus() const noexcept;
    std::size_t seamWidth() const noexcept;
    std::size_t seamHeight() const noexcept;
    PixelFormat pixelFormat() const noexcept;
    std::string productVersion() const;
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
