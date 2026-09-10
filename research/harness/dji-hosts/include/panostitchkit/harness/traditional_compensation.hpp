#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "panostitchkit/image.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45 非并行同步 selector 的两种传统后端。dynamic_flow
// 对应 PISFlowAB；ai_flow 对应 DEVICE_TYPE 2/4 的普通 PISFlowAi。53.0.0
// 的 AI 是独立 PISFlowAiAB，不属于本 Host。
enum class DjiTraditionalCompensationBackend : std::int32_t {
    dynamic_flow = 0,
    ai_flow = 1,
};

enum class DjiTraditionalCompensationState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

// framework、动态库与 metallib 路径均由调用方显式给出；Host 不搜索
// /Applications，也不根据当前进程猜测 DJI Studio 版本。普通 AI 或
// DEVICE_TYPE 4 NNColor 启用时，model_root 非空则使用其 canonical 精确副本，
// 为空则使用构建期版本锁定资源包；两种情况都逐文件校验 1.1.45 SHA-256。
struct DjiTraditionalCompensationPaths {
    std::string dual_stitcher_library;
    std::string openmcv_library;
    std::string ml_fis_library;
    std::string mnn_library;
    std::string dinfer_library;
    std::string default_metallib;
    std::string model_root;
};

struct DjiTraditionalCompensationOptions {
    DjiTraditionalCompensationPaths paths;
    DjiTraditionalCompensationBackend backend =
        DjiTraditionalCompensationBackend::dynamic_flow;
    std::string product_version = "10.1.0";
    std::size_t seam_width = 0;
    // 写入 setup +0x48，也是两张输入 seam 的高度。普通 AI 在 crop ratio
    // 不相等时会先得到更小的 core，再由完整 selector 拼接上下 cap；因此其
    // 最终输出高度是 2*seam_height-core，而不是输入高度或 core 高度。
    std::size_t seam_height = 0;
    PixelFormat pixel_format = PixelFormat::bgra8;

    float crop_ratio_top = 1.0F;
    float crop_ratio_bottom = 1.0F;

    // setup +0x79：传统 PISFlowAB 的低级 SunGlare 档位。普通 AI 不读取。
    bool sun_glare_low_level = false;

    // low_level_color_adjust 同时写 setup +0x7b 与公开 setter。前者会与
    // DEVICE_TYPE 4 共同决定是否创建 NNColor 资源，后者还会改变 traditional
    // dynamic Compensator 的应用阶段；漏写任意一处都不是产品行为。只有
    // 10.2.0 的完整 selector 会实际进入 NNColor 融合分支。
    bool low_level_color_adjust = false;
    bool low_level_color_blend = false;
};

struct DjiTraditionalCompensationFrameOptions {
    // 仅 dynamic_flow 读取。DJIStudio 的正式 traditional setup 把两个 mask
    // 路径固定为 nil，并逐帧传 true；本版本锁定 Host 因而只接受 true，不接受
    // SDK 外部边界、自定义 mask 或没有初始化来源的静态边界。
    bool update_dynamic_boundaries = true;

    bool compensate = false;
    bool use_lsc = false;

    // 普通 PISFlowAi（DEVICE_TYPE 2/4）保留这两个 ABI 参数但不读取；dynamic
    // 传给 PISFlowAB。gamma==nullptr 等价于 Objective-C nil。非空纹理使用
    // 与 seam 相同的 RGBA8/BGRA8 物理格式，并在结果中返回产品写回后的副本。
    bool enable_sun_glare = false;
    const ConstImageView* sun_glare_gamma = nullptr;
};

struct DjiTraditionalCompensationResult {
    Image blended;
    std::optional<Image> sun_glare_gamma;
    std::uint64_t stitch_status = 0;
    std::size_t core_seam_height = 0;
    std::size_t output_seam_height = 0;

    // 仅在 compensate=true、10.2.0 且初始化 low_level_color_adjust=true 时
    // 为 true。此时产品旁路普通 Compensator/useLSC，改由 NNColor 融合。
    bool used_nn_color_adjustment = false;
    bool used_product_compensator = false;
};

// 校验 DJI Studio 1.1.45（build 26798）arm64 的 framework、直接依赖、
// default.metallib、所需模型及 setup 契约。未知版本或混入其他版本资源时
// 明确返回 unsupported。
Status validateDjiTraditionalCompensation1145Resources(
    const DjiTraditionalCompensationOptions& options);

// 版本锁定的完整产品 runtime Host。每帧直接调用下列私有 selector 之一：
//
//   FlowStitchSeams(... isCompensate, useLSC, deviceType, ...)
//   aiStitchSeams(... isCompensate, useLSC, ...)
//
// 因而 useLSC 进入 DJI 的 EdgeCompensator，而不是 SDK 近似实现。两种 selector
// 都只在 compensate=true 时读取 useLSC；DEVICE_TYPE 4 NNColor 分支会旁路它。
// 后端含跨帧状态，同一视频应按帧序复用。dynamic_flow 可在 seek/换片段时
// 调用 resetTemporalState()；DJI 1.1.45 的同名 selector 不重置普通 PISFlowAi，
// ai_flow 必须 reset() 后用原 options 重新 initialize()。同一进程不要同时
// 初始化多个产品 MNN Host。
class DjiTraditionalCompensationHost {
public:
    DjiTraditionalCompensationHost();
    ~DjiTraditionalCompensationHost();

    DjiTraditionalCompensationHost(
        const DjiTraditionalCompensationHost&) = delete;
    DjiTraditionalCompensationHost& operator=(
        const DjiTraditionalCompensationHost&) = delete;
    DjiTraditionalCompensationHost(
        DjiTraditionalCompensationHost&&) noexcept;
    DjiTraditionalCompensationHost& operator=(
        DjiTraditionalCompensationHost&&) noexcept;

    Status initialize(const DjiTraditionalCompensationOptions& options);

    Result<DjiTraditionalCompensationResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        DjiTraditionalCompensationFrameOptions options = {});

    // 仅当 Host 的初始化配置仍属于 expected_generation 时执行。该检查与
    // stitch 共用同一把互斥锁，可供严格分发器封闭“读取配置后被 reset 或
    // 重新 initialize”的竞态；普通调用方应继续使用 stitch()。
    Result<DjiTraditionalCompensationResult> stitchAtConfigurationGeneration(
        ConstImageView upper,
        ConstImageView lower,
        std::uint64_t expected_generation,
        DjiTraditionalCompensationFrameOptions options = {});

    Status resetTemporalState();
    void reset() noexcept;

    DjiTraditionalCompensationState state() const noexcept;
    // initialize/reset 会推进配置代际；resetTemporalState 不改变它。
    std::uint64_t configurationGeneration() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::uint64_t stitchStatus() const noexcept;
    DjiTraditionalCompensationBackend backend() const noexcept;
    std::size_t seamWidth() const noexcept;
    // seamHeight() 保留为 seamHeightWide() 的兼容别名。
    std::size_t seamHeight() const noexcept;
    std::size_t seamHeightWide() const noexcept;
    std::size_t coreSeamHeight() const noexcept;
    std::size_t outputSeamHeight() const noexcept;
    PixelFormat pixelFormat() const noexcept;
    std::string productVersion() const;
    float cropRatioTop() const noexcept;
    float cropRatioBottom() const noexcept;
    bool sunGlareLowLevel() const noexcept;
    bool lowLevelColorAdjust() const noexcept;
    bool lowLevelColorBlend() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // panostitchkit 命名空间
