#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "panostitchkit/flow.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45 中 product=53.0.0、DEVICE_TYPE=3 的独立 AI 拼接后端。
// 它不是普通 PISFlowAi 的旋转变体：产品会选用 PISFlowAiAB、专用 MNN 模型、
// SunGlarePass 和 NovelLinearBlendShrink。
enum class DjiPisFlowAiAbState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

// framework、动态库与 metallib 必须由调用方显式传入绝对路径；Host 不搜索
// /Applications。model_root 非空时使用其 canonical 精确副本，为空时使用构建期
// 1.1.45 资源包。即使固定使用 MNN，DualStitcher 的 Mach-O 装载仍要求同版本
// openmcv2、ml_fis 和 libdInfer 可解析，所以也必须逐一提供并校验。
struct DjiPisFlowAiAbPaths {
    std::string dual_stitcher_library;
    std::string openmcv_library;
    std::string ml_fis_library;
    std::string mnn_library;
    std::string dinfer_library;
    std::string default_metallib;
    std::string model_root;
};

struct DjiPisFlowAiAbOptions {
    DjiPisFlowAiAbPaths paths;
    std::size_t seam_width = 0;
    std::size_t seam_height = 0;

    // 这两个值原样写入 StitcherSetupInfo。产品用 float 计算 core seam 高度；
    // 53.0.0 正式路径使用对称比例，因而 core 高度等于输入的 wide 高度。
    // build 26798 的非对称 active crop 尚无安全产品合同，Host 会 fail-closed。
    float crop_ratio_top = 1.0F;
    float crop_ratio_bottom = 1.0F;

    // 对应 /Tmp/params.json 的低档 SunGlare kernel 上限选择；它不会把 MNN
    // 推理切换到低精度。默认 false 与 DJI Studio 主编辑路径一致。
    bool sun_glare_low_level = false;
};

// sgGammaTex 的物理格式是 MTLPixelFormatRGBA16Float，DEVICE_TYPE=3 同步路径还
// 固定要求 789×394。每像素依次保存四个 IEEE binary16 位模式；row_stride 以
// 字节计，可大于紧密行宽。产品会原地覆写该纹理，Host 在结果中返回覆写后的
// 紧密副本，便于调用方跨帧延续同一语义。
struct DjiPisFlowAiAbGammaView {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const;
};

struct DjiPisFlowAiAbGammaImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint16_t> pixels;

    DjiPisFlowAiAbGammaView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }
};

struct DjiPisFlowAiAbResult {
    Image blended;
    // 产品 PISFlowAiAB 在 180 度翻转并交换上下 seam 之后使用的最终对齐场。
    // 它已经经过真实 MNN、双向融合、视频时域状态、边缘处理和 3x3 box
    // filter；flow_thresholds 也来自同一次产品调用。调用方若要把该几何应用到
    // 高位深像素，必须同样先把原 lower/upper 各旋转 180 度并按此前后顺序送入
    // warp，融合后再把结果旋转回来，不能直接套到未翻转的两张图上。
    DjiPisFlowAiResult internal_flow;
    bool has_internal_flow = false;
    DjiPisFlowAiAbGammaImage gamma;
    bool has_gamma = false;
    std::uint64_t stitch_status = 0;
};

// 校验 DJI Studio 1.1.45（build 26798）arm64 的所有直接运行依赖、
// default.metallib，以及 model_root/abc323446689def0.bin。初始化前还会按产品
// float 舍入顺序派生 core/48 行 flow，限制 32 位公式、已审计 Metal 2D 上限与
// 已验证最小安全域。任何未知版本都明确返回 unsupported，绝不把普通
// PISFlowAi 或其他 abc* 模型当成替代品。
Status validateDjiPisFlowAiAb1145Resources(
    const DjiPisFlowAiAbOptions& options);

// 同步运行产品的 initWithStitcherInfo: + aiStitchSeams 路径。Host 固定：
// stitchMethod=1、product=53.0.0、BGRA8、MNN、isCompensate=false。
// 产品内部精确执行双输入 180° 翻转、上下换序、PISFlowAiAB、
// NovelLinearBlendShrink，再把结果 180° 翻回。补偿参数在该分支本来就不读取。
//
// PISFlowAiAB 包含 EMA 时序状态；应按视频帧顺序复用一个 Host。不同 Host 或调用
// resetTemporalState() 后的下一次调用重新成为首帧。
class DjiPisFlowAiAbHost {
public:
    DjiPisFlowAiAbHost();
    ~DjiPisFlowAiAbHost();

    DjiPisFlowAiAbHost(const DjiPisFlowAiAbHost&) = delete;
    DjiPisFlowAiAbHost& operator=(const DjiPisFlowAiAbHost&) = delete;
    DjiPisFlowAiAbHost(DjiPisFlowAiAbHost&&) noexcept;
    DjiPisFlowAiAbHost& operator=(DjiPisFlowAiAbHost&&) noexcept;

    Status initialize(const DjiPisFlowAiAbOptions& options);

    // upper/lower 必须是与初始化尺寸相同的物理 BGRA8 seam。产品允许
    // enable_sun_glare 与 gamma 的四种组合：只有 true+非空真正运行 SunGlare，
    // 此时 gamma 必须是固定的 789×394；true+空与 false+空都不运行，
    // false+非空也不运行并原样返回 gamma。所有非空 gamma 都先做内存安全校验。
    Result<DjiPisFlowAiAbResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        bool enable_sun_glare = false,
        const DjiPisFlowAiAbGammaView* gamma = nullptr);

    // 严格分发专用：代际检查和底层 stitch 在同一把锁内完成，防止 getter
    // 校验结束后 Host 被 reset/initialize 成另一组配置。
    Result<DjiPisFlowAiAbResult> stitchAtConfigurationGeneration(
        ConstImageView upper,
        ConstImageView lower,
        std::uint64_t expected_generation,
        bool enable_sun_glare = false,
        const DjiPisFlowAiAbGammaView* gamma = nullptr);

    Status resetTemporalState();
    void reset() noexcept;

    DjiPisFlowAiAbState state() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::uint64_t stitchStatus() const noexcept;
    std::size_t seamWidth() const noexcept;
    std::size_t seamHeight() const noexcept;
    float cropRatioTop() const noexcept;
    float cropRatioBottom() const noexcept;
    bool sunGlareLowLevel() const noexcept;
    // 每次重置或重新初始化配置时推进；resetTemporalState() 不推进。
    std::uint64_t configurationGeneration() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // panostitchkit 命名空间
