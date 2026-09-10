#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "panostitchkit/harness/high_precision.hpp"

namespace panostitchkit {

// HighPrecision 的补偿不属于 ml_fis C ABI。DJI Studio 1.1.45 把它实现为
// DualStitcher 中 StepA 与 StepB 之间的一组 Compensator/EdgeCompensator
// Metal pass，因此需要通过完整产品 Stitcher selector 才能保持相同行为。
enum class DjiHighPrecisionCompensationState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

// backend 复用 ml_fis Host 已锁定的二进制、模型、配置和日志路径，其中模型与
// 配置沿用 DjiHighPrecisionPaths 的显式 canonical/构建期资源包解析规则。
// 其余四项是装载 DualStitcher 所必需的同版本依赖及 shader 资源；Host 不搜索
// 安装目录。
struct DjiHighPrecisionCompensationPaths {
    DjiHighPrecisionPaths backend;
    std::string dual_stitcher_library;
    std::string openmcv_library;
    std::string mnn_library;
    std::string default_metallib;
};

struct DjiHighPrecisionCompensationOptions {
    DjiHighPrecisionCompensationPaths paths;
    std::size_t seam_width = 0;
    std::size_t seam_height = 0;

    // 原样写入 StitcherSetupInfo。产品字符串会影响 DEVICE_TYPE 以及补偿器的
    // 初始化参数；调用方必须传真实素材对应的值，不能为了通过初始化而伪造。
    std::string product = "53.0.0";
};

struct DjiHighPrecisionCompensationResult {
    DjiHighPrecisionBgraImage blended;
    std::uint64_t stitch_status = 0;
    bool compensated = false;
    bool used_lsc = false;
};

// 先解析 backend 的模型与配置目录；在 ml_fis 全量资源校验之外，再校验
// DualStitcher、openmcv2、libMNN 与 default.metallib 的 DJI Studio 1.1.45
//（build 26798）SHA-256，并确认 metallib 确实属于所提供 framework。
Status validateDjiHighPrecisionCompensation1145Resources(
    const DjiHighPrecisionCompensationOptions& options);

// 同步承载产品的完整调用链：
//
//   PISFlowHp::calcBidirection（StepA）
//     -> 可选 ai_compensateWarpedSeams(useLSC)
//     -> PISFlowHp::applyBlend（StepB）
//
// 与 DjiHighPrecisionHost 不同，本类会装载 DualStitcher 并实际运行产品 Metal
// 补偿器；不会用外部曝光增益或 CPU 近似替代。ml_fis/VPF 使用进程级状态；
// 本类与 DjiHighPrecisionHost 在同一份 PanoStitchKit 链接镜像内共用租约，
// 不得并行初始化。多个 dylib 各自静态链接本库时，应用还须跨镜像串行化。
// 其他 MNN/dInfer Host 尚无可证明的同一单例关系，不在这里扩大互斥范围。
class DjiHighPrecisionCompensationHost {
public:
    DjiHighPrecisionCompensationHost();
    ~DjiHighPrecisionCompensationHost();

    DjiHighPrecisionCompensationHost(
        const DjiHighPrecisionCompensationHost&) = delete;
    DjiHighPrecisionCompensationHost& operator=(
        const DjiHighPrecisionCompensationHost&) = delete;
    DjiHighPrecisionCompensationHost(
        DjiHighPrecisionCompensationHost&&) noexcept;
    DjiHighPrecisionCompensationHost& operator=(
        DjiHighPrecisionCompensationHost&&) noexcept;

    Status initialize(const DjiHighPrecisionCompensationOptions& options);

    // 两张输入必须是与初始化尺寸一致的物理 BGRA8。use_lsc 只有在
    // compensate=true 时才会被底层四参数 selector 读取；false+true 与
    // false+false 走同一条 StepA->StepB 控制流。DJIStudio 应用层包装器只调用
    // 固定 useLSC=false 的三参数入口；复现应用分发时必须向本方法传 false。
    // 结果中的 used_lsc 只在两个开关都为 true 时置位。
    Result<DjiHighPrecisionCompensationResult> stitch(
        const DjiHighPrecisionBgraView& first,
        const DjiHighPrecisionBgraView& second,
        bool compensate,
        bool use_lsc);

    // 严格分发专用：仅当 expected_generation 仍对应当前初始化配置时执行。
    // 代际检查与底层 stitch 共用同一把锁，避免配置 getter 与执行之间的竞态。
    Result<DjiHighPrecisionCompensationResult>
    stitchAtConfigurationGeneration(
        const DjiHighPrecisionBgraView& first,
        const DjiHighPrecisionBgraView& second,
        std::uint64_t expected_generation,
        bool compensate,
        bool use_lsc);

    void reset() noexcept;

    DjiHighPrecisionCompensationState state() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::uint64_t stitchStatus() const noexcept;
    std::size_t seamWidth() const noexcept;
    std::size_t seamHeight() const noexcept;
    // 返回初始化时写入 StitcherSetupInfo 的产品字符串；未初始化时为空。
    std::string product() const;
    // 每次重置或重新初始化配置时推进；resetTemporalState 类操作不会推进。
    std::uint64_t configurationGeneration() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // panostitchkit 命名空间
