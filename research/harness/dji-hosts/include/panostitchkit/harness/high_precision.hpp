#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45 arm64 HighPrecision 后端的产品状态值。
// -1 是本模块为“尚未初始化”增加的宿主态；0～4 与 PISFlowHp 完全一致。
enum class DjiHighPrecisionState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    image_info_failed = 2,
    step_a_failed = 3,
    step_b_failed = 4,
};

// framework、动态库与 log_root 必须由调用方显式提供绝对路径；log_root
// 还必须可写。model_root/config_root 非空时优先使用其 canonical 精确副本，
// 为空时使用构建期锁定的 DJI Studio 1.1.45 资源包。本模块不会搜索系统
// 应用目录。inference_dependency_library 对应同版本 libdInfer.dylib；先显式
// 加载它，才能解析 ml_fis 的 @rpath 依赖。
struct DjiHighPrecisionPaths {
    std::string ml_fis_library;
    std::string inference_dependency_library;
    std::string model_root;
    std::string config_root;
    std::string log_root;
};

struct DjiHighPrecisionOptions {
    DjiHighPrecisionPaths paths;
    std::size_t seam_width = 0;
    std::size_t seam_height = 0;
};

// 独立的 BGRA8 视图，避免把 image.hpp 的 rgba8 错当作物理字节顺序相同。
// 每像素四字节依次是 B、G、R、A；row_stride 允许大于紧密行宽。
struct DjiHighPrecisionBgraView {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const;
};

struct DjiHighPrecisionBgraImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint8_t> pixels;

    DjiHighPrecisionBgraView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }
};

// 先按上述规则解析 model_root/config_root，再对二进制和当前尺寸所需资源
// 逐文件执行 SHA-256 校验。只有 DJI Studio 1.1.45（build 26798）的已验证
// arm64 指纹会成功；其他平台、架构、版本或资源组合明确返回错误。
Status validateDjiHighPrecision1145Resources(
    const DjiHighPrecisionOptions& options);

// 直接承载 ml_fis C ABI 的同步 Host。类不会近似替代模型，也不执行路径搜索。
// 它对应产品 isCompensate=false 的 StepA→StepB 路径；位于两步之间的
// DualStitcher Metal 补偿器不属于 ml_fis C ABI，本模块不会猜测性补齐。
// ml_fis 使用进程级 singleton/VPF 状态，因此本类与完整补偿 Host 在同一份
// PanoStitchKit 链接镜像内共用一把租约，同时只允许一个已初始化实例；若多个
// dylib 分别静态链接本库，应用还须跨镜像串行化。单个实例也按顺序同步执行帧。
class DjiHighPrecisionHost {
public:
    DjiHighPrecisionHost();
    ~DjiHighPrecisionHost();

    DjiHighPrecisionHost(const DjiHighPrecisionHost&) = delete;
    DjiHighPrecisionHost& operator=(const DjiHighPrecisionHost&) = delete;
    DjiHighPrecisionHost(DjiHighPrecisionHost&&) noexcept;
    DjiHighPrecisionHost& operator=(DjiHighPrecisionHost&&) noexcept;

    // 初始化先校验全部指纹，再加载显式依赖与 ml_fis。C ABI Init/GetInfo
    // 失败时分别保存状态 1/2；成功后状态为 0、firstFrame 为 true。
    Status initialize(const DjiHighPrecisionOptions& options);

    // 复现 PISFlowHp 的 Host 字节阶段：把有 stride 的 BGRA8 输入逐行压紧，
    // 以同一个 first-frame flag 调用 StepA/StepB，成功 StepB 后才清除 flag。
    // StepA/StepB 失败时分别保存状态 3/4，并立即释放失效 handle。
    Result<DjiHighPrecisionBgraImage> stitch(
        const DjiHighPrecisionBgraView& first,
        const DjiHighPrecisionBgraView& second);

    // 释放 handle 和动态库并回到 uninitialized。
    void reset() noexcept;

    DjiHighPrecisionState state() const noexcept;
    bool firstFrame() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::size_t seamWidth() const noexcept;
    std::size_t seamHeight() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // panostitchkit 命名空间
