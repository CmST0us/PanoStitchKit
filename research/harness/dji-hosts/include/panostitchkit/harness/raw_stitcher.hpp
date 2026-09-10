#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "panostitchkit/image.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45（build 26798）stitchType=5 的四 seam Raw AI 后端。
// 这里的职责从“已经提取好的四张 seam”开始，不包含双鱼眼原图到 seam
// 的 FisheyeToPlane/FisheyeToCylinder 上游提取与增稳变换。
enum class DjiRawStitcherState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

// framework、动态库与 metallib 路径必须由调用方显式传入绝对路径。
// model_root 非空时使用其 canonical 精确副本，为空时使用构建期 1.1.45
// 资源包；Host 校验 abc023446689def0.bin 的版本指纹，不接受派生模型。
// 该随包模型与 Raw 后端的解包协议实际不兼容；initialize 会在调用产品
// 构造器前明确返回 unsupported，避免产品内部以 `Invalid model` 直接终止
// 宿主进程。
struct DjiRawStitcherPaths {
    std::string dual_stitcher_library;
    std::string openmcv_library;
    std::string ml_fis_library;
    std::string mnn_library;
    std::string dinfer_library;
    std::string default_metallib;
    std::string model_root;
};

struct DjiRawStitcherOptions {
    DjiRawStitcherPaths paths;

    // 1.1.45 Raw 构造器只明确支持 10.1.0/10.2.0；53.0.0 会进入
    // “Only Support 101 Raw Ai”失败分支，未知字符串虽落到 type 2，也拒绝。
    std::string product_version = "10.1.0";

    // 前两张引导 seam 的物理格式固定为 BGRA8Unorm；后两张 RAW seam 的
    // 物理格式固定为 RGBA16Uint。两对几何是两个独立 setup 字段，不要求
    // 相等。
    std::size_t srgb_seam_width = 0;
    std::size_t srgb_seam_height = 0;
    std::size_t raw_seam_width = 0;
    std::size_t raw_seam_height = 0;
};

// 一张物理 RGBA16Uint seam；每像素四个 uint16，row_stride 以字节计。
// 行跨度可以大于紧密行宽，Host 会保持产品物理通道顺序，不做 RGBA/BGRA
// 交换。
struct DjiRawRgba16UintView {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const;
};

struct DjiRawRgba16UintImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint16_t> pixels;

    DjiRawRgba16UintView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }
};

struct DjiRawStitcherFrameOptions {
    // 正式 app 的 PanoContext 默认值，并由调用点逐帧原样传给 selector。
    float ev_difference = 0.0F;
    std::int32_t width_divisor = 20;
    std::int32_t height_divisor = 2;
    bool compensate = false;

    // app 会传入该 bool，但 1.1.45 Raw selector 完全不读取第二个栈参数。
    // Host 仍忠实传值；结果 used_lsc 恒为 false。
    bool use_lsc = false;
};

struct DjiRawStitcherResult {
    DjiRawRgba16UintImage stitched;
    std::uint64_t stitch_status = 0;
    bool compensated = false;
    bool used_lsc = false;
};

// 校验 framework、直接依赖、实际归属同一 framework 的 default.metallib，
// 以及原包 MNN 模型。所有文件都做 SHA-256，不接受相似版本。完整命中
// 原包后仍返回 unsupported：这是已证实的 1.1.45 Raw 模型封装缺陷诊断，
// 不是漏资源。
Status validateDjiRawStitcher1145Resources(
    const DjiRawStitcherOptions& options);

// 同步执行产品的 initWithRawStitcherInfo: 与九参数四 seam selector：
//
//   srgb_upper, srgb_lower, raw_upper, raw_lower,
//   ev_difference, width_divisor, height_divisor, compensate, use_lsc
//
// setup/selector ABI 由反汇编及隔离研究 oracle 锁定；正式 initialize 会因上述
// 原包模型缺陷安全失败，不会执行派生模型。setup 固定 method=2、BGRA8、
// crop top/bottom=1.645、MNN。产品返回纹理固定为
// raw_seam_width × raw_seam_height 的 RGBA16Uint，而不是 sRGB seam 的尺寸。
// compensate=false 走 RawNovelLinearBlendShrink；true 走 RAW 增益补偿与
// MultiBandBlendSeamLowHighFrequOpt，并要求 RAW 宽度为产品支持的 7680/15360。
// 活跃 Raw 路径不调用已编译但未引用的 EMAFilter，因此没有跨帧时域状态。
class DjiRawStitcherHost {
public:
    DjiRawStitcherHost();
    ~DjiRawStitcherHost();

    DjiRawStitcherHost(const DjiRawStitcherHost&) = delete;
    DjiRawStitcherHost& operator=(const DjiRawStitcherHost&) = delete;
    DjiRawStitcherHost(DjiRawStitcherHost&&) noexcept;
    DjiRawStitcherHost& operator=(DjiRawStitcherHost&&) noexcept;

    Status initialize(const DjiRawStitcherOptions& options);

    Result<DjiRawStitcherResult> stitch(
        ConstImageView srgb_upper,
        ConstImageView srgb_lower,
        DjiRawRgba16UintView raw_upper,
        DjiRawRgba16UintView raw_lower,
        DjiRawStitcherFrameOptions options = {});

    void reset() noexcept;

    DjiRawStitcherState state() const noexcept;
    std::uint64_t frameCount() const noexcept;
    std::uint64_t stitchStatus() const noexcept;
    std::size_t srgbSeamWidth() const noexcept;
    std::size_t srgbSeamHeight() const noexcept;
    std::size_t rawSeamWidth() const noexcept;
    std::size_t rawSeamHeight() const noexcept;
    std::string productVersion() const;
    bool hasTemporalState() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // panostitchkit 命名空间
