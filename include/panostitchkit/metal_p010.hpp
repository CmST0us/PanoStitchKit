#pragma once

#include <memory>
#include <string>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/metal_rgba16f_frame.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace panostitchkit {

// Metal P010 转换会话的生命周期。execution_failed 表示某次 GPU 提交或等待
// 失败；会话会 fail closed，调用 reset() 后才能重新初始化，绝不静默切回 CPU。
enum class MetalP010SessionState {
    uninitialized,
    ready,
    initialization_failed,
    execution_failed,
};

// P010 会话的两个独立 RGBA16Float staging 槽统计。解码与编码尺寸通常不同：
// OQ101 是双路 3840x3840 解码、一路 7680x3840 编码。分槽缓存可避免每帧在
// 112.5 MiB 与 225 MiB 之间反复释放、重新分配 buffer-backed texture。
struct MetalP010StagingCacheInfo {
    std::size_t decode_width = 0U;
    std::size_t decode_height = 0U;
    std::size_t decode_bytes = 0U;
    std::size_t decode_allocation_count = 0U;
    std::size_t encode_width = 0U;
    std::size_t encode_height = 0U;
    std::size_t encode_bytes = 0U;
    std::size_t encode_allocation_count = 0U;
};

// GPU-native 主链的有界池与传输计数。gpu_decode_pool_capacity 默认 4，可配置为 4/6/8，
// 使当前双目输入和下一帧双目预取能同时持有 lease；池满时入口直接失败，
// 不逐帧临时扩容。cpu_* 只统计显式兼容 API 的 CPU 物化/上传，新 GPU 入口
// 成功时这两个计数必须保持不变。
struct MetalP010GpuInteropInfo {
    std::size_t gpu_decode_pool_capacity = 0U;
    std::size_t gpu_decode_pool_width = 0U;
    std::size_t gpu_decode_pool_height = 0U;
    std::size_t gpu_decode_pool_allocated_slots = 0U;
    std::size_t gpu_decode_pool_leased_slots = 0U;
    std::size_t gpu_decode_pool_allocation_count = 0U;
    std::size_t gpu_decode_count = 0U;
    std::size_t gpu_encode_count = 0U;
    std::size_t global_rotation_p010_encode_count = 0U;
    std::size_t encoder_pixel_buffer_allocation_count = 0U;
    std::size_t cpu_readback_count = 0U;
    std::size_t cpu_upload_count = 0U;
};

// Apple 原生 P010 <-> RGBA16Float 转换会话。
//
// 数值契约与 p010_bt709.hpp 的 CPU oracle 完全相同：
// - 只接受 BT.709 primaries / transfer / NCL matrix 的 video-range P010；
// - P010 有效 10 位位于 uint16_t 高 10 位，解码忽略低 6 位，编码清零低 6 位；
// - CbCr 按 4:2:0 交错平面解释，解码复制到 2x2，编码在未量化域做 2x2 平均；
// - RGBA16Float 保存 BT.709 非线性 R'G'B'，不执行 OETF/EOTF。
//
// P010 plane 直接由 CVMetalTextureCache 映射为 R16Unorm/RG16Unorm。解码入口
// 仅在最终 readback 时复制 GPU RGBA；编码入口只从传入编码器自己的 pixel buffer
// pool 取 P010 目标，返回对象可直接交给 VideoToolboxHevcEncoder::encode 原生重载。
// 任一 Metal/CVMetalTextureCache/格式检查失败都会显式返回错误，不提供 CPU fallback。
class MetalP010Session {
public:
    MetalP010Session();
    ~MetalP010Session();
    MetalP010Session(MetalP010Session&&) noexcept;
    MetalP010Session& operator=(MetalP010Session&&) noexcept;
    MetalP010Session(const MetalP010Session&) = delete;
    MetalP010Session& operator=(const MetalP010Session&) = delete;

    // 创建默认 Metal device、command queue、CVMetalTextureCache，并从内嵌 MSL
    // 编译两个 compute pipeline。重复调用 ready 会话是幂等的。
    Status initialize();
    // Configure before the first GPU decode allocation, or after reset. A
    // six-slot pool supports current, AI-lookahead and decoded-next stereo pairs.
    Status setGpuDecodePoolCapacity(std::size_t capacity);

    // 释放所有 GPU/cache 资源并回到 uninitialized。reset 后可再次 initialize。
    void reset() noexcept;

    MetalP010SessionState state() const noexcept;
    std::string deviceName() const;

    // 返回独立 decode/encode staging 缓存的当前尺寸与成功分配次数。主要用于
    // 性能诊断和防回归；不会暴露或延长底层 Metal 对象生命周期。
    MetalP010StagingCacheInfo stagingCacheInfo() const;

    // 返回 GPU-native 资源池、提交次数与 CPU 边界计数。reset() 清零。
    MetalP010GpuInteropInfo gpuInteropInfo() const;

    // 直接把解码器 P010 IOSurface 转成有 lease 的 GPU RGBA16Float 私有纹理。
    // 会话维护固定双槽池；两眼可同时存活，第三个未释放请求会 fail closed。
    Result<MetalRgba16FloatFrame>
    convertP010Bt709LimitedToGpuRgba16Float(
        const VideoToolboxPixelBuffer& input);

    // 直接读取同一 Metal device 上的 RGBA16Float 纹理并写入 encoder pool P010。
    // 不上传、读回或映射 RGBA CPU 数据；尺寸/格式/usage/device 任一不匹配均拒绝。
    Result<VideoToolboxPixelBuffer>
    convertGpuRgba16FloatToEncoderP010(
        const MetalRgba16FloatFrame& input,
        const VideoToolboxHevcEncoder& encoder);

    // 先执行 1.2.11 源码 AIR 全局旋转光栅，再执行 BT.709 limited P010
    // 量化。RGBA16Float 中间纹理由会话复用且保持 GPU 驻留；两阶段之间
    // 不读回、上传或映射 CPU 像素。与独立旋转和 P010 转换逐码值一致。
    Result<VideoToolboxPixelBuffer>
    convertGlobalRotationGpuRgba16FloatToEncoderP010(
        const MetalRgba16FloatFrame& input,
        const DjiEisGlobalRotation3& row_major_rotation,
        std::size_t output_width,
        std::size_t output_height,
        const VideoToolboxHevcEncoder& encoder);

    // 直接读取 VideoToolbox/CVPixelBuffer 的两个 P010 plane，在 GPU 上转换后把
    // RGBA16Float 位型读回紧密排列的 CPU 图像。输入必须是偶数尺寸、两平面、
    // video-range P010，并携带完整且一致的 BT.709 色彩附件。
    Result<Rgba16FloatImage> readP010Bt709LimitedToRgba16Float(
        const VideoToolboxPixelBuffer& input);

    // 把 CPU RGBA16Float 上传到 Metal，转换并直接写入 encoder 自己的 P010
    // CVPixelBufferPool。encoder 必须配置为同尺寸、BT.709、P010 video-range；
    // 返回缓冲没有 CPU 中转，可直接作为 encode(native) 的输入。
    Result<VideoToolboxPixelBuffer> convertRgba16FloatToEncoderP010(
        ConstRgba16FloatImageView input,
        const VideoToolboxHevcEncoder& encoder);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
