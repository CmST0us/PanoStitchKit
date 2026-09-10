#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/metal_rgba16f_frame.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/video_metadata.hpp"

namespace panostitchkit {

// Owning input for one-frame lookahead. An announced frame must be consumed
// next with these same textures; retaining the object preserves pool leases.
// Do not modify the announced input object or texture contents until consumed.
struct DjiOq101Main10GpuInput {
    std::size_t frame_index=0;
    MetalRgba16FloatFrame slave,master;
};

// OQ101 ordinary AI 默认使用 1.2.11 源码后端、系统 Core ML 和源码补偿。
// mnn/studio 是显式选择的旧版私有 Host 对照路径，需要 DJI Studio。
enum class DjiOq101Main10AiBackend : std::int32_t {
    mnn = 0,
    studio = 1,
    // 1.2.11 source Core ML route; explicit snapshot resource_root required.
    // GPU/P010 entries keep raw/final surfaces on GPU; source NN currently
    // keeps ordinary NN overlap images and stitched seams GPU-resident.
    source = 2,
};

// PanoRect、CPST Cylinder 与全局旋转的执行后端。metal 是默认正式路径，
// cpu 只供显式数值 oracle 使用；同一实例的帧序列中不允许切换。
enum class DjiOq101Main10ComputeBackend : std::int32_t {
    metal = 0,
    cpu = 1,
    // Linux GLES projection, cylinder and global rotation; CPU image boundary.
    // Uses native GPU arithmetic; does not promise Metal bit equivalence.
    opengl_es = 2,
};

enum class DjiOq101Main10StitcherState : std::int32_t {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

struct DjiOq101Main10StitcherOptions {
    // 单颗鱼眼的 RGBA16Float 尺寸。output_width/output_height 同时为 0 时，
    // 默认解析为 2*input_width × input_height；只给其中一项会被拒绝。
    std::size_t input_width = 0U;
    std::size_t input_height = 0U;
    std::size_t output_width = 0U;
    std::size_t output_height = 0U;

    // 1.2.11 source HighPrecision; supported panorama widths 3840/6000/7680.
    // Full native panorama parity remains under validation.
    bool high_precision = false;
    DjiOq101Main10AiBackend ai_backend =
        DjiOq101Main10AiBackend::source;
    DjiOq101Main10ComputeBackend compute_backend =
        DjiOq101Main10ComputeBackend::metal;

    // 显式 mnn/studio 后端的 framework/dylib 只从该应用包解析。
    // 仅这些旧版后端在 resource_root 为空时使用构建期 1.1.45 快照。
    // source 忽略应用包路径，要求显式指定 1.2.11 build 28782 资源根。
    std::string dji_studio_application = "/Applications/DJI Studio.app";
    std::string resource_root;
    // Required only for ordinary_inference_backend=mnn_cpu.
    std::string ordinary_mnn_model;
    // Required for rknn_fp16 or explicit experimental rknn_int8 inference.
    std::string ordinary_rknn_model;
    // Optional Linux performance tradeoff: lower resolution for the AI overlap
    // only. Final panorama dimensions and video frames are unaffected. Zero
    // retains source geometry; supported widths: 960, 1920, 3840, 7680.
    std::size_t ordinary_seam_width=0;
    // Ordinary source NN only; independent of projection/render compute_backend.
    // For Linux also select compute_backend=opengl_es.
    DjiAiInferenceBackend ordinary_inference_backend = DjiAiInferenceBackend::platform_default;
};

// initialize() 完成后可查询的已解析固定几何。该结构只描述本实例正式采用的
// 配置，不暴露私有 Host 指针，也不允许逐帧修改。
struct DjiOq101Main10StitcherConfiguration {
    // 1.2.11 RGBA16Float intermediate; independent of final panorama size.
    std::size_t cylinder_width = 0U;
    std::size_t cylinder_height = 0U;
    std::size_t input_width = 0U;
    std::size_t input_height = 0U;
    std::size_t output_width = 0U;
    std::size_t output_height = 0U;
    std::size_t mesh_width = 0U;
    std::size_t mesh_height = 0U;
    // Source video seam projection uses twice the input eye width; it is
    // independent of output_width and the fixed cylinder dimensions.
    std::size_t seam_width = 0U;
    std::size_t seam_height = 0U;
    std::size_t seam_first_row = 0U;
    std::size_t flow_width = 0U;
    std::size_t flow_height = 0U;
    // 1.2.11 source HighPrecision; supported panorama widths 3840/6000/7680.
    // Full native panorama parity remains under validation.
    bool high_precision = false;
    DjiOq101Main10AiBackend ai_backend =
        DjiOq101Main10AiBackend::source;
    DjiOq101Main10ComputeBackend compute_backend =
        DjiOq101Main10ComputeBackend::metal;
    DjiAiInferenceBackend ordinary_inference_backend = DjiAiInferenceBackend::platform_default;
};

struct DjiOq101Main10FrameDiagnostics {
    std::size_t frame_index = 0U;
    std::uint64_t parallel_stitch_status = 0U;
    std::uint64_t rolling_mesh_signature = 0U;
    double global_delta_from_first = 0.0;
    float flow_min = 0.0F;
    float flow_max = 0.0F;
    std::size_t cpst_factor_width = 0U;
    std::int32_t cpst_ext_alpha_height = 0;
    std::int32_t cpst_edge_ext_alpha_height = 0;
    bool rolling_mesh_differs_from_first = false;
    bool global_matrix_differs_from_first = false;
    // Describes the external raw/final surfaces. Source NN may bridge the
    // intermediate seam; the separate counters below report those transfers.
    bool gpu_native_input_output = false;
    std::size_t original_rgba16float_upload_count = 0U;
    std::size_t final_rgba16float_readback_count = 0U;
    std::size_t pano_bgra8_readback_count = 0U;
    std::size_t cylinder_seam_bgra8_upload_count = 0U;
    // Explicit resident-image debug reads, separate from NN/statistics tensors.
    std::size_t explicit_bgra8_readback_count = 0U;

    // 本地 D/E 算法的 Studio view 与乘入固定 Ry(-pi/2) 后真正交给最终
    // rotate shader 的矩阵。前者为 double row-major，后者为 float row-major。
    std::array<double, 9U> studio_view_matrix{};
    std::array<float, 9U> global_rotation_matrix{};
};

struct DjiOq101Main10FrameResult {
    Rgba16FloatImage panorama;
    DjiOq101Main10FrameDiagnostics diagnostics;
};

struct DjiOq101DmaBufFrameResult {
    DmaBufImage panorama;
    DjiOq101Main10FrameDiagnostics diagnostics;
    // Non-null only for submitDmaBufFrame. Wait before consuming panorama.
    std::shared_ptr<DmaBufCompletion> completion;
};

// Owns both decoder/allocation leases in OSV stream order. Announcing a frame
// retains its buffers; callers must not modify/recycle them until that frame's
// processDmaBufFrame call completes (or reset/destruction joins pending work).
struct DjiOq101Main10DmaBufInput {
    std::size_t frame_index = 0;
    DmaBufImage slave, master;
};

// 与 CPU 结果具有相同算法诊断，但最终全景保留为带资源池 lease 的 GPU
// RGBA16Float frame。调用方应在提交下一批超过池容量的帧前完成消费并释放它。
struct DjiOq101Main10GpuFrameResult {
    MetalRgba16FloatFrame panorama;
    DjiOq101Main10FrameDiagnostics diagnostics;
};

// 与 GPU RGBA 结果使用完全相同的 rolling/AI/CPST/D/E 状态推进，但最终
// Global 采样直接量化到编码器 P010 pool，不物化旋转后的 8K RGBA 纹理。
struct DjiOq101Main10GpuP010FrameResult {
    VideoToolboxPixelBuffer panorama;
    DjiOq101Main10FrameDiagnostics diagnostics;
};

// OQ101 / OQ102 ordinary Main10 的有状态 SDK 主链（保留 OQ101 API 名称）。initialize() 一次性完成 metadata
// 与 2:1 几何校验、版本资源/mask、基础相机、本地 EIS D/E、所选 NN
// 后端以及默认 Metal Session 初始化。processFrame() 只接受已经是
// RGBA16Float 的 Camera01/slave 与 Camera00/master，不包含裸流/P010 I/O 适配。
//
// 每帧严格依次执行 2400-slice rolling mesh、中央 PanoRect MRT、同一实例的
// NN 时域 seam、同帧 CPST、Cylinder 和 D/E 全局旋转。
// frame_index 必须从 0 开始与 nextFrameIndex() 完全相等；任何一次帧处理失败
// 都把实例置为 execution_failed，之后必须 reset()+initialize()，禁止继续消费
// 下一帧而让 rolling、NN、CPST 或 D/E 状态错位。
//
// 所有公开方法内部串行化。默认组合是 source+metal；CPU 或私有 Host 路由必须在
// initialize() 前通过 options 显式选择，运行中不会隐式回退或切换后端。
class DjiOq101Main10Stitcher {
public:
    DjiOq101Main10Stitcher();
    ~DjiOq101Main10Stitcher();

    DjiOq101Main10Stitcher(const DjiOq101Main10Stitcher&) = delete;
    DjiOq101Main10Stitcher& operator=(
        const DjiOq101Main10Stitcher&) = delete;
    DjiOq101Main10Stitcher(DjiOq101Main10Stitcher&&) noexcept;
    DjiOq101Main10Stitcher& operator=(
        DjiOq101Main10Stitcher&&) noexcept;

    Status initialize(
        const DjiVideoMetadata& metadata,
        const DjiOq101Main10StitcherOptions& options);

    Result<DjiOq101Main10FrameResult> processFrame(
        std::size_t frame_index,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master);
    // Linux RGA/GLES path. Matched RGBA8/NV12/NV15 inputs, RGBA8 output; raw/final
    // images remain device-resident. CPU overlap/AI transfers still occur.
    Result<DjiOq101DmaBufFrameResult> processDmaBufFrame(
        std::size_t frame_index,const DmaBufImage& slave,const DmaBufImage& master,
        const DmaBufImage& output);
    // Optional one-frame lookahead: N+1 inference overlaps N rendering. The
    // next call must consume the announced index and identical DMA leases and
    // descriptors. GLES preparation/rendering stays on the calling thread;
    // calls for a clip must use that same thread. After starting this pipeline,
    // continue through DMA entry points until reset. Errors/reset/destruction
    // join pending inference before releasing resources. Next-frame inference
    // errors surface when consumed; synchronous next-frame preparation errors
    // fail this call because its GLES resources are shared with current render.
    // A null next drains without announcing another frame.
    Result<DjiOq101DmaBufFrameResult> processDmaBufFrame(
        std::size_t frame_index,const DmaBufImage& slave,const DmaBufImage& master,
        const DmaBufImage& output,
        std::shared_ptr<const DjiOq101Main10DmaBufInput> next);

    // Same ordered algorithm/lookahead contract, but returns a completion for
    // the final GPU work. Frame leases survive until that completion signals.
    // Call completion->wait() before RGA/CPU access or input/output reuse.
    Result<DjiOq101DmaBufFrameResult> submitDmaBufFrame(
        std::size_t frame_index,const DmaBufImage& slave,const DmaBufImage& master,
        const DmaBufImage& output,
        std::shared_ptr<const DjiOq101Main10DmaBufInput> next = {});

    // Optional two-frame resident lookahead. Both announcements remain
    // immutable and must be consumed in order; repeat the still-pending N+1
    // descriptor on the following call. N+2 preparation overlaps CPU compensation;
    // it requires non-null N+1 and resident ordinary AI. Preparation failures
    // fail the current call; inference failures surface when that frame is consumed.
    // Passing null second returns to one-frame lookahead while draining in order.
    Result<DjiOq101DmaBufFrameResult> processDmaBufFrame(
        std::size_t frame_index,const DmaBufImage& slave,const DmaBufImage& master,
        const DmaBufImage& output,std::shared_ptr<const DjiOq101Main10DmaBufInput> next,
        std::shared_ptr<const DjiOq101Main10DmaBufInput> second);
    Result<DjiOq101DmaBufFrameResult> submitDmaBufFrame(
        std::size_t frame_index,const DmaBufImage& slave,const DmaBufImage& master,
        const DmaBufImage& output,std::shared_ptr<const DjiOq101Main10DmaBufInput> next,
        std::shared_ptr<const DjiOq101Main10DmaBufInput> second);

    // GPU 常驻入口。只允许 initialize(compute_backend=metal) 的实例调用；两眼
    // 必须是同一物理 Metal device 上的 RGBA16Float ShaderRead frame。PanoRect
    // 和 fused Cylinder→Global 直接消费原生纹理，最终返回 GPU frame。
    // 普通 source NN 和私有对照路径的中间 seam 保持在 GPU；高精度 source
    // 对重叠区执行两次 BGRA 读回及一次上传。两条路径都不在
    // 主链上传完整鱼眼或读回最终全景。CPST 和 flow 范围作为诊断返回。
    Result<DjiOq101Main10GpuFrameResult> processGpuFrame(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master);

    // 导出专用 GPU 常驻入口。算法与 processGpuFrame() 相同；只融合最后的
    // Global→P010 边界。p010_session 与 encoder 必须和输入使用同一 Metal
    // device，encoder 必须配置为目标尺寸的 BT.709 limited P010。
    Result<DjiOq101Main10GpuP010FrameResult>
    processGpuFrameToEncoderP010(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        MetalP010Session& p010_session,
        const VideoToolboxHevcEncoder& encoder);
    // Ordinary source NN only. Prepares the announced next frame while the
    // current frame is rendered. Errors/reset/destruction join pending work.
    Result<DjiOq101Main10GpuP010FrameResult>
    processGpuFrameToEncoderP010(std::size_t frame_index, const MetalRgba16FloatFrame &slave,
                                 const MetalRgba16FloatFrame &master, MetalP010Session &p010_session,
                                 const VideoToolboxHevcEncoder &encoder,
                                 std::shared_ptr<const DjiOq101Main10GpuInput> next);
    Result<DjiOq101Main10GpuFrameResult>
    processGpuFrame(std::size_t frame_index, const MetalRgba16FloatFrame &slave,
                    const MetalRgba16FloatFrame &master,
                    std::shared_ptr<const DjiOq101Main10GpuInput> next);
    void reset() noexcept;
    DjiOq101Main10StitcherState state() const noexcept;
    DjiOq101Main10StitcherConfiguration configuration() const noexcept;
    std::size_t nextFrameIndex() const noexcept;
    std::size_t metadataFrameCount() const noexcept;
    std::size_t rollingMeshChangedCount() const noexcept;
    std::size_t globalMatrixChangedCount() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
