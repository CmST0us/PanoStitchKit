#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/p010_bt709.hpp"
#include "panostitchkit/dma_buf_image.hpp"
#include "panostitchkit/gpu_bgra8_frame.hpp"
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "panostitchkit/edge_compensation.hpp"

namespace panostitchkit {

// 跨平台 GPU 计算后端。MetalGpuSession 仍是 Apple arm64 上的正式零拷贝链路，
// 保留 GPU-native 纹理租约与 MRT 语义；本接口覆盖 CPU 边界上的三个几何数值
// stage，以及 P010 到 PanoRect 的 GPU 内部衔接，让 Linux/Android 等平台
// 也能把同一段几何与颜色数学放到 GPU 执行。
//
// 三个 stage 的数值契约与 CPU 参考实现完全一致：
//   - renderGlobalRotationRgba16Float  ↔ renderDjiOsmo360GlobalRotationRgba16Float
//   - renderCpstCylinderRgba16Float    ↔ renderDjiEisCpuCylinderRgba16Float
//   - renderPanoRectBgra8Rows          ↔ renderDjiPanoRectCpuMeshBgra8Rows
// GPU 的采样器插值与 half 收窄由驱动实现，因此结果与 CPU 参考在数值上等价、
// 但不保证逐位相等；调用方若需要位级可复现，必须继续使用 CPU 入口。
//
// 本接口不做隐式 CPU 回退：后端不可用、着色器编译失败或执行失败都原样返回
// 错误，需要回退时由调用方显式调用对应的 CPU 函数。

enum class GpuComputeBackend : int {
    // 按可用性优先 opengl_es，再尝试 cuda。Apple Metal 使用独立的
    // MetalGpuSession，不由此枚举或 automatic 选择。
    automatic = 0,
    opengl_es = 1,
    cuda = 2,
};

enum class GpuComputeSessionState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

struct GpuComputeDeviceInfo {
    GpuComputeBackend backend = GpuComputeBackend::automatic;
    // 后端报告的设备/渲染器名称，例如 "llvmpipe (LLVM 20.1.2, 256 bits)"
    // 或 "NVIDIA GeForce RTX 4090"。
    std::string device_name;
    // 后端 API 版本串，例如 "OpenGL ES 3.2 Mesa 25.2.8" 或 "CUDA 12.4"。
    std::string api_version;
    // 该后端是否由软件光栅化/仿真实现。llvmpipe、swiftshader 等会置 true，
    // 调用方可据此拒绝把它当作硬件加速链路使用。
    bool software_rasterizer = false;
    std::size_t max_texture_size = 0U;
};

struct GpuComputeTransferCounters {
    std::size_t pano_bgra8_readback_count=0;
    std::size_t cylinder_seam_bgra8_upload_count=0;
    std::size_t explicit_bgra8_readback_count=0;
};
struct GpuAiOverlap {
    DjiWarpedMaskBoundaries boundaries;
    DjiAiCompensationRenderFrame compensation;
    GpuBgra8Frame image;
};
// Warped pixels stay in leased session textures while the small statistics
// images can be analyzed independently on a CPU worker. Preparing another
// PanoRect/NN input never overwrites these textures. Reset invalidates them.
struct GpuAiOverlapPreparation {
    std::array<GpuBgra8Frame,2> warped;
    DjiWarpedMaskBoundaries boundaries;
    std::array<Image,2> statistics;
    std::optional<DjiPreparedEdgeStatistics> edge_statistics;
    std::optional<DjiPreparedOrdinaryStatistics> ordinary_statistics;
};
struct GpuAiStatisticsRequest {
    std::size_t width=0,height=0,roi_height=0;
    std::optional<float> edge_difference_threshold;
    std::optional<std::array<float,2>> ordinary_thresholds;
    // False permits omission only when both compensators have precomputed
    // inputs. Otherwise both owned CPU images remain available for analysis.
    bool retain_images=true;
    static GpuAiStatisticsRequest forAnalyzer(const DjiAiCompensationAnalyzer& analyzer) {
        return {analyzer.statisticsWidth(),analyzer.statisticsHeight(),analyzer.roiHeight(),
            analyzer.edgeDifferenceThreshold(),analyzer.ordinaryDifferenceThresholds(),false};
    }
};

// 枚举当前进程可用的 GPU 计算后端。不会创建长期资源：每个候选后端只做一次
// 设备探测后立即释放。没有任何可用后端时返回空 vector 而不是错误。
Result<std::vector<GpuComputeDeviceInfo>> queryGpuComputeBackends();

// PanoRect 的两张 BGRA8 输出，与 DjiPanoRectBgra8Pair 语义一致：
// upper 对应 camera 1/slave，lower 对应 camera 0/master。

class GpuComputeSession {
public:
    GpuComputeSession();
    ~GpuComputeSession();

    GpuComputeSession(const GpuComputeSession&) = delete;
    GpuComputeSession& operator=(const GpuComputeSession&) = delete;
    GpuComputeSession(GpuComputeSession&&) noexcept;
    GpuComputeSession& operator=(GpuComputeSession&&) noexcept;

    // 建立后端上下文并编译三个 stage 的着色器/kernel。已经 ready 时是幂等
    // 操作；失败后可先 reset() 再重试或换一个显式 backend。
    Status initialize(GpuComputeBackend backend = GpuComputeBackend::automatic);
    void reset() noexcept;

    GpuComputeSessionState state() const noexcept;
    // 未初始化时 backend 为 automatic、名称为空。
    GpuComputeDeviceInfo deviceInfo() const;
    // Counts the named full overlap transfers, not NN/statistics small images.
    GpuComputeTransferCounters transferCounters() const;
    void resetTransferCounters() noexcept;

    // 后置全局旋转。输入输出都是 RGBA16Float；output_width/height 为 0 时
    // 沿用输入尺寸。矩阵必须是有限且非退化的行主序 3x3。
    Result<Rgba16FloatImage> renderGlobalRotationRgba16Float(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& row_major_rotation,
        std::size_t output_width = 0U,
        std::size_t output_height = 0U);

    // colorAdjust=1 的 Cylinder stage。两眼原图为 RGBA16Float，中央 seam 为
    // 物理 BGRA8，输出为 RGBA16Float。cpst 必须是同一帧完整 payload；
    // valid=false 或任一组残缺都会失败闭合，绝不静默降级到 colorAdjust=0。
    Result<Rgba16FloatImage> renderCpstCylinderRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView color_texture_0_slave,
        ConstRgba16FloatImageView color_texture_1_master,
        ConstImageView stitched_seam_bgra8,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options = {});

    // ordinary PanoRect 中央行 MRT。只为请求行分配和光栅化，但 viewport 仍
    // 使用完整 output_height，因此局部第 0 行严格对应全幅 first_row。
    Result<DjiPanoRectBgra8Pair> renderPanoRectBgra8Rows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave);

    // Explicit BT.709 video-range input. Conversion executes on the GPU using
    // p010Bt709LimitedShaderParameters; no implicit range/transfer conversion.
    // This readback entry is for validation; the PanoRect entry keeps converted
    // full-resolution eye textures resident until the overlap render completes.
    Result<Rgba16FloatImage> convertP010Bt709Limited(ConstP010Bt709LimitedView input);
    // Matched linear RGBA8/NV12/NV15 DMA-BUF inputs. YUV uses EGL external
    // textures with BT.709 limited conversion. Only the overlap is read back.
    Result<DjiPanoRectBgra8Pair> renderPanoRectDmaBufRows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t width,std::size_t height,std::size_t first_row,std::size_t rows,
        const DmaBufImage& master,const DmaBufImage& slave);
    // Session-bound counterpart with no overlap readback. Keeps at least two
    // pairs alive for current/next processing; retaining every pool slot makes
    // the next allocation fail instead of overwriting a live frame.
    Result<DjiPanoRectGpuBgra8Pair> renderPanoRectDmaBufGpuRows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t width,std::size_t height,std::size_t first_row,std::size_t rows,
        const DmaBufImage& master,const DmaBufImage& slave);
    // Only the small model/motion/seam images cross the CPU boundary.
    Result<DjiAiPreparedImages> prepareAiImages(const DjiPanoRectGpuBgra8Pair&,
        std::size_t motion_width,std::size_t motion_height);
    // Write native model tensors into a single-use reservation. Only motion
    // and seam images cross the CPU boundary; completion travels with the input.
    // An empty reservation selects the existing CPU model-image path.
    Result<DjiAiPreparedImages> prepareAiImages(const DjiPanoRectGpuBgra8Pair&,
        std::size_t motion_width,std::size_t motion_height,const DjiAiModelDmaInput&);
    // Warps, obtains statistics and blends in this same session. Compensation
    // remains per-frame and commits after the GPU output succeeds. The input
    // pair and returned seam may not be consumed in another session.
    Result<GpuAiOverlap> renderAiOverlap(const DjiPanoRectGpuBgra8Pair&,
        const FlowField&,const std::vector<std::int32_t>& seam,float scale_x,float scale_y,
        DjiAiCompensationAnalyzer&,std::int32_t device_type,bool use_lsc=false);
    // Split the same operation around CPU analysis. Both GPU calls run on the
    // session's caller thread; no session lock is held between them. The caller
    // owns compensation history and commits it only after blend succeeds.
    // A threshold requests optional precomputed edge statistics from the same
    // image pair. If absent in the result, the analyzer collects them on CPU.
    Result<GpuAiOverlapPreparation> prepareAiOverlap(const DjiPanoRectGpuBgra8Pair&,
        const FlowField&,float scale_x,float scale_y,std::size_t statistics_width,
        std::size_t statistics_height,std::size_t roi_height,
        std::optional<float> edge_difference_threshold=std::nullopt);
    Result<GpuAiOverlapPreparation> prepareAiOverlap(const DjiPanoRectGpuBgra8Pair&,
        const FlowField&,float scale_x,float scale_y,const GpuAiStatisticsRequest&);
    Result<GpuBgra8Frame> blendAiOverlap(const GpuAiOverlapPreparation&,
        const std::vector<std::int32_t>& seam,const DjiAiCompensationRenderFrame&,
        std::int32_t device_type);
    // Explicit validation/export readback, separately counted from PanoRect.
    Result<Image> readBgra8Frame(const GpuBgra8Frame&);
    // Cylinder remains GPU-resident; final RGBA8 is written directly into the
    // supplied DMA-BUF. Without completion, waits for GL completion. An empty
    // completion output requests asynchronous submission; wait on the returned
    // object before any external device/CPU access or allocation reuse.
    Status renderCpstCylinderGlobalDmaBuf(
        const DjiEisDualCameraCpuMesh&,const DmaBufImage& slave,const DmaBufImage& master,
        ConstImageView seam,std::size_t cylinder_width,std::size_t cylinder_height,
        const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,const DmaBufImage& output,
        std::shared_ptr<DmaBufCompletion>* completion = nullptr);
    Status renderCpstCylinderGlobalDmaBuf(
        const DjiEisDualCameraCpuMesh&,const DmaBufImage& slave,const DmaBufImage& master,
        const GpuBgra8Frame& seam,std::size_t cylinder_width,std::size_t cylinder_height,
        const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,const DmaBufImage& output,
        std::shared_ptr<DmaBufCompletion>* completion = nullptr);
    Result<DjiPanoRectBgra8Pair> renderPanoRectP010Bt709LimitedRows(
        const DjiEisDualCameraCpuMesh& mesh, const DjiPanoRectMaskPair& masks,
        std::size_t output_width, std::size_t output_height,
        std::size_t first_row, std::size_t row_count,
        ConstP010Bt709LimitedView master, ConstP010Bt709LimitedView slave);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
