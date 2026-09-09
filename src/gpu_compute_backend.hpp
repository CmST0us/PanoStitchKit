#ifndef PANOSTITCHKIT_SRC_GPU_COMPUTE_BACKEND_HPP
#define PANOSTITCHKIT_SRC_GPU_COMPUTE_BACKEND_HPP

#include <memory>

#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "internal/ai_gpu_overlap.hpp"

namespace panostitchkit {
namespace internal {

// 各 GPU 计算后端的统一内部接口。GpuComputeSession 只负责后端选择与状态
// 机；参数校验在进入后端之前由 gpu_stage_validation 完成，因此后端实现可以
// 假定尺寸、mesh、CPST payload 都已合法，只处理资源上传与执行失败。
class GpuComputeBackendImpl {
public:
    virtual ~GpuComputeBackendImpl() = default;

    virtual GpuComputeDeviceInfo deviceInfo() const = 0;
    virtual GpuComputeTransferCounters transferCounters() const { return {}; }
    virtual void resetTransferCounters() noexcept {}
    virtual Result<Image> readBgra8Frame(const GpuBgra8Frame&) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no resident image readback");
    }
    virtual Result<DjiAiPreparedImages> aiPrepareGpu(const DjiPanoRectGpuBgra8Pair&,std::size_t,std::size_t) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no resident AI preparation");
    }
    virtual Result<GpuAiOverlap> aiOverlapGpu(const DjiPanoRectGpuBgra8Pair&,const FlowField&,
        const std::vector<std::int32_t>&,float,float,DjiAiCompensationAnalyzer&,std::int32_t,bool) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no resident image overlap");
    }
    virtual Result<GpuAiOverlapPreparation> aiPrepareOverlapGpu(const DjiPanoRectGpuBgra8Pair&,
        const FlowField&,float,float,std::size_t,std::size_t,std::size_t,std::optional<float>) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no split overlap preparation");
    }
    virtual Result<GpuBgra8Frame> aiBlendOverlapGpu(const GpuAiOverlapPreparation&,
        const std::vector<std::int32_t>&,const DjiAiCompensationRenderFrame&,std::int32_t) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no split overlap blend");
    }
    // GLES implementation backs non-Apple preparation; other backends may reject.
    virtual Result<std::array<Image,2>> aiResample(ConstImageView,ConstImageView,std::size_t,std::size_t,DjiAiImageResampling) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no AI resampling implementation");
    }
    virtual Result<DjiAiPreparedImages> aiPrepare(ConstImageView,ConstImageView,std::size_t,std::size_t) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no fused AI preparation");
    }
    virtual Result<DjiCompensationPreparedImages> aiPrepareCompensation(ConstImageView,ConstImageView,std::size_t,std::size_t,bool) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no fused compensation preparation");
    }

    virtual Result<std::array<Image,2>> aiWarp(ConstImageView,ConstImageView,const FlowField&,const std::vector<float>&,std::size_t,std::size_t,float,float,bool = false) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no AI warp implementation");
    }
    virtual Result<AiGpuOverlap> aiOverlap(ConstImageView,ConstImageView,const FlowField&,
        const std::vector<std::int32_t>&,float,float,DjiAiCompensationAnalyzer&,std::int32_t,bool) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no resident overlap implementation");
    }
    virtual Result<FlowField> aiFinishFlow(const FlowField&) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no AI finish implementation");
    }

    virtual Result<Rgba16FloatImage> convertP010(ConstP010Bt709LimitedView) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no P010 conversion");
    }
    virtual Result<DjiPanoRectBgra8Pair> panoRectDmaBufRows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,const DmaBufImage&,const DmaBufImage&) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no DMA-BUF import");
    }
    virtual Result<DjiPanoRectGpuBgra8Pair> panoRectDmaBufGpuRows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,const DmaBufImage&,const DmaBufImage&) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no resident DMA-BUF PanoRect");
    }
    virtual Status cylinderGlobalDmaBuf(
        const DjiEisDualCameraCpuMesh&,const DmaBufImage&,const DmaBufImage&,ConstImageView,
        std::size_t,std::size_t,const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,float,const DmaBufImage&,std::shared_ptr<DmaBufCompletion>*) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no DMA-BUF output");
    }
    virtual Status cylinderGlobalDmaBufGpu(
        const DjiEisDualCameraCpuMesh&,const DmaBufImage&,const DmaBufImage&,const GpuBgra8Frame&,
        std::size_t,std::size_t,const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,float,const DmaBufImage&,std::shared_ptr<DmaBufCompletion>*) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no resident seam DMA-BUF output");
    }
    virtual Result<DjiPanoRectBgra8Pair> panoRectP010Rows(
        const DjiEisDualCameraCpuMesh&, const DjiPanoRectMaskPair&,
        std::size_t, std::size_t, std::size_t, std::size_t,
        ConstP010Bt709LimitedView, ConstP010Bt709LimitedView) {
        return Status::error(ErrorCode::unsupported,"GPU backend has no P010 PanoRect path");
    }

    virtual Result<Rgba16FloatImage> globalRotation(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& row_major_rotation,
        std::size_t output_width,
        std::size_t output_height) = 0;

    virtual Result<Rgba16FloatImage> cpstCylinder(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options,
        float texture_scale) = 0;

    virtual Result<DjiPanoRectBgra8Pair> panoRectRows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave) = 0;
};

// 建立后端并编译其着色器/kernel。后端在本次构建中未启用或运行期不可用时
// 返回 unsupported，绝不返回带空指针的成功结果。
Result<std::unique_ptr<GpuComputeBackendImpl>> createGlesComputeBackend();
Result<std::unique_ptr<GpuComputeBackendImpl>> createCudaComputeBackend();

// 只探测设备信息后立即释放，供 queryGpuComputeBackends() 使用。
Result<GpuComputeDeviceInfo> probeGlesComputeDevice();
Result<GpuComputeDeviceInfo> probeCudaComputeDevice();

}  // namespace internal
}  // namespace panostitchkit

#endif  // PANOSTITCHKIT_SRC_GPU_COMPUTE_BACKEND_HPP
