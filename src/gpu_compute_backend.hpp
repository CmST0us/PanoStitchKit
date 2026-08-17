#ifndef PANOSTITCHKIT_SRC_GPU_COMPUTE_BACKEND_HPP
#define PANOSTITCHKIT_SRC_GPU_COMPUTE_BACKEND_HPP

#include <memory>

#include "panostitchkit/gpu_compute.hpp"

namespace panostitchkit {
namespace internal {

// 各 GPU 计算后端的统一内部接口。GpuComputeSession 只负责后端选择与状态
// 机；参数校验在进入后端之前由 gpu_stage_validation 完成，因此后端实现可以
// 假定尺寸、mesh、CPST payload 都已合法，只处理资源上传与执行失败。
class GpuComputeBackendImpl {
public:
    virtual ~GpuComputeBackendImpl() = default;

    virtual GpuComputeDeviceInfo deviceInfo() const = 0;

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
