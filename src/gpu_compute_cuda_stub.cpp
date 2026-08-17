#include "gpu_compute_backend.hpp"

namespace panostitchkit {
namespace internal {

Result<std::unique_ptr<GpuComputeBackendImpl>> createCudaComputeBackend() {
    return Status::error(
        ErrorCode::unsupported,
        "本次构建没有启用 CUDA GPU 计算后端（缺少 CUDA 驱动头文件）");
}

Result<GpuComputeDeviceInfo> probeCudaComputeDevice() {
    return Status::error(
        ErrorCode::unsupported,
        "本次构建没有启用 CUDA GPU 计算后端（缺少 CUDA 驱动头文件）");
}

}  // namespace internal
}  // namespace panostitchkit
