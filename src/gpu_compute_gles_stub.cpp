#include "gpu_compute_backend.hpp"

namespace panostitchkit {
namespace internal {

Result<std::unique_ptr<GpuComputeBackendImpl>> createGlesComputeBackend() {
    return Status::error(
        ErrorCode::unsupported,
        "本次构建没有启用 OpenGL ES GPU 计算后端（缺少 EGL/GLES 头文件）");
}

Result<GpuComputeDeviceInfo> probeGlesComputeDevice() {
    return Status::error(
        ErrorCode::unsupported,
        "本次构建没有启用 OpenGL ES GPU 计算后端（缺少 EGL/GLES 头文件）");
}

}  // namespace internal
}  // namespace panostitchkit
