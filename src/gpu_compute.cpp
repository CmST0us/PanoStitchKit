#include "panostitchkit/gpu_compute.hpp"

#include <mutex>
#include <utility>

#include "gpu_compute_backend.hpp"
#include "gpu_stage_validation.hpp"

namespace panostitchkit {
namespace {

// automatic 的候选顺序。Apple 上正式链路仍是 MetalGpuSession，这里不重复
// 提供 Metal 后端；其余平台优先 OpenGL ES（覆盖 Intel/AMD/NVIDIA/Mali），
// 再尝试 CUDA。
constexpr GpuComputeBackend kAutomaticOrder[] = {
    GpuComputeBackend::opengl_es,
    GpuComputeBackend::cuda,
};

Result<std::unique_ptr<internal::GpuComputeBackendImpl>> createBackend(
    GpuComputeBackend backend) {
    switch (backend) {
        case GpuComputeBackend::opengl_es:
            return internal::createGlesComputeBackend();
        case GpuComputeBackend::cuda:
            return internal::createCudaComputeBackend();
        case GpuComputeBackend::automatic:
            break;
    }
    return Status::error(ErrorCode::invalid_argument,
                         "GPU 计算后端枚举无效");
}

const char* backendLabel(GpuComputeBackend backend) noexcept {
    switch (backend) {
        case GpuComputeBackend::opengl_es:
            return "OpenGL ES";
        case GpuComputeBackend::cuda:
            return "CUDA";
        case GpuComputeBackend::automatic:
            break;
    }
    return "GPU";
}

}  // namespace

Result<std::vector<GpuComputeDeviceInfo>> queryGpuComputeBackends() {
    std::vector<GpuComputeDeviceInfo> found;
    auto gles = internal::probeGlesComputeDevice();
    if (gles) found.push_back(std::move(gles).value());
    auto cuda = internal::probeCudaComputeDevice();
    if (cuda) found.push_back(std::move(cuda).value());
    // 没有任何可用后端不是错误：调用方据此决定走 CPU 实现。
    return found;
}

class GpuComputeSession::Impl {
public:
    mutable std::mutex mutex;
    GpuComputeSessionState state = GpuComputeSessionState::uninitialized;
    GpuComputeBackend backend = GpuComputeBackend::automatic;
    std::unique_ptr<internal::GpuComputeBackendImpl> impl;

    Status requireReadyUnlocked() const {
        if (state != GpuComputeSessionState::ready || impl == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "GPU 计算会话尚未成功初始化");
        }
        return Status::success();
    }

    // 后端执行失败会把会话标记为 execution_failed，与 MetalGpuSession 一致：
    // 调用方必须显式 reset() 后重建，不会得到一个状态可疑但仍可用的会话。
    Status fail(const Status& status) {
        state = GpuComputeSessionState::execution_failed;
        return status;
    }
};

GpuComputeSession::GpuComputeSession() : impl_(std::make_unique<Impl>()) {}
GpuComputeSession::~GpuComputeSession() = default;
GpuComputeSession::GpuComputeSession(GpuComputeSession&&) noexcept = default;
GpuComputeSession& GpuComputeSession::operator=(
    GpuComputeSession&&) noexcept = default;

Status GpuComputeSession::initialize(GpuComputeBackend backend) {
    if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->state == GpuComputeSessionState::ready &&
        impl_->impl != nullptr &&
        (backend == GpuComputeBackend::automatic ||
         backend == impl_->backend)) {
        return Status::success();
    }
    impl_->impl.reset();
    impl_->state = GpuComputeSessionState::uninitialized;

    if (backend != GpuComputeBackend::automatic) {
        auto created = createBackend(backend);
        if (!created) {
            impl_->state = GpuComputeSessionState::initialization_failed;
            return created.status();
        }
        impl_->impl = std::move(created).value();
        impl_->backend = backend;
        impl_->state = GpuComputeSessionState::ready;
        return Status::success();
    }

    Status last = Status::error(
        ErrorCode::unsupported,
        "当前平台没有可用的 GPU 计算后端");
    for (const GpuComputeBackend candidate : kAutomaticOrder) {
        auto created = createBackend(candidate);
        if (created) {
            impl_->impl = std::move(created).value();
            impl_->backend = candidate;
            impl_->state = GpuComputeSessionState::ready;
            return Status::success();
        }
        last = created.status();
    }
    impl_->state = GpuComputeSessionState::initialization_failed;
    return last;
}

void GpuComputeSession::reset() noexcept {
    if (impl_ == nullptr) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->impl.reset();
    impl_->backend = GpuComputeBackend::automatic;
    impl_->state = GpuComputeSessionState::uninitialized;
}

GpuComputeSessionState GpuComputeSession::state() const noexcept {
    if (impl_ == nullptr) return GpuComputeSessionState::uninitialized;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->state;
}

GpuComputeDeviceInfo GpuComputeSession::deviceInfo() const {
    if (impl_ == nullptr) return {};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->impl == nullptr) return {};
    return impl_->impl->deviceInfo();
}

Result<Rgba16FloatImage> GpuComputeSession::renderGlobalRotationRgba16Float(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width,
    std::size_t output_height) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU 计算会话尚未成功初始化");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Status ready = impl_->requireReadyUnlocked();
    if (!ready) return ready;

    const Status input_status = input.validate();
    if (!input_status) return input_status;
    std::size_t width = output_width;
    std::size_t height = output_height;
    const Status dimension_status =
        internal::validateGpuGlobalRotationDimensions(
            backendLabel(impl_->backend),
            input.width,
            input.height,
            row_major_rotation,
            width,
            height);
    if (!dimension_status) return dimension_status;

    auto rendered = impl_->impl->globalRotation(
        input, row_major_rotation, width, height);
    if (!rendered) return impl_->fail(rendered.status());
    return rendered;
}

Result<Rgba16FloatImage> GpuComputeSession::renderCpstCylinderRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView color_texture_0_slave,
    ConstRgba16FloatImageView color_texture_1_master,
    ConstImageView stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU 计算会话尚未成功初始化");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Status ready = impl_->requireReadyUnlocked();
    if (!ready) return ready;

    float texture_scale = 1.0F;
    const Status argument_status = internal::validateGpuCpstCylinderArguments(
        backendLabel(impl_->backend),
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        stitched_seam_bgra8,
        output_width,
        output_height,
        cpst,
        options,
        texture_scale);
    if (!argument_status) return argument_status;

    auto rendered = impl_->impl->cpstCylinder(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        stitched_seam_bgra8,
        output_width,
        output_height,
        cpst,
        options,
        texture_scale);
    if (!rendered) return impl_->fail(rendered.status());
    return rendered;
}

Result<DjiPanoRectBgra8Pair> GpuComputeSession::renderPanoRectBgra8Rows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    ConstRgba16FloatImageView master,
    ConstRgba16FloatImageView slave) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU 计算会话尚未成功初始化");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Status ready = impl_->requireReadyUnlocked();
    if (!ready) return ready;

    const Status argument_status =
        internal::validateGpuPanoRectRowsArguments(
            backendLabel(impl_->backend),
            mesh,
            masks,
            output_width,
            output_height,
            first_row,
            row_count,
            master,
            slave);
    if (!argument_status) return argument_status;

    auto rendered = impl_->impl->panoRectRows(
        mesh,
        masks,
        output_width,
        output_height,
        first_row,
        row_count,
        master,
        slave);
    if (!rendered) return impl_->fail(rendered.status());
    return rendered;
}

}  // namespace panostitchkit
