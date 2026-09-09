#include "panostitchkit/gpu_compute.hpp"

#include <mutex>
#include <cmath>
#include <utility>

#include "gpu_compute_backend.hpp"
#include "gpu_stage_validation.hpp"
#include "internal/gpu_bgra8_frame.hpp"

namespace panostitchkit {

bool GpuBgra8Frame::valid() const noexcept {
    return width_ && height_ && storage_ && storage_->valid();
}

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
    // Resident pool exhaustion and foreign/expired handles are rejected
    // without touching device state. Callers may release a slot and retry.
    Status residentFailure(const Status& status) {
        if(status.code==ErrorCode::invalid_argument || status.code==ErrorCode::out_of_bounds)
            return status;
        return fail(status);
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

GpuComputeTransferCounters GpuComputeSession::transferCounters() const {
    if(!impl_)return {};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->impl?impl_->impl->transferCounters():GpuComputeTransferCounters{};
}
void GpuComputeSession::resetTransferCounters() noexcept {
    if(!impl_)return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if(impl_->impl)impl_->impl->resetTransferCounters();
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

Result<Rgba16FloatImage> GpuComputeSession::convertP010Bt709Limited(ConstP010Bt709LimitedView input) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session not initialized");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto ready=impl_->requireReadyUnlocked();if(!ready)return ready;
    auto valid=input.validate();if(!valid)return valid;
    auto result=impl_->impl->convertP010(input);
    if(!result)return impl_->fail(result.status());return result;
}
Result<DjiPanoRectBgra8Pair> GpuComputeSession::renderPanoRectP010Bt709LimitedRows(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t w,std::size_t h,std::size_t first,std::size_t rows,
    ConstP010Bt709LimitedView master,ConstP010Bt709LimitedView slave) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session not initialized");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto ready=impl_->requireReadyUnlocked();if(!ready)return ready;
    auto valid=master.validate();if(!valid)return valid;
    valid=slave.validate();if(!valid)return valid;
    valid=internal::validateGpuPanoRectGeometry(backendLabel(impl_->backend),mesh,masks,w,h,first,rows);
    if(!valid)return valid;
    auto result=impl_->impl->panoRectP010Rows(mesh,masks,w,h,first,rows,master,slave);
    if(!result)return impl_->fail(result.status());return result;
}

Result<DjiPanoRectBgra8Pair> GpuComputeSession::renderPanoRectDmaBufRows(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t w,std::size_t h,std::size_t first,std::size_t rows,
    const DmaBufImage& master,const DmaBufImage& slave) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    for(auto image:{&master,&slave}){s=image->validate();if(!s)return s;}
    if(master.format!=slave.format)return Status::error(ErrorCode::invalid_argument,"DMA fisheyes require matching RGBA8/NV12/NV15/AFBC formats");
    s=internal::validateGpuPanoRectGeometry(backendLabel(impl_->backend),mesh,masks,w,h,first,rows);if(!s)return s;
    auto result=impl_->impl->panoRectDmaBufRows(mesh,masks,w,h,first,rows,master,slave);
    if(!result)return impl_->fail(result.status());return result;
}
Result<DjiPanoRectGpuBgra8Pair> GpuComputeSession::renderPanoRectDmaBufGpuRows(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t w,std::size_t h,std::size_t first,std::size_t rows,
    const DmaBufImage& master,const DmaBufImage& slave) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    for(auto image:{&master,&slave}){s=image->validate();if(!s)return s;}
    if(master.format!=slave.format || master.width!=slave.width || master.height!=slave.height)
        return Status::error(ErrorCode::invalid_argument,"Resident DMA fisheyes require matching format and geometry");
    s=internal::validateGpuPanoRectGeometry(backendLabel(impl_->backend),mesh,masks,w,h,first,rows);if(!s)return s;
    auto result=impl_->impl->panoRectDmaBufGpuRows(mesh,masks,w,h,first,rows,master,slave);
    if(!result)return impl_->residentFailure(result.status());return result;
}
namespace {
Status validateResidentPair(const DjiPanoRectGpuBgra8Pair& images) {
    if(!images.upper.valid() || !images.lower.valid() ||
       images.upper.width()!=images.lower.width() || images.upper.height()!=images.lower.height() ||
       images.upper.width()>16384 || images.upper.height()>16384)
        return Status::error(ErrorCode::invalid_argument,"Invalid or expired resident overlap pair");
    return Status::success();
}
}
Result<DjiAiPreparedImages> GpuComputeSession::prepareAiImages(
    const DjiPanoRectGpuBgra8Pair& images,std::size_t mw,std::size_t mh) {
    return prepareAiImages(images,mw,mh,{});
}
Result<DjiAiPreparedImages> GpuComputeSession::prepareAiImages(
    const DjiPanoRectGpuBgra8Pair& images,std::size_t mw,std::size_t mh,const DjiAiModelDmaInput& input) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    s=validateResidentPair(images);if(!s)return s;
    if(!mw || !mh || mw>16384 || mh>16384)
        return Status::error(ErrorCode::invalid_argument,"Invalid resident preparation motion grid");
    auto result=impl_->impl->aiPrepareGpu(images,mw,mh,input);
    if(!result)return impl_->residentFailure(result.status());return result;
}
Result<GpuAiOverlap> GpuComputeSession::renderAiOverlap(
    const DjiPanoRectGpuBgra8Pair& images,const FlowField& flow,
    const std::vector<std::int32_t>& seam,float sx,float sy,
    DjiAiCompensationAnalyzer& analyzer,std::int32_t device,bool useLsc) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    s=validateResidentPair(images);if(!s)return s;
    s=flow.validate();if(!s)return s;
    if(flow.width>16384 || flow.height>16384 || !std::isfinite(sx) || !std::isfinite(sy) ||
       !analyzer.ready() || analyzer.roiHeight()>images.upper.height() ||
       seam.size()!=images.upper.width() || (device!=1 && device!=2))
        return Status::error(ErrorCode::invalid_argument,"Invalid resident overlap flow or compensation geometry");
    for(auto row:seam)if(row<0 || std::size_t(row)>=images.upper.height())
        return Status::error(ErrorCode::out_of_bounds,"Resident seam outside image");
    for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width*2;++x)
        if(!std::isfinite(flow.values[y*flow.row_stride+x]))
            return Status::error(ErrorCode::invalid_argument,"Nonfinite resident overlap flow");
    auto result=impl_->impl->aiOverlapGpu(images,flow,seam,sx,sy,analyzer,device,useLsc);
    if(!result)return impl_->residentFailure(result.status());return result;
}
Result<GpuAiOverlapPreparation> GpuComputeSession::prepareAiOverlap(
    const DjiPanoRectGpuBgra8Pair& images,const FlowField& flow,float sx,float sy,
    std::size_t sw,std::size_t sh,std::size_t roi,std::optional<float> edge_threshold) {
    return prepareAiOverlap(images,flow,sx,sy,GpuAiStatisticsRequest{sw,sh,roi,edge_threshold,std::nullopt,true});
}
Result<GpuAiOverlapPreparation> GpuComputeSession::prepareAiOverlap(
    const DjiPanoRectGpuBgra8Pair& images,const FlowField& flow,float sx,float sy,const GpuAiStatisticsRequest& request) {
    const auto sw=request.width,sh=request.height,roi=request.roi_height;
    const auto edge_threshold=request.edge_difference_threshold;
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto status=impl_->requireReadyUnlocked();if(!status)return status;
    status=validateResidentPair(images);if(!status)return status;
    status=flow.validate();if(!status)return status;
    if(flow.width>16384 || flow.height>16384 || !std::isfinite(sx) || !std::isfinite(sy) ||
       !sw || !sh || sw>16384 || sh>16384 || !roi || roi>images.upper.height() ||
       (edge_threshold && (!std::isfinite(*edge_threshold) || *edge_threshold<0.f || *edge_threshold>1.f)))
        return Status::error(ErrorCode::invalid_argument,"Invalid split overlap preparation geometry");
    if(request.ordinary_thresholds)for(float threshold:*request.ordinary_thresholds)
        if(!std::isfinite(threshold) || threshold<0.f || threshold>1.f)
            return Status::error(ErrorCode::invalid_argument,"Invalid ordinary statistics threshold");
    for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width*2;++x)
        if(!std::isfinite(flow.values[y*flow.row_stride+x]))
            return Status::error(ErrorCode::invalid_argument,"Nonfinite split overlap flow");
    auto result=impl_->impl->aiPrepareOverlapGpu(images,flow,sx,sy,request);
    if(!result)return impl_->residentFailure(result.status());return result;
}
Result<GpuBgra8Frame> GpuComputeSession::blendAiOverlap(
    const GpuAiOverlapPreparation& prepared,const std::vector<std::int32_t>& seam,
    const DjiAiCompensationRenderFrame& compensation,std::int32_t device) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto status=impl_->requireReadyUnlocked();if(!status)return status;
    status=validateResidentPair({prepared.warped[0],prepared.warped[1]});if(!status)return status;
    const auto w=prepared.warped[0].width(),h=prepared.warped[0].height();
    const auto& bounds=prepared.boundaries;
    if((device!=1 && device!=2) || seam.size()!=w ||
       bounds.imageL_last_valid_row.size()!=w || bounds.imageR_first_valid_row.size()!=w)
        return Status::error(ErrorCode::invalid_argument,"Invalid split overlap blend geometry");
    for(std::size_t x=0;x<w;++x)
        if(seam[x]<0 || std::size_t(seam[x])>=h || bounds.imageL_last_valid_row[x]<0 ||
           std::size_t(bounds.imageL_last_valid_row[x])>=h || bounds.imageR_first_valid_row[x]<0 ||
           std::size_t(bounds.imageR_first_valid_row[x])>h)
            return Status::error(ErrorCode::out_of_bounds,"Split overlap blend boundary outside image");
    const auto& parameters=compensation.parameters;
    const auto finite=[](const auto& values){
        for(auto value:values)if(!std::isfinite(value))return false;
        return true;
    };
    for(unsigned eye=0;eye<2;++eye)
        if(parameters.horizontal_factors[eye].size()!=w*4 || parameters.edge_gains[eye].size()!=w*3 ||
           parameters.vertical_alpha[eye].size()!=h || !finite(parameters.horizontal_factors[eye]) ||
           !finite(parameters.edge_gains[eye]) || !finite(parameters.vertical_alpha[eye]))
            return Status::error(ErrorCode::invalid_argument,"Invalid split overlap compensation parameters");
    // Statistics may have moved into a CPU worker. Blend consumes only the
    // retained warped textures, column boundaries and completed parameters.
    auto result=impl_->impl->aiBlendOverlapGpu(prepared,seam,compensation,device);
    if(!result)return impl_->residentFailure(result.status());return result;
}
Result<Image> GpuComputeSession::readBgra8Frame(const GpuBgra8Frame& image) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    if(!image.valid())return Status::error(ErrorCode::invalid_argument,"Invalid or expired resident image");
    auto result=impl_->impl->readBgra8Frame(image);
    if(!result)return impl_->residentFailure(result.status());return result;
}
Status GpuComputeSession::renderCpstCylinderGlobalDmaBuf(
    const DjiEisDualCameraCpuMesh& mesh,const DmaBufImage& slave,const DmaBufImage& master,
    ConstImageView seam,std::size_t w,std::size_t h,const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& rotation,const DjiEisCpuCylinderOptions& options,const DmaBufImage& output,
    std::shared_ptr<DmaBufCompletion>* completion) {
    if(completion && *completion)return Status::error(ErrorCode::invalid_argument,"Completion output must be empty");
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    for(auto image:{&master,&slave,&output}){s=image->validate();if(!s)return s;}
    if(master.format!=slave.format)return Status::error(ErrorCode::invalid_argument,"DMA fisheyes require matching RGBA8/NV12/NV15/AFBC formats");
    if(output.format!=DmaBufPixelFormat::rgba8)return Status::error(ErrorCode::unsupported,"GLES DMA output requires RGBA8");
    s=internal::validateGpuMesh("GLES DMA",mesh,w,h);if(!s)return s;
    s=seam.validate();if(!s)return s;s=cpst.validate();if(!s)return s;
    if(master.height!=slave.height || master.width!=slave.width || seam.format!=PixelFormat::bgra8 ||
        cpst.factor_width!=seam.width || std::size_t(cpst.ext_alpha_h)>slave.height ||
        std::size_t(cpst.edge_ext_alpha_h)>slave.height || !(options.stitch_width>0 && options.stitch_width<=1))
        return Status::error(ErrorCode::invalid_argument,"Invalid DMA cylinder seam/CPST geometry");
    float scale=1;
    s=internal::validateGpuCylinderEffectControl("GLES DMA",options.effect_control,scale);if(!s)return s;
    std::size_t ow=output.width,oh=output.height;
    s=internal::validateGpuGlobalRotationDimensions("GLES DMA",w,h,rotation,ow,oh);if(!s)return s;
    if(output.fd==slave.fd || output.fd==master.fd)return Status::error(ErrorCode::invalid_argument,"DMA output aliases input");
    s=impl_->impl->cylinderGlobalDmaBuf(mesh,slave,master,seam,w,h,cpst,rotation,options,scale,output,completion);
    if(!s)return impl_->residentFailure(s);return s;
}

Status GpuComputeSession::renderCpstCylinderGlobalDmaBuf(
    const DjiEisDualCameraCpuMesh& mesh,const DmaBufImage& slave,const DmaBufImage& master,
    const GpuBgra8Frame& seam,std::size_t w,std::size_t h,const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& rotation,const DjiEisCpuCylinderOptions& options,const DmaBufImage& output,
    std::shared_ptr<DmaBufCompletion>* completion) {
    if(completion && *completion)return Status::error(ErrorCode::invalid_argument,"Completion output must be empty");
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"GPU session moved");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto s=impl_->requireReadyUnlocked();if(!s)return s;
    for(auto image:{&master,&slave,&output}){s=image->validate();if(!s)return s;}
    if(master.format!=slave.format || output.format!=DmaBufPixelFormat::rgba8)
        return Status::error(ErrorCode::invalid_argument,"Invalid resident DMA input/output formats");
    s=internal::validateGpuMesh("GLES DMA",mesh,w,h);if(!s)return s;
    if(!seam.valid())return Status::error(ErrorCode::invalid_argument,"Invalid or expired resident seam");
    s=cpst.validate();if(!s)return s;
    if(master.height!=slave.height || master.width!=slave.width ||
       cpst.factor_width!=seam.width() || std::size_t(cpst.ext_alpha_h)>slave.height ||
       std::size_t(cpst.edge_ext_alpha_h)>slave.height || !(options.stitch_width>0 && options.stitch_width<=1))
        return Status::error(ErrorCode::invalid_argument,"Invalid resident DMA cylinder seam/CPST geometry");
    float scale=1;
    s=internal::validateGpuCylinderEffectControl("GLES DMA",options.effect_control,scale);if(!s)return s;
    std::size_t ow=output.width,oh=output.height;
    s=internal::validateGpuGlobalRotationDimensions("GLES DMA",w,h,rotation,ow,oh);if(!s)return s;
    if(output.fd==slave.fd || output.fd==master.fd)return Status::error(ErrorCode::invalid_argument,"DMA output aliases input");
    s=impl_->impl->cylinderGlobalDmaBufGpu(mesh,slave,master,seam,w,h,cpst,rotation,options,scale,output,completion);
    if(!s)return impl_->residentFailure(s);return s;
}

}  // namespace panostitchkit
