#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "gpu_compute_backend.hpp"
#include "internal/ai_prepare_gles.hpp"
namespace panostitchkit {
Result<std::array<Image,2>> resampleDjiAiImages(ConstImageView first,ConstImageView second,
    std::size_t width,std::size_t height,DjiAiImageResampling operation) {
    if(!first.validate() || !second.validate() || first.width!=second.width || first.height!=second.height || first.format!=second.format ||
       (first.format!=PixelFormat::rgba8 && first.format!=PixelFormat::bgra8) || !width || !height || width>16384 || height>16384 ||
       first.width>16384 || first.height>16384 ||
       (operation!=DjiAiImageResampling::linear_half && operation!=DjiAiImageResampling::gaussian_sigma_1_5))
        return Status::error(ErrorCode::invalid_argument,"Invalid AI resampling contract");
    // EGL contexts are thread-affine; reuse each thread's textures/programs.
    // The backend restores its context on every call. No CPU approximation.
    thread_local std::unique_ptr<internal::GpuComputeBackendImpl> backend;
    if(!backend){auto created=internal::createGlesComputeBackend();if(!created)return created.status();backend=std::move(created.value());}
    auto result=backend->aiResample(first,second,width,height,operation);
    if(!result)backend.reset();
    return result;
}
namespace internal {
namespace {
thread_local std::unique_ptr<GpuComputeBackendImpl> performancePreparation;
Status initializePreparation(){
    if(performancePreparation)return Status::success();
    auto result=createGlesComputeBackend();if(!result)return result.status();
    performancePreparation=std::move(result.value());return Status::success();
}
}
Result<DjiAiPreparedImages> prepareAiImagesGles(ConstImageView a,ConstImageView b,std::size_t w,std::size_t h){
    auto status=initializePreparation();if(!status)return status;
    auto result=performancePreparation->aiPrepare(a,b,w,h);
    if(!result)performancePreparation.reset();return result;
}
Result<DjiCompensationPreparedImages> prepareCompensationImagesGles(ConstImageView a,ConstImageView b,std::size_t w,std::size_t h,bool cropped){
    auto status=initializePreparation();if(!status)return status;
    auto result=performancePreparation->aiPrepareCompensation(a,b,w,h,cropped);
    if(!result)performancePreparation.reset();return result;
}
}
}
