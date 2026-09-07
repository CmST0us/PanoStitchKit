#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <cstring>
namespace panostitchkit {
Status DjiAiFlowEstimator::initialize(const std::string& directory,
    DjiCoreMlComputeUnits units, std::size_t fw, std::size_t fh,
    std::size_t rw, std::size_t rh) {
    reset();
    if (fw < 10 || fh < 42 || fw > 16384 || fh > 16384 ||
        !rw || !rh || rw > 16384 || rh > 16384 || (fh == 48 && fw != 480))
        return Status::error(ErrorCode::invalid_argument, "Invalid AI flow estimator geometry");
    auto status = model_.initialize(directory, units);
    if (!status) return status;
    flow_width_ = fw; flow_height_ = fh; render_width_ = rw; render_height_ = rh;
    return Status::success();
}
Result<DjiAiFlowFrame> DjiAiFlowEstimator::process(ConstImageView first, ConstImageView second) {
    if (!ready())
        return Status::error(ErrorCode::invalid_argument, "AI flow estimator is not initialized");
    if (!first.validate() || !second.validate() || !hasAlpha(first.format) ||
        first.width != second.width || first.height != second.height || first.format != second.format ||
        (input_width_ && (first.width != input_width_ || first.height != input_height_ || first.format != input_format_)))
        return Status::error(ErrorCode::invalid_argument, "Invalid or changed AI overlap images; reset the clip before changing geometry");
    auto prepared = prepareDjiAiImages(first, second, flow_width_, flow_height_);
    if (!prepared) return prepared.status();
    auto predicted = model_.predictImages(prepared.value().model[0].view(), prepared.value().model[1].view());
    if (!predicted) return predicted.status();
    auto decoded = decodeDjiPisFlowAiCoreMlOutput(predicted.value());
    if (!decoded) return decoded.status();
    auto result = postprocessor_.process(prepared.value(), decoded.value(), render_width_, render_height_);
    if (!result) {
        if (!postprocessor_.frameCount()) { input_width_ = input_height_ = 0; }
        return result.status();
    }
    input_width_ = first.width; input_height_ = first.height; input_format_ = first.format;
    return result;
}
Result<DjiAiAlignedFrame> DjiAiFlowEstimator::processAndWarp(ConstImageView first, ConstImageView second) {
    if (first.width != render_width_ || first.height != render_height_ ||
        second.width != render_width_ || second.height != render_height_)
        return Status::error(ErrorCode::invalid_argument, "AI warp images must match the initialized render geometry");
    auto estimate = process(first, second);
    if (!estimate) return estimate.status();
    // Host context +0x78/+0x7c, initialized at 1.2.11 0x46938..0x4695c.
    auto warped = warpDjiAiImages(first, second, estimate.value().flow,
        static_cast<float>(render_width_) / static_cast<float>(flow_width_),
        static_cast<float>(render_height_) / static_cast<float>(flow_height_));
    if (!warped) { resetTemporalState(); return warped.status(); }
    return DjiAiAlignedFrame{std::move(estimate).value(), std::move(warped).value()};
}
void DjiAiFlowEstimator::resetTemporalState() noexcept {
    postprocessor_.reset(); input_width_ = input_height_ = 0;
}
void DjiAiFlowEstimator::reset() noexcept {
    resetTemporalState(); model_.reset();
    flow_width_ = flow_height_ = render_width_ = render_height_ = 0;
}

Status DjiAiOverlapStitcher::initialize(const std::string& directory,DjiCoreMlComputeUnits units,
    std::size_t fw,std::size_t fh,std::size_t rw,std::size_t rh,std::int32_t device,std::int32_t predecessor){
    reset();
    if(device!=1&&device!=2)return Status::error(ErrorCode::invalid_argument,"Invalid AI overlap device type");
    auto status=compensation_.initialize(rw,rh,predecessor);if(!status)return status;
    status=estimator_.initialize(directory,units,fw,fh,rw,rh);
    if(!status){reset();return status;}device_type_=device;render_width_=rw;render_height_=rh;return Status::success();
}
Result<DjiAiStitchedOverlap> DjiAiOverlapStitcher::process(ConstImageView first,ConstImageView second,bool use_lsc){
    if(!ready())return Status::error(ErrorCode::invalid_argument,"AI overlap stitcher is not initialized");
    auto aligned=estimator_.processAndWarp(first,second);
    if(!aligned){if(estimator_.frameCount()!=compensation_.frameCount())resetTemporalState();return aligned.status();}
    const auto a=aligned.value().images[0].view(),b=aligned.value().images[1].view();
    // 1.2.11 ordinary compensated AiStitch: 0x59ce8..0x59cf8, on the
    // uncorrected warped images. Compensation analysis does not modify them.
    auto bounds=updateDjiWarpedMaskBoundaries(a,b,.99f);
    if(!bounds){resetTemporalState();return bounds.status();}
    auto blended=compensation_.processAndBlend(a,b,bounds.value(),aligned.value().estimate.render_seam,device_type_,use_lsc);
    if(!blended){resetTemporalState();return blended.status();}
    return DjiAiStitchedOverlap{std::move(aligned.value().estimate),std::move(bounds.value()),std::move(blended.value())};
}
void DjiAiOverlapStitcher::resetTemporalState(){compensation_.resetTemporalState();estimator_.resetTemporalState();projected_height_=0;}
void DjiAiOverlapStitcher::reset() noexcept {estimator_.reset();compensation_.reset();device_type_=0;render_width_=render_height_=projected_height_=0;}

Result<Image> assembleDjiAiProjectedPanorama(ConstImageView upper,ConstImageView lower,ConstImageView blend){
    if(!upper.validate()||!lower.validate()||!blend.validate()||!hasAlpha(upper.format)||
       upper.width!=lower.width||upper.height!=lower.height||upper.format!=lower.format||
       blend.width!=upper.width||blend.format!=upper.format||blend.height>upper.height||
       upper.width>16384||upper.height>16384||upper.height*2-blend.height>16384)
        return Status::error(ErrorCode::invalid_argument,"Invalid projected AI panorama geometry");
    const auto cap=upper.height-blend.height;
    auto result=Image::allocate(upper.width,upper.height+cap,upper.format);if(!result)return result.status();
    auto& out=result.value();
    auto copy=[&](ConstImageView src,std::size_t start,std::size_t dst,std::size_t count){
        for(std::size_t y=0;y<count;++y)std::memcpy(out.pixels.data()+(dst+y)*out.row_stride,src.data+(start+y)*src.row_stride,out.row_stride);
    };
    // Original three CropCopyTo calls at 0x5a07c..0x5a0e4.
    copy(upper,0,0,cap);copy(blend,0,cap,blend.height);copy(lower,blend.height,upper.height,cap);
    return result;
}
Result<DjiAiProjectedPanorama> DjiAiOverlapStitcher::processProjected(ConstImageView upper,ConstImageView lower,bool use_lsc){
    if(!ready()||!upper.validate()||!lower.validate()||!hasAlpha(upper.format)||
       upper.width!=render_width_||lower.width!=render_width_||upper.height!=lower.height||upper.format!=lower.format||
       upper.height<render_height_||upper.height>16384||upper.height*2-render_height_>16384||
       (projected_height_&&projected_height_!=upper.height))
        return Status::error(ErrorCode::invalid_argument,"Invalid or changed projected AI image geometry; reset the clip before changing height");
    auto first=upper,second=lower;first.data+=(upper.height-render_height_)*upper.row_stride;
    first.height=second.height=render_height_;
    auto overlap=process(first,second,use_lsc);if(!overlap)return overlap.status();
    auto image=assembleDjiAiProjectedPanorama(upper,lower,overlap.value().blended.image.view());
    if(!image){resetTemporalState();return image.status();}
    projected_height_=upper.height;
    return DjiAiProjectedPanorama{std::move(overlap.value()),std::move(image.value())};
}
}
