#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "panostitchkit/seam.hpp"
#include "internal/ai_prepare_gpu.hpp"
#include "internal/ai_prepare_gles.hpp"
#include "internal/gpu_image_processing.hpp"
namespace panostitchkit {
Result<DjiAiPreparedImages> prepareDjiAiImages(ConstImageView first,ConstImageView second,std::size_t mw,std::size_t mh){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||
   (first.format!=PixelFormat::rgba8&&first.format!=PixelFormat::bgra8)||!mw||!mh||mw>16384||mh>16384||first.width>16384||first.height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI preparation images or motion grid");
#if defined(__APPLE__)
 return internal::prepareAiImagesGpu(first,second,mw,mh);
#else
 if(internal::useFastGpuImageProcessing)return internal::prepareAiImagesGles(first,second,mw,mh);
 std::array<Image,2> intermediate;
 // 0x4960c bypasses the cascade at exactly 4x; once entered, 0x49638
 // continues halving while the new height is >=4x. Integer sizes truncate.
 if(first.height>96*4){
  do {
   const auto w=first.width/2,h=first.height/2;
   auto resized=resampleDjiAiImages(first,second,w,h,DjiAiImageResampling::linear_half);
   if(!resized)return resized.status();intermediate=std::move(resized).value();
   first=intermediate[0].view();second=intermediate[1].view();
  }while(first.height>=96*4);
 }
 auto model=resampleDjiAiImages(first,second,960,96,DjiAiImageResampling::gaussian_sigma_1_5);
 if(!model)return model.status();
 // nnDownsample 0x4add4: DualResizeTextureSep to model-half auxiliary images.
 auto seam=resampleDjiAiImages(model.value()[0].view(),model.value()[1].view(),480,48,DjiAiImageResampling::linear_half);
 if(!seam)return seam.status();
 auto motion=resampleDjiAiImages(model.value()[0].view(),model.value()[1].view(),mw,mh,DjiAiImageResampling::gaussian_sigma_1_5);
 if(!motion)return motion.status();
 DjiAiPreparedImages output;output.model=std::move(model).value();output.motion=std::move(motion).value();output.seam=std::move(seam).value();return output;
#endif
}
Result<std::array<Image,2>> prepareDjiAiSeamMasks(
    ConstImageView first, ConstImageView second,
    std::size_t flow_width, std::size_t flow_height) {
    if (!first.validate() || !second.validate() ||
        first.width != second.width || first.height != second.height ||
        first.format != second.format || !hasAlpha(first.format) ||
        first.width > 16384 || first.height > 16384 ||
        !flow_width || !flow_height || flow_width > 16384 || flow_height > 16384)
        return Status::error(ErrorCode::invalid_argument, "Invalid AI seam images or flow grid");
    const ConstImageView inputs[] = {first, second};
    std::array<Image,2> masks;
    for (unsigned eye = 0; eye < 2; ++eye) {
        const auto& source = inputs[eye];
        std::vector<std::uint8_t> alpha(source.width * source.height);
        for (std::size_t y = 0; y < source.height; ++y)
            for (std::size_t x = 0; x < source.width; ++x)
                alpha[y * source.width + x] = source.data[y * source.row_stride + x * 4 + 3];
        auto resized = resizeDjiMcvLinearMask(
            {alpha.data(), source.width, source.height, source.width}, flow_width, flow_height);
        if (!resized) return resized.status();
        auto& mask = masks[eye];
        mask.width = flow_width;
        mask.height = flow_height;
        mask.row_stride = flow_width;
        mask.format = PixelFormat::gray8;
        mask.pixels = std::move(resized).value();
    }
    return masks;
}

}
