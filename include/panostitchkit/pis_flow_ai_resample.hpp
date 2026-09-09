#pragma once
#include <array>
#include "panostitchkit/image.hpp"
#include "panostitchkit/ai_model_dma_input.hpp"
namespace panostitchkit {
struct DjiAiPreparedImages {
    std::array<Image,2> model;
    std::array<Image,2> motion;
    // Native auxiliary model images (480x48), used by computeSeam for alpha.
    std::array<Image,2> seam;
    // Present only for GPU-to-model preparation; model images then remain empty.
    DjiAiModelDmaInput native_model;
};
// Default 1.2.11 preparation (optional FilterBgra disabled). Motion grid explicit.
Result<DjiAiPreparedImages> prepareDjiAiImages(ConstImageView first,ConstImageView second,
    std::size_t motion_width,std::size_t motion_height);

// Extract auxiliary-image alpha then apply native mcv linear resize to flow grid.
// Inputs are the `seam` images above, not the Gaussian-filtered motion images.
// Outputs are tightly packed gray8 masks, without thresholding alpha.
Result<std::array<Image,2>> prepareDjiAiSeamMasks(ConstImageView first,
    ConstImageView second, std::size_t flow_width, std::size_t flow_height);

enum class DjiAiImageResampling { linear_half, gaussian_sigma_1_5 };
// One native dual-image render pass. Does not choose a downsampling cascade.
// Preserves RGBA8/BGRA8 physical format; gaussian filters RGB, samples center alpha.
Result<std::array<Image,2>> resampleDjiAiImages(ConstImageView first,ConstImageView second,
    std::size_t width,std::size_t height,DjiAiImageResampling operation);
}
