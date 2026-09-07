#pragma once
#include "panostitchkit/image.hpp"
namespace panostitchkit {
// 1.2.11 HighPrecision PreProcess's first resize: cv::pyrDown with explicit
// floor(width/2), floor(height/2), BORDER_REFLECT_101, four byte channels.
// Applies the separable [1,4,6,4,1] kernel with one final integer rounding.
// The following INTER_AREA stage is exposed separately below.
Result<Image> downsampleDjiHighPrecisionPyramid(ConstImageView image);
// CV_8UC4 INTER_AREA downscale stage; does not perform pyramid filtering.
Result<Image> resizeDjiHighPrecisionArea(ConstImageView image,
    std::size_t width = 768, std::size_t height = 96);
struct DjiHighPrecisionPreparedImage {
    Image image; // Resized 768x96 four-channel image.
    std::vector<float> color; // [1,3,96,768], RGB in [-1,1].
    std::vector<float> mask; // [1,3,96,768], repeated alpha in [0,1].
};
// Complete CV_8UC4 single-eye PreProcess. Each dimension must support the
// native two-stage downscale (input >=1536x192). No temporal state is updated.
Result<DjiHighPrecisionPreparedImage> prepareDjiHighPrecisionImage(ConstImageView image);
}
