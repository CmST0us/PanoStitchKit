#pragma once

// NN 颜色增益的内部入口与边界转换。
//
// 与融合同样的理由：内部这几步互相调用时不该来回转换表示，全景尺寸的图
// 每转一次就多一次拷贝。

#include "multiband_internal.hpp"
#include "optical_flow_image.hpp"

namespace pano::recipes::studio1211 {

Result<GainTexture> makeNnColorModelInputFromViews(const View& source,
                                                   std::int32_t cropY,
                                                   std::int32_t cropHeight);

Result<NnColorProcessorOutput> prepareNnColorGainsFromViews(
    const View& upperWarped, const View& lowerWarped,
    const NnColorOptions& options);

Result<NnColorBlendResult> blendNnColorMultiBandFromViews(
    const View& upperWarped, const View& lowerWarped,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const NnColorOptions& options, std::int32_t bandStep);

Result<NnColorBlendResult> blendNnColorNovelLinearFromViews(
    const View& upperWarped, const View& lowerWarped,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const NnColorOptions& options);

Result<NnColorBlendResult> blendNnColorSeamLinearFromViews(
    const View& upperWarped, const View& lowerWarped,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const std::vector<std::int32_t>& seamY, const NnColorOptions& options);

platforms::host::ImageBuffer toImageBuffer(Image&& image);
Result<View> toView(const platforms::host::ImageSpan& span);

}  // namespace pano::recipes::studio1211
