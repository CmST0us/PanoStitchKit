#pragma once

// 融合的内部入口：接收内部的 View / Image，不做边界转换。
//
// NN 颜色那条链在内部就要调用融合，中间不该来回转一次表示——每转一次
// 就多一次拷贝，而这几张图是全景尺寸的。

#include <cstdint>
#include <vector>

#include "optical_flow_image.hpp"
#include "pano/recipes/studio1211/multiband.hpp"

namespace pano::recipes::studio1211 {

Result<Image> blendMultiBandLowHighFromViews(
    const View& imageL, const View& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const MultiBandOptions& options);

Result<Image> blendMultiBandWithGainFromViews(
    const View& imageL, const View& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const MultiBandGainMaps& gainMaps, const DiffuseGainParams& diffuse,
    std::int32_t bandStep);

Result<Image> blendNovelLinearWithGainFromViews(
    const View& imageL, const View& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const MultiBandGainMaps& gainMaps, const DiffuseGainParams& diffuse);

Result<Image> blendSeamLinearWithGainFromViews(
    const View& imageL, const View& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const std::vector<std::int32_t>& seamY, const MultiBandGainMaps& gainMaps,
    const DiffuseGainParams& diffuse);

}  // namespace pano::recipes::studio1211
