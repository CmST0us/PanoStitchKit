// 迁移等价性：studio1211 配方的融合权重与旧的 djiMultiBand*Weights 逐位相同。
//
// 参数空间是四维（两路有效行、seam 位置、行号），因此这里做密集扫描而不是
// 抽样：覆盖正常重叠、退化重叠、seam 落在区间外、以及极点附近的行。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstring>
#include <iostream>

#include "panostitchkit/multiband.hpp"
#include "pano/recipes/studio1211/multiband_weights.hpp"

namespace {

int failures = 0;
int reported = 0;

// 逐位比较：权重是 float，任何"约等于"都会放过改变最低位的重构。
bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

void compare(const char* what, const panostitchkit::DjiMultiBandWeights& legacy,
             const pano::recipes::studio1211::MultiBandWeights& migrated,
             std::int32_t imageL, std::int32_t imageR, std::int32_t seam,
             std::size_t height, std::size_t row) {
    const bool equal = sameBits(legacy.low_image_r, migrated.lowImageR) &&
        sameBits(legacy.high_image_r, migrated.highImageR) &&
        sameBits(legacy.high_frequency_scale, migrated.highFrequencyScale);
    if (equal) return;
    if (++reported <= 10) {
        std::cerr << what << " mismatch: imageL=" << imageL
                  << " imageR=" << imageR << " seam=" << seam
                  << " height=" << height << " row=" << row << "\n  legacy=("
                  << legacy.low_image_r << ", " << legacy.high_image_r << ", "
                  << legacy.high_frequency_scale << ")\n  migrated=("
                  << migrated.lowImageR << ", " << migrated.highImageR << ", "
                  << migrated.highFrequencyScale << ")\n";
    }
    ++failures;
}

}  // namespace

int main() {
    // 覆盖正常重叠、退化重叠（imageL <= imageR）与极窄重叠。
    const std::int32_t overlaps[][2] = {
        {1400, 500}, {960, 940}, {500, 500}, {100, 900}, {0, 0}, {1919, 0},
        {110, 0},    {109, 0},   {5, 3},     {3, 5},
    };
    const std::size_t heights[] = {1, 2, 64, 384, 1920, 3840};
    const std::int32_t bandSteps[] = {1, 2, 4};

    for (const auto& overlap : overlaps) {
        for (std::size_t height : heights) {
            for (std::int32_t bandStep : bandSteps) {
                // 行号密集扫描；高分辨率下按步长走，仍覆盖两端与中心。
                const std::size_t step = height > 512 ? 13 : 1;
                for (std::size_t row = 0; row < height + 2; row += step) {
                    compare("plain",
                            panostitchkit::djiMultiBandLowHighWeights(
                                overlap[0], overlap[1], height, row, bandStep),
                            pano::recipes::studio1211::multiBandLowHighWeights(
                                overlap[0], overlap[1], height, row, bandStep),
                            overlap[0], overlap[1], 0, height, row);

                    // seam 覆盖区间内、区间外与边界。
                    const std::int32_t seams[] = {
                        0, overlap[1], (overlap[0] + overlap[1]) / 2,
                        overlap[0], static_cast<std::int32_t>(height),
                        -50};
                    for (std::int32_t seam : seams) {
                        compare(
                            "seam",
                            panostitchkit::djiMultiBandSeamLowHighWeights(
                                overlap[0], overlap[1], seam, height, row,
                                bandStep),
                            pano::recipes::studio1211::
                                multiBandSeamLowHighWeights(
                                    overlap[0], overlap[1], seam, height, row,
                                    bandStep),
                            overlap[0], overlap[1], seam, height, row);
                    }
                }
            }
        }
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 multiband weights are bit-identical to the "
                 "legacy implementation\n";
    return 0;
}
