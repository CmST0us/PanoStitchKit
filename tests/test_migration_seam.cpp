// 迁移等价性：studio1211 配方的接缝求解与放大和旧的 findDjiHorizontalSeam /
// upscaleDji* 完全相同。
//
// 接缝的每一处决定该列取哪一路的像素，差一行在成片上就是一条可见的错位。
// 动态规划的平局规则尤其敏感：代价平坦区域里，平局取上还是取下会让整段
// 接缝偏移。因此这里特意构造大量平局。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "panostitchkit/seam.hpp"
#include "pano/recipes/studio1211/seam.hpp"

namespace {

int failures = 0;
int reported = 0;

void note(const char* what, std::size_t width, std::size_t height) {
    if (++reported <= 10) {
        std::cerr << what << " mismatch at " << width << 'x' << height << '\n';
    }
    ++failures;
}

void compareSeam(const std::vector<float>& cost, std::size_t width,
                 std::size_t height, float stepPenalty) {
    const auto legacy = panostitchkit::findDjiHorizontalSeam(cost, width,
                                                             height,
                                                             stepPenalty);
    const auto migrated = pano::recipes::studio1211::findHorizontalSeam(
        cost, width, height, stepPenalty);
    if (legacy.ok() != migrated.hasValue()) {
        note("findHorizontalSeam success/failure", width, height);
        return;
    }
    if (!legacy.ok()) return;
    if (legacy.value() != migrated.value()) {
        note("findHorizontalSeam value", width, height);
    }
}

void compareUpscale(const std::vector<std::int32_t>& seam,
                    std::size_t sourceWidth, std::size_t sourceHeight,
                    std::size_t destinationWidth,
                    std::size_t destinationHeight) {
    const auto legacy = panostitchkit::upscaleDjiSeamYPrecise(
        seam, sourceWidth, sourceHeight, destinationWidth, destinationHeight);
    const auto migrated = pano::recipes::studio1211::upscaleSeamPrecise(
        seam, sourceWidth, sourceHeight, destinationWidth, destinationHeight);
    if (legacy.ok() != migrated.hasValue()) {
        note("upscaleSeamPrecise success/failure", destinationWidth,
             destinationHeight);
        return;
    }
    if (!legacy.ok()) return;
    if (legacy.value() != migrated.value()) {
        note("upscaleSeamPrecise value", destinationWidth, destinationHeight);
    }
}

void compareAiBuffer(const std::vector<std::int32_t>& seam,
                     std::size_t destinationWidth,
                     std::size_t destinationHeight) {
    const auto legacy = panostitchkit::upscaleDjiAiSeamToBuffer(
        seam, destinationWidth, destinationHeight);
    const auto migrated = pano::recipes::studio1211::upscaleAiSeamToBuffer(
        seam, destinationWidth, destinationHeight);
    if (legacy.ok() != migrated.hasValue()) {
        note("upscaleAiSeamToBuffer success/failure", destinationWidth,
             destinationHeight);
        return;
    }
    if (!legacy.ok()) return;
    if (legacy.value() != migrated.value()) {
        note("upscaleAiSeamToBuffer value", destinationWidth,
             destinationHeight);
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x5345414dU};
    std::uniform_real_distribution<float> cost(0.0F, 10.0F);

    // 随机代价场：常规路径。
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{120, 48},
                              {64, 16},
                              {8, 8},
                              {1, 1},
                              {200, 3},
                              {3, 200}}) {
        for (float penalty : {0.0F, 0.1F, 1.0F, 100.0F}) {
            std::vector<float> values(shape.first * shape.second);
            for (float& value : values) value = cost(generator);
            compareSeam(values, shape.first, shape.second, penalty);
        }
    }

    // 全平局：平局规则决定整段接缝走向。顶边保持当前行、底边改选上方，
    // 这两条不同的规则只有在平局时才显现。
    for (const auto& shape : {std::pair<std::size_t, std::size_t>{120, 48},
                              {32, 5},
                              {16, 2}}) {
        std::vector<float> flat(shape.first * shape.second, 1.0F);
        for (float penalty : {0.0F, 0.1F}) {
            compareSeam(flat, shape.first, shape.second, penalty);
        }
        // 只有一行有更低代价：接缝应当被吸到那一行。
        for (std::size_t row = 0; row < shape.second; ++row) {
            std::vector<float> valley = flat;
            for (std::size_t x = 0; x < shape.first; ++x) {
                valley[row * shape.first + x] = 0.0F;
            }
            compareSeam(valley, shape.first, shape.second, 0.1F);
        }
    }

    // 非法输入两边必须同样拒绝。
    compareSeam({}, 0, 0, 0.1F);
    compareSeam({1.0F}, 1, 1, -1.0F);
    compareSeam({std::numeric_limits<float>::quiet_NaN()}, 1, 1, 0.1F);
    compareSeam({1.0F, 2.0F}, 2, 2, 0.1F);  // 尺寸与数据不符

    // 放大：覆盖放大、缩小、等尺寸与极端比例。
    std::uniform_int_distribution<int> row(0, 47);
    for (int round = 0; round < 20; ++round) {
        std::vector<std::int32_t> seam(120);
        for (std::int32_t& value : seam) value = row(generator);
        compareUpscale(seam, 120, 48, 3840, 1920);
        compareUpscale(seam, 120, 48, 7680, 3840);
        compareUpscale(seam, 120, 48, 60, 24);
        compareUpscale(seam, 120, 48, 120, 48);
        compareUpscale(seam, 120, 48, 1, 1);
        compareAiBuffer(seam, 3840, 1920);
        compareAiBuffer(seam, 960, 96);
    }
    // 边界行。
    compareUpscale(std::vector<std::int32_t>(120, 0), 120, 48, 3840, 1920);
    compareUpscale(std::vector<std::int32_t>(120, 47), 120, 48, 3840, 1920);
    // 越界的源行必须同样被拒绝。
    compareUpscale(std::vector<std::int32_t>(120, 48), 120, 48, 3840, 1920);
    compareUpscale(std::vector<std::int32_t>(120, -1), 120, 48, 3840, 1920);

    // 长度不为 120 的接缝退化为中心行，而不是失败。
    compareAiBuffer({}, 3840, 1920);
    compareAiBuffer(std::vector<std::int32_t>(119, 24), 3840, 1920);
    compareAiBuffer(std::vector<std::int32_t>(121, 24), 3840, 1921);
    compareAiBuffer({}, 0, 0);

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 seam solving matches the legacy implementation\n";
    return 0;
}
