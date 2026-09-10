// 迁移等价性：studio1211 配方的补偿 alpha 曲线与旧的 createDjiCompensationAlpha
// 逐位相同。
//
// 这条曲线决定补偿增益在接缝两侧如何淡入淡出。它是 P0 记录的七组冻结差异
// 之一（compensation_alpha），因此这次迁移同时是对 fp-contract 纪律的检验：
// 源文件内的 `#pragma clang fp contract(off)` 必须一并迁移，否则结果会变。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "panostitchkit/compensation_alpha.hpp"
#include "pano/recipes/studio1211/compensation_alpha.hpp"

namespace {

int failures = 0;
int reported = 0;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

void note(const char* what, std::size_t height, float extent) {
    if (++reported <= 10) {
        std::cerr << what << " mismatch at height=" << height
                  << " extent=" << extent << '\n';
    }
    ++failures;
}

bool sameCurve(const std::vector<float>& legacy,
               const std::vector<float>& migrated) {
    if (legacy.size() != migrated.size()) return false;
    for (std::size_t index = 0; index < legacy.size(); ++index) {
        if (!sameBits(legacy[index], migrated[index])) return false;
    }
    return true;
}

void compareCurve(std::size_t height, float extent, float shape,
                  float start, float end) {
    panostitchkit::DjiCompensationAlphaOptions legacyOptions;
    legacyOptions.height = height;
    legacyOptions.extent_scale = extent;
    legacyOptions.shape = shape;
    legacyOptions.exponent_start = start;
    legacyOptions.exponent_end = end;

    pano::recipes::studio1211::CompensationAlphaOptions migratedOptions;
    migratedOptions.height = height;
    migratedOptions.extentScale = extent;
    migratedOptions.shape = shape;
    migratedOptions.exponentStart = start;
    migratedOptions.exponentEnd = end;

    const auto legacy =
        panostitchkit::createDjiCompensationAlpha(legacyOptions);
    const auto migrated =
        pano::recipes::studio1211::createCompensationAlpha(migratedOptions);
    if (legacy.ok() != migrated.hasValue()) {
        note("createCompensationAlpha success/failure", height, extent);
        return;
    }
    if (!legacy.ok()) return;
    if (!sameCurve(legacy.value(), migrated.value())) {
        note("createCompensationAlpha value", height, extent);
    }
}

void compareLayout(std::size_t height, float extent) {
    panostitchkit::DjiCompensationAlphaOptions legacyOptions;
    legacyOptions.height = height;
    legacyOptions.extent_scale = extent;
    pano::recipes::studio1211::CompensationAlphaOptions migratedOptions;
    migratedOptions.height = height;
    migratedOptions.extentScale = extent;

    const auto legacy =
        panostitchkit::createDjiCompensationAlphaLayout(legacyOptions);
    const auto migrated =
        pano::recipes::studio1211::createCompensationAlphaLayout(
            migratedOptions);
    if (legacy.ok() != migrated.hasValue()) {
        note("layout success/failure", height, extent);
        return;
    }
    if (!legacy.ok()) return;
    for (std::size_t side = 0; side < 2; ++side) {
        if (!sameCurve(legacy.value().main[side], migrated.value().main[side]) ||
            !sameCurve(legacy.value().caps[side], migrated.value().caps[side]) ||
            !sameCurve(legacy.value().secondary[side],
                       migrated.value().secondary[side])) {
            note("layout value", height, extent);
            return;
        }
    }
}

}  // namespace

int main() {
    // 常用高度与 extent，含产品实际使用的取值。
    const std::size_t heights[] = {1, 2, 5, 36, 48, 96, 110, 384, 960, 1920,
                                   3840};
    const float extents[] = {1.0F, 1.0009765625F, 1.05F, 1.25F, 1.5F, 2.0F,
                             3.0F};
    for (std::size_t height : heights) {
        for (float extent : extents) {
            compareCurve(height, extent, 0.15F, 2.7F, 0.02222222276031971F);
            // 次级曲线的参数。
            compareCurve(height, extent, 0.8F, 2.7F, 0.02857142873108387F);
            compareLayout(height, extent);
        }
    }

    // shape 的边界：0 与 1 分别让过渡段退化。
    for (float shape : {0.0F, 0.001F, 0.5F, 0.999F, 1.0F}) {
        compareCurve(96, 1.25F, shape, 2.7F, 0.02222222276031971F);
    }
    // 指数端点相等时 slope 为零。
    compareCurve(96, 1.25F, 0.15F, 1.0F, 1.0F);
    compareCurve(96, 1.25F, 0.15F, 0.0F, 0.0F);

    // 非法参数两边同样拒绝。
    compareCurve(0, 1.0F, 0.15F, 2.7F, 0.02F);
    compareCurve(16385, 1.0F, 0.15F, 2.7F, 0.02F);
    compareCurve(96, 0.0F, 0.15F, 2.7F, 0.02F);
    compareCurve(96, -1.0F, 0.15F, 2.7F, 0.02F);
    compareCurve(96, 1.0F, 1.5F, 2.7F, 0.02F);
    compareCurve(96, 1.0F, 0.15F, -1.0F, 0.02F);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    compareCurve(96, nan, 0.15F, 2.7F, 0.02F);
    compareCurve(96, 1.0F, nan, 2.7F, 0.02F);
    // extent < 1 时布局必须拒绝。
    compareLayout(96, 0.5F);

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 compensation alpha is bit-identical to the "
                 "legacy implementation\n";
    return 0;
}
