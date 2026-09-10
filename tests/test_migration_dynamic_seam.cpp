// 迁移等价性：动态接缝与旧的 seam.cpp 逐位相同。
//
// 求解器是**有状态**的：上一帧的接缝作为代价项之一，让接缝跨帧连续。
// 没有这一项，静止画面下接缝也会在等代价的区域里来回跳。所以这里连续跑
// 多帧，每帧比较接缝行与完整代价场。
//
// 掩码缩放是 openmcv2 的双线性：两个系数分别相乘再相加，不能改写成
// a+(b-a)t。这条是七组冻结差异的最后一组。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/seam.hpp"
#include "pano/recipes/studio1211/dynamic_seam.hpp"

namespace {

int failures = 0;
int comparisons = 0;
int seamsMoved = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

void compareMaskResize(std::mt19937& random) {
    std::uniform_int_distribution<int> byte(0, 255);
    const std::size_t geometry[][4] = {
        {64, 32, 128, 64}, {64, 32, 32, 16}, {33, 17, 47, 23},
        {8, 8, 8, 8},      {5, 3, 40, 24},
    };
    for (const auto& item : geometry) {
        std::vector<std::uint8_t> pixels(item[0] * item[1]);
        for (std::uint8_t& value : pixels) {
            value = static_cast<std::uint8_t>(byte(random));
        }
        panostitchkit::MaskView legacyMask{pixels.data(), item[0], item[1],
                                           item[0]};
        recipe::MaskSpan mask{pixels.data(), item[0], item[1], item[0]};
        auto legacy = panostitchkit::resizeDjiMcvLinearMask(legacyMask,
                                                            item[2], item[3]);
        auto migrated = recipe::resizeMcvLinearMask(mask, item[2], item[3]);
        if (!legacy || !migrated) {
            note("resizeMcvLinearMask status");
            return;
        }
        if (std::move(legacy).value() != std::move(migrated).value()) {
            note("resizeMcvLinearMask");
            return;
        }
        ++comparisons;
    }
}

void compareFinder(std::mt19937& random, std::size_t width,
                   std::size_t height, unsigned frames) {
    panostitchkit::DynamicSeamOptions legacyOptions;
    recipe::DynamicSeamOptions options;
    legacyOptions.seam_width = width;
    legacyOptions.seam_height = height;
    options.seamWidth = width;
    options.seamHeight = height;

    panostitchkit::DjiDynamicSeamFinder legacyFinder(legacyOptions);
    recipe::DynamicSeamFinder finder(options);

    std::uniform_real_distribution<float> value(-3.0F, 3.0F);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<std::int32_t> previousSeam;

    for (unsigned frame = 0; frame < frames; ++frame) {
        std::vector<float> flowUp(width * height * 2);
        std::vector<float> flowDown(width * height * 2);
        for (float& item : flowUp) item = value(random);
        for (float& item : flowDown) item = value(random);
        std::vector<std::uint8_t> maskUp(width * height);
        std::vector<std::uint8_t> maskDown(width * height);
        for (std::uint8_t& item : maskUp) {
            item = static_cast<std::uint8_t>(byte(random));
        }
        for (std::uint8_t& item : maskDown) {
            item = static_cast<std::uint8_t>(byte(random));
        }

        const panostitchkit::FlowFieldView legacyUp{flowUp.data(), width,
                                                    height, width * 2};
        const panostitchkit::FlowFieldView legacyDown{flowDown.data(), width,
                                                      height, width * 2};
        const host::FlowSpan up{flowUp.data(), width, height, width * 2};
        const host::FlowSpan down{flowDown.data(), width, height, width * 2};
        const panostitchkit::MaskView legacyMaskUp{maskUp.data(), width,
                                                   height, width};
        const panostitchkit::MaskView legacyMaskDown{maskDown.data(), width,
                                                     height, width};
        const recipe::MaskSpan maskSpanUp{maskUp.data(), width, height, width};
        const recipe::MaskSpan maskSpanDown{maskDown.data(), width, height,
                                            width};

        auto legacy = legacyFinder.compute(legacyUp, legacyDown, legacyMaskUp,
                                           legacyMaskDown);
        auto migrated = finder.compute(up, down, maskSpanUp, maskSpanDown);
        if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
            note("dynamic seam status");
            return;
        }
        if (!legacy) return;
        const auto a = std::move(legacy).value();
        const auto b = std::move(migrated).value();
        if (a.seam_y != b.seamY || a.cost.size() != b.cost.size()) {
            note("dynamic seam result");
            return;
        }
        for (std::size_t index = 0; index < a.cost.size(); ++index) {
            if (!sameBits(a.cost[index], b.cost[index])) {
                std::cerr << "  index " << index << " of " << a.cost.size()
                          << ": " << a.cost[index] << " vs " << b.cost[index]
                          << " (frame " << frame << ")\n";
                note("dynamic seam cost");
                return;
            }
        }
        if (legacyFinder.previousSmallSeam() != finder.previousSmallSeam()) {
            note("dynamic seam temporal state");
            return;
        }
        // 接缝要真的动过：一条恒定的接缝下逐位比较是恒真的。
        if (!previousSeam.empty() && a.seam_y != previousSeam) ++seamsMoved;
        previousSeam = a.seam_y;
        ++comparisons;
    }

    // reset 之后两侧的跨帧状态都必须清空。
    legacyFinder.resetTemporalState();
    finder.resetTemporalState();
    if (legacyFinder.previousSmallSeam() != finder.previousSmallSeam()) {
        note("dynamic seam reset");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareMaskResize(random);
    compareFinder(random, 120, 48, 4);
    compareFinder(random, 64, 30, 3);

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    if (seamsMoved == 0) {
        std::cerr << "the seam never moved between frames\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "dynamic seam migration equivalence ok (" << comparisons
              << " cases)\n";
    return 0;
}
