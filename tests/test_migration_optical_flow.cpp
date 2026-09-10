// 迁移等价性：传统 PISFlowAB 光流与旧的 flow.cpp 逐位相同。
//
// 这条链解出两路的双向位移场，用来把重叠区对齐后再混合。金字塔的层数与
// 降采样核、patch 的搜索顺序与平局规则、边框的去除与对称化都是数值契约：
// 位移差半个像素，成片上是接缝处的重影。
//
// 时域滤波跨帧有状态，所以连续跑多帧比较。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/flow.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"

namespace {

int failures = 0;
int framesCompared = 0;
int nonZeroFlows = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;
using panostitchkit::ConstImageView;
using panostitchkit::PixelFormat;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

struct Frame {
    std::vector<std::uint8_t> pixels;
    std::size_t width = 0;
    std::size_t height = 0;
    PixelFormat format = PixelFormat::rgba8;

    ConstImageView legacy() const {
        return ConstImageView{pixels.data(), width, height, width * 4, format};
    }
    host::ImageSpan migrated() const {
        pano::ImageDescriptor descriptor;
        descriptor.width = static_cast<std::uint32_t>(width);
        descriptor.height = static_cast<std::uint32_t>(height);
        descriptor.sample = pano::SampleType::unorm8;
        descriptor.channels = format == PixelFormat::bgra8
                                  ? pano::ChannelOrder::bgra
                                  : pano::ChannelOrder::rgba;
        descriptor.hasAlpha = true;
        return host::ImageSpan{pixels.data(), width * 4, descriptor};
    }
};

// 两路要有**可测的位移**，否则解出的光流全是零，逐位比较退化成恒真。
// 这里让第二路整体平移若干像素，并加入纹理让 patch 匹配有信息可用。
Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, int shiftX, int shiftY, unsigned seed) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> noise(-6, 6);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            const int sx = static_cast<int>(x) + shiftX;
            const int sy = static_cast<int>(y) + shiftY;
            // 棋盘加斜条纹：两个方向都有梯度，patch 匹配才不退化。
            const int checker = ((sx / 7 + sy / 5) % 2) * 90;
            const int stripe = ((sx * 3 + sy * 2) % 37) * 4;
            for (unsigned channel = 0; channel < 3; ++channel) {
                const int value = 40 + checker + stripe + noise(random) +
                                  static_cast<int>(channel * 11 + seed * 5);
                pixel[channel] = static_cast<std::uint8_t>(
                    std::min(std::max(value, 0), 255));
            }
            pixel[3] = 255;
        }
    }
    return frame;
}

bool sameFlow(const panostitchkit::FlowField& a, const host::FlowBuffer& b) {
    if (a.width != b.width || a.height != b.height ||
        a.row_stride != b.rowStride || a.values.size() != b.values.size()) {
        return false;
    }
    for (std::size_t index = 0; index < a.values.size(); ++index) {
        if (!sameBits(a.values[index], b.values[index])) return false;
    }
    return true;
}

bool anyNonZero(const std::vector<float>& values) {
    for (float value : values) {
        if (value != 0.0F) return true;
    }
    return false;
}

void compareChain(std::mt19937& random, std::size_t width, std::size_t height,
                  PixelFormat format, int coarsestScale, bool productFilter,
                  unsigned frames, const char* label) {
    panostitchkit::DjiPisTemporalState legacyState;
    recipe::PisTemporalState state;

    for (unsigned frame = 0; frame < frames; ++frame) {
        const Frame first = makeFrame(random, width, height, format, 0, 0,
                                      frame);
        // 每帧位移不同，时域滤波才有东西可滤。
        const Frame second =
            makeFrame(random, width, height, format,
                      2 + static_cast<int>(frame), 1, frame);

        panostitchkit::DjiPisFlowOptions legacyOptions;
        legacyOptions.coarsest_scale = coarsestScale;
        legacyOptions.apply_product_filter = productFilter;
        recipe::PisFlowOptions options;
        options.coarsestScale = coarsestScale;
        options.applyProductFilter = productFilter;

        auto legacy = panostitchkit::estimateDjiPisFlow(
            first.legacy(), second.legacy(), legacyOptions, &legacyState);
        auto migrated = recipe::estimatePisFlow(
            first.migrated(), second.migrated(), options, &state);
        if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
            note(label);
            return;
        }
        if (!legacy) return;
        const auto a = std::move(legacy).value();
        const auto b = std::move(migrated).value();
        if (!sameFlow(a.first_to_second, b.firstToSecond) ||
            !sameFlow(a.second_to_first, b.secondToFirst) ||
            !sameFlow(a.alignment, b.alignment) ||
            !sameFlow(a.first_to_second_grid, b.firstToSecondGrid) ||
            !sameFlow(a.second_to_first_grid, b.secondToFirstGrid) ||
            !sameFlow(a.alignment_grid, b.alignmentGrid) ||
            a.computation_width != b.computationWidth ||
            a.computation_height != b.computationHeight ||
            a.horizontal_border != b.horizontalBorder ||
            !sameBits(a.flow_scale_w, b.flowScaleW) ||
            !sameBits(a.flow_scale_h, b.flowScaleH) ||
            legacyState.initialized() != state.initialized()) {
            note(label);
            return;
        }
        if (anyNonZero(a.alignment.values)) ++nonZeroFlows;

        // warp：把解出的场用回图像。
        auto legacyWarped = panostitchkit::warpDjiFlowAlignedPair(
            first.legacy(), second.legacy(), a);
        auto warped = recipe::warpFlowAlignedPair(first.migrated(),
                                                  second.migrated(), b);
        if (!legacyWarped || !warped) {
            note(label);
            return;
        }
        const auto wa = std::move(legacyWarped).value();
        const auto wb = std::move(warped).value();
        if (wa.upper.pixels != wb.upper.pixels ||
            wa.lower.pixels != wb.lower.pixels) {
            note(label);
            return;
        }

        // 遮罩边界：两个阈值都覆盖。
        for (float threshold : {0.5F, 0.99F}) {
            auto legacyBounds = panostitchkit::updateDjiWarpedMaskBoundaries(
                wa.upper.view(), wa.lower.view(), threshold);
            auto bounds = recipe::updateWarpedMaskBoundaries(
                wb.upper.span(), wb.lower.span(), threshold);
            if (!legacyBounds || !bounds) {
                note(label);
                return;
            }
            const auto ba = std::move(legacyBounds).value();
            const auto bb = std::move(bounds).value();
            if (ba.imageL_last_valid_row != bb.firstImageLastValidRow ||
                ba.imageR_first_valid_row != bb.secondImageFirstValidRow) {
                note(label);
                return;
            }
        }
        ++framesCompared;
    }

    // reset 之后两侧都必须回到未初始化。
    legacyState.reset();
    state.reset();
    if (legacyState.initialized() != state.initialized()) {
        note("temporal reset");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    // 两档金字塔 × 开关产品滤波 × 两种通道顺序。
    compareChain(random, 128, 64, PixelFormat::rgba8, 1, true, 3, "scale1");
    compareChain(random, 128, 64, PixelFormat::bgra8, 1, true, 2, "bgra");
    compareChain(random, 160, 80, PixelFormat::rgba8, 2, true, 2, "scale2");
    compareChain(random, 128, 64, PixelFormat::rgba8, 1, false, 2,
                 "no product filter");

    if (framesCompared == 0) {
        std::cerr << "no frames were compared\n";
        ++failures;
    }
    // 全零光流下逐位比较是恒真的：确认至少解出过一次非零位移。
    if (nonZeroFlows == 0) {
        std::cerr << "every estimated flow was all zeros\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "optical flow migration equivalence ok (" << framesCompared
              << " frames)\n";
    return 0;
}
