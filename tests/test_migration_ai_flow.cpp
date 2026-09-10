// 迁移等价性：AI 路径的 PISFlowAi 与旧的 pis_flow_ai.cpp 逐位相同。
//
// 模型推理是无运行时依赖的 CPU 实现，权重是提取出来的数据资产。它的
// 后处理链（融合 → 时序 → 5×5 → 边界接合）与传统路径不同：融合先按
// maxclip 限制反向候选再按绝对值取强者，卷积保留完整二维累加。
//
// 时序滤波跨帧有状态，所以连续跑多帧。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/flow.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"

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

Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, int shiftX, int shiftY, unsigned seed) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> noise(-5, 5);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            const int sx = static_cast<int>(x) + shiftX;
            const int sy = static_cast<int>(y) + shiftY;
            const int checker = ((sx / 9 + sy / 6) % 2) * 80;
            const int stripe = ((sx * 5 + sy * 3) % 41) * 4;
            for (unsigned channel = 0; channel < 3; ++channel) {
                const int value = 45 + checker + stripe + noise(random) +
                                  static_cast<int>(channel * 9 + seed * 4);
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

// 固定 960×96 的模型输入：直接比较推理输出，这是整条链最上游的一步。
void compareModel(std::mt19937& random, PixelFormat format) {
    const Frame first = makeFrame(random, 960, 96, format, 0, 0, 1);
    const Frame second = makeFrame(random, 960, 96, format, 3, 1, 1);
    auto legacy = panostitchkit::runDjiPisFlowAiModel(first.legacy(),
                                                      second.legacy());
    auto migrated = recipe::runAiFlowModel(first.migrated(),
                                           second.migrated());
    if (!legacy || !migrated) {
        note("runAiFlowModel status");
        return;
    }
    const auto a = std::move(legacy).value();
    const auto b = std::move(migrated).value();
    if (!sameFlow(a.first_to_second, b.firstToSecond) ||
        !sameFlow(a.second_to_first, b.secondToFirst)) {
        note("runAiFlowModel");
        return;
    }
    if (anyNonZero(a.first_to_second.values)) ++nonZeroFlows;
}

void compareChain(std::mt19937& random, std::size_t width, std::size_t height,
                  PixelFormat format, bool productFilter, bool wrapEdges,
                  unsigned frames, const char* label) {
    panostitchkit::DjiPisFlowAiTemporalState legacyState;
    recipe::AiTemporalState state;

    for (unsigned frame = 0; frame < frames; ++frame) {
        const Frame first = makeFrame(random, width, height, format, 0, 0,
                                      frame);
        const Frame second =
            makeFrame(random, width, height, format,
                      2 + static_cast<int>(frame), 1, frame);

        panostitchkit::DjiPisFlowAiOptions legacyOptions;
        legacyOptions.apply_product_filter = productFilter;
        legacyOptions.apply_wrap_edge_process = wrapEdges;
        recipe::AiFlowOptions options;
        options.applyProductFilter = productFilter;
        options.applyWrapEdgeProcess = wrapEdges;

        auto legacy = panostitchkit::estimateDjiPisFlowAi(
            first.legacy(), second.legacy(), legacyOptions, &legacyState);
        auto migrated = recipe::estimateAiFlow(
            first.migrated(), second.migrated(), options, &state);
        if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
            note(label);
            return;
        }
        if (!legacy) return;
        const auto a = std::move(legacy).value();
        const auto b = std::move(migrated).value();
        if (!sameFlow(a.model_output.first_to_second,
                      b.modelOutput.firstToSecond) ||
            !sameFlow(a.model_output.second_to_first,
                      b.modelOutput.secondToFirst) ||
            !sameFlow(a.alignment_grid, b.alignmentGrid) ||
            !sameFlow(a.alignment, b.alignment) ||
            !sameFlow(a.first_to_second_grid, b.firstToSecondGrid) ||
            !sameFlow(a.second_to_first_grid, b.secondToFirstGrid) ||
            a.computation_width != b.computationWidth ||
            a.computation_height != b.computationHeight ||
            !sameBits(a.flow_scale_w, b.flowScaleW) ||
            !sameBits(a.flow_scale_h, b.flowScaleH) ||
            a.flow_thresholds.size() != b.flowThresholds.size() ||
            legacyState.initialized() != state.initialized()) {
            note(label);
            return;
        }
        for (std::size_t index = 0; index < a.flow_thresholds.size();
             ++index) {
            if (!sameBits(a.flow_thresholds[index], b.flowThresholds[index])) {
                note(label);
                return;
            }
        }
        if (anyNonZero(a.alignment.values)) ++nonZeroFlows;

        auto legacyWarped = panostitchkit::warpDjiFlowAlignedPair(
            first.legacy(), second.legacy(), a);
        auto warped = recipe::warpAiFlowAlignedPair(first.migrated(),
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
        ++framesCompared;
    }

    legacyState.reset();
    state.reset();
    if (legacyState.initialized() != state.initialized()) {
        note("ai temporal reset");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareModel(random, PixelFormat::rgba8);
    compareModel(random, PixelFormat::bgra8);

    compareChain(random, 480, 48, PixelFormat::rgba8, true, true, 3, "rgba");
    compareChain(random, 480, 48, PixelFormat::bgra8, true, true, 2, "bgra");
    compareChain(random, 320, 32, PixelFormat::rgba8, false, true, 2,
                 "no product filter");
    compareChain(random, 320, 32, PixelFormat::rgba8, true, false, 2,
                 "no wrap edges");

    if (framesCompared == 0) {
        std::cerr << "no frames were compared\n";
        ++failures;
    }
    // 全零光流下逐位比较是恒真的。
    if (nonZeroFlows == 0) {
        std::cerr << "every estimated flow was all zeros\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "ai flow migration equivalence ok (" << framesCompared
              << " frames)\n";
    return 0;
}
