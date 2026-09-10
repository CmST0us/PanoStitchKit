// 迁移等价性：曝光块级增益场与旧的 exposure.cpp 逐位相同。
//
// 这条链把两路的曝光差异解成一张逐块增益场，中间经过九个阶段。它的每一步
// 都在 half 精度上累加，并且**跨帧有状态**——时域平滑要读上一帧的直方图与
// 块状态。只比单帧会放过所有与历史有关的错误。
//
// 所以这里连续跑多帧，每帧比较全部中间产物：预处理、块分析、初始增益、
// 后处理链的输出增益场、以及最终补偿后的两张图像。比较 float 位型。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/exposure.hpp"
#include "pano/recipes/studio1211/exposure_field.hpp"

namespace {

int failures = 0;
int framesCompared = 0;
int framesChanged = 0;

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

// 两路要相关但有可测的曝光差，否则求解器解出的都是单位增益。
Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, float exposureScale, unsigned seed) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> noise(-12, 12);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            const int base =
                40 + static_cast<int>((x * 150) / std::max<std::size_t>(width, 1)) +
                static_cast<int>((y * 40) / std::max<std::size_t>(height, 1)) +
                static_cast<int>(seed * 3);
            for (unsigned channel = 0; channel < 3; ++channel) {
                const float value =
                    static_cast<float>(base + noise(random) +
                                       static_cast<int>(channel) * 9) *
                    exposureScale;
                pixel[channel] = static_cast<std::uint8_t>(
                    std::min(std::max(static_cast<int>(value), 0), 255));
            }
            // 中间的行两路都有效，上下各留一段无效，形成重叠区。
            const bool inside = y * 8 > height && y * 8 < height * 7;
            pixel[3] = inside ? std::uint8_t{255} : std::uint8_t{0};
        }
    }
    return frame;
}

bool sameGains(const std::vector<panostitchkit::DjiExposureGain>& a,
               const std::vector<recipe::ExposureGain>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameBits(a[index].y_gain, b[index].y_gain) ||
            !sameBits(a[index].cr_gain, b[index].cr_gain) ||
            !sameBits(a[index].cb_gain, b[index].cb_gain) ||
            !sameBits(a[index].mean_gray, b[index].mean_gray)) {
            return false;
        }
    }
    return true;
}

bool sameGainField(const panostitchkit::DjiExposureGainField& a,
                   const recipe::ExposureGainField& b) {
    if (a.device_type != b.device_type) return false;
    if (!sameGains(a.upper, b.upper) || !sameGains(a.lower, b.lower)) {
        return false;
    }
    if (a.upper_vertical_alpha.size() != b.upper_vertical_alpha.size() ||
        a.lower_vertical_alpha.size() != b.lower_vertical_alpha.size()) {
        return false;
    }
    for (std::size_t index = 0; index < a.upper_vertical_alpha.size();
         ++index) {
        if (!sameBits(a.upper_vertical_alpha[index],
                      b.upper_vertical_alpha[index])) {
            return false;
        }
    }
    for (std::size_t index = 0; index < a.lower_vertical_alpha.size();
         ++index) {
        if (!sameBits(a.lower_vertical_alpha[index],
                      b.lower_vertical_alpha[index])) {
            return false;
        }
    }
    return true;
}

void compareChain(std::mt19937& random, std::size_t width, std::size_t height,
                  PixelFormat format, unsigned frames, const char* label) {
    panostitchkit::DjiExposureTemporalState legacyTemporal;
    recipe::ExposureTemporalState temporal;

    for (unsigned frame = 0; frame < frames; ++frame) {
        // 每帧曝光比略有变化，时域平滑才有东西可平滑。
        // 曝光比拉开到 1.25~1.4：差得太小时求解器解出单位增益，
        // 整条链的比较会退化成恒真。
        const float scale = 1.25F + 0.05F * static_cast<float>(frame);
        const Frame upper = makeFrame(random, width, height, format, 1.0F,
                                      frame);
        const Frame lower = makeFrame(random, width, height, format, scale,
                                      frame);

        auto legacyPrepass = panostitchkit::computeDjiExposureHistogramPrepass(
            upper.legacy(), lower.legacy());
        auto prepass = recipe::computeExposureHistogramPrepass(
            upper.migrated(), lower.migrated());
        if (!legacyPrepass || !prepass) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        const auto pa = std::move(legacyPrepass).value();
        const auto pb = std::move(prepass).value();
        if (pa.width != pb.width || pa.height != pb.height ||
            pa.comparison_mask != pb.comparison_mask ||
            pa.columns.size() != pb.columns.size()) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        for (std::size_t index = 0; index < pa.columns.size(); ++index) {
            if (pa.columns[index].upper_histogram !=
                    pb.columns[index].upper_histogram ||
                pa.columns[index].lower_histogram !=
                    pb.columns[index].lower_histogram ||
                pa.columns[index].upper_valid_height !=
                    pb.columns[index].upper_valid_height ||
                pa.columns[index].lower_valid_height !=
                    pb.columns[index].lower_valid_height ||
                pa.columns[index].valid_pair_count !=
                    pb.columns[index].valid_pair_count ||
                pa.columns[index].gray_info != pb.columns[index].gray_info) {
                note(label);
                return;
            }
        }

        auto legacyAnalysis =
            panostitchkit::computeDjiExposureBlockAnalysis(pa);
        auto analysis = recipe::computeExposureBlockAnalysis(pb);
        if (!legacyAnalysis || !analysis) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        auto aa = std::move(legacyAnalysis).value();
        auto ab = std::move(analysis).value();
        if (aa.blocks.size() != ab.blocks.size() ||
            aa.layout.block_end_columns != ab.layout.block_end_columns) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }

        // 逐列有效高度来自预处理；两侧用同一份，差异只可能来自统计核本身。
        panostitchkit::DjiExposureStatisticsOptions legacyStatsOptions;
        recipe::ExposureStatisticsOptions statsOptions;
        for (const auto& column : pa.columns) {
            legacyStatsOptions.upper_valid_height.push_back(
                column.upper_valid_height);
            legacyStatsOptions.lower_valid_height.push_back(
                column.lower_valid_height);
        }
        statsOptions.upper_valid_height = legacyStatsOptions.upper_valid_height;
        statsOptions.lower_valid_height = legacyStatsOptions.lower_valid_height;

        auto legacyStats = panostitchkit::computeDjiExposureColumnStatistics(
            upper.legacy(), lower.legacy(), pa.maskView(), legacyStatsOptions);
        auto stats = recipe::computeExposureColumnStatistics(
            upper.migrated(), lower.migrated(), pb.maskView(), statsOptions);
        if (!legacyStats || !stats) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        const auto sa = std::move(legacyStats).value();
        const auto sb = std::move(stats).value();
        if (sa.size() != sb.size()) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }

        auto legacyBlocks = panostitchkit::aggregateDjiExposureBlockStatistics(
            sa, aa.layout.block_end_columns);
        auto blocks = recipe::aggregateExposureBlockStatistics(
            sb, ab.layout.block_end_columns);
        if (!legacyBlocks || !blocks) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        const auto ba = std::move(legacyBlocks).value();
        const auto bb = std::move(blocks).value();

        std::vector<panostitchkit::DjiExposureBlockGains> legacyGains;
        std::vector<recipe::ExposureBlockGains> gains;
        for (std::size_t index = 0; index < ba.size(); ++index) {
            const auto legacyWeights =
                panostitchkit::djiAdjustExposureSolveWeights({});
            const recipe::SolveWeights migratedWeights =
                recipe::adjustSolveWeights({});
            legacyGains.push_back(
                panostitchkit::djiSolveExposureBlockGains(
                    ba[index], legacyWeights, aa.blocks[index]).gains);
            gains.push_back(recipe::solveExposureBlockGains(
                                bb[index], migratedWeights, ab.blocks[index])
                                .gains);
            const auto& x = legacyGains.back();
            const auto& y = gains.back();
            const std::vector<panostitchkit::DjiExposureGain> xs{x.upper,
                                                                 x.lower};
            const std::vector<recipe::ExposureGain> ys{y.upper, y.lower};
            if (!sameGains(xs, ys)) {
                note(label);
                return;
            }
        }

        auto legacyField = panostitchkit::postProcessDjiExposureGains(
            legacyGains, aa, width, &legacyTemporal);
        auto field = recipe::postProcessExposureGains(gains, ab, width,
                                                      &temporal);
        if (!legacyField || !field) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        const auto fa = std::move(legacyField).value();
        const auto fb = std::move(field).value();
        if (!sameGainField(fa, fb)) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }

        auto legacyApplied = panostitchkit::applyDjiExposureCompensation(
            upper.legacy(), lower.legacy(), fa);
        auto applied = recipe::applyExposureCompensation(
            upper.migrated(), lower.migrated(), fb);
        if (!legacyApplied || !applied) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        const auto ca = std::move(legacyApplied).value();
        const auto cb = std::move(applied).value();
        if (ca.upper.pixels != cb.upper.pixels ||
            ca.lower.pixels != cb.lower.pixels) {
            note(label); std::cerr << "  stage line " << __LINE__ << "\n";
            return;
        }
        // 补偿必须真的改了像素，否则整条链的比较是恒真的。
        if (ca.upper.pixels != upper.pixels ||
            ca.lower.pixels != lower.pixels) {
            ++framesChanged;
        }
        ++framesCompared;
    }
}

void compareScalarHelpers() {
    for (std::size_t width : {std::size_t{64}, std::size_t{960},
                              std::size_t{1920}, std::size_t{3840}}) {
        if (!sameBits(panostitchkit::djiExposureCurveFilterAlpha(width),
                      recipe::exposureCurveFilterAlpha(width))) {
            note("exposureCurveFilterAlpha");
            return;
        }
    }
    std::mt19937 random(7U);
    std::uniform_int_distribution<std::int32_t> count(0, 5000);
    for (unsigned trial = 0; trial < 64; ++trial) {
        std::array<std::int32_t, 24> upper{};
        std::array<std::int32_t, 24> lower{};
        for (unsigned bin = 0; bin < 24; ++bin) {
            upper[bin] = count(random);
            lower[bin] = count(random);
        }
        const auto a = panostitchkit::djiAnalyzeExposureHistograms(upper, lower);
        const auto b = recipe::analyzeExposureHistograms(upper, lower);
        if (!sameBits(a.cosine_similarity, b.cosine_similarity) ||
            !sameBits(a.peak_mass, b.peak_mass) ||
            !sameBits(a.spread_mass, b.spread_mass) ||
            a.upper_peak_bin != b.upper_peak_bin ||
            a.lower_peak_bin != b.lower_peak_bin) {
            note("analyzeExposureHistograms");
            return;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareScalarHelpers();
    // 连续多帧：时域平滑与状态刷新只有跨帧才会显现。
    compareChain(random, 256, 96, PixelFormat::rgba8, 4, "rgba chain");
    compareChain(random, 192, 64, PixelFormat::bgra8, 3, "bgra chain");
    compareChain(random, 128, 48, PixelFormat::rgba8, 2, "small chain");

    if (framesCompared == 0) {
        std::cerr << "no frames were compared\n";
        ++failures;
    }
    // 至少一帧的补偿要真的改动像素；全部无改动说明求解器解出的都是单位
    // 增益，整条链的逐位比较就退化成恒真。
    if (framesChanged == 0) {
        std::cerr << "exposure compensation never changed any pixel\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "exposure field migration equivalence ok ("
              << framesCompared << " frames)\n";
    return 0;
}
