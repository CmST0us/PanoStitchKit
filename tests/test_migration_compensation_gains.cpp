// 迁移等价性：studio1211 配方的补偿增益求解与旧的 dji* 逐位相同。
//
// 这是光度补偿分支最多的一段：分类、峰值、分散、相似度、重叠有效性、
// 均值比各自带阈值，组合出十几条路径。随机输入只会命中其中少数几条，
// 因此这里既做随机扫描，也**显式构造**每条分支的触发条件。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"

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

void note(const char* what) {
    if (++reported <= 10) std::cerr << what << " mismatch\n";
    ++failures;
}

struct Inputs {
    std::size_t blocks = 4;
    std::size_t width = 64;
    std::vector<float> means0, means1, similarity, peakMass, spread;
    std::vector<std::int32_t> classes, overlapValid;
    std::vector<float> mismatch, coverage;
    std::vector<std::int32_t> counts;
    std::vector<float> y, cr, cb;
    std::vector<std::int32_t> ends;
    std::array<std::vector<float>, 6> previous;
    std::array<std::vector<float>, 6> factorValues;
};

Inputs makeInputs(std::mt19937& generator, std::size_t blocks,
                  std::size_t width) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_int_distribution<int> classification(0, 4);
    Inputs in;
    in.blocks = blocks;
    in.width = width;
    for (std::size_t index = 0; index < blocks; ++index) {
        in.means0.push_back(0.05F + unit(generator) * 0.9F);
        in.means1.push_back(0.05F + unit(generator) * 0.9F);
        in.similarity.push_back(unit(generator));
        in.peakMass.push_back(unit(generator));
        in.spread.push_back(unit(generator) * 0.5F);
        in.classes.push_back(classification(generator));
        in.overlapValid.push_back(generator() % 2);
        in.mismatch.push_back(unit(generator));
        in.coverage.push_back(unit(generator));
        in.ends.push_back(static_cast<std::int32_t>(
            (index + 1) * width / blocks));
    }
    in.ends.back() = static_cast<std::int32_t>(width);
    in.counts.resize(width * 4);
    in.y.resize(width * 4);
    in.cr.resize(width * 4);
    in.cb.resize(width * 4);
    for (std::size_t index = 0; index < width * 4; ++index) {
        in.counts[index] = static_cast<std::int32_t>(1 + generator() % 64);
        in.y[index] = unit(generator) * 40.0F;
        in.cr[index] = unit(generator) * 40.0F;
        in.cb[index] = unit(generator) * 40.0F;
    }
    for (auto& channel : in.previous) {
        channel.assign(blocks, 1.0F);
        for (float& value : channel) value = 0.9F + unit(generator) * 0.2F;
    }
    for (auto& channel : in.factorValues) {
        channel.assign(blocks, 0.0F);
        for (float& value : channel) value = unit(generator) * 100.0F;
    }
    return in;
}

void compare(const Inputs& in, const char* label) {
    panostitchkit::DjiCompensationGrayStatistics legacyGray;
    pano::recipes::studio1211::CompensationGrayStatistics migratedGray;
    legacyGray.means[0] = in.means0;
    legacyGray.means[1] = in.means1;
    legacyGray.similarity = in.similarity;
    legacyGray.peak_mass = in.peakMass;
    legacyGray.spread = in.spread;
    migratedGray.means[0] = in.means0;
    migratedGray.means[1] = in.means1;
    migratedGray.similarity = in.similarity;
    migratedGray.peakMass = in.peakMass;
    migratedGray.spread = in.spread;
    for (std::size_t index = 0; index < in.blocks; ++index) {
        legacyGray.metadata[384 + index] =
            static_cast<std::uint32_t>(in.classes[index]);
        migratedGray.metadata[384 + index] =
            static_cast<std::uint32_t>(in.classes[index]);
    }

    panostitchkit::DjiCompensationAreas legacyAreas;
    pano::recipes::studio1211::CompensationAreas migratedAreas;
    legacyAreas.overlap_valid = in.overlapValid;
    legacyAreas.mismatch = in.mismatch;
    legacyAreas.coverage = in.coverage;
    migratedAreas.overlapValid = in.overlapValid;
    migratedAreas.mismatch = in.mismatch;
    migratedAreas.coverage = in.coverage;

    const auto legacyFactors = panostitchkit::adjustDjiCompensationGainFactors(
        legacyGray, legacyAreas);
    const auto migratedFactors =
        pano::recipes::studio1211::adjustGainFactors(migratedGray,
                                                     migratedAreas);
    if (legacyFactors.ok() != migratedFactors.hasValue()) {
        note("adjustGainFactors success/failure");
        return;
    }
    if (!legacyFactors.ok()) return;
    for (std::size_t channel = 0; channel < 6; ++channel) {
        for (std::size_t index = 0; index < in.blocks; ++index) {
            if (!sameBits(legacyFactors.value().values[channel][index],
                          migratedFactors.value().values[channel][index])) {
                note(label);
                return;
            }
        }
    }

    panostitchkit::DjiCompensationColorStatistics legacyColor;
    pano::recipes::studio1211::CompensationColorStatistics migratedColor;
    legacyColor.counts = in.counts;
    legacyColor.y = in.y;
    legacyColor.cr = in.cr;
    legacyColor.cb = in.cb;
    migratedColor.counts = in.counts;
    migratedColor.y = in.y;
    migratedColor.cr = in.cr;
    migratedColor.cb = in.cb;

    panostitchkit::DjiCompensationBlocks legacyBlocks;
    pano::recipes::studio1211::CompensationBlocks migratedBlocks;
    legacyBlocks.ends = in.ends;
    migratedBlocks.ends = in.ends;

    panostitchkit::DjiCompensationBlockGains legacyPrevious;
    pano::recipes::studio1211::CompensationBlockGains migratedPrevious;
    legacyPrevious.values = in.previous;
    migratedPrevious.values = in.previous;

    const auto legacyGains = panostitchkit::calculateDjiCompensationGains(
        legacyColor, legacyGray, legacyBlocks, legacyAreas,
        legacyFactors.value(), legacyPrevious);
    const auto migratedGains = pano::recipes::studio1211::calculateGains(
        migratedColor, migratedGray, migratedBlocks, migratedAreas,
        migratedFactors.value(), migratedPrevious);
    if (legacyGains.ok() != migratedGains.hasValue()) {
        note("calculateGains success/failure");
        return;
    }
    if (!legacyGains.ok()) return;
    for (std::size_t channel = 0; channel < 6; ++channel) {
        for (std::size_t index = 0; index < in.blocks; ++index) {
            if (!sameBits(legacyGains.value().values[channel][index],
                          migratedGains.value().values[channel][index])) {
                note("calculateGains value");
                return;
            }
        }
    }
    for (std::size_t index = 0; index < in.blocks; ++index) {
        if (legacyGains.value().classes[index] !=
            migratedGains.value().classes[index]) {
            note("calculateGains class");
            return;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 generator{0x4741494eU};

    // 随机扫描：覆盖常见组合。
    for (std::size_t round = 0; round < 400; ++round) {
        const std::size_t blockCounts[] = {1, 4, 16, 64};
        for (std::size_t blocks : blockCounts) {
            compare(makeInputs(generator, blocks, 64 * blocks / 4 + 8),
                    "random");
        }
    }

    // 显式构造每条分支的触发条件——随机输入很难同时满足多个阈值。
    const struct Branch {
        const char* name;
        float similarity, peak, spread, mean0, mean1, mismatch, coverage;
        std::int32_t classification, overlap;
    } branches[] = {
        // 高峰值分支 peak > 0.9。
        {"high peak", 0.95F, 0.95F, 0.05F, 0.5F, 0.5F, 0.0F, 0.5F, 1, 1},
        // 窄分散 + 高相似度 + 中高峰值。
        {"narrow spread", 0.8F, 0.87F, 0.1F, 0.5F, 0.5F, 0.0F, 0.5F, 1, 1},
        // class 4 的高峰值分支走另一条 target 计算。
        {"class four", 0.95F, 0.95F, 0.05F, 0.4F, 0.6F, 0.0F, 0.5F, 4, 1},
        // 色度精修：class 1 且 peak > 0.92、similarity > 0.8、ratio < 1.02。
        {"chroma refine", 0.85F, 0.95F, 0.05F, 0.5F, 0.505F, 0.0F, 0.5F, 1, 1},
        // 均值比 > 1.5 触发降权，> 1.85 改判 class 4。
        {"ratio soften", 0.5F, 0.5F, 0.3F, 0.9F, 0.5F, 0.5F, 0.5F, 1, 1},
        {"ratio class4", 0.5F, 0.5F, 0.3F, 0.95F, 0.4F, 0.5F, 0.5F, 1, 1},
        // 重叠无效 + 高峰值 + 低失配 + 低覆盖：走衰减分支。
        {"invalid attenuate", 0.9F, 0.9999F, 0.05F, 0.6F, 0.6F, 0.001F, 0.5F,
         1, 0},
        // 重叠无效 + 低峰值 + 高分散：整体归一。
        {"invalid reset", 0.5F, 0.5F, 0.4F, 0.5F, 0.5F, 0.5F, 0.5F, 1, 0},
        // 弱有效约束：低峰值 + 高分散 + 低相似度。
        {"weak valid", 0.5F, 0.3F, 0.5F, 0.5F, 0.5F, 0.2F, 0.5F, 1, 1},
        // 均值修正分支：class <= 2 且 similarity > 0.7。
        {"mean refine", 0.9F, 0.5F, 0.1F, 0.5F, 0.5F, 0.1F, 0.5F, 2, 1},
        // class 0 直接归一。
        {"class zero", 0.5F, 0.5F, 0.2F, 0.5F, 0.5F, 0.2F, 0.5F, 0, 1},
    };
    for (const Branch& branch : branches) {
        const std::size_t branchBlocks[] = {1, 3, 8};
        for (std::size_t blocks : branchBlocks) {
            Inputs in = makeInputs(generator, blocks, 32 * blocks);
            for (std::size_t index = 0; index < blocks; ++index) {
                in.similarity[index] = branch.similarity;
                in.peakMass[index] = branch.peak;
                in.spread[index] = branch.spread;
                in.means0[index] = branch.mean0;
                in.means1[index] = branch.mean1;
                in.mismatch[index] = branch.mismatch;
                in.coverage[index] = branch.coverage;
                in.classes[index] = branch.classification;
                in.overlapValid[index] = branch.overlap;
            }
            compare(in, branch.name);
        }
    }

    // 非法输入两边同样拒绝。
    {
        Inputs in = makeInputs(generator, 4, 64);
        in.similarity[0] = std::numeric_limits<float>::quiet_NaN();
        compare(in, "nonfinite");
        Inputs tooMany = makeInputs(generator, 4, 64);
        tooMany.classes[0] = 9;
        compare(tooMany, "bad class");
    }

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "studio1211 compensation gains are bit-identical to the "
                 "legacy implementation\n";
    return 0;
}
