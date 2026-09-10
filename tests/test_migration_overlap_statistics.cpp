// 迁移等价性：host provider 的重叠区统计（直方图与颜色）与旧的可移植核
// 逐位相同。
//
// 这两个核决定“求解增益时用哪些样本”。和在 half 精度上逐次累加，因此列内
// 的行顺序、收样条件、以及无效样本按黑色参与（而不是被跳过）都是数值契约。
// 两步接起来比：只比第一步会放过“第二步换了一种读法”的错误。
//
// 拆分处的对照也在这里：块可信度的推导迁到了配方
// （trustedColorBlocks），像素核只收结果。这里把两侧接起来比，
// 保证拆分没有改变行为。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "internal/compensation_color_portable.hpp"
#include "internal/compensation_histogram_portable.hpp"
#include "pano/platforms/host/color_statistics.hpp"
#include "pano/platforms/host/histogram_statistics.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"

namespace {

int failures = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

using panostitchkit::ConstImageView;
using panostitchkit::PixelFormat;
namespace host = pano::platforms::host;
namespace recipe = pano::recipes::studio1211;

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
                PixelFormat format, bool second) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t x = 0; x < width; ++x) {
        const std::size_t valid = x % 3 == 0   ? height
                                  : x % 3 == 1 ? height * 3 / 4
                                               : height / 3;
        for (std::size_t y = 0; y < height; ++y) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            for (unsigned channel = 0; channel < 3; ++channel) {
                pixel[channel] = static_cast<std::uint8_t>(byte(random));
            }
            const bool inside = second ? y + valid >= height : y < valid;
            // alpha 压在 0.99 的 half 阈值两侧，让有效性判定真的分叉。
            pixel[3] = inside ? std::uint8_t{255}
                              : (byte(random) < 128 ? std::uint8_t{252}
                                                    : std::uint8_t{0});
        }
    }
    return frame;
}

Frame makeMask(std::mt19937& random, std::size_t width, std::size_t height,
               PixelFormat format) {
    Frame frame = makeFrame(random, width, height, format, false);
    for (std::size_t index = 0; index < frame.pixels.size(); index += 4) {
        // 红通道是一致性标记；压在 0.5 两侧。
        const std::size_t red = format == PixelFormat::bgra8 ? 2 : 0;
        frame.pixels[index + red] =
            (index / 4) % 5 == 0 ? std::uint8_t{0} : std::uint8_t{255};
        frame.pixels[index + 3] = 255;
    }
    return frame;
}

void writeFloat(std::uint32_t& slot, float value) {
    std::memcpy(&slot, &value, sizeof(value));
}

void compare(std::mt19937& random, std::size_t width, std::size_t height,
             PixelFormat format, unsigned metadataKind) {
    const Frame first = makeFrame(random, width, height, format, false);
    const Frame second = makeFrame(random, width, height, format, true);
    const Frame mask = makeMask(random, width, height, format);

    panostitchkit::DjiCompensationHistogram histogram;
    histogram.comparison.width = width;
    histogram.comparison.height = height;
    histogram.comparison.row_stride = width * 4;
    histogram.comparison.format = format;
    histogram.comparison.pixels = mask.pixels;
    histogram.valid_left.resize(width);
    histogram.valid_right.resize(width);

    panostitchkit::DjiCompensationBlocks legacyBlocks;
    recipe::CompensationBlocks migratedBlocks;
    legacyBlocks.column_blocks.resize(width);
    for (std::size_t x = 0; x < width; ++x) {
        const std::size_t valid = x % 3 == 0   ? height
                                  : x % 3 == 1 ? height * 3 / 4
                                               : height / 3;
        histogram.valid_left[x] = static_cast<std::int32_t>(valid);
        histogram.valid_right[x] = static_cast<std::int32_t>(valid);
        legacyBlocks.column_blocks[x] =
            static_cast<std::int32_t>((x * 8 / std::max<std::size_t>(width, 1)) % 8);
    }
    migratedBlocks.columnBlocks = legacyBlocks.column_blocks;

    panostitchkit::DjiCompensationGrayStatistics legacyGray;
    recipe::CompensationGrayStatistics migratedGray;
    // 四个平面刻意跨过各自的判据：相似度 0.99、峰值质量 0.75、均值差 0.3。
    for (std::int32_t block = 0; block < 64; ++block) {
        const float similarity = metadataKind == 0 ? 1.0F
                                 : metadataKind == 1
                                     ? (block % 2 ? 0.995F : 0.5F)
                                     : 0.99F;
        const float peak = metadataKind == 2 ? (block % 3 ? 0.8F : 0.4F) : 0.9F;
        const float meanA = 0.5F;
        const float meanB = metadataKind == 3 ? (block % 2 ? 0.6F : 0.9F) : 0.5F;
        writeFloat(legacyGray.metadata[128 + 0 * 64 + block], peak);
        writeFloat(legacyGray.metadata[128 + 1 * 64 + block], similarity);
        writeFloat(legacyGray.metadata[128 + 2 * 64 + block], meanA);
        writeFloat(legacyGray.metadata[128 + 3 * 64 + block], meanB);
        legacyGray.metadata[384 + block] =
            metadataKind == 4 ? static_cast<std::uint32_t>(block % 5)
                              : std::uint32_t{1};
    }
    migratedGray.metadata = legacyGray.metadata;

    auto legacy = panostitchkit::internal::collectCompensationColorPortable(
        first.legacy(), second.legacy(), histogram, legacyGray, legacyBlocks);

    auto trusted = recipe::trustedColorBlocks(migratedGray, migratedBlocks);
    if (!trusted) {
        note("trustedColorBlocks status");
        return;
    }
    host::ColorColumnGeometry geometry;
    geometry.validLeft = histogram.valid_left;
    geometry.validRight = histogram.valid_right;
    geometry.columnBlocks = migratedBlocks.columnBlocks;
    geometry.blockTrusted = std::move(trusted).value();

    auto migrated = host::collectColorStatistics(
        first.migrated(), second.migrated(), mask.migrated(), geometry);
    if (!legacy || !migrated) {
        note("collectColorStatistics status");
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    if (a.counts != b.counts) note("collectColorStatistics counts");
    if (a.y != b.y) note("collectColorStatistics y");
    if (a.cr != b.cr) note("collectColorStatistics cr");
    if (a.cb != b.cb) note("collectColorStatistics cb");
    // 逐位相等在两侧都空时也成立。
    if (std::all_of(b.counts.begin(), b.counts.end(),
                    [](std::int32_t count) { return count == 0; })) {
        note("collectColorStatistics produced no samples");
    }
}

// 直方图与颜色统计是同一次分析的两步：前者产出比较图与逐列有效计数，
// 后者消费它们。这里也把两步接起来对照——只比第一步会放过"第二步换了
// 一种读法"的错误。
void compareHistogram(std::mt19937& random, std::size_t width,
                      std::size_t height, PixelFormat format, float masked,
                      float valid) {
    const Frame first = makeFrame(random, width, height, format, false);
    // 第二路是第一路的**扰动副本**，不是另一张噪声图：两张无关的噪声图
    // 没有任何像素会被判为一致，用例就只在验证"两边都判不一致"。扰动
    // 幅度跨过一致性判据，让接受与拒绝都出现。
    Frame second = makeFrame(random, width, height, format, true);
    std::uniform_int_distribution<int> delta(-24, 24);
    for (std::size_t index = 0; index < second.pixels.size(); index += 4) {
        for (unsigned channel = 0; channel < 3; ++channel) {
            const int value = int{first.pixels[index + channel]} +
                              delta(random);
            second.pixels[index + channel] =
                static_cast<std::uint8_t>(std::clamp(value, 0, 255));
        }
    }

    auto legacy = panostitchkit::internal::collectCompensationHistogramPortable(
        first.legacy(), second.legacy(), masked, valid);
    auto migrated = host::collectHistogramStatistics(
        first.migrated(), second.migrated(), masked, valid);
    if (!legacy || !migrated) {
        note("collectHistogramStatistics status");
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    if (a.comparison.pixels != b.comparison.pixels) {
        note("collectHistogramStatistics comparison");
    }
    if (a.valid_left != b.validLeft) note("collectHistogramStatistics validLeft");
    if (a.valid_right != b.validRight) {
        note("collectHistogramStatistics validRight");
    }
    if (a.matches != b.matches) note("collectHistogramStatistics matches");
    if (a.histogram != b.histogram) note("collectHistogramStatistics histogram");
    if (a.gray != b.gray) note("collectHistogramStatistics gray");
    if (std::all_of(b.matches.begin(), b.matches.end(),
                    [](std::int32_t count) { return count == 0; })) {
        note("collectHistogramStatistics produced no matches");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    const std::size_t sizes[][2] = {{32, 24}, {64, 33}, {17, 64}, {96, 12}};
    for (const auto& size : sizes) {
        for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
            for (unsigned kind = 0; kind < 5; ++kind) {
                compare(random, size[0], size[1], format, kind);
            }
            // 阈值对刻意包含相等、反序与两端——逐列阈值是在这两个端点
            // 之间插值出来的，反序时插值方向相反。
            const float thresholds[][2] = {
                {0.08F, 0.02F}, {0.02F, 0.08F}, {0.5F, 0.5F}, {0.0F, 1.0F}};
            for (const auto& pair : thresholds) {
                compareHistogram(random, size[0], size[1], format, pair[0],
                                 pair[1]);
            }
        }
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "color statistics migration equivalence ok\n";
    return 0;
}
