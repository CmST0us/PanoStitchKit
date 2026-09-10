// 迁移等价性：host provider 的接缝混合与旧的可移植核逐位相同。
//
// 这两个核的失败方式是成片上过渡带里出现与 GPU 不同的量化台阶——单帧看
// 不出来，整段视频里是一条会呼吸的亮带。决定它的是最低位，所以这里比较
// 完整的输出字节，不设容差。
//
// 取样刻意覆盖三处边界：过渡带落在图像外的列、遮罩跨度退化为零的列、
// 以及 alpha 恰好在 0.99 两侧的样本。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "internal/compensated_blend_portable.hpp"
#include "internal/compensation_correct_portable.hpp"
#include "internal/seam_blend_portable.hpp"
#include "pano/platforms/host/compensation_correct.hpp"
#include "pano/platforms/host/seam_blend.hpp"

namespace {

int failures = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

using panostitchkit::ConstImageView;
using panostitchkit::PixelFormat;
namespace host = pano::platforms::host;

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

Frame randomFrame(std::mt19937& random, std::size_t width, std::size_t height,
                  PixelFormat format) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t index = 0; index < frame.pixels.size(); index += 4) {
        frame.pixels[index] = static_cast<std::uint8_t>(byte(random));
        frame.pixels[index + 1] = static_cast<std::uint8_t>(byte(random));
        frame.pixels[index + 2] = static_cast<std::uint8_t>(byte(random));
        // alpha 在 0.99 附近密集取样：253/255 < 0.99 <= 253.45/255，
        // device 1 的抑制分支就落在 252 与 253 之间。
        const int choice = byte(random);
        frame.pixels[index + 3] = static_cast<std::uint8_t>(
            choice < 96 ? 251 + (choice % 5) : choice);
    }
    return frame;
}

struct Columns {
    panostitchkit::DjiWarpedMaskBoundaries legacy;
    host::WarpedMaskBoundaries migrated;
    std::vector<std::int32_t> seam;
};

Columns randomColumns(std::mt19937& random, std::size_t width,
                      std::size_t height, bool includeDegenerate) {
    Columns columns;
    const auto rows = static_cast<std::int32_t>(height);
    std::uniform_int_distribution<std::int32_t> row(0, rows - 1);
    for (std::size_t x = 0; x < width; ++x) {
        std::int32_t first = row(random);
        std::int32_t last = row(random);
        if (first > last) std::swap(first, last);
        // 跨度为零的列让过渡带退化；参考实现把它撑成一行。
        if (includeDegenerate && x % 7 == 0) last = first;
        columns.legacy.imageR_first_valid_row.push_back(first);
        columns.legacy.imageL_last_valid_row.push_back(last);
        columns.seam.push_back(row(random));
    }
    columns.migrated.firstImageLastValidRow = columns.legacy.imageL_last_valid_row;
    columns.migrated.secondImageFirstValidRow =
        columns.legacy.imageR_first_valid_row;
    return columns;
}

void compareSeamBlend(std::mt19937& random, std::size_t width,
                      std::size_t height, PixelFormat format) {
    const Frame first = randomFrame(random, width, height, format);
    const Frame second = randomFrame(random, width, height, format);
    const Columns columns = randomColumns(random, width, height, true);

    auto legacy = panostitchkit::internal::blendSeamPortable(
        first.legacy(), second.legacy(), columns.legacy, columns.seam);
    auto migrated = host::blendSeam(first.migrated(), second.migrated(),
                                    columns.migrated, columns.seam);
    if (!legacy || !migrated) {
        note("blendSeam status");
        return;
    }
    if (legacy.value().pixels != std::move(migrated).value().pixels) {
        note("blendSeam pixels");
    }
}

void compareCompensatedBlend(std::mt19937& random, std::size_t width,
                             std::size_t height, PixelFormat format,
                             int device) {
    const Frame first = randomFrame(random, width, height, format);
    const Frame second = randomFrame(random, width, height, format);
    const Columns columns = randomColumns(random, width, height, true);

    panostitchkit::DjiAiCompensation legacyCompensation;
    host::AiCompensation migratedCompensation;
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_real_distribution<float> gain(-0.5F, 1.5F);
    for (unsigned eye = 0; eye < 2; ++eye) {
        for (std::size_t y = 0; y < height; ++y) {
            legacyCompensation.vertical_alpha[eye].push_back(unit(random));
        }
        for (std::size_t index = 0; index < width * 4; ++index) {
            legacyCompensation.horizontal_factors[eye].push_back(gain(random));
        }
        for (std::size_t index = 0; index < width * 3; ++index) {
            legacyCompensation.edge_gains[eye].push_back(gain(random));
        }
        migratedCompensation.verticalAlpha[eye] =
            legacyCompensation.vertical_alpha[eye];
        migratedCompensation.horizontalFactors[eye] =
            legacyCompensation.horizontal_factors[eye];
        migratedCompensation.edgeGains[eye] =
            legacyCompensation.edge_gains[eye];
    }

    auto legacy = panostitchkit::internal::blendCompensatedPortable(
        first.legacy(), second.legacy(), columns.legacy, columns.seam,
        legacyCompensation, device);
    auto migrated = host::blendCompensatedSeam(
        first.migrated(), second.migrated(), columns.migrated, columns.seam,
        migratedCompensation,
        static_cast<host::CompensationDevice>(device));
    if (!legacy || !migrated) {
        note("blendCompensatedSeam status");
        return;
    }
    if (legacy.value().pixels != std::move(migrated).value().pixels) {
        note("blendCompensatedSeam pixels");
    }
}

// 逐路补偿不做混合，因此不吃列缓冲；它的三处算术与混合核**不同**
// （作用高度的截断、uint32 回绕的边缘权重、0.990234375 的抑制阈值），
// 所以必须单独对照，不能靠混合核的结果推断。
void compareCompensationCorrect(std::mt19937& random, std::size_t width,
                                std::size_t height, PixelFormat format,
                                int device) {
    const Frame first = randomFrame(random, width, height, format);
    const Frame second = randomFrame(random, width, height, format);

    panostitchkit::DjiAiCompensation legacyCompensation;
    host::AiCompensation migratedCompensation;
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_real_distribution<float> gain(-0.5F, 1.5F);
    for (unsigned eye = 0; eye < 2; ++eye) {
        for (std::size_t y = 0; y < height; ++y) {
            legacyCompensation.vertical_alpha[eye].push_back(unit(random));
        }
        for (std::size_t index = 0; index < width * 4; ++index) {
            legacyCompensation.horizontal_factors[eye].push_back(gain(random));
        }
        for (std::size_t index = 0; index < width * 3; ++index) {
            legacyCompensation.edge_gains[eye].push_back(gain(random));
        }
        migratedCompensation.verticalAlpha[eye] =
            legacyCompensation.vertical_alpha[eye];
        migratedCompensation.horizontalFactors[eye] =
            legacyCompensation.horizontal_factors[eye];
        migratedCompensation.edgeGains[eye] =
            legacyCompensation.edge_gains[eye];
    }

    auto legacy = panostitchkit::internal::correctCompensationPortable(
        first.legacy(), second.legacy(), legacyCompensation, device);
    auto migrated = host::correctCompensation(
        first.migrated(), second.migrated(), migratedCompensation,
        static_cast<host::CompensationDevice>(device));
    if (!legacy || !migrated) {
        note("correctCompensation status");
        return;
    }
    const auto& legacyImages = legacy.value();
    const auto migratedImages = std::move(migrated).value();
    for (unsigned eye = 0; eye < 2; ++eye) {
        if (legacyImages[eye].pixels != migratedImages[eye].pixels) {
            note("correctCompensation pixels");
            return;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    // 宽高比刻意跨过 width * 0.038 < height 这条判据：边缘增益的作用
    // 高度在它两侧走不同分支。
    const std::size_t sizes[][2] = {{64, 48}, {17, 512}, {512, 17}, {129, 131}};
    for (const auto& size : sizes) {
        for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
            compareSeamBlend(random, size[0], size[1], format);
            compareCompensatedBlend(random, size[0], size[1], format, 1);
            compareCompensatedBlend(random, size[0], size[1], format, 2);
            compareCompensationCorrect(random, size[0], size[1], format, 1);
            compareCompensationCorrect(random, size[0], size[1], format, 2);
        }
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "blend migration equivalence ok\n";
    return 0;
}
