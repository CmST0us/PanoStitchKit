// 迁移等价性：host provider 的 σ=1.5 高斯与补偿前置与旧的可移植核逐位相同。
//
// 这两个核给出的是增益求解的**输入**。它们偏一个量化级不会让画面出错，
// 会让补偿系数偏一点，然后在两路交接处留下一条随内容变化的亮度台阶——
// 比核本身的错误更难定位。所以这里比较完整的输出字节，不设容差。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "internal/compensation_prepare_portable.hpp"
#include "internal/mps_gaussian_portable.hpp"
#include "pano/platforms/host/compensation_prepare.hpp"
#include "pano/platforms/host/gaussian_blur.hpp"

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

// 内容混合三类：随机、常量、以及硬边缘。硬边缘让抽头跨过不连续处，
// 那里最容易暴露采样位置差半个像素。
Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, unsigned kind) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            for (unsigned channel = 0; channel < 4; ++channel) {
                switch (kind) {
                    case 0: pixel[channel] = static_cast<std::uint8_t>(byte(random)); break;
                    case 1: pixel[channel] = static_cast<std::uint8_t>(37 + channel); break;
                    default:
                        pixel[channel] = (x + y) % 8 < 4
                                             ? std::uint8_t{0}
                                             : std::uint8_t{255};
                        break;
                }
            }
        }
    }
    return frame;
}

void compareGaussian(std::mt19937& random, std::size_t width,
                     std::size_t height, PixelFormat format, unsigned kind) {
    const Frame frame = makeFrame(random, width, height, format, kind);
    auto legacy = panostitchkit::internal::blurMpsGaussian15Portable(frame.legacy());
    auto migrated = host::blurGaussian15(frame.migrated());
    if (!legacy || !migrated) {
        note("blurGaussian15 status");
        return;
    }
    if (legacy.value().pixels != std::move(migrated).value().pixels) {
        note("blurGaussian15 pixels");
    }
}

void comparePrepare(std::mt19937& random, std::size_t width,
                    std::size_t height, std::uint32_t top, std::uint32_t roi,
                    std::size_t targetWidth, std::size_t targetHeight,
                    PixelFormat format, unsigned kind) {
    const Frame first = makeFrame(random, width, height, format, kind);
    const Frame second = makeFrame(random, width, height, format, (kind + 1) % 3);

    auto legacy = panostitchkit::internal::prepareCompensationPortable(
        first.legacy(), second.legacy(), top, roi, targetWidth, targetHeight);
    auto migrated = host::prepareCompensationImages(
        first.migrated(), second.migrated(), top, roi,
        static_cast<std::uint32_t>(targetWidth),
        static_cast<std::uint32_t>(targetHeight));
    if (!legacy || !migrated) {
        note("prepareCompensationImages status");
        return;
    }
    const auto& legacyImages = legacy.value();
    const auto migratedImages = std::move(migrated).value();
    for (unsigned eye = 0; eye < 2; ++eye) {
        if (legacyImages.cropped[eye].pixels !=
            migratedImages.cropped[eye].pixels) {
            note("prepareCompensationImages cropped");
            return;
        }
        if (legacyImages.statistics[eye].pixels !=
            migratedImages.statistics[eye].pixels) {
            note("prepareCompensationImages statistics");
            return;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    const std::size_t sizes[][2] = {{16, 12}, {33, 9}, {9, 33}, {64, 64}};
    for (const auto& size : sizes) {
        for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
            for (unsigned kind = 0; kind < 3; ++kind) {
                compareGaussian(random, size[0], size[1], format, kind);
            }
        }
    }

    // 缩放比例刻意覆盖放大、缩小与等尺寸；ROI 覆盖整幅、贴顶、贴底与
    // 单行——单行的 roi 让垂直采样位置退化到同一行。
    const std::size_t geometry[][6] = {
        // 源宽 源高 top roi 目标宽 目标高
        {64, 48, 0, 48, 32, 24},
        {64, 48, 8, 24, 64, 48},
        {64, 48, 40, 8, 16, 96},
        {33, 17, 16, 1, 12, 7},
        {24, 24, 0, 24, 24, 24},
    };
    for (const auto& item : geometry) {
        for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
            for (unsigned kind = 0; kind < 3; ++kind) {
                comparePrepare(random, item[0], item[1],
                               static_cast<std::uint32_t>(item[2]),
                               static_cast<std::uint32_t>(item[3]), item[4],
                               item[5], format, kind);
            }
        }
    }

    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "compensation prepare migration equivalence ok\n";
    return 0;
}
