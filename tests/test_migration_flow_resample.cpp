// 迁移等价性：host provider 的光流重采样、模型输入打包与形变阈值
// 与旧的可移植核逐位相同。
//
// 三者都紧贴 Metal 的算术：采样位置用实测的整数倒数表算，不是 1/n；
// 半像素偏移与双线性权重的累加顺序显式写成 fma。差一个 ulp 就会在某些
// 尺寸上选到相邻的源采样点，光流整体错开一格——成片上是接缝处的错位。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "internal/ai_portable.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "pano/platforms/host/flow_resample.hpp"
#include "pano/platforms/host/metal_compatible_math.hpp"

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

Frame makeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                PixelFormat format, bool second) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t x = 0; x < width; ++x) {
        // 每列的透明区宽度不同，让重叠区跨过 45 行的下限两侧。
        const std::size_t opaque = height * (1 + x % 4) / 5 + 1;
        for (std::size_t y = 0; y < height; ++y) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            for (unsigned channel = 0; channel < 3; ++channel) {
                pixel[channel] = static_cast<std::uint8_t>(byte(random));
            }
            const bool inside = second ? y + opaque >= height : y < opaque;
            // alpha 压在 128 的判据两侧。
            pixel[3] = inside ? std::uint8_t{255}
                              : (x % 2 ? std::uint8_t{127} : std::uint8_t{0});
        }
    }
    return frame;
}

panostitchkit::FlowField makeFlow(std::mt19937& random, std::size_t width,
                                  std::size_t height) {
    panostitchkit::FlowField flow;
    flow.width = width;
    flow.height = height;
    flow.row_stride = width * 2;
    flow.values.resize(width * height * 2);
    std::uniform_real_distribution<float> value(-40.0F, 40.0F);
    for (float& item : flow.values) item = value(random);
    return flow;
}

void compareResize(std::mt19937& random, std::size_t sourceWidth,
                   std::size_t sourceHeight, std::size_t width,
                   std::size_t height, float scaleX, float scaleY) {
    const panostitchkit::FlowField flow =
        makeFlow(random, sourceWidth, sourceHeight);
    auto legacy = panostitchkit::internal::resizeDjiAiFlowPortable(
        flow, width, height, scaleX, scaleY);
    host::FlowSpan span{flow.values.data(), flow.width, flow.height,
                        flow.row_stride};
    auto migrated = host::resizeFlow(span, width, height, scaleX, scaleY);
    if (!legacy || !migrated) {
        note("resizeFlow status");
        return;
    }
    if (legacy.value().values != std::move(migrated).value().values) {
        note("resizeFlow values");
    }
}

void comparePack(std::mt19937& random, PixelFormat format) {
    const Frame frame = makeFrame(random, 960, 96, format, false);
    auto legacy = panostitchkit::internal::packDjiAiInputPortable(frame.legacy());
    auto migrated = host::packModelInput(frame.migrated());
    if (!legacy || !migrated) {
        note("packModelInput status");
        return;
    }
    if (legacy.value() != std::move(migrated).value()) {
        note("packModelInput values");
    }
}

void compareThresholds(std::mt19937& random, std::size_t width,
                       std::size_t height, PixelFormat format,
                       bool expectNonZero) {
    const Frame first = makeFrame(random, width, height, format, false);
    const Frame second = makeFrame(random, width, height, format, true);
    auto legacy = panostitchkit::calculateDjiAiWarpThresholds(first.legacy(),
                                                              second.legacy());
    auto migrated =
        host::calculateWarpThresholds(first.migrated(), second.migrated());
    if (!legacy || !migrated) {
        note("calculateWarpThresholds status");
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    if (a != b) note("calculateWarpThresholds values");
    // 全零也能逐位相等。高度足够时必须有非零列；高度不足 45 行时必须
    // 全零——那是"重叠不够就不给阈值"这条分支，同样需要钉住。
    const bool allZero = std::all_of(
        b.begin(), b.end(), [](float value) { return value == 0.0F; });
    if (allZero == expectNonZero) {
        note(expectNonZero ? "calculateWarpThresholds produced only zeros"
                           : "calculateWarpThresholds should be all zeros");
    }
}

void checkIntegerReciprocalTable() {
    // 表覆盖 1..16384；范围之外返回 NaN 而不是外推。
    if (!std::isnan(host::metalIntegerReciprocal(0)) ||
        !std::isnan(host::metalIntegerReciprocal(16385))) {
        note("metalIntegerReciprocal range guard");
    }
    // 2 的幂次是精确的，实测表不该动它们。
    for (std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                          std::size_t{1024}, std::size_t{16384}}) {
        if (host::metalIntegerReciprocal(n) != 1.0F / static_cast<float>(n)) {
            note("metalIntegerReciprocal exact power");
            return;
        }
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);

    // 模型输出是 480x48，渲染缓冲的尺寸各不相同；这里覆盖放大、缩小、
    // 等尺寸与非整数比例。
    const std::size_t geometry[][4] = {
        {480, 48, 960, 96}, {480, 48, 240, 24}, {480, 48, 480, 48},
        {120, 30, 377, 91}, {33, 17, 16, 9},
    };
    const float scales[][2] = {{1.0F, 1.0F}, {2.0F, 0.5F}, {-1.5F, 3.25F}};
    for (const auto& item : geometry) {
        for (const auto& scale : scales) {
            compareResize(random, item[0], item[1], item[2], item[3], scale[0],
                          scale[1]);
        }
    }

    for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
        comparePack(random, format);
        // 高度 40 低于 45 行的重叠下限，整幅都该给 0。
        compareThresholds(random, 64, 128, format, true);
        compareThresholds(random, 17, 96, format, true);
        compareThresholds(random, 128, 40, format, false);
    }
    checkIntegerReciprocalTable();

    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "flow resample migration equivalence ok\n";
    return 0;
}
