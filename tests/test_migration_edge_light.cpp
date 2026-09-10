// 迁移等价性：host provider 的边缘光度统计与旧的可移植核逐位相同。
//
// 这两个核在 half 精度上逐次累加，因此列内的 y 顺序、每一次舍入的位置、
// 以及"哪些像素被跳过"都是数值契约。任何一处偏差都会改变边缘增益，
// 表现是成片上两路交接处一条随内容变化的亮带。
//
// 输入刻意构造出三类列：完全重叠、几乎不重叠（触发窗口外扩分支）、
// 以及完全不重叠（触发 overlap<=1 的退化分支）。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "internal/edge_light_portable.hpp"
#include "internal/edge_mask_portable.hpp"
#include "pano/platforms/host/edge_light.hpp"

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
        descriptor.hasAlpha = format != PixelFormat::rgb8;
        return host::ImageSpan{pixels.data(), width * 4, descriptor};
    }
};

// alpha 决定这一列有多少行有效，从而决定重叠区的大小。三分之一的列
// 完全重叠、三分之一几乎不重叠、三分之一完全不重叠。
Frame makeEyeFrame(std::mt19937& random, std::size_t width, std::size_t height,
                   PixelFormat format, bool second) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t x = 0; x < width; ++x) {
        std::size_t valid = height;
        switch (x % 3) {
            case 0: valid = height; break;
            case 1: valid = height / 2 + 1; break;
            default: valid = height / 4; break;
        }
        for (std::size_t y = 0; y < height; ++y) {
            std::uint8_t* pixel = frame.pixels.data() + (y * width + x) * 4;
            for (unsigned channel = 0; channel < 3; ++channel) {
                pixel[channel] = static_cast<std::uint8_t>(byte(random));
            }
            // 第一路从顶部起有效，第二路从底部起有效——重叠区就是两者
            // 的交集，这正是收集器要解出来的东西。
            const bool inside = second ? y + valid >= height : y < valid;
            pixel[3] = inside ? std::uint8_t{255} : std::uint8_t{0};
        }
    }
    return frame;
}

Frame makeMask(std::mt19937& random, std::size_t width, std::size_t height) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = PixelFormat::rgba8;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t index = 0; index < frame.pixels.size(); index += 4) {
        // 红通道是有效性判据，取值刻意压在 0.5 阈值两侧。
        frame.pixels[index] = byte(random) < 200 ? std::uint8_t{255}
                                                 : std::uint8_t{0};
        frame.pixels[index + 1] = static_cast<std::uint8_t>(byte(random));
        frame.pixels[index + 2] = static_cast<std::uint8_t>(byte(random));
        frame.pixels[index + 3] = 255;
    }
    return frame;
}

void compareLight(std::mt19937& random, std::size_t width, std::size_t height,
                  PixelFormat format, unsigned eye) {
    const Frame image = makeEyeFrame(random, width, height, format, eye != 0);
    const Frame mask = makeMask(random, width, height);
    std::vector<std::int32_t> left(width);
    std::vector<std::int32_t> right(width);
    for (std::size_t x = 0; x < width; ++x) {
        const std::size_t valid = x % 3 == 0   ? height
                                  : x % 3 == 1 ? height / 2 + 1
                                               : height / 4;
        left[x] = static_cast<std::int32_t>(valid);
        right[x] = static_cast<std::int32_t>(valid);
    }

    auto legacy = panostitchkit::internal::collectEdgeLightPortable(
        image.legacy(), mask.legacy(), left, right,
        static_cast<std::int32_t>(eye));
    auto migrated = host::collectEdgeLight(image.migrated(), mask.migrated(),
                                           left, right, eye);
    if (!legacy || !migrated) {
        note("collectEdgeLight status");
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    if (a.curves[0] != b.curves[0] || a.curves[1] != b.curves[1]) {
        note("collectEdgeLight curves");
    }
    if (a.histogram != b.histogram) note("collectEdgeLight histogram");
    if (a.infos != b.infos) note("collectEdgeLight infos");
    // 逐位相等在两侧都空的时候也成立。确认这次比较真的看过样本，
    // 否则遮罩或 alpha 的门槛一改，这个用例会悄悄退化成恒真。
    if (std::all_of(b.infos.begin(), b.infos.end(),
                    [](float value) { return value == 0.0F; })) {
        note("collectEdgeLight produced no samples");
    }
}

void compareFrameInput(std::mt19937& random, std::size_t width,
                       std::size_t height, PixelFormat format,
                       float threshold) {
    const Frame first = makeEyeFrame(random, width, height, format, false);
    const Frame second = makeEyeFrame(random, width, height, format, true);

    auto legacy = panostitchkit::internal::collectEdgeFrameInputPortable(
        first.legacy(), second.legacy(), threshold);
    auto migrated = host::collectEdgeFrameInput(first.migrated(),
                                                second.migrated(), threshold);
    if (!legacy || !migrated) {
        note("collectEdgeFrameInput status");
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    for (unsigned index = 0; index < 3; ++index) {
        if (a.columns[index] != b.columns[index]) {
            note("collectEdgeFrameInput columns");
            return;
        }
    }
    for (unsigned index = 0; index < 4; ++index) {
        if (a.curves[index] != b.curves[index]) {
            note("collectEdgeFrameInput curves");
            return;
        }
    }
    for (unsigned eye = 0; eye < 2; ++eye) {
        if (a.histogram[eye] != b.histogram[eye]) {
            note("collectEdgeFrameInput histogram");
            return;
        }
        if (a.light_infos[eye] != b.lightInfos[eye]) {
            note("collectEdgeFrameInput light infos");
            return;
        }
        if (std::all_of(b.lightInfos[eye].begin(), b.lightInfos[eye].end(),
                        [](float value) { return value == 0.0F; })) {
            note("collectEdgeFrameInput produced no samples");
            return;
        }
    }
}

void compareMask(std::mt19937& random, std::size_t width, std::size_t height,
                 PixelFormat format, float threshold) {
    const Frame first = makeEyeFrame(random, width, height, format, false);
    const Frame second = makeEyeFrame(random, width, height, format, true);

    auto legacy = panostitchkit::internal::collectEdgeMaskPortable(
        first.legacy(), second.legacy(), threshold);
    auto migrated =
        host::collectEdgeMask(first.migrated(), second.migrated(), threshold);
    if (!legacy || !migrated) {
        note("collectEdgeMask status");
        return;
    }
    const auto& a = legacy.value();
    const auto b = std::move(migrated).value();
    if (a.mask.pixels != b.mask.pixels) note("collectEdgeMask pixels");
    for (unsigned index = 0; index < 3; ++index) {
        if (a.columns[index] != b.columns[index]) {
            note("collectEdgeMask columns");
            return;
        }
    }
    // 全零掩码也能逐位相等。阈值 0 时"一致"通道本就该稀疏，所以只要求
    // 有效性通道非空。
    if (std::all_of(b.columns[0].begin(), b.columns[0].end(),
                    [](std::int32_t count) { return count == 0; })) {
        note("collectEdgeMask produced no valid samples");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    // 宽度跨过 64（直方图按 64 块归并，宽度不足时每列自成一块）与 tile
    // 边界 8；高度覆盖偶数、奇数与很小的值。
    const std::size_t sizes[][2] = {{32, 24}, {64, 33}, {96, 8}, {129, 64}};
    for (const auto& size : sizes) {
        for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
            for (unsigned eye = 0; eye < 2; ++eye) {
                compareLight(random, size[0], size[1], format, eye);
            }
            for (float threshold : {0.0F, 0.08F, 0.5F, 1.0F}) {
                compareFrameInput(random, size[0], size[1], format, threshold);
                compareMask(random, size[0], size[1], format, threshold);
            }
        }
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "edge light migration equivalence ok\n";
    return 0;
}
