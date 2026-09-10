// 迁移等价性：host provider 的光流后处理与时域滤波与旧实现逐位相同。
//
// 时域滤波是**有状态**的，所以逐帧对照：两侧各自推进自己的历史，任何一步
// 的差异都会在后续帧里放大。只比第一帧等于什么都没测——第一帧是透传。
//
// 边界接合决定全景图正后方那道缝。它错了，成片上是一条竖直的折线。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/flow.hpp"
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "pano/platforms/host/flow_temporal.hpp"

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
                PixelFormat format) {
    Frame frame;
    frame.width = width;
    frame.height = height;
    frame.format = format;
    frame.pixels.resize(width * height * 4);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::uint8_t& value : frame.pixels) {
        value = static_cast<std::uint8_t>(byte(random));
    }
    return frame;
}

// 让相邻帧只在部分区域变化：运动量决定 alpha，处处剧变或处处静止都只测到
// alpha 的一个端点。
void perturb(std::mt19937& random, Frame& frame, int amplitude) {
    std::uniform_int_distribution<int> delta(-amplitude, amplitude);
    for (std::size_t y = 0; y < frame.height; ++y) {
        for (std::size_t x = 0; x < frame.width; ++x) {
            if ((x / 4 + y / 4) % 3 == 0) continue;
            std::uint8_t* pixel = frame.pixels.data() + (y * frame.width + x) * 4;
            for (unsigned channel = 0; channel < 4; ++channel) {
                pixel[channel] = static_cast<std::uint8_t>(
                    std::clamp(int{pixel[channel]} + delta(random), 0, 255));
            }
        }
    }
}

panostitchkit::FlowField makeFlow(std::mt19937& random, std::size_t width,
                                  std::size_t height) {
    panostitchkit::FlowField flow;
    flow.width = width;
    flow.height = height;
    flow.row_stride = width * 2;
    flow.values.resize(width * height * 2);
    std::uniform_real_distribution<float> value(-6.0F, 6.0F);
    for (float& item : flow.values) item = value(random);
    return flow;
}

host::FlowSpan span(const panostitchkit::FlowField& flow) {
    return host::FlowSpan{flow.values.data(), flow.width, flow.height,
                          flow.row_stride};
}

void compareWrapEdges(std::mt19937& random, std::size_t width,
                      std::size_t height) {
    const panostitchkit::FlowField flow = makeFlow(random, width, height);
    auto legacy = panostitchkit::processDjiPisFlowAiWrapEdges(flow.view());
    auto migrated = host::wrapFlowEdges(span(flow));
    if (!legacy || !migrated) {
        note("wrapFlowEdges status");
        return;
    }
    if (legacy.value().values != std::move(migrated).value().values) {
        note("wrapFlowEdges values");
    }
}

void compareFinish(std::mt19937& random, std::size_t width,
                   std::size_t height) {
    const panostitchkit::FlowField flow = makeFlow(random, width, height);
    auto legacy = panostitchkit::finishDjiAiFusedFlow(flow);
    auto migrated = host::finishFusedFlow(span(flow));
    if (!legacy || !migrated) {
        note("finishFusedFlow status");
        return;
    }
    if (legacy.value().values != std::move(migrated).value().values) {
        note("finishFusedFlow values");
    }
}

// 逐帧推进两侧的状态，每一帧都比。
void compareTemporalSequence(std::mt19937& random, std::size_t width,
                             std::size_t height, PixelFormat format,
                             unsigned frames) {
    panostitchkit::DjiAiFusedTemporalFilter legacyFilter;
    host::FusedTemporalFilter migratedFilter;
    Frame first = makeFrame(random, width, height, format);
    Frame second = makeFrame(random, width, height, format);

    for (unsigned frame = 0; frame < frames; ++frame) {
        if (frame != 0) {
            perturb(random, first, frame % 2 ? 4 : 96);
            perturb(random, second, frame % 2 ? 96 : 4);
        }
        const panostitchkit::FlowField fused = makeFlow(random, width, height);
        auto legacy = legacyFilter.process(first.legacy(), second.legacy(), fused);
        auto migrated = migratedFilter.process(first.migrated(),
                                               second.migrated(), span(fused));
        if (!legacy || !migrated) {
            note("FusedTemporalFilter status");
            return;
        }
        if (legacy.value().values != std::move(migrated).value().values) {
            note("FusedTemporalFilter values");
            return;
        }
        if (legacyFilter.frameCount() != migratedFilter.frameCount()) {
            note("FusedTemporalFilter frame count");
            return;
        }
    }
}

void checkClipChangeIsRejected(std::mt19937& random, PixelFormat format) {
    // 换片段必须显式 reset。两边都该拒绝，而不是悄悄混合两段的历史。
    host::FusedTemporalFilter filter;
    const Frame small = makeFrame(random, 32, 16, format);
    const panostitchkit::FlowField smallFlow = makeFlow(random, 32, 16);
    if (!filter.process(small.migrated(), small.migrated(), span(smallFlow))) {
        note("first frame should succeed");
        return;
    }
    const Frame large = makeFrame(random, 48, 16, format);
    const panostitchkit::FlowField largeFlow = makeFlow(random, 48, 16);
    if (filter.process(large.migrated(), large.migrated(), span(largeFlow))) {
        note("clip change should be rejected");
    }
    filter.reset();
    if (filter.frameCount() != 0) note("reset should clear the frame count");
    if (!filter.process(large.migrated(), large.migrated(), span(largeFlow))) {
        note("reset should allow a new clip");
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    // 宽度覆盖恰好等于边界宽度 10、略大于它、以及正常的渲染尺寸。
    const std::size_t sizes[][2] = {{10, 3}, {11, 8}, {480, 48}, {37, 17}};
    for (const auto& size : sizes) {
        compareWrapEdges(random, size[0], size[1]);
        compareFinish(random, size[0], size[1]);
    }
    for (PixelFormat format : {PixelFormat::rgba8, PixelFormat::bgra8}) {
        compareTemporalSequence(random, 64, 32, format, 5);
        compareTemporalSequence(random, 17, 9, format, 3);
        checkClipChangeIsRejected(random, format);
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "flow temporal migration equivalence ok\n";
    return 0;
}
