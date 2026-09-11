// 迁移等价性对照：新的 Apple VideoToolbox HEVC 解码器与旧的
// `VideoToolboxHevcDecoder` 解出**逐位相同**的 P010。
//
// 码流不是外部素材，而是用旧实现的 **VideoToolbox 编码器**现造的：本机没有
// 素材文件，而编码器不是被测对象，用它造数据比依赖外部文件更自足——也顺便保证
// 参数集与码流一定是自洽的。
//
// 只比 host P010 那一路。原生 CVPixelBuffer 那一路要跟 Metal 的 P010 互操作一起
// 迁，还没搬——这是切片边界，不是遗漏。
//
// 反向验证的一条记录：判断"变异有没有被抓到"必须看**退出码**，不能数
// `[FAIL]` 行。把两个平面对调时进程直接 SIGSEGV（退出码 139），输出被崩溃吞掉，
// 数行数会得到 0，看起来像"没抓到"。不锁 CVPixelBuffer 那条同理——它在比较之前
// 就失败了，行数也是 0，退出码却是 1。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "panostitchkit/video_toolbox_codec.hpp"

#include "pano/platforms/apple/hevc_decoder.hpp"

namespace {

namespace apple = pano::platforms::apple;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

constexpr std::uint32_t kWidth = 320;
constexpr std::uint32_t kHeight = 192;
constexpr std::int32_t kTimescale = 30000;
constexpr std::int64_t kFrameDuration = 1001;
constexpr int kFrameCount = 8;

// 有结构的画面：平坦色块编出来几乎没有残差，解码差异也就无从显现。
void fillFrame(std::vector<std::uint16_t>& luma, std::vector<std::uint16_t>& chroma,
               int index) {
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const unsigned value =
                64U + ((x * 3U + y * 5U + unsigned(index) * 17U) % 800U);
            // 有效位在高 10 位。
            luma[std::size_t(y) * kWidth + x] =
                static_cast<std::uint16_t>((value & 0x3FFU) << 6);
        }
    }
    for (std::uint32_t y = 0; y < kHeight / 2U; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const unsigned value =
                512U + ((x * 7U + y * 11U + unsigned(index) * 29U) % 400U) - 200U;
            chroma[std::size_t(y) * kWidth + x] =
                static_cast<std::uint16_t>((value & 0x3FFU) << 6);
        }
    }
}

}  // namespace

int main() {
    std::printf("Apple VideoToolbox HEVC 解码器的迁移对照\n");
    if (!apple::videoToolboxAvailable()) {
        std::printf("这个构建没有 VideoToolbox，跳过。\n");
        return 77;
    }

    panostitchkit::VideoColorInfo color;  // 默认 BT.709 三件套

    // ---- 用旧的编码器造码流 ----
    panostitchkit::VideoToolboxEncoderConfig encoderConfig;
    encoderConfig.width = kWidth;
    encoderConfig.height = kHeight;
    encoderConfig.average_bitrate = 4'000'000;
    encoderConfig.keyframe_interval = 4;
    encoderConfig.frame_rate_numerator = kTimescale;
    encoderConfig.frame_rate_denominator = kFrameDuration;
    encoderConfig.color = color;
    encoderConfig.allow_frame_reordering = false;
    encoderConfig.require_hardware = false;
    auto encoder = panostitchkit::VideoToolboxHevcEncoder::create(encoderConfig);
    if (!encoder) {
        std::printf("这台机器上建不出 HEVC 编码器（%s），跳过。\n",
                    encoder.status().message.c_str());
        return 77;
    }

    std::vector<std::uint16_t> luma(std::size_t(kWidth) * kHeight);
    std::vector<std::uint16_t> chroma(std::size_t(kWidth) * (kHeight / 2U));
    std::vector<panostitchkit::EncodedVideoSample> samples;
    for (int index = 0; index < kFrameCount; ++index) {
        fillFrame(luma, chroma, index);
        panostitchkit::P010FrameView frame;
        frame.width = kWidth;
        frame.height = kHeight;
        frame.y_plane = luma.data();
        frame.y_stride_bytes = std::size_t(kWidth) * sizeof(std::uint16_t);
        frame.uv_plane = chroma.data();
        frame.uv_stride_bytes = std::size_t(kWidth) * sizeof(std::uint16_t);
        frame.pts = {std::int64_t(index) * kFrameDuration, kTimescale};
        frame.duration = {kFrameDuration, kTimescale};
        frame.color = color;
        if (auto status = encoder.value()->encode(frame, &samples); !status) {
            std::printf("编码失败：%s\n", status.message.c_str());
            return 1;
        }
    }
    if (auto status = encoder.value()->finish(&samples); !status) {
        std::printf("编码收尾失败：%s\n", status.message.c_str());
        return 1;
    }
    check(samples.size() == std::size_t(kFrameCount), "编出的样本数与送入的帧数一致");
    if (samples.empty()) return 1;

    // 参数集来自第一个同步帧。
    const panostitchkit::HevcParameterSets* parameterSets = nullptr;
    for (const auto& sample : samples) {
        if (sample.parameter_sets.has_value()) {
            parameterSets = &sample.parameter_sets.value();
            break;
        }
    }
    check(parameterSets != nullptr, "同步帧上带着参数集");
    if (parameterSets == nullptr) return 1;
    std::printf("    造出 %zu 个样本，VPS %zu / SPS %zu / PPS %zu 字节\n",
                samples.size(), parameterSets->vps.size(),
                parameterSets->sps.size(), parameterSets->pps.size());

    // ---- 旧解码器 ----
    panostitchkit::VideoToolboxDecoderConfig legacyConfig;
    legacyConfig.parameter_sets = *parameterSets;
    legacyConfig.color = color;
    legacyConfig.require_hardware = false;
    auto legacyDecoder =
        panostitchkit::VideoToolboxHevcDecoder::create(legacyConfig);
    if (!legacyDecoder) {
        std::printf("旧解码器创建失败：%s\n", legacyDecoder.status().message.c_str());
        return 1;
    }
    std::vector<panostitchkit::DecodedVideoFrame> legacyFrames;
    for (const auto& sample : samples) {
        if (auto status = legacyDecoder.value()->decode(sample, &legacyFrames);
            !status) {
            std::printf("旧解码器提交失败：%s\n", status.message.c_str());
            return 1;
        }
    }
    if (auto status = legacyDecoder.value()->finish(&legacyFrames); !status) {
        std::printf("旧解码器收尾失败：%s\n", status.message.c_str());
        return 1;
    }

    // ---- 新解码器 ----
    apple::HevcDecoderConfig config;
    config.parameterSets.vps = parameterSets->vps;
    config.parameterSets.sps = parameterSets->sps;
    config.parameterSets.pps = parameterSets->pps;
    config.parameterSets.nalLengthSize = parameterSets->nal_length_size;
    config.color.primaries = pano::ColorSpec::Primaries::bt709;
    config.color.transfer = pano::ColorSpec::Transfer::bt709;
    config.color.matrix = pano::ColorSpec::Matrix::bt709;
    config.color.range = pano::ColorSpec::Range::limited;
    config.requireHardware = false;
    auto decoder = apple::HevcDecoder::create(config);
    if (!decoder) {
        std::printf("新解码器创建失败：%s\n",
                    std::move(decoder).error().message().c_str());
        return 1;
    }
    std::vector<apple::DecodedFrame> frames;
    for (const auto& sample : samples) {
        const auto pts = pano::MediaTime::makeUnchecked(
            sample.pts.value, sample.pts.timescale, pano::clocks::presentation);
        const auto dts =
            sample.dts.valid()
                ? pano::MediaTime::makeUnchecked(sample.dts.value,
                                                 sample.dts.timescale,
                                                 pano::clocks::presentation)
                : pts;
        const auto duration = pano::MediaTime::makeUnchecked(
            sample.duration.value, sample.duration.timescale,
            pano::clocks::presentation);
        if (auto status = decoder.value()->decode(sample.data, pts, dts, duration,
                                                  frames);
            !status) {
            std::printf("新解码器提交失败：%s\n",
                        std::move(status).error().message().c_str());
            return 1;
        }
    }
    if (auto status = decoder.value()->finish(frames); !status) {
        std::printf("新解码器收尾失败：%s\n",
                    std::move(status).error().message().c_str());
        return 1;
    }

    // ---- 比较 ----
    check(legacyFrames.size() == frames.size(), "两边解出的帧数一致");
    check(frames.size() == std::size_t(kFrameCount), "每个样本恰好产出一帧");
    check(legacyDecoder.value()->hardwareAccelerated() ==
              decoder.value()->hardwareAccelerated(),
          "两边对是否硬件加速的判断一致");

    const std::size_t count = std::min(legacyFrames.size(), frames.size());
    std::size_t comparedSamples = 0;
    std::size_t nonZero = 0;
    std::size_t distinctValues = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const std::string tag = "第 " + std::to_string(index) + " 帧";
        auto legacyHost = legacyFrames[index].pixel_buffer.copyToP010();
        check(legacyHost.ok(), tag + "：旧实现能读出 P010");
        if (!legacyHost.ok()) continue;
        const auto& want = legacyHost.value();
        if (frames[index].host == nullptr) {
            check(false, tag + "：新实现给出 host 帧");
            continue;
        }
        const auto& got = *frames[index].host;
        check(want.width == got.width && want.height == got.height,
              tag + "：尺寸一致");
        if (want.width != got.width || want.height != got.height) continue;
        // 注意比的是 DecodedVideoFrame 的 pts，不是 copyToP010() 返回的那个
        // ——后者不填时间，第一版比错了字段，八帧全红。
        check(legacyFrames[index].pts.value ==
                      frames[index].presentationTime.value() &&
                  legacyFrames[index].pts.timescale ==
                      frames[index].presentationTime.timescale(),
              tag + "：PTS 一致");
        check(legacyFrames[index].duration.value == frames[index].duration.value(),
              tag + "：时长一致");
        check(want.y_plane == got.luma, tag + "：亮度平面逐位相同");
        check(want.uv_plane == got.chroma, tag + "：色度平面逐位相同");
        comparedSamples += got.luma.size() + got.chroma.size();
        std::uint16_t first = got.luma.empty() ? 0 : got.luma[0];
        for (const std::uint16_t value : got.luma) {
            if (value != 0U) ++nonZero;
            if (value != first) ++distinctValues;
        }
    }

    // 非空洞性：画面必须不是全零、而且**不是一片同色**——平坦画面上"逐位相同"
    // 可以由两边都解出同一块纯色而成立，那什么都没验证。
    check(comparedSamples > 500000U, "比较覆盖了足够多的分量");
    check(nonZero > comparedSamples / 4U, "解出的画面不是一片零");
    check(distinctValues > comparedSamples / 8U, "解出的画面不是一片同色");

    if (failures == 0) {
        std::printf("    %zu 帧、%zu 个分量逐位相同\n\n全部一致\n", count,
                    comparedSamples);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
