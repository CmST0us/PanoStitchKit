// VideoToolbox 的 `VideoDecoderFactory` / `VideoEncoderFactory` 契约。
//
// 两半都有断言：
//
//   * 工厂的**拒绝**是纯函数（配置校验不碰 VideoToolbox），所以在任何机器上
//     都跑——"这份参数集不是 4:2:0 Main10"的答案不该因为换了台机器而不同。
//   * 有 VideoToolbox 的机器上再跑一趟**编码 → 解码的往返**：这是唯一能同时
//     验到"hvcC 随同步帧走"和"时间没在中途丢掉"的办法。单独验编码器只能证明
//     它吐了字节，证明不了那些字节能被解开。
//
// 队列语义（背压、formatChanged 的时机、flush 之后重新宣告）不在这里：
// 它与哪家硬件无关，在 `platforms/video` 的 `test_decoded_frame_queue`。

#include <cstdio>
#include <string>
#include <vector>

#include "pano/platforms/apple/video_codec.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/video/hevc_fixture.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::apple;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kWidth = 640;
constexpr std::uint32_t kHeight = 480;
constexpr std::uint32_t kTimescale = 30000;
constexpr std::int64_t kFrameTicks = 1001;

ImageDescriptor p010(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm16;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 10;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.primaries = ColorSpec::Primaries::bt2020;
    descriptor.color.transfer = ColorSpec::Transfer::pq;
    descriptor.color.matrix = ColorSpec::Matrix::bt2020Ncl;
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

VideoEncoderRequest encoderRequest() {
    VideoEncoderRequest request;
    request.codec = "hevc";
    request.input = p010(kWidth, kHeight);
    request.inputDomain = domains::host;
    request.averageBitrate = 4'000'000;
    request.keyframeInterval = 30;
    request.frameRateNumerator = kTimescale;
    request.frameRateDenominator = kFrameTicks;
    return request;
}

// 一帧内容随 index 变化的 P010。**逐帧不同**：整段常数会让编码器把每一帧都编成
// skip，于是"时间有没有丢"这类断言在一条根本没有内容的流上通过。
Result<TimedPicture> makeFrame(const std::shared_ptr<HostResourcePool>& pool,
                               HostResourceAccess& access, int index) {
    const ImageDescriptor descriptor = p010(kWidth, kHeight);
    auto acquired = pool->acquireImage(descriptor);
    if (!acquired) return std::move(acquired).error();
    WritableLease lease = std::move(acquired).value();
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto luma = view.value()->plane(0U);
    if (!luma) return std::move(luma).error();
    auto chroma = view.value()->plane(1U);
    if (!chroma) return std::move(chroma).error();
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        auto* row = reinterpret_cast<std::uint16_t*>(
            luma.value().data + static_cast<std::size_t>(y) *
                luma.value().rowStride);
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            row[x] = static_cast<std::uint16_t>(
                ((x + y + static_cast<std::uint32_t>(index) * 37U) % 900U + 64U)
                << 6U);
        }
    }
    for (std::uint32_t y = 0; y < kHeight / 2U; ++y) {
        auto* row = reinterpret_cast<std::uint16_t*>(
            chroma.value().data + static_cast<std::size_t>(y) *
                chroma.value().rowStride);
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            row[x] = static_cast<std::uint16_t>(512U << 6U);
        }
    }
    view.value().reset();
    auto published = std::move(lease).publish(immediateCompletion());
    if (!published) return std::move(published).error();

    TimedPicture picture;
    picture.image = ImageSurface{descriptor, std::move(published).value()};
    picture.presentationTime = MediaTime::makeUnchecked(
        kFrameTicks * index, kTimescale, clocks::presentation);
    picture.duration =
        MediaTime::makeUnchecked(kFrameTicks, kTimescale, clocks::presentation);
    return picture;
}

}  // namespace

int main() {
    std::printf("VideoToolbox 的编解码工厂契约\n");

    auto pool = HostResourcePool::create();
    auto access = std::make_shared<HostResourceAccess>(pool);
    HostResourceAccess writer{pool};

    // ---- 解码工厂：每一条拒绝都用一份合法的 hvcC 去验 ----
    //
    // 配置字节解析不了的话，codec 名、输出域、参数集校验三条检查一条都轮不到
    // ——那样它们的变异全是惰性的，而测试看起来还挺全。
    {
        AppleVideoDecoderFactory factory{pool};
        const std::vector<std::uint8_t> validHvcC =
            platforms::video::testing::makeHvcC();
        check(!validHvcC.empty(), "夹具：造得出一份合法的 hvcC");

        VideoDecoderRequest good;
        good.codec = "hevc";
        good.configuration = validHvcC;
        good.outputDomain = domains::host;
        check(factory.supports(good), "合法请求被接受（非空性守卫）");

        VideoDecoderRequest wrongCodec = good;
        wrongCodec.codec = "av1";
        check(!factory.supports(wrongCodec), "不认识的 codec 被拒绝");

        VideoDecoderRequest wrongDomain = good;
        wrongDomain.outputDomain = ResourceDomainID{"metal"};
        check(!factory.supports(wrongDomain), "要不到的输出域被拒绝");

        VideoDecoderRequest wrongChroma = good;
        wrongChroma.configuration =
            platforms::video::testing::makeHvcC(2U, 2U, 2U);
        check(!factory.supports(wrongChroma),
              "解析得了但不是 4:2:0 的参数集被拒绝");

        VideoDecoderRequest garbage = good;
        garbage.configuration = {0x00, 0x01, 0x02};
        check(!factory.supports(garbage), "解析不了的配置字节被拒绝");

        // supports 说不行时 open 必须也不行。反过来不要求：没有 VideoToolbox
        // 的机器上 open 会因为"没有硬件"失败，那与 supports 的判断无关。
        for (const auto& item : {std::pair{"codec 不对", wrongCodec},
                                 std::pair{"域不对", wrongDomain},
                                 std::pair{"色度格式不对", wrongChroma},
                                 std::pair{"字节是垃圾", garbage}}) {
            check(!factory.open(item.second),
                  std::string{"supports 说不行时 open 也不行（"} + item.first +
                      "）");
        }
    }

    // ---- 编码工厂 ----
    {
        AppleEncoderPolicy invalid;
        invalid.quality=2.0;
        AppleVideoEncoderFactory rejected{access, domains::host, invalid};
        check(!rejected.supports(encoderRequest()), "Invalid registered quality policy rejected by supports");
        check(!rejected.open(encoderRequest()), "Invalid registered quality policy rejected by open");
        AppleVideoEncoderFactory factory{access, domains::host};
        const VideoEncoderRequest good = encoderRequest();
        check(factory.supports(good), "合法请求被接受（非空性守卫）");

        VideoEncoderRequest wrongCodec = good;
        wrongCodec.codec = "av1";
        check(!factory.supports(wrongCodec), "不认识的 codec 被拒绝");

        VideoEncoderRequest rgba = good;
        rgba.input.channels = ChannelOrder::rgba;
        rgba.input.sample = SampleType::unorm8;
        rgba.input.bitsPerSample = 8;
        check(!factory.supports(rgba), "不是 10 bit 4:2:0 半平面的输入被拒绝");

        // 奇数尺寸：4:2:0 的色度是半宽半高，奇数没有唯一的取整方式。
        VideoEncoderRequest odd = good;
        odd.input = p010(kWidth + 1U, kHeight);
        check(!factory.supports(odd), "奇数宽度被拒绝");

        VideoEncoderRequest wrongDomain = good;
        wrongDomain.inputDomain = ResourceDomainID{"metal"};
        check(!factory.supports(wrongDomain),
              "输入不在这个编码器的资源域上时被拒绝");
        check(!factory.open(wrongDomain), "open 也拒绝");

        for (const auto& item : {std::pair{"codec 不对", wrongCodec},
                                 std::pair{"格式不对", rgba},
                                 std::pair{"尺寸是奇数", odd}}) {
            check(!factory.open(item.second),
                  std::string{"supports 说不行时 open 也不行（"} + item.first +
                      "）");
        }
    }

    if (!videoToolboxEncoderAvailable() || !videoToolboxAvailable()) {
        std::printf("  这台机器上没有 VideoToolbox，往返那一半跳过\n");
        if (failures != 0) {
            std::printf("\n%d 处不满足\n", failures);
            return 1;
        }
        std::printf("\n全部通过（没有 VideoToolbox 的那一半）\n");
        return 0;
    }

    // ---- 编码 → 解码的往返 ----
    //
    // 单独验编码器只能证明它吐了字节。往返才同时钉住两件事：同步帧上带着
    // 可用的 hvcC（否则解码器开不起来），以及时间没有在中途丢掉。
    constexpr int kFrameCount = 12;
    AppleVideoEncoderFactory encoderFactory{access, domains::host};
    auto encoder = encoderFactory.open(encoderRequest());
    if (!encoder) {
        std::printf("  [FAIL] 开编码器失败：%s\n",
                    encoder.error().message().c_str());
        return 1;
    }

    std::vector<EncodedSample> encoded;
    std::vector<std::uint8_t> configuration;
    const auto pump = [&](bool untilEnd) {
        while (true) {
            EncodedSample sample;
            auto outcome = encoder.value()->receive(&sample);
            if (!outcome) {
                check(false, "取编码样本失败");
                return;
            }
            if (outcome.value() != ReceiveOutcome::produced) {
                if (!untilEnd ||
                    outcome.value() == ReceiveOutcome::endOfStream) {
                    return;
                }
                return;
            }
            if (sample.decoderConfiguration.has_value() &&
                configuration.empty()) {
                configuration = *sample.decoderConfiguration;
            }
            // **只有同步帧带配置。** 非同步帧带一个空配置与"根本没有"不是
            // 一回事，后者才是对的。
            check(!sample.decoderConfiguration.has_value() || sample.keyframe,
                  "只有同步帧携带 hvcC");
            encoded.push_back(std::move(sample));
        }
    };

    for (int index = 0; index < kFrameCount; ++index) {
        auto frame = makeFrame(pool, writer, index);
        if (!frame) {
            std::printf("  [FAIL] 构造第 %d 帧失败\n", index);
            return 1;
        }
        auto outcome = encoder.value()->submit(std::move(frame).value());
        check(outcome.hasValue(), "提交一帧不是错误");
        if (outcome && outcome.value() == SubmitOutcome::wouldBlock) {
            pump(false);
            auto frameAgain = makeFrame(pool, writer, index);
            if (frameAgain) {
                (void)encoder.value()->submit(std::move(frameAgain).value());
            }
        }
        pump(false);
    }
    check(encoder.value()->drain().hasValue(), "排空编码器");
    pump(true);

    std::printf("  编出 %zu 个样本，hvcC %zu 字节\n", encoded.size(),
                configuration.size());
    check(!encoded.empty(), "编出了样本（非空性守卫）");
    check(encoded.front().keyframe, "第一个样本是同步帧");
    check(!configuration.empty(), "同步帧上带着 hvcC");
    // 时间没丢：至少有两个不同的呈现时间。全都相同意味着编码器自己按顺序
    // 编了号，而那在丢帧或变帧率时立刻就错。
    if (encoded.size() >= 2U) {
        auto same = equals(encoded[0].presentationTime,
                           encoded[1].presentationTime);
        check(same.hasValue() && !same.value(),
              "相邻两个样本的呈现时间不同（时间不是编码器自己编的号）");
    }

    // ---- 拿编出来的 hvcC 去开解码器 ----
    AppleVideoDecoderFactory decoderFactory{pool};
    VideoDecoderRequest request;
    request.codec = "hevc";
    request.configuration = configuration;
    request.outputDomain = domains::host;
    check(decoderFactory.supports(request), "编出来的 hvcC 解码器认得");
    auto decoder = decoderFactory.open(request);
    if (!decoder) {
        std::printf("  [FAIL] 用编出来的 hvcC 开解码器失败：%s\n",
                    decoder.error().message().c_str());
        return 1;
    }

    std::size_t decodedCount = 0;
    const auto drainDecoder = [&] {
        while (true) {
            DecodedPicture picture;
            auto outcome = decoder.value()->receive(&picture);
            if (!outcome) {
                check(false, "取解码帧失败");
                return;
            }
            if (outcome.value() == ReceiveOutcome::formatChanged) continue;
            if (outcome.value() != ReceiveOutcome::produced) return;
            check(picture.image.valid(), "解出来的面有效");
            check(picture.image.descriptor().width == kWidth &&
                      picture.image.descriptor().height == kHeight,
                  "解出来的尺寸与编码时一致");
            ++decodedCount;
        }
    };
    for (EncodedSample& sample : encoded) {
        auto outcome = decoder.value()->submit(std::move(sample));
        check(outcome.hasValue(), "提交一个样本不是错误");
        if (outcome && outcome.value() == SubmitOutcome::wouldBlock) {
            drainDecoder();
        }
        drainDecoder();
    }
    check(decoder.value()->drain().hasValue(), "排空解码器");
    drainDecoder();

    std::printf("  解出 %zu 帧\n", decodedCount);
    check(decodedCount > 0U, "往返解出了帧");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
