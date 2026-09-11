// `VideoDecoding` 适配的协议语义。
//
// 队列深度、背压、`formatChanged` 的时机、flush 之后要重新宣告格式——这些是
// **协议**的事，与哪个硬件解的码无关。所以它们被拆进 `DecodedFrameQueue`，
// 在任何机器上都测：没有 MPP 的机器上 `HevcDecoder::create` 直接失败，
// 队列逻辑一行都跑不到，那才是真正测不到的东西。
//
// 这里钉的几条：
//
//   * 队列满时 `full()` 为真——调用方据此返回 wouldBlock 而不是无界缓存；
//   * 格式变化时**那一帧留在队列里**，调用方重新准备好下游再来取；
//   * 排空之前队列空了是 notReady，排空之后才是 endOfStream；
//   * flush 之后要**重新宣告**格式，否则 seek 到另一段分辨率不同的流时，
//     第一帧会被当成"格式没变"直接交出去。

#include <cstdio>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "hevc_fixture.hpp"
#include "pano/platforms/rockchip/video_decoding.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::rockchip;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// 一帧手工造的 P010。**逐像素不同**：整幅常数会让"搬过去的是不是这一块"
// 与行错位都不可观测。
// 夹具帧的呈现时间。**不是零**：零是 MediaTime 的默认值，用它做断言的话
// "时间根本没传过来"与"传对了"看起来一模一样。
const MediaTime kFrameTime =
    MediaTime::makeUnchecked(1800, 90000, clocks::presentation);

DecodedFrame makeFrame(std::uint32_t width, std::uint32_t height,
                       std::uint16_t seed) {
    auto buffer = std::make_shared<P010Buffer>();
    buffer->width = width;
    buffer->height = height;
    buffer->luma.resize(static_cast<std::size_t>(width) * height);
    buffer->chroma.resize(static_cast<std::size_t>(width) * (height / 2U));
    for (std::size_t i = 0; i < buffer->luma.size(); ++i) {
        buffer->luma[i] = static_cast<std::uint16_t>(seed + i * 3U);
    }
    for (std::size_t i = 0; i < buffer->chroma.size(); ++i) {
        buffer->chroma[i] = static_cast<std::uint16_t>(seed + 7U + i * 5U);
    }
    DecodedFrame frame;
    frame.host = std::move(buffer);
    frame.presentationTime = kFrameTime;
    return frame;
}

std::vector<DecodedFrame> one(DecodedFrame frame) {
    std::vector<DecodedFrame> frames;
    frames.push_back(std::move(frame));
    return frames;
}

}  // namespace

int main() {
    std::printf("VideoDecoding 适配的协议语义\n");

    auto pool = HostResourcePool::create();

    // ---- 空队列：排空前是 notReady，排空后才是 endOfStream ----
    {
        DecodedFrameQueue queue{pool};
        DecodedPicture picture;
        auto outcome = queue.receive(&picture);
        check(outcome.hasValue(), "空队列的 receive 不是错误");
        if (outcome) {
            check(outcome.value() == ReceiveOutcome::notReady,
                  "没排空时空队列是 notReady");
        }
        queue.markFinished();
        outcome = queue.receive(&picture);
        check(outcome.hasValue() &&
                  outcome.value() == ReceiveOutcome::endOfStream,
              "排空之后空队列才是 endOfStream");
        // receive 需要一个可写的目标。
        check(!queue.receive(nullptr), "receive(nullptr) 被拒绝");
    }

    // ---- 格式变化：先说一声，那一帧留在队列里 ----
    {
        DecodedFrameQueue queue{pool};
        check(!queue.currentFormat(), "还没解出帧时问格式是错误，不是空描述");

        queue.push(one(makeFrame(16, 8, 100)));
        check(queue.pendingCount() == 1U, "队列里一帧");

        DecodedPicture picture;
        auto first = queue.receive(&picture);
        check(first.hasValue() &&
                  first.value() == ReceiveOutcome::formatChanged,
              "第一帧先报 formatChanged");
        // **那一帧必须还在。** 直接交出去就等于让调用方把新尺寸塞进旧池。
        check(queue.pendingCount() == 1U, "报格式变化时那一帧留在队列里");

        auto format = queue.currentFormat();
        check(format.hasValue(), "这时候问得到格式");
        if (format) {
            check(format.value().width == 16U && format.value().height == 8U,
                  "格式是这一帧的尺寸");
            check(format.value().channels == ChannelOrder::yuv420SemiPlanar,
                  "P010 是半平面");
            // P010 的色彩属性要**显式**写出来：让它保持 unspecified 会让下游
            // 的转换各自猜，而猜错不会报错。
            check(format.value().color.transfer == ColorSpec::Transfer::pq &&
                      format.value().color.primaries ==
                          ColorSpec::Primaries::bt2020 &&
                      format.value().color.range == ColorSpec::Range::limited,
                  "色彩属性是 BT.2020 / PQ / limited");
        }

        auto second = queue.receive(&picture);
        check(second.hasValue() && second.value() == ReceiveOutcome::produced,
              "再取一次拿到帧");
        check(queue.pendingCount() == 0U, "取走之后队列空了");
        check(picture.image.valid(), "拿到的面有效");
        // **时间随帧走**：解码器手里有它，交出去时丢了下游就配不起对。
        // MediaTime 没有 operator==：两个不同时基的时间"相等"要先换算，
        // 而换算可能失败——所以比较是一个可失败的操作，不是一个运算符。
        auto same = equals(picture.presentationTime, kFrameTime);
        check(same.hasValue() && same.value(), "呈现时间跟着帧一起交出来");

        // 内容真的搬过去了，而且两个平面各是各的。
        HostResourceAccess access{pool};
        auto view = access.mapRead(picture.image);
        check(view.hasValue(), "输出面可读");
        if (view) {
            check(view.value()->planeCount() == 2U, "输出是两平面");
            auto luma = view.value()->plane(0U);
            auto chroma = view.value()->plane(1U);
            if (luma && chroma) {
                const auto* lumaRow =
                    reinterpret_cast<const std::uint16_t*>(luma.value().data);
                const auto* chromaRow =
                    reinterpret_cast<const std::uint16_t*>(chroma.value().data);
                check(lumaRow[0] == 100U && lumaRow[1] == 103U,
                      "亮度的头两个样本对得上");
                check(chromaRow[0] == 107U && chromaRow[1] == 112U,
                      "色度的头两个样本对得上（没有读到亮度）");
                // 最后一行也要对：行错位只在末尾显形。
                const auto* lastLuma = reinterpret_cast<const std::uint16_t*>(
                    luma.value().data + 7U * luma.value().rowStride);
                check(lastLuma[0] == static_cast<std::uint16_t>(100U + 7U * 16U * 3U),
                      "亮度最后一行对得上（逐行拷没有错位）");
            }
        }

        // 同样尺寸的下一帧不再报格式变化。
        queue.push(one(makeFrame(16, 8, 200)));
        auto third = queue.receive(&picture);
        check(third.hasValue() && third.value() == ReceiveOutcome::produced,
              "尺寸没变的下一帧直接给出");

        // 尺寸变了要再报一次。
        queue.push(one(makeFrame(32, 8, 300)));
        auto fourth = queue.receive(&picture);
        check(fourth.hasValue() &&
                  fourth.value() == ReceiveOutcome::formatChanged,
              "尺寸变了再报一次 formatChanged");
        check(queue.pendingCount() == 1U, "那一帧仍然留着");
    }

    // ---- flush 之后要重新宣告格式 ----
    {
        DecodedFrameQueue queue{pool};
        DecodedPicture picture;
        queue.push(one(makeFrame(16, 8, 100)));
        (void)queue.receive(&picture);  // formatChanged
        (void)queue.receive(&picture);  // produced

        queue.markFinished();
        queue.reset();
        check(queue.pendingCount() == 0U, "flush 丢掉了队列");
        check(!queue.finished(), "flush 之后不再是排空完的状态");

        // **这一条是 flush 的要点，而且必须用"格式没变"的帧来验。**
        //
        // 拿一个尺寸不同的帧去验是验不出来的：不重置 announced_ 时它照样与
        // 旧格式不同，照样报 formatChanged——那条断言两边都成立。
        // seek 之后即使格式一模一样也要重新宣告：调用方已经拆过下游了。
        queue.push(one(makeFrame(16, 8, 400)));
        auto after = queue.receive(&picture);
        check(after.hasValue() &&
                  after.value() == ReceiveOutcome::formatChanged,
              "flush 之后第一帧重新报 formatChanged（即使格式没变）");
        check(queue.pendingCount() == 1U, "那一帧仍然留着");

        // 尺寸不同的那条路也顺带验一下，但它证明不了上面那一条。
        (void)queue.receive(&picture);
        queue.push(one(makeFrame(32, 16, 500)));
        auto changed = queue.receive(&picture);
        check(changed.hasValue() &&
                  changed.value() == ReceiveOutcome::formatChanged,
              "尺寸变了同样报 formatChanged");
    }

    // ---- 队列满：背压是信号，不是错误 ----
    {
        DecodedFrameQueue queue{pool};
        check(!queue.full(), "空队列不满");
        for (int i = 0; i < 8; ++i) {
            check(!queue.full(), "第 " + std::to_string(i) + " 帧之前还没满");
            queue.push(one(makeFrame(16, 8, static_cast<std::uint16_t>(i))));
        }
        check(queue.full(), "攒够之后满了");
        // 取走一帧就又能收了。
        DecodedPicture picture;
        (void)queue.receive(&picture);  // formatChanged
        (void)queue.receive(&picture);  // produced
        check(!queue.full(), "取走一帧之后不再满");
    }

    // ---- 没有主机存储的帧要如实报错 ----
    {
        DecodedFrameQueue queue{pool};
        DecodedFrame empty;  // host 与 native 都是空
        queue.push(one(std::move(empty)));
        DecodedPicture picture;
        check(!queue.receive(&picture),
              "hostP010 配置却拿到没有主机存储的帧时如实报错");
    }

    // ---- 工厂：解码器每条流一个 ----
    //
    // **每条拒绝都用一份合法的 hvcC 去验。** 配置字节解析不了的话，codec 名、
    // 输出域、参数集校验三条检查一条都轮不到——那样它们的变异全是惰性的，
    // 而测试看起来还挺全。
    {
        MppVideoDecoderFactory factory{pool};
        const std::vector<std::uint8_t> validHvcC =
            pano::platforms::rockchip::testing::makeHvcC();
        check(!validHvcC.empty(), "夹具：造得出一份合法的 hvcC");

        VideoDecoderRequest good;
        good.codec = "hevc";
        good.configuration = validHvcC;
        good.outputDomain = domains::host;
        check(factory.supports(good), "合法请求被接受（非空性守卫）");

        // 一、codec 名。配置是合法的 hvcC，所以只有这条检查能拦住它。
        VideoDecoderRequest wrongCodec = good;
        wrongCodec.codec = "av1";
        check(!factory.supports(wrongCodec), "不认识的 codec 被拒绝");
        check(!factory.open(wrongCodec), "open 也拒绝");

        // 二、输出域。不满足时如实拒绝，**不要**悄悄给主机域——那会让计划里
        // 记的域与实际不符，跨域的边随之算错。
        VideoDecoderRequest wrongDomain = good;
        wrongDomain.outputDomain = ResourceDomainID{"gles"};
        check(!factory.supports(wrongDomain), "要不到的输出域被拒绝");

        // 三、参数集校验。合法的 hvcC 配上 4:2:2 的参数集——解析得了，
        // 但解不了。这是那条检查唯一能拦住而别处拦不住的输入。
        VideoDecoderRequest wrongChroma = good;
        wrongChroma.configuration =
            pano::platforms::rockchip::testing::makeHvcC(2U, 2U, 2U);
        check(!wrongChroma.configuration.empty(), "夹具：4:2:2 的 hvcC 也造得出");
        check(!factory.supports(wrongChroma),
              "解析得了但不是 4:2:0 的参数集被拒绝");

        // 四、配置字节压根解析不了。
        VideoDecoderRequest garbage = good;
        garbage.configuration = {0x00, 0x01, 0x02};
        check(!factory.supports(garbage), "解析不了的配置字节被拒绝");

        // supports 与 open 必须给出一致的答案——supports 说行而 open 失败，
        // 就是"返回 true 然后在第一帧失败"的那种错。
        for (const auto& item : {std::pair{"合法", good},
                                 std::pair{"codec 不对", wrongCodec},
                                 std::pair{"域不对", wrongDomain},
                                 std::pair{"色度格式不对", wrongChroma},
                                 std::pair{"字节是垃圾", garbage}}) {
            const bool said = factory.supports(item.second);
            auto opened = factory.open(item.second);
            // 没有 MPP 的机器上 open 会因为"没有 MPP"失败，那与 supports 的
            // 判断无关——所以只在 supports 说不行时要求 open 也不行。
            if (!said) {
                check(!opened, std::string{"supports 说不行时 open 也不行（"} +
                                   item.first + "）");
            }
        }
    }

    // ---- 构造：原生 DMA-BUF 输出如实拒绝，不摆空壳 ----
    {
        HevcDecoderConfig config;
        config.output = DecoderOutput::nativeNv15;
        auto refused = MppVideoDecoding::create(config, pool);
        check(!refused, "原生 DMA-BUF 输出被拒绝");
        if (!refused) {
            check(refused.error().code() == ErrorCode::unsupported,
                  "理由是不支持");
        }
        config.output = DecoderOutput::hostP010;
        check(!MppVideoDecoding::create(config, nullptr),
              "没有资源池时被拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
