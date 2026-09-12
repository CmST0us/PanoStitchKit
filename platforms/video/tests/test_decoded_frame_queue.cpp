// `DecodedFrameQueue` 的协议语义。
//
// 队列深度、背压、`formatChanged` 的时机、flush 之后要重新宣告格式——这些是
// **协议**的事，与哪个硬件解的码无关。所以它们住在 `platforms/video`，在任何
// 机器上都测：没有硬件解码器的机器上 `HevcDecoder::create` 直接失败，队列逻辑
// 一行都跑不到，那才是真正测不到的东西。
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
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/video/decoded_frame_queue.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::video;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// 夹具帧的呈现时间。**不是零**：零是 MediaTime 的默认值，用它做断言的话
// "时间根本没传过来"与"传对了"看起来一模一样。
const MediaTime kFrameTime =
    MediaTime::makeUnchecked(1800, 90000, clocks::presentation);

// 一帧手工造的 P010。**逐像素不同**：整幅常数会让"搬过去的是不是这一块"
// 与行错位都不可观测。
HostDecodedFrame makeFrame(std::uint32_t width, std::uint32_t height,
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
    HostDecodedFrame frame;
    frame.host = std::move(buffer);
    frame.presentationTime = kFrameTime;
    return frame;
}

std::vector<HostDecodedFrame> one(HostDecodedFrame frame) {
    std::vector<HostDecodedFrame> frames;
    frames.push_back(std::move(frame));
    return frames;
}

}  // namespace

int main() {
    std::printf("DecodedFrameQueue 的协议语义\n");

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

    // ---- 载荷与队列类型不符的帧在 push 那一刻就被丢掉 ----
    //
    // 比"留到 receive 再报错"强：收下它就意味着后面每一步都要为"这一帧其实是另一
    // 种"留一条分支，而真正的原因（解码器的输出配置与队列的构造方式不是一套）
    // 会被埋掉。被丢掉的数量是可见的，所以它不是静默丢弃。
    {
        DecodedFrameQueue queue{pool};
        QueuedDecodedFrame empty;  // 两种载荷都空
        queue.push(one(std::move(empty)));
        check(queue.rejectedCount() == 1U, "两种载荷都空的帧被丢掉并记下");
        check(queue.pendingCount() == 0U, "它没有进队列");

        // 原生帧进主机队列同样被丢掉。
        QueuedDecodedFrame native;
        native.native = std::make_shared<interop::dmabuf::Image>();
        queue.push(one(std::move(native)));
        check(queue.rejectedCount() == 2U, "原生帧进主机队列也被丢掉");

        DecodedPicture picture;
        auto outcome = queue.receive(&picture);
        // 队列空且没排空：**notReady**，不是错误——"暂时没有"与"出错了"是两件事。
        check(outcome.hasValue() &&
                  outcome.value() == ReceiveOutcome::notReady,
              "队列空时是 notReady 而不是错误");
    }

    // ---- 原生 DMA-BUF 帧走同一套时序 ----
    //
    // 这一段用**合成的** `Image`（fd 取 0，`lease` 是个哑对象）：`validate()` 不去
    // 碰那个 fd，所以时序语义在任何机器上都跑得到——那正是把队列从解码器里拿出来
    // 的理由。真实 AFBC 帧的导入由板子上的用例验。
    {
        auto adoptions = interop::dmabuf::AdoptedDmaBufTable::create();
        DecodedFrameQueue queue{adoptions};

        const auto makeNative = [](std::uint32_t width, std::uint32_t height) {
            auto image = std::make_shared<interop::dmabuf::Image>();
            image->fd = 0;
            image->width = width;
            image->height = height;
            image->storageHeight = height;
            image->strideBytes = width;  // NV12：亮度一行就是 width 字节
            image->sizeBytes = static_cast<std::size_t>(width) * height * 3U / 2U;
            image->format = interop::dmabuf::PixelFormat::nv12;
            image->lease = std::make_shared<int>(0);
            return image;
        };

        // 主机帧进原生队列被丢掉——**两个方向都要验**，只验一个的话"永远丢掉"
        // 也能通过。
        QueuedDecodedFrame hostFrame;
        hostFrame.host = std::make_shared<P010Buffer>();
        queue.push(one(std::move(hostFrame)));
        check(queue.rejectedCount() == 1U, "主机帧进原生队列被丢掉");
        check(queue.pendingCount() == 0U, "它没有进队列");

        QueuedDecodedFrame frame;
        const MediaTime stamp =
            MediaTime::makeUnchecked(1800, 90000, clocks::presentation);
        frame.presentationTime = stamp;
        frame.duration =
            MediaTime::makeUnchecked(3000, 90000, clocks::presentation);
        frame.native = makeNative(64U, 32U);
        queue.push(one(std::move(frame)));
        check(queue.pendingCount() == 1U, "原生帧进了原生队列");

        DecodedPicture picture;
        auto first = queue.receive(&picture);
        check(first.hasValue() &&
                  first.value() == ReceiveOutcome::formatChanged,
              "第一帧先报格式（与主机那条路同一套时序）");
        auto second = queue.receive(&picture);
        check(second.hasValue() && second.value() == ReceiveOutcome::produced,
              "再取一次拿到那一帧");
        if (second && second.value() == ReceiveOutcome::produced) {
            // **落在 DMA-BUF 域上**，不是主机域。这一条是整件事的要点：
            // 悄悄搬到主机域会让计划里记的域与实际不符，跨域的边随之算错。
            check(picture.image.domain() == interop::dmabuf::kDmaBufDomain,
                  "交出去的面在 DMA-BUF 域上");
            check(picture.image.descriptor().width == 64U &&
                      picture.image.descriptor().height == 32U,
                  "尺寸取的是可见矩形");
            check(picture.image.descriptor().channels ==
                      ChannelOrder::yuv420SemiPlanar,
                  "NV12 是 4:2:0 半平面");
            // 时间随帧走。
            check(picture.presentationTime.value() == stamp.value() &&
                      picture.presentationTime.timescale() ==
                          stamp.timescale(),
                  "呈现时间跟着帧");
            // 收养表登记了一条，而且**没有拷贝任何像素**。
            check(adoptions->adoptionCount() == 1U, "收养了一块");
            check(adoptions->liveCount() == 1U, "租约还在，登记也还在");
        }
        // 面交出去之后放手，收养表就该松手——那块缓冲不是我们的。
        picture.image = ImageSurface{};
        check(adoptions->liveCount() == 0U, "租约释放后收养表松手");
    }


    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
