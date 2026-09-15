// MPP 编码器**只有它自己知道的事**：配置校验、请求翻译、输入格式与资源域的搭配。
//
// 这些判断全都**不需要设备**：一组尺寸/帧率/GOP 合不合法、一份请求该配成哪种输入，
// 答案不该因为换了台机器而不同。真正的编码在板子上由
// `sdk.migration_mpp_encoder` 与遗留实现逐位对照。
//
// 最要紧的一条是 `supports()` 与 `open()` 一致：只看"配置能不能解析"的话，一个缺
// `ImageSource` 的工厂会对 DMA-BUF 的请求说"能"，然后第一帧才失败——而那正是
// `supports()` 存在要避免的事。

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/rockchip/video_encoding.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::rockchip;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

ImageDescriptor nv12(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 8;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::bt709;
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

ImageDescriptor rgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor = nv12(width, height);
    descriptor.channels = ChannelOrder::rgba;
    descriptor.hasAlpha = true;
    return descriptor;
}

VideoEncoderRequest request(ImageDescriptor input, ResourceDomainID domain) {
    VideoEncoderRequest value;
    value.codec = "hevc";
    value.input = std::move(input);
    value.inputDomain = domain;
    value.frameRateNumerator = 30;
    value.frameRateDenominator = 1;
    value.keyframeInterval = 30;
    return value;
}

}  // namespace

int main() {
    std::printf("MPP 编码器的配置与请求翻译\n");

    // ---- 配置校验：每条拒绝都从一份合法配置改一个字段 ----
    //
    // **拿一份处处不同的配置去验某条拒绝，会被别的字段顺带挡住**——那样那条检查
    // 怎么改都测不出来。
    HevcEncoderConfig good;
    good.width = 1920;
    good.height = 1080;
    check(validateEncoderConfig(good).hasValue(), "合法配置通过（非空性守卫）");

    const auto refused = [&](auto mutate, const char* what) {
        HevcEncoderConfig config = good;
        mutate(config);
        check(!validateEncoderConfig(config), what);
    };
    refused([](auto& c) { c.width = 0; }, "宽为零被拒绝");
    refused([](auto& c) { c.width = 8194; }, "宽超过 8192 被拒绝");
    refused([](auto& c) { c.width = 1921; }, "奇数宽被拒绝（4:2:0）");
    refused([](auto& c) { c.height = 1081; }, "奇数高被拒绝（4:2:0）");
    refused([](auto& c) { c.frameRateNumerator = 0; }, "帧率分子为零被拒绝");
    refused([](auto& c) { c.frameRateDenominator = 0; }, "帧率分母为零被拒绝");
    refused([](auto& c) { c.keyframeInterval = 0; },
            "GOP 为零被拒绝（导出要一个确定的 GOP）");
    refused([](auto& c) { c.quantizer = 52; }, "QP 超过 51 被拒绝");

    // ---- 工厂：请求翻译，以及 supports 与 open 一致 ----
    auto hostPool = platforms::host::HostResourcePool::create();
    auto hostAccess =
        std::make_shared<platforms::host::HostResourceAccess>(hostPool);

    {
        // 只配主机访问：接主机域的 NV12，不接 DMA-BUF。
        MppVideoEncoderFactory hostOnly{hostAccess};
        const bool available = mppEncoderAvailable();
        check(hostOnly.supports(request(nv12(1920, 1080), domains::host)) ==
                  available,
              "主机域 NV12：supports 与这台机器有没有 MPP 一致");
        check(!hostOnly.supports(
                  request(nv12(1920, 1080), interop::dmabuf::kDmaBufDomain)),
              "没有 ImageSource 时不接 DMA-BUF");
        // **与 open 一致。** 这一条在任何机器上都成立：拒绝不依赖设备。
        check(!hostOnly.open(
                  request(nv12(1920, 1080), interop::dmabuf::kDmaBufDomain)),
              "它也开不出来");

        // 不认识的 codec。
        VideoEncoderRequest wrongCodec =
            request(nv12(1920, 1080), domains::host);
        wrongCodec.codec = "av1";
        check(!hostOnly.supports(wrongCodec), "不认识的 codec 被拒绝");
        check(!hostOnly.open(wrongCodec), "open 也拒绝");

        // RGBA 只走 DMA-BUF：主机那一路没有对应实现，**不要**替调用方先转一遍。
        check(!hostOnly.supports(request(rgba8(1920, 1080), domains::host)),
              "主机域的 RGBA8 被拒绝");

        // 别的资源域一律拒绝。
        check(!hostOnly.supports(
                  request(nv12(1920, 1080), ResourceDomainID{"test.gles"})),
              "别的资源域被拒绝");

        // **P010 现在接**：产品的 ordinary Main10 链就是这一档。此前这里断言的是
        // "10 bit 被拒绝"，而那条拒绝让新架构在板子上根本出不了片——真素材上
        // `openEncoder` 直接失败。
        ImageDescriptor p010 = nv12(1920, 1080);
        p010.sample = SampleType::unorm16;
        p010.bitsPerSample = 10;
        // **P010 那一条问的是另一件事**：有 MPP 不等于这块硬件能编 10 bit。
        // RK3588 上就是"有 MPP、但只出 8 位"，所以这里比的是
        // `mppMain10EncoderAvailable()`，而它是量出来的。
        check(hostOnly.supports(request(p010, domains::host)) ==
                  mppMain10EncoderAvailable(),
              "主机域的 P010：supports 与实测的 Main10 能力一致");
        // 非空性：两条能力不是同一个布尔——否则上面那条可以由"两个都是 false"
        // 意外满足。在没有 MPP 的机器上两者都是假，这一条只在板子上载重。
        if (!available) {
            check(!mppMain10EncoderAvailable(),
                  "没有 MPP 时 Main10 也不可用");
        }
        // DMA-BUF 里的 10 bit 另算：那要一套自己的对齐约定，没人验过之前如实拒绝。
        check(!hostOnly.supports(
                  request(p010, interop::dmabuf::kDmaBufDomain)),
              "DMA-BUF 的 P010 仍被拒绝（没有 nativeP010）");
        // 容器位宽当有效位写（16 而不是 10）时**不认**：`bitsPerSample` 是有效位，
        // 混用会让一个 16 bit 的面被当成 P010 喂进去。
        ImageDescriptor sixteen = p010;
        sixteen.bitsPerSample = 16;
        check(!hostOnly.supports(request(sixteen, domains::host)),
              "unorm16/16 位不被当成 P010");
    }

    {
        // 配上 ImageSource 之后 DMA-BUF 的两种格式都接。
        auto pool = interop::dmabuf::DmaBufResourcePool::create();
        if (pool) {
            MppVideoEncoderFactory both{hostAccess, pool.value()};
            const bool available = mppEncoderAvailable();
            check(both.supports(request(nv12(1920, 1080),
                                        interop::dmabuf::kDmaBufDomain)) ==
                      available,
                  "DMA-BUF NV12：supports 与设备一致");
            check(both.supports(request(rgba8(1920, 1080),
                                        interop::dmabuf::kDmaBufDomain)) ==
                      available,
                  "DMA-BUF RGBA8：supports 与设备一致");
        } else {
            std::printf("  这台机器上没有 DMA-BUF 堆：那两条跳过\n");
        }
    }

    // ---- 没有设备时构造如实失败，而不是返回一个用不了的对象 ----
    if (!mppEncoderAvailable()) {
        check(!HevcEncoder::create(good), "没有 MPP 时构造失败");
        std::printf("\n这台机器上没有 MPP：真正的编码在板子上验。\n");
    }

    if (mppEncoderAvailable()) {
        HevcEncoderConfig config;
        config.width = 1920;
        config.height = 1080;
        config.input = EncoderInput::hostNv12;
        const auto descriptor = nv12(config.width, config.height);
        auto encoder = MppVideoEncoding::create(config, descriptor, hostAccess);
        check(bool(encoder), "异步编码器可创建");
        if (encoder) {
            auto gate = std::make_shared<CompletionSource>();
            auto lease = hostPool->acquireImage(descriptor);
            if (!lease) return 1;
            auto view = hostAccess->mapOutput(lease.value(), descriptor);
            if (!view) return 1;
            for (unsigned plane = 0; plane != 2; ++plane) {
                auto mapped = view.value()->plane(plane);
                if (!mapped) return 1;
                std::memset(mapped.value().data, plane ? 128 : 64,
                            mapped.value().rowStride * (plane ? 540 : 1080));
            }
            view.value().reset();
            auto published = std::move(lease).value().publish(Completion{gate});
            if (!published) return 1;
            TimedPicture picture;
            picture.image = ImageSurface{descriptor, std::move(published).value()};
            picture.duration = MediaTime::makeUnchecked(1, 50, clocks::presentation);
            for (int i = 0; i != 3; ++i) {
                picture.presentationTime = MediaTime::makeUnchecked(i, 50, clocks::presentation);
                auto sent = encoder.value()->submit(picture);
                check(sent && sent.value() == SubmitOutcome::accepted,
                      "未完成的输入不阻塞 submit，且保留 lease");
            }
            auto blocked = encoder.value()->submit(picture);
            check(blocked && blocked.value() == SubmitOutcome::wouldBlock,
                  "包括在途输入的队列严格限制为三帧");
            picture = {};
            gate->signalReady();
            check(bool(encoder.value()->drain()), "drain 等待全部已接收帧");
            for (int i = 0; i != 3; ++i) {
                EncodedSample sample;
                auto received = encoder.value()->receive(&sample);
                check(received && received.value() == ReceiveOutcome::produced &&
                          !sample.data.empty() &&
                          sample.presentationTime.value() == i && sample.presentationTime.timescale() == 50 &&
                          sample.decodeTime.value() == sample.presentationTime.value() &&
                          sample.decodeTime.timescale() == sample.presentationTime.timescale(),
                      "排空无丢帧，顺序与无 B 帧时间戳保留");
            }
            EncodedSample sample;
            auto ended = encoder.value()->receive(&sample);
            check(ended && ended.value() == ReceiveOutcome::endOfStream, "仅全部取完后结束");
            check(!encoder.value()->submit({}), "排空后拒绝提交");
            check(encoder.value()->pendingCount() == 0, "排空并取完后无在途资源");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
