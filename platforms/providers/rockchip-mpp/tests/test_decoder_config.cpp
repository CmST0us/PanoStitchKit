// MPP HEVC 解码器的契约测试。
//
// 配置校验是**与设备无关**的：一份参数集是不是 4:2:0 Main10，答案不该因为换了
// 台机器而不同。所以这一半在任何机器上都跑，两份实现（有 MPP / 没 MPP）必须给出
// 同一个答案——否则就会出现"在 Mac 上能过、到板子上才炸"。
//
// 真正的解码对照在 tests/ 里用真实素材做，不在这一层：这里没有码流。

#include <cstdio>
#include <cstdint>
#include <vector>

#include "pano/platforms/video/hevc_fixture.hpp"
#include "pano/platforms/rockchip/hevc_decoder.hpp"

namespace {

using namespace pano::platforms::rockchip;
namespace hevc = pano::containers::hevc;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what);
    if (!ok) ++failures;
}

using pano::platforms::video::testing::makeSps;

HevcDecoderConfig makeConfig(std::uint32_t chroma, std::uint32_t luma,
                             std::uint32_t chromaDepth) {
    HevcDecoderConfig config;
    config.parameterSets.vps = {static_cast<std::uint8_t>(32U << 1U), 1U, 0x0C};
    config.parameterSets.sps = makeSps(chroma, luma, chromaDepth);
    config.parameterSets.pps = {static_cast<std::uint8_t>(34U << 1U), 1U, 0x30};
    config.parameterSets.nalLengthSize = 4U;
    return config;
}

}  // namespace

int main() {
    std::printf("MPP HEVC 解码器的配置校验\n");
    std::printf("    这台机器上的 MPP：%s\n", mppAvailable() ? "有" : "无");

    // 先确认构造出来的 SPS 真的带着我想要的字段——否则下面的接受/拒绝测的是
    // 一份我以为是 Main10 但其实不是的数据。
    {
        const auto sps = makeSps(1U, 2U, 2U);
        auto fields = hevc::parseSpsConfigurationFields(sps);
        check(static_cast<bool>(fields), "构造出的 SPS 可解析");
        check(fields && fields.value().chromaFormatIdc == 1U &&
                  fields.value().bitDepthLumaMinus8 == 2U &&
                  fields.value().bitDepthChromaMinus8 == 2U,
              "构造出的 SPS 确实是 4:2:0 Main10");
    }

    check(static_cast<bool>(validateDecoderConfig(makeConfig(1U, 2U, 2U))),
          "4:2:0 Main10 被接受");
    check(!validateDecoderConfig(makeConfig(0U, 2U, 2U)), "单色（4:0:0）被拒绝");
    check(!validateDecoderConfig(makeConfig(2U, 2U, 2U)), "4:2:2 被拒绝");
    check(!validateDecoderConfig(makeConfig(3U, 2U, 2U)), "4:4:4 被拒绝");
    check(!validateDecoderConfig(makeConfig(1U, 0U, 0U)), "8 bit 被拒绝");
    check(!validateDecoderConfig(makeConfig(1U, 4U, 4U)), "12 bit 被拒绝");
    check(!validateDecoderConfig(makeConfig(1U, 2U, 0U)),
          "亮度 10 bit 而色度 8 bit 被拒绝");

    {
        auto missing = makeConfig(1U, 2U, 2U);
        missing.parameterSets.vps.clear();
        check(!validateDecoderConfig(missing), "缺 VPS 被拒绝");
    }
    {
        auto missing = makeConfig(1U, 2U, 2U);
        missing.parameterSets.pps.clear();
        check(!validateDecoderConfig(missing), "缺 PPS 被拒绝");
    }
    {
        auto shortPrefix = makeConfig(1U, 2U, 2U);
        shortPrefix.parameterSets.nalLengthSize = 2U;
        check(!validateDecoderConfig(shortPrefix), "2 字节长度前缀被拒绝");
    }
    {
        auto broken = makeConfig(1U, 2U, 2U);
        broken.parameterSets.sps = {static_cast<std::uint8_t>(33U << 1U), 1U};
        check(!validateDecoderConfig(broken), "截断的 SPS 被拒绝");
    }
    {
        auto wrongType = makeConfig(1U, 2U, 2U);
        wrongType.parameterSets.sps[0] = static_cast<std::uint8_t>(34U << 1U);
        check(!validateDecoderConfig(wrongType), "NAL 类型不是 33 的 SPS 被拒绝");
    }

    // create() 在两种机器上的契约：没有 MPP 时是 unsupported，不是崩溃；
    // 有 MPP 时能建出来，而且非法配置**在碰 MPP 之前**就被拒绝。
    {
        auto rejected = HevcDecoder::create(makeConfig(3U, 2U, 2U));
        check(!rejected, "非法配置在 create() 就被拒绝");
    }
    {
        auto decoder = HevcDecoder::create(makeConfig(1U, 2U, 2U));
        if (mppAvailable()) {
            if (!decoder) {
                std::printf("      %s\n", std::move(decoder).error().message().c_str());
            }
            check(static_cast<bool>(decoder), "有 MPP 时合法配置能建出解码器");
            if (decoder) {
                // 空提交必须被拒绝，且不能让解码器进入不可用状态。
                std::vector<DecodedFrame> completed;
                const auto pts =
                    pano::MediaTime::makeUnchecked(0, 90000, pano::clocks::presentation);
                check(!decoder.value()->decode({}, pts, pts, true, completed),
                      "空 access unit 被拒绝");
                check(completed.empty(), "被拒绝的提交没有产出帧");
            }
        } else {
            check(!decoder, "没有 MPP 时 create() 返回错误而不是崩溃");
        }
    }

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
