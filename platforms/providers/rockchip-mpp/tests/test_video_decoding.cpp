// MPP 的 `VideoDecoderFactory`：这个 provider 独有的那部分。
//
// 队列语义（背压、formatChanged 的时机、flush 之后重新宣告）与哪家硬件无关，
// 已经搬到 `platforms/video` 的 `test_decoded_frame_queue` 去了。留在这里的是
// **只有 MPP 认识的事**：hvcC 的翻译、codec 名、输出域、参数集校验。

#include <cstdio>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/video/hevc_fixture.hpp"
#include "pano/platforms/rockchip/video_decoding.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::rockchip;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    std::printf("MPP 的 VideoDecoderFactory\n");

    auto pool = HostResourcePool::create();

    // ---- 工厂：解码器每条流一个 ----
    //
    // **每条拒绝都用一份合法的 hvcC 去验。** 配置字节解析不了的话，codec 名、
    // 输出域、参数集校验三条检查一条都轮不到——那样它们的变异全是惰性的，
    // 而测试看起来还挺全。
    {
        MppVideoDecoderFactory factory{pool};
        const std::vector<std::uint8_t> validHvcC =
            pano::platforms::video::testing::makeHvcC();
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
            pano::platforms::video::testing::makeHvcC(2U, 2U, 2U);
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
