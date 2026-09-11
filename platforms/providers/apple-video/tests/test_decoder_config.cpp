// VideoToolbox HEVC 解码器的契约测试。
//
// 配置校验是**与设备无关**的：一份参数集是不是 4:2:0 Main10，答案不该因为换了
// 台机器而不同。所以这一半在任何机器上都跑，两份实现（有 MPP / 没 MPP）必须给出
// 同一个答案——否则就会出现"在 Mac 上能过、到板子上才炸"。
//
// 真正的解码对照在 tests/ 里做，不在这一层：这里没有码流。那边用 legacy 的
// VideoToolbox **编码器**现造 HEVC 数据当夹具——本机没有素材文件，而编码器不是
// 被测对象，用它造数据比依赖外部文件更自足。

#include <cstdio>
#include <cstdint>
#include <vector>

#include "pano/platforms/apple/hevc_decoder.hpp"

namespace {

using namespace pano::platforms::apple;
namespace hevc = pano::containers::hevc;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what);
    if (!ok) ++failures;
}

// 按语法顺序写位，最后补上 NAL header。只写到位深为止——解析器也停在那里。
class BitWriter {
public:
    void write(std::uint32_t value, unsigned count) {
        for (unsigned index = 0; index < count; ++index) {
            const unsigned bit = (value >> (count - 1U - index)) & 1U;
            if (used_ == 0U) bytes_.push_back(0U);
            bytes_.back() |= static_cast<std::uint8_t>(bit << (7U - used_));
            used_ = (used_ + 1U) & 7U;
        }
    }
    void writeUe(std::uint32_t value) {
        unsigned bits = 0U;
        std::uint64_t limit = 1U;
        while (std::uint64_t(value) + 1U >= limit * 2U) {
            ++bits;
            limit *= 2U;
        }
        write(0U, bits);
        write(value + 1U, bits + 1U);
    }
    std::vector<std::uint8_t> finishSps() const {
        std::vector<std::uint8_t> nal = {static_cast<std::uint8_t>(33U << 1U), 1U};
        std::size_t zeros = 0U;
        for (const std::uint8_t value : bytes_) {
            if (zeros >= 2U && value <= 0x03U) {
                nal.push_back(0x03U);
                zeros = 0U;
            }
            nal.push_back(value);
            zeros = value == 0U ? zeros + 1U : 0U;
        }
        return nal;
    }

private:
    std::vector<std::uint8_t> bytes_;
    unsigned used_ = 0U;
};

std::vector<std::uint8_t> makeSps(std::uint32_t chromaFormatIdc,
                                  std::uint32_t bitDepthLumaMinus8,
                                  std::uint32_t bitDepthChromaMinus8) {
    BitWriter writer;
    writer.write(0U, 4U);   // sps_video_parameter_set_id
    writer.write(0U, 3U);   // max_sub_layers_minus1 = 0
    writer.write(1U, 1U);   // temporal_id_nesting
    writer.write(0U, 2U);   // profile_space
    writer.write(0U, 1U);   // tier
    writer.write(2U, 5U);   // profile_idc = 2（Main10）
    writer.write(0U, 32U);  // compatibility flags
    for (int index = 0; index < 6; ++index) writer.write(0U, 8U);
    writer.write(120U, 8U);  // level_idc
    writer.writeUe(0U);      // sps_seq_parameter_set_id
    writer.writeUe(chromaFormatIdc);
    if (chromaFormatIdc == 3U) writer.write(0U, 1U);
    writer.writeUe(3840U);
    writer.writeUe(2160U);
    writer.write(0U, 1U);  // conformance_window_flag
    writer.writeUe(bitDepthLumaMinus8);
    writer.writeUe(bitDepthChromaMinus8);
    writer.write(0U, 8U);
    return writer.finishSps();
}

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
    std::printf("VideoToolbox HEVC 解码器的配置校验\n");
    std::printf("    这台机器上的 VideoToolbox：%s\n", videoToolboxAvailable() ? "有" : "无");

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

    // create() 在两种机器上的契约：没有 VideoToolbox 时是 unsupported，不是崩溃；
    // 有 VideoToolbox 时能建出来，而且非法配置**在碰 MPP 之前**就被拒绝。
    {
        auto rejected = HevcDecoder::create(makeConfig(3U, 2U, 2U));
        check(!rejected, "非法配置在 create() 就被拒绝");
    }
    {
        auto decoder = HevcDecoder::create(makeConfig(1U, 2U, 2U));
        if (videoToolboxAvailable()) {
            // **这里刻意期待失败。**
            //
            // 上面那些用例构造的 SPS 只写到位深为止——够 parseSpsConfigurationFields
            // 解析，但不是一份真正的参数集（VPS/PPS 是三字节占位，SPS 后面的语法
            // 也没写）。VideoToolbox 会在
            // CMVideoFormatDescriptionCreateFromHEVCParameterSets 拒绝它。
            //
            // 这恰好说明了一件该说清的事：`validateDecoderConfig` 是**必要条件，
            // 不是充分条件**。它挡住的是"格式明显不对"，挡不住"这份参数集不是
            // 真的"。真实参数集下能不能建出 session，由 tests/ 里那条用 legacy
            // 编码器造数据的对照回答——这一层没有码流。
            check(!decoder, "合成的参数集通过了本层校验，但被 VideoToolbox 拒绝");
            if (!decoder) {
                std::printf("      %s\n",
                            std::move(decoder).error().message().c_str());
            }
        } else {
            check(!decoder, "没有 VideoToolbox 时 create() 返回错误而不是崩溃");
        }
    }

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
