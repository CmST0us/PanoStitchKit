// 迁移等价性对照：Metal 的 P010 ↔ RGBA16Float kernel 包 vs 旧的 MetalP010Session。
//
// 同一台机器、同一块 GPU、同一份 MSL、同一组 BT.709 参数（`contracts/bt709.hpp`
// 的 `Bt709LimitedParameters`，GLES 侧用的也是它），输出必须**逐位**相同。
//
// 两条路都用旧实现的公开入口取夹具，不碰私有类型：
//
//   编码  host RGBA16F →（旧）convertRgba16FloatToEncoderP010 → CVPixelBuffer
//        → copyToP010 → host P010；与（新）encodeP010 的结果比。
//   解码  上一步得到的 CVPixelBuffer →（旧）readP010Bt709LimitedToRgba16Float；
//        同一份 host P010 →（新）decodeP010。两者比。
//
// 这样串起来还顺带保证了两条路的输入**确实是同一份字节**——各造各的夹具时，
// 差异可能来自夹具而不是实现。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

constexpr std::uint32_t kWidth = 512;
constexpr std::uint32_t kHeight = 512;

// half 位型。测试里只需要把 [0,1] 的值写成 half，不需要完整的转换库。
std::uint16_t toHalf(float value) {
    if (!(value > 0.0F)) return 0;
    if (value >= 1.0F) return 0x3C00;  // 1.0
    int exponent = 0;
    const float mantissa = std::frexp(value, &exponent);  // [0.5, 1)
    const int biased = exponent - 1 + 15;
    if (biased <= 0) return 0;
    const std::uint32_t fraction =
        static_cast<std::uint32_t>((mantissa * 2.0F - 1.0F) * 1024.0F + 0.5F);
    return static_cast<std::uint16_t>((biased << 10) | (fraction & 0x3FF));
}

}  // namespace

int main() {
    using namespace pano::platforms::metal;

    std::printf("Metal P010 转换的迁移对照\n");

    panostitchkit::MetalP010Session legacy;
    if (const auto ready = legacy.initialize(); !ready.ok()) {
        std::printf("这台机器上没有可用的 Metal P010 会话：%s\n",
                    ready.message.c_str());
        return 77;
    }

    // 编码目标要从一个真实编码器的 pixel buffer pool 取。
    panostitchkit::VideoToolboxEncoderConfig encoderConfig;
    encoderConfig.width = kWidth;
    encoderConfig.height = kHeight;
    encoderConfig.average_bitrate = 2'000'000;
    encoderConfig.keyframe_interval = 30;
    encoderConfig.require_hardware = false;
    auto encoder = panostitchkit::VideoToolboxHevcEncoder::create(encoderConfig);
    if (!encoder) {
        std::printf("建不出 HEVC 编码器（%s），跳过。\n",
                    encoder.status().message.c_str());
        return 77;
    }

    MetalContext context;
    if (pano::Status ok = context.initialize(kernels::p010ShaderSource()); !ok) {
        std::printf("新 provider 无法建立 Metal 上下文：%s\n",
                    std::move(ok).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceName().c_str());
    if (pano::Status ok = kernels::prepareP010(context); !ok) {
        check(false, "建 P010 的两条 compute 管线：" +
                         std::move(ok).error().message());
        return 1;
    }
    MetalResourceCache cache(context.runtime(), context.device());

    // —— 夹具：有结构、覆盖量化边界的 RGBA16Float ——
    //
    // 平坦画面测不出量化边界上的差异，而边界正是求值顺序会咬人的地方。
    pano::Rgba16FloatBuffer source;
    {
        auto allocated = pano::Rgba16FloatBuffer::allocate(kWidth, kHeight);
        if (!allocated) {
            check(false, "分配 RGBA16Float 夹具");
            return 1;
        }
        source = std::move(allocated).value();
    }
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::size_t at = (std::size_t(y) * kWidth + x) * 4U;
            // 伪随机而不是斜坡：斜坡上相邻像素的值高度相关，2×2 平均落在量化
            // 边界上的机会很少。这里要的是把边界尽量踩满。
            const auto noise = [&](unsigned salt) {
                unsigned h = x * 374761393U + y * 668265263U + salt * 2246822519U;
                h = (h ^ (h >> 13)) * 1274126177U;
                return float(h % 65536U) / 65535.0F;
            };
            const float r = noise(1U);
            const float g = noise(2U);
            const float b = noise(3U);
            source.half_bits[at] = toHalf(r);
            source.half_bits[at + 1U] = toHalf(g);
            source.half_bits[at + 2U] = toHalf(b);
            source.half_bits[at + 3U] = 0x3C00;  // alpha = 1
        }
    }

    // —— 编码方向 ——
    panostitchkit::ConstRgba16FloatImageView legacyView;
    legacyView.data = source.half_bits.data();
    legacyView.width = kWidth;
    legacyView.height = kHeight;
    legacyView.row_stride = source.rowStride;
    auto legacyEncoded =
        legacy.convertRgba16FloatToEncoderP010(legacyView, *encoder.value());
    if (!legacyEncoded) {
        check(false, "旧实现的 RGBA16F → P010 失败：" +
                         legacyEncoded.status().message);
        return 1;
    }
    auto legacyP010 = legacyEncoded.value().copyToP010();
    if (!legacyP010.ok()) {
        check(false, "读出旧实现的 P010：" + legacyP010.status().message);
        return 1;
    }

    auto encoded = kernels::encodeP010(context, cache, source.view());
    if (!encoded) {
        check(false, "新实现的 RGBA16F → P010 失败：" +
                         std::move(encoded).error().message());
        return 1;
    }
    check(legacyP010.value().width == encoded.value().width &&
              legacyP010.value().height == encoded.value().height,
          "编码方向：尺寸一致");
    check(legacyP010.value().y_plane == encoded.value().luma,
          "编码方向：亮度平面逐位相同");
    check(legacyP010.value().uv_plane == encoded.value().chroma,
          "编码方向：色度平面逐位相同");

    // —— 解码方向 ——
    auto legacyDecoded =
        legacy.readP010Bt709LimitedToRgba16Float(legacyEncoded.value());
    if (!legacyDecoded) {
        check(false, "旧实现的 P010 → RGBA16F 失败：" +
                         legacyDecoded.status().message);
        return 1;
    }
    pano::ConstP010Image input;
    input.width = encoded.value().width;
    input.height = encoded.value().height;
    const std::size_t p010RowStride = std::size_t(kWidth) * sizeof(std::uint16_t);
    input.luma = {encoded.value().luma, p010RowStride};
    input.chroma = {encoded.value().chroma, p010RowStride};
    auto decoded = kernels::decodeP010(context, cache, input);
    if (!decoded) {
        check(false, "新实现的 P010 → RGBA16F 失败：" +
                         std::move(decoded).error().message());
        return 1;
    }
    check(legacyDecoded.value().width == decoded.value().width &&
              legacyDecoded.value().height == decoded.value().height,
          "解码方向：尺寸一致");
    check(legacyDecoded.value().half_bits == decoded.value().half_bits,
          "解码方向：RGBA16Float 逐位相同");

    // —— 非空洞性 ——
    //
    // 全零或一片同色时"逐位相同"可以由两边都没算而成立。
    std::size_t nonZero = 0;
    std::size_t distinct = 0;
    const std::uint16_t first =
        encoded.value().luma.empty() ? 0 : encoded.value().luma[0];
    for (const std::uint16_t value : encoded.value().luma) {
        if (value != 0U) ++nonZero;
        if (value != first) ++distinct;
    }
    check(nonZero > encoded.value().luma.size() / 2U, "编出的亮度不是一片零");
    check(distinct > encoded.value().luma.size() / 4U, "编出的亮度不是一片同色");
    // 色度必须真的被 2×2 平均过：相邻两个色度纹素不应处处相同。
    std::size_t chromaDistinct = 0;
    for (std::size_t index = 2; index < encoded.value().chroma.size(); index += 2) {
        if (encoded.value().chroma[index] != encoded.value().chroma[index - 2U]) {
            ++chromaDistinct;
        }
    }
    check(chromaDistinct > encoded.value().chroma.size() / 8U,
          "编出的色度沿 x 有变化");

    if (failures == 0) {
        std::printf("    %zu + %zu 个分量（编码）与 %zu 个 half（解码）逐位相同\n"
                    "\n全部一致\n",
                    encoded.value().luma.size(), encoded.value().chroma.size(),
                    decoded.value().half_bits.size());
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
