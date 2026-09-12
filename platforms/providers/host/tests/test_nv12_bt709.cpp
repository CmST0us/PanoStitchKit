// RGBA16Float → NV12 的数值契约。
//
// **对照来源是旧实现的 `apps/cli/stitch_linux.cpp:64` 那个 25 行的 `nv12()`。**
// 它是 CLI 里的一个 static 函数，链不进来，所以这里把它**逐字抄成 oracle**，并
// 在注释里写清来处：旧库退场时这份抄写就是规范本身。抄写与被测实现分开写（一个
// 逐块、一个逐像素展开），所以"两边同时抄错同一处"不会悄悄通过——真正危险的是
// 系数写错，而系数在两份里是独立敲的。
//
// 这条链上 NV12 只出现在 **RK3588** 那条出口：那块硬件的 HEVC 编码器只出 8 bit。
// Apple 那条走 P010，数值契约完全不同（`p010_bt709.hpp`），两者不能互相顶。

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/nv12_bt709.hpp"

namespace {

namespace host = pano::platforms::host;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

// 逐字抄自旧实现。**不要"顺手整理"**：查表、系数、求和方式与量化都是契约。
void legacyNv12(const std::uint16_t* data, std::size_t width,
                std::size_t height, std::size_t rowStrideWords,
                std::vector<std::uint8_t>& output) {
    static const auto lut = [] {
        std::array<float, 65536> table{};
        for (unsigned index = 0; index < table.size(); ++index) {
            const float value =
                pano::decodeBinary16(static_cast<std::uint16_t>(index));
            table[index] = std::isnan(value) ? 0.0F : std::clamp(value, 0.0F, 1.0F);
        }
        return table;
    }();
    output.assign(width * height * 3U / 2U, 0U);
    const auto code = [](float x, int low, int high) {
        return static_cast<std::uint8_t>(
            std::clamp(static_cast<int>(std::floor(x + 0.5F)), low, high));
    };
    for (std::size_t y = 0; y < height; y += 2U) {
        for (std::size_t x = 0; x < width; x += 2U) {
            float cb = 0;
            float cr = 0;
            for (unsigned dy = 0; dy < 2U; ++dy) {
                for (unsigned dx = 0; dx < 2U; ++dx) {
                    const std::uint16_t* pixel =
                        data + (y + dy) * rowStrideWords + (x + dx) * 4U;
                    const float r = lut[pixel[0]];
                    const float g = lut[pixel[1]];
                    const float b = lut[pixel[2]];
                    const float l = 0.2126F * r + 0.7152F * g + 0.0722F * b;
                    output[(y + dy) * width + x + dx] =
                        code(16.0F + 219.0F * l, 16, 235);
                    cb += (b - l) * (1.0F / 1.8556F);
                    cr += (r - l) * (1.0F / 1.5748F);
                }
            }
            const std::size_t at = width * height + (y / 2U) * width + x;
            output[at] = code(128.0F + 56.0F * cb, 16, 240);
            output[at + 1U] = code(128.0F + 56.0F * cr, 16, 240);
        }
    }
}

}  // namespace

int main() {
    std::printf("RGBA16Float → NV12 的数值契约\n");

    constexpr std::uint32_t kWidth = 64;
    constexpr std::uint32_t kHeight = 32;
    // 行跨度带 padding：两端都要按行跨度寻址，而不是按宽度。
    const std::size_t strideWords = kWidth * 4U + 8U;
    std::vector<std::uint16_t> input(strideWords * kHeight, 0U);
    std::mt19937 random{20260912U};
    std::uniform_int_distribution<int> bits{0, 0x3C00};
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            std::uint16_t* pixel = input.data() + y * strideWords + x * 4U;
            // 三类内容混在一帧里：随机、极值、以及 NaN/负数/超 1 的非法值。
            if (x < 4U) {
                pixel[0] = 0U;
                pixel[1] = 0x3C00U;  // 1.0
                pixel[2] = 0x7E00U;  // NaN
            } else if (x < 8U) {
                pixel[0] = 0xBC00U;  // -1.0
                pixel[1] = 0x4000U;  // 2.0
                pixel[2] = 0x3C00U;
            } else if (x < 12U) {
                // **饱和原色**：它们把色度推到限幅域的边界上。纯蓝
                // （b=1、l=0.0722）给 cb = 0.5/像素，四像素求和 2.0，
                // 128 + 56×2 = **240**——正好是上界。纯红同理给 240。
                // 所以这一块钉住的是"边界值算对了"，而不是"限幅生效了"：
                // 输入被查表夹在 [0,1] 之后，限幅在算术上永远不会真的削掉什么
                // （见文件末尾那段反向验证的记录）。
                const bool blue = (x % 4U) < 2U;
                pixel[0] = blue ? 0U : 0x3C00U;
                pixel[1] = 0U;
                pixel[2] = blue ? 0x3C00U : 0U;
            } else {
                pixel[0] = static_cast<std::uint16_t>(bits(random));
                pixel[1] = static_cast<std::uint16_t>(bits(random));
                pixel[2] = static_cast<std::uint16_t>(bits(random));
            }
            pixel[3] = 0x3C00U;
        }
    }

    std::vector<std::uint8_t> expected;
    legacyNv12(input.data(), kWidth, kHeight, strideWords, expected);

    // 输出也带 padding：色度平面的行跨度与亮度不必相同。
    const std::size_t lumaStride = kWidth + 16U;
    const std::size_t chromaStride = kWidth + 32U;
    std::vector<std::uint8_t> luma(lumaStride * kHeight, 0xAAU);
    std::vector<std::uint8_t> chroma(chromaStride * (kHeight / 2U), 0xAAU);
    host::ConstRgba16FloatImage source;
    source.data = {input.data(), input.size()};
    source.width = kWidth;
    source.height = kHeight;
    source.rowStrideBytes = strideWords * sizeof(std::uint16_t);
    host::Nv12Image target;
    target.luma = {luma.data(), luma.size()};
    target.chroma = {chroma.data(), chroma.size()};
    target.width = kWidth;
    target.height = kHeight;
    target.lumaRowStride = lumaStride;
    target.chromaRowStride = chromaStride;
    const pano::Status converted =
        host::convertRgba16FloatToNv12(source, target);
    check(converted.operator bool(),
          "转换成功" +
              (converted ? std::string()
                         : "：" + std::move(converted).error().message()));
    if (!converted) return 1;

    std::size_t differingLuma = 0;
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            if (luma[y * lumaStride + x] != expected[y * kWidth + x]) {
                ++differingLuma;
            }
        }
    }
    std::size_t differingChroma = 0;
    for (std::uint32_t y = 0; y < kHeight / 2U; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::uint8_t want =
                expected[static_cast<std::size_t>(kWidth) * kHeight +
                         y * kWidth + x];
            if (chroma[y * chromaStride + x] != want) ++differingChroma;
        }
    }
    check(differingLuma == 0U,
          "亮度与 oracle 逐字节相同（差 " + std::to_string(differingLuma) + "）");
    check(differingChroma == 0U,
          "色度与 oracle 逐字节相同（差 " + std::to_string(differingChroma) + "）");

    // ---- 非空性守卫 ----
    //
    // 上面两条可以由"两边都是常数"意外满足。
    {
        bool lumaVaries = false;
        bool chromaVaries = false;
        for (std::uint32_t x = 1; x < kWidth; ++x) {
            if (luma[x] != luma[0]) lumaVaries = true;
            if (chroma[x] != chroma[0]) chromaVaries = true;
        }
        check(lumaVaries && chromaVaries, "输出逐列变化（断言不是空的）");
        // 合法范围：亮度 [16,235]、色度 [16,240]。**要断言**——写满 0..255 的实现
        // 在目视上看不出来，只会让下游的限幅域转换整体偏色。
        bool legal = true;
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                const std::uint8_t value = luma[y * lumaStride + x];
                if (value < 16U || value > 235U) legal = false;
            }
        }
        for (std::uint32_t y = 0; y < kHeight / 2U; ++y) {
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                const std::uint8_t value = chroma[y * chromaStride + x];
                if (value < 16U || value > 240U) legal = false;
            }
        }
        check(legal, "所有码值落在 limited range 内");
        // padding 区没被写过：行跨度之外的字节仍是填充值。
        bool paddingIntact = true;
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            for (std::size_t x = kWidth; x < lumaStride; ++x) {
                if (luma[y * lumaStride + x] != 0xAAU) paddingIntact = false;
            }
        }
        check(paddingIntact, "亮度的 padding 区没被写过");
    }

    // ---- 拒绝路径 ----
    {
        host::Nv12Image odd = target;
        odd.width = kWidth - 1U;
        check(!odd.validate(), "奇数宽被拒绝");
        host::Nv12Image narrow = target;
        narrow.lumaRowStride = kWidth - 1U;
        check(!narrow.validate(), "行跨度小于一行被拒绝");
        host::ConstRgba16FloatImage mismatched = source;
        mismatched.height = kHeight / 2U;
        check(!host::convertRgba16FloatToNv12(mismatched, target),
              "输入输出尺寸不一致被拒绝");
    }

    // ---- 反向验证的记录 ----
    //
    // 七处变异抓住六处：亮度系数换成 BT.601、色度求和改成求平均、量化改成截断、
    // NaN 不记 0、色度对的两个分量接反、输出按宽度寻址而不是按行跨度。
    //
    // 漏掉的一处是"不 clamp 到 limited range"，而它**可证等价**：查表先把输入夹在
    // [0,1] 内，于是亮度 `16 + 219·l ∈ [16,235]` 恰好落在上下界上；色度里
    // `(b−l)/1.8556` 的极值由 `l ≥ 0.0722·b` 约束住，纯蓝给 0.5/像素、四像素求和
    // 2.0、`128 + 56×2 = 240` 也恰好是上界。所以限幅在算术上永远不会真的削掉
    // 什么——上面那块饱和原色钉住的是**边界值算对了**。保留限幅仍然是对的：它与
    // 旧实现逐字相同，而哪天查表那一步变了，它立刻就是载重的。
    if (failures == 0) {
        std::printf("  与旧实现的 oracle 逐字节相同，码值都在 limited range 内\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
