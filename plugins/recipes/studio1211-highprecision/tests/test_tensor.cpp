// HighPrecision 张量打包/解包的契约。
//
// 这是**契约测试**，不是逐位对照——对照在 `tests/` 下与旧实现比（migration 标签）。
// 这里钉的是三条会改变结果而不会报错的细节：
//
//   1. 缩放系数先窄成 float 再参与运算；
//   2. 像素数 ≥ 8 走 fma，更小走分开的乘加；
//   3. 解包是截断 + uint32 饱和 + 取低字节，**不是** clamp 到 [0,255]。
//
// 第三条最容易被"顺手改对"：写成 clamp 看起来更合理，但过曝的像素会不同。

#include <cmath>
#include <bit>
#include <limits>
#include <random>
#include <cstdio>
#include <string>
#include <vector>

#include "pano/recipes/highprecision/tensor.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::highprecision;
using pano::platforms::host::ImageBuffer;
using pano::platforms::host::ImageSpan;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

ImageDescriptor bgra8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

Result<ImageBuffer> makeImage(std::uint32_t width, std::uint32_t height) {
    auto image = ImageBuffer::allocate(bgra8(width, height));
    if (!image) return image;
    for (std::uint32_t y = 0; y < height; ++y) {
        std::uint8_t* row = image.value().row(y);
        for (std::uint32_t x = 0; x < width; ++x) {
            // 逐像素不同，四个通道也各不相同——通道取错、行取错都要显出来。
            row[x * 4U + 0U] = static_cast<std::uint8_t>(x * 7U + y);
            row[x * 4U + 1U] = static_cast<std::uint8_t>(x * 3U + y * 5U + 40U);
            row[x * 4U + 2U] = static_cast<std::uint8_t>(255U - x * 2U - y);
            row[x * 4U + 3U] = static_cast<std::uint8_t>(128U + x);
        }
    }
    return image;
}

}  // namespace

int main() {
    std::printf("HighPrecision 张量的契约\n");

    // Vector unpack against the scalar numeric contract, including NaN/Inf,
    // saturation, low-byte wrapping, and widths that cross SIMD row boundaries.
    {
        std::mt19937 random(1211);
        constexpr std::size_t width = 13, height = 128, plane = width * height;
        std::vector<float> tensor(plane * 3);
        for (auto& value : tensor) value = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
        const float boundaries[] = {-1.0F, 0.0F, 1.0F, 3.0F, -0.0F,
            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(), 4294967296.0F / 127.5F};
        for (std::size_t i = 0; i < std::size(boundaries); ++i) tensor[i] = boundaries[i];
        for (auto order : {ChannelOrder::bgra, ChannelOrder::rgba}) {
            auto image = unpackTensor(tensor, width, height, order);
            check(image.hasValue(), "vector unpack adversarial tensor");
            if (!image) continue;
            for (std::size_t index = 0; index < plane; ++index) {
                for (std::size_t c = 0; c < 3; ++c) {
                    volatile float product = tensor[c * plane + index] * 127.5F;
                    const float value = product + 127.5F;
                    const auto integer = !(value > 0.0F) ? 0U : value >= 4294967296.0F
                        ? std::numeric_limits<std::uint32_t>::max() : static_cast<std::uint32_t>(value);
                    check(image.value().pixels[index * 4 + platforms::host::channelIndex(order, c)] ==
                          static_cast<std::uint8_t>(integer), "SIMD unpack matches scalar rounding and saturation");
                }
                check(image.value().pixels[index * 4 + 3] == 255, "SIMD unpack alpha");
            }
        }
    }

    // ---- 打包：形状、通道顺序、归一化区间 ----
    {
        auto image = makeImage(8, 2);
        check(image.hasValue(), "夹具");
        if (!image) return 1;
        auto tensor = packTensor(image.value().span());
        check(tensor.hasValue(), "打包成功");
        if (tensor) {
            const std::size_t plane = 8U * 2U;
            check(tensor.value().size() == plane * 3U, "形状是 [1,3,H,W]");
            // BGRA 的逻辑通道 0 是 R，在内存里是第 2 个分量。取错会让红蓝互换
            // 而不报错。
            const std::uint8_t red = image.value().span().row(0)[2];
            const float expected =
                std::fma(static_cast<float>(red),
                         static_cast<float>(2.0 / 255.0), -1.0F);
            check(tensor.value()[0] == expected,
                  "第 0 个平面是 R（BGRA 的第 2 个分量）");
            // **255 映射到略大于 1，不是正好 1。**
            //
            // 这不是瑕疵，是细节 1 的直接后果：`2/255` 窄成 float 之后向上舍入，
            // 于是 `fma(255, scale, -1)` 略大于 1。若把系数留在 double 里算，
            // `255 * (2.0/255.0) - 1.0` 正好是 1.0——两者差得出来。
            //
            // 所以这条断言就是细节 1 的判据：它一旦成立，说明窄化真的发生了。
            const float top =
                std::fma(255.0F, static_cast<float>(2.0 / 255.0), -1.0F);
            check(top > 1.0F,
                  "255 映射到略大于 1（系数窄成 float 的直接后果）");
            check(static_cast<float>(255.0 * (2.0 / 255.0) - 1.0) == 1.0F,
                  "留在 double 里算的话正好是 1——两条路差得出来");

            bool withinTop = true;
            for (float value : tensor.value()) {
                if (value < -1.0F || value > top) { withinTop = false; break; }
            }
            check(withinTop, "RGB 落在 [-1, 该上界] 内");
        }

        // alpha 掩码：三个平面都是 alpha，归一到 [0,1]。
        auto mask = packTensor(image.value().span(), /*alphaMask=*/true);
        check(mask.hasValue(), "打包 alpha 掩码成功");
        if (mask) {
            const std::size_t plane = 8U * 2U;
            const std::uint8_t alpha = image.value().span().row(0)[3];
            const float expected =
                static_cast<float>(alpha) * static_cast<float>(1.0 / 255.0);
            check(mask.value()[0] == expected, "alpha 平面归一到 [0,1]");
            check(mask.value()[0] == mask.value()[plane] &&
                      mask.value()[plane] == mask.value()[2U * plane],
                  "三个平面是同一份 alpha");
        }
    }

    // ---- ≥8 与 <8 走的是两条路 ----
    {
        // 原生的 out-of-place SIMD 循环会把最后八个值重算一遍，所以没有标量
        // 余数分支；不满 8 个像素时走的是分开的乘加，与 fma 差一个 ulp。
        auto small = makeImage(2, 2);   // 4 个像素 < 8
        auto large = makeImage(4, 2);   // 8 个像素 >= 8
        check(small.hasValue() && large.hasValue(), "两个尺寸的夹具");
        if (small && large) {
            auto a = packTensor(small.value().span());
            auto b = packTensor(large.value().span());
            check(a.hasValue() && b.hasValue(), "两条路都打包成功");
            if (a && b) {
                // 同一个像素值在两条路上算出来的结果必须都正确——这里不比
                // 两者相等（尺寸不同），而是各自对着自己该走的公式。
                const std::uint8_t red = small.value().span().row(0)[2];
                volatile float scaled =
                    static_cast<float>(red) * static_cast<float>(2.0 / 255.0);
                const float expectedSmall = scaled - 1.0F;
                check(a.value()[0] == expectedSmall,
                      "不满 8 个像素时走分开的乘加");
                const std::uint8_t redLarge = large.value().span().row(0)[2];
                const float expectedLarge =
                    std::fma(static_cast<float>(redLarge),
                             static_cast<float>(2.0 / 255.0), -1.0F);
                check(b.value()[0] == expectedLarge,
                      "满 8 个像素时走 fma");
            }
        }
    }

    // ---- 解包：截断 + uint32 饱和 + 取低字节，不是 clamp ----
    {
        const std::size_t plane = 8U;
        std::vector<float> tensor(plane * 3U, 0.0F);
        // 1.0 → 127.5*1 + 127.5 = 255 → 255
        tensor[0] = 1.0F;
        // 超出 [-1,1] 的值：127.5*2+127.5 = 382.5 → 截断 382 → 低字节 126。
        // **写成 clamp 的话这里会是 255**，而过曝的像素在真实数据里是有的。
        tensor[1] = 2.0F;
        // 负得足够多：127.5*(-2)+127.5 = -127.5 → 不大于 0 → 0
        tensor[2] = -2.0F;
        auto image = unpackTensor(tensor, 8, 1);
        check(image.hasValue(), "解包成功");
        if (image) {
            const std::uint8_t* row = image.value().span().row(0);
            // BGRA：逻辑通道 0（R）在第 2 个分量。
            check(row[0 * 4U + 2U] == 255U, "1.0 解成 255");
            check(row[1 * 4U + 2U] == 126U,
                  "2.0 解成 126（截断后取低字节，不是 clamp 成 255）");
            check(row[2 * 4U + 2U] == 0U, "-2.0 解成 0");
            check(row[3U] == 255U, "alpha 一律不透明");
        }
    }

    // ---- 拒绝：形状、像素数、格式 ----
    {
        std::vector<float> tensor(8U * 3U, 0.0F);
        // **张量长度要正好匹配那个非 8 倍数的平面。**
        //
        // 拿一个长度对不上的张量去验是验不出来的：形状检查会先拦住它，
        // 于是"像素数必须是 8 的倍数"那条怎么改都测不出来。
        std::vector<float> threePixels(3U * 3U, 0.0F);
        check(!unpackTensor(threePixels, 3, 1),
              "像素数不是 8 的倍数被拒绝（原生的核没有余数处理）");
        check(!unpackTensor(tensor, 0, 1), "零尺寸被拒绝");
        std::vector<float> wrong(8U * 2U, 0.0F);
        check(!unpackTensor(wrong, 8, 1), "张量形状不符被拒绝");
        check(!unpackTensor(tensor, 8, 1, ChannelOrder::rgb),
              "三通道输出被拒绝");

        auto image = makeImage(8, 1);
        if (image) {
            ImageSpan span = image.value().span();
            span.descriptor.channels = ChannelOrder::rgb;
            check(!packTensor(span), "三通道输入被拒绝");
        }
    }

    // ---- 往返：解包再打包应当回到同一组值 ----
    {
        auto image = makeImage(8, 2);
        if (image) {
            auto tensor = packTensor(image.value().span());
            if (tensor) {
                auto back = unpackTensor(tensor.value(), 8, 2);
                check(back.hasValue(), "解包回图像");
                if (back) {
                    // **不是逐字节相同**：打包是 /255*2-1，解包是 *127.5+127.5，
                    // 两者合起来有一次截断。这里只钉"色彩通道回到原值附近且
                    // 不串位"——真正的逐位对照在 migration 那一层。
                    bool close = true;
                    for (std::uint32_t y = 0; y < 2U && close; ++y) {
                        const std::uint8_t* before = image.value().span().row(y);
                        const std::uint8_t* after = back.value().span().row(y);
                        for (std::uint32_t x = 0; x < 8U && close; ++x) {
                            for (std::size_t c = 0; c < 3U; ++c) {
                                const int delta =
                                    static_cast<int>(before[x * 4U + c]) -
                                    static_cast<int>(after[x * 4U + c]);
                                if (delta < -1 || delta > 1) close = false;
                            }
                        }
                    }
                    check(close, "往返之后色彩通道回到原值 ±1 之内");
                }
            }
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
