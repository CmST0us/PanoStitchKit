// HighPrecision 张量打包/解包的**逐位对照**。
//
// 契约测试在配方那边；这里只问一件事：新实现与旧实现在同一批输入上给出的
// 字节是不是完全相同。这一层不解释为什么，解释写在配方的头文件里。
//
// 输入覆盖三条会分叉的路：
//
//   * 像素数 ≥ 8（走 fma）与 < 8（走分开的乘加）；
//   * BGRA 与 RGBA 两种通道顺序；
//   * 解包时**越界**的张量值——那一条是截断+饱和与 clamp 的分水岭。

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/recipes/highprecision/tensor.hpp"
#include "panostitchkit/high_precision_tensor.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

namespace recipe = pano::recipes::highprecision;
namespace host = pano::platforms::host;

pano::ImageDescriptor descriptorOf(std::uint32_t width, std::uint32_t height,
                                   pano::ChannelOrder order) {
    pano::ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = order;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = pano::Rect{0, 0, width, height};
    return descriptor;
}

// 同一份像素，两种视图：新实现要 ImageSpan，旧实现要 ConstImageView。
std::vector<std::uint8_t> makePixels(std::uint32_t width,
                                     std::uint32_t height) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height *
                                     4U);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t at =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            // 四个通道各不相同，且覆盖 0 与 255 两端。
            pixels[at + 0U] = static_cast<std::uint8_t>((x * 37U + y * 11U) % 256U);
            pixels[at + 1U] = static_cast<std::uint8_t>((x * 5U + y * 91U) % 256U);
            pixels[at + 2U] = static_cast<std::uint8_t>(255U - (x * 3U + y) % 256U);
            pixels[at + 3U] = static_cast<std::uint8_t>((x + y * 17U) % 256U);
        }
    }
    return pixels;
}

void comparePack(std::uint32_t width, std::uint32_t height,
                 pano::ChannelOrder order, bool alphaMask,
                 const char* what) {
    const std::vector<std::uint8_t> pixels = makePixels(width, height);
    const std::size_t rowStride = static_cast<std::size_t>(width) * 4U;

    host::ImageSpan span{pixels.data(), rowStride,
                         descriptorOf(width, height, order)};
    auto fresh = recipe::packTensor(span, alphaMask);

    panostitchkit::ConstImageView legacyView{
        pixels.data(), width, height, rowStride,
        order == pano::ChannelOrder::bgra ? panostitchkit::PixelFormat::bgra8
                                          : panostitchkit::PixelFormat::rgba8};
    auto legacy = panostitchkit::packDjiHighPrecisionTensor(legacyView, alphaMask);

    if (!fresh || !legacy) {
        check(false, std::string{what} + "：两侧都要成功");
        return;
    }
    if (fresh.value().size() != legacy.value().size()) {
        check(false, std::string{what} + "：长度不同");
        return;
    }
    std::size_t differing = 0;
    for (std::size_t i = 0; i < fresh.value().size(); ++i) {
        // **按位比，不按数值比。** 两个 NaN 数值上不等，而这里要的是"完全
        // 相同的浮点"——按 != 比会让 NaN 看起来永远不同。
        if (std::memcmp(&fresh.value()[i], &legacy.value()[i],
                        sizeof(float)) != 0) {
            ++differing;
        }
    }
    check(differing == 0, std::string{what} + "：逐位相同");
    // 非空性守卫：输出不能全是同一个值，否则"相同"可以由"两边都是常数"满足。
    bool varied = false;
    for (std::size_t i = 1; i < fresh.value().size(); ++i) {
        if (fresh.value()[i] != fresh.value()[0]) { varied = true; break; }
    }
    check(varied, std::string{what} + "：输出不是常数（对照非空转）");
}

void compareUnpack(const std::vector<float>& tensor, std::size_t width,
                   std::size_t height, pano::ChannelOrder order,
                   const char* what) {
    auto fresh = recipe::unpackTensor(tensor, width, height, order);
    auto legacy = panostitchkit::unpackDjiHighPrecisionTensor(
        tensor, width, height,
        order == pano::ChannelOrder::bgra ? panostitchkit::PixelFormat::bgra8
                                          : panostitchkit::PixelFormat::rgba8);
    if (!fresh || !legacy) {
        check(false, std::string{what} + "：两侧都要成功");
        return;
    }
    const std::size_t bytes = width * height * 4U;
    bool same = legacy.value().pixels.size() >= bytes;
    if (same) {
        for (std::uint32_t y = 0; y < height && same; ++y) {
            same = std::memcmp(fresh.value().span().row(y),
                               legacy.value().pixels.data() +
                                   static_cast<std::size_t>(y) * width * 4U,
                               width * 4U) == 0;
        }
    }
    check(same, std::string{what} + "：逐字节相同");
}

}  // namespace

int main() {
    std::printf("HighPrecision 张量的迁移对照\n");

    // 打包：两种尺寸（跨过 8 像素的分界）× 两种通道顺序 × 两种模式。
    comparePack(4, 2, pano::ChannelOrder::bgra, false, "BGRA 8 像素 RGB");
    comparePack(4, 2, pano::ChannelOrder::rgba, false, "RGBA 8 像素 RGB");
    comparePack(2, 2, pano::ChannelOrder::bgra, false, "BGRA 4 像素 RGB（走乘加）");
    comparePack(16, 3, pano::ChannelOrder::bgra, false, "BGRA 48 像素 RGB");
    comparePack(4, 2, pano::ChannelOrder::bgra, true, "BGRA alpha 掩码");
    comparePack(2, 2, pano::ChannelOrder::rgba, true, "RGBA 4 像素 alpha 掩码");

    // 解包：覆盖越界值——那是截断+饱和与 clamp 的分水岭。
    {
        const std::size_t plane = 16U;
        std::vector<float> tensor(plane * 3U);
        for (std::size_t i = 0; i < tensor.size(); ++i) {
            // 从 -3 扫到 +3：两端都远超 [-1,1]，中间覆盖正常区间。
            tensor[i] = -3.0F + 6.0F * static_cast<float>(i) /
                                    static_cast<float>(tensor.size() - 1U);
        }
        compareUnpack(tensor, 16, 1, pano::ChannelOrder::bgra,
                      "含越界值的张量（BGRA）");
        compareUnpack(tensor, 16, 1, pano::ChannelOrder::rgba,
                      "含越界值的张量（RGBA）");
        compareUnpack(tensor, 4, 4, pano::ChannelOrder::bgra, "4x4");
    }

    if (failures != 0) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
