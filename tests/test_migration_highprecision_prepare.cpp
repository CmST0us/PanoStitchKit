// HighPrecision 预处理的**逐位对照**。
//
// 三处会分叉的细节各有一组输入：
//
//   * REFLECT_101 的边界——**必须看边缘那几列**，中间的像素碰不到反射；
//   * INTER_AREA 的两条路——整数缩放比走整数累加、非整数走权重表；
//   * banker's rounding——半数边界上的值。
//
// 逐位对照不解释为什么，解释写在配方的头文件里。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/recipes/highprecision/prepare.hpp"
#include "panostitchkit/high_precision_prepare.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

namespace recipe = pano::recipes::highprecision;
namespace host = pano::platforms::host;

pano::ImageDescriptor descriptorOf(std::uint32_t width, std::uint32_t height) {
    pano::ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = pano::Rect{0, 0, width, height};
    return descriptor;
}

// **边缘要有强梯度。** REFLECT_101 差一个像素的反射只在边界附近体现；
// 整幅平滑的图上它完全看不出来。
std::vector<std::uint8_t> makePixels(std::uint32_t width,
                                     std::uint32_t height) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height *
                                     4U);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t at =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            const bool edge = x < 3U || y < 3U || x + 3U >= width ||
                              y + 3U >= height;
            pixels[at + 0U] = edge ? static_cast<std::uint8_t>(250U - x * 13U)
                                   : static_cast<std::uint8_t>((x * 7U + y * 3U) % 256U);
            pixels[at + 1U] = edge ? 7U
                                   : static_cast<std::uint8_t>((x * 11U + y) % 256U);
            pixels[at + 2U] = static_cast<std::uint8_t>((x + y * 29U) % 256U);
            pixels[at + 3U] = static_cast<std::uint8_t>(255U - (x * 5U) % 256U);
        }
    }
    return pixels;
}

bool sameBytes(const host::ImageBuffer& fresh,
               const panostitchkit::Image& legacy) {
    if (fresh.descriptor.width != legacy.width ||
        fresh.descriptor.height != legacy.height) {
        return false;
    }
    for (std::uint32_t y = 0; y < fresh.descriptor.height; ++y) {
        if (std::memcmp(fresh.span().row(y),
                        legacy.pixels.data() +
                            static_cast<std::size_t>(y) * legacy.row_stride,
                        static_cast<std::size_t>(fresh.descriptor.width) * 4U) !=
            0) {
            return false;
        }
    }
    return true;
}

void comparePyramid(std::uint32_t width, std::uint32_t height,
                    const char* what) {
    const std::vector<std::uint8_t> pixels = makePixels(width, height);
    const std::size_t rowStride = static_cast<std::size_t>(width) * 4U;
    host::ImageSpan span{pixels.data(), rowStride, descriptorOf(width, height)};
    auto fresh = recipe::downsamplePyramid(span);
    panostitchkit::ConstImageView view{pixels.data(), width, height, rowStride,
                                       panostitchkit::PixelFormat::bgra8};
    auto legacy = panostitchkit::downsampleDjiHighPrecisionPyramid(view);
    if (!fresh || !legacy) {
        check(false, std::string{what} + "：两侧都要成功");
        return;
    }
    check(sameBytes(fresh.value(), legacy.value()),
          std::string{what} + "：逐字节相同");
}

void compareArea(std::uint32_t width, std::uint32_t height,
                 std::size_t targetWidth, std::size_t targetHeight,
                 const char* what) {
    const std::vector<std::uint8_t> pixels = makePixels(width, height);
    const std::size_t rowStride = static_cast<std::size_t>(width) * 4U;
    host::ImageSpan span{pixels.data(), rowStride, descriptorOf(width, height)};
    auto fresh = recipe::resizeArea(span, targetWidth, targetHeight);
    panostitchkit::ConstImageView view{pixels.data(), width, height, rowStride,
                                       panostitchkit::PixelFormat::bgra8};
    auto legacy = panostitchkit::resizeDjiHighPrecisionArea(view, targetWidth,
                                                            targetHeight);
    if (!fresh || !legacy) {
        check(false, std::string{what} + "：两侧都要成功");
        return;
    }
    check(sameBytes(fresh.value(), legacy.value()),
          std::string{what} + "：逐字节相同");
}

}  // namespace

int main() {
    std::printf("HighPrecision 预处理的迁移对照\n");

    // 金字塔：奇偶尺寸都要——floor(W/2) 在奇数宽上会丢掉最后一列。
    comparePyramid(16, 8, "金字塔 16x8");
    comparePyramid(17, 9, "金字塔 17x9（奇数尺寸）");
    comparePyramid(64, 12, "金字塔 64x12");

    // INTER_AREA 的两条路。
    compareArea(16, 8, 8, 4, "INTER_AREA 2x2（整数比，走定点）");
    compareArea(24, 12, 8, 4, "INTER_AREA 3x3（整数比，走整数累加）");
    compareArea(17, 9, 8, 4, "INTER_AREA 非整数比（走权重表）");
    compareArea(100, 40, 33, 13, "INTER_AREA 非整数比（质数目标）");
    // 这几组的 `first - begin` 落在 (0, 1e-3] 里——正是权重表那条阈值
    // 唯一能区分的情形（脚本在 26x10、30x26、33x27 等处扫到）。
    compareArea(26, 30, 10, 26, "INTER_AREA 26->10（阈值边界）");
    compareArea(33, 22, 27, 18, "INTER_AREA 33->27（阈值边界）");

    // 完整的单眼 PreProcess。
    {
        constexpr std::uint32_t kWidth = 1536;
        constexpr std::uint32_t kHeight = 192;
        const std::vector<std::uint8_t> pixels = makePixels(kWidth, kHeight);
        const std::size_t rowStride = static_cast<std::size_t>(kWidth) * 4U;
        host::ImageSpan span{pixels.data(), rowStride,
                             descriptorOf(kWidth, kHeight)};
        auto fresh = recipe::prepareImage(span);
        panostitchkit::ConstImageView view{pixels.data(), kWidth, kHeight,
                                           rowStride,
                                           panostitchkit::PixelFormat::bgra8};
        auto legacy = panostitchkit::prepareDjiHighPrecisionImage(view);
        if (!fresh || !legacy) {
            check(false, "完整 PreProcess：两侧都要成功");
        } else {
            check(sameBytes(fresh.value().image, legacy.value().image),
                  "完整 PreProcess：缩放后的图逐字节相同");
            check(fresh.value().color.size() == legacy.value().color.size() &&
                      std::memcmp(fresh.value().color.data(),
                                  legacy.value().color.data(),
                                  fresh.value().color.size() * sizeof(float)) == 0,
                  "完整 PreProcess：color 张量逐位相同");
            check(fresh.value().mask.size() == legacy.value().mask.size() &&
                      std::memcmp(fresh.value().mask.data(),
                                  legacy.value().mask.data(),
                                  fresh.value().mask.size() * sizeof(float)) == 0,
                  "完整 PreProcess：mask 张量逐位相同");
            // 非空性守卫：张量不能是常数，否则"相同"可以由"两边都是零"满足。
            bool varied = false;
            for (std::size_t i = 1; i < fresh.value().color.size(); ++i) {
                if (fresh.value().color[i] != fresh.value().color[0]) {
                    varied = true;
                    break;
                }
            }
            check(varied, "完整 PreProcess：张量不是常数（对照非空转）");
        }
        // 撑不起两级下采样的输入要被拒绝，两侧一致。
        const std::vector<std::uint8_t> small = makePixels(800, 100);
        host::ImageSpan smallSpan{small.data(), 800U * 4U,
                                  descriptorOf(800, 100)};
        panostitchkit::ConstImageView smallView{
            small.data(), 800, 100, 800U * 4U, panostitchkit::PixelFormat::bgra8};
        auto refused = recipe::prepareImage(smallSpan);
        check(!refused && !panostitchkit::prepareDjiHighPrecisionImage(smallView),
              "太小的输入两侧都拒绝");
        if (!refused) {
            // **理由要说清是"撑不起两级下采样"。**
            //
            // 去掉那条前置判断的话它照样失败——第二级会因为"只做缩小"而拒。
            // 但那个理由是误导：调用方会以为是目标尺寸的问题，而真正的原因是
            // 输入根本撑不起产品的两级链。只断言"失败了"区分不出这两者。
            check(refused.error().code() == pano::ErrorCode::unsupported,
                  "理由是撑不起两级下采样，不是目标尺寸不对");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
