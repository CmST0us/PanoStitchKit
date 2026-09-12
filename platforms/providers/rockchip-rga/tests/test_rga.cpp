// RGA provider 的契约测试。
//
// 分两半。**与设备无关**的那一半（描述校验、同一块分配、AFBC 拒绝）在任何机器
// 上都跑——两份实现必须给出同一个答案，否则"在 Mac 上能过、到板子上才炸"。
//
// 有 RGA 的机器上再跑真实转换。能钉住的有三条，每一条填错了 RGA 都**不会报错**：
//
//   · RGBA8 的跨度按像素传（strideBytes / 4）。按字节传会把行宽认成四倍。
//   · YUV 的跨度按字节传，不做 10 bit 的像素换算。
//   · YUV↔RGB 必须显式指定 BT.709 limited **并且写在目的通道上**，否则 RGA 按
//     BT.601 转。写在源通道上会被静默忽略——那就是 D-6，2026-09-12 已改正。

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/interop/dmabuf/heap.hpp"
#include "pano/platforms/rockchip/rga.hpp"

namespace {

using namespace pano::platforms::rockchip;
namespace dmabuf = pano::interop::dmabuf;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what);
    if (!ok) ++failures;
}

// 尺寸取 250×130，不是几十像素的玩具图：RGA 的调度器按尺寸挑核，小图会挑不到
// 支持 BT.709 的那个核，于是测出来的是调度器的拒绝路径而不是这一层的。
//
// 250 而不是 256：RGBA8 的跨度会对齐到 1024 字节 = 256 像素，与可见宽度 250
// 不同，所以"跨度按像素还是按字节"是可区分的。130 让存储高度成为 144。
constexpr std::uint32_t kWidth = 250;
constexpr std::uint32_t kHeight = 130;

struct Rgb {
    double r = 0, g = 0, b = 0;
};

double clamp255(double x) { return x < 0.0 ? 0.0 : (x > 255.0 ? 255.0 : x); }

Rgb yuvToRgb(double y, double u, double v, bool bt709) {
    const double luma = (y - 16.0) / 219.0;
    const double cb = (u - 128.0) / 224.0;
    const double cr = (v - 128.0) / 224.0;
    const double kr = bt709 ? 1.5748 : 1.402;
    const double kb = bt709 ? 1.8556 : 1.772;
    const double gb = bt709 ? 0.1873 : 0.344136;
    const double gr = bt709 ? 0.4681 : 0.714136;
    return {clamp255((luma + kr * cr) * 255.0),
            clamp255((luma - gb * cb - gr * cr) * 255.0),
            clamp255((luma + kb * cb) * 255.0)};
}

// 正向：RGB → limited range YUV。返回 (Y, U, V)。
Rgb rgbToYuv(double r, double g, double b, bool bt709) {
    const double wr = bt709 ? 0.2126 : 0.299;
    const double wb = bt709 ? 0.0722 : 0.114;
    const double wg = 1.0 - wr - wb;
    const double luma = (wr * r + wg * g + wb * b) / 255.0;
    const double cb = (b / 255.0 - luma) / (2.0 * (1.0 - wb));
    const double cr = (r / 255.0 - luma) / (2.0 * (1.0 - wr));
    return {clamp255(16.0 + 219.0 * luma), clamp255(128.0 + 224.0 * cb),
            clamp255(128.0 + 224.0 * cr)};
}

double distance(const Rgb& a, const Rgb& b) {
    return std::sqrt((a.r - b.r) * (a.r - b.r) + (a.g - b.g) * (a.g - b.g) +
                     (a.b - b.b) * (a.b - b.b));
}

std::uint8_t pattern(std::uint32_t x, std::uint32_t y, std::uint32_t channel) {
    return static_cast<std::uint8_t>((x * 11U + y * 29U + channel * 61U + 3U) & 0xFFU);
}

// —— 与设备无关的那一半 ——
void testDeviceIndependentRejections() {
    std::printf("与设备无关的拒绝路径\n");
    dmabuf::Image invalid;  // fd 为 -1、没有 lease
    check(!convertDmaBuf(invalid, invalid), "非法描述被拒绝");

    if (!dmabuf::heapAvailable(dmabuf::HeapKind::systemUncached)) {
        std::printf("    这台机器没有 dma_heap，其余拒绝路径需要真实 fd\n");
        return;
    }
    auto rgba = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::rgba8);
    auto afbc = dmabuf::allocateFromHeap(kWidth, kHeight,
                                         dmabuf::PixelFormat::afbcYuv420_10bit);
    if (!rgba || !afbc) {
        check(false, "分配拒绝路径所需的缓冲");
        return;
    }
    check(!convertDmaBuf(rgba.value(), rgba.value()),
          "源与目的是同一块分配时被拒绝");
    check(!convertDmaBuf(afbc.value(), rgba.value()), "AFBC 作源被拒绝");
    check(!convertDmaBuf(rgba.value(), afbc.value()), "AFBC 作目的被拒绝");
}

// —— 真实转换 ——
void testRealConversions() {
    // NV12 → RGBA8。亮度 128、色度 (64, 192)，与 GLES 侧那个用例同一组数值，
    // 于是两条独立通路（RGA 与 Mali）被拿同一把尺子量。
    constexpr std::uint8_t kLuma = 128;
    constexpr std::uint8_t kChromaU = 64;
    constexpr std::uint8_t kChromaV = 192;

    std::printf("NV12 → RGBA8\n");
    auto yuv = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::nv12);
    auto rgb = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::rgba8);
    if (!yuv || !rgb) {
        check(false, "分配 NV12 与 RGBA8");
        return;
    }
    {
        auto mapping = dmabuf::HeapMapping::map(yuv.value());
        if (!mapping) {
            check(false, "映射 NV12");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        std::uint8_t* base = mapping.value().data();
        std::memset(base, kLuma,
                    std::size_t(yuv.value().strideBytes) * yuv.value().storageHeight);
        std::uint8_t* chroma =
            base + std::size_t(yuv.value().strideBytes) * yuv.value().storageHeight;
        const std::size_t chromaBytes =
            std::size_t(yuv.value().strideBytes) * (yuv.value().storageHeight / 2U);
        for (std::size_t at = 0; at + 1U < chromaBytes; at += 2U) {
            chroma[at] = kChromaU;
            chroma[at + 1U] = kChromaV;
        }
        (void)mapping.value().endCpuAccess();
    }
    // 目的先填标记值：转换没写到该写的地方时，读回来的就是它。
    {
        auto mapping = dmabuf::HeapMapping::map(rgb.value());
        if (mapping) {
            (void)mapping.value().beginCpuAccess();
            std::memset(mapping.value().data(), 0x5A, rgb.value().sizeBytes);
            (void)mapping.value().endCpuAccess();
        }
    }

    if (pano::Status converted = convertDmaBuf(yuv.value(), rgb.value()); !converted) {
        check(false, "NV12 → RGBA8 转换成功");
        std::printf("      %s\n", std::move(converted).error().message().c_str());
        return;
    }
    check(true, "NV12 → RGBA8 转换成功");

    Rgb sampled;
    std::size_t counted = 0;
    {
        auto mapping = dmabuf::HeapMapping::map(rgb.value());
        if (!mapping) {
            check(false, "映射转换结果");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        for (std::uint32_t y = 2; y + 2 < kHeight; ++y) {
            const std::uint8_t* row =
                mapping.value().data() + std::size_t(y) * rgb.value().strideBytes;
            for (std::uint32_t x = 2; x + 2 < kWidth; ++x) {
                sampled.r += row[x * 4U];
                sampled.g += row[x * 4U + 1U];
                sampled.b += row[x * 4U + 2U];
                ++counted;
            }
        }
        (void)mapping.value().endCpuAccess();
    }
    sampled.r /= double(counted);
    sampled.g /= double(counted);
    sampled.b /= double(counted);

    const Rgb expect709 = yuvToRgb(kLuma, kChromaU, kChromaV, true);
    const Rgb expect601 = yuvToRgb(kLuma, kChromaU, kChromaV, false);
    std::printf("    得到 (%.1f, %.1f, %.1f)；BT.709=(%.0f, %.0f, %.0f) "
                "BT.601=(%.0f, %.0f, %.0f)\n",
                sampled.r, sampled.g, sampled.b, expect709.r, expect709.g,
                expect709.b, expect601.r, expect601.g, expect601.b);
    check(distance(expect709, expect601) > 10.0,
          "两组系数在这组数值上可区分");
    // 这两条断言的是 **BT.709**——2026-09-12 起（D-6 已改正）。
    //
    // RGA 的色彩空间字段属于**目的**通道，而 legacy 把 YUV→RGB 的值写在了源通道
    // 上，于是它被静默忽略、转换按 RGA 的默认 BT.601 进行。此前这两条钉的正是
    // 那个缺陷（"钉住实际发生的事，而不是注释希望发生的事"），并且明说"有人把写法
    // 修好的那一刻这两条会立刻失败"——**它确实失败了**，那就是这次改正落地的标志。
    //
    // 现在它们钉的是改正后的行为。方向翻转之后作用不变：哪天有人把字段又写回源
    // 通道，这两条立刻红。
    check(distance(sampled, expect709) < distance(sampled, expect601),
          "YUV→RGB 按 BT.709 转（色彩空间值写在目的通道上）");
    check(distance(sampled, expect709) < 4.0, "结果落在 BT.709 limited 上");

    // —— RGBA8 → RGBA8 同尺寸：纯拷贝，可以逐字节比 ——
    std::printf("RGBA8 → RGBA8 同尺寸\n");
    auto source = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::rgba8);
    auto copy = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::rgba8);
    if (!source || !copy) {
        check(false, "分配两块 RGBA8");
        return;
    }
    {
        auto mapping = dmabuf::HeapMapping::map(source.value());
        if (!mapping) {
            check(false, "映射 RGBA8 源");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        std::memset(mapping.value().data(), 0xA5, source.value().sizeBytes);
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            std::uint8_t* row = mapping.value().data() +
                                std::size_t(y) * source.value().strideBytes;
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                for (std::uint32_t c = 0; c < 4U; ++c) row[x * 4U + c] = pattern(x, y, c);
            }
        }
        (void)mapping.value().endCpuAccess();
    }
    if (pano::Status converted = convertDmaBuf(source.value(), copy.value()); !converted) {
        check(false, "RGBA8 → RGBA8 转换成功");
        std::printf("      %s\n", std::move(converted).error().message().c_str());
        return;
    }
    std::size_t same = 0;
    const std::size_t total = std::size_t(kWidth) * kHeight * 4U;
    {
        auto mapping = dmabuf::HeapMapping::map(copy.value());
        if (!mapping) {
            check(false, "映射 RGBA8 目的");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            const std::uint8_t* row =
                mapping.value().data() + std::size_t(y) * copy.value().strideBytes;
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                for (std::uint32_t c = 0; c < 4U; ++c) {
                    if (row[x * 4U + c] == pattern(x, y, c)) ++same;
                }
            }
        }
        (void)mapping.value().endCpuAccess();
    }
    if (same != total) std::printf("    逐字节吻合 %zu/%zu\n", same, total);
    check(same == total, "同尺寸 RGBA8 转换是逐字节的拷贝");
    check(pattern(0, 0, 0) != pattern(1, 0, 0) && pattern(0, 0, 0) != pattern(0, 1, 0),
          "图案沿 x 与 y 都在变化");

    // —— RGBA8 → NV12：反方向的色彩空间 ——
    std::printf("RGBA8 → NV12\n");
    auto flat = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::rgba8);
    auto encoded = dmabuf::allocateFromHeap(kWidth, kHeight, dmabuf::PixelFormat::nv12);
    if (!flat || !encoded) {
        check(false, "分配正向转换的两块缓冲");
        return;
    }
    const Rgb solid = yuvToRgb(kLuma, kChromaU, kChromaV, true);
    {
        auto mapping = dmabuf::HeapMapping::map(flat.value());
        if (!mapping) {
            check(false, "映射正向转换的源");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            std::uint8_t* row =
                mapping.value().data() + std::size_t(y) * flat.value().strideBytes;
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                row[x * 4U] = static_cast<std::uint8_t>(solid.r + 0.5);
                row[x * 4U + 1U] = static_cast<std::uint8_t>(solid.g + 0.5);
                row[x * 4U + 2U] = static_cast<std::uint8_t>(solid.b + 0.5);
                row[x * 4U + 3U] = 255;
            }
        }
        (void)mapping.value().endCpuAccess();
    }
    if (pano::Status converted = convertDmaBuf(flat.value(), encoded.value()); !converted) {
        check(false, "RGBA8 → NV12 转换成功");
        std::printf("      %s\n", std::move(converted).error().message().c_str());
        return;
    }
    double luma = 0;
    std::size_t lumaCount = 0;
    {
        auto mapping = dmabuf::HeapMapping::map(encoded.value());
        if (!mapping) {
            check(false, "映射 NV12 结果");
            return;
        }
        (void)mapping.value().beginCpuAccess();
        for (std::uint32_t y = 2; y + 2 < kHeight; ++y) {
            const std::uint8_t* row =
                mapping.value().data() + std::size_t(y) * encoded.value().strideBytes;
            for (std::uint32_t x = 2; x + 2 < kWidth; ++x) {
                luma += row[x];
                ++lumaCount;
            }
        }
        (void)mapping.value().endCpuAccess();
    }
    luma /= double(lumaCount);
    const Rgb forward709 = rgbToYuv(solid.r, solid.g, solid.b, true);
    const Rgb forward601 = rgbToYuv(solid.r, solid.g, solid.b, false);
    std::printf("    亮度 %.1f；BT.709 预测 %.1f，BT.601 预测 %.1f\n", luma,
                forward709.r, forward601.r);
    check(std::abs(forward709.r - forward601.r) > 4.0,
          "两组系数的亮度预测可区分");
    // 反方向 legacy 把值放在了目的通道上——位置是对的，所以这一条确实是
    // BT.709。两个方向的写法不对称，正是上面那个缺陷的由来。
    check(std::abs(luma - forward709.r) < std::abs(luma - forward601.r),
          "RGB→YUV 方向确实按 BT.709（值放在了目的通道上）");
    check(std::abs(luma - forward709.r) < 3.0, "亮度落在 BT.709 的预测上");
}

}  // namespace

int main() {
    testDeviceIndependentRejections();

    const RgaSupport support = queryRgaSupport();
    std::printf("\nRGA：%s", support.available ? "可用" : "不可用");
    if (!support.version.empty()) std::printf("（%s）", support.version.c_str());
    std::printf("\n\n");

    if (!support.available ||
        !dmabuf::heapAvailable(dmabuf::HeapKind::systemUncached)) {
        std::printf("没有 RGA 或没有 dma_heap，真实转换的验证在板子上做。\n");
        std::printf("provider 的契约要求这种情况返回错误而不是崩溃——已满足。\n");
        return failures == 0 ? 77 : 1;
    }

    testRealConversions();
    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
