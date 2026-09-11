// 迁移等价性对照：GLES 全局旋转 kernel 包 vs 旧的 GlesComputeBackend。
//
// 两条路径跑在同一台机器、同一块 GPU、同一份着色器源码上，结果必须**逐位**
// 相同。这个用例在 P5 旧实现退出时一并删除。
//
// 没有可用 GLES 的机器上返回 77（跳过）——用例比较的是两个 GPU 实现，没有
// GPU 时它无话可说，不该报成失败。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/image16.hpp"

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/kernels/global_rotation.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 内容必须"有结构"：常量图在任何旋转下都等于自己，逐位相同会**平凡成立**。
// 这里用经纬都变化的图案，再叠一个高频条纹，让采样落点的任何偏移都体现出来。
panostitchkit::Rgba16FloatImage makePattern(std::size_t width,
                                            std::size_t height, float phase) {
    auto allocated = panostitchkit::Rgba16FloatImage::allocate(width, height);
    if (!allocated) {
        std::printf("  [FAIL] 无法分配 %zux%zu 测试图\n", width, height);
        ++failures;
        return {};
    }
    panostitchkit::Rgba16FloatImage image = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        std::uint16_t* row = image.half_bits.data() + y * width * 4U;
        for (std::size_t x = 0; x < width; ++x) {
            const float u = (float(x) + 0.5F) / float(width);
            const float v = (float(y) + 0.5F) / float(height);
            const float stripe = ((x / 3U + y / 5U) % 2U) == 0U ? 0.85F : 0.15F;
            const float channels[4] = {
                u * 0.9F + 0.05F,
                v * 0.9F + 0.05F,
                stripe,
                0.25F + 0.5F * std::fabs(std::sin((u + v + phase) * 6.0F)),
            };
            for (unsigned c = 0; c < 4U; ++c) {
                row[x * 4U + c] = panostitchkit::encodeIeee754Binary16(channels[c]);
            }
        }
    }
    return image;
}

bool allZero(const std::vector<std::uint16_t>& bits) {
    for (const std::uint16_t value : bits) {
        // binary16 的 0 有 +0 和 -0 两种位型。
        if ((value & 0x7FFFU) != 0U) return false;
    }
    return true;
}

struct Case {
    const char* name;
    std::size_t width;
    std::size_t height;
    std::size_t outputWidth;
    std::size_t outputHeight;
    std::array<float, 9> rotation;
};

// 绕 Z 轴转 angle 弧度。行主序。
std::array<float, 9> rotationZ(float angle) {
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    return {c, -s, 0.0F, s, c, 0.0F, 0.0F, 0.0F, 1.0F};
}

std::array<float, 9> rotationY(float angle) {
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    return {c, 0.0F, s, 0.0F, 1.0F, 0.0F, -s, 0.0F, c};
}

}  // namespace

int main() {
    using namespace pano::platforms::gles;

    // 旧实现先来：它探测不到 GLES 的话新实现也不会有，直接跳过。
    panostitchkit::GpuComputeSession legacy;
    const panostitchkit::Status legacyReady =
        legacy.initialize(panostitchkit::GpuComputeBackend::opengl_es);
    if (!legacyReady) {
        std::printf("这台机器上没有可用的 GLES 后端：%s\n",
                    legacyReady.message.c_str());
        return 77;
    }

    GlesContext context;
    if (pano::Status ready = context.initialize(); !ready) {
        std::printf("新 provider 无法建立 GLES 上下文：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s / %s\n", context.deviceInfo().renderer.c_str(),
                context.deviceInfo().apiVersion.c_str());
    GlesResourceCache cache(context.api());

    const Case cases[] = {
        {"恒等旋转 / 保持尺寸", 128, 64, 0, 0, {1, 0, 0, 0, 1, 0, 0, 0, 1}},
        {"绕 Z 转 90°", 128, 64, 128, 64, rotationZ(1.5707963F)},
        {"绕 Z 转 37°", 96, 48, 96, 48, rotationZ(0.6457718F)},
        {"绕 Y 转 20°", 128, 64, 128, 64, rotationY(0.3490659F)},
        // 输出尺寸与输入不同：着色器里的 adjusted_v 依赖 output_size，这条
        // 单独覆盖，否则那段算式在所有用例里都是同一个取值。
        {"改变输出尺寸", 128, 64, 160, 80, rotationZ(0.3F)},
        // 宽高比不是 2:1：half_width 与 output_height 的关系换到另一侧。
        {"非 2:1 宽高比", 64, 64, 64, 64, rotationY(0.7853982F)},
        // 尺寸**不是** 8 的倍数。工作组是 8×8，派发数要向上取整，边界上那
        // 一格不完整的工作组由着色器自己丢弃越界调用。全都用 8 的倍数会让
        // 这段取整逻辑永远走不到——反向验证时把向上取整改成向下取整，一个
        // 用例都不失败，就是这么发现的。
        {"宽高非 8 倍数", 130, 66, 130, 66, rotationZ(0.9F)},
        {"宽高非 8 倍数 / 改变输出", 99, 51, 107, 53, rotationY(0.25F)},
    };

    unsigned changedAtLeastOnce = 0;
    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const panostitchkit::Rgba16FloatImage input =
            makePattern(item.width, item.height, float(index) * 0.37F);
        if (input.half_bits.empty()) continue;

        panostitchkit::DjiEisGlobalRotation3 legacyRotation{};
        for (unsigned i = 0; i < 9U; ++i) legacyRotation.values[i] = item.rotation[i];

        auto expected = legacy.renderGlobalRotationRgba16Float(
            input.view(), legacyRotation, item.outputWidth, item.outputHeight);
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
                             expected.status().message);
            continue;
        }

        kernels::GlobalRotation3 rotation{item.rotation};
        const pano::Rgba16FloatSpan source{input.half_bits.data(), item.width,
                                           item.height,
                                           item.width * 4U * sizeof(std::uint16_t)};
        auto actual = kernels::globalRotation(context, cache, source, rotation,
                                              item.outputWidth, item.outputHeight);
        if (!actual) {
            check(false, std::string(item.name) + "：新实现失败 " +
                             std::move(actual).error().message());
            continue;
        }

        const auto& want = expected.value();
        const auto& got = actual.value();
        check(got.width == want.width && got.height == want.height,
              std::string(item.name) + "：输出尺寸一致");
        if (got.width != want.width || got.height != want.height) continue;

        // 逐位相同在两边都是"全零"或"原样搬运"时会平凡成立。先确认输出确实
        // 有内容，而且确实不等于输入，再谈相等。
        check(!allZero(want.half_bits), std::string(item.name) + "：输出不是全零");
        if (want.half_bits.size() == input.half_bits.size() &&
            std::memcmp(want.half_bits.data(), input.half_bits.data(),
                        want.half_bits.size() * sizeof(std::uint16_t)) != 0) {
            ++changedAtLeastOnce;
        }

        const bool identical =
            want.half_bits.size() == got.half_bits.size() &&
            std::memcmp(want.half_bits.data(), got.half_bits.data(),
                        want.half_bits.size() * sizeof(std::uint16_t)) == 0;
        check(identical, std::string(item.name) + "：与旧实现逐位相同");
        if (!identical) {
            std::size_t differing = 0;
            std::size_t firstIndex = 0;
            for (std::size_t i = 0; i < want.half_bits.size(); ++i) {
                if (want.half_bits[i] != got.half_bits[i]) {
                    if (differing == 0) firstIndex = i;
                    ++differing;
                }
            }
            std::printf("      %zu / %zu 个 half 不同，首个在 index %zu："
                        "旧=0x%04x 新=0x%04x\n",
                        differing, want.half_bits.size(), firstIndex,
                        want.half_bits[firstIndex], got.half_bits[firstIndex]);
        }
    }

    // 如果没有任何一条用例真的改变了图像，上面的逐位相等全部是平凡的。
    check(changedAtLeastOnce > 0,
          "至少有一条用例的输出与输入不同（否则逐位相等是平凡的）");

    std::printf("\n拒绝路径\n");
    const pano::Rgba16FloatSpan empty{};
    check(!kernels::globalRotation(context, cache, empty,
                                   kernels::GlobalRotation3{{1, 0, 0, 0, 1, 0, 0, 0, 1}},
                                   16, 16),
          "空输入被拒绝");
    const panostitchkit::Rgba16FloatImage small = makePattern(16, 8, 0.0F);
    const pano::Rgba16FloatSpan smallSpan{small.half_bits.data(), 16, 8,
                                          16 * 4U * sizeof(std::uint16_t)};
    check(!kernels::globalRotation(context, cache, smallSpan,
                                   kernels::GlobalRotation3{{0, 0, 0, 0, 0, 0,
                                                             0, 0, 0}},
                                   16, 8),
          "全零矩阵（退化）被拒绝");
    check(!kernels::globalRotation(
              context, cache, smallSpan,
              kernels::GlobalRotation3{{std::nanf(""), 0, 0, 0, 1, 0, 0, 0, 1}}, 16, 8),
          "含 NaN 的矩阵被拒绝");
    check(!kernels::encodeGlobalRotation(context, cache, 0U,
                                        kernels::GlobalRotation3{{1, 0, 0, 0, 1, 0, 0, 0, 1}},
                                        16, 8),
          "零纹理名被拒绝");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
