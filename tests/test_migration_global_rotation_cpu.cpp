// 迁移等价性对照：
//   · 矩阵合成 `composeGlobalRotation`（配方）vs 旧的 composeDjiOsmo360GlobalRotation
//   · CPU 渲染两个入口（host provider）vs 旧的 renderDjiOsmo360GlobalRotation*
//
// 三者都是纯 CPU、无平台依赖，因此这条在 macOS 与 RK3588 上都跑。
//
// 注意这是**CPU↔CPU** 的对照：它不证明 CPU 与 Metal / GLES 的 kernel 一致，
// 那三条路径的采样器与光栅化规则各自不同。各自与自己那侧的旧实现对照。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/eis_global_render.hpp"

#include "pano/platforms/host/global_rotation.hpp"
#include "pano/recipes/studio1211/global_rotation.hpp"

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

// 内容必须"有结构"：常量图在任何旋转下都等于自己，逐位相等会平凡成立。
std::vector<std::uint16_t> makeUnorm16(std::size_t width, std::size_t height,
                                       std::mt19937& rng) {
    std::vector<std::uint16_t> pixels(width * height * 4U);
    std::uniform_int_distribution<unsigned> noise(0, 4095);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t at = (y * width + x) * 4U;
            // 经纬两向都变化，叠一层高频条纹，再加少量噪声。
            const unsigned stripe = ((x / 3U + y / 5U) % 2U) == 0U ? 52000U : 8000U;
            pixels[at + 0U] = static_cast<std::uint16_t>(x * 65535U / width);
            pixels[at + 1U] = static_cast<std::uint16_t>(y * 65535U / height);
            pixels[at + 2U] = static_cast<std::uint16_t>(stripe);
            pixels[at + 3U] = static_cast<std::uint16_t>(60000U + noise(rng) % 5000U);
        }
    }
    return pixels;
}

std::vector<std::uint16_t> makeHalf(std::size_t width, std::size_t height,
                                    std::mt19937& rng) {
    std::vector<std::uint16_t> bits(width * height * 4U);
    std::uniform_real_distribution<float> noise(0.0F, 0.05F);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t at = (y * width + x) * 4U;
            const float u = (float(x) + 0.5F) / float(width);
            const float v = (float(y) + 0.5F) / float(height);
            const float stripe = ((x / 3U + y / 5U) % 2U) == 0U ? 0.85F : 0.12F;
            const float channels[4] = {u * 0.9F + noise(rng), v * 0.9F + noise(rng),
                                       stripe, 1.0F};
            for (unsigned c = 0; c < 4U; ++c) {
                bits[at + c] = panostitchkit::encodeIeee754Binary16(channels[c]);
            }
        }
    }
    return bits;
}

panostitchkit::DjiEisMatrix4 randomMatrix4(std::mt19937& rng) {
    // 用三个 Euler 角构造一个真正的旋转，而不是随机 16 个数——随机矩阵几乎
    // 必然退化，两边都会走拒绝路径，比较就变成"都失败"。
    std::uniform_real_distribution<double> angle(-3.0, 3.0);
    const double a = angle(rng), b = angle(rng), c = angle(rng);
    const double ca = std::cos(a), sa = std::sin(a);
    const double cb = std::cos(b), sb = std::sin(b);
    const double cc = std::cos(c), sc = std::sin(c);
    const double m[9] = {
        cb * cc, cb * sc, -sb,
        sa * sb * cc - ca * sc, sa * sb * sc + ca * cc, sa * cb,
        ca * sb * cc + sa * sc, ca * sb * sc - sa * cc, ca * cb,
    };
    panostitchkit::DjiEisMatrix4 matrix{};
    // DjiEisMatrix4 是列主序：column * 4 + row。
    for (unsigned row = 0; row < 3U; ++row) {
        for (unsigned column = 0; column < 3U; ++column) {
            matrix.values[column * 4U + row] = static_cast<float>(m[row * 3U + column]);
        }
    }
    matrix.values[15] = 1.0F;
    return matrix;
}

}  // namespace

int main() {
    namespace recipe = pano::recipes::studio1211;
    namespace host = pano::platforms::host;

    // ---- 矩阵合成 ----
    {
        std::mt19937 rng(0x4D41545255u);
        unsigned composed = 0;
        for (unsigned trial = 0; trial < 300; ++trial) {
            const panostitchkit::DjiEisMatrix4 lock = randomMatrix4(rng);
            const panostitchkit::DjiEisMatrix4 eis = randomMatrix4(rng);
            panostitchkit::DjiEisGlobalRotation3 legacyUser;
            recipe::GlobalRotation3 migratedUser;
            // 一半的用例带一个非恒等的 user rotation。
            if ((trial & 1U) != 0U) {
                const panostitchkit::DjiEisMatrix4 extra = randomMatrix4(rng);
                for (unsigned row = 0; row < 3U; ++row) {
                    for (unsigned column = 0; column < 3U; ++column) {
                        const float value = extra.values[column * 4U + row];
                        legacyUser.values[row * 3U + column] = value;
                        migratedUser.values[row * 3U + column] = value;
                    }
                }
            }
            auto legacy = panostitchkit::composeDjiOsmo360GlobalRotation(
                lock, eis, legacyUser);
            // 迁移后的 EisMatrix4 与旧的布局相同，逐个搬。
            recipe::EisMatrix4 migratedLock{};
            recipe::EisMatrix4 migratedEis{};
            for (unsigned index = 0; index < 16U; ++index) {
                migratedLock.values[index] = lock.values[index];
                migratedEis.values[index] = eis.values[index];
            }
            auto migrated = recipe::composeGlobalRotation(migratedLock, migratedEis,
                                                          migratedUser);
            const std::string tag = "compose trial " + std::to_string(trial);
            check(legacy.ok() == migrated.operator bool(), tag + "：成败判断一致");
            if (!legacy.ok() || !migrated) continue;
            ++composed;
            check(legacy.value().values == migrated.value().values,
                  tag + "：九个矩阵元素逐位相同");
        }
        check(composed >= 150,
              "至少一半的合成成功（实际 " + std::to_string(composed) + "/300）");
        std::printf("矩阵合成：%u/300 组成功并逐位相同\n", composed);
    }

    // ---- CPU 渲染：uint16 UNORM ----
    {
        std::mt19937 rng(0x31365549u);
        unsigned rendered = 0;
        unsigned changed = 0;
        struct Case { std::size_t w, h, ow, oh; };
        const Case cases[] = {
            {64, 32, 0, 0}, {64, 32, 96, 48}, {48, 48, 48, 48},
            {66, 34, 66, 34}, {128, 64, 64, 32},
        };
        for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
            const Case& item = cases[index];
            const std::vector<std::uint16_t> pixels =
                makeUnorm16(item.w, item.h, rng);
            const panostitchkit::DjiEisMatrix4 lock = randomMatrix4(rng);
            const panostitchkit::DjiEisMatrix4 eis = randomMatrix4(rng);
            auto rotation = panostitchkit::composeDjiOsmo360GlobalRotation(lock, eis);
            if (!rotation.ok()) continue;

            panostitchkit::ConstRgba16ImageView legacyView{
                pixels.data(), item.w, item.h,
                item.w * 4U * sizeof(std::uint16_t)};
            auto legacy = panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
                legacyView, rotation.value(), item.ow, item.oh);

            host::GlobalRotation3 migratedRotation;
            migratedRotation.values = rotation.value().values;
            const pano::Rgba16Span migratedView{
                pixels.data(), item.w, item.h,
                item.w * 4U * sizeof(std::uint16_t)};
            auto migrated = host::renderGlobalRotationRgba16(
                migratedView, migratedRotation, item.ow, item.oh);

            const std::string tag = "unorm16 case " + std::to_string(index);
            check(legacy.ok() == migrated.operator bool(), tag + "：成败判断一致");
            if (!legacy.ok() || !migrated) continue;
            ++rendered;
            check(legacy.value().width == migrated.value().width &&
                      legacy.value().height == migrated.value().height,
                  tag + "：输出尺寸一致");
            check(legacy.value().pixels == migrated.value().pixels,
                  tag + "：像素逐位相同");
            if (legacy.value().pixels != pixels) ++changed;
        }
        check(rendered == sizeof(cases) / sizeof(cases[0]), "所有 uint16 用例都渲染了");
        check(changed > 0, "至少一条 uint16 用例的输出与输入不同");
        std::printf("uint16 UNORM 渲染：%u 条用例逐位相同\n", rendered);
    }

    // ---- CPU 渲染：RGBA16Float ----
    {
        std::mt19937 rng(0x31364650u);
        unsigned rendered = 0;
        unsigned changed = 0;
        struct Case { std::size_t w, h, ow, oh; };
        const Case cases[] = {
            {64, 32, 0, 0}, {64, 32, 96, 48}, {48, 48, 48, 48},
            {66, 34, 66, 34}, {128, 64, 64, 32},
        };
        for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
            const Case& item = cases[index];
            const std::vector<std::uint16_t> bits = makeHalf(item.w, item.h, rng);
            const panostitchkit::DjiEisMatrix4 lock = randomMatrix4(rng);
            const panostitchkit::DjiEisMatrix4 eis = randomMatrix4(rng);
            auto rotation = panostitchkit::composeDjiOsmo360GlobalRotation(lock, eis);
            if (!rotation.ok()) continue;

            panostitchkit::ConstRgba16FloatImageView legacyView{
                bits.data(), item.w, item.h,
                item.w * 4U * sizeof(std::uint16_t)};
            auto legacy = panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
                legacyView, rotation.value(), item.ow, item.oh);

            host::GlobalRotation3 migratedRotation;
            migratedRotation.values = rotation.value().values;
            const pano::Rgba16FloatSpan migratedView{
                bits.data(), item.w, item.h,
                item.w * 4U * sizeof(std::uint16_t)};
            auto migrated = host::renderGlobalRotationRgba16Float(
                migratedView, migratedRotation, item.ow, item.oh);

            const std::string tag = "half case " + std::to_string(index);
            check(legacy.ok() == migrated.operator bool(), tag + "：成败判断一致");
            if (!legacy.ok() || !migrated) continue;
            ++rendered;
            check(legacy.value().width == migrated.value().width &&
                      legacy.value().height == migrated.value().height,
                  tag + "：输出尺寸一致");
            check(legacy.value().half_bits == migrated.value().half_bits,
                  tag + "：half 位型逐位相同");
            if (legacy.value().half_bits != bits) ++changed;
        }
        check(rendered == sizeof(cases) / sizeof(cases[0]), "所有 half 用例都渲染了");
        check(changed > 0, "至少一条 half 用例的输出与输入不同");
        std::printf("RGBA16Float 渲染：%u 条用例逐位相同\n", rendered);
    }

    // ---- 拒绝路径：两边必须同样拒绝 ----
    {
        const std::vector<std::uint16_t> pixels(16 * 8 * 4, 1000);
        panostitchkit::ConstRgba16ImageView legacyView{
            pixels.data(), 16, 8, 16 * 4U * sizeof(std::uint16_t)};
        const pano::Rgba16Span migratedView{pixels.data(), 16, 8,
                                            16 * 4U * sizeof(std::uint16_t)};
        // 全零矩阵（退化）。
        panostitchkit::DjiEisGlobalRotation3 legacyZero{};
        legacyZero.values.fill(0.0F);
        host::GlobalRotation3 migratedZero;
        migratedZero.values.fill(0.0F);
        check(!panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
                   legacyView, legacyZero) .ok() ==
                  !host::renderGlobalRotationRgba16(migratedView, migratedZero)
                       .operator bool(),
              "退化矩阵：两边同样拒绝");
        // 含 NaN。
        panostitchkit::DjiEisGlobalRotation3 legacyNan{};
        legacyNan.values[4] = std::nanf("");
        host::GlobalRotation3 migratedNan;
        migratedNan.values[4] = std::nanf("");
        check(!panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
                   legacyView, legacyNan).ok() ==
                  !host::renderGlobalRotationRgba16(migratedView, migratedNan)
                       .operator bool(),
              "含 NaN 的矩阵：两边同样拒绝");
        // 空输入。
        check(!host::renderGlobalRotationRgba16(pano::Rgba16Span{},
                                                host::GlobalRotation3{}),
              "空输入被拒绝");
        check(!host::renderGlobalRotationRgba16Float(pano::Rgba16FloatSpan{},
                                                     host::GlobalRotation3{}),
              "空 half 输入被拒绝");
    }

    if (failures == 0) {
        std::printf("\n全部通过\n");
    } else {
        std::printf("\n共 %d 处不一致（只打印前 20 条）\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
