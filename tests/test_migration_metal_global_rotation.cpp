// 迁移等价性对照：Metal 全局旋转 kernel 包 vs 旧的 MetalGpuSession。
//
// 两条路径跑在同一台机器、同一块 GPU、同一份预编译 AIR 上，结果必须**逐位**
// 相同。这个用例在 P5 旧实现退出时一并删除。
//
// 注意这条**不与** GLES 那条互相印证：GLES 走 compute + imageStore，Metal 走
// 渲染管线 + 240×120 网格，两者不保证彼此逐位相同，各自只与自己那侧的旧实现
// 对照。
//
// 没有 Metal 设备时返回 77（跳过）。

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_gpu.hpp"

#include "psk_global_rotation_metallib.hpp"

#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/kernels/global_rotation.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 内容必须"有结构"：常量图在任何旋转下都等于自己，逐位相同会平凡成立。
panostitchkit::Rgba16FloatImage makePattern(std::size_t width, std::size_t height,
                                           float phase) {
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
            const float channels[4] = {u * 0.9F + 0.05F, v * 0.9F + 0.05F, stripe,
                                       0.25F + 0.5F * std::abs(u - v) + phase * 0.0F};
            for (unsigned c = 0; c < 4U; ++c) {
                row[x * 4U + c] = panostitchkit::encodeIeee754Binary16(channels[c]);
            }
        }
    }
    return image;
}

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

bool allZero(const std::vector<std::uint16_t>& bits) {
    for (const std::uint16_t value : bits) {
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

}  // namespace

int main() {
    using namespace pano::platforms::metal;

    panostitchkit::MetalGpuSession legacy;
    const panostitchkit::Status legacyReady = legacy.initialize();
    if (!legacyReady) {
        std::printf("这台机器上没有可用的 Metal GPU 后端：%s\n",
                    legacyReady.message.c_str());
        return 77;
    }

    MetalContext context;
    // 默认库不需要：这个 kernel 只用预编译 AIR。
    if (pano::Status ready = context.initialize(""); !ready) {
        std::printf("新 provider 无法建立 Metal 上下文：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceName().c_str());

    const std::span<const std::byte> air{
        reinterpret_cast<const std::byte*>(psk_global_rotation_metallib),
        sizeof(psk_global_rotation_metallib)};
    if (pano::Status prepared = kernels::prepareGlobalRotation(context, air);
        !prepared) {
        check(false, "注册 AIR 并建渲染管线：" +
                         std::move(prepared).error().message());
        return 1;
    }
    check(context.libraryNames().size() == 1, "注册了一个着色器库");
    // 同名重复注册同一份数据是幂等的；换一份数据必须被拒绝。
    check(kernels::prepareGlobalRotation(context, air).operator bool(),
          "重复注册同一份 AIR 是幂等的");
    const std::vector<std::byte> mutated = [&] {
        std::vector<std::byte> copy(air.begin(), air.end());
        copy.back() = static_cast<std::byte>(
            static_cast<unsigned char>(copy.back()) ^ 0xFFU);
        return copy;
    }();
    check(!context.addLibraryFromData(kernels::kGlobalRotationLibrary, mutated),
          "同名不同 AIR 被拒绝");

    MetalResourceCache cache(context.runtime(), context.device());

    const Case cases[] = {
        {"恒等旋转 / 保持尺寸", 128, 64, 0, 0, {1, 0, 0, 0, 1, 0, 0, 0, 1}},
        {"绕 Z 转 90°", 128, 64, 128, 64, rotationZ(1.5707963F)},
        {"绕 Z 转 37°", 96, 48, 96, 48, rotationZ(0.6457718F)},
        {"绕 Y 转 20°", 128, 64, 128, 64, rotationY(0.3490659F)},
        // 输出尺寸与输入不同：片元着色器里的 adjusted 依赖 output_size。
        {"改变输出尺寸", 128, 64, 160, 80, rotationZ(0.3F)},
        {"非 2:1 宽高比", 64, 64, 64, 64, rotationY(0.7853982F)},
        // 尺寸不是网格步长的整数倍，让插值落在格点之间。
        {"宽高与网格不对齐", 130, 66, 130, 66, rotationZ(0.9F)},
    };

    unsigned changedAtLeastOnce = 0;
    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const panostitchkit::Rgba16FloatImage input =
            makePattern(item.width, item.height, float(index));
        if (input.half_bits.empty()) continue;

        panostitchkit::DjiEisGlobalRotation3 legacyRotation{};
        for (unsigned i = 0; i < 9U; ++i) legacyRotation.values[i] = item.rotation[i];
        auto expected = legacy.renderDjiOsmo360GlobalRotationRgba16Float(input.view(), legacyRotation,
                                                    item.outputWidth,
                                                    item.outputHeight);
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
                             expected.status().message);
            continue;
        }

        const pano::Rgba16FloatSpan source{input.half_bits.data(), item.width,
                                           item.height,
                                           item.width * 4U * sizeof(std::uint16_t)};
        auto actual = kernels::globalRotation(context, cache, source,
                                              kernels::GlobalRotation3{item.rotation},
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
            std::size_t first = 0;
            for (std::size_t i = 0; i < want.half_bits.size(); ++i) {
                if (want.half_bits[i] != got.half_bits[i]) {
                    if (differing == 0) first = i;
                    ++differing;
                }
            }
            std::printf("      %zu / %zu 个 half 不同，首个在 index %zu："
                        "旧=0x%04x 新=0x%04x\n",
                        differing, want.half_bits.size(), first,
                        want.half_bits[first], got.half_bits[first]);
        }
    }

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
    check(!kernels::encodeGlobalRotation(context, cache, nullptr, 16, 8,
                                        kernels::GlobalRotation3{{1, 0, 0, 0, 1, 0, 0, 0, 1}},
                                        16, 8),
          "空纹理被拒绝");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
