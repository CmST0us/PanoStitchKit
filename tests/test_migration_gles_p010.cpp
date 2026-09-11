// 迁移等价性对照：GLES P010→RGBA16Float kernel 包 vs 旧的 GlesComputeBackend。
//
// 同一台机器、同一块 GPU、同一份着色器源码，结果必须**逐位**相同。
// 参数块现在来自 modules/Contracts，两条路径读的是同一份取值——如果哪天有人
// 在某一侧改了矩阵系数，这个对照会立刻失败。
//
// 没有可用 GLES 的机器上返回 77（跳过）。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/p010_bt709.hpp"

#include "pano/contracts/p010.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/kernels/p010_convert.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

struct Planes {
    std::vector<std::uint16_t> luma;
    std::vector<std::uint16_t> chroma;
    std::size_t lumaStrideBytes = 0;
    std::size_t chromaStrideBytes = 0;
};

// 覆盖 legal range 内外与极值。10 bit 码值左移 6 位放进 uint16 的高位。
Planes makePlanes(std::size_t width, std::size_t height, std::uint32_t seed,
                  std::size_t lumaPadTexels, std::size_t chromaPadTexels) {
    Planes planes;
    planes.lumaStrideBytes = (width + lumaPadTexels) * sizeof(std::uint16_t);
    planes.chromaStrideBytes = (width + chromaPadTexels) * sizeof(std::uint16_t);
    planes.luma.assign(planes.lumaStrideBytes / sizeof(std::uint16_t) * height, 0);
    planes.chroma.assign(
        planes.chromaStrideBytes / sizeof(std::uint16_t) * (height / 2), 0);

    std::mt19937 rng(seed);
    // 故意越过 [64,940] / [64,960] 两侧，让 shader 里的 clamp 真的被走到。
    std::uniform_int_distribution<std::uint32_t> code(0, 1023);
    const std::size_t lumaRow = planes.lumaStrideBytes / sizeof(std::uint16_t);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint32_t value = code(rng);
            // 每隔一段塞一个极值，确保 clamp 的两端都被触到。
            if ((x + y) % 37U == 0U) value = 0U;
            if ((x + y) % 41U == 0U) value = 1023U;
            planes.luma[y * lumaRow + x] =
                static_cast<std::uint16_t>((value & 0x3FFU) << 6U);
        }
    }
    const std::size_t chromaRow = planes.chromaStrideBytes / sizeof(std::uint16_t);
    for (std::size_t y = 0; y < height / 2; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            std::uint32_t value = code(rng);
            if ((x + y) % 29U == 0U) value = 0U;
            if ((x + y) % 31U == 0U) value = 1023U;
            planes.chroma[y * chromaRow + x] =
                static_cast<std::uint16_t>((value & 0x3FFU) << 6U);
        }
    }
    return planes;
}

bool allSame(const std::vector<std::uint16_t>& bits) {
    for (std::size_t i = 1; i < bits.size(); ++i) {
        if (bits[i] != bits[0]) return false;
    }
    return true;
}

struct Case {
    const char* name;
    std::size_t width;
    std::size_t height;
    std::size_t lumaPadTexels;
    std::size_t chromaPadTexels;
};

}  // namespace

int main() {
    using namespace pano::platforms::gles;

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
    std::printf("设备：%s\n", context.deviceInfo().renderer.c_str());
    GlesResourceCache cache(context.api());

    const Case cases[] = {
        {"64x32 紧密", 64, 32, 0, 0},
        // 行尾 padding：两条路径都必须按 stride 而不是按宽度取行。
        {"64x32 luma 带 padding", 64, 32, 7, 0},
        {"64x32 两个 plane 都带 padding", 64, 32, 5, 3},
        // 尺寸不是工作组（16×16）的倍数，走到边界取整。
        {"66x34 非 16 倍数", 66, 34, 0, 0},
        {"98x50 非 16 倍数 + padding", 98, 50, 3, 9},
    };

    unsigned nonUniform = 0;
    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const Planes planes = makePlanes(item.width, item.height, 0x5EED0000U + index,
                                         item.lumaPadTexels, item.chromaPadTexels);

        panostitchkit::ConstP010Bt709LimitedView legacyView;
        legacyView.width = item.width;
        legacyView.height = item.height;
        legacyView.y = {planes.luma.data(), planes.lumaStrideBytes,
                        planes.luma.size() * sizeof(std::uint16_t)};
        legacyView.cbcr = {planes.chroma.data(), planes.chromaStrideBytes,
                           planes.chroma.size() * sizeof(std::uint16_t)};

        auto expected = legacy.convertP010Bt709Limited(legacyView);
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
                             expected.status().message);
            continue;
        }

        pano::ConstP010Image input;
        input.width = static_cast<std::uint32_t>(item.width);
        input.height = static_cast<std::uint32_t>(item.height);
        input.luma = {std::span<const std::uint16_t>(planes.luma),
                      planes.lumaStrideBytes};
        input.chroma = {std::span<const std::uint16_t>(planes.chroma),
                        planes.chromaStrideBytes};

        auto actual = kernels::convertP010(context, cache, input);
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

        // 全图同色时逐位相等会平凡成立。输入是伪随机的，输出必须有变化。
        if (!allSame(want.half_bits)) ++nonUniform;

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

    check(nonUniform == sizeof(cases) / sizeof(cases[0]),
          "每条用例的输出都不是全图同色（否则逐位相等是平凡的）");

    std::printf("\n拒绝路径\n");
    const Planes small = makePlanes(16, 8, 1U, 0, 0);
    auto viewOf = [&](std::uint32_t w, std::uint32_t h) {
        pano::ConstP010Image v;
        v.width = w;
        v.height = h;
        v.luma = {std::span<const std::uint16_t>(small.luma), small.lumaStrideBytes};
        v.chroma = {std::span<const std::uint16_t>(small.chroma),
                    small.chromaStrideBytes};
        return v;
    };
    check(!kernels::convertP010(context, cache, viewOf(0, 8)), "零宽被拒绝");
    check(!kernels::convertP010(context, cache, viewOf(15, 8)), "奇数宽被拒绝");
    check(!kernels::convertP010(context, cache, viewOf(16, 7)), "奇数高被拒绝");
    // 声明的尺寸大于 span 覆盖的范围：必须在触碰内存之前就被拒绝。
    check(!kernels::convertP010(context, cache, viewOf(64, 64)),
          "尺寸超出 plane 范围被拒绝");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
