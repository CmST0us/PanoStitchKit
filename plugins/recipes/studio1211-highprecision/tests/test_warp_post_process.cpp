// 我们自己实现的 warp 与 blend，对着那份 Core ML 验过的 NumPy 参照。
//
// ## 预言器链条
//
// `scripts/models/mil_numpy.py` 逐算子复现了 PostProcesser+WithoutBlending 的
// 168 个 MIL 节点，`verify_post_processing.py` 每次都把它与**系统的 Core ML** 比
// 一遍（同一份权重、同一份夹具）。这条用例比的是 C++ 与那份参照——所以它间接
// 钉在 Core ML 上，而不需要 Core ML 在场：**它在板子上也跑**。
//
// ## 为什么比的是摘要而不是整幅
//
// 四个输出加起来 929 万个 float，35 MB。摘要是 1024 个**固定下标**的采样点
// （`(i·104729) mod size`，104729 与这里每个 size 互素，所以铺满整张图）加上
// 均值/极值。结构性的错——两路光流接反、遮罩没参与、填充模式取错、最近邻错一格
// ——会同时动很多个采样点；而它比"只比均值"强得多：均值对交换两路是不敏感的。
//
// ## 夹具只用整数运算
//
// 同一份夹具要在 Python 与 C++ 里**逐位**相同，而 libm 的 `sin` 在不同平台上
// 最后一位不保证一样。下面每个数都是"小整数除以 2 的幂"，在 float32 里精确；
// 取模两侧都非负，所以 C 的 `%` 与 Python 的一致。
// **改这里就要重新生成摘要**（`--emit-digest`），两边是一份公式的两处实现。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "pano/recipes/highprecision/post_process.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::highprecision;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 摘要的几何：最小的那一套产品包。
constexpr std::size_t kWidth = 3840;
constexpr std::size_t kHeight = 384;
constexpr std::size_t kSamples = 1024;
constexpr std::size_t kStride = 104729;

// 见抬头：与 `verify_post_processing.py::fixture` 同一份公式。
std::vector<float> imageFixture(std::size_t side) {
    std::vector<float> values(3U * kWidth * kHeight);
    for (std::size_t channel = 0; channel < 3U; ++channel) {
        for (std::size_t row = 0; row < kHeight; ++row) {
            const auto y = static_cast<std::int64_t>(row);
            const std::int64_t ty = std::abs(((y * 5) % 192) - 96);
            for (std::size_t column = 0; column < kWidth; ++column) {
                const auto x = static_cast<std::int64_t>(column);
                const std::int64_t tx = std::abs(((x * 3) % 512) - 256);
                const std::int64_t sum = tx * 4 + ty * 2 +
                    static_cast<std::int64_t>(channel) * 96 +
                    static_cast<std::int64_t>(side) * 37;
                values[(channel * kHeight + row) * kWidth + column] =
                    static_cast<float>(sum) / 8192.0F;
            }
        }
    }
    return values;
}

std::vector<float> maskFixture(std::size_t side) {
    std::vector<float> values(3U * kPostLowWidth * kPostLowHeight);
    for (std::size_t row = 0; row < kPostLowHeight; ++row) {
        const auto y = static_cast<std::int64_t>(row);
        for (std::size_t column = 0; column < kPostLowWidth; ++column) {
            const auto x = static_cast<std::int64_t>(column);
            const std::int64_t edge = y + ((x * 3) % 11) - 5;
            const std::int64_t distance = side == 0U ? (64 - edge) : (edge - 32);
            const float value =
                static_cast<float>(std::min<std::int64_t>(
                    std::max<std::int64_t>(distance, 0), 64)) / 64.0F;
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                values[(channel * kPostLowHeight + row) * kPostLowWidth +
                       column] = value;
            }
        }
    }
    return values;
}

std::vector<float> flowFixture(std::size_t side) {
    std::vector<float> values(2U * kPostLowWidth * kPostLowHeight);
    for (std::size_t channel = 0; channel < 2U; ++channel) {
        for (std::size_t row = 0; row < kPostLowHeight; ++row) {
            const auto y = static_cast<std::int64_t>(row);
            for (std::size_t column = 0; column < kPostLowWidth; ++column) {
                const auto x = static_cast<std::int64_t>(column);
                const float value = channel == 0U
                    ? static_cast<float>(((x * 7 + y * 13) % 257) - 128) / 32.0F
                    : static_cast<float>(((x * 11 + y * 5) % 129) - 64) / 16.0F;
                values[(channel * kPostLowHeight + row) * kPostLowWidth +
                       column] = side == 0U ? value : -value;
            }
        }
    }
    return values;
}

struct Digest {
    std::vector<float> samples;
};

std::vector<float> sampleDigest(const std::vector<float>& values) {
    std::vector<float> picked(kSamples);
    for (std::size_t index = 0; index < kSamples; ++index) {
        picked[index] = values[(index * kStride) % values.size()];
    }
    return picked;
}

std::vector<float> readDigest(const std::filesystem::path& path,
                              std::size_t outputs) {
    std::ifstream stream(path, std::ios::binary);
    std::vector<float> values(outputs * kSamples);
    if (!stream.read(reinterpret_cast<char*>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(float)))) {
        return {};
    }
    return values;
}

double meanOf(const std::vector<float>& values) {
    double total = 0.0;
    for (float value : values) total += static_cast<double>(value);
    return total / static_cast<double>(values.size());
}

using Outputs = std::vector<std::pair<const char*, const std::vector<float>*>>;

// 门槛 1e-5。参照在 float64 里算，这一份在 float32 的网格上算——两者的差是
// 归一化坐标那一次窄化，约 1e-7 相对，乘上图像的梯度（~1e-3/px）远在门槛内。
constexpr float kTolerance = 1.0e-5F;

void compareDigest(const Outputs& outputs, const std::vector<float>& expected) {
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        const auto& [name, values] = outputs[index];
        const auto measured = sampleDigest(*values);
        float worst = 0.0F;
        std::size_t at = 0;
        for (std::size_t sample = 0; sample < kSamples; ++sample) {
            const float difference = std::fabs(
                measured[sample] - expected[index * kSamples + sample]);
            if (difference > worst) {
                worst = difference;
                at = sample;
            }
        }
        std::printf("      %-16s 最大差 %.3e（第 %zu 点：参照 %.7f 实测 %.7f）"
                    " 均值 %.7f\n",
                    name, static_cast<double>(worst), at,
                    static_cast<double>(expected[index * kSamples + at]),
                    static_cast<double>(measured[at]), meanOf(*values));
        check(worst <= kTolerance,
              std::string{name} + "：1024 个采样点都与参照一致（1e-5 内）");
    }
}

}  // namespace

int main() {
#ifndef PANO_WARP_DIGEST
    std::printf("没有 warp 的摘要，跳过\n");
    return 77;
#else
    const std::filesystem::path digestPath{PANO_WARP_DIGEST};
    const auto expected = readDigest(digestPath, 4U);
    const auto blendExpected =
        readDigest(digestPath.parent_path() / "blend-digest.f32", 1U);
    if (expected.empty() || blendExpected.empty()) {
        std::printf("摘要读不出来（%s），跳过\n", digestPath.c_str());
        return 77;
    }

    std::printf("自己实现的 warp 对着 Core ML 验过的 NumPy 参照（%zux%zu）\n",
                kWidth, kHeight);
    WarpRequest request;
    const auto flow00 = flowFixture(0);
    const auto flow01 = flowFixture(1);
    const auto image00 = imageFixture(0);
    const auto image01 = imageFixture(1);
    const auto mask00 = maskFixture(0);
    const auto mask01 = maskFixture(1);
    request.flowLow00 = flow00;
    request.flowLow01 = flow01;
    request.imageHigh00 = image00;
    request.imageHigh01 = image01;
    request.maskLow00 = mask00;
    request.maskLow01 = mask01;
    request.width = kWidth;
    request.height = kHeight;

    auto result = warpPostProcess(request);
    check(static_cast<bool>(result), "warp 接受这份输入");
    if (!result) {
        std::printf("  %s\n", result.error().message().c_str());
        return 1;
    }

    // 顺序与 `DIGEST_ORDER` 一致。写死是有意的：按容器顺序会随实现变，而错位
    // 之后每一个数都"看起来像浮点噪声"。
    const Outputs outputs{
        {"warped_image_00", &result.value().warpedImage00},
        {"warped_image_01", &result.value().warpedImage01},
        {"warped_mask_00", &result.value().warpedMask00},
        {"warped_mask_01", &result.value().warpedMask01}};

    compareDigest(outputs, expected);

    // blend：输入是同一份程序化夹具（`warped_*` 那两组名字），不是上面 warp 的
    // 输出——摘要要能在这里逐位重造，而 warp 的输出带着这一份实现自己的残差。
    BlendRequest blend;
    const auto warpedImage00 = imageFixture(0);
    const auto warpedImage01 = imageFixture(1);
    const auto warpedMask00 = maskFixture(0);
    const auto warpedMask01 = maskFixture(1);
    blend.warpedImage00 = warpedImage00;
    blend.warpedImage01 = warpedImage01;
    blend.warpedMask00 = warpedMask00;
    blend.warpedMask01 = warpedMask01;
    blend.width = kWidth;
    blend.height = kHeight;
    auto stitched = blendPostProcess(blend);
    check(static_cast<bool>(stitched), "blend 接受这份输入");
    if (!stitched) {
        std::printf("  %s\n", stitched.error().message().c_str());
        return 1;
    }
    compareDigest({{"stitched", &stitched.value()}}, blendExpected);

    // 那个 9×9 深度卷积核：σ=1.7 算出来的。和为 1、对称，而且**中心不是最大值
    // 之外的别的东西**——把 σ 写错时这三条里至少一条会破。
    const auto taps = repairKernelTaps();
    double total = 0.0;
    for (float tap : taps) total += static_cast<double>(tap);
    check(std::fabs(total - 1.0) < 1.0e-6, "修补核归一化");
    check(taps[4] > taps[3] && taps[3] > taps[2] && taps[2] > taps[1] &&
              taps[1] > taps[0],
          "修补核单调到中心");
    bool symmetric = true;
    for (std::size_t tap = 0; tap < 4U; ++tap) {
        if (taps[tap] != taps[8U - tap]) symmetric = false;
    }
    check(symmetric, "修补核对称");
    // 包里那一份的九个值（float32），见头文件的推导。
    const float packed[9] = {0.0148394573F, 0.0498172976F, 0.118322499F,
                             0.19882901F,  0.236383498F,  0.19882901F,
                             0.118322499F, 0.0498172976F, 0.0148394573F};
    float worstTap = 0.0F;
    for (std::size_t tap = 0; tap < 9U; ++tap) {
        worstTap = std::max(worstTap, std::fabs(taps[tap] - packed[tap]));
    }
    std::printf("      修补核与包里那一份最大差 %.3e\n",
                static_cast<double>(worstTap));
    check(worstTap < 1.0e-7F, "修补核与模型包里的逐值一致（1e-7 内）");

    // blend 的 3×3 核与那条常量斜坡，同样对着包里的值。
    const auto blendTaps = blendKernelTaps();
    const float packedBlend[3] = {0.23899426F, 0.52201147F, 0.23899426F};
    float worstBlendTap = 0.0F;
    for (std::size_t tap = 0; tap < 3U; ++tap) {
        worstBlendTap =
            std::max(worstBlendTap, std::fabs(blendTaps[tap] - packedBlend[tap]));
    }
    std::printf("      blend 核与包里那一份最大差 %.3e\n",
                static_cast<double>(worstBlendTap));
    check(worstBlendTap < 1.0e-7F, "blend 核与模型包里的逐值一致（1e-7 内）");

    // 那条斜坡：前 40 行为 1、第 57 行起为 0、中间十八级单调下降。**与包里那一份
    // 差 1 ulp**（见头文件），所以门槛是 1e-7 而不是逐位。
    const auto ramp = blendRowRamp();
    bool rampShape = ramp[0] == 1.0F && ramp[39] == 1.0F && ramp[57] == 0.0F &&
        ramp[95] == 0.0F;
    for (std::size_t row = 40; row <= 56; ++row) {
        if (!(ramp[row] < ramp[row - 1U])) rampShape = false;
    }
    check(rampShape, "blend 的常量斜坡形状对（40 行 1、十八级、57 行起 0）");
    float worstRamp = 0.0F;
    for (std::size_t row = 40; row <= 56; ++row) {
        const float packed =
            static_cast<float>(57.0 - static_cast<double>(row)) / 18.0F;
        worstRamp = std::max(worstRamp, std::fabs(ramp[row] - packed));
    }
    check(worstRamp < 1.0e-7F, "blend 的常量斜坡与包里那一份在 1e-7 内");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
#endif
}
