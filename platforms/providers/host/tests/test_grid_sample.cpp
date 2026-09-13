// 归一化坐标的双线性重采样，对着 ONNX 的 `GridSample` 逐值。
//
// **预言器是 onnxruntime，不是 Core ML。** 这个算子的语义写在 ONNX 规范里，而
// MIL 的 `resample`（归一化坐标、xy 序、零填充、双线性）与它是同一个——所以这条
// 用例不需要板子也不需要 Apple。黄金数据由
// `scratchpad` 里那个生成脚本从 onnxruntime 取出来（见 ROADMAP 的 §7.6 第一条）。
//
// 夹具里**故意有越界的采样点**：零填充与夹取的区别只在那里看得见，而 warp 的遮罩
// 正是靠零填充表达无效区。half-pixel 那一组因此有三个整列的零。

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "pano/platforms/host/grid_sample.hpp"

namespace {

using namespace pano;
using pano::platforms::host::GridSampleOptions;
using pano::platforms::host::gridSampleBilinear;
using pano::platforms::host::gridSampleBilinearBatch;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

constexpr std::size_t kChannels = 2;
constexpr std::size_t kHeight = 4;
constexpr std::size_t kWidth = 5;
constexpr std::size_t kOutHeight = 3;
constexpr std::size_t kOutWidth = 3;

const float kSource[] = {
    0.610000f, 0.615900f, 0.030700f, -0.428400f, -0.892100f, -0.233300f,
    -0.183100f, -0.909400f, -0.902500f, 0.998400f, 0.304700f, -0.531000f,
    -0.130100f, 0.948400f, 0.795400f, 0.688500f, -0.215200f, -0.014000f,
    0.353400f, -0.878400f, 0.111200f, -0.457100f, 0.759300f, -0.871600f,
    0.358400f, 0.740200f, -0.545400f, 0.790900f, 0.744400f, -0.963000f,
    0.415000f, -0.997600f, 0.006700f, -0.126700f, -0.593500f, -0.350100f,
    0.612400f, -0.367100f, -0.701900f, 0.397000f};
const float kGrid[] = {
    -1.000000f, -1.000000f, 0.000000f, 0.000000f, 1.000000f, 1.000000f,
    -0.300000f, 0.700000f, 0.250000f, -0.250000f, 1.400000f, 0.200000f,
    -1.200000f, -0.600000f, 0.900000f, 1.300000f, 0.500000f, 0.500000f};
// 以下六组全部来自 onnxruntime：三种填充模式 × 两种 alignCorners。
// **产品用的是 border 与 reflection**（见头文件抬头第 4 条），zeros 是 ONNX 的默认。
const float kZerosHalfPixel[] = {
    0.1525000f, -0.5197500f, -0.2196000f, -0.1914875f, -0.9050875f, 0.0000000f,
    0.0000000f, 0.0000000f, 0.4778000f, 0.0278000f, 0.3988000f, 0.0992500f,
    0.2561201f, 0.7618375f, 0.0000000f, 0.0000000f, 0.0000000f, -0.3352875f};
const float kZerosAlignCorners[] = {
    0.6100000f, -0.5197500f, -0.8784000f, -0.2408840f, -0.7415624f, 0.1671998f,
    0.0624120f, -0.3476221f, 0.7996500f, 0.1112000f, 0.3988000f, 0.3970000f,
    -0.1468158f, 0.6641937f, -0.1334799f, 0.2931600f, 0.0974710f, -0.2705000f};
const float kBorderHalfPixel[] = {
    0.6100000f, -0.5197500f, -0.8784000f, -0.1914875f, -0.9050875f, 0.8157000f,
    0.3570101f, -0.8784000f, 0.4778000f, 0.1112000f, 0.3988000f, 0.3970000f,
    0.2561201f, 0.7618375f, -0.6304500f, 0.2999000f, 0.3970000f, -0.3352875f};
const float kBorderAlignCorners[] = {
    0.6100000f, -0.5197500f, -0.8784000f, -0.2408840f, -0.7415624f, 0.8360000f,
    0.1040200f, -0.6320400f, 0.7996500f, 0.1112000f, 0.3988000f, 0.3970000f,
    -0.1468158f, 0.6641937f, -0.6674000f, 0.4886000f, 0.1772199f, -0.2705000f};
const float kReflectionHalfPixel[] = {
    0.6100000f, -0.5197500f, -0.8784000f, -0.1914875f, -0.9050875f, 0.7895051f,
    0.3570101f, -0.7110202f, 0.4778000f, 0.1112000f, 0.3988000f, 0.3970000f,
    0.2561201f, 0.7618375f, -0.3350200f, 0.2998999f, 0.2979501f, -0.3352875f};
const float kReflectionAlignCorners[] = {
    0.6100000f, -0.5197500f, -0.8784000f, -0.2408840f, -0.7415624f, 0.6297761f,
    0.1170120f, 0.0240778f, 0.7996500f, 0.1112000f, 0.3988000f, 0.3970000f,
    -0.1468158f, 0.6641937f, -0.0954639f, 0.0891279f, -0.1275919f, -0.2705000f};

void compare(const char* label, const float* want, bool alignCorners,
             pano::platforms::host::GridSamplePadding padding) {
    GridSampleOptions options;
    options.alignCorners = alignCorners;
    options.padding = padding;
    auto produced = gridSampleBilinear(kSource, kChannels, kHeight, kWidth, kGrid,
                                       kOutHeight, kOutWidth, options);
    if (!produced) {
        check(false, std::string{label} + "：重采样失败 " +
                         produced.error().message());
        return;
    }
    const std::size_t count = kChannels * kOutHeight * kOutWidth;
    if (produced.value().size() != count) {
        check(false, std::string{label} + "：输出元素数不对");
        return;
    }
    double worst = 0.0;
    std::size_t worstAt = 0;
    for (std::size_t at = 0; at < count; ++at) {
        const double difference = std::abs(
            static_cast<double>(produced.value()[at]) - static_cast<double>(want[at]));
        if (difference > worst) {
            worst = difference;
            worstAt = at;
        }
    }
    std::printf("      %s：最大绝对差 %.3e（第 %zu 个：参照 %.7f 本实现 %.7f）\n",
                label, worst, worstAt, static_cast<double>(want[worstAt]),
                static_cast<double>(produced.value()[worstAt]));
    // 双精度累加、单精度输出，所以门槛就是 float 的分辨率。
    check(worst <= 1e-6, std::string{label} + "：与 ONNX 逐值一致（1e-6 内）");
}

// **零填充不是夹取。** 没有这一条，把越界钳到边缘像素的实现也能过上面两组——
// 那两组里恰好越界的样本都落在暗处。这里显式验一个只有两个邻居在界内的点。
void testZeroPaddingNotClamp() {
    // x = -0.75 → half-pixel 下源坐标 x = ((-0.75+1)*5-1)/2 = 0.125，界内；
    // 取 y = -1.5 让纵向越界：源 y = ((-1.5+1)*4-1)/2 = -1.5，两个邻居都在界外。
    const float grid[] = {-0.75F, -1.5F};
    auto produced = gridSampleBilinear(kSource, kChannels, kHeight, kWidth, grid,
                                       1U, 1U, {});
    check(produced.hasValue(), "纵向完全越界的点算得出来");
    if (!produced) return;
    check(produced.value()[0] == 0.0F && produced.value()[1] == 0.0F,
          "纵向完全越界取零（不是夹到第一行）");

    // 半越界：只有横向的左邻在界外。
    //
    //   x_norm = -1   → 源 x = ((-1+1)*5-1)/2 = -0.5：左邻 -1 **越界**、右邻 0 界内，
    //                   dx = 0.5。
    //   y_norm = -0.6 → 源 y = ((-0.6+1)*4-1)/2 = 0.3：上下邻 0 与 1 都界内，dy = 0.3。
    //
    // 于是结果只剩右列那两个邻居：`(1-dy)*dx*src[0][0] + dy*dx*src[1][0]`。
    // **手算这一步要写出来**：我第一次把 y 算成 -0.7（漏了 `-1` 之后再除 2），于是
    // 期望值错了而实现是对的——那种错法会让人去改一个没坏的 kernel。
    const float half[] = {-1.0F, -0.6F};
    auto partial = gridSampleBilinear(kSource, kChannels, kHeight, kWidth, half,
                                      1U, 1U, {});
    check(partial.hasValue(), "半越界的点算得出来");
    if (!partial) return;
    const double expected = 0.7 * 0.5 * static_cast<double>(kSource[0]) +
                            0.3 * 0.5 * static_cast<double>(kSource[kWidth]);
    std::printf("      半越界：期望 %.7f，得到 %.7f\n", expected,
                static_cast<double>(partial.value()[0]));
    check(std::abs(static_cast<double>(partial.value()[0]) - expected) <= 1e-6,
          "半越界只用界内那两个邻居的权重（左列越界的那两个贡献零）");
}

// 三种填充在同一份夹具上必须给出不同的结果。
void checkModesDiffer() {
    using pano::platforms::host::GridSamplePadding;
    std::vector<std::vector<float>> results;
    for (GridSamplePadding padding : {GridSamplePadding::zeros,
                                      GridSamplePadding::border,
                                      GridSamplePadding::reflection}) {
        GridSampleOptions options;
        options.padding = padding;
        auto produced = gridSampleBilinear(kSource, kChannels, kHeight, kWidth,
                                           kGrid, kOutHeight, kOutWidth, options);
        if (!produced) {
            check(false, "三种模式都算得出来");
            return;
        }
        results.push_back(std::move(produced).value());
    }
    check(results[0] != results[1] && results[1] != results[2] &&
              results[0] != results[2],
          "三种填充模式在这份夹具上互不相同（夹具真的有越界点）");
}

// 批量版必须与逐批调用单张版逐位相同，而且**每一批要用自己的坐标**：三批共用
// 同一份坐标的话，把 coordinates 的批步长写成 0 也能通过。
void testBatch() {
    using pano::platforms::host::GridSamplePadding;
    constexpr std::size_t kBatch = 3;
    std::vector<float> source(kBatch * kChannels * kHeight * kWidth);
    std::vector<float> grid(kBatch * kOutHeight * kOutWidth * 2U);
    for (std::size_t index = 0; index < kBatch; ++index) {
        const float bias = 0.125F * static_cast<float>(index + 1U);
        for (std::size_t at = 0; at < kChannels * kHeight * kWidth; ++at) {
            source[index * kChannels * kHeight * kWidth + at] = kSource[at] + bias;
        }
        for (std::size_t at = 0; at < kOutHeight * kOutWidth * 2U; ++at) {
            // 让三批的坐标真的不同，又都留在会碰到越界的范围里。
            grid[index * kOutHeight * kOutWidth * 2U + at] =
                kGrid[at] * (1.0F - 0.25F * static_cast<float>(index));
        }
    }
    const GridSampleOptions options{true, GridSamplePadding::border};
    std::vector<float> batched(kBatch * kChannels * kOutHeight * kOutWidth, 0.0F);
    const auto status = gridSampleBilinearBatch(
        source, kBatch, kChannels, kHeight, kWidth, grid, kOutHeight, kOutWidth,
        batched, options);
    check(static_cast<bool>(status), "批量版接受合法的形状");
    if (!status) return;

    bool identical = true;
    for (std::size_t index = 0; index < kBatch; ++index) {
        auto single = gridSampleBilinear(
            std::span<const float>{source}.subspan(
                index * kChannels * kHeight * kWidth, kChannels * kHeight * kWidth),
            kChannels, kHeight, kWidth,
            std::span<const float>{grid}.subspan(
                index * kOutHeight * kOutWidth * 2U, kOutHeight * kOutWidth * 2U),
            kOutHeight, kOutWidth, options);
        if (!single) {
            identical = false;
            break;
        }
        const std::size_t stride = kChannels * kOutHeight * kOutWidth;
        for (std::size_t at = 0; at < stride; ++at) {
            if (batched[index * stride + at] != single.value()[at]) identical = false;
        }
    }
    check(identical, "批量版与逐批的单张版逐位相同");

    // 三批的结果互不相同：坐标的批步长写错时这一条会抓到。
    const std::size_t stride = kChannels * kOutHeight * kOutWidth;
    bool differ = false;
    for (std::size_t at = 0; at < stride; ++at) {
        if (batched[at] != batched[stride + at] ||
            batched[stride + at] != batched[2U * stride + at]) {
            differ = true;
        }
    }
    check(differ, "三批的结果互不相同");

    std::vector<float> wrong(stride, 0.0F);
    check(!gridSampleBilinearBatch(source, kBatch, kChannels, kHeight, kWidth,
                                   grid, kOutHeight, kOutWidth, wrong, options),
          "目标缓冲太小被拒绝");
    check(!gridSampleBilinearBatch(source, 0U, kChannels, kHeight, kWidth, grid,
                                   kOutHeight, kOutWidth, batched, options),
          "批为零被拒绝");
}

void testRefusals() {
    check(!gridSampleBilinear(kSource, kChannels, kHeight, kWidth, kGrid, 0U,
                              kOutWidth, {}),
          "输出高度为零被拒绝");
    check(!gridSampleBilinear(kSource, kChannels, kHeight, kWidth,
                              std::span<const float>{kGrid, 4U}, kOutHeight,
                              kOutWidth, {}),
          "坐标元素数不符被拒绝");
    check(!gridSampleBilinear(std::span<const float>{kSource, 7U}, kChannels,
                              kHeight, kWidth, kGrid, kOutHeight, kOutWidth, {}),
          "源元素数不符被拒绝");
}

}  // namespace

int main() {
    std::printf("归一化坐标的双线性重采样，对着 ONNX 的 GridSample\n");
    using pano::platforms::host::GridSamplePadding;
    compare("zeros/half-pixel", kZerosHalfPixel, false, GridSamplePadding::zeros);
    compare("zeros/align_corners", kZerosAlignCorners, true,
            GridSamplePadding::zeros);
    compare("border/half-pixel", kBorderHalfPixel, false,
            GridSamplePadding::border);
    compare("border/align_corners", kBorderAlignCorners, true,
            GridSamplePadding::border);
    compare("reflection/half-pixel", kReflectionHalfPixel, false,
            GridSamplePadding::reflection);
    compare("reflection/align_corners", kReflectionAlignCorners, true,
            GridSamplePadding::reflection);
    // **三种模式必须互不相同**，否则"六组都对"可以由夹具里越界点太温和而平凡满足。
    checkModesDiffer();
    testZeroPaddingNotClamp();
    testBatch();
    testRefusals();
    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
