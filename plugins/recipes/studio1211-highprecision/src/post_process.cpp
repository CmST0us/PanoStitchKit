#include "pano/recipes/highprecision/post_process.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>

#include "pano/platforms/host/grid_sample.hpp"

namespace pano::recipes::highprecision {
namespace {

using platforms::host::GridSampleOptions;
using platforms::host::GridSamplePadding;
using platforms::host::gridSampleBilinear;

constexpr std::size_t kWidth = kPostLowWidth;
constexpr std::size_t kHeight = kPostLowHeight;
constexpr std::size_t kPlane = kWidth * kHeight;

// 光流沿高度淡化的分界。包里是 `split_sizes = [48, 48]`，斜坡按 1/47 递变。
constexpr std::size_t kFadeRows = 48;

// 腐蚀的结构元。`max_pool` 7×7、步长 1、**valid**（无填充），所以中间结果是
// 90×762，再用最近邻升回 96×768。
constexpr std::size_t kErodeKernel = 7;

// 修补遮罩的核宽与它的 reflect 填充。9 = 2×4+1。
constexpr std::size_t kRepairKernel = 9;
constexpr std::size_t kRepairPad = 4;

// 那一串标量，名字按它们在图里的作用取。**顺序照图**：先减后 clip、先 ×0.5 再
// ×1.2，换成一次 ×0.6 在 float 上不是同一个数。
constexpr float kOverflowHalf = 0.5F;         // _inversed_overflow_mask_edge_y_0
constexpr float kOverflowGain = 1.2F;         // var_472
constexpr float kRepairGain = 1.5F;           // var_572
constexpr float kRepairEpsilon = 0.001F;      // var_575 / var_587
constexpr float kLostRowsCeiling = 100000.0F; // var_523 / var_570
constexpr float kMaskRows = 96.0F;            // var_460_promoted
constexpr float kFlowHalf = 0.5F;             // _inversed_173_y_0 等

// blend 那条常量斜坡的两个数：第 57 行起为零、十八级。
constexpr std::size_t kRampZeroRow = 57;
constexpr std::size_t kRampSteps = 18;

// 归一化的高斯抽头。两个核（σ=1.7 的九抽头、σ=0.8 的三抽头）都由它算，
// 而"它们是高斯"这件事是从包里的核反推出来并量过的，见头文件。
template <std::size_t Taps>
std::array<float, Taps> gaussianTaps(double sigma) {
    std::array<double, Taps> weights{};
    const double center = static_cast<double>(Taps - 1U) / 2.0;
    double total = 0.0;
    for (std::size_t tap = 0; tap < Taps; ++tap) {
        const double offset = static_cast<double>(tap) - center;
        weights[tap] = std::exp(-(offset * offset) / (2.0 * sigma * sigma));
        total += weights[tap];
    }
    std::array<float, Taps> taps{};
    for (std::size_t tap = 0; tap < Taps; ++tap) {
        taps[tap] = static_cast<float>(weights[tap] / total);
    }
    return taps;
}

Error badShape(const char* what) {
    return makeError(domain::kit, ErrorCode::invalidArgument,
                     std::string{"warp 的输入形状不符："} + what);
}

// 节点 0–5：把两条带各清掉一段行。三个通道都清。
void clearRows(std::vector<float>& mask, std::size_t firstRow,
               std::size_t lastRow) {
    for (std::size_t channel = 0; channel < 3U; ++channel) {
        float* plane = mask.data() + channel * kPlane;
        std::fill(plane + firstRow * kWidth, plane + lastRow * kWidth, 0.0F);
    }
}

// 节点 6–15：沿高度淡化光流。`top` 为真时上半按 0→1 递增（下半为 1），
// 为假时下半按 1→0 递减（上半为 1）。斜坡的分母是 47，不是 48。
std::vector<float> fadeFlow(std::span<const float> flow, bool top) {
    std::vector<float> faded(flow.begin(), flow.end());
    const float last = static_cast<float>(kFadeRows - 1U);
    for (std::size_t channel = 0; channel < 2U; ++channel) {
        for (std::size_t row = 0; row < kHeight; ++row) {
            const bool inTop = row < kFadeRows;
            if (inTop != top) continue;
            const std::size_t index = top ? row : row - kFadeRows;
            const float weight = top ? static_cast<float>(index) / last
                                     : 1.0F - static_cast<float>(index) / last;
            float* line = faded.data() + channel * kPlane + row * kWidth;
            for (std::size_t column = 0; column < kWidth; ++column) {
                line[column] *= weight;
            }
        }
    }
    return faded;
}

// 节点 16–28：把光流变成归一化坐标。**运算顺序照图**：
// `mesh = flow * 0.5 + index`，再 `((mesh * (1/(n-1))) * 2) - 1`。
// 归一化用的是 n−1（align_corners 式），而取样那一侧四次用 half-pixel、
// 两次用 align_corners——两者不必一致，图里就是这样。
std::vector<float> buildGrid(std::span<const float> flow) {
    std::vector<float> grid(kPlane * 2U);
    const float inverseX = 1.0F / static_cast<float>(kWidth - 1U);
    const float inverseY = 1.0F / static_cast<float>(kHeight - 1U);
    for (std::size_t row = 0; row < kHeight; ++row) {
        for (std::size_t column = 0; column < kWidth; ++column) {
            const std::size_t at = row * kWidth + column;
            const float meshX =
                flow[at] * kFlowHalf + static_cast<float>(column);
            const float meshY =
                flow[kPlane + at] * kFlowHalf + static_cast<float>(row);
            grid[at * 2U + 0U] = ((meshX * inverseX) * 2.0F) - 1.0F;
            grid[at * 2U + 1U] = ((meshY * inverseY) * 2.0F) - 1.0F;
        }
    }
    return grid;
}

// 节点 29–31 / 45–47：按网格取遮罩，然后 `ceil` + `clip(0,1)`——任何非零覆盖
// 都变成 1。取样是 half-pixel + border。
Result<std::vector<float>> sampleBinaryMask(std::span<const float> mask,
                                           std::span<const float> grid) {
    auto sampled = gridSampleBilinear(mask, 3U, kHeight, kWidth, grid, kHeight,
                                      kWidth,
                                      {false, GridSamplePadding::border});
    if (!sampled) return Result<std::vector<float>>{std::move(sampled).error()};
    auto values = std::move(sampled).value();
    for (float& value : values) {
        value = std::min(std::max(std::ceil(value), 0.0F), 1.0F);
    }
    return values;
}

// 7×7 的腐蚀：`1 − 最近邻升回(maxpool7(1 − x))`。warp 的节点 48–61、
// blend 的节点 0–7 都是这一段。
//
// 三件都会改变结果的细节：
//
//   * `max_pool` 是 **valid** 的，中间只有 90×762，所以边缘 3 行 3 列取不到完整
//     的窗口。
//   * 升回那一步是**非整数比例的最近邻**，而它按**声明的输出尺寸**取源下标
//     （`floor(j · in/out)`），不是按给出的 scale——按 scale 算会在 j=16/32/… 处
//     错一格。
//   * warp 那一处在图里写成 `cast(bool) → logical_not → maxpool → logical_not`，
//     也就是"窗口里有没有零"。**它的输入已经被 ceil+clip 二值化过**，而对 0/1 的
//     输入"窗口里有没有零"与"窗口里的最小值"是同一个数，所以两处共用这一份。
//     blend 那一处的输入是连续的羽化遮罩，用的正是最小值这一层含义。
std::vector<float> minFilterAndUpsample(const std::vector<float>& source,
                                        std::size_t channels) {
    const std::size_t pooledHeight = kHeight - kErodeKernel + 1U;
    const std::size_t pooledWidth = kWidth - kErodeKernel + 1U;
    std::vector<float> pooled(channels * pooledHeight * pooledWidth, 0.0F);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const float* in = source.data() + channel * kPlane;
        float* out = pooled.data() + channel * pooledHeight * pooledWidth;
        for (std::size_t row = 0; row < pooledHeight; ++row) {
            for (std::size_t column = 0; column < pooledWidth; ++column) {
                float smallest = std::numeric_limits<float>::infinity();
                for (std::size_t dy = 0; dy < kErodeKernel; ++dy) {
                    const float* line = in + (row + dy) * kWidth + column;
                    for (std::size_t dx = 0; dx < kErodeKernel; ++dx) {
                        smallest = std::min(smallest, line[dx]);
                    }
                }
                out[row * pooledWidth + column] = smallest;
            }
        }
    }
    std::vector<float> eroded(channels * kPlane, 0.0F);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const float* in = pooled.data() + channel * pooledHeight * pooledWidth;
        float* out = eroded.data() + channel * kPlane;
        for (std::size_t row = 0; row < kHeight; ++row) {
            const std::size_t sourceRow =
                std::min(row * pooledHeight / kHeight, pooledHeight - 1U);
            for (std::size_t column = 0; column < kWidth; ++column) {
                const std::size_t sourceColumn =
                    std::min(column * pooledWidth / kWidth, pooledWidth - 1U);
                out[row * kWidth + column] =
                    in[sourceRow * pooledWidth + sourceColumn];
            }
        }
    }
    return eroded;
}

// 每一列有多少行有效。节点 62–73 与 79–91 都是这件事，只是取的张量不同。
std::vector<float> columnSums(const std::vector<float>& tensor) {
    std::vector<float> sums(kWidth, 0.0F);
    for (std::size_t row = 0; row < kHeight; ++row) {
        const float* line = tensor.data() + row * kWidth;
        for (std::size_t column = 0; column < kWidth; ++column) {
            sums[column] += line[column];
        }
    }
    return sums;
}

// reflect 填充之后的可分离深度卷积。warp 的节点 102–105（9 抽头、填充 4）与
// blend 的节点 15–16（3 抽头、填充 1）都是这一段。
//
// 核可分离且各通道逐位相同（见头文件），所以横竖各一遍；reflect **不复制边缘那
// 一列**，于是填充之后的下标是 `|j|` 与 `2(n−1)−j` 的折返。
std::vector<float> separableBlur(const std::vector<float>& source,
                                std::size_t channels,
                                std::span<const float> taps) {
    const std::size_t pad = (taps.size() - 1U) / 2U;
    std::vector<float> horizontal(source.size(), 0.0F);
    std::vector<float> result(source.size(), 0.0F);
    const auto reflect = [](long long index, long long extent) {
        if (extent == 1) return 0LL;
        const long long period = 2 * (extent - 1);
        long long wrapped = index % period;
        if (wrapped < 0) wrapped += period;
        return wrapped < extent ? wrapped : period - wrapped;
    };
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const float* in = source.data() + channel * kPlane;
        float* mid = horizontal.data() + channel * kPlane;
        for (std::size_t row = 0; row < kHeight; ++row) {
            for (std::size_t column = 0; column < kWidth; ++column) {
                float sum = 0.0F;
                for (std::size_t tap = 0; tap < taps.size(); ++tap) {
                    const auto sourceColumn = reflect(
                        static_cast<long long>(column + tap) -
                            static_cast<long long>(pad),
                        static_cast<long long>(kWidth));
                    sum += taps[tap] *
                           in[row * kWidth + static_cast<std::size_t>(sourceColumn)];
                }
                mid[row * kWidth + column] = sum;
            }
        }
        float* out = result.data() + channel * kPlane;
        for (std::size_t row = 0; row < kHeight; ++row) {
            for (std::size_t column = 0; column < kWidth; ++column) {
                float sum = 0.0F;
                for (std::size_t tap = 0; tap < taps.size(); ++tap) {
                    const auto sourceRow = reflect(
                        static_cast<long long>(row + tap) -
                            static_cast<long long>(pad),
                        static_cast<long long>(kHeight));
                    sum += taps[tap] *
                           mid[static_cast<std::size_t>(sourceRow) * kWidth + column];
                }
                out[row * kWidth + column] = sum;
            }
        }
    }
    return result;
}

// 节点 108–131：把最后 7 列从"右边缘"交叉淡化到"左边第 0 列"，闭合 360° 的缝。
void closeSeam(std::vector<float>& flow) {
    for (std::size_t channel = 0; channel < 2U; ++channel) {
        float* plane = flow.data() + channel * kPlane;
        for (std::size_t row = 0; row < kHeight; ++row) {
            float* line = plane + row * kWidth;
            const float leftmost = line[0];
            // **先把七个值全算出来再写回**：右侧那 7 列既是源也是目标，
            // 边算边写会让后面的列读到已经改过的值。
            std::array<float, kSeamColumns> blended{};
            for (std::size_t index = 0; index < kSeamColumns; ++index) {
                const float toLeft = static_cast<float>(index) /
                    static_cast<float>(kSeamColumns - 1U);
                const float toRight = 1.0F - toLeft;
                blended[index] = toLeft * leftmost +
                    toRight * line[kWidth - kSeamColumns + index];
            }
            for (std::size_t index = 0; index < kSeamColumns; ++index) {
                line[kWidth - kSeamColumns + index] = blended[index];
            }
        }
    }
}

// 一个平面的双线性升采样，**align_corners = true**（`src = j·(in−1)/(out−1)`）。
// warp 的节点 161 与 blend 的节点 17 都是这一段。
std::vector<float> upsampleBilinearPlane(std::span<const float> plane,
                                         std::size_t inWidth,
                                         std::size_t inHeight,
                                         std::size_t outWidth,
                                         std::size_t outHeight) {
    std::vector<float> scaled(outWidth * outHeight, 0.0F);
    const double scaleX = outWidth > 1U
        ? static_cast<double>(inWidth - 1U) / static_cast<double>(outWidth - 1U)
        : 0.0;
    const double scaleY = outHeight > 1U
        ? static_cast<double>(inHeight - 1U) / static_cast<double>(outHeight - 1U)
        : 0.0;
    for (std::size_t row = 0; row < outHeight; ++row) {
        const double y = static_cast<double>(row) * scaleY;
        const auto top = static_cast<std::size_t>(std::floor(y));
        const std::size_t bottom = std::min(top + 1U, inHeight - 1U);
        const double dy = y - static_cast<double>(top);
        for (std::size_t column = 0; column < outWidth; ++column) {
            const double x = static_cast<double>(column) * scaleX;
            const auto left = static_cast<std::size_t>(std::floor(x));
            const std::size_t right = std::min(left + 1U, inWidth - 1U);
            const double dx = x - static_cast<double>(left);
            const double upper = static_cast<double>(plane[top * inWidth + left]) *
                    (1.0 - dx) +
                static_cast<double>(plane[top * inWidth + right]) * dx;
            const double lower =
                static_cast<double>(plane[bottom * inWidth + left]) * (1.0 - dx) +
                static_cast<double>(plane[bottom * inWidth + right]) * dx;
            scaled[row * outWidth + column] =
                static_cast<float>(upper * (1.0 - dy) + lower * dy);
        }
    }
    return scaled;
}

// 节点 160–162：网格是 `[H,W,2]` 交错的，而升采样按平面做——图里也是先
// `stack` 成 `[1,2,96,768]` 再升、再 `transpose` 到 `[1,H,W,2]`。
std::vector<float> upsampleGrid(const std::vector<float>& grid,
                                std::size_t width, std::size_t height) {
    std::vector<float> scaled(width * height * 2U, 0.0F);
    std::vector<float> plane(kPlane);
    for (std::size_t component = 0; component < 2U; ++component) {
        for (std::size_t at = 0; at < kPlane; ++at) {
            plane[at] = grid[at * 2U + component];
        }
        const auto up = upsampleBilinearPlane(plane, kWidth, kHeight, width, height);
        for (std::size_t at = 0; at < up.size(); ++at) {
            scaled[at * 2U + component] = up[at];
        }
    }
    return scaled;
}

}  // namespace

std::array<float, 9> repairKernelTaps() {
    // σ = 1.7，见头文件。归一化之后与包里那一份最大差 7.45e-9。
    return gaussianTaps<9>(1.7);
}

std::array<float, 3> blendKernelTaps() {
    // σ = 0.8，见头文件。重算的 3×3 与包里那一份最大差 2.98e-8。
    return gaussianTaps<3>(0.8);
}

std::array<float, kPostLowHeight> blendRowRamp() {
    // `clamp((57 − r)/18, 0, 1)`。与包里那一份差 1 ulp，见头文件。
    std::array<float, kPostLowHeight> ramp{};
    for (std::size_t row = 0; row < kPostLowHeight; ++row) {
        const double value =
            (static_cast<double>(kRampZeroRow) - static_cast<double>(row)) /
            static_cast<double>(kRampSteps);
        ramp[row] = static_cast<float>(std::min(std::max(value, 0.0), 1.0));
    }
    return ramp;
}

Result<WarpResult> warpPostProcess(const WarpRequest& request) {
    if (request.width == 0U || request.height == 0U) {
        return badShape("全尺寸的宽高必须非零");
    }
    if (request.flowLow00.size() != 2U * kPlane ||
        request.flowLow01.size() != 2U * kPlane) {
        return badShape("光流必须是 [1,2,96,768]");
    }
    if (request.maskLow00.size() != 3U * kPlane ||
        request.maskLow01.size() != 3U * kPlane) {
        return badShape("遮罩必须是 [1,3,96,768]");
    }
    const std::size_t highPlane = request.width * request.height;
    if (request.imageHigh00.size() != 3U * highPlane ||
        request.imageHigh01.size() != 3U * highPlane) {
        return badShape("图像必须是 [1,3,height,width]");
    }

    // 节点 0–5。
    std::vector<float> mask00(request.maskLow00.begin(), request.maskLow00.end());
    std::vector<float> mask01(request.maskLow01.begin(), request.maskLow01.end());
    clearRows(mask00, kMask00ClearFromRow, kHeight);
    clearRows(mask01, 0U, kMask01ClearRows);

    // 节点 6–15。**注意两条带是交叉的**：`flow_3` 来自 `flow_lr_00` 而下半淡出，
    // `flow_1` 来自 `flow_lr_01` 而上半淡入；后面 `flow_3` 配 01 的修补遮罩、
    // `flow_1` 配 00 的。这个交叉是图里的，不是笔误。
    const auto flowFadeBottom = fadeFlow(request.flowLow00, false);
    const auto flowFadeTop = fadeFlow(request.flowLow01, true);

    // 节点 16–47：先用淡化后的光流取一次遮罩并二值化。
    auto binary00 = sampleBinaryMask(mask00, buildGrid(flowFadeTop));
    if (!binary00) return Result<WarpResult>{std::move(binary00).error()};
    auto binary01 = sampleBinaryMask(mask01, buildGrid(flowFadeBottom));
    if (!binary01) return Result<WarpResult>{std::move(binary01).error()};

    // 节点 48–61。
    const auto eroded00 = minFilterAndUpsample(binary00.value(), 3U);
    const auto eroded01 = minFilterAndUpsample(binary01.value(), 3U);

    // 节点 62–78：每列剩下多少行，以及"两条带加起来还差多少行"。
    const auto count00 = columnSums(eroded00);
    const auto count01 = columnSums(eroded01);
    // 节点 79–92：与清零后的原遮罩相比丢了多少行。
    const auto original00 = columnSums(mask00);
    const auto original01 = columnSums(mask01);

    std::vector<float> repairSource00(2U * kPlane, 0.0F);
    std::vector<float> repairSource01(2U * kPlane, 0.0F);
    for (std::size_t column = 0; column < kWidth; ++column) {
        // 节点 74–78 与 93。
        const float overflow =
            std::max((kMaskRows - count01[column]) - count00[column], 0.0F);
        const float numerator = (overflow * kOverflowHalf) * kOverflowGain *
            kRepairGain;
        // 节点 81–85 / 88–92：丢掉的行数，clip 到 [0, 100000]。
        const float lost00 = std::min(
            std::max(original00[column] - count00[column], 0.0F), kLostRowsCeiling);
        const float lost01 = std::min(
            std::max(original01[column] - count01[column], 0.0F), kLostRowsCeiling);
        // 节点 94–101：上界 1，然后 1 − 它。
        const float ratio00 =
            std::min(numerator / (lost00 + kRepairEpsilon), 1.0F);
        const float ratio01 =
            std::min(numerator / (lost01 + kRepairEpsilon), 1.0F);
        for (std::size_t channel = 0; channel < 2U; ++channel) {
            for (std::size_t row = 0; row < kHeight; ++row) {
                const std::size_t at = channel * kPlane + row * kWidth + column;
                repairSource00[at] = 1.0F - ratio00;
                repairSource01[at] = 1.0F - ratio01;
            }
        }
    }
    // 节点 102–105。
    const auto repairTaps = repairKernelTaps();
    const auto repair00 = separableBlur(repairSource00, 2U, repairTaps);
    const auto repair01 = separableBlur(repairSource01, 2U, repairTaps);

    // 节点 106–107：交叉配对，见上。
    std::vector<float> flow00 = flowFadeTop;
    std::vector<float> flow01 = flowFadeBottom;
    for (std::size_t at = 0; at < 2U * kPlane; ++at) {
        flow00[at] *= repair00[at];
        flow01[at] *= repair01[at];
    }
    // 节点 108–131。
    closeSeam(flow00);
    closeSeam(flow01);

    // 节点 132–159。
    const auto grid00 = buildGrid(flow00);
    const auto grid01 = buildGrid(flow01);
    // **最终遮罩不过 ceil**：节点 145 / 159 之后直接就是输出，没有 ceil 与 clip。
    // 前面那两次（节点 29–31 / 45–47）是为了给腐蚀一个二值输入。
    WarpResult result;
    auto plainMask00 = gridSampleBilinear(mask00, 3U, kHeight, kWidth, grid00,
                                          kHeight, kWidth,
                                          {false, GridSamplePadding::border});
    if (!plainMask00) return Result<WarpResult>{std::move(plainMask00).error()};
    auto plainMask01 = gridSampleBilinear(mask01, 3U, kHeight, kWidth, grid01,
                                          kHeight, kWidth,
                                          {false, GridSamplePadding::border});
    if (!plainMask01) return Result<WarpResult>{std::move(plainMask01).error()};
    result.warpedMask00 = std::move(plainMask00).value();
    result.warpedMask01 = std::move(plainMask01).value();

    // 节点 160–167：网格升到全尺寸，再取图。align_corners + reflection。
    const auto highGrid00 = upsampleGrid(grid00, request.width, request.height);
    auto image00 = gridSampleBilinear(
        request.imageHigh00, 3U, request.height, request.width, highGrid00,
        request.height, request.width, {true, GridSamplePadding::reflection});
    if (!image00) return Result<WarpResult>{std::move(image00).error()};
    result.warpedImage00 = std::move(image00).value();

    const auto highGrid01 = upsampleGrid(grid01, request.width, request.height);
    auto image01 = gridSampleBilinear(
        request.imageHigh01, 3U, request.height, request.width, highGrid01,
        request.height, request.width, {true, GridSamplePadding::reflection});
    if (!image01) return Result<WarpResult>{std::move(image01).error()};
    result.warpedImage01 = std::move(image01).value();
    return result;
}

Result<std::vector<float>> blendPostProcess(const BlendRequest& request) {
    if (request.width == 0U || request.height == 0U) {
        return badShape("全尺寸的宽高必须非零");
    }
    if (request.warpedMask00.size() != 3U * kPlane ||
        request.warpedMask01.size() != 3U * kPlane) {
        return badShape("遮罩必须是 [1,3,96,768]");
    }
    const std::size_t highPlane = request.width * request.height;
    if (request.warpedImage00.size() != 3U * highPlane ||
        request.warpedImage01.size() != 3U * highPlane) {
        return badShape("图像必须是 [1,3,height,width]");
    }

    // 节点 0–7：两张遮罩各腐蚀一次。**这里的输入是连续的羽化遮罩**，不是
    // warp 里那种二值的，所以走的是最小值那一层含义。
    const std::vector<float> mask00(request.warpedMask00.begin(),
                                    request.warpedMask00.end());
    const std::vector<float> mask01(request.warpedMask01.begin(),
                                    request.warpedMask01.end());
    const auto eroded00 = minFilterAndUpsample(mask00, 3U);
    const auto eroded01 = minFilterAndUpsample(mask01, 3U);

    // 节点 8–14。**照图的形式写**：节点 13 是 `clip_0 − clip_0·(1−m)`，在
    // 数学上等于 `clip_0·m`，而在 float 里不是同一个数。
    const auto ramp = blendRowRamp();
    std::vector<float> weight(3U * kPlane, 0.0F);
    for (std::size_t channel = 0; channel < 3U; ++channel) {
        for (std::size_t row = 0; row < kHeight; ++row) {
            const float rowWeight = ramp[row];
            for (std::size_t column = 0; column < kWidth; ++column) {
                const std::size_t at = channel * kPlane + row * kWidth + column;
                const float clipped = std::min(
                    std::max(rowWeight + (1.0F - eroded01[at]), 0.0F), 1.0F);
                const float removed = clipped * (1.0F - eroded00[at]);
                weight[at] = std::min(std::max(clipped - removed, 0.0F), 1.0F);
            }
        }
    }

    // 节点 15–16。
    const auto taps = blendKernelTaps();
    const auto blurred = separableBlur(weight, 3U, taps);

    // 节点 17–21：权重升到全尺寸，再按它把两张图混起来。
    std::vector<float> stitched(3U * highPlane, 0.0F);
    for (std::size_t channel = 0; channel < 3U; ++channel) {
        const auto plane = upsampleBilinearPlane(
            std::span<const float>{blurred}.subspan(channel * kPlane, kPlane),
            kWidth, kHeight, request.width, request.height);
        for (std::size_t at = 0; at < highPlane; ++at) {
            const std::size_t index = channel * highPlane + at;
            stitched[index] = request.warpedImage00[index] * plane[at] +
                request.warpedImage01[index] * (1.0F - plane[at]);
        }
    }
    return stitched;
}

}  // namespace pano::recipes::highprecision
