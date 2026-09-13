// align_corners 的光流重采样。
//
// 它曾经是 D-7 那条修法（"把四个 `Resize` 切出模型、自己上采样"）的核心件。
// 那条修法没有被采用：D-7 最后是在**导出**那一侧修掉的（四步上采样写成常量矩阵
// 乘，整张图留在 NPU 上），所以产品里没有调用方了。留着是因为它钉住的正是
// `export_ordinary_onnx.py::align_corners_matrix` 那些矩阵必须满足的性质。
// 参见 `docs/validation/behavior-baseline.md` §4.2：`ordinary-fp16.rknn` 的缺陷归因
// 到四个 `mode=linear` / `coordinate_transformation_mode=align_corners` 的 Resize，
// RKNN 把它们指派到 CPU 而编译仍然返回成功。
//
// **这个用例最要紧的一条是它与 `resizeFlow` 不同。** 那个是 half_pixel（Metal 的
// 约定），拿它顶上就等于悄悄换掉模型的语义——而 ROADMAP 一度把代价记成"三个后端都
// 已经有流场重采样"，那句话会把人引到那条路上。

#include <cmath>
#include <limits>
#include <cstdio>
#include <string>
#include <vector>

#include "pano/platforms/host/flow_resample.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::host;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

FlowBuffer makeFlow(std::size_t width, std::size_t height,
                    float (*value)(std::size_t, std::size_t, unsigned)) {
    FlowBuffer flow;
    flow.width = width;
    flow.height = height;
    flow.rowStride = width * 2U;
    flow.values.resize(width * height * 2U);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (unsigned component = 0; component < 2U; ++component) {
                flow.values[(y * width + x) * 2U + component] =
                    value(x, y, component);
            }
        }
    }
    return flow;
}

float rampValue(std::size_t x, std::size_t y, unsigned component) {
    // 逐分量斜率不同：两个分量接反会显出来。
    return component == 0U ? 1.0F + 2.0F * static_cast<float>(x) +
                                 0.5F * static_cast<float>(y)
                           : -3.0F - 0.25F * static_cast<float>(x) +
                                 4.0F * static_cast<float>(y);
}

float bumpValue(std::size_t x, std::size_t y, unsigned component) {
    // **非线性**：线性数据上"两次 2× 等于一次 4×"恰好成立，用线性数据测不出
    // 那条差别。
    const auto fx = static_cast<float>(x);
    const auto fy = static_cast<float>(y);
    return component == 0U ? fx * fx * 0.05F + fy * 0.3F
                           : std::sin(fx * 0.7F) * 3.0F + fy * fy * 0.02F;
}

float at(const FlowBuffer& flow, std::size_t x, std::size_t y,
         unsigned component) {
    return flow.values[(y * flow.width + x) * 2U + component];
}

bool near(float a, float b, float tolerance = 1e-4F) {
    return std::fabs(a - b) <= tolerance * std::max(1.0F, std::fabs(b));
}

}  // namespace

int main() {
    std::printf("align_corners 的光流重采样\n");

    // ---- 定义性质：两端精确落在源的两端 ----
    //
    // 这是 "align_corners" 这个名字的全部含义，也是与 half_pixel 最直接的判据。
    {
        const FlowBuffer source = makeFlow(4U, 3U, rampValue);
        auto out = resizeFlowAlignCorners(source.span(), 8U, 6U);
        check(out.hasValue(),
              "2× 上采样" + (out ? std::string() : "：" + out.error().message()));
        if (out) {
            check(out.value().width == 8U && out.value().height == 6U,
                  "输出尺寸");
            for (unsigned component = 0; component < 2U; ++component) {
                check(near(at(out.value(), 0U, 0U, component),
                           at(source, 0U, 0U, component)),
                      "左上角精确");
                check(near(at(out.value(), 7U, 0U, component),
                           at(source, 3U, 0U, component)),
                      "右上角精确");
                check(near(at(out.value(), 0U, 5U, component),
                           at(source, 0U, 2U, component)),
                      "左下角精确");
                check(near(at(out.value(), 7U, 5U, component),
                           at(source, 3U, 2U, component)),
                      "右下角精确");
            }
            // 非空性：源本身四角各不相同，否则上面八条在常数场上都成立。
            check(at(source, 0U, 0U, 0U) != at(source, 3U, 2U, 0U),
                  "源的四角不同（上面那几条不是空的）");
        }
    }

    // ---- 线性场上处处精确 ----
    //
    // align_corners 的线性插值把一条线性斜坡**精确**重建在每一个输出位置上。
    // half_pixel 做不到——它在两端要外插。
    {
        const FlowBuffer source = makeFlow(5U, 4U, rampValue);
        auto out = resizeFlowAlignCorners(source.span(), 9U, 7U);
        check(out.hasValue(), "线性场的 2× 上采样");
        if (out) {
            bool exact = true;
            for (std::size_t y = 0; y < 7U; ++y) {
                for (std::size_t x = 0; x < 9U; ++x) {
                    const double sx =
                        static_cast<double>(x) * 4.0 / 8.0;
                    const double sy =
                        static_cast<double>(y) * 3.0 / 6.0;
                    for (unsigned component = 0; component < 2U; ++component) {
                        const double want =
                            component == 0U
                                ? 1.0 + 2.0 * sx + 0.5 * sy
                                : -3.0 - 0.25 * sx + 4.0 * sy;
                        if (!near(at(out.value(), x, y, component),
                                  static_cast<float>(want))) {
                            exact = false;
                        }
                    }
                }
            }
            check(exact, "线性场在每个输出位置都精确重建");
        }
    }

    // ---- 与 half_pixel 的 `resizeFlow` **不同** ----
    //
    // 少了这一条，整个用例可能只是把 half_pixel 又实现了一遍。
    {
        const FlowBuffer source = makeFlow(4U, 4U, rampValue);
        auto aligned = resizeFlowAlignCorners(source.span(), 8U, 8U);
        auto halfPixel = resizeFlow(source.span(), 8U, 8U, 1.0F, 1.0F);
        check(aligned.hasValue() && halfPixel.hasValue(), "两种都算得出");
        if (aligned && halfPixel) {
            bool differs = false;
            for (std::size_t index = 0; index < aligned.value().values.size();
                 ++index) {
                if (aligned.value().values[index] !=
                    halfPixel.value().values[index]) {
                    differs = true;
                }
            }
            check(differs, "align_corners 与 half_pixel 的结果不同");
            // **具体在哪里不同：内部位置。**
            //
            // 四个角上两者恰好相同，但理由不同——align_corners 是精确落在端点，
            // half_pixel 是采样位置落到源外之后被**夹取**回端点。所以用角上的值
            // 区分两者是无效的（第一版就是那么写的，那条断言直接红了）。
            // 4→8 时 out(1,0) 的源位置：align_corners 3/7≈0.4286、half_pixel 0.25。
            check(!near(at(aligned.value(), 1U, 0U, 0U),
                        at(halfPixel.value(), 1U, 0U, 0U)),
                  "内部位置上两者不同");
            std::size_t differing = 0;
            for (std::size_t index = 0; index < aligned.value().values.size();
                 ++index) {
                if (aligned.value().values[index] !=
                    halfPixel.value().values[index]) {
                    ++differing;
                }
            }
            // 大部分位置都不同，不是个别舍入差。
            check(differing > aligned.value().values.size() / 2U,
                  "过半的位置都不同（" + std::to_string(differing) + "/" +
                      std::to_string(aligned.value().values.size()) + "）");
        }
    }

    // ---- 尺寸不变时是恒等 ----
    {
        const FlowBuffer source = makeFlow(6U, 5U, bumpValue);
        auto out = resizeFlowAlignCorners(source.span(), 6U, 5U);
        check(out.hasValue(), "同尺寸重采样");
        if (out) {
            check(out.value().values == source.values, "同尺寸时逐位恒等");
        }
    }

    // ---- 两次 2× **不等于**一次 4× ----
    //
    // 坐标映射本身是可组合的（`(W-1)/(4W-1)` 两边都得到），但对已经插值过的场再
    // 插值与对原场插一次不同——除非数据是线性的。**模型里是两次**，所以把它们
    // 合成一次 4× 是另一个计算。
    {
        const FlowBuffer source = makeFlow(8U, 4U, bumpValue);
        auto once = resizeFlowAlignCorners(source.span(), 29U, 13U);
        auto first = resizeFlowAlignCorners(source.span(), 15U, 7U);
        check(once.hasValue() && first.hasValue(), "一次与第一次都算得出");
        if (once && first) {
            auto twice = resizeFlowAlignCorners(first.value().span(), 29U, 13U);
            check(twice.hasValue(), "第二次算得出");
            if (twice) {
                bool differs = false;
                for (std::size_t index = 0; index < once.value().values.size();
                     ++index) {
                    if (once.value().values[index] !=
                        twice.value().values[index]) {
                        differs = true;
                    }
                }
                check(differs, "两次 2× 与一次 4× 的结果不同（非线性场上）");
                // 正向对照：**线性**场上两者相同，说明差别来自插值的复合、
                // 不是坐标映射写错了。
                const FlowBuffer linear = makeFlow(8U, 4U, rampValue);
                auto linearOnce =
                    resizeFlowAlignCorners(linear.span(), 29U, 13U);
                auto linearFirst =
                    resizeFlowAlignCorners(linear.span(), 15U, 7U);
                if (linearOnce && linearFirst) {
                    auto linearTwice = resizeFlowAlignCorners(
                        linearFirst.value().span(), 29U, 13U);
                    if (linearTwice) {
                        bool same = true;
                        for (std::size_t index = 0;
                             index < linearOnce.value().values.size(); ++index) {
                            if (!near(linearOnce.value().values[index],
                                      linearTwice.value().values[index])) {
                                same = false;
                            }
                        }
                        check(same, "线性场上两次 2× 与一次 4× 相同（坐标映射对）");
                    }
                }
            }
        }
    }

    // ---- 单列 / 单行：W_out == 1 时源位置取 0 ----
    {
        const FlowBuffer source = makeFlow(4U, 4U, rampValue);
        auto out = resizeFlowAlignCorners(source.span(), 1U, 1U);
        check(out.hasValue(), "缩到 1×1");
        if (out) {
            check(near(at(out.value(), 0U, 0U, 0U), at(source, 0U, 0U, 0U)) &&
                      near(at(out.value(), 0U, 0U, 1U), at(source, 0U, 0U, 1U)),
                  "1×1 取的是源的第一个样本（ONNX 的规定）");
        }
    }

    // ---- 拒绝 ----
    {
        const FlowBuffer source = makeFlow(4U, 4U, rampValue);
        check(!resizeFlowAlignCorners(source.span(), 0U, 4U), "零宽被拒绝");
        check(!resizeFlowAlignCorners(source.span(), 4U, 0U), "零高被拒绝");
        FlowBuffer poisoned = source;
        poisoned.values[5] = std::numeric_limits<float>::quiet_NaN();
        check(!resizeFlowAlignCorners(poisoned.span(), 8U, 8U),
              "含 NaN 的输入被拒绝");
        // 正向对照：同一份干净输入是接受的。
        check(resizeFlowAlignCorners(source.span(), 8U, 8U).hasValue(),
              "干净输入被接受");
    }

    if (failures == 0) {
        std::printf("  两端精确、线性场精确、与 half_pixel 确实不同\n");
    }
    return failures == 0 ? 0 : 1;
}
