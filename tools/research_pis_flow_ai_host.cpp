#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "panostitchkit/flow.hpp"

namespace {

using panostitchkit::FlowField;
using panostitchkit::Image;
using panostitchkit::PixelFormat;

bool check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "失败: " << message << '\n';
        return false;
    }
    return true;
}

bool near(float actual, float expected, float tolerance = 1.0e-5F) {
    return std::fabs(actual - expected) <= tolerance;
}

FlowField makeFlow(std::size_t width, std::size_t height) {
    FlowField flow;
    flow.width = width;
    flow.height = height;
    flow.row_stride = width * 2;
    flow.values.assign(flow.row_stride * height, 0.0F);
    return flow;
}

FlowField oldSeparableBox(const FlowField& source) {
    FlowField horizontal = source;
    FlowField output = source;
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < source.width; ++x) {
            for (std::size_t c = 0; c < 2; ++c) {
                float sum = 0.0F;
                for (int dx = -2; dx <= 2; ++dx) {
                    const std::size_t sx = static_cast<std::size_t>(
                        std::clamp(
                            static_cast<std::int64_t>(x) + dx,
                            std::int64_t{0},
                            static_cast<std::int64_t>(source.width - 1)));
                    sum += source.values[
                        y * source.row_stride + sx * 2 + c];
                }
                horizontal.values[
                    y * horizontal.row_stride + x * 2 + c] = sum * 0.2F;
            }
        }
    }
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < source.width; ++x) {
            for (std::size_t c = 0; c < 2; ++c) {
                float sum = 0.0F;
                for (int dy = -2; dy <= 2; ++dy) {
                    const std::size_t sy = static_cast<std::size_t>(
                        std::clamp(
                            static_cast<std::int64_t>(y) + dy,
                            std::int64_t{0},
                            static_cast<std::int64_t>(source.height - 1)));
                    sum += horizontal.values[
                        sy * horizontal.row_stride + x * 2 + c];
                }
                output.values[y * output.row_stride + x * 2 + c] =
                    sum * 0.2F;
            }
        }
    }
    return output;
}

bool testFusionMaxFlow() {
    FlowField first = makeFlow(1, 1);
    FlowField second = makeFlow(1, 1);
    first.values = {20.0F, -20.0F};
    second.values = {1.0F, -1.0F};
    auto fused = panostitchkit::fuseDjiPisFlowAiFlows(
        first.view(), second.view());
    return check(fused.ok(), "fusionMaxFlow 返回失败") &&
        check(near(fused.value().values[0], 20.0F),
              "fusionMaxFlow X 未按绝对值较强方向选择") &&
        check(near(fused.value().values[1], -13.5F),
              "fusionMaxFlow Y 未应用 maxclip=7") &&
        check(!near(fused.value().values[0],
                    0.5F * (first.values[0] - second.values[0])),
              "对抗样例没有暴露旧的简单对称融合");
}

bool testProductBox() {
    FlowField impulse = makeFlow(7, 7);
    impulse.values[0] = 1.0F;
    auto filtered = panostitchkit::filterDjiPisFlowAiBox5x5(
        impulse.view());
    if (!check(filtered.ok(), "产品 box filter 返回失败")) {
        return false;
    }
    bool ok = true;
    ok &= check(near(filtered.value().values[0], 9.0F * 0.04F),
                "MPS clamp 边界的角点重复次数错误");
    ok &= check(near(filtered.value().values[
                         2 * filtered.value().row_stride + 2 * 2],
                     0.04F),
                "完整 5x5 卷积的中心覆盖错误");

    FlowField adversarial = makeFlow(9, 7);
    std::uint32_t state = 0x12345678U;
    for (float& value : adversarial.values) {
        state = state * 1664525U + 1013904223U;
        const int exponent = static_cast<int>((state >> 28U) & 7U) - 3;
        const float magnitude = std::pow(10.0F, static_cast<float>(exponent));
        value = (state & 1U) != 0U ? magnitude : -magnitude;
        value += static_cast<float>((state >> 8U) & 0xffU) * 0.001F;
    }
    auto product = panostitchkit::filterDjiPisFlowAiBox5x5(
        adversarial.view());
    if (!check(product.ok(), "对抗 box filter 返回失败")) {
        return false;
    }
    const FlowField old = oldSeparableBox(adversarial);
    bool differs = false;
    for (std::size_t i = 0; i < old.values.size(); ++i) {
        if (old.values[i] != product.value().values[i]) {
            differs = true;
            break;
        }
    }
    ok &= check(differs, "对抗样例没有暴露旧可分离累加顺序差异");
    return ok;
}

bool testEdgeProcess() {
    FlowField input = makeFlow(24, 5);
    for (std::size_t y = 0; y < input.height; ++y) {
        for (std::size_t x = 0; x < input.width; ++x) {
            input.values[y * input.row_stride + x * 2] =
                static_cast<float>(100 * y + x);
            input.values[y * input.row_stride + x * 2 + 1] =
                static_cast<float>(x) * -0.25F;
        }
    }
    auto processed = panostitchkit::processDjiPisFlowAiWrapEdges(
        input.view());
    if (!check(processed.ok(), "edgeProcess 返回失败")) {
        return false;
    }
    bool ok = true;
    for (std::size_t y = 0; y < input.height; ++y) {
        for (std::size_t x = 10; x < 14; ++x) {
            for (std::size_t c = 0; c < 2; ++c) {
                const std::size_t offset = y * input.row_stride + x * 2 + c;
                ok &= check(processed.value().values[offset] ==
                                input.values[offset],
                            "edgeProcess 修改了产品 10 列范围外的数据");
            }
        }
    }
    ok &= check(processed.value().values[0] != input.values[0] ||
                    processed.value().values[(input.width - 1) * 2] !=
                        input.values[(input.width - 1) * 2],
                "对抗样例没有暴露旧实现漏掉的接缝端点处理");
    return ok;
}

bool testFlowThreshold() {
    auto first_result = Image::allocate(2, 100, PixelFormat::rgba8);
    auto second_result = Image::allocate(2, 100, PixelFormat::rgba8);
    if (!first_result || !second_result) {
        return check(false, "threshold 测试图分配失败");
    }
    Image first = std::move(first_result).value();
    Image second = std::move(second_result).value();
    std::fill(first.pixels.begin(), first.pixels.end(), std::uint8_t{255});
    std::fill(second.pixels.begin(), second.pixels.end(), std::uint8_t{255});
    for (std::size_t y = 81; y < 100; ++y) {
        first.pixels[y * first.row_stride + 3] = 0;
    }
    for (std::size_t y = 0; y < 20; ++y) {
        second.pixels[y * second.row_stride + 3] = 0;
    }
    for (std::size_t y = 70; y < 100; ++y) {
        first.pixels[y * first.row_stride + 4 + 3] = 0;
    }
    for (std::size_t y = 0; y < 30; ++y) {
        second.pixels[y * second.row_stride + 4 + 3] = 0;
    }

    auto thresholds = panostitchkit::calculateDjiPisFlowAiThresholds(
        first.view(), second.view());
    if (!check(thresholds.ok(), "calFlowThre 返回失败")) {
        return false;
    }
    constexpr float epsilon = 9.999999974752427e-7F;
    const float half = 7.5F;
    const float expected = std::min(
        half / (1.0F - (80.0F - half) / (100.0F + epsilon)) + epsilon,
        (100.0F + epsilon) * half / (20.0F + half) + epsilon);
    return check(near(thresholds.value()[0], expected, 2.0e-5F),
                 "calFlowThre 的 45 像素几何公式错误") &&
        check(thresholds.value()[1] == 0.0F,
              "重叠小于 45 时 threshold 必须为零");
}

bool testTemporalEma() {
    auto first_image = Image::allocate(1, 8, PixelFormat::rgba8);
    auto second_image = Image::allocate(1, 8, PixelFormat::rgba8);
    if (!first_image || !second_image) {
        return check(false, "EMA motion 图分配失败");
    }
    Image first = std::move(first_image).value();
    Image second = std::move(second_image).value();
    for (std::size_t y = 0; y < 8; ++y) {
        first.pixels[y * first.row_stride + 3] = 255;
        second.pixels[y * second.row_stride + 3] = 255;
    }
    FlowField zero = makeFlow(1, 8);
    panostitchkit::DjiPisFlowAiTemporalState state;
    auto first_frame = panostitchkit::applyDjiPisFlowAiTemporalFilter(
        first.view(), second.view(), zero.view(), &state);
    if (!check(first_frame.ok(), "EMA 首帧返回失败") ||
        !check(state.initialized(), "EMA 首帧没有初始化缓存")) {
        return false;
    }

    FlowField current = makeFlow(1, 8);
    for (std::size_t y = 0; y < 8; ++y) {
        current.values[y * current.row_stride] = 10.0F;
        current.values[y * current.row_stride + 1] = 2.0F;
    }
    auto second_frame = panostitchkit::applyDjiPisFlowAiTemporalFilter(
        first.view(), second.view(), current.view(), &state);
    if (!check(second_frame.ok(), "EMA 第二帧返回失败")) {
        return false;
    }
    return check(near(second_frame.value().values[0], 5.0F),
                 "顶部四分之一区域 EMA cap 应为 0.5") &&
        check(near(second_frame.value().values[3 * current.row_stride], 2.0F),
              "中间区域 EMA cap 应为 0.8") &&
        check(near(second_frame.value().values[
                       3 * current.row_stride + 1],
                   0.4F),
              "EMA 必须以 previous 权重 alpha 融合两个分量");
}

bool testGaussianAndAlpha() {
    auto first_image = Image::allocate(960, 96, PixelFormat::rgba8);
    auto second_image = Image::allocate(960, 96, PixelFormat::rgba8);
    if (!first_image || !second_image) {
        return check(false, "Gaussian alpha 测试图分配失败");
    }
    Image first = std::move(first_image).value();
    Image second = std::move(second_image).value();
    const std::size_t center = 40 * first.row_stride + 480 * 4;
    first.pixels[center] = 255;
    first.pixels[center + 3] = 255;
    second.pixels = first.pixels;
    auto prepared = panostitchkit::prepareDjiPisFlowAiInputs(
        first.view(), second.view(), 4, 4, false);
    if (!check(prepared.ok(), "Gaussian/alpha 预处理返回失败")) {
        return false;
    }
    const Image& model = prepared.value().first_model;
    const std::size_t model_center = 40 * model.row_stride + 480 * 4;
    const std::size_t model_neighbor = model_center + 4;
    bool ok = true;
    ok &= check(model.pixels[model_center + 3] == 255,
                "Gaussian shader 不应模糊中心 alpha");
    ok &= check(model.pixels[model_neighbor + 3] == 0,
                "Gaussian shader 不应把 alpha 扩散到邻居");
    ok &= check(model.pixels[model_neighbor] > 0,
                "Gaussian shader 应把 RGB 扩散到透明邻居");

    auto filter_first = Image::allocate(4, 96, PixelFormat::rgba8);
    auto filter_second = Image::allocate(4, 96, PixelFormat::rgba8);
    if (!filter_first || !filter_second) {
        return check(false, "FilterBgra 测试图分配失败");
    }
    Image filter_l = std::move(filter_first).value();
    Image filter_r = std::move(filter_second).value();
    std::fill(filter_l.pixels.begin(), filter_l.pixels.end(),
              std::uint8_t{255});
    std::fill(filter_r.pixels.begin(), filter_r.pixels.end(),
              std::uint8_t{255});
    auto filtered = panostitchkit::prepareDjiPisFlowAiInputs(
        filter_l.view(), filter_r.view(), 2, 2, true);
    if (!check(filtered.ok(), "FilterBgra 预处理返回失败")) {
        return false;
    }
    const Image& filtered_l = filtered.value().first_model;
    const Image& filtered_r = filtered.value().second_model;
    ok &= check(filtered_l.pixels[76 * filtered_l.row_stride + 3] == 255 &&
                    filtered_l.pixels[77 * filtered_l.row_stride + 3] == 0,
                "FilterBgra 第一张图应只清除底部 19 行") ;
    ok &= check(filtered_r.pixels[19 * filtered_r.row_stride + 3] == 0 &&
                    filtered_r.pixels[20 * filtered_r.row_stride + 3] == 255,
                "FilterBgra 第二张图应清除顶部 20 行");
    return ok;
}

bool testMultilevelDownsample() {
    auto first_image = Image::allocate(64, 480, PixelFormat::rgba8);
    auto second_image = Image::allocate(64, 480, PixelFormat::rgba8);
    if (!first_image || !second_image) {
        return check(false, "多级预处理测试图分配失败");
    }
    Image first = std::move(first_image).value();
    Image second = std::move(second_image).value();
    for (std::size_t y = 0; y < first.height; ++y) {
        for (std::size_t x = 0; x < first.width; ++x) {
            const std::uint8_t value = (y & 1U) == 0U ? 0 : 255;
            for (std::size_t c = 0; c < 3; ++c) {
                first.pixels[y * first.row_stride + x * 4 + c] = value;
                second.pixels[y * second.row_stride + x * 4 + c] = value;
            }
            first.pixels[y * first.row_stride + x * 4 + 3] = 255;
            second.pixels[y * second.row_stride + x * 4 + 3] = 255;
        }
    }
    auto prepared = panostitchkit::prepareDjiPisFlowAiInputs(
        first.view(), second.view(), 2, 2, false);
    if (!check(prepared.ok(), "多级预处理返回失败")) {
        return false;
    }
    const std::uint8_t value = prepared.value().first_model.pixels[0];
    return check(value > 100 && value < 155,
                 "高度比大于 4 时必须先二分，不能直接一次缩放到 96");
}

bool testAiWarpThreshold() {
    auto upper_image = Image::allocate(4, 4, PixelFormat::gray8);
    auto lower_image = Image::allocate(4, 4, PixelFormat::gray8);
    if (!upper_image || !lower_image) {
        return check(false, "AI warp 测试图分配失败");
    }
    Image upper = std::move(upper_image).value();
    Image lower = std::move(lower_image).value();
    for (std::size_t y = 0; y < 4; ++y) {
        for (std::size_t x = 0; x < 4; ++x) {
            upper.pixels[y * upper.row_stride + x] =
                static_cast<std::uint8_t>(20 * y + x);
            lower.pixels[y * lower.row_stride + x] =
                static_cast<std::uint8_t>(100 + 20 * y + x);
        }
    }
    FlowField flow = makeFlow(4, 4);
    for (std::size_t i = 0; i < flow.width * flow.height; ++i) {
        flow.values[i * 2 + 1] = -100.0F;
    }
    const std::vector<float> thresholds(4, 0.0F);
    auto ai = panostitchkit::warpDjiPisFlowAiAlignedPair(
        upper.view(), lower.view(), flow.view(), thresholds);
    auto old = panostitchkit::warpDjiFlowAlignedPair(
        upper.view(), lower.view(), flow.view());
    if (!check(ai.ok(), "AI 专用 warp 返回失败") ||
        !check(old.ok(), "传统 warp 对照返回失败")) {
        return false;
    }
    return check(ai.value().upper.pixels == upper.pixels &&
                     ai.value().lower.pixels == lower.pixels,
                 "threshold=0 应钳制负向垂直流并保持原采样") &&
        check(old.value().upper.pixels != ai.value().upper.pixels ||
                  old.value().lower.pixels != ai.value().lower.pixels,
              "对抗样例没有暴露旧实现误用传统 warp");
}

}  // namespace

int main() {
    bool ok = true;
    ok &= testFusionMaxFlow();
    ok &= testProductBox();
    ok &= testEdgeProcess();
    ok &= testFlowThreshold();
    ok &= testTemporalEma();
    ok &= testGaussianAndAlpha();
    ok &= testMultilevelDownsample();
    ok &= testAiWarpThreshold();
    if (!ok) {
        return EXIT_FAILURE;
    }
    std::cout << "PISFlowAi 宿主链对抗测试通过\n";
    return EXIT_SUCCESS;
}
