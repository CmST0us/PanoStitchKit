#include "pano/recipes/studio1211/compensation_alpha.hpp"

#include <algorithm>
#include <cmath>

namespace pano::recipes::studio1211 {

Result<std::vector<float>> createCompensationAlpha(
    const CompensationAlphaOptions& options) {
// 收缩在函数级关闭：下面每一处乘加都保留各自的舍入。
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (options.height == 0 || options.height > 16384 ||
        !std::isfinite(options.extentScale) || options.extentScale <= 0 ||
        !std::isfinite(options.shape) || options.shape < 0 ||
        options.shape > 1 || !std::isfinite(options.exponentStart) ||
        !std::isfinite(options.exponentEnd) || options.exponentStart < 0 ||
        options.exponentEnd < 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿 alpha 参数非法");
    }
    const float scaled = options.extentScale * static_cast<float>(options.height);
    if (!std::isfinite(scaled) || scaled < 1 || scaled > 65536) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿 alpha 的范围非法");
    }
    const auto count = static_cast<std::size_t>(std::ceil(scaled));
    const int transition = static_cast<int>(count) -
        static_cast<int>((1.0F - options.shape) *
                         static_cast<float>(options.height));
    if (transition <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿 alpha 的过渡段为空");
    }

    std::vector<float> out(count);
    const float slope = -(options.exponentStart - options.exponentEnd);
    for (std::size_t i = 0; i < count; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(transition);
        const float base = i < static_cast<std::size_t>(transition) ? t : 1.0F;
        const float exponent =
            std::max(0.0F, std::fma(slope, t, options.exponentStart));
        out[i] = std::pow(base, exponent);
    }

    // 双向指数平滑：正反各走一遍再取平均，避免单向平滑带来的相位偏移。
    auto reversed = out;
    std::reverse(reversed.begin(), reversed.end());
    const float smoothingSize = static_cast<float>(
        std::max(5.0, static_cast<double>((scaled * 20.0F) / 276.0F)));
    const float alpha = std::exp(-1.8971199989318848F / smoothingSize);
    for (std::size_t i = 1; i < count; ++i) {
        reversed[i] = std::fma(alpha, reversed[i - 1] - reversed[i], reversed[i]);
        out[i] = std::fma(alpha, out[i - 1] - out[i], out[i]);
    }
    std::reverse(reversed.begin(), reversed.end());
    for (std::size_t i = 0; i < count; ++i) {
        const float difference = out[i] - reversed[i];
        // 这一步在 double 上做，然后收窄回 float——参考实现如此。
        out[i] = static_cast<float>(
            std::fma(static_cast<double>(difference), 0.5,
                     static_cast<double>(reversed[i])));
    }

    const auto extremes = std::minmax_element(out.begin(), out.end());
    const float minimum = *extremes.first;
    const float maximum = *extremes.second;
    // 常量曲线归一化后全为 0，而不是除以零。
    if (maximum == minimum) {
        std::fill(out.begin(), out.end(), 0.0F);
    } else {
        const float range = maximum - minimum;
        for (float& value : out) value = (value - minimum) / range;
    }
    return out;
}

Result<CompensationAlphaLayout> createCompensationAlphaLayout(
    const CompensationAlphaOptions& options) {
    if (!std::isfinite(options.extentScale) || options.extentScale < 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "补偿布局要求 extent >= 1");
    }
    auto curve = createCompensationAlpha(options);
    if (!curve) return std::move(curve).error();

    const auto extra = static_cast<std::size_t>(std::max(
        0.0F, std::ceil(std::fma(static_cast<float>(options.height),
                                 options.extentScale,
                                 -static_cast<float>(options.height)))));
    // 参考的 initMask 读取 height+extra 项。某些浮点 extent 会让它超过
    // 曲线自身独立取整后的长度；这种情况必须拒绝，而不是截断。
    if (extra + options.height != curve.value().size()) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "该 extent 的取整结果不一致");
    }

    CompensationAlphaOptions secondaryOptions;
    secondaryOptions.height = options.height;
    secondaryOptions.shape = 0.8F;
    secondaryOptions.exponentEnd = 0.02857142873108387F;
    auto secondary = createCompensationAlpha(secondaryOptions);
    if (!secondary) return std::move(secondary).error();

    CompensationAlphaLayout out;
    out.caps[0].assign(curve.value().begin(), curve.value().begin() + extra);
    out.main[0].assign(curve.value().begin() + extra, curve.value().end());
    out.caps[1].assign(out.caps[0].rbegin(), out.caps[0].rend());
    out.main[1].assign(out.main[0].rbegin(), out.main[0].rend());
    out.secondary[0] = std::move(secondary).value();
    out.secondary[1].assign(out.secondary[0].rbegin(),
                            out.secondary[0].rend());
    return out;
}

}  // namespace pano::recipes::studio1211
