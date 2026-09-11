#include "pano/recipes/studio1211/studio_dispatch.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

namespace pano::recipes::studio1211 {

StudioStitchType resolveStitchType(std::int32_t stitchType) noexcept {
    switch (stitchType) {
        case 0: return StudioStitchType::dynamicFlow;
        case 1: return StudioStitchType::simple;
        case 2: return StudioStitchType::equalWeights;
        case 3: return StudioStitchType::aiFlow;
        case 4: return StudioStitchType::equalWeightsWithMask;
        // 5 落到这里：同步两 seam 的 selector 不认识 raw。
        default: return StudioStitchType::simple;
    }
}

StudioStitchType resolveWholeImageStitchType(std::int32_t stitchType) noexcept {
    switch (stitchType) {
        case 0: return StudioStitchType::dynamicFlow;
        case 1: return StudioStitchType::simple;
        case 2: return StudioStitchType::equalWeights;
        case 3: return StudioStitchType::aiFlow;
        case 4: return StudioStitchType::equalWeightsWithMask;
        case 5: return StudioStitchType::raw;
        default: return StudioStitchType::dynamicFlow;
    }
}

StudioDeviceType resolveDeviceType(std::string_view productVersion) noexcept {
    if (productVersion == "10.2.0") return StudioDeviceType::type4;
    if (productVersion == "53.0.0") return StudioDeviceType::type3;
    // 00.1.0、10.1.0 与所有未知字符串都落到构造器的默认 DEVICE_TYPE 2。
    return StudioDeviceType::type2;
}

bool isParallelStitchingEnabled(std::int32_t stitchType,
                                std::string_view productVersion,
                                bool highPrecision, bool enableParallelStitching,
                                std::uint8_t parallelStitchingMask) noexcept {
    if (!enableParallelStitching || highPrecision) return false;

    const bool productAllowed = productVersion == "10.1.0" ||
                                productVersion == "10.2.0" ||
                                productVersion == "00.1.0";
    if (!productAllowed) return false;

    switch (stitchType) {
        case 0: return (parallelStitchingMask & 0x01U) != 0U;
        case 3: return (parallelStitchingMask & 0x02U) != 0U;
        default: return false;
    }
}

namespace {

// 产品 helper 的指令顺序是：乘 0.5、frinta、结果自加、截断。
// 因此它是"最近偶数尺寸，半偶数点**远离零**"，不是 ties-to-even。
// 写成 `2 * lround(v / 2)` 会在半偶数点上差 2。
Result<std::int32_t> nearestEven(float value) {
    if (!std::isfinite(value) || value < 0.0F) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 最近偶数舍入的输入超出 32 位范围");
    }
    const float half = value * 0.5F;
    const float rounded = std::round(half);
    const float doubled = rounded + rounded;
    if (!std::isfinite(doubled) ||
        static_cast<double>(doubled) >
            static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 最近偶数舍入的结果超出 32 位范围");
    }
    return static_cast<std::int32_t>(doubled);
}

Result<std::int32_t> awayFromZero(float value) {
    if (!std::isfinite(value) || value < 0.0F) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 远离零舍入的输入超出 32 位范围");
    }
    const float rounded = std::round(value);
    if (static_cast<double>(rounded) >
        static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 远离零舍入的结果超出 32 位范围");
    }
    return static_cast<std::int32_t>(rounded);
}

// AI 的 inner 尺寸留在 double 上算——它是这条链上唯一一处不先收窄到 float 的。
// 改成 float 会在扫描里的某些比例上解出不同的尺寸（迁移对照的变异实测确认），
// 至于具体在哪些比例上分叉没有测，所以这里不写死条件。
Result<std::int32_t> awayFromZero(double value) {
    if (!std::isfinite(value) || value < 0.0) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 双精度舍入的输入超出 32 位范围");
    }
    const double rounded = std::round(value);
    if (rounded > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 双精度舍入的结果超出 32 位范围");
    }
    return static_cast<std::int32_t>(rounded);
}

Result<std::int32_t> floorToInt(float value) {
    if (!std::isfinite(value) || value < 0.0F) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 向下舍入的输入超出 32 位范围");
    }
    const float floored = std::floor(value);
    if (static_cast<double>(floored) >
        static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 向下舍入的结果超出 32 位范围");
    }
    return static_cast<std::int32_t>(floored);
}

bool positiveRatio(float value) noexcept {
    return std::isfinite(value) && value > 0.0F;
}

}  // namespace

Result<SeamGeometry> calculateSeamGeometry(const SeamGeometryOptions& options) {
    if (!std::isfinite(options.halfSize) || options.halfSize <= 0.0 ||
        !positiveRatio(options.seamOverlapRatio) ||
        !positiveRatio(options.highPrecisionRatio) ||
        !positiveRatio(options.aiCropRatioTop) ||
        !positiveRatio(options.aiCropRatioBottom) ||
        !positiveRatio(options.aiInnerRatio)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "seam 几何要求正的有限半幅尺寸与比例");
    }
    const double widthValue = std::trunc(options.halfSize * 2.0);
    if (widthValue < 1.0 ||
        widthValue >
            static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "seam 宽度超出产品的 32 位尺寸范围");
    }

    SeamGeometry geometry;
    geometry.width = static_cast<std::size_t>(widthValue);

    if (options.highPrecision) {
        const auto heightValue = static_cast<float>(
            options.halfSize * static_cast<double>(options.highPrecisionRatio));
        auto height = nearestEven(heightValue);
        if (!height) return std::move(height).error();
        if (height.value() <= 0) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "高精度 seam 高度舍入后为零");
        }
        geometry.extractedHeight = static_cast<std::size_t>(height.value());
        geometry.coreHeight = geometry.extractedHeight;
        return geometry;
    }

    if (options.stitchType != 3 && options.stitchType != 5) {
        const float doubledRatio = options.seamOverlapRatio * 2.0F;
        const auto heightValue = static_cast<float>(
            options.halfSize * static_cast<double>(doubledRatio));
        auto height = nearestEven(heightValue);
        if (!height) return std::move(height).error();
        if (height.value() <= 0) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "普通 seam 高度舍入后为零");
        }
        geometry.extractedHeight = static_cast<std::size_t>(height.value());
        geometry.coreHeight = geometry.extractedHeight;
        return geometry;
    }

    geometry.usesAiWideHeight = true;
    auto inner = awayFromZero(options.halfSize *
                              static_cast<double>(options.aiInnerRatio));
    if (!inner) return std::move(inner).error();
    if (inner.value() <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI seam 的 inner 尺寸舍入后为零");
    }
    const float cropSum = options.aiCropRatioTop + options.aiCropRatioBottom;
    auto wideIntermediate =
        floorToInt(cropSum * static_cast<float>(inner.value()));
    if (!wideIntermediate) return std::move(wideIntermediate).error();
    if (wideIntermediate.value() <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI seam 的 Hwide 中间尺寸舍入后为零");
    }
    // 先除回比例再乘回去——这一趟看着是恒等，其实**不是**：中间量收窄到 float，
    // 于是最终的 nearestEven 输入与直接用 wideIntermediate 不同。
    const auto wideRatio = static_cast<float>(
        static_cast<double>(wideIntermediate.value()) / options.halfSize);
    const auto wideValue =
        static_cast<float>(options.halfSize * static_cast<double>(wideRatio));
    auto wide = nearestEven(wideValue);
    if (!wide) return std::move(wide).error();
    if (wide.value() <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI seam 的 Hwide 最终舍入后为零");
    }
    geometry.extractedHeight = static_cast<std::size_t>(wide.value());

    const double topTruncated =
        std::trunc(static_cast<double>(options.aiCropRatioTop));
    const double bottomTruncated =
        std::trunc(static_cast<double>(options.aiCropRatioBottom));
    if (topTruncated < 1.0 || bottomTruncated < 1.0 ||
        topTruncated >
            static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        bottomTruncated >
            static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI seam 截断后的 top/bottom 必须是正的 32 位整数");
    }
    const auto top = static_cast<std::int32_t>(topTruncated);
    const auto bottom = static_cast<std::int32_t>(bottomTruncated);
    if (top > std::numeric_limits<std::int32_t>::max() - bottom) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "AI seam 截断后的 top/bottom 之和超出 32 位范围");
    }
    const float factor = 2.0F * static_cast<float>(std::min(top, bottom)) /
                         static_cast<float>(top + bottom);
    auto core = awayFromZero(static_cast<float>(wide.value()) * factor);
    if (!core) return std::move(core).error();
    if (core.value() <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI seam 的内部 H 舍入后为零");
    }
    std::int32_t coreHeight = core.value();
    // 裁切比例不对称时才强制偶数。对称时（factor == 1）**不清最低位**——
    // 清了会让常见的 1:1 配置比产品少一行。
    if (std::abs(factor - 1.0F) > 1.0e-6F) {
        coreHeight &= ~1;
    }
    if (coreHeight <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI seam 强制偶数后的内部 H 为零");
    }
    geometry.coreHeight = static_cast<std::size_t>(coreHeight);
    return geometry;
}

}  // namespace pano::recipes::studio1211
