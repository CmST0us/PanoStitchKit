#include "pano/recipes/studio1211/oq101_configuration.hpp"

#include <limits>
#include <utility>

#include "pano/recipes/studio1211/pano_rect.hpp"
#include "pano/recipes/studio1211/studio_dispatch.hpp"

namespace pano::recipes::studio1211 {
namespace {

// AI 光流的高度是固定的 48 行；宽度由 seam 几何整除得到，不是按比例缩的。
constexpr std::size_t kAiFlowHeight = 48U;
// 高精度那条链的光流几何是另一组固定值，与上面无关。
constexpr std::size_t kHighPrecisionFlowWidth = 768U;
constexpr std::size_t kHighPrecisionFlowHeight = 96U;

bool knownInferenceBackend(Oq101InferenceBackend backend) noexcept {
    switch (backend) {
        case Oq101InferenceBackend::platformDefault:
        case Oq101InferenceBackend::openglEs:
        case Oq101InferenceBackend::openglEsNativeFloat:
        case Oq101InferenceBackend::mnnCpu:
        case Oq101InferenceBackend::mnnVulkan:
        case Oq101InferenceBackend::rknnFp16:
        case Oq101InferenceBackend::rknnInt8:
            return true;
    }
    return false;
}

bool knownComputeBackend(Oq101ComputeBackend backend) noexcept {
    switch (backend) {
        case Oq101ComputeBackend::metal:
        case Oq101ComputeBackend::cpu:
        case Oq101ComputeBackend::openglEs:
            return true;
    }
    return false;
}

// **这两张表是唯一的来源。** `oq101Limits()` 把它们交出去，下面的校验也读它们
// ——字面量各写一遍的话，声明与行为会在某次改动里分叉，而那时两边都"看起来对"。
constexpr std::size_t kSeamWidths[] = {960U, 1920U, 3840U, 7680U};
constexpr std::size_t kHighPrecisionOutputWidths[] = {3840U, 6000U, 7680U};

bool listed(std::span<const std::size_t> values, std::size_t value) noexcept {
    for (std::size_t candidate : values) {
        if (candidate == value) return true;
    }
    return false;
}

}  // namespace

Oq101Limits oq101Limits() noexcept {
    Oq101Limits limits;
    limits.seamWidths = kSeamWidths;
    limits.highPrecisionOutputWidths = kHighPrecisionOutputWidths;
    limits.seamWidthBackend = Oq101ComputeBackend::openglEs;
    limits.seamWidthAllowedWithHighPrecision = false;
    return limits;
}

Status validateOq101Facts(const Oq101MetadataFacts& facts,
                          std::size_t inputWidth, std::size_t inputHeight) {
    // schema 与产品名必须**成对**匹配：只对一个说明素材被改过或拼错了。
    const bool oq101 =
        facts.productSchema == "oq101" && facts.productName == "Osmo 360";
    const bool oq102 =
        facts.productSchema == "oq102" && facts.productName == "Osmo 360 II";
    if (!oq101 && !oq102) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "这条链只接受 oq101 / Osmo 360 或 oq102 / Osmo 360 II");
    }
    if (!facts.hasCalibration || !facts.hasImuFrames || !facts.hasEisTiming) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "元数据缺少 EIS 需要的标定、IMU 或时序字段");
    }
    if (facts.sensorWidth != inputWidth || facts.sensorHeight != inputHeight) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "输入鱼眼尺寸与元数据记录的传感器尺寸不一致");
    }
    return success();
}

Result<Oq101Resolution> resolveOq101Configuration(
    const Oq101Requirements& requested, const Oq101MetadataFacts& facts) {
    if (requested.stitchMode != Oq101StitchMode::traditionalFlow &&
        requested.stitchMode != Oq101StitchMode::aiFlow &&
        requested.stitchMode != Oq101StitchMode::highPrecision) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "拼接模式枚举值无效");
    }
    if (!knownInferenceBackend(requested.inferenceBackend)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "推理后端枚举值无效");
    }
    // 显式选推理后端只对内部 AI-flow 有意义；传统链没有模型，
    // 高精度则由自己的配方选三个模型。
    if (requested.inferenceBackend != Oq101InferenceBackend::platformDefault &&
        requested.stitchMode != Oq101StitchMode::aiFlow) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "显式推理后端只能用在普通 AI 链上");
    }
    if ((requested.inferenceBackend == Oq101InferenceBackend::mnnCpu ||
         requested.inferenceBackend == Oq101InferenceBackend::mnnVulkan) &&
        requested.mnnModel.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "MNN 推理需要显式给出模型路径");
    }
    if ((requested.inferenceBackend == Oq101InferenceBackend::rknnFp16 ||
         requested.inferenceBackend == Oq101InferenceBackend::rknnInt8) &&
        requested.rknnModel.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "RKNN 推理需要显式给出模型路径");
    }
    if (!knownComputeBackend(requested.computeBackend)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "计算后端枚举值无效");
    }
    if (requested.inputWidth == 0U || requested.inputHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "单颗鱼眼的输入宽高必须非零");
    }
    // 只给一项输出尺寸多半是漏填，不是想要某种默认。
    if ((requested.outputWidth == 0U) != (requested.outputHeight == 0U)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "输出宽高必须同时省略或同时给出");
    }
    if (requested.resourceRoot.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "拼接需要显式给出算法资源根");
    }

    Oq101Resolution resolved;
    resolved.requirements = requested;
    if (resolved.requirements.outputWidth == 0U) {
        if (resolved.requirements.inputWidth >
            std::numeric_limits<std::size_t>::max() / 2U) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "默认输出宽度计算溢出");
        }
        resolved.requirements.outputWidth = resolved.requirements.inputWidth * 2U;
        resolved.requirements.outputHeight = resolved.requirements.inputHeight;
    }
    if (resolved.requirements.outputHeight >
            std::numeric_limits<std::size_t>::max() / 2U ||
        resolved.requirements.outputWidth !=
            resolved.requirements.outputHeight * 2U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "正式全景输出必须严格是 2:1");
    }
    const bool highPrecision = resolved.requirements.stitchMode ==
        Oq101StitchMode::highPrecision;
    const bool traditionalFlow = resolved.requirements.stitchMode ==
        Oq101StitchMode::traditionalFlow;
    if (requested.fisheyeSize &&
        (!traditionalFlow || requested.computeBackend != Oq101ComputeBackend::openglEs ||
         requested.inputWidth != requested.inputHeight ||
         requested.fisheyeSize < 256 || requested.fisheyeSize > requested.inputWidth ||
         requested.fisheyeSize > 8192 || requested.seamWidth != 0)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "Fish-eye resizing requires ordinary GLES, square source, size 256..min(source,8192), and no seam-width override");
    }
    if (resolved.requirements.inputHeight >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "输入高度超出 Cylinder EffectControl 的表示范围");
    }

    if (Status valid = validateOq101Facts(facts, resolved.requirements.inputWidth,
                                          resolved.requirements.inputHeight);
        !valid) {
        return std::move(valid).error();
    }

    // 降低重叠区分辨率只在 GLES 的普通链上开放，且只接受四个取值。
    const Oq101Limits limits = oq101Limits();
    if (requested.seamWidth != 0U &&
        (requested.computeBackend != limits.seamWidthBackend ||
        (requested.stitchMode == Oq101StitchMode::highPrecision &&
          !limits.seamWidthAllowedWithHighPrecision) ||
         !listed(limits.seamWidths, requested.seamWidth))) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "显式重叠宽度只支持普通 GLES 链的 960/1920/3840/7680");
    }
    // seam 的投影宽度跟着**单眼输入宽**，不跟着输出视口。
    const double seamHalfSize =
        requested.seamWidth != 0U
            ? static_cast<double>(requested.seamWidth) / 2.0
            : static_cast<double>(requested.fisheyeSize ? requested.fisheyeSize
                                                       : resolved.requirements.inputWidth);

    if (highPrecision &&
        !listed(limits.highPrecisionOutputWidths,
                resolved.requirements.outputWidth)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "高精度只支持 3840 / 6000 / 7680 三种全景宽度");
    }

    SeamGeometryOptions geometryOptions;
    geometryOptions.halfSize = seamHalfSize;
    geometryOptions.stitchType =
        traditionalFlow ? 0 : 3;
    geometryOptions.highPrecision = highPrecision;
    geometryOptions.aiCropRatioTop = 1.0F;
    geometryOptions.aiCropRatioBottom = 1.0F;
    auto geometry = calculateSeamGeometry(geometryOptions);
    // 解出来的几何必须与目标咬合：宽度对得上、高度非零、不超过半幅。
    // AI wide seam 另外要求 core 与 extracted 相同（当前是对称裁切）。
    if (!geometry) return std::move(geometry).error();
    if (geometry.value().width !=
            static_cast<std::size_t>(seamHalfSize * 2.0) ||
        geometry.value().extractedHeight == 0U ||
        geometry.value().extractedHeight > geometry.value().width / 2U ||
        (!traditionalFlow &&
         geometry.value().coreHeight != geometry.value().extractedHeight)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "解出的 seam 几何与目标全景不咬合");
    }
    if (!highPrecision && !traditionalFlow &&
        (geometry.value().width >
             std::numeric_limits<std::size_t>::max() / kAiFlowHeight ||
         (geometry.value().width * kAiFlowHeight) %
                 geometry.value().coreHeight !=
             0U)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "AI 光流宽度不能由 seam 几何整除得到");
    }

    Oq101Configuration& configuration = resolved.configuration;
    configuration.inputWidth = resolved.requirements.inputWidth;
    configuration.inputHeight = resolved.requirements.inputHeight;
    configuration.outputWidth = resolved.requirements.outputWidth;
    configuration.outputHeight = resolved.requirements.outputHeight;
    // 固定值，与最终全景尺寸无关。
    configuration.cylinderWidth = 3840U;
    configuration.cylinderHeight = 2160U;
    configuration.meshWidth = kDjiStudio101PanoRectGridWidth1145;
    configuration.meshHeight = kDjiStudio101PanoRectGridHeight1145;
    configuration.seamWidth = geometry.value().width;
    configuration.seamHeight = geometry.value().extractedHeight;
    configuration.seamFirstRow =
        (configuration.seamWidth / 2U - configuration.seamHeight) / 2U;
    configuration.flowWidth =
        configuration.seamWidth * kAiFlowHeight / configuration.seamHeight;
    configuration.flowHeight = kAiFlowHeight;
    configuration.highPrecision = highPrecision;
    configuration.traditionalFlow = traditionalFlow;
    if (configuration.highPrecision) {
        // 高精度那条链的光流几何是另一组固定值，不由 seam 推导。
        configuration.flowWidth = kHighPrecisionFlowWidth;
        configuration.flowHeight = kHighPrecisionFlowHeight;
    } else if (configuration.traditionalFlow) {
        // PISFlowAB 的最细网格高度是 30（DEVICE_TYPE 2 / OQ101）。
        // 产品 kernel 自己会重建金字塔，这里只保留可诊断的几何事实。
        configuration.flowHeight = 30U;
        configuration.flowWidth =
            configuration.seamWidth * configuration.flowHeight /
            configuration.seamHeight;
    }
    configuration.computeBackend = resolved.requirements.computeBackend;
    configuration.inferenceBackend = resolved.requirements.inferenceBackend;
    return resolved;
}

}  // namespace pano::recipes::studio1211
