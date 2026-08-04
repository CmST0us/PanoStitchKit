// PISFlowAi_Sep 正式 runtime Host 的本地契约、SG 四组合与 reset 负向复核工具。

#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/stitcher.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using panostitchkit::ConstImageView;
using panostitchkit::BlendMode;
using panostitchkit::BlendOptions;
using panostitchkit::DjiPisFlowAiSepFrameOptions;
using panostitchkit::DjiPisFlowAiSepGammaImage;
using panostitchkit::DjiPisFlowAiSepHost;
using panostitchkit::DjiPisFlowAiSepOptions;
using panostitchkit::ErrorCode;
using panostitchkit::PixelFormat;
using panostitchkit::Rgba16Image;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= data[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::vector<std::uint8_t> makeFixture(std::size_t width,
                                      std::size_t height,
                                      bool upper,
                                      int frame,
                                      std::size_t stride) {
    std::vector<std::uint8_t> bytes(stride * height, 0x5aU);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t offset = y * stride + x * 4U;
            if (upper) {
                bytes[offset] = static_cast<std::uint8_t>(
                    17U + (x * 13U + y * 3U + frame * 7U) % 181U);
                bytes[offset + 1U] = static_cast<std::uint8_t>(
                    29U + (x * 5U + y * 11U + frame * 3U) % 173U);
                bytes[offset + 2U] = static_cast<std::uint8_t>(
                    41U + (x * 7U + y * 17U + frame * 5U) % 157U);
            } else {
                bytes[offset] = static_cast<std::uint8_t>(
                    231U - (x * 3U + y * 19U + frame * 5U) % 181U);
                bytes[offset + 1U] = static_cast<std::uint8_t>(
                    219U - (x * 17U + y * 5U + frame * 7U) % 173U);
                bytes[offset + 2U] = static_cast<std::uint8_t>(
                    207U - (x * 11U + y * 7U + frame * 3U) % 157U);
            }
            bytes[offset + 3U] = 255U;
        }
    }
    return bytes;
}

Rgba16Image promoteToRgba16(ConstImageView source) {
    auto allocated = Rgba16Image::allocate(source.width, source.height);
    require(allocated.ok(), allocated.status().message.c_str());
    Rgba16Image output = std::move(allocated).value();
    for (std::size_t y = 0U; y < source.height; ++y) {
        const std::uint8_t* input = source.data + y * source.row_stride;
        std::uint16_t* destination = output.pixels.data() +
            y * source.width * 4U;
        for (std::size_t x = 0U; x < source.width; ++x) {
            const std::size_t offset = x * 4U;
            const std::size_t red = source.format == PixelFormat::bgra8
                ? offset + 2U : offset;
            const std::size_t blue = source.format == PixelFormat::bgra8
                ? offset : offset + 2U;
            destination[offset] =
                static_cast<std::uint16_t>(input[red]) * 257U;
            destination[offset + 1U] =
                static_cast<std::uint16_t>(input[offset + 1U]) * 257U;
            destination[offset + 2U] =
                static_cast<std::uint16_t>(input[blue]) * 257U;
            destination[offset + 3U] =
                static_cast<std::uint16_t>(input[offset + 3U]) * 257U;
        }
    }
    return output;
}

std::uint8_t narrow16(std::uint16_t value) {
    return static_cast<std::uint8_t>(
        (static_cast<std::uint32_t>(value) + 128U) / 257U);
}

DjiPisFlowAiSepGammaImage makeGamma() {
    DjiPisFlowAiSepGammaImage gamma;
    gamma.width = 789U;
    gamma.height = 394U;
    gamma.row_stride = gamma.width * 8U;
    gamma.pixels.resize(gamma.width * gamma.height * 4U);
    for (std::size_t index = 0; index < gamma.pixels.size(); ++index) {
        // 只需固定 binary16 位模式；普通 AI Sep 不解引用 gamma。
        gamma.pixels[index] = static_cast<std::uint16_t>(
            (index * 37U + 0x3555U) & 0xffffU);
    }
    return gamma;
}

DjiPisFlowAiSepOptions makeOptions(const std::string& product,
                                   PixelFormat format) {
    const std::string frameworks =
        "/Applications/DJI Studio.app/Contents/Frameworks/";
    DjiPisFlowAiSepOptions options;
    options.paths.dual_stitcher_library =
        frameworks + "DualStitcher.framework/Versions/A/DualStitcher";
    options.paths.openmcv_library =
        frameworks + "openmcv2.framework/openmcv2";
    options.paths.ml_fis_library = frameworks + "ml_fis.framework/ml_fis";
    options.paths.mnn_library = frameworks + "libMNN.3.1.2.dylib";
    options.paths.dinfer_library = frameworks + "libdInfer.dylib";
    options.paths.default_metallib =
        frameworks +
        "DualStitcher.framework/Versions/A/Resources/default.metallib";
    options.paths.model_root =
        frameworks +
        "DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/"
        "case_00/ai_stitcher_model";
    options.product_version = product;
    options.seam_width = 960U;
    options.seam_height_wide = 96U;
    options.pixel_format = format;
    return options;
}

struct CaseResult {
    std::uint64_t output_hash = 0U;
    std::uint64_t flow_hash = 0U;
    std::array<float, 2> flow_min{};
    std::array<float, 2> flow_max{};
    std::uint64_t threshold_hash = 0U;
    std::uint64_t image_l_boundary_hash = 0U;
    std::uint64_t image_r_boundary_hash = 0U;
    std::uint64_t seam_hash = 0U;
    std::uint64_t rgba16_replay_hash = 0U;
    std::size_t rgba16_mismatch_count = 0U;
    unsigned rgba16_max_delta = 0U;
    std::int32_t cpst_ext_alpha_h = 0;
    std::int32_t cpst_edge_ext_alpha_h = 0;
    bool has_gamma = false;
    std::uint64_t gamma_hash = 0U;
};

CaseResult runFirstFrame(const DjiPisFlowAiSepOptions& options,
                         bool enable_sg,
                         const DjiPisFlowAiSepGammaImage* gamma,
                         bool compensate = false) {
    constexpr std::size_t kStride = 960U * 4U + 32U;
    const auto upper = makeFixture(960U, 96U, true, 0, kStride);
    const auto lower = makeFixture(960U, 96U, false, 0, kStride);
    const ConstImageView upper_view{
        upper.data(), 960U, 96U, kStride, options.pixel_format};
    const ConstImageView lower_view{
        lower.data(), 960U, 96U, kStride, options.pixel_format};

    DjiPisFlowAiSepHost host;
    const auto initialized = host.initialize(options);
    require(initialized.ok(), initialized.message.c_str());
    require(host.seamWidth() == 960U && host.seamHeightWide() == 96U &&
                host.coreSeamHeight() == 96U && host.flowWidth() == 480U &&
                host.flowHeight() == 48U,
            "Host 默认 AI flow/core seam getter 不一致");
    require(host.cropRatioTop() == 1.0F &&
                host.cropRatioBottom() == 1.0F &&
                host.formalUseDInfer() == options.use_dinfer &&
                host.lowLevelColorAdjust() ==
                    options.low_level_color_adjust,
            "Host 正式 setup getter 不一致");

    DjiPisFlowAiSepFrameOptions frame;
    frame.enable_sun_glare = enable_sg;
    frame.compensate = compensate;
    const auto gamma_view = gamma != nullptr ? gamma->view()
                                             : panostitchkit::DjiPisFlowAiSepGammaView{};
    if (gamma != nullptr) frame.sun_glare_gamma = &gamma_view;
    auto result = host.stitch(upper_view, lower_view, frame);
    require(result.ok(), result.status().message.c_str());
    require(result.value().blended.width == 960U &&
                result.value().blended.height == 96U &&
                result.value().core_seam_height == 96U &&
                result.value().flow_width == 480U &&
                result.value().flow_height == 48U,
            "Host 首帧结果几何不一致");
    const auto& geometry = result.value().internal_flow;
    require((compensate
                 ? result.value().has_compensated_replay &&
                       result.value().compensation_replay.valid &&
                       result.value().has_cylinder_cpst &&
                       result.value().cylinder_cpst.validate().ok() &&
                       result.value().cylinder_cpst.factor_width == 960U
                 : result.value().has_replay_geometry) &&
                geometry.alignment_grid.width == 480U &&
                geometry.alignment_grid.height == 48U &&
                geometry.alignment_grid.row_stride == 480U * 2U &&
                geometry.alignment_grid.values.size() == 480U * 48U * 2U &&
                geometry.computation_width == 480U &&
                geometry.computation_height == 48U &&
                geometry.flow_thresholds.size() == 960U &&
                result.value().warped_boundaries.imageL_last_valid_row.size() ==
                    960U &&
                result.value().warped_boundaries.imageR_first_valid_row.size() ==
                    960U &&
                result.value().blend_seam_y.size() == 960U,
            "Host 首帧私有重放几何不一致");

    CaseResult output;
    if (compensate) {
        output.cpst_ext_alpha_h =
            result.value().cylinder_cpst.ext_alpha_h;
        output.cpst_edge_ext_alpha_h =
            result.value().cylinder_cpst.edge_ext_alpha_h;
    }
    output.output_hash = fnv1a64(result.value().blended.pixels.data(),
                                 result.value().blended.pixels.size());
    output.flow_hash = fnv1a64(
        reinterpret_cast<const std::uint8_t*>(
            geometry.alignment_grid.values.data()),
        geometry.alignment_grid.values.size() * sizeof(float));
    for (std::size_t channel = 0; channel < 2U; ++channel) {
        output.flow_min[channel] = geometry.alignment_grid.values[channel];
        output.flow_max[channel] = geometry.alignment_grid.values[channel];
    }
    bool private_flow_nonzero = false;
    for (std::size_t index = 0;
         index < geometry.alignment_grid.values.size(); index += 2U) {
        for (std::size_t channel = 0; channel < 2U; ++channel) {
            const float value =
                geometry.alignment_grid.values[index + channel];
            require(std::isfinite(value), "Host 首帧 flow 包含非有限值");
            private_flow_nonzero = private_flow_nonzero || value != 0.0F;
            output.flow_min[channel] =
                std::min(output.flow_min[channel], value);
            output.flow_max[channel] =
                std::max(output.flow_max[channel], value);
        }
    }
    require(private_flow_nonzero, "Host 首帧私有 flow 意外全零");

    output.threshold_hash = fnv1a64(
        reinterpret_cast<const std::uint8_t*>(
            geometry.flow_thresholds.data()),
        geometry.flow_thresholds.size() * sizeof(float));
    output.image_l_boundary_hash = fnv1a64(
        reinterpret_cast<const std::uint8_t*>(
            result.value().warped_boundaries.imageL_last_valid_row.data()),
        960U * sizeof(std::int32_t));
    output.image_r_boundary_hash = fnv1a64(
        reinterpret_cast<const std::uint8_t*>(
            result.value().warped_boundaries.imageR_first_valid_row.data()),
        960U * sizeof(std::int32_t));
    output.seam_hash = fnv1a64(
        reinterpret_cast<const std::uint8_t*>(
            result.value().blend_seam_y.data()),
        960U * sizeof(std::int32_t));
    for (std::size_t x = 0U; x < 960U; ++x) {
        require(std::isfinite(geometry.flow_thresholds[x]) &&
                    geometry.flow_thresholds[x] >= 0.0F &&
                    result.value().warped_boundaries
                            .imageL_last_valid_row[x] >= 0 &&
                    result.value().warped_boundaries
                            .imageL_last_valid_row[x] <= 95 &&
                    result.value().warped_boundaries
                            .imageR_first_valid_row[x] >= 0 &&
                    result.value().warped_boundaries
                            .imageR_first_valid_row[x] <= 96 &&
                    result.value().blend_seam_y[x] >= 0 &&
                    result.value().blend_seam_y[x] <= 95,
                "Host 首帧逐列私有几何越界");
    }

    // 以同一私有 RG flow/threshold/boundary/seam 驱动无 8 位中间量的
    // RGBA16 warp + SeamLinear；再缩窄到输入物理格式，量化差异单独报告。
    Rgba16Image upper16 = promoteToRgba16(upper_view);
    Rgba16Image lower16 = promoteToRgba16(lower_view);
    auto warped16 = panostitchkit::warpDjiPisFlowAiAlignedPairRgba16(
        upper16.view(), lower16.view(), geometry);
    require(warped16.ok(), warped16.status().message.c_str());
    BlendOptions blend;
    blend.mode = BlendMode::seam_linear;
    blend.seam_y = result.value().blend_seam_y;
    auto replay16 = [&]() {
        if (compensate) {
            return panostitchkit::blendDjiPisFlowAiSepCompensatedRgba16(
                warped16.value().upper.view(),
                warped16.value().lower.view(),
                result.value().warped_boundaries,
                result.value().blend_seam_y,
                result.value().compensation_replay,
                2);
        }
        return panostitchkit::blendDjiWarpedPanoramaRgba16(
            warped16.value().upper.view(),
            warped16.value().lower.view(),
            result.value().warped_boundaries,
            blend);
    }();
    require(replay16.ok(), replay16.status().message.c_str());
    std::vector<std::uint8_t> replay8(960U * 96U * 4U);
    for (std::size_t index = 0U; index < 960U * 96U; ++index) {
        const std::size_t offset = index * 4U;
        const std::uint16_t* rgba16 =
            replay16.value().pixels.data() + offset;
        std::uint8_t* physical = replay8.data() + offset;
        if (options.pixel_format == PixelFormat::bgra8) {
            physical[0] = narrow16(rgba16[2]);
            physical[1] = narrow16(rgba16[1]);
            physical[2] = narrow16(rgba16[0]);
        } else {
            physical[0] = narrow16(rgba16[0]);
            physical[1] = narrow16(rgba16[1]);
            physical[2] = narrow16(rgba16[2]);
        }
        physical[3] = narrow16(rgba16[3]);
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            const unsigned actual =
                result.value().blended.pixels[offset + channel];
            const unsigned replayed = physical[channel];
            const unsigned delta = actual > replayed
                ? actual - replayed : replayed - actual;
            output.rgba16_max_delta =
                std::max(output.rgba16_max_delta, delta);
            if (delta != 0U) ++output.rgba16_mismatch_count;
        }
    }
    output.rgba16_replay_hash = fnv1a64(replay8.data(), replay8.size());
    require(output.rgba16_max_delta <= 1U,
            "私有几何驱动的 RGBA16 重放与产品输出相差超过 1 个 8 位码值");
    output.has_gamma = result.value().sun_glare_gamma.has_value();
    if (output.has_gamma) {
        const auto& returned = *result.value().sun_glare_gamma;
        output.gamma_hash = fnv1a64(
            reinterpret_cast<const std::uint8_t*>(returned.pixels.data()),
            returned.pixels.size() * sizeof(std::uint16_t));
    }
    return output;
}

}  // 命名空间

int main(int argc, char** argv) {
    try {
        std::string product = "10.1.0";
        std::string backend = "studio";
        bool rgba = false;
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--backend" && index + 1 < argc) {
                backend = argv[++index];
            } else if (argument.rfind("--backend=", 0U) == 0U) {
                backend = argument.substr(std::string("--backend=").size());
            } else if (argument == "rgba" || argument == "--format=rgba") {
                rgba = true;
            } else if (argument == "bgra" || argument == "--format=bgra") {
                rgba = false;
            } else if (argument == "--product" && index + 1 < argc) {
                product = argv[++index];
            } else if (argument.rfind("--product=", 0U) == 0U) {
                product = argument.substr(std::string("--product=").size());
            } else if (!argument.empty() && argument.front() != '-') {
                // 保留旧的 `10.1.0 bgra` 研究调用格式。
                product = argument;
            } else {
                throw std::runtime_error("未知参数: " + argument);
            }
        }
        require(backend == "studio" || backend == "mnn",
                "--backend 只接受 studio 或 mnn");
        const PixelFormat format = rgba ? PixelFormat::rgba8
                                        : PixelFormat::bgra8;
        DjiPisFlowAiSepOptions options = makeOptions(product, format);
        options.use_dinfer = backend == "studio";

        DjiPisFlowAiSepOptions rejected = options;
        rejected.product_version = "53.0.0";
        auto status =
            panostitchkit::validateDjiPisFlowAiSep1145Resources(rejected);
        require(!status.ok() && status.code == ErrorCode::unsupported,
                "Host 未拒绝会进入 PISFlowAiAB_Sep 的 53.0.0");
        rejected.product_version = "unknown.product";
        status = panostitchkit::validateDjiPisFlowAiSep1145Resources(rejected);
        require(!status.ok() && status.code == ErrorCode::unsupported,
                "Host 未拒绝未知 product");
        rejected = options;
        rejected.paths.dual_stitcher_library = "relative/DualStitcher";
        status = panostitchkit::validateDjiPisFlowAiSep1145Resources(rejected);
        require(!status.ok() && status.code == ErrorCode::invalid_argument,
                "Host 未拒绝相对 framework 路径");

        DjiPisFlowAiSepGammaImage gamma = makeGamma();
        const std::uint64_t source_gamma_hash = fnv1a64(
            reinterpret_cast<const std::uint8_t*>(gamma.pixels.data()),
            gamma.pixels.size() * sizeof(std::uint16_t));
        const CaseResult disabled_nil = runFirstFrame(options, false, nullptr);
        const CaseResult enabled_nil = runFirstFrame(options, true, nullptr);
        const CaseResult disabled_gamma = runFirstFrame(options, false, &gamma);
        const CaseResult enabled_gamma = runFirstFrame(options, true, &gamma);
        DjiPisFlowAiSepOptions compensated_options = options;
        compensated_options.low_level_color_adjust = true;
        const CaseResult compensated = runFirstFrame(
            compensated_options, false, nullptr, true);
        require(disabled_nil.output_hash == enabled_nil.output_hash &&
                    disabled_nil.output_hash == disabled_gamma.output_hash &&
                    disabled_nil.output_hash == enabled_gamma.output_hash,
                "普通 PISFlowAi_Sep SG 四组合首帧输出不一致");
        require(disabled_nil.flow_hash == enabled_nil.flow_hash &&
                    disabled_nil.flow_hash == disabled_gamma.flow_hash &&
                    disabled_nil.flow_hash == enabled_gamma.flow_hash,
                "普通 PISFlowAi_Sep SG 四组合首帧 flow 不一致");
        require(disabled_nil.threshold_hash == enabled_nil.threshold_hash &&
                    disabled_nil.threshold_hash ==
                        disabled_gamma.threshold_hash &&
                    disabled_nil.threshold_hash ==
                        enabled_gamma.threshold_hash &&
                    disabled_nil.image_l_boundary_hash ==
                        enabled_nil.image_l_boundary_hash &&
                    disabled_nil.image_l_boundary_hash ==
                        disabled_gamma.image_l_boundary_hash &&
                    disabled_nil.image_l_boundary_hash ==
                        enabled_gamma.image_l_boundary_hash &&
                    disabled_nil.image_r_boundary_hash ==
                        enabled_nil.image_r_boundary_hash &&
                    disabled_nil.image_r_boundary_hash ==
                        disabled_gamma.image_r_boundary_hash &&
                    disabled_nil.image_r_boundary_hash ==
                        enabled_gamma.image_r_boundary_hash &&
                    disabled_nil.seam_hash == enabled_nil.seam_hash &&
                    disabled_nil.seam_hash == disabled_gamma.seam_hash &&
                    disabled_nil.seam_hash == enabled_gamma.seam_hash,
                "普通 PISFlowAi_Sep SG 四组合私有逐列几何不一致");
        require(!disabled_nil.has_gamma && !enabled_nil.has_gamma &&
                    disabled_gamma.has_gamma && enabled_gamma.has_gamma &&
                    disabled_gamma.gamma_hash == source_gamma_hash &&
                    enabled_gamma.gamma_hash == source_gamma_hash,
                "普通 PISFlowAi_Sep gamma 未按产品 no-op 语义原样返回");

        // 独立复核 DJI reset 缺口：Host 必须拒绝伪造复位，帧计数不变。
        DjiPisFlowAiSepHost temporal;
        status = temporal.initialize(options);
        require(status.ok(), status.message.c_str());
        constexpr std::size_t kStride = 960U * 4U;
        auto upper = makeFixture(960U, 96U, true, 0, kStride);
        auto lower = makeFixture(960U, 96U, false, 0, kStride);
        ConstImageView upper_view{
            upper.data(), 960U, 96U, kStride, format};
        ConstImageView lower_view{
            lower.data(), 960U, 96U, kStride, format};
        DjiPisFlowAiSepFrameOptions compensated_frame;
        compensated_frame.compensate = true;
        auto first = temporal.stitch(
            upper_view, lower_view, compensated_frame);
        require(first.ok(), first.status().message.c_str());
        require(first.value().has_cylinder_cpst &&
                    first.value().cylinder_cpst.validate().ok(),
                "Host compensate=true 未导出同帧 CPST");
        upper = makeFixture(960U, 96U, true, 1, kStride);
        lower = makeFixture(960U, 96U, false, 1, kStride);
        upper_view.data = upper.data();
        lower_view.data = lower.data();
        auto second = temporal.stitch(upper_view, lower_view);
        require(second.ok(), second.status().message.c_str());
        require(!second.value().has_cylinder_cpst &&
                    !second.value().cylinder_cpst.valid &&
                    second.value().cylinder_cpst.y00.empty() &&
                    second.value().cylinder_cpst.edge_alpha_00.empty(),
                "Host compensate=false 错误复用了上一帧 CPST");
        const auto reset = temporal.resetTemporalState();
        require(!reset.ok() && reset.code == ErrorCode::unsupported &&
                    temporal.frameCount() == 2U,
                "Host 错误声称 resetTemporalState 已复位 AI Sep");

        // 产品直接 oracle 仍证明 1.9/2.1 会算出 coreH=90、flow=512x48，
        // 但该 active-crop warp 同时出现 GPU flow 越界诊断。版本锁定 Host
        // 必须在初始化前安全拒绝，不能把异常完成的输出升级成稳定契约。
        temporal.reset();
        options.crop_ratio_top = 1.9F;
        options.crop_ratio_bottom = 2.1F;
        status = temporal.initialize(options);
        require(!status.ok() && status.code == ErrorCode::unsupported,
                "Host 未拒绝已有 GPU 越界诊断的 active crop");

        std::cout << "product=" << product
                  << " backend=" << backend
                  << " format=" << (rgba ? "RGBA8" : "BGRA8")
                  << " sg_four_way_output=0x" << std::hex
                  << std::setw(16) << std::setfill('0')
                  << disabled_nil.output_hash
                  << " flow=0x" << std::setw(16)
                  << disabled_nil.flow_hash
                  << " threshold=0x" << std::setw(16)
                  << disabled_nil.threshold_hash
                  << " boundary_l=0x" << std::setw(16)
                  << disabled_nil.image_l_boundary_hash
                  << " boundary_r=0x" << std::setw(16)
                  << disabled_nil.image_r_boundary_hash
                  << " seam=0x" << std::setw(16)
                  << disabled_nil.seam_hash
                  << " rgba16_replay=0x" << std::setw(16)
                  << disabled_nil.rgba16_replay_hash
                  << " compensated_output=0x" << std::setw(16)
                  << compensated.output_hash
                  << " compensated_replay=0x" << std::setw(16)
                  << compensated.rgba16_replay_hash
                  << " gamma=0x" << std::setw(16) << source_gamma_hash
                  << std::dec << std::setfill(' ')
                  << " rgba16_mismatch="
                  << disabled_nil.rgba16_mismatch_count
                  << " rgba16_max_delta="
                  << disabled_nil.rgba16_max_delta
                  << " compensated_mismatch="
                  << compensated.rgba16_mismatch_count
                  << " compensated_max_delta="
                  << compensated.rgba16_max_delta
                  << " cpst_ext=" << compensated.cpst_ext_alpha_h
                  << " cpst_edge_ext="
                  << compensated.cpst_edge_ext_alpha_h
                  << " flow_range=["
                  << disabled_nil.flow_min[0] << ','
                  << disabled_nil.flow_max[0] << "]/["
                  << disabled_nil.flow_min[1] << ','
                  << disabled_nil.flow_max[1] << "]\n"
                  << "external_flowLr=all_zero private_flow=non_zero\n"
                  << "PISFlowAi_Sep Host 契约、SG 四组合与 reset 负向验证通过\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_pis_flow_ai_sep_local: " << error.what()
                  << '\n';
        return EXIT_FAILURE;
    }
}
