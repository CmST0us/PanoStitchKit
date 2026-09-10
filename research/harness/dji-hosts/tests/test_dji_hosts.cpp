// DJI Studio 私有 runtime 对照 Host 的契约测试。
// 这些用例检查 Host 在缺少 DJI Studio、尺寸不符或未初始化时正确拒绝；
// 真正的数值对照需要本机安装对应版本的 DJI Studio。
// 产品库不编译本文件，构建它需要 PANOSTITCHKIT_BUILD_DJI_HOST_HARNESS=ON。

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "panostitchkit/panostitchkit.hpp"
#include "panostitchkit/harness/dji_eis_runtime.hpp"
#include "panostitchkit/harness/high_precision.hpp"
#include "panostitchkit/harness/high_precision_seams.hpp"
#include "panostitchkit/harness/high_precision_compensation.hpp"
#include "panostitchkit/harness/pis_flow_ab_sep.hpp"
#include "panostitchkit/harness/pis_flow_ai_ab.hpp"
#include "panostitchkit/harness/pis_flow_ai_sep_host.hpp"
#include "panostitchkit/harness/raw_stitcher.hpp"
#include "panostitchkit/harness/traditional_compensation.hpp"
#include "dji_eis_runtime_internal.hpp"
#include "ml_fis_runtime_lease.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __FILE__ << ':' << __LINE__                            \
                      << ": CHECK failed: " #condition << '\n';                \
            ++failures;                                                         \
        }                                                                       \
    } while (false)

void testDjiEisRuntimeOptionDefaults() {
    const panostitchkit::DjiEisRuntimeOptions options;
    CHECK(!options.direction_lock_enabled);
}

void testDjiEisRuntimeVsyncPhase() {
    panostitchkit::VideoImuFrame frame;
    panostitchkit::TimedVideoAttitude attitude;
    attitude.vsync = 107353U;
    frame.multi_current = attitude;

    auto missing =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(missing.ok());
    if (missing) CHECK(missing.value() == 0);

    frame.vsync_position = 0U;
    auto zero =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(zero.ok());
    if (zero) CHECK(zero.value() == 0);

    frame.vsync_position = 7U;
    auto seven =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(seven.ok());
    if (seven) CHECK(seven.value() == 7);

    frame.vsync_position = 8U;
    auto invalid =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(!invalid.ok());
    if (!invalid) {
        CHECK(invalid.status().code == panostitchkit::ErrorCode::out_of_bounds);
    }
}

void testDjiMlFisRuntimeLease() {
    using panostitchkit::ErrorCode;
    using panostitchkit::internal::DjiMlFisRuntimeLease;

    DjiMlFisRuntimeLease invalid_owner;
    const panostitchkit::Status invalid_owner_status =
        invalid_owner.acquire("");
    CHECK(!invalid_owner_status.ok());
    CHECK(invalid_owner_status.code == ErrorCode::invalid_argument);

    {
        DjiMlFisRuntimeLease legacy_host;
        DjiMlFisRuntimeLease compensation_host;
        CHECK(legacy_host.acquire("lease-test-legacy-host").ok());
        CHECK(legacy_host.owns());

        // 同一 Host 重入和另一种 Host 交叉初始化都必须失败；后者证明同一份
        // PanoStitchKit 链接镜像中的两种 HighPrecision 包装共用同一个
        // ml_fis 租约状态，而非各锁各的。
        const panostitchkit::Status repeated =
            legacy_host.acquire("lease-test-legacy-host");
        CHECK(!repeated.ok());
        CHECK(repeated.code == ErrorCode::invalid_argument);

        const panostitchkit::Status conflict =
            compensation_host.acquire("lease-test-compensation-host");
        CHECK(!conflict.ok());
        CHECK(conflict.code == ErrorCode::unsupported);
        CHECK(conflict.message.find("lease-test-legacy-host") !=
              std::string::npos);

        legacy_host.release();
        CHECK(!legacy_host.owns());
        CHECK(compensation_host.acquire(
                  "lease-test-compensation-host").ok());
        CHECK(compensation_host.owns());
        // 此处由析构函数释放，覆盖异常/提前返回以外的普通 RAII 路径。
    }

    DjiMlFisRuntimeLease after_scope;
    CHECK(after_scope.acquire("lease-test-after-scope").ok());
    after_scope.release();
    CHECK(!after_scope.owns());
}

void testHighPrecisionContracts() {
    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }
    std::fill(upper.value().pixels.begin(), upper.value().pixels.end(), 255);
    std::fill(lower.value().pixels.begin(), lower.value().pixels.end(), 255);

    panostitchkit::DjiHighPrecisionHost host;
    auto uninitialized = panostitchkit::stitchDjiHighPrecisionSeams(
        upper.value().view(), lower.value().view(), host);
    CHECK(!uninitialized.ok());
    if (!uninitialized) {
        CHECK(uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    panostitchkit::ConstImageView wrong_format = upper.value().view();
    wrong_format.format = panostitchkit::PixelFormat::rgba8;
    auto rgba = panostitchkit::stitchDjiHighPrecisionSeams(
        wrong_format, lower.value().view(), host);
    CHECK(!rgba.ok());
    if (!rgba) {
        CHECK(rgba.status().code == panostitchkit::ErrorCode::unsupported);
    }

    panostitchkit::ConstImageView wrong_size = lower.value().view();
    wrong_size.height = 1;
    auto mismatched = panostitchkit::stitchDjiHighPrecisionSeams(
        upper.value().view(), wrong_size, host);
    CHECK(!mismatched.ok());
    if (!mismatched) {
        CHECK(mismatched.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    std::uint8_t byte = 0;
    panostitchkit::DjiHighPrecisionBgraView overflow{
        &byte, 1, 2, std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    // 不加载产品模型也能固定三组发布尺寸以外的负向契约。
    panostitchkit::DjiHighPrecisionOptions unsupported_size;
    unsupported_size.seam_width = 2;
    unsupported_size.seam_height = 2;
    const panostitchkit::Status resource_status =
        panostitchkit::validateDjiHighPrecision1145Resources(
            unsupported_size);
    CHECK(!resource_status.ok());
    CHECK(resource_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiHighPrecisionCompensationHost compensation_host;
    CHECK(compensation_host.product().empty());
    auto compensation_uninitialized =
        panostitchkit::stitchDjiHighPrecisionSeamsWithCompensation(
            upper.value().view(), lower.value().view(), compensation_host,
            true, true);
    CHECK(!compensation_uninitialized.ok());
    if (!compensation_uninitialized) {
        CHECK(compensation_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    auto compensation_rgba =
        panostitchkit::stitchDjiHighPrecisionSeamsWithCompensation(
            wrong_format, lower.value().view(), compensation_host, false);
    CHECK(!compensation_rgba.ok());
    if (!compensation_rgba) {
        CHECK(compensation_rgba.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    const std::uint64_t compensation_generation =
        compensation_host.configurationGeneration();
    compensation_host.reset();
    CHECK(compensation_host.configurationGeneration() !=
          compensation_generation);
    const auto stale_compensation =
        compensation_host.stitchAtConfigurationGeneration(
            {upper.value().pixels.data(), 2, 2, upper.value().row_stride},
            {lower.value().pixels.data(), 2, 2, lower.value().row_stride},
            compensation_generation,
            false,
            false);
    CHECK(!stale_compensation.ok());
    if (!stale_compensation) {
        CHECK(stale_compensation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_compensation.status().message.find("配置") !=
              std::string::npos);
    }

    panostitchkit::DjiHighPrecisionCompensationOptions
        unsupported_compensation_size;
    unsupported_compensation_size.seam_width = 2;
    unsupported_compensation_size.seam_height = 2;
    const panostitchkit::Status compensation_resource_status =
        panostitchkit::validateDjiHighPrecisionCompensation1145Resources(
            unsupported_compensation_size);
    CHECK(!compensation_resource_status.ok());
    CHECK(compensation_resource_status.code ==
          panostitchkit::ErrorCode::unsupported);

    // 通过 Studio dispatcher 传入 Host 的分发对照已随 Host 指针一起
    // 退出产品库；本文件只保留 Host 自身的契约。
}

void testPisFlowAiAbContracts() {
    std::uint16_t gamma_word = 0;
    const panostitchkit::DjiPisFlowAiAbGammaView valid_gamma{
        &gamma_word, 1, 1, 8};
    CHECK(valid_gamma.validate().ok());

    panostitchkit::DjiPisFlowAiAbGammaView overflow_gamma{
        &gamma_word,
        std::numeric_limits<std::size_t>::max() / 8U + 1U,
        1,
        std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow_gamma.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    panostitchkit::DjiPisFlowAiAbOptions unsafe_metal;
    unsafe_metal.seam_width = 16385;
    unsafe_metal.seam_height = 96;
    const panostitchkit::Status metal_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(unsafe_metal);
    CHECK(!metal_status.ok());
    CHECK(metal_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiAbOptions unsafe_flow;
    unsafe_flow.seam_width = 16384;
    unsafe_flow.seam_height = 6;
    const panostitchkit::Status flow_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(unsafe_flow);
    CHECK(!flow_status.ok());
    CHECK(flow_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiAbOptions overflow_grid;
    overflow_grid.seam_width =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) /
            48U +
        1U;
    overflow_grid.seam_height = 96;
    const panostitchkit::Status grid_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(overflow_grid);
    CHECK(!grid_status.ok());
    CHECK(grid_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiAbOptions overflow_crop;
    overflow_crop.seam_width = 960;
    overflow_crop.seam_height = 96;
    overflow_crop.crop_ratio_top = std::numeric_limits<float>::max();
    overflow_crop.crop_ratio_bottom = std::numeric_limits<float>::max();
    const panostitchkit::Status crop_overflow_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(overflow_crop);
    CHECK(!crop_overflow_status.ok());
    CHECK(crop_overflow_status.code ==
          panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiAbOptions active_crop;
    active_crop.seam_width = 960;
    active_crop.seam_height = 96;
    active_crop.crop_ratio_top = 1.9F;
    active_crop.crop_ratio_bottom = 2.1F;
    const panostitchkit::Status active_crop_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(active_crop);
    CHECK(!active_crop_status.ok());
    CHECK(active_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiAbOptions unsafe_small;
    unsafe_small.seam_width = 19;
    unsafe_small.seam_height = 6;
    const panostitchkit::Status small_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(unsafe_small);
    CHECK(!small_status.ok());
    CHECK(small_status.code == panostitchkit::ErrorCode::unsupported);

    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }

    // DEVICE_TYPE 3 只有版本锁定 Host 能执行。该 Host 已迁出产品库，
    // 因此产品 dispatcher 必须报 unsupported，不能静默落到普通 PISFlowAi。
    panostitchkit::DjiStudioStitchOptions options;
    options.stitch_type = 3;
    options.product_version = "53.0.0";
    auto missing_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), options);
    CHECK(!missing_host.ok());
    if (!missing_host) {
        CHECK(missing_host.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    panostitchkit::DjiPisFlowAiAbHost host;
    CHECK(host.cropRatioTop() == 1.0F);
    CHECK(host.cropRatioBottom() == 1.0F);
    CHECK(!host.sunGlareLowLevel());
    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }
    // 通过 Studio dispatcher 传入 Host 的分发对照已随 Host 指针一起
    // 退出产品库；本文件只保留 Host 自身的契约。
}

void testPisFlowAbSepContracts() {
    panostitchkit::DjiPisFlowAbSepOptions unsupported_product;
    unsupported_product.product_version = "unknown";
    unsupported_product.seam_width = 960;
    unsupported_product.seam_height = 96;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAbSepOptions unsupported_format;
    unsupported_format.product_version = "10.1.0";
    unsupported_format.seam_width = 960;
    unsupported_format.seam_height = 96;
    unsupported_format.pixel_format = panostitchkit::PixelFormat::rgb8;
    const panostitchkit::Status format_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(
            unsupported_format);
    CHECK(!format_status.ok());
    CHECK(format_status.code == panostitchkit::ErrorCode::invalid_format);

    panostitchkit::DjiPisFlowAbSepOptions too_narrow;
    too_narrow.product_version = "10.2.0";
    too_narrow.seam_width = 1;
    too_narrow.seam_height = 1000;
    const panostitchkit::Status narrow_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(too_narrow);
    CHECK(!narrow_status.ok());
    CHECK(narrow_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAbSepOptions non_product_crop;
    non_product_crop.product_version = "10.1.0";
    non_product_crop.seam_width = 960;
    non_product_crop.seam_height = 96;
    non_product_crop.crop_ratio_top = 1.25F;
    const panostitchkit::Status ab_crop_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(
            non_product_crop);
    CHECK(!ab_crop_status.ok());
    CHECK(ab_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAbSepOptions unsafe_metal;
    unsafe_metal.product_version = "10.1.0";
    unsafe_metal.seam_width = 16385;
    unsafe_metal.seam_height = 96;
    const panostitchkit::Status metal_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(unsafe_metal);
    CHECK(!metal_status.ok());
    CHECK(metal_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAbSepOptions unsafe_nn_color;
    unsafe_nn_color.product_version = "10.2.0";
    unsafe_nn_color.seam_width = 320;
    unsafe_nn_color.seam_height = 32;
    unsafe_nn_color.low_level_color_adjust = true;
    const panostitchkit::Status nn_color_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(unsafe_nn_color);
    CHECK(!nn_color_status.ok());
    CHECK(nn_color_status.code == panostitchkit::ErrorCode::unsupported);

    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }

    panostitchkit::DjiPisFlowAbSepHost host;
    auto direct_uninitialized = host.stitch(
        upper.value().view(), lower.value().view());
    CHECK(!direct_uninitialized.ok());
    if (!direct_uninitialized) {
        CHECK(direct_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }

    // 通过 Studio dispatcher 传入 Host 的分发对照已随 Host 指针一起
    // 退出产品库；本文件只保留 Host 自身的契约。
}

void testPisFlowAiSepContracts() {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    CHECK(!cpst.validate().ok());
    cpst.factor_width = 3U;
    cpst.ext_alpha_h = 2;
    cpst.edge_ext_alpha_h = 0;
    cpst.valid = true;
    const std::vector<float> factors{0.5F, 1.0F, 1.5F};
    cpst.y00 = factors;
    cpst.cr00 = factors;
    cpst.cb00 = factors;
    cpst.y01 = factors;
    cpst.cr01 = factors;
    cpst.cb01 = factors;
    cpst.mean_gray00 = factors;
    cpst.mean_gray01 = factors;
    cpst.alpha00 = {0.0F, 1.0F};
    cpst.alpha01 = {0.25F, 0.75F};
    CHECK(cpst.validate().ok());

    cpst.edge_ext_alpha_h = 1;
    const std::vector<float> edge_factors{-0.25F, 0.0F, 0.25F};
    cpst.edge_y_00 = edge_factors;
    cpst.edge_cr_00 = edge_factors;
    cpst.edge_cb_00 = edge_factors;
    cpst.edge_y_01 = edge_factors;
    cpst.edge_cr_01 = edge_factors;
    cpst.edge_cb_01 = edge_factors;
    cpst.edge_alpha_00 = {0.5F};
    cpst.edge_alpha_01 = {1.0F};
    CHECK(cpst.validate().ok());

    constexpr std::int32_t independent_core_height = 5;
    constexpr std::int32_t independent_ext_alpha_height = 8;
    constexpr std::size_t cpst_source_height = 16U;
    auto independent_heights = cpst;
    independent_heights.ext_alpha_h = independent_ext_alpha_height;
    independent_heights.alpha00.resize(
        static_cast<std::size_t>(independent_ext_alpha_height), 0.5F);
    independent_heights.alpha01.resize(
        static_cast<std::size_t>(independent_ext_alpha_height), 0.5F);
    CHECK(independent_ext_alpha_height > independent_core_height);
    CHECK(independent_heights.validate().ok());
    CHECK(panostitchkit::validateDjiPisFlowAiSepCpstAlphaHeights(
              independent_heights.ext_alpha_h,
              independent_heights.edge_ext_alpha_h,
              cpst_source_height)
              .ok());
    CHECK(!panostitchkit::validateDjiPisFlowAiSepCpstAlphaHeights(
               static_cast<std::int32_t>(cpst_source_height + 1U),
               independent_heights.edge_ext_alpha_h,
               cpst_source_height)
               .ok());

    cpst.edge_alpha_01[0] = 1.01F;
    CHECK(!cpst.validate().ok());
    cpst.edge_alpha_01[0] = 1.0F;
    cpst.mean_gray00[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!cpst.validate().ok());

    panostitchkit::DjiPisFlowAiSepOptions unsupported_product;
    unsupported_product.product_version = "53.0.0";
    unsupported_product.seam_width = 960;
    unsupported_product.seam_height_wide = 96;
    unsupported_product.cpst_source_height = 3840;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsupported_format;
    unsupported_format.product_version = "10.1.0";
    unsupported_format.seam_width = 960;
    unsupported_format.seam_height_wide = 96;
    unsupported_format.cpst_source_height = 3840;
    unsupported_format.pixel_format = panostitchkit::PixelFormat::rgb8;
    const panostitchkit::Status format_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            unsupported_format);
    CHECK(!format_status.ok());
    CHECK(format_status.code == panostitchkit::ErrorCode::invalid_format);

    panostitchkit::DjiPisFlowAiSepOptions missing_cpst_source_height;
    missing_cpst_source_height.product_version = "10.1.0";
    missing_cpst_source_height.seam_width = 960;
    missing_cpst_source_height.seam_height_wide = 96;
    const panostitchkit::Status missing_cpst_source_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            missing_cpst_source_height);
    CHECK(!missing_cpst_source_status.ok());
    CHECK(missing_cpst_source_status.code ==
          panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiSepOptions invalid_crop;
    invalid_crop.product_version = "10.2.0";
    invalid_crop.seam_width = 960;
    invalid_crop.seam_height_wide = 96;
    invalid_crop.cpst_source_height = 3840;
    invalid_crop.crop_ratio_top = 0.5F;
    const panostitchkit::Status crop_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(invalid_crop);
    CHECK(!crop_status.ok());
    CHECK(crop_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_active_crop;
    unsafe_active_crop.product_version = "10.1.0";
    unsafe_active_crop.seam_width = 960;
    unsafe_active_crop.seam_height_wide = 96;
    unsafe_active_crop.cpst_source_height = 3840;
    unsafe_active_crop.crop_ratio_top = 1.9F;
    unsafe_active_crop.crop_ratio_bottom = 2.1F;
    const panostitchkit::Status active_crop_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            unsafe_active_crop);
    CHECK(!active_crop_status.ok());
    CHECK(active_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_small;
    unsafe_small.product_version = "10.1.0";
    unsafe_small.seam_width = 19;
    unsafe_small.seam_height_wide = 6;
    unsafe_small.cpst_source_height = 24;
    const panostitchkit::Status small_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(unsafe_small);
    CHECK(!small_status.ok());
    CHECK(small_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_metal;
    unsafe_metal.product_version = "10.1.0";
    unsafe_metal.seam_width = 16385;
    unsafe_metal.seam_height_wide = 96;
    unsafe_metal.cpst_source_height = 3840;
    const panostitchkit::Status metal_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(unsafe_metal);
    CHECK(!metal_status.ok());
    CHECK(metal_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_nn_color;
    unsafe_nn_color.product_version = "10.2.0";
    unsafe_nn_color.seam_width = 320;
    unsafe_nn_color.seam_height_wide = 32;
    unsafe_nn_color.cpst_source_height = 1280;
    unsafe_nn_color.low_level_color_adjust = true;
    const panostitchkit::Status nn_color_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(unsafe_nn_color);
    CHECK(!nn_color_status.ok());
    CHECK(nn_color_status.code == panostitchkit::ErrorCode::unsupported);

    std::vector<std::uint16_t> gamma_words(8U, 0U);
    panostitchkit::DjiPisFlowAiSepGammaView invalid_gamma{
        gamma_words.data(), 2, 1, 8};
    const panostitchkit::Status gamma_status = invalid_gamma.validate();
    CHECK(!gamma_status.ok());
    CHECK(gamma_status.code == panostitchkit::ErrorCode::invalid_argument);

    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }

    panostitchkit::DjiPisFlowAiSepHost host;
    CHECK(host.formalUseDInfer());
    auto direct_uninitialized = host.stitch(
        upper.value().view(), lower.value().view());
    CHECK(!direct_uninitialized.ok());
    if (!direct_uninitialized) {
        CHECK(direct_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }

    // 通过 Studio dispatcher 传入 Host 的分发对照已随 Host 指针一起
    // 退出产品库；本文件只保留 Host 自身的契约。
}

void testRawStitcherContracts() {
    std::array<std::uint16_t, 4> raw_pixel{};
    const panostitchkit::DjiRawRgba16UintView valid_raw{
        raw_pixel.data(), 1, 1, 8};
    CHECK(valid_raw.validate().ok());

    const panostitchkit::DjiRawRgba16UintView misaligned_stride{
        raw_pixel.data(), 1, 1, 9};
    const panostitchkit::Status stride_status =
        misaligned_stride.validate();
    CHECK(!stride_status.ok());
    CHECK(stride_status.code == panostitchkit::ErrorCode::invalid_argument);

    const panostitchkit::DjiRawRgba16UintView overflow_width{
        raw_pixel.data(),
        std::numeric_limits<std::size_t>::max() / 8U + 1U,
        1,
        std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow_width.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    // Raw 构造器的产品白名单和固定 110 行 line-match ROI 应在访问外部资源
    // 之前失败，保证错误契约可在无 DJI 安装的构建机上回归。
    panostitchkit::DjiRawStitcherOptions unsupported_product;
    unsupported_product.product_version = "53.0.0";
    unsupported_product.srgb_seam_width = 960;
    unsupported_product.srgb_seam_height = 110;
    unsupported_product.raw_seam_width = 7680;
    unsupported_product.raw_seam_height = 768;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiRawStitcher1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiRawStitcherOptions short_srgb = unsupported_product;
    short_srgb.product_version = "10.1.0";
    short_srgb.srgb_seam_height = 109;
    const panostitchkit::Status height_status =
        panostitchkit::validateDjiRawStitcher1145Resources(short_srgb);
    CHECK(!height_status.ok());
    CHECK(height_status.code == panostitchkit::ErrorCode::invalid_argument);

    auto srgb = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::bgra8);
    CHECK(srgb.ok());
    if (!srgb) {
        return;
    }
    panostitchkit::DjiRawStitcherHost host;
    CHECK(host.state() == panostitchkit::DjiRawStitcherState::uninitialized);
    CHECK(!host.hasTemporalState());
    auto uninitialized = host.stitch(
        srgb.value().view(), srgb.value().view(), valid_raw, valid_raw);
    CHECK(!uninitialized.ok());
    if (!uninitialized) {
        CHECK(uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testTraditionalCompensationContracts() {
    panostitchkit::DjiTraditionalCompensationOptions unsupported_product;
    unsupported_product.product_version = "unknown";
    unsupported_product.seam_width = 960;
    unsupported_product.seam_height = 96;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions invalid_dynamic_crop;
    invalid_dynamic_crop.product_version = "10.1.0";
    invalid_dynamic_crop.seam_width = 960;
    invalid_dynamic_crop.seam_height = 96;
    invalid_dynamic_crop.crop_ratio_top = 2.0F;
    const panostitchkit::Status dynamic_crop_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            invalid_dynamic_crop);
    CHECK(!dynamic_crop_status.ok());
    CHECK(dynamic_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions overflow_ai_ratio;
    overflow_ai_ratio.backend =
        panostitchkit::DjiTraditionalCompensationBackend::ai_flow;
    overflow_ai_ratio.product_version = "10.2.0";
    overflow_ai_ratio.seam_width = 960;
    overflow_ai_ratio.seam_height = 96;
    overflow_ai_ratio.crop_ratio_top = std::numeric_limits<float>::max();
    overflow_ai_ratio.crop_ratio_bottom =
        std::numeric_limits<float>::max();
    const panostitchkit::Status ai_ratio_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            overflow_ai_ratio);
    CHECK(!ai_ratio_status.ok());
    CHECK(ai_ratio_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiTraditionalCompensationOptions unsafe_dynamic;
    unsafe_dynamic.product_version = "10.1.0";
    unsafe_dynamic.seam_width = 203;
    unsafe_dynamic.seam_height = 32;
    const panostitchkit::Status unsafe_dynamic_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsafe_dynamic);
    CHECK(!unsafe_dynamic_status.ok());
    CHECK(unsafe_dynamic_status.code ==
          panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions unsafe_ai;
    unsafe_ai.backend =
        panostitchkit::DjiTraditionalCompensationBackend::ai_flow;
    unsafe_ai.product_version = "10.1.0";
    unsafe_ai.seam_width = 19;
    unsafe_ai.seam_height = 6;
    const panostitchkit::Status unsafe_ai_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsafe_ai);
    CHECK(!unsafe_ai_status.ok());
    CHECK(unsafe_ai_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions unsafe_nn_color;
    unsafe_nn_color.product_version = "10.2.0";
    unsafe_nn_color.seam_width = 320;
    unsafe_nn_color.seam_height = 32;
    unsafe_nn_color.low_level_color_adjust = true;
    const panostitchkit::Status unsafe_nn_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsafe_nn_color);
    CHECK(!unsafe_nn_status.ok());
    CHECK(unsafe_nn_status.code == panostitchkit::ErrorCode::unsupported);

    auto upper = panostitchkit::Image::allocate(
        32, 12, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        32, 12, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }
    panostitchkit::DjiTraditionalCompensationHost host;
    CHECK(host.state() ==
          panostitchkit::DjiTraditionalCompensationState::uninitialized);
    auto direct_uninitialized = host.stitch(
        upper.value().view(), lower.value().view());
    CHECK(!direct_uninitialized.ok());
    if (!direct_uninitialized) {
        CHECK(direct_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }

    // 通过 Studio dispatcher 传入 Host 的分发对照已随 Host 指针一起
    // 退出产品库；本文件只保留 Host 自身的契约。
}

}  // namespace

int main() {
    testDjiEisRuntimeOptionDefaults();
    testDjiEisRuntimeVsyncPhase();
    testDjiMlFisRuntimeLease();
    testHighPrecisionContracts();
    testPisFlowAiAbContracts();
    testPisFlowAbSepContracts();
    testPisFlowAiSepContracts();
    testRawStitcherContracts();
    testTraditionalCompensationContracts();

    if (failures != 0) {
        std::cerr << failures << " DJI host assertion(s) failed\n";
        return 1;
    }
    std::cout << "all DJI host contract tests passed\n";
    return 0;
}
