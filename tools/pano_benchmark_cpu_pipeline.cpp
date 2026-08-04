#include "panostitchkit/panostitchkit.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kChannels = 4U;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;

enum class Stage : std::size_t {
    input_conversion = 0U,
    pano_rect,
    cpst_cylinder,
    global_rotation,
    output_conversion,
    total,
    count,
};

constexpr std::size_t kStageCount =
    static_cast<std::size_t>(Stage::count);

struct Config {
    std::size_t source_width = 640U;
    std::size_t source_height = 640U;
    std::size_t output_width = 1280U;
    std::size_t output_height = 640U;
    std::size_t mesh_width =
        panostitchkit::kDjiStudio101PanoRectGridWidth1145;
    std::size_t mesh_height =
        panostitchkit::kDjiStudio101PanoRectGridHeight1145;
    std::size_t warmup = 1U;
    std::size_t iterations = 3U;
    bool profile_8k = false;
    bool warmup_explicit = false;
    bool iterations_explicit = false;
    bool json = false;
};

struct Fixture {
    Config config;
    std::vector<std::uint16_t> camera_samples;
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    panostitchkit::DjiPanoRectMaskPair masks;
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    panostitchkit::DjiEisCpuCylinderOptions cylinder_options;
    panostitchkit::DjiEisGlobalRotation3 global_rotation;
    std::size_t seam_first_row = 0U;
    std::size_t seam_height = 0U;
};

struct StageDescriptor {
    const char* id = "";
    const char* description = "";
    double reference_pixels = 0.0;
    double estimated_logical_bytes = 0.0;
    double buffer_bytes = 0.0;
};

using Measurements =
    std::array<std::vector<double>, kStageCount>;

struct Distribution {
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
};

bool checkedMultiply(std::size_t left,
                     std::size_t right,
                     std::size_t* output) noexcept {
    if (left != 0U &&
        right > std::numeric_limits<std::size_t>::max() / left) {
        return false;
    }
    *output = left * right;
    return true;
}

std::size_t parseSize(const std::string& text, const char* option) {
    std::size_t consumed = 0U;
    unsigned long long parsed = 0U;
    try {
        parsed = std::stoull(text, &consumed, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            std::string(option) + " 需要无符号整数");
    }
    if (consumed != text.size() || parsed == 0U ||
        parsed > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            std::string(option) + " 需要大于零且可表示的整数");
    }
    return static_cast<std::size_t>(parsed);
}

void printUsage(const char* executable) {
    std::cout
        << "用法: " << executable << " [选项]\n\n"
        << "默认运行 1280x640 小图回归；--8k 切换到正式 7680x3840 "
           "几何并默认只测 1 次。\n\n"
        << "  --quick                 使用默认小图几何\n"
        << "  --8k                    输入 3840x3840x2，输出 7680x3840\n"
        << "  --source-width N        单眼输入宽度\n"
        << "  --source-height N       单眼输入高度\n"
        << "  --output-width N        全景输出宽度\n"
        << "  --output-height N       全景输出高度\n"
        << "  --mesh-width N          PanoRect/Cylinder mesh 宽度\n"
        << "  --mesh-height N         PanoRect/Cylinder mesh 高度\n"
        << "  --warmup N              预热次数（允许 0）\n"
        << "  --iterations N          采样次数\n"
        << "  --json                   输出便于自动回归的 JSON\n"
        << "  --help                   显示帮助\n";
}

std::size_t parseNonNegativeSize(const std::string& text,
                                 const char* option) {
    if (text == "0") return 0U;
    return parseSize(text, option);
}

Config parseArguments(int argc, char** argv) {
    Config config;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        const auto valueAfter = [&](const char* option) -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    std::string(option) + " 缺少参数");
            }
            return argv[++index];
        };

        if (argument == "--help" || argument == "-h") {
            printUsage(argv[0]);
            std::exit(0);
        }
        if (argument == "--quick") {
            config.source_width = 640U;
            config.source_height = 640U;
            config.output_width = 1280U;
            config.output_height = 640U;
            config.profile_8k = false;
        } else if (argument == "--8k") {
            config.source_width = 3840U;
            config.source_height = 3840U;
            config.output_width = 7680U;
            config.output_height = 3840U;
            config.profile_8k = true;
        } else if (argument == "--source-width" ||
                   argument == "--input-width") {
            config.source_width = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
        } else if (argument == "--source-height" ||
                   argument == "--input-height") {
            config.source_height = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
        } else if (argument == "--output-width") {
            config.output_width = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
        } else if (argument == "--output-height") {
            config.output_height = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
        } else if (argument == "--mesh-width") {
            config.mesh_width = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
        } else if (argument == "--mesh-height") {
            config.mesh_height = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
        } else if (argument == "--warmup") {
            config.warmup = parseNonNegativeSize(
                valueAfter(argument.c_str()), argument.c_str());
            config.warmup_explicit = true;
        } else if (argument == "--iterations") {
            config.iterations = parseSize(
                valueAfter(argument.c_str()), argument.c_str());
            config.iterations_explicit = true;
        } else if (argument == "--json") {
            config.json = true;
        } else {
            throw std::invalid_argument("未知选项: " + argument);
        }
    }

    if (config.profile_8k) {
        if (!config.warmup_explicit) config.warmup = 0U;
        if (!config.iterations_explicit) config.iterations = 1U;
    }
    return config;
}

void validateConfig(const Config& config) {
    constexpr std::size_t kMaximumDimension = 32768U;
    constexpr std::size_t kMaximumIterations = 1000U;
    if (config.source_width < 2U || config.source_height < 2U ||
        config.output_width < 2U || config.output_height < 2U ||
        config.mesh_width < 2U || config.mesh_height < 2U) {
        throw std::invalid_argument("输入、输出和 mesh 的宽高都必须至少为 2");
    }
    if (config.source_width > kMaximumDimension ||
        config.source_height > kMaximumDimension ||
        config.output_width > kMaximumDimension ||
        config.output_height > kMaximumDimension ||
        config.mesh_width > 4096U || config.mesh_height > 4096U) {
        throw std::invalid_argument("尺寸超过 benchmark 的安全上限");
    }
    if (config.iterations == 0U ||
        config.iterations > kMaximumIterations ||
        config.warmup > kMaximumIterations) {
        throw std::invalid_argument("iterations/warmup 超过安全范围");
    }

    std::size_t pixels = 0U;
    std::size_t samples = 0U;
    if (!checkedMultiply(config.source_width, config.source_height, &pixels) ||
        !checkedMultiply(pixels, 2U * kChannels, &samples)) {
        throw std::invalid_argument("双路输入样本数溢出");
    }
    if (!checkedMultiply(config.output_width,
                         config.output_height,
                         &pixels) ||
        !checkedMultiply(pixels, kChannels, &samples)) {
        throw std::invalid_argument("输出样本数溢出");
    }
    if (config.source_height >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("source-height 无法写入 CPST 高度字段");
    }
}

std::uint16_t normalizedCoordinate(std::size_t coordinate,
                                   std::size_t extent) noexcept {
    return static_cast<std::uint16_t>(
        (static_cast<std::uint64_t>(coordinate) * 65535U) /
        static_cast<std::uint64_t>(extent - 1U));
}

std::vector<std::uint16_t> makeCameraSamples(const Config& config) {
    std::size_t camera_pixels = 0U;
    std::size_t total_samples = 0U;
    if (!checkedMultiply(config.source_width,
                         config.source_height,
                         &camera_pixels) ||
        !checkedMultiply(camera_pixels, 2U * kChannels, &total_samples)) {
        throw std::overflow_error("双路输入 fixture 尺寸溢出");
    }
    std::vector<std::uint16_t> samples(total_samples);
    const std::size_t camera_stride = camera_pixels * kChannels;
    for (std::size_t camera = 0U; camera < 2U; ++camera) {
        for (std::size_t y = 0U; y < config.source_height; ++y) {
            for (std::size_t x = 0U; x < config.source_width; ++x) {
                const std::size_t offset = camera * camera_stride +
                    (y * config.source_width + x) * kChannels;
                const std::uint16_t horizontal =
                    normalizedCoordinate(x, config.source_width);
                const std::uint16_t vertical =
                    normalizedCoordinate(y, config.source_height);
                samples[offset] = camera == 0U ? horizontal : vertical;
                samples[offset + 1U] = camera == 0U ? vertical : horizontal;
                samples[offset + 2U] = static_cast<std::uint16_t>(
                    (x * 131U + y * 257U + camera * 8191U) & 0xffffU);
                samples[offset + 3U] = 65535U;
            }
        }
    }
    return samples;
}

panostitchkit::DjiEisDualCameraCpuMesh makeIdentityMesh(
    const Config& config) {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = config.mesh_width;
    mesh.height = config.mesh_height;
    const std::size_t point_count = mesh.width * mesh.height;
    mesh.master.resize(point_count);
    mesh.slave.resize(point_count);
    for (std::size_t y = 0U; y < mesh.height; ++y) {
        const float v = static_cast<float>(y) /
            static_cast<float>(mesh.height - 1U);
        for (std::size_t x = 0U; x < mesh.width; ++x) {
            const float u = static_cast<float>(x) /
                static_cast<float>(mesh.width - 1U);
            const std::size_t index = y * mesh.width + x;
            mesh.master[index] = {u, v};
            mesh.slave[index] = {u, v};
        }
    }
    mesh.master_row_begin = 0U;
    mesh.master_row_end = mesh.height;
    mesh.slave_row_begin = 0U;
    mesh.slave_row_end = mesh.height;
    return mesh;
}

panostitchkit::DjiPanoRectSrgbMask makeMask(std::uint8_t phase) {
    constexpr std::size_t kMaskWidth = 64U;
    constexpr std::size_t kMaskHeight = 64U;
    panostitchkit::DjiPanoRectSrgbMask mask;
    mask.width = kMaskWidth;
    mask.height = kMaskHeight;
    mask.encoded_red.resize(kMaskWidth * kMaskHeight);
    for (std::size_t y = 0U; y < kMaskHeight; ++y) {
        for (std::size_t x = 0U; x < kMaskWidth; ++x) {
            mask.encoded_red[y * kMaskWidth + x] =
                static_cast<std::uint8_t>(
                    160U + ((x * 3U + y * 5U + phase) % 96U));
        }
    }
    return mask;
}

panostitchkit::DjiPisFlowAiSepCpstPayload makeCpst(
    const Config& config) {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    cpst.factor_width = config.output_width;
    const std::size_t ext = std::max<std::size_t>(
        1U, config.source_height / 8U);
    const std::size_t edge = std::max<std::size_t>(1U, ext / 2U);
    cpst.ext_alpha_h = static_cast<std::int32_t>(ext);
    cpst.edge_ext_alpha_h = static_cast<std::int32_t>(edge);

    const auto resizeFactor = [&](std::vector<float>* values) {
        values->resize(cpst.factor_width);
    };
    resizeFactor(&cpst.y00);
    resizeFactor(&cpst.cr00);
    resizeFactor(&cpst.cb00);
    resizeFactor(&cpst.y01);
    resizeFactor(&cpst.cr01);
    resizeFactor(&cpst.cb01);
    resizeFactor(&cpst.mean_gray00);
    resizeFactor(&cpst.mean_gray01);
    resizeFactor(&cpst.edge_y_00);
    resizeFactor(&cpst.edge_cr_00);
    resizeFactor(&cpst.edge_cb_00);
    resizeFactor(&cpst.edge_y_01);
    resizeFactor(&cpst.edge_cr_01);
    resizeFactor(&cpst.edge_cb_01);

    for (std::size_t x = 0U; x < cpst.factor_width; ++x) {
        const float position = cpst.factor_width == 1U ? 0.0F :
            static_cast<float>(x) /
                static_cast<float>(cpst.factor_width - 1U);
        const float wave = std::sin(position * 6.2831853071795864769F);
        cpst.y00[x] = 0.98F + wave * 0.02F;
        cpst.cr00[x] = 1.00F + wave * 0.01F;
        cpst.cb00[x] = 1.00F - wave * 0.01F;
        cpst.y01[x] = 1.02F - wave * 0.02F;
        cpst.cr01[x] = 1.00F - wave * 0.01F;
        cpst.cb01[x] = 1.00F + wave * 0.01F;
        cpst.mean_gray00[x] = 0.45F + wave * 0.02F;
        cpst.mean_gray01[x] = 0.55F - wave * 0.02F;
        cpst.edge_y_00[x] = wave * 0.004F;
        cpst.edge_cr_00[x] = wave * 0.002F;
        cpst.edge_cb_00[x] = -wave * 0.002F;
        cpst.edge_y_01[x] = -wave * 0.004F;
        cpst.edge_cr_01[x] = -wave * 0.002F;
        cpst.edge_cb_01[x] = wave * 0.002F;
    }

    const auto fillRamp = [](std::vector<float>* values,
                             std::size_t count,
                             bool reverse) {
        values->resize(count);
        for (std::size_t index = 0U; index < count; ++index) {
            const float position = count == 1U ? 1.0F :
                static_cast<float>(index) /
                    static_cast<float>(count - 1U);
            (*values)[index] = reverse ? 1.0F - position : position;
        }
    };
    fillRamp(&cpst.alpha00, ext, false);
    fillRamp(&cpst.alpha01, ext, true);
    fillRamp(&cpst.edge_alpha_00, edge, false);
    fillRamp(&cpst.edge_alpha_01, edge, true);
    cpst.valid = true;
    return cpst;
}

Fixture makeFixture(const Config& config) {
    Fixture fixture;
    fixture.config = config;
    fixture.camera_samples = makeCameraSamples(config);
    fixture.mesh = makeIdentityMesh(config);
    fixture.masks.camera_0_master = makeMask(7U);
    fixture.masks.camera_1_slave = makeMask(43U);
    fixture.cpst = makeCpst(config);

    fixture.seam_height = std::max<std::size_t>(
        2U,
        static_cast<std::size_t>(std::llround(
            static_cast<double>(config.output_height) * 0.2)));
    fixture.seam_height = std::min(
        fixture.seam_height, config.output_height);
    fixture.seam_first_row =
        (config.output_height - fixture.seam_height) / 2U;
    fixture.cylinder_options.stitch_width =
        static_cast<float>(fixture.seam_height) /
        static_cast<float>(config.output_height);
    fixture.cylinder_options.effect_control = {
        static_cast<std::int32_t>(config.source_height), 0};
    fixture.cylinder_options.mesh_contains_intra_frame_stabilization = true;

    // Studio Global pass 固定包含一个 Ry(-pi/2) 坐标基；使用该正交矩阵，
    // 避免 identity fixture 掩盖任何潜在快速路径。
    fixture.global_rotation.values = {
        0.0F, 0.0F, -1.0F,
        0.0F, 1.0F, 0.0F,
        1.0F, 0.0F, 0.0F,
    };

    const panostitchkit::Status cpst_status = fixture.cpst.validate();
    if (!cpst_status) {
        throw std::runtime_error(
            "benchmark CPST fixture 无效: " + cpst_status.message);
    }
    return fixture;
}

void rgba64leUnormToHalfInPlace(
    std::vector<std::uint16_t>* samples) {
    const panostitchkit::Status status =
        panostitchkit::convertUnorm16ToIeee754Binary16InPlace(
            samples->data(), samples->size());
    if (!status) {
        throw std::runtime_error(
            "UNORM16→binary16 benchmark 转换失败: " +
            status.message);
    }
}

void halfToRgba64leUnormInPlace(
    std::vector<std::uint16_t>* samples) {
    const panostitchkit::Status status =
        panostitchkit::convertIeee754Binary16ToUnorm16InPlace(
            samples->data(), samples->size());
    if (!status) {
        throw std::runtime_error(
            "binary16→UNORM16 benchmark 转换失败: " +
            status.message);
    }
}

void halfToRgba64leUnormInPlace(
    panostitchkit::Rgba16FloatImage* image) {
    halfToRgba64leUnormInPlace(&image->half_bits);
}

double elapsedMilliseconds(Clock::time_point begin,
                           Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void appendMeasurement(Measurements* measurements,
                       Stage stage,
                       double milliseconds) {
    if (measurements == nullptr) return;
    (*measurements)[static_cast<std::size_t>(stage)].push_back(milliseconds);
}

std::uint64_t sampledChecksum(
    const std::vector<std::uint16_t>& samples) noexcept {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    const std::size_t stride = std::max<std::size_t>(
        1U, samples.size() / 4096U);
    for (std::size_t index = 0U; index < samples.size(); index += stride) {
        const std::uint16_t value = samples[index];
        hash ^= static_cast<std::uint8_t>(value & 0xffU);
        hash *= UINT64_C(1099511628211);
        hash ^= static_cast<std::uint8_t>(value >> 8U);
        hash *= UINT64_C(1099511628211);
    }
    hash ^= static_cast<std::uint64_t>(samples.size());
    hash *= UINT64_C(1099511628211);
    return hash;
}

std::uint64_t runPipeline(Fixture* fixture,
                          Measurements* measurements) {
    const Config& config = fixture->config;
    const Clock::time_point total_begin = Clock::now();

    Clock::time_point begin = Clock::now();
    rgba64leUnormToHalfInPlace(&fixture->camera_samples);
    Clock::time_point end = Clock::now();
    appendMeasurement(measurements,
                      Stage::input_conversion,
                      elapsedMilliseconds(begin, end));

    const std::size_t camera_sample_count =
        config.source_width * config.source_height * kChannels;
    const std::size_t row_stride =
        config.source_width * kChannels * sizeof(std::uint16_t);
    const panostitchkit::ConstRgba16FloatImageView master{
        fixture->camera_samples.data(),
        config.source_width,
        config.source_height,
        row_stride,
    };
    const panostitchkit::ConstRgba16FloatImageView slave{
        fixture->camera_samples.data() + camera_sample_count,
        config.source_width,
        config.source_height,
        row_stride,
    };

    begin = Clock::now();
    auto rect_result = panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
        fixture->mesh,
        fixture->masks,
        config.output_width,
        config.output_height,
        fixture->seam_first_row,
        fixture->seam_height,
        master,
        slave);
    if (!rect_result) {
        throw std::runtime_error(
            "PanoRect benchmark 失败: " + rect_result.status().message);
    }
    panostitchkit::DjiPanoRectBgra8Pair rect =
        std::move(rect_result).value();
    end = Clock::now();
    appendMeasurement(measurements,
                      Stage::pano_rect,
                      elapsedMilliseconds(begin, end));

    // CPU 分段基线不调用私有 MNN Host；PanoRect 直接返回的中央
    // rows 只作为 Cylinder 的合法 BGRA8 seam 输入。AI seam 延迟必须
    // 由独立的 Host benchmark 计量。
    const panostitchkit::ConstImageView seam = rect.upper.view();

    begin = Clock::now();
    auto cylinder_result =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            fixture->mesh,
            slave,
            master,
            seam,
            config.output_width,
            config.output_height,
            fixture->cpst,
            fixture->cylinder_options);
    if (!cylinder_result) {
        throw std::runtime_error(
            "CPST Cylinder benchmark 失败: " +
            cylinder_result.status().message);
    }
    panostitchkit::Rgba16FloatImage cylinder =
        std::move(cylinder_result).value();
    end = Clock::now();
    appendMeasurement(measurements,
                      Stage::cpst_cylinder,
                      elapsedMilliseconds(begin, end));

    begin = Clock::now();
    auto global_result =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
            cylinder.view(),
            fixture->global_rotation,
            config.output_width,
            config.output_height);
    if (!global_result) {
        throw std::runtime_error(
            "Global rotate benchmark 失败: " +
            global_result.status().message);
    }
    panostitchkit::Rgba16FloatImage global =
        std::move(global_result).value();
    end = Clock::now();
    appendMeasurement(measurements,
                      Stage::global_rotation,
                      elapsedMilliseconds(begin, end));

    begin = Clock::now();
    halfToRgba64leUnormInPlace(&global);
    end = Clock::now();
    appendMeasurement(measurements,
                      Stage::output_conversion,
                      elapsedMilliseconds(begin, end));

    const Clock::time_point total_end = Clock::now();
    appendMeasurement(measurements,
                      Stage::total,
                      elapsedMilliseconds(total_begin, total_end));
    return sampledChecksum(global.half_bits);
}

Distribution summarize(const std::vector<double>& values) {
    if (values.empty()) return {};
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const auto percentile = [&](double quantile) {
        const double position = quantile *
            static_cast<double>(sorted.size() - 1U);
        const std::size_t lower = static_cast<std::size_t>(position);
        const std::size_t upper = std::min(lower + 1U, sorted.size() - 1U);
        const double fraction = position - static_cast<double>(lower);
        return sorted[lower] * (1.0 - fraction) +
            sorted[upper] * fraction;
    };
    Distribution distribution;
    distribution.mean_ms = std::accumulate(
        values.begin(), values.end(), 0.0) /
        static_cast<double>(values.size());
    distribution.min_ms = sorted.front();
    distribution.median_ms = percentile(0.5);
    distribution.p95_ms = percentile(0.95);
    distribution.max_ms = sorted.back();
    return distribution;
}

double knownResidentBytes(const Fixture& fixture);

std::array<StageDescriptor, kStageCount> makeStageDescriptors(
    const Fixture& fixture) {
    const Config& config = fixture.config;
    const double source_pixels = static_cast<double>(
        config.source_width * config.source_height);
    const double output_pixels = static_cast<double>(
        config.output_width * config.output_height);
    const double seam_pixels = static_cast<double>(
        config.output_width * fixture.seam_height);
    const double stitch_fraction =
        static_cast<double>(fixture.cylinder_options.stitch_width);
    const double raw_fraction = std::max(0.0, 1.0 - stitch_fraction);
    const double cpst_fraction = std::min(
        raw_fraction,
        2.0 * static_cast<double>(fixture.cpst.ext_alpha_h) /
            static_cast<double>(config.source_height));
    const double edge_fraction = std::min(
        cpst_fraction,
        2.0 * static_cast<double>(fixture.cpst.edge_ext_alpha_h) /
            static_cast<double>(config.source_height));

    // sampled stage 按“四邻域逻辑读取 + 输出写入”估算字节量；它不是
    // DRAM 计数器，缓存命中会让真实物理带宽显著低于该数值。
    const double input_bytes = 2.0 * source_pixels * 16.0;
    const double pano_rect_bytes = seam_pixels * 80.0;
    const double cylinder_bytes = output_pixels * (
        raw_fraction * 32.0 + stitch_fraction * 16.0 + 8.0 +
        cpst_fraction * 32.0 + edge_fraction * 32.0);
    const double global_bytes = output_pixels * 40.0;
    const double output_bytes = output_pixels * 16.0;
    const double total_bytes = input_bytes + pano_rect_bytes +
        cylinder_bytes + global_bytes + output_bytes;
    const double camera_buffer_bytes = source_pixels * 2.0 * 8.0;
    const double pano_rect_buffer_bytes = seam_pixels * 2.0 * 4.0;
    const double rgba16_float_buffer_bytes = output_pixels * 8.0;

    return {{
        {"input_rgba64le_to_half",
         "双路 UNORM16 到 binary16 的原地转换",
         source_pixels * 2.0,
         input_bytes,
         camera_buffer_bytes},
        {"pano_rect_half_to_bgra8",
         "PanoRect 中央 seam rows + sRGB mask 双 MRT",
         seam_pixels * 2.0,
         pano_rect_bytes,
         pano_rect_buffer_bytes},
        {"cpst_cylinder",
         "RGBA16Float/BGRA8 seam + CPST Cylinder",
         output_pixels,
         cylinder_bytes,
         rgba16_float_buffer_bytes},
        {"global_rotation",
         "RGBA16Float 全景 Global rotate",
         output_pixels,
         global_bytes,
         rgba16_float_buffer_bytes},
        {"output_half_to_rgba64le",
         "binary16 到 UNORM16 的原地转换",
         output_pixels,
         output_bytes,
         rgba16_float_buffer_bytes},
        {"pipeline_total",
         "上述 CPU 分段之和（不含 AI/MNN seam）",
         output_pixels,
         total_bytes,
         knownResidentBytes(fixture)},
    }};
}

double knownResidentBytes(const Fixture& fixture) {
    const Config& config = fixture.config;
    const double source_pixels = static_cast<double>(
        config.source_width * config.source_height);
    const double output_pixels = static_cast<double>(
        config.output_width * config.output_height);
    const double mesh_points = static_cast<double>(
        config.mesh_width * config.mesh_height);
    const double mask_bytes = static_cast<double>(
        fixture.masks.camera_0_master.encoded_red.size() +
        fixture.masks.camera_1_slave.encoded_red.size());
    const double cpst_float_count = static_cast<double>(
        14U * fixture.cpst.factor_width +
        2U * static_cast<std::size_t>(fixture.cpst.ext_alpha_h) +
        2U * static_cast<std::size_t>(fixture.cpst.edge_ext_alpha_h));

    // camera_samples 原地复用；峰值保留中央 PanoRect 双 MRT、
    // Cylinder 与 Global 输出。SDK 内部 lookup/线程栈和 allocator
    // 元数据不在此估算。
    return source_pixels * 2.0 * 8.0 +
        output_pixels * (8.0 + 8.0) +
        static_cast<double>(config.output_width * fixture.seam_height) *
            2.0 * 4.0 +
        mesh_points * 2.0 *
            static_cast<double>(sizeof(panostitchkit::DjiPanoMeshTexCoord)) +
        mask_bytes + cpst_float_count * sizeof(float);
}

double processMaximumRssMiB() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
#if defined(__APPLE__)
    return static_cast<double>(usage.ru_maxrss) / kBytesPerMiB;
#else
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
#else
    return 0.0;
#endif
}

std::string hexadecimal(std::uint64_t value) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setfill('0') << std::setw(16)
           << value;
    return stream.str();
}

void printText(const Fixture& fixture,
               const Measurements& measurements,
               std::uint64_t checksum,
               double maximum_rss_mib) {
    const Config& config = fixture.config;
    const auto descriptors = makeStageDescriptors(fixture);
    std::cout << "PanoStitchKit CPU pipeline benchmark\n"
              << "profile=" << (config.profile_8k ? "8k" : "custom/quick")
              << " source=" << config.source_width << 'x'
              << config.source_height << "x2 output="
              << config.output_width << 'x' << config.output_height
              << " mesh=" << config.mesh_width << 'x' << config.mesh_height
              << " seam=" << config.output_width << 'x'
              << fixture.seam_height << " warmup=" << config.warmup
              << " iterations=" << config.iterations
              << " hw_threads=" << std::thread::hardware_concurrency()
              << '\n';
#ifdef NDEBUG
    std::cout << "build=release(NDEBUG)\n";
#else
    std::cout << "build=debug(no NDEBUG)\n";
#endif
    std::cout
        << "scope=CPU I/O adapters + PanoRect + CPST Cylinder + Global; "
           "AI/MNN seam excluded, PanoRect renders center rows directly\n"
        << "bandwidth_model=conversions use exact read+write; sampled stages "
           "use four-tap logical reads and ignore cache reuse\n"
        << "buffer_model=per-stage output/in-place allocation; pipeline total "
           "uses known simultaneously-resident fixture/images\n"
        << "known_peak_resident_mib=" << std::fixed << std::setprecision(2)
        << knownResidentBytes(fixture) / kBytesPerMiB
        << " process_max_rss_mib=" << maximum_rss_mib
        << " (known estimate excludes SDK temporaries/thread stacks)\n\n";

    std::cout << std::left << std::setw(31) << "stage"
              << std::right << std::setw(10) << "mean_ms"
              << std::setw(10) << "p50_ms"
              << std::setw(10) << "p95_ms"
              << std::setw(10) << "fps"
              << std::setw(12) << "MPix/s"
              << std::setw(12) << "est_GB/s"
              << std::setw(13) << "logical_MiB"
              << std::setw(12) << "buffer_MiB" << '\n';
    for (std::size_t index = 0U; index < descriptors.size(); ++index) {
        const Distribution distribution = summarize(measurements[index]);
        const double seconds = distribution.mean_ms / 1000.0;
        const double fps = seconds > 0.0 ? 1.0 / seconds : 0.0;
        const double mpixels = seconds > 0.0 ?
            descriptors[index].reference_pixels / 1.0e6 / seconds : 0.0;
        const double bandwidth = seconds > 0.0 ?
            descriptors[index].estimated_logical_bytes / 1.0e9 / seconds :
            0.0;
        std::cout << std::left << std::setw(31) << descriptors[index].id
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(10) << distribution.mean_ms
                  << std::setw(10) << distribution.median_ms
                  << std::setw(10) << distribution.p95_ms
                  << std::setw(10) << fps
                  << std::setw(12) << mpixels
                  << std::setw(12) << bandwidth
                  << std::setw(13)
                  << descriptors[index].estimated_logical_bytes /
                         kBytesPerMiB
                  << std::setw(12)
                  << descriptors[index].buffer_bytes / kBytesPerMiB
                  << '\n';
    }
    std::cout << "\nchecksum=" << hexadecimal(checksum) << '\n';
}

void printJson(const Fixture& fixture,
               const Measurements& measurements,
               std::uint64_t checksum,
               double maximum_rss_mib) {
    const Config& config = fixture.config;
    const auto descriptors = makeStageDescriptors(fixture);
    std::cout << std::fixed << std::setprecision(6);
    std::cout
        << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"profile\": \""
        << (config.profile_8k ? "8k" : "custom_or_quick") << "\",\n"
        << "  \"source_width\": " << config.source_width << ",\n"
        << "  \"source_height\": " << config.source_height << ",\n"
        << "  \"camera_count\": 2,\n"
        << "  \"output_width\": " << config.output_width << ",\n"
        << "  \"output_height\": " << config.output_height << ",\n"
        << "  \"mesh_width\": " << config.mesh_width << ",\n"
        << "  \"mesh_height\": " << config.mesh_height << ",\n"
        << "  \"seam_height\": " << fixture.seam_height << ",\n"
        << "  \"warmup\": " << config.warmup << ",\n"
        << "  \"iterations\": " << config.iterations << ",\n"
        << "  \"hardware_threads\": "
        << std::thread::hardware_concurrency() << ",\n"
#ifdef NDEBUG
        << "  \"release_build\": true,\n"
#else
        << "  \"release_build\": false,\n"
#endif
        << "  \"ai_mnn_seam_included\": false,\n"
        << "  \"cylinder_seam_source\": "
           "\"pano_rect_upper_center_crop\",\n"
        << "  \"known_peak_resident_mib\": "
        << knownResidentBytes(fixture) / kBytesPerMiB << ",\n"
        << "  \"process_max_rss_mib\": " << maximum_rss_mib << ",\n"
        << "  \"checksum\": \"" << hexadecimal(checksum) << "\",\n"
        << "  \"stages\": [\n";

    for (std::size_t index = 0U; index < descriptors.size(); ++index) {
        const Distribution distribution = summarize(measurements[index]);
        const double seconds = distribution.mean_ms / 1000.0;
        const double fps = seconds > 0.0 ? 1.0 / seconds : 0.0;
        const double mpixels = seconds > 0.0 ?
            descriptors[index].reference_pixels / 1.0e6 / seconds : 0.0;
        const double bandwidth = seconds > 0.0 ?
            descriptors[index].estimated_logical_bytes / 1.0e9 / seconds :
            0.0;
        std::cout
            << "    {\"id\": \"" << descriptors[index].id << "\", "
            << "\"description\": \"" << descriptors[index].description
            << "\", \"mean_ms\": " << distribution.mean_ms
            << ", \"min_ms\": " << distribution.min_ms
            << ", \"median_ms\": " << distribution.median_ms
            << ", \"p95_ms\": " << distribution.p95_ms
            << ", \"max_ms\": " << distribution.max_ms
            << ", \"fps\": " << fps
            << ", \"mpix_per_second\": " << mpixels
            << ", \"estimated_gb_per_second\": " << bandwidth
            << ", \"estimated_bytes_per_frame\": "
            << descriptors[index].estimated_logical_bytes
            << ", \"buffer_bytes\": "
            << descriptors[index].buffer_bytes << "}"
            << (index + 1U == descriptors.size() ? "\n" : ",\n");
    }
    std::cout << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config config = parseArguments(argc, argv);
        validateConfig(config);
        Fixture fixture = makeFixture(config);
        Measurements measurements;
        std::uint64_t checksum = 0U;
        bool checksum_initialized = false;

        for (std::size_t iteration = 0U;
             iteration < config.warmup;
             ++iteration) {
            (void)runPipeline(&fixture, nullptr);
            // 输入适配器原地覆盖缓冲；恢复不计入测量，用于下一轮重放。
            halfToRgba64leUnormInPlace(&fixture.camera_samples);
        }

        for (std::size_t iteration = 0U;
             iteration < config.iterations;
             ++iteration) {
            const std::uint64_t iteration_checksum =
                runPipeline(&fixture, &measurements);
            if (!checksum_initialized) {
                checksum = iteration_checksum;
                checksum_initialized = true;
            } else if (iteration_checksum != checksum) {
                throw std::runtime_error(
                    "相同 fixture 的重复运行产生了不同 checksum");
            }
            if (iteration + 1U < config.iterations) {
                halfToRgba64leUnormInPlace(&fixture.camera_samples);
            }
        }

        const double maximum_rss_mib = processMaximumRssMiB();
        if (config.json) {
            printJson(fixture, measurements, checksum, maximum_rss_mib);
        } else {
            printText(fixture, measurements, checksum, maximum_rss_mib);
        }
        return 0;
    } catch (const std::bad_alloc&) {
        std::cerr << "benchmark 内存分配失败；8K 模式建议确保至少 1 GiB "
                     "可用内存\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "benchmark 失败: " << error.what() << '\n';
        return 1;
    }
}
