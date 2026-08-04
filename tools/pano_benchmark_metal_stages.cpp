#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/pano_rect.hpp"

namespace {

struct BenchmarkGeometry {
    std::size_t output_width = 7680U;
    std::size_t output_height = 3840U;
    std::size_t source_width = 3840U;
    std::size_t source_height = 3840U;
    std::size_t seam_height = 768U;
};

bool parsePositiveSize(const char* text, std::size_t& value) {
    if (text == nullptr || *text == '\0') return false;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || parsed == 0ULL ||
        parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    value = static_cast<std::size_t>(parsed);
    return true;
}

panostitchkit::Result<panostitchkit::Rgba16FloatImage> makeHalfFixture(
    std::size_t width,
    std::size_t height,
    float phase) {
    auto allocated = panostitchkit::Rgba16FloatImage::allocate(width, height);
    if (!allocated) return allocated.status();
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                static_cast<float>(width);
            const float v = (static_cast<float>(y) + 0.5F) /
                static_cast<float>(height);
            const std::size_t offset = (y * width + x) * 4U;
            image.half_bits[offset] =
                panostitchkit::encodeIeee754Binary16(
                    0.05F + 0.85F * u + phase);
            image.half_bits[offset + 1U] =
                panostitchkit::encodeIeee754Binary16(
                    0.1F + 0.75F * v);
            image.half_bits[offset + 2U] =
                panostitchkit::encodeIeee754Binary16(
                    0.2F + 0.5F * static_cast<float>((x ^ y) & 255U) /
                        255.0F);
            image.half_bits[offset + 3U] =
                panostitchkit::encodeIeee754Binary16(1.0F);
        }
    }
    return image;
}

panostitchkit::DjiEisDualCameraCpuMesh makeIdentityMesh(
    std::size_t width,
    std::size_t height) {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = width;
    mesh.height = height;
    mesh.master.resize(width * height);
    mesh.slave.resize(width * height);
    for (std::size_t row = 0U; row < height; ++row) {
        for (std::size_t column = 0U; column < width; ++column) {
            const panostitchkit::DjiPanoMeshTexCoord uv{
                static_cast<float>(
                    static_cast<double>(column) /
                    static_cast<double>(width - 1U)),
                static_cast<float>(
                    static_cast<double>(row) /
                    static_cast<double>(height - 1U)),
            };
            mesh.master[row * width + column] = uv;
            mesh.slave[row * width + column] = uv;
        }
    }
    return mesh;
}

panostitchkit::DjiPanoRectMaskPair makeMasks() {
    constexpr std::size_t width = 256U;
    constexpr std::size_t height = 256U;
    panostitchkit::DjiPanoRectMaskPair masks;
    masks.camera_0_master.width = width;
    masks.camera_0_master.height = height;
    masks.camera_0_master.encoded_red.resize(width * height);
    masks.camera_1_slave.width = width;
    masks.camera_1_slave.height = height;
    masks.camera_1_slave.encoded_red.resize(width * height);
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const auto code = static_cast<std::uint8_t>(
                32U + (x * 191U) / (width - 1U));
            masks.camera_0_master.encoded_red[y * width + x] = code;
            masks.camera_1_slave.encoded_red[y * width + x] =
                static_cast<std::uint8_t>(255U - code);
        }
    }
    return masks;
}

panostitchkit::Result<panostitchkit::Image> makeSeam(
    std::size_t width,
    std::size_t height) {
    auto allocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::bgra8);
    if (!allocated) return allocated.status();
    auto seam = std::move(allocated).value();
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const std::size_t offset = (y * width + x) * 4U;
            seam.pixels[offset] = static_cast<std::uint8_t>(
                32U + ((x + y) & 127U));
            seam.pixels[offset + 1U] = static_cast<std::uint8_t>(
                64U + ((x * 3U + y) & 127U));
            seam.pixels[offset + 2U] = static_cast<std::uint8_t>(
                96U + ((x + y * 5U) & 127U));
            seam.pixels[offset + 3U] = 255U;
        }
    }
    return seam;
}

panostitchkit::DjiPisFlowAiSepCpstPayload makeCpst(
    std::size_t factor_width,
    std::size_t ext_alpha_height,
    std::size_t edge_alpha_height) {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    cpst.factor_width = factor_width;
    cpst.ext_alpha_h = static_cast<std::int32_t>(ext_alpha_height);
    cpst.edge_ext_alpha_h =
        static_cast<std::int32_t>(edge_alpha_height);
    const auto resize_factor = [factor_width](std::vector<float>& values) {
        values.resize(factor_width);
    };
    resize_factor(cpst.y00);
    resize_factor(cpst.cr00);
    resize_factor(cpst.cb00);
    resize_factor(cpst.y01);
    resize_factor(cpst.cr01);
    resize_factor(cpst.cb01);
    resize_factor(cpst.mean_gray00);
    resize_factor(cpst.mean_gray01);
    resize_factor(cpst.edge_y_00);
    resize_factor(cpst.edge_cr_00);
    resize_factor(cpst.edge_cb_00);
    resize_factor(cpst.edge_y_01);
    resize_factor(cpst.edge_cr_01);
    resize_factor(cpst.edge_cb_01);
    for (std::size_t x = 0U; x < factor_width; ++x) {
        const float u = static_cast<float>(x) /
            static_cast<float>(factor_width - 1U);
        cpst.y00[x] = 0.96F + 0.04F * u;
        cpst.cr00[x] = 0.98F + 0.02F * u;
        cpst.cb00[x] = 1.02F - 0.02F * u;
        cpst.y01[x] = 1.04F - 0.04F * u;
        cpst.cr01[x] = 1.02F - 0.02F * u;
        cpst.cb01[x] = 0.98F + 0.02F * u;
        cpst.mean_gray00[x] = 0.45F;
        cpst.mean_gray01[x] = 0.55F;
        cpst.edge_y_00[x] = 0.005F * u;
        cpst.edge_cr_00[x] = -0.004F;
        cpst.edge_cb_00[x] = 0.003F;
        cpst.edge_y_01[x] = -0.005F * u;
        cpst.edge_cr_01[x] = 0.004F;
        cpst.edge_cb_01[x] = -0.003F;
    }
    cpst.alpha00.resize(ext_alpha_height);
    cpst.alpha01.resize(ext_alpha_height);
    for (std::size_t index = 0U; index < ext_alpha_height; ++index) {
        const float alpha = (static_cast<float>(index) + 0.5F) /
            static_cast<float>(ext_alpha_height);
        cpst.alpha00[index] = alpha;
        cpst.alpha01[index] = 1.0F - alpha;
    }
    cpst.edge_alpha_00.resize(edge_alpha_height);
    cpst.edge_alpha_01.resize(edge_alpha_height);
    for (std::size_t index = 0U; index < edge_alpha_height; ++index) {
        const float alpha = (static_cast<float>(index) + 0.5F) /
            static_cast<float>(edge_alpha_height);
        cpst.edge_alpha_00[index] = alpha;
        cpst.edge_alpha_01[index] = 1.0F - alpha;
    }
    cpst.valid = true;
    return cpst;
}

std::uint64_t checksum(const std::vector<std::uint8_t>& bytes) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint8_t value : bytes) {
        hash ^= value;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::uint64_t checksum(const std::vector<std::uint16_t>& values) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint16_t value : values) {
        hash ^= value;
        hash *= 1099511628211ULL;
    }
    return hash;
}

template <typename Function>
double millisecondsPerIteration(std::size_t iterations, Function&& function) {
    const auto begin = std::chrono::steady_clock::now();
    for (std::size_t index = 0U; index < iterations; ++index) function();
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - begin).count() /
        static_cast<double>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
    BenchmarkGeometry geometry;
    std::size_t iterations = 1U;
    if (argc > 1 && std::string(argv[1]) == "--quick") {
        geometry = {1920U, 960U, 960U, 960U, 192U};
        if (argc > 2 && !parsePositiveSize(argv[2], iterations)) {
            std::cerr << "iterations 必须是正整数\n";
            return 2;
        }
        if (argc > 3) {
            std::cerr << "用法: " << argv[0] << " [--quick] [iterations]\n";
            return 2;
        }
    } else {
        if (argc > 1 && !parsePositiveSize(argv[1], iterations)) {
            std::cerr << "iterations 必须是正整数\n";
            return 2;
        }
        if (argc > 2) {
            std::cerr << "用法: " << argv[0] << " [--quick] [iterations]\n";
            return 2;
        }
    }

    auto master = makeHalfFixture(
        geometry.source_width, geometry.source_height, 0.0F);
    auto slave = makeHalfFixture(
        geometry.source_width, geometry.source_height, 0.025F);
    auto seam = makeSeam(geometry.output_width, geometry.seam_height);
    if (!master || !slave || !seam) {
        const std::string message = !master ? master.status().message :
            (!slave ? slave.status().message : seam.status().message);
        std::cerr << "8K fixture 创建失败: " << message << '\n';
        return 1;
    }
    const auto mesh = makeIdentityMesh(240U, 120U);
    const auto masks = makeMasks();
    const std::size_t first_row =
        (geometry.output_height - geometry.seam_height) / 2U;
    const auto cpst = makeCpst(
        geometry.output_width,
        geometry.source_height / 10U,
        geometry.source_height / 20U);
    panostitchkit::DjiEisCpuCylinderOptions cylinder_options;
    cylinder_options.stitch_width =
        static_cast<float>(geometry.seam_height) /
        static_cast<float>(geometry.output_height);
    cylinder_options.effect_control = {
        static_cast<std::int32_t>(geometry.source_height), 0};
    panostitchkit::DjiEisGlobalRotation3 rotation;
    rotation.values = {
         0.995196784359F, -0.057576006599F,  0.079172999604F,
         0.063764090487F,  0.994912907697F, -0.077990043358F,
        -0.074279883996F,  0.082663834673F,  0.993805408151F,
    };

    panostitchkit::MetalGpuSession session;
    const panostitchkit::Status initialized = session.initialize();
    if (!initialized) {
        std::cerr << "Metal 初始化失败（未回退 CPU）: "
                  << initialized.message << '\n';
        return 1;
    }

    panostitchkit::DjiPanoRectBgra8Pair pano_output;
    {
        auto warm_pano = session.renderDjiPanoRectBgra8Rows(
            mesh,
            masks,
            geometry.output_width,
            geometry.output_height,
            first_row,
            geometry.seam_height,
            master.value().view(),
            slave.value().view());
        if (!warm_pano) {
            std::cerr << "PanoRect 预热失败: "
                      << warm_pano.status().message << '\n';
            return 1;
        }
    }
    const double pano_ms = millisecondsPerIteration(iterations, [&] {
        auto result = session.renderDjiPanoRectBgra8Rows(
            mesh,
            masks,
            geometry.output_width,
            geometry.output_height,
            first_row,
            geometry.seam_height,
            master.value().view(),
            slave.value().view());
        if (!result) {
            std::cerr << "PanoRect benchmark 失败: "
                      << result.status().message << '\n';
            std::exit(1);
        }
        pano_output = std::move(result).value();
    });
    const std::uint64_t pano_checksum =
        checksum(pano_output.upper.pixels) ^
        (checksum(pano_output.lower.pixels) << 1U);
    pano_output = {};

    session.trimTextureCache();
    session.trimBufferCache();

    panostitchkit::Rgba16FloatImage cylinder_output;
    {
        auto warm_cylinder = session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            slave.value().view(),
            master.value().view(),
            seam.value().view(),
            geometry.output_width,
            geometry.output_height,
            cpst,
            cylinder_options);
        if (!warm_cylinder) {
            std::cerr << "CPST Cylinder 预热失败: "
                      << warm_cylinder.status().message << '\n';
            return 1;
        }
    }
    const double cylinder_ms = millisecondsPerIteration(iterations, [&] {
        auto result = session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            slave.value().view(),
            master.value().view(),
            seam.value().view(),
            geometry.output_width,
            geometry.output_height,
            cpst,
            cylinder_options);
        if (!result) {
            std::cerr << "CPST Cylinder benchmark 失败: "
                      << result.status().message << '\n';
            std::exit(1);
        }
        cylinder_output = std::move(result).value();
    });
    const std::uint64_t cylinder_checksum =
        checksum(cylinder_output.half_bits);

    {
        auto warm_independent_global =
            session.renderDjiOsmo360GlobalRotationRgba16Float(
                cylinder_output.view(), rotation);
        if (!warm_independent_global) {
            std::cerr << "独立 Global 预热失败: "
                      << warm_independent_global.status().message << '\n';
            return 1;
        }
    }
    panostitchkit::Rgba16FloatImage independent_output;
    const double independent_ms = millisecondsPerIteration(iterations, [&] {
        auto cylinder = session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            slave.value().view(),
            master.value().view(),
            seam.value().view(),
            geometry.output_width,
            geometry.output_height,
            cpst,
            cylinder_options);
        if (!cylinder) {
            std::cerr << "独立 Cylinder benchmark 失败: "
                      << cylinder.status().message << '\n';
            std::exit(1);
        }
        auto rotated =
            session.renderDjiOsmo360GlobalRotationRgba16Float(
                cylinder.value().view(), rotation);
        if (!rotated) {
            std::cerr << "独立 Global benchmark 失败: "
                      << rotated.status().message << '\n';
            std::exit(1);
        }
        independent_output = std::move(rotated).value();
    });
    const std::uint64_t independent_checksum =
        checksum(independent_output.half_bits);

    cylinder_output = {};
    independent_output = {};
    session.trimTextureCache();
    session.trimBufferCache();

    {
        auto warm_fused =
            session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
                mesh,
                slave.value().view(),
                master.value().view(),
                seam.value().view(),
                geometry.output_width,
                geometry.output_height,
                cpst,
                rotation,
                cylinder_options);
        if (!warm_fused) {
            std::cerr << "fused Cylinder→Global 预热失败: "
                      << warm_fused.status().message << '\n';
            return 1;
        }
    }
    panostitchkit::Rgba16FloatImage fused_output;
    const double fused_ms = millisecondsPerIteration(iterations, [&] {
        auto result =
            session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
                mesh,
                slave.value().view(),
                master.value().view(),
                seam.value().view(),
                geometry.output_width,
                geometry.output_height,
                cpst,
                rotation,
                cylinder_options);
        if (!result) {
            std::cerr << "fused Cylinder→Global benchmark 失败: "
                      << result.status().message << '\n';
            std::exit(1);
        }
        fused_output = std::move(result).value();
    });
    const std::uint64_t fused_checksum = checksum(fused_output.half_bits);

    std::cout << std::fixed << std::setprecision(3)
              << "device: " << session.deviceName() << '\n'
              << "source: " << geometry.source_width << 'x'
              << geometry.source_height << ", output: "
              << geometry.output_width << 'x' << geometry.output_height
              << ", iterations: " << iterations << '\n'
              << "PanoRect MRT rows: first=" << first_row
              << ", count=" << geometry.seam_height << '\n'
              << "PanoRect Metal（含双 half 上传、双 BGRA8 读回）: "
              << pano_ms << " ms/frame\n"
              << "CPST Cylinder Metal（含双 half+seam+7 CPST 上传、half 读回）: "
              << cylinder_ms << " ms/frame\n"
              << "独立 Cylinder→Global（中间读回+再上传、最终读回）: "
              << independent_ms << " ms/frame\n"
              << "fused Cylinder→Global（单 command buffer、只最终读回）: "
              << fused_ms << " ms/frame\n"
              << "fused speedup: " << independent_ms / fused_ms << "x\n"
              << "checksums PanoRect/Cylinder: " << pano_checksum << '/'
              << cylinder_checksum << '\n'
              << "checksums independent/fused: " << independent_checksum
              << '/' << fused_checksum << '\n'
              << "cached pipelines/textures/buffers: "
              << session.cachedPipelineCount() << '/'
              << session.cachedTextureCount() << '/'
              << session.cachedBufferCount() << '\n';
    return 0;
}
