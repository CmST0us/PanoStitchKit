#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_gpu.hpp"

namespace {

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

panostitchkit::Result<panostitchkit::Rgba16FloatImage> makeFixture(
    std::size_t width,
    std::size_t height) {
    auto allocated =
        panostitchkit::Rgba16FloatImage::allocate(width, height);
    if (!allocated) return allocated.status();
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(width);
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(height);
            const float pattern = static_cast<float>((x ^ y) & 1023U) /
                                  1023.0F;
            std::uint16_t* pixel = image.half_bits.data() +
                (y * width + x) * 4U;
            pixel[0] = panostitchkit::encodeIeee754Binary16(
                0.125F + u * 1.75F);
            pixel[1] = panostitchkit::encodeIeee754Binary16(
                -0.5F + v * 1.25F);
            pixel[2] = panostitchkit::encodeIeee754Binary16(
                0.25F + pattern * 0.5F);
            pixel[3] = panostitchkit::encodeIeee754Binary16(1.0F);
        }
    }
    return image;
}

std::uint64_t checksum(
    const panostitchkit::Rgba16FloatImage& image) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint16_t value : image.half_bits) {
        hash ^= value;
        hash *= 1099511628211ULL;
    }
    return hash;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t width = 1920U;
    std::size_t height = 960U;
    std::size_t iterations = 5U;
    if ((argc > 1 && !parsePositiveSize(argv[1], width)) ||
        (argc > 2 && !parsePositiveSize(argv[2], height)) ||
        (argc > 3 && !parsePositiveSize(argv[3], iterations)) ||
        argc > 4) {
        std::cerr << "用法: " << argv[0]
                  << " [width] [height] [iterations]\n";
        return 2;
    }

    auto fixture = makeFixture(width, height);
    if (!fixture) {
        std::cerr << "fixture 创建失败: " << fixture.status().message
                  << '\n';
        return 1;
    }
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

    // 两条路径各预热一次。下方计时都包含输出分配，GPU 还包含上传和读回。
    {
        const auto cpu =
            panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
                fixture.value().view(), rotation);
        const auto gpu =
            session.renderDjiOsmo360GlobalRotationRgba16Float(
                fixture.value().view(), rotation);
        if (!cpu || !gpu) {
            const std::string error =
                !cpu ? cpu.status().message : gpu.status().message;
            std::cerr << "预热失败: " << error << '\n';
            return 1;
        }
    }

    panostitchkit::Rgba16FloatImage cpu_output;
    const auto cpu_begin = std::chrono::steady_clock::now();
    for (std::size_t index = 0U; index < iterations; ++index) {
        auto result =
            panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
                fixture.value().view(), rotation);
        if (!result) {
            std::cerr << "CPU benchmark 失败: "
                      << result.status().message << '\n';
            return 1;
        }
        cpu_output = std::move(result).value();
    }
    const auto cpu_end = std::chrono::steady_clock::now();

    panostitchkit::Rgba16FloatImage gpu_output;
    const auto gpu_begin = std::chrono::steady_clock::now();
    for (std::size_t index = 0U; index < iterations; ++index) {
        auto result =
            session.renderDjiOsmo360GlobalRotationRgba16Float(
                fixture.value().view(), rotation);
        if (!result) {
            std::cerr << "Metal benchmark 失败: "
                      << result.status().message << '\n';
            return 1;
        }
        gpu_output = std::move(result).value();
    }
    const auto gpu_end = std::chrono::steady_clock::now();

    const double cpu_ms =
        std::chrono::duration<double, std::milli>(cpu_end - cpu_begin)
            .count() /
        static_cast<double>(iterations);
    const double gpu_ms =
        std::chrono::duration<double, std::milli>(gpu_end - gpu_begin)
            .count() /
        static_cast<double>(iterations);

    std::size_t bit_mismatches = 0U;
    std::size_t material_mismatches = 0U;
    float maximum_absolute_error = 0.0F;
    std::size_t maximum_error_index = 0U;
    for (std::size_t index = 0U; index < cpu_output.half_bits.size();
         ++index) {
        const std::uint16_t cpu_bits = cpu_output.half_bits[index];
        const std::uint16_t gpu_bits = gpu_output.half_bits[index];
        bit_mismatches += static_cast<std::size_t>(cpu_bits != gpu_bits);
        const float cpu_value =
            panostitchkit::decodeIeee754Binary16(cpu_bits);
        const float gpu_value =
            panostitchkit::decodeIeee754Binary16(gpu_bits);
        const float absolute_error = std::abs(cpu_value - gpu_value);
        material_mismatches +=
            static_cast<std::size_t>(absolute_error > 0.01F);
        if (absolute_error > maximum_absolute_error) {
            maximum_absolute_error = absolute_error;
            maximum_error_index = index;
        }
    }

    std::cout << std::fixed << std::setprecision(3)
              << "device: " << session.deviceName() << '\n'
              << "size: " << width << 'x' << height
              << ", iterations: " << iterations << '\n'
              << "CPU: " << cpu_ms << " ms/frame\n"
              << "Metal（含上传/读回）: " << gpu_ms << " ms/frame\n"
              << "speedup: " << cpu_ms / gpu_ms << "x\n"
              << "CPU/GPU half bit mismatches: " << bit_mismatches
              << '/' << cpu_output.half_bits.size() << '\n'
              << "absolute error > 0.01: " << material_mismatches
              << '/' << cpu_output.half_bits.size() << '\n'
              << "max absolute half value error: "
              << maximum_absolute_error << " @ pixel("
              << (maximum_error_index / 4U) % width << ','
              << (maximum_error_index / 4U) / width << ") channel "
              << maximum_error_index % 4U << '\n'
              << "checksum CPU/GPU: " << checksum(cpu_output) << '/'
              << checksum(gpu_output) << '\n';
    return 0;
}
