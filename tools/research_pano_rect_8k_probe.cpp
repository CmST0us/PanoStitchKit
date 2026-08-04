// PanoRect CPU 融合路径的 8K 单帧性能探针。
//
// 构建：
//   c++ -Iinclude -O2 -std=c++17 tools/research_pano_rect_8k_probe.cpp \
//     build/libpanostitchkit.a -lz -o /tmp/pano_rect_8k_probe
// 运行：
//   /usr/bin/time -l /tmp/pano_rect_8k_probe

#include <chrono>
#include <cstdint>
#include <iostream>

#include "panostitchkit/panostitchkit.hpp"

int main() {
    constexpr std::size_t kSourceWidth = 3840U;
    constexpr std::size_t kSourceHeight = 3840U;
    constexpr std::size_t kOutputWidth = 7680U;
    constexpr std::size_t kOutputHeight = 3840U;

    auto masks = panostitchkit::loadDjiStudio101PanoRectMasks1145();
    if (!masks) {
        std::cerr << masks.status().message << '\n';
        return 1;
    }
    auto master = panostitchkit::Rgba16Image::allocate(
        kSourceWidth, kSourceHeight);
    auto slave = panostitchkit::Rgba16Image::allocate(
        kSourceWidth, kSourceHeight);
    if (!master || !slave) {
        std::cerr << "无法分配 8K 探针输入图像\n";
        return 1;
    }
    for (std::size_t index = 0U;
         index < master.value().pixels.size();
         index += 4U) {
        master.value().pixels[index] = 1000U;
        master.value().pixels[index + 1U] = 2000U;
        master.value().pixels[index + 2U] = 3000U;
        master.value().pixels[index + 3U] = 65535U;
        slave.value().pixels[index] = 4000U;
        slave.value().pixels[index + 1U] = 5000U;
        slave.value().pixels[index + 2U] = 6000U;
        slave.value().pixels[index + 3U] = 65535U;
    }

    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = panostitchkit::kDjiStudio101PanoRectGridWidth1145;
    mesh.height = panostitchkit::kDjiStudio101PanoRectGridHeight1145;
    mesh.master.resize(mesh.width * mesh.height);
    mesh.slave.resize(mesh.width * mesh.height);
    for (std::size_t row = 0U; row < mesh.height; ++row) {
        const float v = static_cast<float>(row) /
            static_cast<float>(mesh.height - 1U);
        for (std::size_t column = 0U; column < mesh.width; ++column) {
            const float u = static_cast<float>(column) /
                static_cast<float>(mesh.width - 1U);
            mesh.master[row * mesh.width + column] = {u, v};
            mesh.slave[row * mesh.width + column] = {u, v};
        }
    }

    const auto started = std::chrono::steady_clock::now();
    auto output = panostitchkit::renderDjiPanoRectCpuMeshRgba16(
        mesh,
        masks.value(),
        kOutputWidth,
        kOutputHeight,
        master.value().view(),
        slave.value().view());
    const auto stopped = std::chrono::steady_clock::now();
    if (!output) {
        std::cerr << output.status().message << '\n';
        return 1;
    }
    const double seconds = std::chrono::duration<double>(
        stopped - started).count();
    const std::size_t middle =
        (kOutputHeight / 2U * kOutputWidth + kOutputWidth / 2U) * 4U;
    const std::uint64_t checksum =
        static_cast<std::uint64_t>(output.value().upper.pixels[middle]) +
        output.value().upper.pixels[middle + 3U] +
        output.value().lower.pixels[middle] +
        output.value().lower.pixels[middle + 3U];
    std::cout << "8K 融合耗时秒=" << seconds
              << " 校验和=" << checksum << '\n';
    return 0;
}
