#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "panostitchkit/pano_rect.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

panostitchkit::Rgba16Image makePattern(
    std::size_t width,
    std::size_t height,
    std::uint16_t base) {
    auto allocated = panostitchkit::Rgba16Image::allocate(width, height);
    require(allocated.ok(), "无法分配 cylinder oracle 纹理");
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const std::uint16_t value = static_cast<std::uint16_t>(
                base + 100U * y + x);
            std::uint16_t* pixel =
                image.pixels.data() + 4U * (y * width + x);
            pixel[0] = value;
            pixel[1] = static_cast<std::uint16_t>(value + 10U);
            pixel[2] = static_cast<std::uint16_t>(value + 20U);
            pixel[3] = 65535U;
        }
    }
    return image;
}

void testMetalOracleTextureOrderAndSeamDirection() {
    constexpr std::size_t width = 4U;
    constexpr std::size_t height = 4U;
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = width;
    mesh.height = height;
    mesh.master.reserve(width * height);
    mesh.slave.reserve(width * height);
    for (std::size_t y = 0U; y < height; ++y) {
        const float fy = static_cast<float>(y) /
                         static_cast<float>(height - 1U);
        for (std::size_t x = 0U; x < width; ++x) {
            const float fx = static_cast<float>(x) /
                             static_cast<float>(width - 1U);
            // master/Camera00 对应 texCoord00，slave/Camera01 对应 texCoord01。
            mesh.master.push_back({fx, fy});
            mesh.slave.push_back({1.0F - fx, 1.0F - fy});
        }
    }

    const auto texture_0 = makePattern(width, height, 1000U);
    const auto texture_1 = makePattern(width, height, 2000U);
    const auto seam = makePattern(width, 2U, 3000U);
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.5F;
    options.effect_control = {4, 0};
    const auto rendered = panostitchkit::renderDjiEisCpuCylinderRgba16(
        mesh,
        texture_0.view(),
        texture_1.view(),
        seam.view(),
        width,
        height,
        options);
    require(rendered.ok(), "执行 RGBA16 cylinder oracle 失败");

    // 来自真实 initCylinderWithCpuGrid + pano.metallib 的 4x4
    // 渲染。texCoord02 在 framebuffer 顶部是 v=0；上下边缘的
    // -1 是 Metal 光栅子像素与 ushort 向零转换的真实结果。
    constexpr std::array<std::uint16_t, width * height> expected_red{
        1302U, 1301U, 1300U, 1299U,
        3000U, 3001U, 3002U, 3003U,
        3099U, 3100U, 3101U, 3102U,
        2299U, 2300U, 2301U, 2302U,
    };
    for (std::size_t index = 0U; index < expected_red.size(); ++index) {
        if (rendered.value().pixels[index * 4U] != expected_red[index]) {
            std::cerr << "index=" << index
                      << " actual=" << rendered.value().pixels[index * 4U]
                      << " expected=" << expected_red[index] << '\n';
            require(false,
                    "CPU cylinder 没有匹配 Studio metallib 的纹理/V/截断 oracle");
        }
    }
}

void testInvalidFisheyeUvIsOpaqueBlack() {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = 2U;
    mesh.height = 2U;
    mesh.master.assign(4U, {-1.0F, -1.0F});
    mesh.slave.assign(4U, {-1.0F, -1.0F});
    const auto texture_0 = makePattern(2U, 2U, 1000U);
    const auto texture_1 = makePattern(2U, 2U, 2000U);
    const auto seam = makePattern(2U, 1U, 3000U);
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.1F;
    const auto rendered = panostitchkit::renderDjiEisCpuCylinderRgba16(
        mesh,
        texture_0.view(),
        texture_1.view(),
        seam.view(),
        2U,
        2U,
        options);
    require(rendered.ok(), "无效 UV cylinder 测试执行失败");
    for (std::size_t pixel = 0U; pixel < 4U; ++pixel) {
        require(rendered.value().pixels[pixel * 4U] == 0U &&
                    rendered.value().pixels[pixel * 4U + 1U] == 0U &&
                    rendered.value().pixels[pixel * 4U + 2U] == 0U &&
                    rendered.value().pixels[pixel * 4U + 3U] == 65535U,
                "无效 cylinder UV 没有输出 Metal shader 的不透明黑");
    }
}

}  // namespace

int main() {
    testMetalOracleTextureOrderAndSeamDirection();
    testInvalidFisheyeUvIsOpaqueBlack();
    std::cout << "eis cpu cylinder tests passed\n";
    return 0;
}
