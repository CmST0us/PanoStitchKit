#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "panostitchkit/eis_global_render.hpp"

namespace {

using panostitchkit::DjiEisGlobalRotation3;
using panostitchkit::DjiEisMatrix4;

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

DjiEisMatrix4 matrix4FromRows(const std::array<float, 9>& rows) {
    DjiEisMatrix4 result;
    for (std::size_t i = 0U; i < 4U; ++i) {
        result.values[i + 4U * i] = 1.0F;
    }
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            result.values[row + 4U * column] = rows[row * 3U + column];
        }
    }
    return result;
}

void testCompositionAndRowMajorContract() {
    // D 绕 Z +90 度；wrapper 的连续行值 C^T*D*C 是绕 X +90
    // 度，但它们被原样当作 GLK/Metal 列，因此 shader 实际使用
    // 转置后的 X -90 度。这个非对称用例专门防止漏掉该转置。
    const auto direction = matrix4FromRows({
        0.0F, -1.0F, 0.0F,
        1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
    });
    const auto eis = matrix4FromRows({
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
    });
    DjiEisGlobalRotation3 user;
    user.values = {
        0.0F, -1.0F, 0.0F,
        1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
    };
    const auto result = panostitchkit::composeDjiOsmo360GlobalRotation(
        direction, eis, user);
    require(result.ok(), "有效的 D/E/Q 矩阵组合失败");
    constexpr std::array<float, 9> expected{
        -1.0F, 0.0F, 0.0F,
         0.0F, 0.0F, -1.0F,
         0.0F, -1.0F, 0.0F,
    };
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        require(std::abs(result.value().values[i] - expected[i]) < 1.0e-6F,
                "D*E、GLK/Metal 转置、C/B 基变换或 Q*M*B 顺序不正确");
    }
}

void testRealOsvFrame0StudioFloatOrder() {
    // OQ101 实机 frame 0 的 native D/E。两者先收窄为 float，
    // 再按 Studio 的 inner=1、FMA(0)、FMA(2) 顺序相乘。固定 B 的
    // 中列是 (0,1,0)，因此结果中列可直接锁定转置后 M 的对应
    // float 位型，同时避免把 B 乘法的低位语义混入该 oracle。
    const auto direction = matrix4FromRows({
        -0.812746470852134F, -0.582617519576437F, -0.0F,
         0.582617519576437F, -0.812746470852134F,  0.0F,
         0.0F,               -0.0F,                1.0F,
    });
    const auto eis = matrix4FromRows({
        -0.809489334768085F,  0.586343058241873F, 0.0304767936025119F,
        -0.581771994023775F, -0.808014122101664F, 0.0930297019982188F,
         0.0791729996041729F, 0.057576006598627F, 0.995196784358668F,
    });
    const auto result = panostitchkit::composeDjiOsmo360GlobalRotation(
        direction, eis);
    require(result.ok(), "实机 frame 0 D/E 组合失败");
    constexpr std::array<float, 3> expected_middle_column{
         0.0578532442450523F,
         0.998324334621429F,
        -0.00121047161519527F,
    };
    for (std::size_t row = 0U; row < 3U; ++row) {
        require(result.value().values[row * 3U + 1U] ==
                    expected_middle_column[row],
                "实机 D/E 未按 Studio float/FMA 顺序得到精确中列");
    }
}

void testMetalOracleIdentityAndLowBits() {
    auto source_result = panostitchkit::Rgba16Image::allocate(4U, 2U);
    require(source_result.ok(), "无法分配 oracle 输入");
    auto source = std::move(source_result).value();
    for (std::size_t y = 0U; y < 2U; ++y) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            const std::uint16_t code = static_cast<std::uint16_t>(
                1000U + y * 100U + x);
            std::uint16_t* pixel = source.pixels.data() + (y * 4U + x) * 4U;
            pixel[0] = code;
            pixel[1] = static_cast<std::uint16_t>(code + 11U);
            pixel[2] = static_cast<std::uint16_t>(code + 23U);
            pixel[3] = static_cast<std::uint16_t>(60000U + x);
        }
    }

    const auto rendered =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
            source.view(), DjiEisGlobalRotation3{});
    require(rendered.ok(), "RGBA16 identity 后置渲染失败");
    // 来自 DJI Studio pano.metallib 的真实 16UI shader 探针；identity 并非
    // 常规等距柱状图的逐像素 identity，它仍包含产品球面轴约定与光栅 V 反向。
    constexpr std::array<std::uint16_t, 8> expected_red{
        1101U, 1100U, 1103U, 1102U,
        1001U, 1000U, 1003U, 1002U,
    };
    for (std::size_t i = 0U; i < expected_red.size(); ++i) {
        require(rendered.value().pixels[i * 4U] == expected_red[i],
                "CPU 输出没有匹配 Studio metallib 的坐标/双线性 oracle");
    }
    require(rendered.value().pixels[5U * 4U] == 1000U,
            "RGBA16 路径丢失了 8 位之外的原生低位");
    require(rendered.value().pixels[5U * 4U] % 257U != 0U,
            "RGBA16 路径疑似经过 8 位中间量化");
}

void testMetalOracleRealOsvFrame0Matrix() {
    auto source = panostitchkit::Rgba16Image::allocate(4U, 2U);
    require(source.ok(), "无法分配实机 OSV 矩阵 oracle 输入");
    for (std::size_t y = 0U; y < 2U; ++y) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            const std::uint16_t code = static_cast<std::uint16_t>(
                1000U + y * 100U + x);
            std::uint16_t* pixel =
                source.value().pixels.data() + (y * 4U + x) * 4U;
            pixel[0] = code;
            pixel[1] = static_cast<std::uint16_t>(2000U + y * 100U + x);
            pixel[2] = static_cast<std::uint16_t>(3000U + y * 100U + x);
            pixel[3] = 65535U;
        }
    }
    DjiEisGlobalRotation3 matrix;
    matrix.values = {
         0.995196784359F, -0.057576006599F,  0.079172999604F,
         0.063764090487F,  0.994912907697F, -0.077990043358F,
        -0.074279883996F,  0.082663834673F,  0.993805408151F,
    };
    const auto rendered =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
            source.value().view(), matrix);
    require(rendered.ok(), "实机 OSV frame 0 矩阵后置渲染失败");
    // 同一个 row-major 矩阵按 Metal 列布局上传至产品 metallib 后的实测值；
    // 它专门防止 CPU 实现把 M*d 写成 d*M 或对 M 多做一次转置。
    constexpr std::array<std::uint16_t, 8> expected_red{
        1101U, 1100U, 1096U, 1101U,
        1008U, 1001U, 1003U, 1002U,
    };
    for (std::size_t i = 0U; i < expected_red.size(); ++i) {
        require(rendered.value().pixels[i * 4U] == expected_red[i],
                "实机 OSV 非单位阵未匹配 metallib，疑似矩阵方向/转置错误");
    }
}

void testRejectsDegenerateMatrix() {
    auto source = panostitchkit::Rgba16Image::allocate(2U, 2U);
    require(source.ok(), "无法分配非法矩阵测试输入");
    DjiEisGlobalRotation3 invalid;
    invalid.values.fill(0.0F);
    const auto rendered =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
            source.value().view(), invalid);
    require(!rendered.ok(), "退化 row-major 矩阵没有被拒绝");
}

void testParallelRowsPreserveUniformCode() {
    // 高度 >= 8 会进入正式的按行并行分支；统一的非 8 位倍数可同时检查线程
    // 分块没有漏行，以及并行路径没有换成低精度中间图。
    auto source = panostitchkit::Rgba16Image::allocate(64U, 32U);
    require(source.ok(), "无法分配按行并行测试输入");
    for (std::size_t i = 0U; i < source.value().pixels.size(); i += 4U) {
        source.value().pixels[i] = 12345U;
        source.value().pixels[i + 1U] = 23456U;
        source.value().pixels[i + 2U] = 34567U;
        source.value().pixels[i + 3U] = 60001U;
    }
    const auto rendered =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16(
            source.value().view(), DjiEisGlobalRotation3{});
    require(rendered.ok(), "按行并行 RGBA16 渲染失败");
    for (std::size_t i = 0U; i < rendered.value().pixels.size(); i += 4U) {
        require(rendered.value().pixels[i] == 12345U &&
                    rendered.value().pixels[i + 1U] == 23456U &&
                    rendered.value().pixels[i + 2U] == 34567U &&
                    rendered.value().pixels[i + 3U] == 60001U,
                "按行并行路径出现漏行、数据竞争或低位量化");
    }
}

}  // namespace

int main() {
    testCompositionAndRowMajorContract();
    testRealOsvFrame0StudioFloatOrder();
    testMetalOracleIdentityAndLowBits();
    testMetalOracleRealOsvFrame0Matrix();
    testRejectsDegenerateMatrix();
    testParallelRowsPreserveUniformCode();
    std::cout << "eis_global_render tests passed\n";
    return 0;
}
