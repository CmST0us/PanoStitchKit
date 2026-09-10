#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "internal/compensation_scale.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

panostitchkit::DjiEisDualCameraCpuMesh makeIdentityMesh() {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = 2U;
    mesh.height = 2U;
    mesh.master = {{0.0F, 0.0F}, {1.0F, 0.0F},
                   {0.0F, 1.0F}, {1.0F, 1.0F}};
    mesh.slave = mesh.master;
    return mesh;
}

panostitchkit::Rgba16FloatImage makeUniformHalf(
    std::size_t width,
    std::size_t height,
    const std::array<std::uint16_t, 4U>& rgba) {
    auto allocated = panostitchkit::Rgba16FloatImage::allocate(width, height);
    require(allocated.ok(), "无法分配 CPST half fixture");
    auto image = std::move(allocated).value();
    for (std::size_t pixel = 0U; pixel < width * height; ++pixel) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            image.half_bits[pixel * 4U + channel] = rgba[channel];
        }
    }
    return image;
}

panostitchkit::Rgba16Image makeUniformUint16(
    std::size_t width,
    std::size_t height,
    const std::array<std::uint16_t, 4U>& rgba) {
    auto allocated = panostitchkit::Rgba16Image::allocate(width, height);
    require(allocated.ok(), "无法分配 padding uint16 fixture");
    auto image = std::move(allocated).value();
    for (std::size_t pixel = 0U; pixel < width * height; ++pixel) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            image.pixels[pixel * 4U + channel] = rgba[channel];
        }
    }
    return image;
}

panostitchkit::Image makeSeam(std::size_t width,
                              std::size_t height) {
    auto allocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::bgra8);
    require(allocated.ok(), "无法分配 CPST BGRA8 seam fixture");
    auto seam = std::move(allocated).value();
    for (std::size_t pixel = 0U; pixel < width * height; ++pixel) {
        // 物理 BGRA；shader 读取的逻辑 RGBA 约为 (0.2,0.4,0.6,1)。
        seam.pixels[pixel * 4U] = 153U;
        seam.pixels[pixel * 4U + 1U] = 102U;
        seam.pixels[pixel * 4U + 2U] = 51U;
        seam.pixels[pixel * 4U + 3U] = 255U;
    }
    return seam;
}

panostitchkit::DjiPisFlowAiSepCpstPayload makeCpstFixture(
    std::size_t width = 8U) {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    cpst.factor_width = width;
    cpst.ext_alpha_h = 4;
    cpst.edge_ext_alpha_h = 2;
    const auto resize_factor = [width](std::vector<float>* values) {
        values->resize(width);
    };
    resize_factor(&cpst.y00);
    resize_factor(&cpst.cr00);
    resize_factor(&cpst.cb00);
    resize_factor(&cpst.y01);
    resize_factor(&cpst.cr01);
    resize_factor(&cpst.cb01);
    resize_factor(&cpst.mean_gray00);
    resize_factor(&cpst.mean_gray01);
    resize_factor(&cpst.edge_y_00);
    resize_factor(&cpst.edge_cr_00);
    resize_factor(&cpst.edge_cb_00);
    resize_factor(&cpst.edge_y_01);
    resize_factor(&cpst.edge_cr_01);
    resize_factor(&cpst.edge_cb_01);
    for (std::size_t x = 0U; x < width; ++x) {
        const float fx = static_cast<float>(x);
        cpst.y00[x] = 0.8F + 0.05F * fx;
        cpst.cr00[x] = 0.9F;
        cpst.cb00[x] = 1.1F;
        cpst.y01[x] = 1.2F - 0.03F * fx;
        cpst.cr01[x] = 1.05F;
        cpst.cb01[x] = 0.85F;
        cpst.mean_gray00[x] = 0.4F + 0.01F * fx;
        cpst.mean_gray01[x] = 0.6F - 0.01F * fx;
        cpst.edge_y_00[x] = 0.02F + 0.002F * fx;
        cpst.edge_cr_00[x] = -0.01F;
        cpst.edge_cb_00[x] = 0.03F;
        cpst.edge_y_01[x] = -0.015F;
        cpst.edge_cr_01[x] = 0.025F - 0.001F * fx;
        cpst.edge_cb_01[x] = -0.02F;
    }
    cpst.alpha00 = {0.1F, 0.3F, 0.7F, 0.9F};
    cpst.alpha01 = {0.2F, 0.4F, 0.6F, 0.8F};
    cpst.edge_alpha_00 = {0.25F, 0.8F};
    cpst.edge_alpha_01 = {0.75F, 0.35F};
    cpst.valid = true;
    return cpst;
}

void testReducedOverlapPreservesCompensationExtent() {
    using namespace panostitchkit;
    constexpr std::size_t source_height = 64;
    constexpr std::array<std::uint16_t, 4> raw{0x3266, 0x3666, 0x38cd, 0x3c00};
    const auto source = makeUniformHalf(64, source_height, raw);
    const auto make_flat_cpst = [](std::size_t width) {
        auto cpst = makeCpstFixture(width);
        for (auto* values : {&cpst.y00, &cpst.cr00, &cpst.cb00, &cpst.y01,
                            &cpst.cr01, &cpst.cb01, &cpst.mean_gray00, &cpst.mean_gray01,
                            &cpst.edge_y_00, &cpst.edge_cr_00, &cpst.edge_cb_00,
                            &cpst.edge_y_01, &cpst.edge_cr_01, &cpst.edge_cb_01})
            std::fill(values->begin(), values->end(), values->front());
        cpst.ext_alpha_h = std::int32_t(width / 8);
        cpst.edge_ext_alpha_h = std::int32_t(width / 16);
        cpst.alpha00.assign(cpst.ext_alpha_h, 0.75F);
        cpst.alpha01.assign(cpst.ext_alpha_h, 0.5F);
        cpst.edge_alpha_00.assign(cpst.edge_ext_alpha_h, 0.25F);
        cpst.edge_alpha_01.assign(cpst.edge_ext_alpha_h, 0.5F);
        return cpst;
    };
    const auto render = [&](const auto& cpst) {
        const auto seam = makeSeam(cpst.factor_width, cpst.factor_width / 8);
        DjiEisCpuCylinderOptions options;
        options.stitch_width = 0.25F;
        options.effect_control = {std::int32_t(source_height), 0};
        return renderDjiEisCpuCylinderRgba16Float(makeIdentityMesh(), source.view(),
            source.view(), seam.view(), 32, 128, cpst, options);
    };
    auto native = make_flat_cpst(128);
    const auto expected = render(native);
    require(expected.ok(), "Native flat-field compensation render failed");
    for (const auto width : {16U, 32U, 64U}) {
        auto reduced = make_flat_cpst(width);
        const auto compressed = render(reduced);
        require(compressed.ok() && compressed.value().half_bits != expected.value().half_bits,
                "Fixture must expose the narrowed compensation band");
        require(internal::scaleCompensationAlphaForCylinder(reduced, 128, source_height).ok(),
                "Reduced overlap compensation scaling failed");
        require(reduced.validate().ok(), "Scaled compensation payload is invalid");
        const auto corrected = render(reduced);
        require(corrected.ok() && corrected.value().half_bits == expected.value().half_bits,
                "Overlap resolution changed the rendered color transition");
    }
    const auto before = native.alpha00;
    require(internal::scaleCompensationAlphaForCylinder(native, 128, source_height).ok() &&
                native.alpha00 == before, "Native compensation changed");
    auto invalid = make_flat_cpst(16);
    const auto unchanged = invalid.alpha00;
    require(!internal::scaleCompensationAlphaForCylinder(invalid, 0, source_height) &&
                !internal::scaleCompensationAlphaForCylinder(invalid, 1024, source_height) &&
                invalid.alpha00 == unchanged, "Invalid scale mutated compensation");
}

void testCpstStrictBoundaryDoesNotAdjust() {
    constexpr std::size_t width = 4U;
    constexpr std::size_t height = 4U;
    constexpr std::array<std::uint16_t, 4U> raw{
        0x3266U, 0x3666U, 0x38cdU, 0x3c00U};
    const auto texture0 = makeUniformHalf(width, height, raw);
    const auto texture1 = makeUniformHalf(width, height, raw);
    const auto seam = makeSeam(width, 1U);
    const auto cpst = makeCpstFixture(width);
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.25F;
    options.effect_control = {static_cast<std::int32_t>(height), 0};
    const auto rendered =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            makeIdentityMesh(),
            texture0.view(),
            texture1.view(),
            seam.view(),
            width,
            height,
            cpst,
            options);
    require(rendered.ok(), "CPST 严格边界 fixture 渲染失败");

    // 4×4 framebuffer 的 row1/row2 像素中心分别精确为 0.375/0.625，
    // 也就是 stitch_width=.25 的 lower/upper。直接 metallib 探针确认两行
    // 都不进入 `>`/`<` 的 CPST 区间；若误减 1/65536，row1 会被错误校正。
    for (const std::size_t y : {1U, 2U}) {
        for (std::size_t x = 0U; x < width; ++x) {
            const std::uint16_t* pixel =
                rendered.value().half_bits.data() +
                (y * width + x) * 4U;
            require(pixel[0] == raw[0] && pixel[1] == raw[1] &&
                        pixel[2] == raw[2] && pixel[3] == raw[3],
                    "CPST 在 lower/upper 严格边界错误执行校正");
        }
    }
}

void testCylinderAttachmentUsesTowardZero() {
    // 最小 Metal fragment 不采纹理、不做颜色公式，直接返回下面四个精确
    // binary32 常量到 RGBA16Float attachment。build 26798 所在 Apple GPU
    // 读回依次为 3400/b400/3c00/bc00；RNE 则会得到下一格
    // 3401/b401/3c01/bc01。该探针把 attachment RTZ 与 CPST 复合算术误差
    // 完全分离，也解释了为何“采样结果已是 half”的旧 global oracle 无法
    // 单独判别最终 attachment 舍入。
    constexpr std::array<float, 4U> values{
        0.25018310546875F,
        -0.25018310546875F,
        1.000732421875F,
        -1.000732421875F,
    };
    constexpr std::array<std::uint16_t, 4U> expected{
        0x3400U, 0xb400U, 0x3c00U, 0xbc00U};
    for (std::size_t index = 0U; index < values.size(); ++index) {
        require(panostitchkit::encodeIeee754Binary16TowardZero(
                    values[index]) == expected[index],
                "CPU RTZ 编码未匹配最小 Metal attachment oracle");
        require(panostitchkit::encodeIeee754Binary16(values[index]) !=
                    expected[index],
                "attachment 舍入判别 fixture 没有区分 RNE 与 RTZ");
    }
}

void testCpstMatchesMetallibOracleBitForBit() {
    constexpr std::size_t width = 8U;
    constexpr std::size_t height = 16U;
    constexpr std::array<std::uint16_t, 4U> raw{
        0x3266U, 0x3666U, 0x38cdU, 0x3c00U};
    const auto texture0 = makeUniformHalf(width, height, raw);
    const auto texture1 = makeUniformHalf(width, height, raw);
    const auto seam = makeSeam(width, 4U);
    const auto cpst = makeCpstFixture();
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.25F;
    options.effect_control = {static_cast<std::int32_t>(height), 0};
    const auto rendered =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            makeIdentityMesh(),
            texture0.view(),
            texture1.view(),
            seam.view(),
            width,
            height,
            cpst,
            options);
    require(rendered.ok(), "ordinary CPST cylinder 渲染失败");

    // 直接运行 build 26798 pano.metallib
    // rectEisCpuCylinderSamplingShader 得到的 RGBA16Float 位型。fixture 同时
    // 覆盖 factor00/01、alpha 的 G/R 换序、两组 edge 加性修正、严格区间
    // 边界以及 fragment 输出到 half attachment 的 RTZ 收窄。
    constexpr std::array<std::size_t, 8U> adjusted_rows{
        2U, 3U, 4U, 5U, 10U, 11U, 12U, 13U};
    constexpr std::array<std::uint16_t, 8U * width * 3U> expected_rgb{
        // row 2
        11859, 13706, 14606, 12096, 13765, 14635, 12311, 13825, 14665, 12430, 13884, 14695, 12549, 13944, 14725, 12668, 14003, 14754, 12787, 14063, 14784, 12906, 14122, 14814,
        // row 3
        12273, 13761, 14589, 12369, 13805, 14612, 12459, 13850, 14634, 12548, 13895, 14656, 12637, 13939, 14679, 12726, 13984, 14701, 12815, 14028, 14723, 12905, 14073, 14745,
        // row 4
        12504, 13840, 14626, 12570, 13872, 14642, 12635, 13905, 14658, 12700, 13938, 14674, 12765, 13970, 14691, 12830, 14003, 14707, 12896, 14035, 14723, 12961, 14068, 14740,
        // row 5
        12731, 13922, 14669, 12773, 13943, 14680, 12815, 13964, 14690, 12857, 13985, 14701, 12899, 14006, 14711, 12941, 14027, 14722, 12983, 14048, 14732, 13025, 14069, 14743,
        // row 10
        13539, 14178, 14226, 13494, 14140, 14186, 13450, 14103, 14146, 13405, 14065, 14106, 13360, 14027, 14066, 13315, 13989, 14026, 13230, 13951, 13986, 13140, 13914, 13945,
        // row 11
        13412, 14162, 14377, 13380, 14131, 14361, 13347, 14101, 14346, 13314, 14070, 14325, 13252, 14040, 14294, 13187, 14009, 14263, 13121, 13979, 14231, 13056, 13948, 14200,
        // row 12
        13146, 14038, 14482, 13119, 14025, 14475, 13093, 14011, 14468, 13066, 13998, 14461, 13039, 13985, 14455, 13012, 13971, 14448, 12985, 13958, 14441, 12959, 13944, 14435,
        // row 13
        12983, 13963, 14521, 12974, 13959, 14519, 12965, 13954, 14516, 12956, 13950, 14514, 12947, 13945, 14512, 12938, 13941, 14510, 12929, 13936, 14507, 12921, 13932, 14505,
    };
    std::array<bool, height> is_adjusted{};
    for (std::size_t row_index = 0U;
         row_index < adjusted_rows.size(); ++row_index) {
        const std::size_t y = adjusted_rows[row_index];
        is_adjusted[y] = true;
        for (std::size_t x = 0U; x < width; ++x) {
            for (std::size_t channel = 0U; channel < 3U; ++channel) {
                const std::size_t actual_index =
                    (y * width + x) * 4U + channel;
                const std::size_t expected_index =
                    (row_index * width + x) * 3U + channel;
                require(rendered.value().half_bits[actual_index] ==
                            expected_rgb[expected_index],
                        "CPST cylinder 未逐 half-bit 匹配 metallib oracle");
            }
        }
    }
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            const std::uint16_t* pixel =
                rendered.value().half_bits.data() +
                (y * width + x) * 4U;
            require(pixel[3] == raw[3], "CPST 错误修改了原图 alpha");
            if (!is_adjusted[y]) {
                require(pixel[0] == raw[0] && pixel[1] == raw[1] &&
                            pixel[2] == raw[2],
                        "CPST 严格区间之外仍发生颜色校正");
            }
        }
    }
}

void testCpstValidationFailsClosed() {
    constexpr std::size_t width = 8U;
    constexpr std::size_t height = 16U;
    constexpr std::array<std::uint16_t, 4U> raw{
        0x3266U, 0x3666U, 0x38cdU, 0x3c00U};
    const auto texture0 = makeUniformHalf(width, height, raw);
    const auto texture1 = makeUniformHalf(width, height, raw);
    const auto seam = makeSeam(width, 4U);
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.25F;
    options.effect_control = {static_cast<std::int32_t>(height), 0};
    const auto rejected = [&](const auto& cpst) {
        return !panostitchkit::renderDjiEisCpuCylinderRgba16Float(
                    makeIdentityMesh(),
                    texture0.view(),
                    texture1.view(),
                    seam.view(),
                    width,
                    height,
                    cpst,
                    options).ok();
    };

    auto invalid = makeCpstFixture();
    invalid.valid = false;
    require(rejected(invalid), "CPST 未拒绝 valid=false payload");
    invalid = makeCpstFixture();
    invalid.alpha00[0] = 1.01F;
    require(rejected(invalid), "CPST 未拒绝超出 [0,1] 的 alpha");
    invalid = makeCpstFixture();
    invalid.mean_gray01[3] =
        std::numeric_limits<float>::quiet_NaN();
    require(rejected(invalid), "CPST 未校验 shader 未读取的 mean-gray");
    invalid = makeCpstFixture();
    invalid.edge_cr_00.pop_back();
    require(rejected(invalid), "CPST 未拒绝残缺 edge factor");

    // seam/core 高度只有 4，alpha 业务范围则以 16 行 Cylinder 原图为
    // 上限。这个夹具必须被接受，防止任一层重新把 ext_alpha_h 绑定到
    // core seam 高度。
    auto taller_than_core = makeCpstFixture();
    taller_than_core.ext_alpha_h = 8;
    taller_than_core.alpha00.resize(8U, 0.5F);
    taller_than_core.alpha01.resize(8U, 0.5F);
    require(taller_than_core.ext_alpha_h >
                static_cast<std::int32_t>(seam.height) &&
                static_cast<std::size_t>(taller_than_core.ext_alpha_h) <=
                    height &&
                !rejected(taller_than_core),
            "CPST 错误拒绝了 coreH < ext_alpha_h <= 源图高度");

    invalid = makeCpstFixture();
    invalid.ext_alpha_h = static_cast<std::int32_t>(height + 1U);
    invalid.alpha00.resize(height + 1U, 0.5F);
    invalid.alpha01.resize(height + 1U, 0.5F);
    require(rejected(invalid), "CPST 未拒绝超过原图高度的 alpha 纹理");
}

void testEffectControlPaddingAppliesToBothPixelPaths() {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = 2U;
    mesh.height = 2U;
    mesh.master.assign(4U, {0.1F, 0.5F});
    mesh.slave = mesh.master;
    constexpr std::array<std::uint16_t, 4U> half_raw{
        0x3400U, 0x3800U, 0x3a00U, 0x3c00U};
    const auto half0 = makeUniformHalf(4U, 4U, half_raw);
    const auto half1 = makeUniformHalf(4U, 4U, half_raw);
    const auto seam8 = makeSeam(4U, 2U);

    panostitchkit::DjiEisCpuCylinderOptions no_padding;
    no_padding.stitch_width = 0.5F;
    no_padding.effect_control = {4, 0};
    const auto half_visible =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            mesh,
            half0.view(),
            half1.view(),
            seam8.view(),
            4U,
            4U,
            no_padding);
    require(half_visible.ok() &&
                half_visible.value().half_bits[0] == half_raw[0],
            "half cylinder 无 padding 基线采样错误");

    panostitchkit::DjiEisCpuCylinderOptions padded = no_padding;
    padded.effect_control = {4, 1};
    const auto half_black =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            mesh,
            half0.view(),
            half1.view(),
            seam8.view(),
            4U,
            4U,
            padded);
    require(half_black.ok() && half_black.value().half_bits[0] == 0U &&
                half_black.value().half_bits[1] == 0U &&
                half_black.value().half_bits[2] == 0U &&
                half_black.value().half_bits[3] == 0x3c00U,
            "half cylinder 未按 (uv-.5)/scale+.5 应用 padding");

    constexpr std::array<std::uint16_t, 4U> uint_raw{
        1000U, 2000U, 3000U, 65535U};
    const auto uint0 = makeUniformUint16(4U, 4U, uint_raw);
    const auto uint1 = makeUniformUint16(4U, 4U, uint_raw);
    const auto uint_seam = makeUniformUint16(4U, 2U, uint_raw);
    const auto uint_black = panostitchkit::renderDjiEisCpuCylinderRgba16(
        mesh,
        uint0.view(),
        uint1.view(),
        uint_seam.view(),
        4U,
        4U,
        padded);
    require(uint_black.ok() && uint_black.value().pixels[0] == 0U &&
                uint_black.value().pixels[1] == 0U &&
                uint_black.value().pixels[2] == 0U &&
                uint_black.value().pixels[3] == 65535U,
            "16UI cylinder 未共用正式 padding UV 变换");

    panostitchkit::DjiEisCpuCylinderOptions singular = no_padding;
    singular.effect_control = {2, 1};
    require(!panostitchkit::renderDjiEisCpuCylinderRgba16Float(
                 mesh,
                 half0.view(),
                 half1.view(),
                 seam8.view(),
                 4U,
                 4U,
                 singular).ok(),
            "half cylinder 未拒绝 scale=0 的 EffectControl");
    require(!panostitchkit::renderDjiEisCpuCylinderRgba16(
                 mesh,
                 uint0.view(),
                 uint1.view(),
                 uint_seam.view(),
                 4U,
                 4U,
                 singular).ok(),
            "16UI cylinder 未拒绝 scale=0 的 EffectControl");
}

}  // namespace

int main() {
    testReducedOverlapPreservesCompensationExtent();
    testCylinderAttachmentUsesTowardZero();
    testCpstStrictBoundaryDoesNotAdjust();
    testCpstMatchesMetallibOracleBitForBit();
    testCpstValidationFailsClosed();
    testEffectControlPaddingAppliesToBothPixelPaths();
    std::cout << "cylinder CPST tests passed\n";
    return 0;
}
