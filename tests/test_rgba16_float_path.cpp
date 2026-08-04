#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::uint16_t half(float value) {
    return panostitchkit::encodeIeee754Binary16(value);
}

panostitchkit::Rgba16FloatImage makeUniformHalfImage(
    std::size_t width,
    std::size_t height,
    const std::array<float, 4>& rgba) {
    auto allocated = panostitchkit::Rgba16FloatImage::allocate(width, height);
    require(allocated.ok(), "无法分配 RGBA16Float 测试图像");
    auto image = std::move(allocated).value();
    for (std::size_t index = 0U; index < width * height; ++index) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            image.half_bits[index * 4U + channel] = half(rgba[channel]);
        }
    }
    return image;
}

panostitchkit::DjiEisDualCameraCpuMesh makeConstantUvMesh(float u,
                                                           float v) {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = 2U;
    mesh.height = 2U;
    mesh.master.assign(4U, {u, v});
    mesh.slave.assign(4U, {u, v});
    return mesh;
}

void testBinary16CodecAndImageContract() {
    require(half(0.0F) == 0x0000U, "+0 的 binary16 位型错误");
    require(half(-0.0F) == 0x8000U, "-0 的 binary16 符号位丢失");
    require(half(1.0F) == 0x3c00U, "1.0 的 binary16 位型错误");
    require(half(-2.0F) == 0xc000U, "-2.0 的 binary16 位型错误");
    require(half(65504.0F) == 0x7bffU, "最大有限 binary16 位型错误");
    require(half(std::numeric_limits<float>::infinity()) == 0x7c00U,
            "正无穷没有保留为 binary16 无穷");
    require((half(std::numeric_limits<float>::quiet_NaN()) & 0x7e00U) ==
                0x7e00U,
            "NaN 没有收敛为 binary16 安静 NaN");

    // 1.00048828125 正好位于 0x3c00 与 0x3c01 中间，应取偶数尾数。
    require(half(1.00048828125F) == 0x3c00U,
            "binary16 tie-to-even 的偶数向下舍入错误");
    // 该值位于 0x3c01 与 0x3c02 中间，应取偶数尾数 0x3c02。
    require(half(1.00146484375F) == 0x3c02U,
            "binary16 tie-to-even 的偶数向上舍入错误");
    require(panostitchkit::encodeIeee754Binary16(44.0F / 255.0F) ==
                0x3186U &&
                panostitchkit::encodeIeee754Binary16TowardZero(
                    44.0F / 255.0F) == 0x3185U,
            "binary16 RNE/RTZ kernel 舍入没有显式区分");
    require(panostitchkit::decodeIeee754Binary16(0x0001U) ==
                std::ldexp(1.0F, -24),
            "最小 binary16 次正规数解码错误");
    for (std::uint32_t code = 0U; code <= 0xffffU; ++code) {
        const auto bits = static_cast<std::uint16_t>(code);
        const bool is_nan = (bits & 0x7c00U) == 0x7c00U &&
                            (bits & 0x03ffU) != 0U;
        if (!is_nan) {
            require(half(panostitchkit::decodeIeee754Binary16(bits)) == bits,
                    "有限值/无穷的 binary16 全位型往返不保真");
        }
    }

    auto allocated = panostitchkit::Rgba16FloatImage::allocate(2U, 2U);
    require(allocated.ok(), "RGBA16Float 合法尺寸分配失败");
    require(allocated.value().row_stride == 16U,
            "RGBA16Float 紧密行跨度错误");
    require(allocated.value().half_bits.size() == 16U,
            "RGBA16Float half 位型数量错误");
    require(allocated.value().view().validate().ok(),
            "新分配的 RGBA16Float 视图未通过校验");

    panostitchkit::ConstRgba16FloatImageView bad_stride =
        allocated.value().view();
    bad_stride.row_stride = 15U;
    require(!bad_stride.validate().ok(),
            "RGBA16Float 未拒绝不足或未对齐的行跨度");
}

void testPanoRectHalfToBgra8Mrt() {
    const auto mesh = makeConstantUvMesh(0.5F, 0.5F);
    panostitchkit::DjiPanoRectMaskPair masks;
    masks.camera_0_master.width = 1U;
    masks.camera_0_master.height = 1U;
    masks.camera_0_master.encoded_red = {255U};
    masks.camera_1_slave.width = 1U;
    masks.camera_1_slave.height = 1U;
    masks.camera_1_slave.encoded_red = {128U};

    // 原图 alpha 故意与 mask 不同，用于确认 fragment 替换 alpha。
    const auto master = makeUniformHalfImage(
        2U, 2U, {0.25F, 0.5F, 0.75F, 0.125F});
    const auto slave = makeUniformHalfImage(
        2U, 2U, {1.0F, 0.125F, 0.0F, 0.875F});

    const auto remap = panostitchkit::rasterizeDjiPanoRectCpuMesh(
        mesh, masks, 2U, 2U);
    require(remap.ok(), "ordinary PanoRect 测试 remap 构建失败");
    const auto reference = panostitchkit::renderDjiPanoRectCpuRemapBgra8(
        master.view(), slave.view(), remap.value());
    const auto fused = panostitchkit::renderDjiPanoRectCpuMeshBgra8(
        mesh, masks, 2U, 2U, master.view(), slave.view());
    require(reference.ok(), "ordinary half→BGRA8 remap 渲染失败");
    require(fused.ok(), "ordinary half→BGRA8 mesh 融合渲染失败");
    require(reference.value().upper.format ==
                panostitchkit::PixelFormat::bgra8 &&
                reference.value().lower.format ==
                panostitchkit::PixelFormat::bgra8,
            "ordinary PanoRect MRT 没有声明物理 BGRA8 格式");
    require(reference.value().upper.pixels == fused.value().upper.pixels &&
                reference.value().lower.pixels == fused.value().lower.pixels,
            "PanoRect 融合入口与 remap 参考入口数值不一致");

    // 局部行入口必须与完整 raster 的对应行逐字节一致；
    // 用空间渐变图排除错误复用局部 y 坐标仍能通过的假阳性。
    panostitchkit::DjiEisDualCameraCpuMesh identity_mesh;
    identity_mesh.width = 2U;
    identity_mesh.height = 2U;
    identity_mesh.master = {
        {0.0F, 0.0F}, {1.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 1.0F}};
    identity_mesh.slave = identity_mesh.master;
    auto gradient_allocated =
        panostitchkit::Rgba16FloatImage::allocate(4U, 4U);
    require(gradient_allocated.ok(), "无法分配 PanoRect 局部行渐变图");
    auto gradient = std::move(gradient_allocated).value();
    for (std::size_t y = 0U; y < 4U; ++y) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            const std::size_t offset = (y * 4U + x) * 4U;
            gradient.half_bits[offset] = half(static_cast<float>(x) / 4.0F);
            gradient.half_bits[offset + 1U] =
                half(static_cast<float>(y) / 4.0F);
            gradient.half_bits[offset + 2U] =
                half(static_cast<float>(x + y) / 8.0F);
            gradient.half_bits[offset + 3U] = half(1.0F);
        }
    }
    const auto full_gradient = panostitchkit::renderDjiPanoRectCpuMeshBgra8(
        identity_mesh,
        masks,
        5U,
        6U,
        gradient.view(),
        gradient.view());
    const auto middle_rows =
        panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
            identity_mesh,
            masks,
            5U,
            6U,
            2U,
            3U,
            gradient.view(),
            gradient.view());
    require(full_gradient.ok() && middle_rows.ok(),
            "PanoRect 局部行等价性 fixture 渲染失败");
    require(middle_rows.value().upper.width == 5U &&
                middle_rows.value().upper.height == 3U &&
                middle_rows.value().lower.width == 5U &&
                middle_rows.value().lower.height == 3U,
            "PanoRect 局部行返回尺寸错误");
    const auto require_matching_rows = [&](const panostitchkit::Image& full,
                                           const panostitchkit::Image& rows,
                                           const char* message) {
        for (std::size_t y = 0U; y < rows.height; ++y) {
            for (std::size_t byte = 0U; byte < rows.row_stride; ++byte) {
                require(rows.pixels[y * rows.row_stride + byte] ==
                            full.pixels[(y + 2U) * full.row_stride + byte],
                        message);
            }
        }
    };
    require_matching_rows(full_gradient.value().upper,
                          middle_rows.value().upper,
                          "PanoRect upper 局部行与完整 raster 不一致");
    require_matching_rows(full_gradient.value().lower,
                          middle_rows.value().lower,
                          "PanoRect lower 局部行与完整 raster 不一致");
    require(!panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
                 identity_mesh,
                 masks,
                 5U,
                 6U,
                 2U,
                 0U,
                 gradient.view(),
                 gradient.view())
                 .ok() &&
                !panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
                     identity_mesh,
                     masks,
                     5U,
                     6U,
                     5U,
                     2U,
                     gradient.view(),
                     gradient.view())
                     .ok(),
            "PanoRect 局部行入口没有拒绝空或越界区间");

    // 物理顺序是 B,G,R,A；0.5*255 的 tie 必须按 RNE 得到偶数 128。
    constexpr std::array<std::uint8_t, 4> expected_master{
        191U, 128U, 64U, 255U};
    // mask=128 sRGB 经 EOTF、half 采样、BGRA8 写回后 alpha 为 55。
    constexpr std::array<std::uint8_t, 4> expected_slave{
        0U, 32U, 255U, 55U};
    for (std::size_t pixel = 0U; pixel < 4U; ++pixel) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            require(reference.value().lower.pixels[pixel * 4U + channel] ==
                        expected_master[channel],
                    "master/lower 的 half→BGRA8 量化或通道顺序错误");
            require(reference.value().upper.pixels[pixel * 4U + channel] ==
                        expected_slave[channel],
                    "slave/upper 的 half→BGRA8 量化、mask 或通道顺序错误");
        }
    }

    panostitchkit::DjiPanoRectCpuRemap invalid;
    invalid.output_width = 1U;
    invalid.output_height = 1U;
    invalid.points.resize(1U);
    const auto transparent = panostitchkit::renderDjiPanoRectCpuRemapBgra8(
        master.view(), slave.view(), invalid);
    require(transparent.ok(), "PanoRect 无效 UV/valid=0 渲染失败");
    require(transparent.value().upper.pixels ==
                std::vector<std::uint8_t>(4U, 0U) &&
                transparent.value().lower.pixels ==
                std::vector<std::uint8_t>(4U, 0U),
            "PanoRect 越界 MRT 没有输出透明黑");

    // valid 位不能替调用方掩盖损坏的 UV；尤其 NaN 不得进入 floor/整数转换。
    invalid.points[0U].valid = 3U;
    invalid.points[0U].slave_u = -0.25F;
    invalid.points[0U].slave_v = 0.5F;
    invalid.points[0U].master_u =
        std::numeric_limits<float>::quiet_NaN();
    invalid.points[0U].master_v = 0.5F;
    const auto malformed = panostitchkit::renderDjiPanoRectCpuRemapBgra8(
        master.view(), slave.view(), invalid);
    require(malformed.ok(), "PanoRect 损坏 UV 的安全透明输出失败");
    require(malformed.value().upper.pixels ==
                std::vector<std::uint8_t>(4U, 0U) &&
                malformed.value().lower.pixels ==
                std::vector<std::uint8_t>(4U, 0U),
            "PanoRect valid=1 的越界/NaN UV 被错误 clamp 到边缘");
}

void testOrdinaryCylinderConsumesBgra8Seam() {
    const auto mesh = makeConstantUvMesh(0.5F, 0.5F);
    const auto slave = makeUniformHalfImage(
        2U, 2U, {0.25F, 0.5F, 0.75F, 1.0F});
    const auto master = makeUniformHalfImage(
        2U, 2U, {0.5F, 0.25F, 0.125F, 1.0F});
    auto seam = panostitchkit::Image::allocate(
        4U, 2U, panostitchkit::PixelFormat::bgra8);
    require(seam.ok(), "无法分配 ordinary cylinder BGRA8 seam");
    for (std::size_t pixel = 0U; pixel < 8U; ++pixel) {
        // 物理 BGRA = 30,20,10,40。
        seam.value().pixels[pixel * 4U] = 30U;
        seam.value().pixels[pixel * 4U + 1U] = 20U;
        seam.value().pixels[pixel * 4U + 2U] = 10U;
        seam.value().pixels[pixel * 4U + 3U] = 40U;
    }
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.5F;
    const auto rendered =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            mesh,
            slave.view(),
            master.view(),
            seam.value().view(),
            4U,
            4U,
            options);
    require(rendered.ok(), "ordinary half/BGRA8 cylinder 渲染失败");

    const std::array<std::uint16_t, 4> expected_slave{
        half(0.25F), half(0.5F), half(0.75F), half(1.0F)};
    const std::array<std::uint16_t, 4> expected_master{
        half(0.5F), half(0.25F), half(0.125F), half(1.0F)};
    const std::array<std::uint16_t, 4> expected_seam{
        half(panostitchkit::roundToIeee754Binary16(10.0F / 255.0F)),
        half(panostitchkit::roundToIeee754Binary16(20.0F / 255.0F)),
        half(panostitchkit::roundToIeee754Binary16(30.0F / 255.0F)),
        half(panostitchkit::roundToIeee754Binary16(40.0F / 255.0F)),
    };
    const auto check_row = [&](std::size_t y,
                               const std::array<std::uint16_t, 4>& expected,
                               const char* label) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            for (std::size_t channel = 0U; channel < 4U; ++channel) {
                require(rendered.value().half_bits[
                            (y * 4U + x) * 4U + channel] ==
                            expected[channel],
                        label);
            }
        }
    };
    check_row(0U, expected_slave, "cylinder 顶部没有采 half slave 原图");
    check_row(1U, expected_seam, "cylinder 中央没有按逻辑 RGBA 采 BGRA8 seam");
    check_row(2U, expected_seam, "cylinder 中央 seam 下半段数值错误");
    check_row(3U, expected_master, "cylinder 底部没有采 half master 原图");

    auto wrong_format = panostitchkit::Image::allocate(
        4U, 2U, panostitchkit::PixelFormat::rgba8);
    require(wrong_format.ok(), "无法分配错误格式 seam fixture");
    const auto rejected =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            mesh,
            slave.view(),
            master.view(),
            wrong_format.value().view(),
            4U,
            4U,
            options);
    require(!rejected.ok(),
            "ordinary cylinder 没有拒绝非 BGRA8 的 AI seam");
}

void testOrdinaryGlobalRotationPreservesHalfDomain() {
    auto source = panostitchkit::Rgba16FloatImage::allocate(4U, 2U);
    require(source.ok(), "无法分配 half global 几何测试图");
    for (std::size_t y = 0U; y < 2U; ++y) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            const float red = static_cast<float>(1U + y * 4U + x);
            std::uint16_t* pixel =
                source.value().half_bits.data() + (y * 4U + x) * 4U;
            pixel[0] = half(red);
            pixel[1] = half(red + 8.0F);
            pixel[2] = half(red + 16.0F);
            pixel[3] = half(1.0F);
        }
    }
    const auto rendered =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
            source.value().view(), panostitchkit::DjiEisGlobalRotation3{});
    require(rendered.ok(), "ordinary half global 渲染失败");
    constexpr std::array<float, 8> expected_red{
        6.0F, 5.0F, 8.0F, 7.0F,
        2.0F, 1.0F, 4.0F, 3.0F,
    };
    for (std::size_t index = 0U; index < expected_red.size(); ++index) {
        require(rendered.value().half_bits[index * 4U] ==
                    half(expected_red[index]),
                "half global 没有复用既有球面坐标/V 方向");
    }

    // 直接运行 rectEisCylinderRotateSamplingShader 得到的 RGBA16Float
    // metallib oracle。输入故意使用跨度很大的 half 位型，使 1/256 采样权重、
    // FMA 顺序或 sampler half 收窄任一变化都会产生逐 bit 差异；颜色已是
    // half-exact，因此该 fixture 本身不能区分 attachment RNE/RTZ。
    auto adversarial = panostitchkit::Rgba16FloatImage::allocate(4U, 2U);
    require(adversarial.ok(), "无法分配 half global metallib oracle 输入");
    for (std::size_t y = 0U; y < 2U; ++y) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            const auto code = static_cast<std::uint16_t>(
                (123U + y * 30011U + x * 9973U) & 0x7bffU);
            std::uint16_t* pixel = adversarial.value().half_bits.data() +
                (y * 4U + x) * 4U;
            pixel[0] = code;
            pixel[1] = half(0.25F);
            pixel[2] = half(0.5F);
            pixel[3] = half(1.0F);
        }
    }
    panostitchkit::DjiEisGlobalRotation3 osv_frame_0;
    osv_frame_0.values = {
         0.995196784359F, -0.057576006599F,  0.079172999604F,
         0.063764090487F,  0.994912907697F, -0.077990043358F,
        -0.074279883996F,  0.082663834673F,  0.993805408151F,
    };
    const auto oracle =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
            adversarial.value().view(), osv_frame_0);
    require(oracle.ok(), "half global metallib oracle 渲染失败");
    constexpr std::array<std::uint16_t, 8> expected_oracle_red{
        12624U, 29110U, 27552U, 24042U,
        14093U, 21782U, 29018U, 18994U,
    };
    for (std::size_t index = 0U;
         index < expected_oracle_red.size(); ++index) {
        require(oracle.value().half_bits[index * 4U] ==
                    expected_oracle_red[index],
                "half global 未逐 bit 匹配 ordinary metallib oracle");
    }

    // 高度 >= 8 进入并行分支；HDR、负值和非 UNORM 小数必须保留在 half 域。
    const std::array<float, 4> hdr_values{
        2.0F, -0.5F, 0.333251953125F, 1.0F};
    const auto uniform = makeUniformHalfImage(64U, 32U, hdr_values);
    const auto parallel =
        panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
            uniform.view(), panostitchkit::DjiEisGlobalRotation3{});
    require(parallel.ok(), "并行 ordinary half global 渲染失败");
    for (std::size_t index = 0U;
         index < parallel.value().half_bits.size(); index += 4U) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            require(parallel.value().half_bits[index + channel] ==
                        half(hdr_values[channel]),
                    "half global 把 HDR/负值错误地按 uint16 UNORM 处理");
        }
    }
}

}  // namespace

int main() {
    testBinary16CodecAndImageContract();
    testPanoRectHalfToBgra8Mrt();
    testOrdinaryCylinderConsumesBgra8Seam();
    testOrdinaryGlobalRotationPreservesHalfDomain();
    std::cout << "rgba16 float path tests passed\n";
    return 0;
}
