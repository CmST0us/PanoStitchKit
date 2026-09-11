// 迁移等价性对照：**串接两个已迁 kernel** vs 旧的 fused CpstCylinder→Global。
//
// 这一条验的不是某个 kernel，而是重构的中心主张：**组合已迁的 kernel 能取代
// 那条融合路径，且逐位相同**。
//
// 旧实现为这件事专门写了第三条代码路径 `renderCpstCylinderGlobalRotation`：把
// Cylinder 与 GlobalRotation 两个 stage 编进同一个 command buffer，只提交一次。
// 它存在的唯一理由是当时每个 kernel 的入口都自带 `getBytes:` 读回——想把前一个
// 的输出喂给后一个，就只能读回再传上去。
//
// 新架构里 `encodeCylinder` / `encodeGlobalRotation` 各返回一张**留在 GPU 上**
// 的纹理，加上 `transfer.hpp` 的读回入口，串接就是
// `encodeA → encodeB → readBack`，不需要第三条路径。两者的差别只剩**两次提交
// 而非一次**——那是调度开销，不该改变一个 bit。这个用例就是要证明它确实没改。
//
// 若某天这里出现差异，那说明"提交边界不影响数值"这个前提不成立，届时融合路径
// 就必须作为一条独立的 operation 迁过来，而不是靠组合。
//
// 没有 Metal 设备时返回 77（跳过）。

#include <array>
#include <cmath>
#include <span>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"

#include "psk_global_rotation_metallib.hpp"

#include "pano/contracts/column_compensation.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/kernels/cylinder.hpp"
#include "pano/platforms/metal/kernels/global_rotation.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/platforms/metal/transfer.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

panostitchkit::Rgba16FloatImage makeEye(std::size_t width, std::size_t height,
                                       float bias) {
    auto allocated = panostitchkit::Rgba16FloatImage::allocate(width, height);
    if (!allocated) {
        std::printf("  [FAIL] 无法分配 %zux%zu 眼图\n", width, height);
        ++failures;
        return {};
    }
    panostitchkit::Rgba16FloatImage image = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        std::uint16_t* row = image.half_bits.data() + y * width * 4U;
        for (std::size_t x = 0; x < width; ++x) {
            const float u = (float(x) + 0.5F) / float(width);
            const float v = (float(y) + 0.5F) / float(height);
            const float stripe = ((x / 2U + y / 3U) % 2U) == 0U ? 0.9F : 0.1F;
            const float channels[4] = {u * 0.8F + bias, v * 0.8F + bias, stripe,
                                       1.0F};
            for (unsigned c = 0; c < 4U; ++c) {
                row[x * 4U + c] = panostitchkit::encodeIeee754Binary16(channels[c]);
            }
        }
    }
    return image;
}

panostitchkit::Image makeSeam(std::size_t width, std::size_t height) {
    auto allocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::bgra8);
    if (!allocated) {
        std::printf("  [FAIL] 无法分配 seam\n");
        ++failures;
        return {};
    }
    panostitchkit::Image image = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        std::uint8_t* row = image.pixels.data() + y * image.row_stride;
        for (std::size_t x = 0; x < width; ++x) {
            row[x * 4U + 0U] = static_cast<std::uint8_t>((x * 5U + y * 3U) % 256U);
            row[x * 4U + 1U] = static_cast<std::uint8_t>((x * 11U + y) % 256U);
            row[x * 4U + 2U] = static_cast<std::uint8_t>((x + y * 7U) % 256U);
            row[x * 4U + 3U] = 255U;
        }
    }
    return image;
}

panostitchkit::DjiEisDualCameraCpuMesh makeMesh(std::size_t width,
                                               std::size_t height) {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = width;
    mesh.height = height;
    mesh.master.assign(width * height, {0.0F, 0.0F});
    mesh.slave.assign(width * height, {0.0F, 0.0F});
    mesh.slave_row_begin = 0;
    mesh.slave_row_end = static_cast<std::size_t>(0.65 * double(height));
    mesh.master_row_begin = static_cast<std::size_t>(0.35 * double(height));
    mesh.master_row_end = height;
    for (std::size_t row = mesh.slave_row_begin; row < mesh.slave_row_end; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
            mesh.slave[row * width + column] = {
                float(double(column) / double(width - 1)),
                float(double(row) / double(mesh.slave_row_end - 1))};
        }
    }
    for (std::size_t row = mesh.master_row_begin; row < mesh.master_row_end; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
            mesh.master[row * width + column] = {
                float(double(column) / double(width - 1)),
                float(double(row - mesh.master_row_begin) /
                      double(mesh.master_row_end - mesh.master_row_begin - 1))};
        }
    }
    return mesh;
}

// 因子不能全是 1：那样补偿就是恒等变换，逐位相等会平凡成立。
std::vector<float> makeRow(std::size_t width, float base, float amplitude,
                           unsigned seed) {
    std::vector<float> row(width);
    for (std::size_t index = 0; index < width; ++index) {
        row[index] = base + amplitude *
                                std::sin(float(index * (seed + 1U)) * 0.11F + 0.3F);
    }
    return row;
}

struct Payload {
    std::vector<float> y00, cr00, cb00, y01, cr01, cb01;
    std::vector<float> alpha00, alpha01;
    std::vector<float> meanGray00, meanGray01;
    std::vector<float> edgeY00, edgeCr00, edgeCb00, edgeY01, edgeCr01, edgeCb01;
    std::vector<float> edgeAlpha00, edgeAlpha01;
};

Payload makePayload(std::size_t factorWidth, std::int32_t alphaHeight,
                    std::int32_t edgeAlphaHeight) {
    Payload p;
    p.y00 = makeRow(factorWidth, 1.05F, 0.12F, 1);
    p.cr00 = makeRow(factorWidth, 1.0F, 0.08F, 2);
    p.cb00 = makeRow(factorWidth, 0.98F, 0.06F, 3);
    p.y01 = makeRow(factorWidth, 0.95F, 0.1F, 4);
    p.cr01 = makeRow(factorWidth, 1.02F, 0.07F, 5);
    p.cb01 = makeRow(factorWidth, 1.01F, 0.05F, 6);
    p.meanGray00 = makeRow(factorWidth, 0.5F, 0.1F, 7);
    p.meanGray01 = makeRow(factorWidth, 0.5F, 0.1F, 8);
    if (alphaHeight != 0) {
        const auto width = static_cast<std::size_t>(alphaHeight);
        p.alpha00 = makeRow(width, 0.5F, 0.4F, 9);
        p.alpha01 = makeRow(width, 0.5F, 0.4F, 10);
    }
    if (edgeAlphaHeight != 0) {
        p.edgeY00 = makeRow(factorWidth, 1.03F, 0.09F, 11);
        p.edgeCr00 = makeRow(factorWidth, 1.0F, 0.05F, 12);
        p.edgeCb00 = makeRow(factorWidth, 0.99F, 0.04F, 13);
        p.edgeY01 = makeRow(factorWidth, 0.97F, 0.08F, 14);
        p.edgeCr01 = makeRow(factorWidth, 1.01F, 0.06F, 15);
        p.edgeCb01 = makeRow(factorWidth, 1.0F, 0.03F, 16);
        const auto width = static_cast<std::size_t>(edgeAlphaHeight);
        p.edgeAlpha00 = makeRow(width, 0.5F, 0.35F, 17);
        p.edgeAlpha01 = makeRow(width, 0.5F, 0.35F, 18);
    }
    return p;
}

bool allZero(const std::vector<std::uint16_t>& bits) {
    for (const std::uint16_t value : bits) {
        if ((value & 0x7FFFU) != 0U) return false;
    }
    return true;
}

struct Case {
    const char* name;
    std::size_t gridWidth;
    std::size_t gridHeight;
    std::size_t outputWidth;
    std::size_t outputHeight;
    std::size_t factorWidth;
    std::int32_t alphaHeight;
    std::int32_t edgeAlphaHeight;
};

}  // namespace

int main() {
    using namespace pano::platforms::metal;

    panostitchkit::MetalGpuSession legacy;
    const panostitchkit::Status legacyReady = legacy.initialize();
    if (!legacyReady) {
        std::printf("这台机器上没有可用的 Metal GPU 后端：%s\n",
                    legacyReady.message.c_str());
        return 77;
    }

    MetalContext context;
    if (pano::Status ready = context.initialize(kernels::cylinderShaderSource());
        !ready) {
        std::printf("新 provider 无法建立 Metal 上下文：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceName().c_str());
    if (pano::Status prepared = kernels::prepareCylinder(context); !prepared) {
        check(false, "建 Cylinder 渲染管线：" +
                         std::move(prepared).error().message());
        return 1;
    }
    const std::span<const std::byte> air{
        reinterpret_cast<const std::byte*>(psk_global_rotation_metallib),
        sizeof(psk_global_rotation_metallib)};
    if (pano::Status prepared = kernels::prepareGlobalRotation(context, air);
        !prepared) {
        check(false, "注册 GlobalRotation 的 AIR：" +
                         std::move(prepared).error().message());
        return 1;
    }
    MetalResourceCache cache(context.runtime(), context.device());

    // 一个既不是单位阵、也不是纯轴对齐的旋转：单位阵下 Global 退化成拷贝，
    // 那样这条对照就只在验证 Cylinder。
    panostitchkit::DjiEisGlobalRotation3 legacyRotation;
    legacyRotation.values = {0.936293F,  -0.289629F, 0.198669F,
                             0.312992F,  0.944445F,  -0.099335F,
                             -0.159345F, 0.153792F,  0.975170F};
    pano::platforms::metal::kernels::GlobalRotation3 rotation;
    rotation.values = legacyRotation.values;

    constexpr std::size_t kEyeSide = 64;
    const Case cases[] = {
        // 全开：因子、主 alpha、边缘因子、边缘 alpha 都参与。
        {"全部补偿开启", 24, 12, 128, 64, 128, 16, 8},
        // 没有边缘补偿：三张边缘纹理是占位的，绑定编号必须仍然对齐。
        {"无边缘补偿", 24, 12, 128, 64, 128, 16, 0},
        // 连主 alpha 都没有：四张占位纹理。
        {"连主 alpha 也没有", 24, 12, 128, 64, 128, 0, 0},
        // 换网格密度：mesh slot 要重建 VAO，而且 model UV 也要重算。
        {"更密的网格", 40, 20, 128, 64, 128, 16, 8},
        // 输出换尺寸。
        {"更大的输出", 24, 12, 160, 80, 96, 20, 10},
    };

    unsigned nonZero = 0;
    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const panostitchkit::Rgba16FloatImage master = makeEye(kEyeSide, kEyeSide, 0.05F);
        const panostitchkit::Rgba16FloatImage slave = makeEye(kEyeSide, kEyeSide, 0.15F);
        // 旧实现要求 CPST 因子宽度等于 seam 宽度；新 kernel 也校验这一条。
        const panostitchkit::Image seam = makeSeam(item.factorWidth, 24);
        if (master.half_bits.empty() || slave.half_bits.empty() ||
            seam.pixels.empty()) {
            continue;
        }

        const panostitchkit::DjiEisDualCameraCpuMesh mesh =
            makeMesh(item.gridWidth, item.gridHeight);
        const Payload payload =
            makePayload(item.factorWidth, item.alphaHeight, item.edgeAlphaHeight);

        panostitchkit::DjiPisFlowAiSepCpstPayload legacyCpst;
        legacyCpst.factor_width = item.factorWidth;
        legacyCpst.ext_alpha_h = item.alphaHeight;
        legacyCpst.edge_ext_alpha_h = item.edgeAlphaHeight;
        legacyCpst.y00 = payload.y00;
        legacyCpst.cr00 = payload.cr00;
        legacyCpst.cb00 = payload.cb00;
        legacyCpst.y01 = payload.y01;
        legacyCpst.cr01 = payload.cr01;
        legacyCpst.cb01 = payload.cb01;
        legacyCpst.alpha00 = payload.alpha00;
        legacyCpst.alpha01 = payload.alpha01;
        legacyCpst.mean_gray00 = payload.meanGray00;
        legacyCpst.mean_gray01 = payload.meanGray01;
        legacyCpst.edge_y_00 = payload.edgeY00;
        legacyCpst.edge_cr_00 = payload.edgeCr00;
        legacyCpst.edge_cb_00 = payload.edgeCb00;
        legacyCpst.edge_y_01 = payload.edgeY01;
        legacyCpst.edge_cr_01 = payload.edgeCr01;
        legacyCpst.edge_cb_01 = payload.edgeCb01;
        legacyCpst.edge_alpha_00 = payload.edgeAlpha00;
        legacyCpst.edge_alpha_01 = payload.edgeAlpha01;
        legacyCpst.valid = true;

        panostitchkit::DjiEisCpuCylinderOptions legacyOptions;
        legacyOptions.stitch_width = 0.2F;

        // 旋转后的输出尺寸由 kernel 自己算；两边必须拿到同一组。
        std::size_t rotatedWidth = 0;
        std::size_t rotatedHeight = 0;
        if (pano::Status dims = kernels::validateGlobalRotation(
                rotation, item.outputWidth, item.outputHeight, rotatedWidth,
                rotatedHeight);
            !dims) {
            check(false, std::string(item.name) + "：旋转输出尺寸校验失败 " +
                             std::move(dims).error().message());
            continue;
        }

        auto expected = legacy.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh, slave.view(), master.view(), seam.view(), item.outputWidth,
            item.outputHeight, legacyCpst, legacyRotation, legacyOptions,
            rotatedWidth, rotatedHeight);
        if (!expected) {
            check(false, std::string(item.name) + "：旧的融合路径失败 " +
                             expected.status().message);
            continue;
        }

        auto grid = panostitchkit::buildDjiPanoRectCpuGrid(item.gridWidth,
                                                          item.gridHeight);
        if (!grid) {
            check(false, std::string(item.name) + "：网格构造失败");
            continue;
        }
        pano::WarpMeshView view;
        view.width = mesh.width;
        view.height = mesh.height;
        view.positions = {reinterpret_cast<const float*>(grid.value().vertices.data()),
                          grid.value().vertices.size() * 4U};
        view.indices = grid.value().indices;
        view.masterUv = {reinterpret_cast<const float*>(mesh.master.data()),
                         mesh.master.size() * 2U};
        view.slaveUv = {reinterpret_cast<const float*>(mesh.slave.data()),
                        mesh.slave.size() * 2U};
        view.masterRowBegin = mesh.master_row_begin;
        view.masterRowEnd = mesh.master_row_end;
        view.slaveRowBegin = mesh.slave_row_begin;
        view.slaveRowEnd = mesh.slave_row_end;

        pano::ColumnCompensationView compensation;
        compensation.factorWidth = item.factorWidth;
        compensation.extAlphaHeight = item.alphaHeight;
        compensation.edgeExtAlphaHeight = item.edgeAlphaHeight;
        compensation.master = {payload.y00, payload.cr00, payload.cb00};
        compensation.slave = {payload.y01, payload.cr01, payload.cb01};
        compensation.alphas = {payload.alpha00, payload.alpha01};
        compensation.edgeMaster = {payload.edgeY00, payload.edgeCr00,
                                   payload.edgeCb00};
        compensation.edgeSlave = {payload.edgeY01, payload.edgeCr01,
                                  payload.edgeCb01};
        compensation.edgeAlphas = {payload.edgeAlpha00, payload.edgeAlpha01};
        // Metal 会上传 mean_gray（着色器不用，但要占住 texture 6）。
        compensation.meanGray = {payload.meanGray00, payload.meanGray01};
        check(compensation.validate().operator bool(),
              std::string(item.name) + "：补偿视图通过校验");

        kernels::CylinderOptions options;
        options.stitchWidth = 0.2F;
        options.textureScale = 1.0F;
        options.sourceHeight = float(kEyeSide);

        const pano::Rgba16FloatSpan masterSpan{
            master.half_bits.data(), kEyeSide, kEyeSide,
            kEyeSide * 4U * sizeof(std::uint16_t)};
        const pano::Rgba16FloatSpan slaveSpan{
            slave.half_bits.data(), kEyeSide, kEyeSide,
            kEyeSide * 4U * sizeof(std::uint16_t)};
        // —— 串接：两个 encode 之间的中间纹理**留在 GPU 上**，不读回 ——
        auto masterTexture = cache.uploadTexture(
            "fused.master", kEyeSide, kEyeSide, kPixelFormatRgba16Float,
            masterSpan.data, masterSpan.rowStride);
        auto slaveTexture = cache.uploadTexture(
            "fused.slave", kEyeSide, kEyeSide, kPixelFormatRgba16Float,
            slaveSpan.data, slaveSpan.rowStride);
        auto seamTexture = cache.uploadTexture(
            "fused.seam", seam.width, seam.height, kPixelFormatBgra8Unorm,
            seam.pixels.data(), seam.row_stride);
        if (!masterTexture || !slaveTexture || !seamTexture) {
            check(false, std::string(item.name) + "：上传输入纹理");
            continue;
        }
        auto intermediate = kernels::encodeCylinder(
            context, cache, view, compensation, options, item.outputWidth,
            item.outputHeight, masterTexture.value(), slaveTexture.value(),
            seamTexture.value(), seam.width, "fused_cylinder");
        if (!intermediate) {
            check(false, std::string(item.name) + "：Cylinder 编码失败 " +
                             std::move(intermediate).error().message());
            continue;
        }
        auto rotated = kernels::encodeGlobalRotation(
            context, cache, intermediate.value(), item.outputWidth,
            item.outputHeight, rotation, rotatedWidth, rotatedHeight);
        if (!rotated) {
            check(false, std::string(item.name) + "：GlobalRotation 编码失败 " +
                             std::move(rotated).error().message());
            continue;
        }
        pano::Rgba16FloatBuffer actualBuffer;
        {
            auto allocated =
                pano::Rgba16FloatBuffer::allocate(rotatedWidth, rotatedHeight);
            if (!allocated) {
                check(false, std::string(item.name) + "：分配读回缓冲");
                continue;
            }
            actualBuffer = std::move(allocated).value();
        }
        if (pano::Status read = readBackRgba16Float(
                context, rotated.value(), rotatedWidth, rotatedHeight,
                actualBuffer.half_bits, actualBuffer.rowStride);
            !read) {
            check(false, std::string(item.name) + "：读回失败 " +
                             std::move(read).error().message());
            continue;
        }

        const auto& want = expected.value();
        const auto& got = actualBuffer;
        check(got.width == want.width && got.height == want.height,
              std::string(item.name) + "：输出尺寸一致");
        if (got.width != want.width || got.height != want.height) continue;
        check(!allZero(want.half_bits), std::string(item.name) + "：输出不是全零");
        if (!allZero(want.half_bits)) ++nonZero;

        // 非空洞性：旋转必须真的改变了画面。若 Global 那一级退化成拷贝，这条
        // 对照就只在验证 Cylinder，而"融合能被组合取代"根本没被测到。
        auto cylinderOnly = legacy.renderDjiEisCpstCylinderRgba16Float(
            mesh, slave.view(), master.view(), seam.view(), item.outputWidth,
            item.outputHeight, legacyCpst, legacyOptions);
        if (cylinderOnly) {
            const bool rotationChangedIt =
                cylinderOnly.value().half_bits.size() != want.half_bits.size() ||
                std::memcmp(cylinderOnly.value().half_bits.data(),
                            want.half_bits.data(),
                            want.half_bits.size() * sizeof(std::uint16_t)) != 0;
            check(rotationChangedIt,
                  std::string(item.name) + "：旋转确实改变了画面，不是空操作");
        }

        const bool identical =
            want.half_bits.size() == got.half_bits.size() &&
            std::memcmp(want.half_bits.data(), got.half_bits.data(),
                        want.half_bits.size() * sizeof(std::uint16_t)) == 0;
        check(identical,
              std::string(item.name) + "：串接的结果与旧的融合路径逐位相同");
        if (!identical) {
            std::size_t differing = 0;
            std::size_t first = 0;
            for (std::size_t i = 0; i < want.half_bits.size(); ++i) {
                if (want.half_bits[i] != got.half_bits[i]) {
                    if (differing == 0) first = i;
                    ++differing;
                }
            }
            std::printf("      %zu / %zu 个 half 不同，首个在 index %zu："
                        "旧=0x%04x 新=0x%04x\n",
                        differing, want.half_bits.size(), first,
                        want.half_bits[first], got.half_bits[first]);
        }
    }

    check(nonZero == sizeof(cases) / sizeof(cases[0]),
          "每条用例都渲染出了非零像素（否则逐位相等是平凡的）");

    std::printf("\n拒绝路径\n");
    {
        pano::ColumnCompensationView broken;
        broken.factorWidth = 0;
        check(!broken.validate(), "因子宽度为零被拒绝");
    }
    {
        const std::vector<float> row(8, 1.0F);
        pano::ColumnCompensationView view;
        view.factorWidth = 8;
        view.master = {row, row, row};
        // slave 的三行长度不符。
        const std::vector<float> shortRow(4, 1.0F);
        view.slave = {shortRow, row, row};
        check(!view.validate(), "因子行长度不符被拒绝");
    }
    {
        std::vector<float> row(8, 1.0F);
        row[3] = std::nanf("");
        const std::vector<float> good(8, 1.0F);
        pano::ColumnCompensationView view;
        view.factorWidth = 8;
        view.master = {row, good, good};
        view.slave = {good, good, good};
        check(!view.validate(), "因子含 NaN 被拒绝");
    }
    {
        const std::vector<float> row(8, 1.0F);
        pano::ColumnCompensationView view;
        view.factorWidth = 8;
        view.master = {row, row, row};
        view.slave = {row, row, row};
        view.extAlphaHeight = 8;
        // alpha 缺失。
        check(!view.validate(), "声明了 alpha 却没有给出被拒绝");
    }
    {
        // 因子宽度与 seam 宽度错位：必须在触碰 GPU 之前被拒绝。
        const std::vector<float> row(8, 1.0F);
        pano::ColumnCompensationView compensation;
        compensation.factorWidth = 8;
        compensation.master = {row, row, row};
        compensation.slave = {row, row, row};
        kernels::CylinderOptions options;
        options.sourceHeight = 64.0F;
        // 用一个明显非空的假纹理指针：校验必须在触碰它之前就失败。
        void* fake = reinterpret_cast<void*>(std::uintptr_t{1});
        auto rejected = kernels::encodeCylinder(context, cache,
                                                pano::WarpMeshView{}, compensation,
                                                options, 32, 16, fake, fake, fake,
                                                16U);
        check(!rejected, "因子宽度与 seam 宽度错位被拒绝");
    }
    check(!kernels::CylinderOptions{0.0F, 1.0F, 64.0F}.validate(),
          "stitch_width 为零被拒绝");
    check(!kernels::CylinderOptions{0.2F, 0.0F, 64.0F}.validate(),
          "texture_scale 为零被拒绝");
    // source_height 为零会让 ext_alpha_ratio 变成 inf 或 NaN，而那在着色器里
    // 不会报错，只会整片变黑或变白。
    check(!kernels::CylinderOptions{0.2F, 1.0F, 0.0F}.validate(),
          "source_height 为零被拒绝");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
