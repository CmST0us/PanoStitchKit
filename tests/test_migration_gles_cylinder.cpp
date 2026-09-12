// 迁移等价性对照：GLES CPST Cylinder kernel 包 vs 旧的 GlesComputeBackend。
//
// 同一台机器、同一块 GPU、同一份着色器源码，输出必须**逐位**相同。
//
// 这条是三个网格 operation 里最复杂的一个：除了网格与遮罩，还要传六张逐列
// 补偿查表（因子 ×2、alpha、边缘因子 ×2、边缘 alpha）。它们经
// `pano/contracts/column_compensation.hpp` 传递。用例覆盖三种参与组合——
// 全开、无边缘、连主 alpha 都没有——因为占位纹理的绑定编号错位不会报错，
// 只会让某个 stage 采到别人的表。
//
// 没有可用 GLES 的机器上返回 77（跳过）。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"

#include "pano/contracts/column_compensation.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/kernels/cylinder.hpp"
#include "pano/platforms/gles/mesh_slot.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/platforms/gles/transfer.hpp"

#include "gles_flip_parity.hpp"

namespace {

int failures = 0;

// 板子上量到的是 2/32768 到 9/32768（0.006%–0.03%）。上限与 pano_rect 那条同为
// 0.5%，理由见 `gles_flip_parity.hpp`。
constexpr double kMaxRoundingFraction = 0.005;
constexpr double kMinInvertedFraction = 0.05;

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
    using namespace pano::platforms::gles;

    panostitchkit::GpuComputeSession legacy;
    const panostitchkit::Status legacyReady =
        legacy.initialize(panostitchkit::GpuComputeBackend::opengl_es);
    if (!legacyReady) {
        std::printf("这台机器上没有可用的 GLES 后端：%s\n",
                    legacyReady.message.c_str());
        return 77;
    }

    GlesContext context;
    if (pano::Status ready = context.initialize(); !ready) {
        std::printf("新 provider 无法建立 GLES 上下文：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceInfo().renderer.c_str());
    GlesResourceCache cache(context.api());
    GlesMeshSlot meshSlot(context.api());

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
    unsigned rowOrderGuards = 0;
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

        auto expected = legacy.renderCpstCylinderRgba16Float(
            mesh, slave.view(), master.view(), seam.view(), item.outputWidth,
            item.outputHeight, legacyCpst, legacyOptions);
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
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
        auto actual = kernels::cylinder(
            context, cache, meshSlot, view, compensation, options,
            item.outputWidth, item.outputHeight, masterSpan, slaveSpan,
            seam.pixels, seam.width, seam.height, seam.row_stride);
        if (!actual) {
            check(false, std::string(item.name) + "：新实现失败 " +
                             std::move(actual).error().message());
            continue;
        }

        const auto& want = expected.value();
        const auto& got = actual.value();
        check(got.width == want.width && got.height == want.height,
              std::string(item.name) + "：输出尺寸一致");
        if (got.width != want.width || got.height != want.height) continue;
        check(!allZero(want.half_bits), std::string(item.name) + "：输出不是全零");
        if (!allZero(want.half_bits)) ++nonZero;

        // D-8 之后这一条不再是"逐位相同"，而是"只差光栅舍入"——理由与判据都在
        // `gles_flip_parity.hpp` 的抬头里。
        if (want.half_bits.size() != got.half_bits.size()) {
            check(false, std::string(item.name) + "：样本数不一致");
            continue;
        }
        const psk_test::FlipParity parity = psk_test::compareHalves(
            want.half_bits.data(), got.half_bits.data(), want.half_bits.size());
        psk_test::printParity("同序", parity);
        check(parity.withinRoundingNoise(kMaxRoundingFraction),
              std::string(item.name) +
                  "：与旧实现只差光栅舍入（每处正好一步）");
        // 行序守卫：倒置的参照必须差得多得多。只在参照自身不上下对称时才谈得上。
        const std::vector<std::uint16_t> inverted = psk_test::invertRowsHalves(
            want.half_bits.data(), want.width, want.height, 4U);
        const psk_test::FlipParity symmetry = psk_test::compareHalves(
            want.half_bits.data(), inverted.data(), want.half_bits.size());
        if (symmetry.fraction() <= kMinInvertedFraction) {
            std::printf("      参照上下对称（%.4f%%），"
                        "这一格不含行序信息，守卫跳过\n",
                        symmetry.fraction() * 100.0);
            continue;
        }
        const psk_test::FlipParity against = psk_test::compareHalves(
            inverted.data(), got.half_bits.data(), got.half_bits.size());
        check(against.fraction() > kMinInvertedFraction,
              std::string(item.name) + "：与上下倒置的参照差得多得多（行序守卫）");
        ++rowOrderGuards;
    }

    check(nonZero == sizeof(cases) / sizeof(cases[0]),
          "每条用例都渲染出了非零像素（否则逐位相等是平凡的）");
    std::printf("  行序守卫真的跑过 %u / %zu 格\n", rowOrderGuards,
                sizeof(cases) / sizeof(cases[0]));
    check(rowOrderGuards >= 3U, "行序守卫至少在三格上真的跑过");

    // seam 的线性过滤覆写：只有当 seam 纹理**来自别处**时才起作用。
    //
    // 便利入口 cylinder() 上传的纹理本来就是线性过滤的，所以那条覆写在它身上
    // 是空操作——反向验证时去掉覆写，上面五条用例一条都不失败，就是这么发现
    // 的。产品里 seam 可以是常驻的混合目标，那种纹理初始是 nearest（为了
    // imageStore），必须在采样前归一化，否则接缝会错一个量化级。
    //
    // 这里直接造一张 nearest 的 seam 纹理喂给 encodeCylinder，要求结果与线性
    // 纹理一致——覆写生效才能一致。
    std::printf("\nseam 过滤方式的归一化\n");
    {
        constexpr std::size_t kSeamWidth = 128;
        constexpr std::size_t kSeamHeight = 24;
        const panostitchkit::Image seam = makeSeam(kSeamWidth, kSeamHeight);
        const panostitchkit::Rgba16FloatImage master = makeEye(kEyeSide, kEyeSide, 0.05F);
        const panostitchkit::Rgba16FloatImage slave = makeEye(kEyeSide, kEyeSide, 0.15F);
        const panostitchkit::DjiEisDualCameraCpuMesh mesh = makeMesh(24, 12);
        auto grid = panostitchkit::buildDjiPanoRectCpuGrid(24, 12);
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

        const Payload payload = makePayload(kSeamWidth, 16, 8);
        pano::ColumnCompensationView compensation;
        compensation.factorWidth = kSeamWidth;
        compensation.extAlphaHeight = 16;
        compensation.edgeExtAlphaHeight = 8;
        compensation.master = {payload.y00, payload.cr00, payload.cb00};
        compensation.slave = {payload.y01, payload.cr01, payload.cb01};
        compensation.alphas = {payload.alpha00, payload.alpha01};
        compensation.edgeMaster = {payload.edgeY00, payload.edgeCr00, payload.edgeCb00};
        compensation.edgeSlave = {payload.edgeY01, payload.edgeCr01, payload.edgeCb01};
        compensation.edgeAlphas = {payload.edgeAlpha00, payload.edgeAlpha01};
        kernels::CylinderOptions options;
        options.sourceHeight = float(kEyeSide);

        const pano::Rgba16FloatSpan masterSpan{
            master.half_bits.data(), kEyeSide, kEyeSide,
            kEyeSide * 4U * sizeof(std::uint16_t)};
        const pano::Rgba16FloatSpan slaveSpan{
            slave.half_bits.data(), kEyeSide, kEyeSide,
            kEyeSide * 4U * sizeof(std::uint16_t)};

        // 线性纹理那一路走便利入口。
        auto linearResult = kernels::cylinder(
            context, cache, meshSlot, view, compensation, options, kSeamWidth, 64,
            masterSpan, slaveSpan, seam.pixels, seam.width, seam.height,
            seam.row_stride);
        check(linearResult.operator bool(), "线性 seam 渲染成功");

        // nearest 纹理那一路自己造：槽的描述符把 linearFilter 设成 false。
        const pano::platforms::gles::GlApi& api = context.api();
        auto nearest = cache.texture(
            "probe.seam.nearest",
            pano::platforms::gles::TextureDescriptor{
                pano::platforms::gles::kGlRgba8, kSeamWidth, kSeamHeight, false});
        check(nearest.operator bool(), "建出了 nearest 的 seam 纹理");
        if (nearest && linearResult) {
            std::vector<std::uint8_t> rgba(kSeamWidth * kSeamHeight * 4U);
            for (std::size_t row = 0; row < kSeamHeight; ++row) {
                const std::uint8_t* line = seam.pixels.data() + row * seam.row_stride;
                std::uint8_t* target = rgba.data() + row * kSeamWidth * 4U;
                for (std::size_t column = 0; column < kSeamWidth; ++column) {
                    target[column * 4U + 0U] = line[column * 4U + 2U];
                    target[column * 4U + 1U] = line[column * 4U + 1U];
                    target[column * 4U + 2U] = line[column * 4U + 0U];
                    target[column * 4U + 3U] = line[column * 4U + 3U];
                }
            }
            api.glBindTexture(pano::platforms::gles::kGlTexture2d,
                              nearest.value().object);
            api.glPixelStorei(pano::platforms::gles::kGlUnpackAlignment, 1);
            api.glTexSubImage2D(pano::platforms::gles::kGlTexture2d, 0, 0, 0,
                                static_cast<int>(kSeamWidth),
                                static_cast<int>(kSeamHeight),
                                pano::platforms::gles::kGlRgba,
                                pano::platforms::gles::kGlUnsignedByte, rgba.data());

            auto masterTexture = pano::platforms::gles::uploadRgba16Float(
                api, cache, "probe.master", masterSpan);
            auto slaveTexture = pano::platforms::gles::uploadRgba16Float(
                api, cache, "probe.slave", slaveSpan);
            check(masterTexture.operator bool() && slaveTexture.operator bool(),
                  "探测用的两眼纹理上传成功");
            if (masterTexture && slaveTexture) {
                auto target = kernels::encodeCylinder(
                    context, cache, meshSlot, view, compensation, options,
                    kSeamWidth, 64, masterTexture.value(), slaveTexture.value(),
                    nearest.value().object, kSeamWidth, "probe");
                check(target.operator bool(), "nearest seam 渲染成功");
                auto framebuffer = cache.framebuffer("probe.readback");
                if (target && framebuffer) {
                    // 光栅化现在就写成自上而下（D-8 已统一），读回不再翻。
                    auto got = pano::platforms::gles::readBackRgba16Float(
                        api, framebuffer.value(), target.value(), kSeamWidth, 64,
                        false);
                    check(got.operator bool(), "nearest seam 结果读回成功");
                    if (got) {
                        const auto& a = linearResult.value().half_bits;
                        const auto& b = got.value().half_bits;
                        check(a.size() == b.size() &&
                                  std::memcmp(a.data(), b.data(),
                                              a.size() * sizeof(std::uint16_t)) == 0,
                              "nearest 与线性 seam 纹理给出同一结果（覆写生效）");
                    }
                }
            }
        }
    }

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
        auto rejected = kernels::encodeCylinder(context, cache, meshSlot,
                                                pano::WarpMeshView{}, compensation,
                                                options, 32, 16, 1U, 1U, 1U, 16U);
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
