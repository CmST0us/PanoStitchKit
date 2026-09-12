// 迁移等价性对照：GLES PanoRect kernel 包 vs 旧的 GlesComputeBackend。
//
// 同一台机器、同一块 GPU、同一份着色器源码，两张 MRT 输出必须**逐位**相同。
//
// 这条比前两条多验证一件事：网格与遮罩现在经
// `pano/contracts/warp_mesh.hpp` 传递，provider 不再调用配方的网格构造器。
// 对照用的网格拓扑由旧实现的 `buildDjiPanoRectCpuGrid` 产生，两侧共用同一份
// ——如果新的传递方式丢了任何一项（位置、索引、行区间），逐位比较立刻失败。
//
// 没有可用 GLES 的机器上返回 77（跳过）。

#include <array>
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

#include "pano/contracts/warp_mesh.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/kernels/pano_rect.hpp"
#include "pano/platforms/gles/mesh_slot.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

#include "gles_flip_parity.hpp"

namespace {

int failures = 0;

// 板子上量到的是 1/16384 到 2/12288（0.006%–0.017%）。给到 0.5% 是为了让
// "边界样本多一点的素材"不至于变红，同时这个上限仍然是一句很强的话：
// 99.5% 的样本逐位相同，而不同的每一处都正好差一步。
constexpr double kMaxRoundingFraction = 0.005;
// 倒置之后必须差得多得多。夹具是纵向渐变的眼图，倒置会差在绝大多数样本上。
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
            // 高频条纹 + 渐变：采样落点偏一点就会体现在结果里。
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

// 遮罩不能是常量：全 255 的话两路的 alpha 分辨不出差别，也验证不了
// sRGB EOTF 那一步。
panostitchkit::DjiPanoRectSrgbMask makeMask(std::size_t width, std::size_t height,
                                          unsigned seed, bool srgb) {
    panostitchkit::DjiPanoRectSrgbMask mask;
    mask.width = width;
    mask.height = height;
    mask.srgb_sampling = srgb;
    mask.encoded_red.resize(width * height);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t at = y * width + x;
            mask.encoded_red[at] = static_cast<std::uint8_t>(
                (x * 7U + y * 13U + seed * 29U) % 256U);
        }
    }
    return mask;
}

// 两路 UV：slave 覆盖 [0, 0.65H)，master 覆盖 [0.35H, H)，其余保持 (0,0)。
// 这是产品 computeMeshData 的行为，重叠带在中间。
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

bool allZero(const std::vector<std::uint8_t>& bytes) {
    for (const std::uint8_t value : bytes) {
        if (value != 0U) return false;
    }
    return true;
}

struct Case {
    const char* name;
    std::size_t gridWidth;
    std::size_t gridHeight;
    std::size_t eyeWidth;
    std::size_t eyeHeight;
    std::size_t outputWidth;
    std::size_t outputHeight;
    std::size_t firstRow;
    std::size_t rowCount;
    bool srgbMask;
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

    const Case cases[] = {
        {"中央 32 行", 24, 12, 64, 64, 128, 64, 16, 32, true},
        // 起始行为 0：viewport 原点算式的一端。
        {"从第 0 行起", 24, 12, 64, 64, 128, 64, 0, 16, true},
        // 贴到末尾：另一端，output_height - first_row - row_count == 0。
        {"贴到末行", 24, 12, 64, 64, 128, 64, 48, 16, true},
        // 整幅。
        {"整幅 64 行", 24, 12, 64, 64, 128, 64, 0, 64, true},
        // 网格换尺寸：mesh slot 必须重建 VAO。
        {"更密的网格", 40, 20, 64, 64, 128, 64, 8, 24, true},
        // 非 sRGB 遮罩。**2026-09-12 起两条路都遵守这个标志**（behavior-baseline
        // 第 4 节第 4 条），所以两侧仍应逐位相同——但相同的**原因变了**：此前是
        // 两边都强制按 sRGB 采样，现在是两边都按标志选。这条用例因此从"守着复现
        // 一个缺陷"变成"守着两条路的一致"，而它在两种情形下都会在不一致时立刻红。
        {"非 sRGB 遮罩（两条路都遵守标志）", 24, 12, 64, 64, 128, 64, 16, 32, false},
    };

    unsigned nonZeroOutputs = 0;
    unsigned rowOrderGuards = 0;
    std::uint64_t lastGeneration = 0;
    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const panostitchkit::Rgba16FloatImage master =
            makeEye(item.eyeWidth, item.eyeHeight, 0.05F);
        const panostitchkit::Rgba16FloatImage slave =
            makeEye(item.eyeWidth, item.eyeHeight, 0.15F);
        if (master.half_bits.empty() || slave.half_bits.empty()) continue;

        const panostitchkit::DjiEisDualCameraCpuMesh mesh =
            makeMesh(item.gridWidth, item.gridHeight);
        panostitchkit::DjiPanoRectMaskPair legacyMasks;
        legacyMasks.camera_0_master = makeMask(32, 32, index + 1U, item.srgbMask);
        legacyMasks.camera_1_slave = makeMask(32, 32, index + 7U, item.srgbMask);

        auto expected = legacy.renderPanoRectBgra8Rows(
            mesh, legacyMasks, item.outputWidth, item.outputHeight, item.firstRow,
            item.rowCount, master.view(), slave.view());
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
                             expected.status().message);
            continue;
        }

        // 网格拓扑由旧实现的构造器产生，两侧共用同一份。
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

        pano::WarpMaskPair masks;
        masks.master = {legacyMasks.camera_0_master.width,
                        legacyMasks.camera_0_master.height,
                        legacyMasks.camera_0_master.encoded_red,
                        legacyMasks.camera_0_master.srgb_sampling};
        masks.slave = {legacyMasks.camera_1_slave.width,
                       legacyMasks.camera_1_slave.height,
                       legacyMasks.camera_1_slave.encoded_red,
                       legacyMasks.camera_1_slave.srgb_sampling};

        const std::size_t rowStride = item.outputWidth * 4U;
        std::vector<std::uint8_t> upper(rowStride * item.rowCount);
        std::vector<std::uint8_t> lower(rowStride * item.rowCount);
        const pano::Rgba16FloatSpan masterSpan{
            master.half_bits.data(), item.eyeWidth, item.eyeHeight,
            item.eyeWidth * 4U * sizeof(std::uint16_t)};
        const pano::Rgba16FloatSpan slaveSpan{
            slave.half_bits.data(), item.eyeWidth, item.eyeHeight,
            item.eyeWidth * 4U * sizeof(std::uint16_t)};
        const kernels::PanoRectGeometry geometry{item.outputWidth, item.outputHeight,
                                                item.firstRow, item.rowCount};
        if (pano::Status ok = kernels::panoRect(context, cache, meshSlot, view,
                                                masks, geometry, masterSpan,
                                                slaveSpan, upper, lower, rowStride);
            !ok) {
            check(false, std::string(item.name) + "：新实现失败 " +
                             std::move(ok).error().message());
            continue;
        }

        const auto& wantUpper = expected.value().upper;
        const auto& wantLower = expected.value().lower;
        check(wantUpper.width == item.outputWidth &&
                  wantUpper.height == item.rowCount,
              std::string(item.name) + "：旧实现的 upper 尺寸符合请求");
        if (!allZero(wantUpper.pixels) || !allZero(wantLower.pixels)) {
            ++nonZeroOutputs;
        }

        // D-8 之后这一条不再是"逐位相同"，而是"只差光栅舍入"——理由与判据都在
        // `gles_flip_parity.hpp` 的抬头里，那里也写了为什么不放宽成容差。
        const auto compare = [&](const panostitchkit::Image& want,
                                 const std::vector<std::uint8_t>& got,
                                 const char* which) {
            const psk_test::FlipParity parity = psk_test::compareRowsBytes(
                want.pixels.data(), want.row_stride, got.data(), rowStride,
                item.rowCount, rowStride);
            psk_test::printParity(which, parity);
            check(parity.withinRoundingNoise(kMaxRoundingFraction),
                  std::string(item.name) + "：" + which +
                      " 与旧实现只差光栅舍入（每处正好一步）");
            // 行序守卫：把参照上下倒置再比必须差得多得多，否则上面那条可以由
            // "行序其实还是反的"平凡满足。只在参照自身不上下对称时才谈得上。
            const std::vector<std::uint8_t> inverted = psk_test::invertRowsBytes(
                want.pixels.data(), want.row_stride, item.rowCount, rowStride);
            const psk_test::FlipParity symmetry = psk_test::compareRowsBytes(
                want.pixels.data(), want.row_stride, inverted.data(), rowStride,
                item.rowCount, rowStride);
            if (symmetry.fraction() <= kMinInvertedFraction) {
                std::printf("      %s：参照上下对称（%.4f%%），"
                            "这一格不含行序信息，守卫跳过\n",
                            which, symmetry.fraction() * 100.0);
                return;
            }
            const psk_test::FlipParity against = psk_test::compareRowsBytes(
                inverted.data(), rowStride, got.data(), rowStride,
                item.rowCount, rowStride);
            check(against.fraction() > kMinInvertedFraction,
                  std::string(item.name) + "：" + which +
                      " 与上下倒置的参照差得多得多（行序守卫）");
            ++rowOrderGuards;
        };
        compare(wantUpper, upper, "upper");
        compare(wantLower, lower, "lower");

        if (index > 0 && cases[index].gridWidth != cases[index - 1].gridWidth) {
            check(meshSlot.generation() > lastGeneration,
                  std::string(item.name) + "：网格尺寸变化触发了 VAO 重建");
        } else if (index > 0) {
            check(meshSlot.generation() == lastGeneration,
                  std::string(item.name) + "：网格尺寸不变时不重建 VAO");
        }
        lastGeneration = meshSlot.generation();
    }

    // 全透明输出时逐位相等会平凡成立。
    check(nonZeroOutputs == sizeof(cases) / sizeof(cases[0]),
          "每条用例都渲染出了非零像素（否则逐位相等是平凡的）");
    // 守卫被跳过的那些格是真的不含行序信息，但**全都跳过**就等于没有守卫。
    std::printf("  行序守卫真的跑过 %u / %zu 格\n", rowOrderGuards,
                sizeof(cases) / sizeof(cases[0]) * 2U);
    check(rowOrderGuards >= 6U, "行序守卫至少在六格上真的跑过");

    // maskTexture 本身是遵守标志的——上面那条"无视"只发生在 panoRect kernel 里，
    // 而且只为复现旧 GLES 后端。这里直接验证缓存层的行为，免得以后有人以为
    // 整个 provider 都不支持非 sRGB 遮罩。
    std::printf("\n遮罩缓存\n");
    {
        const std::vector<std::uint8_t> samples(16 * 16, 128U);
        const pano::CoverageMaskView srgbMask{16, 16, samples, true};
        const pano::CoverageMaskView linearMask{16, 16, samples, false};
        const std::size_t before = cache.maskUploadCount();
        auto a = cache.maskTexture("probe.srgb", srgbMask);
        check(a.operator bool(), "sRGB 遮罩上传成功");
        check(cache.maskUploadCount() == before + 1, "上传计数加一");
        auto again = cache.maskTexture("probe.srgb", srgbMask);
        check(again.operator bool() && again.value() == a.value(),
              "内容不变时复用同一张纹理");
        check(cache.maskUploadCount() == before + 1, "内容不变时不重新上传");
        // 同一个槽换内容：纹理形状没变、世代号也没变，但必须重新上传。
        // 这正是最初那版用世代号推断内容而漏掉的情形。
        std::vector<std::uint8_t> changed(samples);
        changed[0] = 7U;
        auto updated = cache.maskTexture("probe.srgb",
                                         pano::CoverageMaskView{16, 16, changed, true});
        check(updated.operator bool() && updated.value() == a.value(),
              "内容变化时纹理对象不变");
        check(cache.maskUploadCount() == before + 2, "内容变化时重新上传");
        // 标志不同意味着内部格式不同，纹理必须重建。
        auto linear = cache.maskTexture("probe.srgb", linearMask);
        check(linear.operator bool(), "非 sRGB 遮罩上传成功");
        check(cache.maskUploadCount() == before + 3, "标志变化触发重新上传");
    }

    std::printf("\n拒绝路径\n");
    const panostitchkit::DjiEisDualCameraCpuMesh mesh = makeMesh(24, 12);
    auto grid = panostitchkit::buildDjiPanoRectCpuGrid(24, 12);
    pano::WarpMeshView view;
    view.width = 24;
    view.height = 12;
    view.positions = {reinterpret_cast<const float*>(grid.value().vertices.data()),
                      grid.value().vertices.size() * 4U};
    view.indices = grid.value().indices;
    view.masterUv = {reinterpret_cast<const float*>(mesh.master.data()),
                     mesh.master.size() * 2U};
    view.slaveUv = {reinterpret_cast<const float*>(mesh.slave.data()),
                    mesh.slave.size() * 2U};
    check(!view.validate().operator bool() == false, "合法网格通过校验");
    {
        pano::WarpMeshView broken = view;
        broken.masterUv = broken.masterUv.subspan(0, broken.masterUv.size() - 2);
        check(!broken.validate(), "master UV 长度不符被拒绝");
    }
    {
        pano::WarpMeshView broken = view;
        broken.width = 1;
        check(!broken.validate(), "宽度 1 的网格被拒绝");
    }
    {
        pano::WarpMeshView broken = view;
        broken.masterRowEnd = broken.height + 1;
        check(!broken.validate(), "行区间超出网格高度被拒绝");
    }
    {
        pano::CoverageMaskView broken{4, 4, {}, true};
        check(!broken.validate(), "样本数不符的遮罩被拒绝");
    }
    check(!kernels::PanoRectGeometry{128, 64, 60, 32}.validate(),
          "行区间超出输出高度被拒绝");
    check(!kernels::PanoRectGeometry{128, 64, 0, 0}.validate(), "零行数被拒绝");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
