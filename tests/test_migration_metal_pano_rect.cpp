// 迁移等价性对照：Metal PanoRect kernel 包 vs 旧的 MetalGpuSession。
//
// 同一台机器、同一块 GPU、同一份着色器源码（逐字取自旧 MSL blob 的前 63 行），
// 两张 MRT 输出必须**逐位**相同。
//
// 网格与遮罩经 `pano/contracts/warp_mesh.hpp` 传递，与 GLES 侧同一份契约。
// 对照用的网格拓扑由旧实现的 `buildDjiPanoRectCpuGrid` 产生，两侧共用同一份
// ——新的传递方式丢了任何一项（位置、索引、行区间），逐位比较立刻失败。
//
// 与 GLES 那条的一处**关键区别**：Metal 后端遵守遮罩的 `srgb_sampling`，
// 因此不需要 GLES 侧那个复现旧行为的 forceSrgb；非 sRGB 遮罩两侧都按码值采样。
//
// 没有 Metal 设备时返回 77（跳过）。

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"

#include "pano/contracts/warp_mesh.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/kernels/pano_rect.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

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
    using namespace pano::platforms::metal;

    panostitchkit::MetalGpuSession legacy;
    const panostitchkit::Status legacyReady = legacy.initialize();
    if (!legacyReady) {
        std::printf("这台机器上没有可用的 Metal GPU 后端：%s\n",
                    legacyReady.message.c_str());
        return 77;
    }

    MetalContext context;
    // 这个 kernel 自带着色器源码，交给上下文编译成默认库。
    if (pano::Status ready = context.initialize(kernels::panoRectShaderSource());
        !ready) {
        std::printf("新 provider 无法建立 Metal 上下文：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceName().c_str());
    if (pano::Status prepared = kernels::preparePanoRect(context); !prepared) {
        check(false, "建 PanoRect 渲染管线：" +
                         std::move(prepared).error().message());
        return 1;
    }
    MetalResourceCache cache(context.runtime(), context.device());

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
        // 非 sRGB 遮罩：Metal 后端遵守这个标志，两侧都按码值采样。
        // GLES 侧不是这样，见 behavior-baseline 第 4 节第 4 条。
        {"非 sRGB 遮罩", 24, 12, 64, 64, 128, 64, 16, 32, false},
    };

    unsigned nonZeroOutputs = 0;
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

        auto expected = legacy.renderDjiPanoRectBgra8Rows(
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
        if (pano::Status ok = kernels::panoRect(context, cache, view, masks,
                                                geometry, masterSpan, slaveSpan,
                                                upper, lower, rowStride);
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

        const auto compare = [&](const panostitchkit::Image& want,
                                 const std::vector<std::uint8_t>& got,
                                 const char* which) {
            std::size_t differing = 0;
            std::size_t firstRow = 0;
            std::size_t firstColumn = 0;
            for (std::size_t row = 0; row < item.rowCount; ++row) {
                const std::uint8_t* a = want.pixels.data() + row * want.row_stride;
                const std::uint8_t* b = got.data() + row * rowStride;
                for (std::size_t byte = 0; byte < rowStride; ++byte) {
                    if (a[byte] != b[byte]) {
                        if (differing == 0) {
                            firstRow = row;
                            firstColumn = byte;
                        }
                        ++differing;
                    }
                }
            }
            check(differing == 0,
                  std::string(item.name) + "：" + which + " 与旧实现逐位相同");
            if (differing != 0) {
                const std::uint8_t* a =
                    want.pixels.data() + firstRow * want.row_stride;
                const std::uint8_t* b = got.data() + firstRow * rowStride;
                std::printf("      %zu / %zu 字节不同，首个在 row %zu byte %zu："
                            "旧=%u 新=%u\n",
                            differing, rowStride * item.rowCount, firstRow,
                            firstColumn, a[firstColumn], b[firstColumn]);
            }
        };
        compare(wantUpper, upper, "upper");
        compare(wantLower, lower, "lower");

    }

    // 全透明输出时逐位相等会平凡成立。
    check(nonZeroOutputs == sizeof(cases) / sizeof(cases[0]),
          "每条用例都渲染出了非零像素（否则逐位相等是平凡的）");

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

    std::printf("\n遮罩的两种采样方式各占一张纹理\n");
    {
        // 同一份遮罩换采样方式：像素格式不同（BGRA8Unorm_sRGB vs BGRA8Unorm），
        // 因此槽名带上后缀，两种方式各占一张纹理。共用一个槽会让它们互相踩，
        // 而且每次切换都重建一次。
        //
        // 用独立的槽前缀 "probe"：第一次写这条检查时复用了默认前缀，而上面的
        // 主用例早把两个槽都建好了，纹理计数自然不涨——检查通过不了，但原因在
        // 预期而不在代码。
        const std::vector<std::uint8_t> samples(16 * 16, 128U);
        const pano::CoverageMaskView srgbMask{16, 16, samples, true};
        const pano::CoverageMaskView linearMask{16, 16, samples, false};
        const panostitchkit::Rgba16FloatImage eye = makeEye(32, 32, 0.0F);
        const pano::Rgba16FloatSpan eyeSpan{eye.half_bits.data(), 32, 32,
                                            32 * 4U * sizeof(std::uint16_t)};
        auto texture = cache.uploadTexture("probe.eye", 32, 32,
                                           kPixelFormatRgba16Float, eyeSpan.data,
                                           eyeSpan.rowStride);
        check(texture.operator bool(), "探测用的眼图纹理上传成功");
        if (texture) {
            const kernels::PanoRectGeometry probeGeometry{32, 16, 0, 16};
            const std::size_t before = cache.textureCount();
            auto first = kernels::encodePanoRect(
                context, cache, view, pano::WarpMaskPair{srgbMask, srgbMask},
                probeGeometry, texture.value(), texture.value(), "probe");
            check(first.operator bool(), "sRGB 遮罩渲染成功");
            // 两个遮罩槽 + upper/lower 两张目标 = 4 张。
            const std::size_t afterSrgb = cache.textureCount();
            check(afterSrgb == before + 4, "首次渲染建了四张纹理");
            auto second = kernels::encodePanoRect(
                context, cache, view, pano::WarpMaskPair{linearMask, linearMask},
                probeGeometry, texture.value(), texture.value(), "probe");
            check(second.operator bool(), "非 sRGB 遮罩渲染成功");
            // 换采样方式只多出两张遮罩纹理；两张目标沿用原来的。
            check(cache.textureCount() == afterSrgb + 2,
                  "换采样方式新增两张遮罩纹理，目标纹理复用");
            check(first.operator bool() && second.operator bool() &&
                      first.value().upper == second.value().upper,
                  "两次渲染用的是同一张 upper 目标");
        }
        check(cache.bufferCount() >= 4, "网格的四个缓冲都在缓存里");
    }

    std::printf("\n拒绝路径\n");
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
