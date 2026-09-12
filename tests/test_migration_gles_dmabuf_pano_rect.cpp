// 迁移等价性对照：**真实 DMA-BUF 输入**的 PanoRect——组合路径 vs 旧的
// `renderPanoRectDmaBufRows`。
//
// 与 tests/test_migration_gles_pano_rect.cpp 的区别在输入：那条用 host 内存里的
// 两眼图，这条用 MPP 解出来的**原生 AFBC / NV15 帧**，走 EGL 导入 + 外部纹理采样。
// 这条路径上有三件事填错了都不报错，只是画面错：
//
//   · 绑错 target（2D vs EXTERNAL_OES）——采样结果未定义；
//   · 用普通着色器采外部纹理——编译不过，但错误信息毫无线索；
//   · 忽略 cropLeft/cropTop 或用错存储尺寸——整体错位。
//
// 旧实现把这三件事和渲染写在同一个函数里；新实现拆成"导入 → 改写 → kernel"三步。
// 这条对照要证明拆开之后结果**逐位相同**。
//
// 需要板子：MPP、EGL 的 DMA-BUF modifier 导入、以及 PANOSTITCHKIT_OSV_TEST_MATERIAL。
// 缺任何一项都返回 77（跳过）。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"

#include "pano/containers/osv/demuxer.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/external_sampling.hpp"
#include "pano/platforms/gles/kernels/pano_rect.hpp"
#include "pano/platforms/gles/mesh_slot.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/platforms/gles/transfer.hpp"
#include "pano/platforms/rockchip/hevc_decoder.hpp"

#include "gles_flip_parity.hpp"

namespace {

int failures = 0;

// 这一条喂的是真解码帧（3840²），边界样本比合成夹具多：板子上量到的是
// 1/16384 到 19/32768（0.006%–0.06%）。上限与另两条一致，理由见
// `gles_flip_parity.hpp`。
constexpr double kMaxRoundingFraction = 0.005;
constexpr double kMinInvertedFraction = 0.05;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 把 interop 的描述转成旧实现的 DmaBufImage。字段逐个抄，不 memcpy——两边的
// 成员命名不同，靠编译器保证一个都不漏。
panostitchkit::DmaBufImage toLegacy(const pano::interop::dmabuf::Image& image) {
    panostitchkit::DmaBufImage out;
    out.fd = image.fd;
    out.width = image.width;
    out.height = image.height;
    out.stride_bytes = image.strideBytes;
    out.storage_height = image.storageHeight;
    out.size_bytes = image.sizeBytes;
    switch (image.format) {
        case pano::interop::dmabuf::PixelFormat::rgba8:
            out.format = panostitchkit::DmaBufPixelFormat::rgba8;
            break;
        case pano::interop::dmabuf::PixelFormat::nv12:
            out.format = panostitchkit::DmaBufPixelFormat::nv12;
            break;
        case pano::interop::dmabuf::PixelFormat::nv15:
            out.format = panostitchkit::DmaBufPixelFormat::nv15;
            break;
        case pano::interop::dmabuf::PixelFormat::afbcYuv420_10bit:
            out.format = panostitchkit::DmaBufPixelFormat::afbc_yuv420_10bit;
            break;
    }
    out.lease = image.lease;
    out.storage_width = image.storageWidth;
    out.crop_left = image.cropLeft;
    out.crop_top = image.cropTop;
    return out;
}

// 解出前两帧，作为 master / slave。
bool decodeTwo(const char* path, pano::platforms::rockchip::DecoderOutput output,
               std::vector<pano::platforms::rockchip::DecodedFrame>& frames) {
    namespace osv = pano::containers::osv;
    namespace rk = pano::platforms::rockchip;
    auto opened = osv::Demuxer::open(path);
    if (!opened) return false;
    osv::Demuxer& demuxer = *opened.value();
    const auto stream = demuxer.info().cameraStreams[0];
    rk::HevcDecoderConfig config;
    config.parameterSets = stream.parameterSets;
    config.output = output;
    auto created = rk::HevcDecoder::create(config);
    if (!created) {
        std::printf("    解码器创建失败：%s\n",
                    std::move(created).error().message().c_str());
        return false;
    }
    auto& decoder = *created.value();
    int fed = 0;
    while (fed < 6) {
        auto packet = demuxer.readPacket();
        if (!packet || !packet.value().has_value()) break;
        const auto* video = std::get_if<osv::CameraVideoPacket>(&packet.value().value());
        if (video == nullptr || video->streamIndex != stream.streamIndex) continue;
        const auto pts = pano::MediaTime::makeUnchecked(
            video->sample.presentationTime.value(),
            video->sample.presentationTime.timescale(), pano::clocks::presentation);
        if (auto status = decoder.decode(video->sample.data, pts, pts,
                                         video->sample.keyframe, frames);
            !status) {
            return false;
        }
        ++fed;
    }
    (void)decoder.finish(frames);
    return frames.size() >= 2U;
}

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

// 输出尺寸取小：眼图是 3840x3840，但读回按输出算，整幅会让这条用例变成带宽测试。
struct Case {
    const char* name;
    std::size_t gridWidth;
    std::size_t gridHeight;
    std::size_t outputWidth;
    std::size_t outputHeight;
    std::size_t firstRow;
    std::size_t rowCount;
};

}  // namespace

int main() {
    using namespace pano::platforms::gles;
    namespace rk = pano::platforms::rockchip;
    namespace dmabuf = pano::interop::dmabuf;

    const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL");
    if (material == nullptr) {
        std::printf("没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过。\n");
        return 77;
    }
    if (!rk::mppAvailable() || !pano::containers::osv::available()) {
        std::printf("这个构建没有 MPP 或没有 OSV 解复用，跳过。\n");
        return 77;
    }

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
        return 77;
    }
    if (!queryDmaBufImportSupport(context).modifiers) {
        std::printf("没有 EGL 的 DMA-BUF modifier 导入扩展，跳过。\n");
        return 77;
    }
    std::printf("设备：%s\n", context.deviceInfo().renderer.c_str());

    GlesResourceCache cache(context.api());
    GlesMeshSlot meshSlot(context.api());

    const Case cases[] = {
        {"中央 32 行", 24, 12, 256, 128, 32, 32},
        {"从第 0 行起", 24, 12, 256, 128, 0, 16},
        {"贴到末行", 24, 12, 256, 128, 112, 16},
        {"更密的网格", 40, 20, 256, 128, 8, 24},
    };

    // AFBC 与 NV15 两种原生布局各跑一遍：前者要走裁剪换算，后者走线性分支。
    // 只测一种的话，`storage.x == 0` 那个分支选择就只被走到一半。
    struct Layout {
        const char* name;
        rk::DecoderOutput output;
    };
    const Layout layouts[] = {
        {"AFBC", rk::DecoderOutput::nativeAfbc},
        {"NV15", rk::DecoderOutput::nativeNv15},
    };

    unsigned nonZeroOutputs = 0;
    unsigned compared = 0;
    unsigned rowOrderGuards = 0;
    for (const Layout& layout : layouts) {
        std::printf("\n原生布局：%s\n", layout.name);
        std::vector<rk::DecodedFrame> frames;
        if (!decodeTwo(material, layout.output, frames)) {
            check(false, std::string(layout.name) + "：解出两帧");
            continue;
        }
        const dmabuf::Image& masterImage = *frames[0].native;
        const dmabuf::Image& slaveImage = *frames[1].native;
        std::printf("    %ux%u，跨度 %u，存储高 %u，crop=(%u,%u)\n",
                    masterImage.width, masterImage.height, masterImage.strideBytes,
                    masterImage.storageHeight, masterImage.cropLeft,
                    masterImage.cropTop);
        const panostitchkit::DmaBufImage legacyMaster = toLegacy(masterImage);
        const panostitchkit::DmaBufImage legacySlave = toLegacy(slaveImage);

        DmaBufImportCache imports(context);

        for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
            const Case& item = cases[index];
            const std::string tag = std::string(layout.name) + " · " + item.name;

            const panostitchkit::DjiEisDualCameraCpuMesh mesh =
                makeMesh(item.gridWidth, item.gridHeight);
            panostitchkit::DjiPanoRectMaskPair legacyMasks;
            legacyMasks.camera_0_master = makeMask(32, 32, index + 1U, true);
            legacyMasks.camera_1_slave = makeMask(32, 32, index + 7U, true);

            auto expected = legacy.renderPanoRectDmaBufRows(
                mesh, legacyMasks, item.outputWidth, item.outputHeight,
                item.firstRow, item.rowCount, legacyMaster, legacySlave);
            if (!expected) {
                check(false, tag + "：旧实现失败 " + expected.status().message);
                continue;
            }

            auto grid = panostitchkit::buildDjiPanoRectCpuGrid(item.gridWidth,
                                                              item.gridHeight);
            if (!grid) {
                check(false, tag + "：网格构造失败");
                continue;
            }
            pano::WarpMeshView view;
            view.width = mesh.width;
            view.height = mesh.height;
            view.positions = {
                reinterpret_cast<const float*>(grid.value().vertices.data()),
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

            // —— 组合：导入 → 外部采样的 kernel ——
            auto masterTexture = imports.import("master", masterImage);
            auto slaveTexture = imports.import("slave", slaveImage);
            if (!masterTexture || !slaveTexture) {
                check(false, tag + "：导入两眼 DMA-BUF");
                continue;
            }
            check(masterTexture.value().target == kGlTextureExternalOes,
                  tag + "：原生帧绑到 GL_TEXTURE_EXTERNAL_OES");

            kernels::PanoRectInputs inputs;
            inputs.master = masterTexture.value().texture;
            inputs.slave = slaveTexture.value().texture;
            inputs.external = true;
            inputs.masterImage = &masterImage;
            inputs.slaveImage = &slaveImage;
            const kernels::PanoRectGeometry geometry{
                item.outputWidth, item.outputHeight, item.firstRow, item.rowCount};
            auto targets = kernels::encodePanoRect(context, cache, meshSlot, view,
                                                   masks, geometry, inputs,
                                                   "dmabuf_pano_rect");
            if (!targets) {
                check(false, tag + "：新实现失败 " +
                                 std::move(targets).error().message());
                continue;
            }

            const std::size_t rowStride = item.outputWidth * 4U;
            std::vector<std::uint8_t> upper(rowStride * item.rowCount);
            std::vector<std::uint8_t> lower(rowStride * item.rowCount);
            auto framebuffer = cache.framebuffer("dmabuf_pano_rect.readback");
            if (!framebuffer) {
                check(false, tag + "：取读回用的 framebuffer");
                continue;
            }
            // 光栅化现在就写成自上而下（D-8 已统一，见
            // `kernels/pano_rect.cpp` 的顶点着色器），读回**不再翻**。
            if (pano::Status ok = readBackBgra8(
                    context.api(), framebuffer.value(), targets.value().upper,
                    item.outputWidth, item.rowCount, false, upper, rowStride);
                !ok) {
                check(false, tag + "：读回 upper 失败");
                continue;
            }
            if (pano::Status ok = readBackBgra8(
                    context.api(), framebuffer.value(), targets.value().lower,
                    item.outputWidth, item.rowCount, false, lower, rowStride);
                !ok) {
                check(false, tag + "：读回 lower 失败");
                continue;
            }

            const auto& wantUpper = expected.value().upper;
            const auto& wantLower = expected.value().lower;
            check(wantUpper.width == item.outputWidth &&
                      wantUpper.height == item.rowCount,
                  tag + "：旧实现的 upper 尺寸符合请求");
            if (!allZero(wantUpper.pixels) || !allZero(wantLower.pixels)) {
                ++nonZeroOutputs;
            }

            // D-8 之后这一条不再是"逐字节相同"，而是"只差光栅舍入"——理由与
            // 判据都在 `gles_flip_parity.hpp` 的抬头里。
            const auto compare = [&](const panostitchkit::Image& want,
                                     const std::vector<std::uint8_t>& got,
                                     const char* which) {
                const psk_test::FlipParity parity = psk_test::compareRowsBytes(
                    want.pixels.data(), want.row_stride, got.data(), rowStride,
                    item.rowCount, rowStride);
                psk_test::printParity(which, parity);
                check(parity.withinRoundingNoise(kMaxRoundingFraction),
                      tag + "：" + which +
                          " 与旧实现只差光栅舍入（每处正好一步）");
                // 行序守卫只在参照自身不上下对称时才谈得上——有的行区间整段
                // 落在某只眼的覆盖之外，那一格全黑，倒置与原样逐位相同。
                const std::vector<std::uint8_t> inverted =
                    psk_test::invertRowsBytes(want.pixels.data(),
                                              want.row_stride, item.rowCount,
                                              rowStride);
                const psk_test::FlipParity symmetry =
                    psk_test::compareRowsBytes(want.pixels.data(),
                                               want.row_stride,
                                               inverted.data(), rowStride,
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
                      tag + "：" + which +
                          " 与上下倒置的参照差得多得多（行序守卫）");
                ++rowOrderGuards;
            };
            compare(wantUpper, upper, "upper");
            compare(wantLower, lower, "lower");
            ++compared;
        }
    }

    // 非空洞性：两种布局 × 四组几何都要真的比过，而且画面不能全黑——全黑时
    // "逐字节相同"可以由两边都没渲染而成立。
    check(compared == 8U, "两种原生布局 × 四组几何都比过了");
    check(nonZeroOutputs > 0U, "至少有一组渲染出了非零像素");
    std::printf("  行序守卫真的跑过 %u / 16 格\n", rowOrderGuards);
    check(rowOrderGuards >= 8U, "行序守卫至少在八格上真的跑过");

    std::printf("\n%s\n", failures == 0 ? "全部一致" : "有不一致");
    return failures == 0 ? 0 : 1;
}
