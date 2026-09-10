// 迁移等价性：全景矩形的光栅化与渲染与旧的 pano_rect.cpp 逐位相同。
//
// 光栅化把 EIS 的稀疏网格展开成逐像素采样表；渲染按这张表把两路鱼眼采样
// 到全景坐标。8 bit 与 16 bit 是**两条不同的路径**：8 bit 代理只负责几何，
// Main10 主链必须走 16 bit 直接采样原始像素。两条都要对照。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

int failures = 0;
int comparisons = 0;
int nonEmptyOutputs = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;

// 一张有内容的 RGBA16Float 源图：全零会让所有采样都得到零，比较恒真。
std::vector<std::uint16_t> makeHalfPixels(std::mt19937& random,
                                          std::size_t width,
                                          std::size_t height) {
    std::vector<std::uint16_t> pixels(width * height * 4);
    std::uniform_real_distribution<float> value(0.05F, 0.95F);
    for (std::size_t index = 0; index < pixels.size(); ++index) {
        pixels[index] =
            panostitchkit::encodeIeee754Binary16(value(random));
    }
    return pixels;
}

std::vector<std::uint8_t> makeMask(std::mt19937& random, std::size_t width,
                                   std::size_t height) {
    std::vector<std::uint8_t> mask(width * height);
    std::uniform_int_distribution<int> byte(120, 255);
    for (std::uint8_t& value : mask) {
        value = static_cast<std::uint8_t>(byte(random));
    }
    return mask;
}

void compareRender(std::mt19937& random, std::size_t gridWidth,
                   std::size_t gridHeight, std::size_t outputWidth,
                   std::size_t outputHeight, std::size_t sourceSide) {
    // 一张简单的双相机网格：master 覆盖下半，slave 覆盖上半。
    panostitchkit::DjiEisDualCameraCpuMesh legacyMesh;
    recipe::EisDualCameraCpuMesh mesh;
    legacyMesh.width = gridWidth;
    legacyMesh.height = gridHeight;
    mesh.width = gridWidth;
    mesh.height = gridHeight;
    legacyMesh.master.resize(gridWidth * gridHeight);
    legacyMesh.slave.resize(gridWidth * gridHeight);
    mesh.master.resize(gridWidth * gridHeight);
    mesh.slave.resize(gridWidth * gridHeight);
    for (std::size_t y = 0; y < gridHeight; ++y) {
        for (std::size_t x = 0; x < gridWidth; ++x) {
            const std::size_t index = y * gridWidth + x;
            const float u =
                (static_cast<float>(x) + 0.5F) / static_cast<float>(gridWidth);
            const float v = (static_cast<float>(y) + 0.5F) /
                            static_cast<float>(gridHeight);
            legacyMesh.master[index] = {u, v};
            legacyMesh.slave[index] = {1.0F - u, v};
            mesh.master[index] = {u, v};
            mesh.slave[index] = {1.0F - u, v};
        }
    }
    legacyMesh.master_row_begin = 0;
    legacyMesh.master_row_end = gridHeight;
    legacyMesh.slave_row_begin = 0;
    legacyMesh.slave_row_end = gridHeight;
    mesh.masterRowBegin = 0;
    mesh.masterRowEnd = gridHeight;
    mesh.slaveRowBegin = 0;
    mesh.slaveRowEnd = gridHeight;

    const auto maskUpper = makeMask(random, 64, 64);
    const auto maskLower = makeMask(random, 64, 64);
    panostitchkit::DjiPanoRectMaskPair legacyMasks;
    recipe::PanoRectMaskPair masks;
    legacyMasks.camera_0_master = {64, 64, maskLower, true};
    legacyMasks.camera_1_slave = {64, 64, maskUpper, true};
    masks.camera_0_master = {64, 64, maskLower, true};
    masks.camera_1_slave = {64, 64, maskUpper, true};

    auto legacyRemap = panostitchkit::rasterizeDjiPanoRectCpuMesh(
        legacyMesh, legacyMasks, outputWidth, outputHeight);
    auto remap = recipe::rasterizePanoRectCpuMesh(mesh, masks, outputWidth,
                                                  outputHeight);
    if (static_cast<bool>(legacyRemap) != static_cast<bool>(remap)) {
        note("rasterizePanoRectCpuMesh status");
        return;
    }
    if (!legacyRemap) return;
    const auto ra = std::move(legacyRemap).value();
    const auto rb = std::move(remap).value();
    if (ra.output_width != rb.output_width ||
        ra.output_height != rb.output_height ||
        ra.points.size() != rb.points.size()) {
        note("rasterize geometry");
        return;
    }
    if (std::memcmp(ra.points.data(), rb.points.data(),
                    ra.points.size() * sizeof(ra.points[0])) != 0) {
        note("rasterize points");
        return;
    }
    ++comparisons;

    const auto masterPixels = makeHalfPixels(random, sourceSide, sourceSide);
    const auto slavePixels = makeHalfPixels(random, sourceSide, sourceSide);
    // 行跨度以**字节**计，不是以样本计——这两个视图类型的约定不同。
    const panostitchkit::ConstRgba16FloatImageView legacyMaster{
        masterPixels.data(), sourceSide, sourceSide, sourceSide * 4 * sizeof(std::uint16_t)};
    const panostitchkit::ConstRgba16FloatImageView legacySlave{
        slavePixels.data(), sourceSide, sourceSide, sourceSide * 4 * sizeof(std::uint16_t)};
    const host::Rgba16FloatSpan master{masterPixels.data(), sourceSide,
                                       sourceSide, sourceSide * 4 * sizeof(std::uint16_t)};
    const host::Rgba16FloatSpan slave{slavePixels.data(), sourceSide,
                                      sourceSide, sourceSide * 4 * sizeof(std::uint16_t)};

    auto legacyBgra = panostitchkit::renderDjiPanoRectCpuRemapBgra8(
        legacyMaster, legacySlave, ra);
    auto bgra = recipe::renderPanoRectCpuRemapBgra8(master, slave, rb);
    if (!legacyBgra || !bgra) {
        note("renderPanoRectCpuRemapBgra8 status");
        return;
    }
    const auto ba = std::move(legacyBgra).value();
    const auto bb = std::move(bgra).value();
    if (ba.upper.pixels != bb.upper.pixels ||
        ba.lower.pixels != bb.lower.pixels) {
        note("renderPanoRectCpuRemapBgra8");
        return;
    }
    for (std::uint8_t value : ba.upper.pixels) {
        if (value != 0) {
            ++nonEmptyOutputs;
            break;
        }
    }
    ++comparisons;

    // 直接走 mesh 的融合入口，以及只渲染中央若干行的入口。
    auto legacyMeshBgra = panostitchkit::renderDjiPanoRectCpuMeshBgra8(
        legacyMesh, legacyMasks, outputWidth, outputHeight, legacyMaster,
        legacySlave);
    auto meshBgra = recipe::renderPanoRectCpuMeshBgra8(
        mesh, masks, outputWidth, outputHeight, master, slave);
    if (!legacyMeshBgra || !meshBgra) {
        note("renderPanoRectCpuMeshBgra8 status");
        return;
    }
    const auto ma = std::move(legacyMeshBgra).value();
    const auto mb = std::move(meshBgra).value();
    if (ma.upper.pixels != mb.upper.pixels ||
        ma.lower.pixels != mb.lower.pixels) {
        note("renderPanoRectCpuMeshBgra8");
        return;
    }
    ++comparisons;

    const std::size_t firstRow = outputHeight / 4;
    const std::size_t rowCount = outputHeight / 2;
    auto legacyRows = panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
        legacyMesh, legacyMasks, outputWidth, outputHeight, firstRow, rowCount,
        legacyMaster, legacySlave);
    auto rows = recipe::renderPanoRectCpuMeshBgra8Rows(
        mesh, masks, outputWidth, outputHeight, firstRow, rowCount, master,
        slave);
    if (!legacyRows || !rows) {
        note("renderPanoRectCpuMeshBgra8Rows status");
        return;
    }
    const auto wa = std::move(legacyRows).value();
    const auto wb = std::move(rows).value();
    if (wa.upper.pixels != wb.upper.pixels ||
        wa.lower.pixels != wb.lower.pixels) {
        note("renderPanoRectCpuMeshBgra8Rows");
        return;
    }
    // 局部渲染必须与全幅的对应区间一致——这正是这个入口存在的前提。
    const std::size_t stride = outputWidth * 4;
    if (!std::equal(wa.upper.pixels.begin(), wa.upper.pixels.end(),
                    ma.upper.pixels.begin() + firstRow * stride)) {
        note("row window differs from the full frame");
        return;
    }
    ++comparisons;
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    compareRender(random, 24, 12, 96, 48, 64);
    compareRender(random, 16, 16, 64, 64, 48);
    compareRender(random, 33, 17, 71, 37, 40);

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    if (nonEmptyOutputs == 0) {
        std::cerr << "every rendered frame was blank\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "pano rect migration equivalence ok (" << comparisons
              << " groups)\n";
    return 0;
}
