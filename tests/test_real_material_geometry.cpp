// 真素材上的网格 A/B：旧实现 vs 新驱动。
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/eis.hpp"
#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/eis_stabilizer.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/video_metadata.hpp"

#include "pano/assembly/studio1211_geometry.hpp"
#include "pano/cameras/dji/video_metadata.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/global_rotation.hpp"
#include "pano/recipes/studio1211/resources.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {
namespace legacy = panostitchkit;
namespace recipe = pano::recipes::studio1211;
namespace dji = pano::cameras::dji;
}  // namespace

int main(int argc, char** argv) {
    // 素材不在仓库里（一条 236 MB 的真片段），所以路径从环境变量来，缺了就跳过。
    const char* fromEnvironment = std::getenv("PSK_OSV_MATERIAL");
    const std::string path = argc >= 2 ? argv[1]
        : fromEnvironment != nullptr    ? fromEnvironment
                                        : std::string{};
    if (path.empty()) {
        std::printf("没有 PSK_OSV_MATERIAL，跳过真素材几何对照\n");
        return 77;
    }

    // ---- 旧侧 ----
    auto legacyMeta = legacy::readDjiVideoMetadata(path);
    if (!legacyMeta.ok()) { std::printf("legacy metadata: %s\n", legacyMeta.status().message.c_str()); return 1; }
    const legacy::DjiVideoMetadata& lm = legacyMeta.value();
    std::printf("legacy: schema=%s imu=%zu tracks=%zu\n", lm.product_schema.c_str(),
                lm.imu_frames.size(), lm.metadata_track_indices.size());
    auto baseCameras = legacy::makeDjiEisDualCameraParameters(*lm.calibration);
    if (!baseCameras.ok()) { std::printf("legacy cameras: %s\n", baseCameras.status().message.c_str()); return 1; }
    auto rollingOptions = lm.product_schema == "oq102"
        ? legacy::makeDjiOq102PanoRollingOptions(*lm.calibration)
        : legacy::makeDjiOq101PanoRollingOptions(*lm.calibration);
    if (!rollingOptions.ok()) { std::printf("legacy rolling: %s\n", rollingOptions.status().message.c_str()); return 1; }

    legacy::DjiEisCpuMeshOptions meshOptions;
    meshOptions.grid_width = recipe::kDjiStudio101PanoRectGridWidth1145;
    meshOptions.grid_height = recipe::kDjiStudio101PanoRectGridHeight1145;
    meshOptions.sensor_width = 3840;
    meshOptions.sensor_height = 3840;
    meshOptions.camera_lens_type = legacy::DjiEisCameraLensType::ftheta_8;
    meshOptions.pano_lens_type = 0;
    legacy::DjiEisPanoRollingIndexOptions indexOptions;
    indexOptions.source_height = static_cast<std::size_t>(legacy::kDjiPanoRollingSliceExtent);
    indexOptions.slice_offset = legacy::kDjiPanoRollingSliceStart;
    indexOptions.slice_count = legacy::kDjiPanoRollingSliceCount;

    legacy::VideoTemperatureTimeline timelines[2];
    for (std::size_t ordinal = 0; ordinal < 2U && ordinal < lm.metadata_track_indices.size(); ++ordinal) {
        auto built = legacy::VideoTemperatureTimeline::fromMetadata(lm, lm.metadata_track_indices[ordinal]);
        if (!built.ok()) { std::printf("legacy timeline %zu: %s\n", ordinal, built.status().message.c_str()); return 1; }
        timelines[ordinal] = std::move(built).value();
        std::printf("legacy timeline %zu (track %zu): valid=%d first=%f\n", ordinal,
                    lm.metadata_track_indices[ordinal], timelines[ordinal].valid() ? 1 : 0,
                    static_cast<double>(timelines[ordinal].atIndex(0)));
    }
    const bool temperatureEnabled =
        lm.calibration->master.temperature_compensation_enabled &&
        lm.calibration->slave.temperature_compensation_enabled;
    std::printf("legacy temperatureEnabled=%d\n", temperatureEnabled ? 1 : 0);

    legacy::DjiEisPanoRollingCpuMeshState rollingState;
    legacy::DjiEisCpuTemperatureState temperatureState;
    legacy::DjiEisDualCameraCpuMesh legacyMesh;
    for (std::size_t frameIndex = 0; frameIndex < 1U; ++frameIndex) {
        const legacy::VideoImuFrame* previous = frameIndex == 0U ? nullptr : &lm.imu_frames[frameIndex - 1U];
        const legacy::VideoImuFrame* following = frameIndex + 1U < lm.imu_frames.size() ? &lm.imu_frames[frameIndex + 1U] : nullptr;
        auto slices = legacy::buildDjiEisVideoPanoRollingRotations(lm, lm.imu_frames[frameIndex], rollingOptions.value(), previous, following);
        if (!slices.ok()) { std::printf("legacy slices: %s\n", slices.status().message.c_str()); return 1; }
        legacy::DjiEisCpuCameraParameters master = baseCameras.value().master;
        legacy::DjiEisCpuCameraParameters slave = baseCameras.value().slave;
        master.rotations = std::move(slices.value().master);
        slave.rotations = std::move(slices.value().slave);
        legacy::DjiEisCpuTemperatureFrame temperatureFrame;
        temperatureFrame.frame_index = static_cast<std::int32_t>(frameIndex);
        temperatureFrame.direction_lock_last_frame_index = 0;
        temperatureFrame.both_temperature_compensation_enabled = temperatureEnabled;
        temperatureFrame.slave = {timelines[0].valid(), timelines[0].atIndex(static_cast<std::int64_t>(frameIndex))};
        temperatureFrame.master = {timelines[1].valid(), timelines[1].atIndex(static_cast<std::int64_t>(frameIndex))};
        const auto effective = legacy::updateDjiEisCpuTemperatures(temperatureState, master.intrinsic, slave.intrinsic, temperatureFrame);
        master.effective_sensor_temperature = effective.master;
        slave.effective_sensor_temperature = effective.slave;
        auto mesh = legacy::updateDjiEisPanoRollingCpuMesh(rollingState, meshOptions, master, slave, 0, 0, indexOptions);
        if (!mesh.ok()) { std::printf("legacy mesh: %s\n", mesh.status().message.c_str()); return 1; }
        legacyMesh = std::move(mesh).value();
    }
    std::printf("legacy mesh %zux%zu master rows [%zu,%zu) slave rows [%zu,%zu)\n",
                legacyMesh.width, legacyMesh.height, legacyMesh.master_row_begin,
                legacyMesh.master_row_end, legacyMesh.slave_row_begin, legacyMesh.slave_row_end);

    // ---- 新侧 ----
    auto meta = dji::readVideoMetadata(path);
    if (!meta) { std::printf("new metadata: %s\n", meta.error().message().c_str()); return 1; }
    recipe::Oq101Configuration configuration;
    configuration.meshWidth = recipe::kDjiStudio101PanoRectGridWidth1145;
    configuration.meshHeight = recipe::kDjiStudio101PanoRectGridHeight1145;
    configuration.inputWidth = 3840;
    configuration.inputHeight = 3840;
    auto sources = pano::assembly::makeOq101GeometrySources(meta.value(), configuration);
    if (!sources) { std::printf("new sources: %s\n", sources.error().describe().c_str()); return 1; }
    auto driver = recipe::Oq101GeometryDriver::create(sources.value().setup);
    if (!driver) { std::printf("new driver: %s\n", driver.error().describe().c_str()); return 1; }
    recipe::Oq101GeometryDriver active = std::move(driver).value();
    auto attitudes = pano::assembly::makeOq101FrameAttitudes(meta.value(), sources.value(), 0U);
    if (!attitudes) { std::printf("new attitudes: %s\n", attitudes.error().describe().c_str()); return 1; }
    auto geometry = active.advance(attitudes.value());
    if (!geometry) { std::printf("new advance: %s\n", geometry.error().describe().c_str()); return 1; }
    const recipe::EisDualCameraCpuMesh& newMesh = geometry.value().mesh;
    std::printf("new    mesh %zux%zu master rows [%zu,%zu) slave rows [%zu,%zu)\n",
                newMesh.width, newMesh.height, newMesh.masterRowBegin,
                newMesh.masterRowEnd, newMesh.slaveRowBegin, newMesh.slaveRowEnd);

    // ---- 比较 ----
    if (newMesh.master.size() != legacyMesh.master.size() ||
        newMesh.slave.size() != legacyMesh.slave.size()) {
        std::printf("点数不同：%zu/%zu vs %zu/%zu\n", newMesh.master.size(), newMesh.slave.size(),
                    legacyMesh.master.size(), legacyMesh.slave.size());
        return 1;
    }
    const auto compare = [](const char* name, const auto& a, const auto& b) {
        std::size_t differing = 0;
        double worst = 0.0;
        std::size_t firstIndex = 0;
        for (std::size_t index = 0; index < a.size(); ++index) {
            const bool same = std::memcmp(&a[index], &b[index], sizeof(a[index])) == 0;
            if (!same) {
                if (differing == 0) firstIndex = index;
                ++differing;
                worst = std::max(worst, std::max(std::abs(double(a[index].u) - double(b[index].u)),
                                                 std::abs(double(a[index].v) - double(b[index].v))));
            }
        }
        std::printf("%s：%zu / %zu 不同，最大差 %.6f，首处 %zu（新 %.6f,%.6f 旧 %.6f,%.6f）\n",
                    name, differing, a.size(), worst, firstIndex,
                    double(a[firstIndex].u), double(a[firstIndex].v),
                    double(b[firstIndex].u), double(b[firstIndex].v));
    };
    compare("master", newMesh.master, legacyMesh.master);
    compare("slave", newMesh.slave, legacyMesh.slave);

    // ---- 配置：两侧各自从元数据解析一遍 ----
    //
    // 网格一致之后，剩下的分歧只能在"喂给 kernel 的那些数"上：seam 的宽高与首行、
    // 流场网格、中间圆柱。旧实现在 `oq101_main10_stitcher.cpp` 里解析，新实现在
    // `resolveOq101Configuration`；两处各算一遍就是两份可以分叉的事实。
    recipe::Oq101Requirements requested;
    requested.inputWidth = 3840;
    requested.inputHeight = 3840;
    requested.resourceRoot = "/tmp";
    recipe::Oq101MetadataFacts facts;
    facts.productSchema = meta.value().productSchema;
    facts.productName = meta.value().clip.productName;
    facts.sensorWidth = meta.value().clip.sensorWidth.value_or(0U);
    facts.sensorHeight = meta.value().clip.sensorHeight.value_or(0U);
    facts.hasCalibration = meta.value().calibration.has_value();
    facts.hasImuFrames = !meta.value().imuFrames.empty();
    facts.hasEisTiming = true;
    auto resolved = recipe::resolveOq101Configuration(requested, facts);
    if (!resolved) {
        std::printf("new configuration: %s\n", resolved.error().describe().c_str());
        return 1;
    }
    const recipe::Oq101Configuration& c = resolved.value().configuration;
    std::printf("new    配置：seam %zux%zu firstRow %zu flow %zux%zu cylinder %zux%zu output %zux%zu\n",
                c.seamWidth, c.seamHeight, c.seamFirstRow, c.flowWidth, c.flowHeight,
                c.cylinderWidth, c.cylinderHeight, c.outputWidth, c.outputHeight);

    // ---- PanoRect：覆盖图案只由网格与遮罩决定 ----
    //
    // 用**全白**的两只眼跑两侧的 PanoRect：黑的地方只能来自 UV 出界或遮罩为零，
    // 与像素内容无关。所以这一段比的是"哪些点有覆盖"，而这正是真素材上那些黑楔子
    // 的来路——它不需要解码，也不需要真实颜色。
    const std::size_t seamWidth = c.seamWidth;
    const std::size_t seamHeight = c.seamHeight;
    const std::size_t panoramaHeight = seamWidth / 2U;
    const std::size_t firstRow = c.seamFirstRow;
    const std::size_t eye = 3840U;
    std::vector<std::uint16_t> white(eye * eye * 4U, 0x3C00U);  // half 1.0
    legacy::ConstRgba16FloatImageView legacyEye{white.data(), eye, eye,
                                                eye * 4U * sizeof(std::uint16_t)};
    pano::platforms::host::Rgba16FloatSpan newEye{
        white.data(), eye, eye, eye * 4U * sizeof(std::uint16_t)};

    const std::string caseRoot = std::string{argv[0]};
    // 遮罩要真的那一对：oq102 是 1920²。资源根从环境变量来，缺了就只比网格。
    const char* resourceRoot = std::getenv("PSK_DJI_RESOURCE_ROOT");
    if (resourceRoot == nullptr) {
        std::printf("没有 PSK_DJI_RESOURCE_ROOT，跳过 PanoRect 覆盖对照\n");
        return 0;
    }
    auto legacyMasks = lm.product_schema == "oq102"
        ? legacy::loadDjiStudio102PanoRectMasks1211(resourceRoot)
        : legacy::loadDjiStudio101PanoRectMasks1211(resourceRoot);
    if (!legacyMasks.ok()) {
        std::printf("legacy masks: %s\n", legacyMasks.status().message.c_str());
        return 1;
    }
    auto newMasks = meta.value().productSchema == "oq102"
        ? recipe::loadOq102PanoRectMasks(resourceRoot)
        : recipe::loadOq101PanoRectMasks(resourceRoot);
    if (!newMasks) {
        std::printf("new masks: %s\n", newMasks.error().describe().c_str());
        return 1;
    }
    std::printf("遮罩：legacy %zux%zu/%zux%zu srgb=%d/%d  new %zux%zu/%zux%zu srgb=%d/%d\n",
                legacyMasks.value().camera_0_master.width,
                legacyMasks.value().camera_0_master.height,
                legacyMasks.value().camera_1_slave.width,
                legacyMasks.value().camera_1_slave.height,
                legacyMasks.value().camera_0_master.srgb_sampling ? 1 : 0,
                legacyMasks.value().camera_1_slave.srgb_sampling ? 1 : 0,
                newMasks.value().camera_0_master.width,
                newMasks.value().camera_0_master.height,
                newMasks.value().camera_1_slave.width,
                newMasks.value().camera_1_slave.height,
                newMasks.value().camera_0_master.srgb_sampling ? 1 : 0,
                newMasks.value().camera_1_slave.srgb_sampling ? 1 : 0);
    // 遮罩的字节也比一遍：两侧读的是同一个文件，差一位就说明解码路径不同。
    {
        const auto& a = legacyMasks.value().camera_0_master.encoded_red;
        const auto& b = newMasks.value().camera_0_master.encoded_red;
        std::size_t differing = 0;
        if (a.size() != b.size()) {
            std::printf("遮罩字节数不同：%zu vs %zu\n", a.size(), b.size());
        } else {
            for (std::size_t index = 0; index < a.size(); ++index) {
                if (a[index] != b[index]) ++differing;
            }
            std::printf("master 遮罩：%zu / %zu 字节不同\n", differing, a.size());
        }
    }

    auto legacyViews = legacy::renderDjiPanoRectCpuMeshBgra8Rows(
        legacyMesh, legacyMasks.value(), seamWidth, panoramaHeight, firstRow,
        seamHeight, legacyEye, legacyEye);
    if (!legacyViews.ok()) {
        std::printf("legacy PanoRect: %s\n", legacyViews.status().message.c_str());
        return 1;
    }
    auto newViews = recipe::renderPanoRectCpuMeshBgra8Rows(
        newMesh, newMasks.value(), seamWidth, panoramaHeight, firstRow,
        seamHeight, newEye, newEye);
    if (!newViews) {
        std::printf("new PanoRect: %s\n", newViews.error().describe().c_str());
        return 1;
    }
    const auto compareCoverage = [](const char* name, const auto& a,
                                    const auto& b) {
        if (a.pixels.size() != b.pixels.size()) {
            std::printf("%s：字节数不同 %zu vs %zu\n", name, a.pixels.size(),
                        b.pixels.size());
            return;
        }
        std::size_t differing = 0;
        std::size_t opaqueA = 0;
        std::size_t opaqueB = 0;
        for (std::size_t index = 0; index < a.pixels.size(); index += 4U) {
            if (a.pixels[index + 3U] == 255U) ++opaqueA;
            if (b.pixels[index + 3U] == 255U) ++opaqueB;
            for (unsigned channel = 0; channel < 4U; ++channel) {
                if (a.pixels[index + channel] != b.pixels[index + channel]) {
                    ++differing;
                    break;
                }
            }
        }
        const std::size_t total = a.pixels.size() / 4U;
        std::printf("%s：%zu / %zu 像素不同；不透明 legacy %zu new %zu\n", name,
                    differing, total, opaqueA, opaqueB);
    };
    compareCoverage("upper", legacyViews.value().upper, newViews.value().upper);
    compareCoverage("lower", legacyViews.value().lower, newViews.value().lower);
    (void)caseRoot;

    // ---- Cylinder：同样只比"哪些点有覆盖" ----
    //
    // 两只眼与 seam 都给全白：黑的地方只能来自 UV 出界。真素材的网格里有大量
    // 出界的 UV（master 第 0 行是 (18.77, -19.52)），而单元用例的合成网格全在
    // [0,1] 内——**出界那条分支从来没被对照过**，而它正是成片上那些黑楔子的判据。
    // **尺寸要用产品那一个。** 出界的 UV 只在某些光栅位置上出现，粗网格会跳过
    // 它们——这一条第一版用 960×480，两侧都是"零个黑像素"，而真素材上的黑楔子
    // 就在这个分支里。
    const char* coarse = std::getenv("PSK_CYLINDER_COARSE");
    const std::size_t cylinderWidth = coarse != nullptr ? 960U : 7680U;
    const std::size_t cylinderHeight = coarse != nullptr ? 480U : 3840U;
    std::vector<std::uint8_t> whiteSeam(seamWidth * 8U * 4U, 255U);
    legacy::ConstImageView legacySeam{whiteSeam.data(), seamWidth, 8U,
                                      seamWidth * 4U,
                                      legacy::PixelFormat::bgra8};
    pano::ImageDescriptor seamDescriptor;
    seamDescriptor.width = static_cast<std::uint32_t>(seamWidth);
    seamDescriptor.height = 8U;
    seamDescriptor.sample = pano::SampleType::unorm8;
    seamDescriptor.channels = pano::ChannelOrder::bgra;
    seamDescriptor.bitsPerSample = 8;
    seamDescriptor.hasAlpha = true;
    seamDescriptor.validRegion =
        pano::Rect{0, 0, seamDescriptor.width, seamDescriptor.height};
    pano::platforms::host::ImageSpan newSeam{whiteSeam.data(), seamWidth * 4U,
                                             seamDescriptor};
    legacy::DjiEisCpuCylinderOptions legacyCylinder;
    legacyCylinder.stitch_width =
        static_cast<float>(seamHeight) / static_cast<float>(panoramaHeight);
    legacyCylinder.effect_control = {static_cast<std::int32_t>(eye), 0};
    legacyCylinder.mesh_contains_intra_frame_stabilization = true;
    recipe::EisCpuCylinderOptions newCylinder;
    newCylinder.stitch_width = legacyCylinder.stitch_width;
    newCylinder.effect_control = {static_cast<std::int32_t>(eye), 0};
    newCylinder.mesh_contains_intra_frame_stabilization = true;

    auto legacyPanorama = legacy::renderDjiEisCpuCylinderRgba16Float(
        legacyMesh, legacyEye, legacyEye, legacySeam, cylinderWidth,
        cylinderHeight, legacyCylinder);
    if (!legacyPanorama.ok()) {
        std::printf("legacy cylinder: %s\n",
                    legacyPanorama.status().message.c_str());
        return 1;
    }
    auto newPanorama = recipe::renderEisCpuCylinderRgba16Float(
        newMesh, newEye, newEye, newSeam, cylinderWidth, cylinderHeight,
        newCylinder);
    if (!newPanorama) {
        std::printf("new cylinder: %s\n", newPanorama.error().describe().c_str());
        return 1;
    }
    {
        const auto& a = legacyPanorama.value().half_bits;
        const auto& b = newPanorama.value().half_bits;
        std::size_t differing = 0;
        std::size_t blackA = 0;
        std::size_t blackB = 0;
        const std::size_t count = std::min(a.size(), b.size()) / 4U;
        for (std::size_t index = 0; index < count; ++index) {
            const std::uint16_t* pa = a.data() + index * 4U;
            const std::uint16_t* pb = b.data() + index * 4U;
            const bool sameA = pa[0] == pb[0] && pa[1] == pb[1] && pa[2] == pb[2];
            if (!sameA) ++differing;
            if (pa[0] == 0U && pa[1] == 0U && pa[2] == 0U) ++blackA;
            if (pb[0] == 0U && pb[1] == 0U && pb[2] == 0U) ++blackB;
        }
        std::printf("cylinder：%zu / %zu 像素不同；全黑 legacy %zu new %zu\n",
                    differing, count, blackA, blackB);
    }

    // ---- 全局旋转矩阵：这条链上最后一个没被对照过的环节 ----
    //
    // 旧实现是 `DjiOq101EisStabilizer::matrices(metadata, frame)` → D/E/studioView
    // → `makeDjiOsmo360GlobalRotation`；新实现是 `composeEisAndHorizontalRotation`
    // 加片段级的 D → `composeStudioViewMatrix` → `makeOsmo360GlobalRotation`。
    // 两条各自都有单元对照，但**没有谁把它们在同一份真元数据上比过**。
    {
        legacy::DjiOq101EisStabilizer stabilizer;
        const legacy::Status ready = stabilizer.initialize(lm);
        if (!ready.ok()) {
            std::printf("legacy stabilizer: %s\n", ready.message.c_str());
            return 1;
        }
        auto legacyMatrices = stabilizer.matrices(lm, 0U);
        if (!legacyMatrices.ok()) {
            std::printf("legacy matrices: %s\n",
                        legacyMatrices.status().message.c_str());
            return 1;
        }
        auto legacyRotation =
            legacy::makeDjiOsmo360GlobalRotation(legacyMatrices.value());
        if (!legacyRotation.ok()) {
            std::printf("legacy rotation: %s\n",
                        legacyRotation.status().message.c_str());
            return 1;
        }
        auto newRotation = recipe::makeOsmo360GlobalRotation(
            geometry.value().studioView);
        if (!newRotation) {
            std::printf("new rotation: %s\n",
                        newRotation.error().describe().c_str());
            return 1;
        }
        std::size_t differing = 0;
        for (unsigned index = 0; index < 9U; ++index) {
            if (legacyRotation.value().values[index] !=
                newRotation.value().values[index]) {
                ++differing;
            }
        }
        std::printf("全局旋转矩阵：%u / 9 项不同\n",
                    static_cast<unsigned>(differing));
        if (differing != 0U) {
            for (unsigned row = 0; row < 3U; ++row) {
                std::printf("  legacy %+.9f %+.9f %+.9f   new %+.9f %+.9f %+.9f\n",
                            double(legacyRotation.value().values[row * 3U]),
                            double(legacyRotation.value().values[row * 3U + 1U]),
                            double(legacyRotation.value().values[row * 3U + 2U]),
                            double(newRotation.value().values[row * 3U]),
                            double(newRotation.value().values[row * 3U + 1U]),
                            double(newRotation.value().values[row * 3U + 2U]));
            }
        }
        // D 与 E 也逐项比：不同的那一个指出分歧在哪一半。
        const auto compareMatrix = [](const char* name,
                                      const legacy::DjiEisRuntimeMatrix3& a,
                                      const recipe::EisRotation3d& b) {
            std::size_t differingItems = 0;
            double worst = 0.0;
            for (unsigned index = 0; index < 9U; ++index) {
                const double left = a.row_major[index];
                const double right = b.values[index];
                if (left != right) {
                    ++differingItems;
                    worst = std::max(worst, std::abs(left - right));
                }
            }
            std::printf("%s：%zu / 9 项不同，最大差 %.3e\n", name,
                        differingItems, worst);
        };
        compareMatrix("direction D", legacyMatrices.value().direction_lock,
                      geometry.value().direction);
        compareMatrix("eisAndHorizontal E",
                      legacyMatrices.value().eis_and_horizontal,
                      geometry.value().eisAndHorizontal);
        {
            // studioView 在新侧是另一个类型（`EisRuntimeMatrix3`），字段名也不同。
            std::size_t differingItems = 0;
            double worst = 0.0;
            for (unsigned index = 0; index < 9U; ++index) {
                const double left =
                    legacyMatrices.value().studio_view.row_major[index];
                const double right = geometry.value().studioView.rowMajor[index];
                if (left != right) {
                    ++differingItems;
                    worst = std::max(worst, std::abs(left - right));
                }
            }
            std::printf("studioView：%zu / 9 项不同，最大差 %.3e\n",
                        differingItems, worst);
        }
    }
    return 0;
}
