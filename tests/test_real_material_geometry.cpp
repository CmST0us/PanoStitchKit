// 真素材上的网格 A/B：旧实现 vs 新驱动。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "panostitchkit/eis.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/video_metadata.hpp"

#include "pano/assembly/studio1211_geometry.hpp"
#include "pano/cameras/dji/video_metadata.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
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
    return 0;
}
