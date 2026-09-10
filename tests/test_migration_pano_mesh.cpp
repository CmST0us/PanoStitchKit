// 迁移等价性：全景网格与 EIS 的 CPU 几何与旧的 eis_mesh 逐位相同。
//
// 这些结构是上传给 GPU 的 buffer 的内存镜像。顶点差一位、索引少一个退化
// 项，成片上就是整幅错位或撕裂——而 CPU 侧看起来一切正常。所以这里比较
// 每一个 float 的位型和每一个索引，不设容差。
//
// 覆盖全部公开入口：解码、四种静态网格、两种 CPU 网格、相机参数转换、
// 角度表、温度滤波、射线生成、双相机网格，以及 pano rolling 的三档分派。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace {

int failures = 0;
int comparisons = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace recipe = pano::recipes::studio1211;

bool sameBits(float a, float b) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}
bool sameBits(double a, double b) {
    std::uint64_t left = 0;
    std::uint64_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

bool sameVertices(const std::vector<panostitchkit::DjiPanoMeshVertex>& a,
                  const std::vector<recipe::PanoMeshVertex>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameBits(a[index].x, b[index].x) ||
            !sameBits(a[index].y, b[index].y) ||
            !sameBits(a[index].z, b[index].z) ||
            !sameBits(a[index].w, b[index].w)) {
            return false;
        }
    }
    return true;
}

bool sameTexcoords(const std::vector<panostitchkit::DjiPanoMeshTexCoord>& a,
                   const std::vector<recipe::PanoMeshTexCoord>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameBits(a[index].u, b[index].u) ||
            !sameBits(a[index].v, b[index].v)) {
            return false;
        }
    }
    return true;
}

bool sameGrid(const panostitchkit::DjiPanoCpuGrid& a,
              const recipe::PanoCpuGrid& b) {
    return a.width == b.width && a.height == b.height &&
           static_cast<int>(a.primitive) == static_cast<int>(b.primitive) &&
           sameVertices(a.vertices, b.vertices) &&
           sameTexcoords(a.model_texcoords, b.modelTexcoords) &&
           a.indices == b.indices;
}

bool sameMesh(const panostitchkit::DjiEisDualCameraCpuMesh& a,
              const recipe::EisDualCameraCpuMesh& b) {
    return a.width == b.width && a.height == b.height &&
           sameTexcoords(a.master, b.master) &&
           sameTexcoords(a.slave, b.slave) &&
           a.master_row_begin == b.masterRowBegin &&
           a.master_row_end == b.masterRowEnd &&
           a.slave_row_begin == b.slaveRowBegin &&
           a.slave_row_end == b.slaveRowEnd;
}

// remap 表：两个 little-endian uint32，单位是 0.01 源像素。
std::vector<std::uint8_t> makeRemapBytes(std::mt19937& random,
                                         std::size_t width,
                                         std::size_t height) {
    std::vector<std::uint8_t> bytes(width * height * 8);
    std::uniform_int_distribution<std::uint32_t> value(0, 383900);
    for (std::size_t index = 0; index < width * height; ++index) {
        for (unsigned component = 0; component < 2; ++component) {
            const std::uint32_t raw = value(random);
            for (unsigned byte = 0; byte < 4; ++byte) {
                bytes[index * 8 + component * 4 + byte] =
                    static_cast<std::uint8_t>(raw >> (byte * 8));
            }
        }
    }
    return bytes;
}

panostitchkit::FactoryLensCalibration makeLegacyLens(double seed) {
    panostitchkit::FactoryLensCalibration lens;
    lens.fx = 1200.0 + seed;
    lens.fy = 1201.5 + seed;
    lens.cx = 960.25 + seed;
    lens.cy = 960.75 - seed;
    lens.xi = 0.35 + seed * 0.01;
    for (unsigned index = 0; index < 7; ++index) {
        lens.radial[index] = 0.001 * (index + 1) + seed * 0.0001;
    }
    lens.radial_count = 7;
    lens.tangential[0] = 0.0002 + seed * 1e-5;
    lens.tangential[1] = -0.0003 - seed * 1e-5;
    lens.tangential_count = 2;
    lens.yaw = 0.02 + seed * 0.001;
    lens.pitch = -0.015 + seed * 0.001;
    lens.roll = 0.005 - seed * 0.001;
    lens.calibration_temperature = static_cast<std::int16_t>(40 + seed);
    lens.temperature_compensation_k = 0.0021 + seed * 1e-5;
    return lens;
}

recipe::LensCalibration toRecipeLens(
    const panostitchkit::FactoryLensCalibration& lens) {
    recipe::LensCalibration out;
    out.fx = lens.fx;
    out.fy = lens.fy;
    out.cx = lens.cx;
    out.cy = lens.cy;
    out.xi = lens.xi;
    out.radial = lens.radial;
    out.radialCount = lens.radial_count;
    out.tangential = lens.tangential;
    out.tangentialCount = lens.tangential_count;
    out.yaw = lens.yaw;
    out.pitch = lens.pitch;
    out.roll = lens.roll;
    out.calibrationTemperature = lens.calibration_temperature;
    out.temperatureCompensationK = lens.temperature_compensation_k;
    return out;
}

bool sameIntrinsic(const panostitchkit::DjiEisCameraIntrinsic& a,
                   const recipe::EisCameraIntrinsic& b) {
    if (!sameBits(a.fx, b.fx) || !sameBits(a.fy, b.fy) ||
        !sameBits(a.cx, b.cx) || !sameBits(a.cy, b.cy) ||
        !sameBits(a.xi, b.xi) || !sameBits(a.skew, b.skew) ||
        a.radial.size() != b.radial.size() ||
        a.tangential.size() != b.tangential.size() ||
        !sameBits(a.calibration_temperature, b.calibrationTemperature) ||
        !sameBits(a.temperature_compensation_k, b.temperatureCompensationK) ||
        a.temperature_compensation_k1.size() !=
            b.temperatureCompensationK1.size()) {
        return false;
    }
    for (std::size_t index = 0; index < a.radial.size(); ++index) {
        if (!sameBits(a.radial[index], b.radial[index])) return false;
    }
    for (std::size_t index = 0; index < a.tangential.size(); ++index) {
        if (!sameBits(a.tangential[index], b.tangential[index])) return false;
    }
    return true;
}

bool sameCamera(const panostitchkit::DjiEisCpuCameraParameters& a,
                const recipe::EisCpuCameraParameters& b) {
    if (!sameIntrinsic(a.intrinsic, b.intrinsic)) return false;
    for (std::size_t index = 0; index < 9; ++index) {
        if (!sameBits(a.extrinsic.row_major[index],
                      b.extrinsic.rowMajor[index])) {
            return false;
        }
    }
    return a.rotation_indices == b.rotationIndices &&
           sameBits(a.effective_sensor_temperature,
                    b.effectiveSensorTemperature);
}

void compareStaticGrids(std::mt19937& random, std::size_t width,
                        std::size_t height, std::size_t step) {
    const auto bytes0 = makeRemapBytes(random, width, height);
    const auto bytes1 = makeRemapBytes(random, width, height);
    auto legacy0 = panostitchkit::decodeDjiPanoRemapLittleEndian(bytes0, width,
                                                                 height);
    auto legacy1 = panostitchkit::decodeDjiPanoRemapLittleEndian(bytes1, width,
                                                                 height);
    auto other0 = recipe::decodePanoRemapLittleEndian(bytes0, width, height);
    auto other1 = recipe::decodePanoRemapLittleEndian(bytes1, width, height);
    if (!legacy0 || !legacy1 || !other0 || !other1) {
        note("decodePanoRemap status");
        return;
    }
    const auto a0 = std::move(legacy0).value();
    const auto a1 = std::move(legacy1).value();
    const auto b0 = std::move(other0).value();
    const auto b1 = std::move(other1).value();
    if (a0.entries.size() != b0.entries.size()) {
        note("decodePanoRemap size");
        return;
    }
    for (std::size_t index = 0; index < a0.entries.size(); ++index) {
        if (a0.entries[index].x_centipixel != b0.entries[index].xCentipixel ||
            a0.entries[index].y_centipixel != b0.entries[index].yCentipixel) {
            note("decodePanoRemap entries");
            return;
        }
    }

    {
        auto legacy = panostitchkit::buildDjiPanoRectGridInt(a0, a1);
        auto other = recipe::buildPanoRectGridInt(b0, b1);
        if (!legacy || !other) {
            note("buildPanoRectGridInt status");
        } else {
            const auto x = std::move(legacy).value();
            const auto y = std::move(other).value();
            if (!sameGrid(x.geometry, y.geometry) ||
                !sameTexcoords(x.camera_0_texcoords, y.camera0Texcoords) ||
                !sameTexcoords(x.camera_1_texcoords, y.camera1Texcoords)) {
                note("buildPanoRectGridInt");
            } else {
                ++comparisons;
            }
        }
    }
    {
        panostitchkit::DjiPanoRectCsvOptions legacyOptions;
        legacyOptions.sample_step = step;
        recipe::PanoRectCsvOptions options;
        options.sampleStep = step;
        auto legacy = panostitchkit::buildDjiPanoRectCsvGrid(a0, a1,
                                                             legacyOptions);
        auto other = recipe::buildPanoRectCsvGrid(b0, b1, options);
        if (!legacy || !other) {
            note("buildPanoRectCsvGrid status");
        } else {
            const auto x = std::move(legacy).value();
            const auto y = std::move(other).value();
            if (!sameGrid(x.geometry, y.geometry) ||
                !sameTexcoords(x.camera_0_texcoords, y.camera0Texcoords) ||
                !sameTexcoords(x.camera_1_texcoords, y.camera1Texcoords)) {
                note("buildPanoRectCsvGrid");
            } else {
                ++comparisons;
            }
        }
    }
    for (bool shifted : {false, true}) {
        panostitchkit::DjiPanoSphereCsvOptions legacyOptions;
        legacyOptions.sample_step = step;
        legacyOptions.context_8c_nonzero = shifted;
        recipe::PanoSphereCsvOptions options;
        options.sampleStep = step;
        options.context8cNonzero = shifted;
        for (unsigned variant = 0; variant < 2; ++variant) {
            auto legacy =
                variant == 0
                    ? panostitchkit::buildDjiPanoSphereCsvGrid(a0, a1,
                                                               legacyOptions)
                    : panostitchkit::buildDjiPanoSphereCsv2Grid(a0, a1,
                                                                legacyOptions);
            auto other = variant == 0
                             ? recipe::buildPanoSphereCsvGrid(b0, b1, options)
                             : recipe::buildPanoSphereCsv2Grid(b0, b1, options);
            if (!legacy || !other) {
                note("buildPanoSphereCsvGrid status");
                continue;
            }
            const auto x = std::move(legacy).value();
            const auto y = std::move(other).value();
            if (!sameGrid(x.geometry, y.geometry) ||
                !sameTexcoords(x.camera_0_texcoords, y.camera0Texcoords) ||
                !sameTexcoords(x.camera_1_texcoords, y.camera1Texcoords)) {
                note("buildPanoSphereCsvGrid");
            } else {
                ++comparisons;
            }
        }
    }
}

void compareCpuGrids(std::size_t width, std::size_t height, float scale) {
    auto legacySphere =
        panostitchkit::buildDjiPanoSphereCpuGrid(width, height, scale);
    auto sphere = recipe::buildPanoSphereCpuGrid(width, height, scale);
    if (!legacySphere || !sphere) {
        note("buildPanoSphereCpuGrid status");
    } else if (!sameGrid(std::move(legacySphere).value(),
                         std::move(sphere).value())) {
        note("buildPanoSphereCpuGrid");
    } else {
        ++comparisons;
    }

    auto legacyRect = panostitchkit::buildDjiPanoRectCpuGrid(width, height);
    auto rect = recipe::buildPanoRectCpuGrid(width, height);
    if (!legacyRect || !rect) {
        note("buildPanoRectCpuGrid status");
    } else if (!sameGrid(std::move(legacyRect).value(),
                         std::move(rect).value())) {
        note("buildPanoRectCpuGrid");
    } else {
        ++comparisons;
    }
}

void compareTables() {
    const auto& a = panostitchkit::djiEisLensThetaTables1145();
    const auto& b = recipe::eisLensThetaTables1145();
    for (std::size_t index = 0;
         index < panostitchkit::kDjiEisLensThetaSampleCount; ++index) {
        if (!sameBits(a.common[index], b.common[index]) ||
            !sameBits(a.lens_type_1[index], b.lensType1[index]) ||
            !sameBits(a.lens_type_2[index], b.lensType2[index]) ||
            !sameBits(a.lens_type_3[index], b.lensType3[index])) {
            note("lens theta tables");
            return;
        }
    }
    ++comparisons;
}

void comparePaddingAndMasks() {
    // 表里的七个高度，加上表外的两个。
    const std::int32_t heights[] = {1472, 1920, 2880, 2976, 3840,
                                    5632, 5984, 1080, 0};
    for (std::int32_t height : heights) {
        const auto a = panostitchkit::buildDjiPanoRectPaddingParams(height);
        const auto b = recipe::buildPanoRectPaddingParams(height);
        if (a.texture_height != b.textureHeight || a.padding != b.padding) {
            note("paddingParams");
            return;
        }
    }
    const char* products[] = {"10.1.0", "10.2.0", "", "99.9.9"};
    for (const char* product : products) {
        for (const char* override0 : {"", "custom0.png"}) {
            const auto a = panostitchkit::resolveDjiPanoRectMaskFilenames1145(
                product, override0, "");
            const auto b = recipe::resolvePanoRectMaskFilenames1145(
                product, override0, "");
            if (a.mask00_inward != b.mask00Inward ||
                a.mask01_outward != b.mask01Outward) {
                note("maskFilenames");
                return;
            }
        }
    }
    ++comparisons;
}

void compareCameraParameters() {
    const auto masterLens = makeLegacyLens(0.0);
    const auto slaveLens = makeLegacyLens(1.0);
    panostitchkit::PanoramaCalibration legacyPair;
    legacyPair.master = masterLens;
    legacyPair.slave = slaveLens;
    recipe::DualLensCalibration pair;
    pair.master = toRecipeLens(masterLens);
    pair.slave = toRecipeLens(slaveLens);

    auto legacy = panostitchkit::makeDjiEisDualCameraParameters(legacyPair);
    auto other = recipe::makeEisDualCameraParameters(pair);
    if (!legacy || !other) {
        note("makeEisDualCameraParameters status");
        return;
    }
    const auto a = std::move(legacy).value();
    const auto b = std::move(other).value();
    if (!sameCamera(a.master, b.master) || !sameCamera(a.slave, b.slave)) {
        note("makeEisDualCameraParameters");
        return;
    }
    ++comparisons;

    // 温度滤波：首帧、连续帧、超出 DirectionLock 窗口、以及无效外部温度。
    panostitchkit::DjiEisCpuTemperatureState legacyState;
    recipe::EisCpuTemperatureState state;
    panostitchkit::resetDjiEisCpuTemperatureState(
        legacyState, a.master.intrinsic, a.slave.intrinsic);
    recipe::resetEisCpuTemperatureState(state, b.master.intrinsic,
                                        b.slave.intrinsic);
    const struct {
        std::int32_t frame;
        std::int64_t lock;
        bool enabled;
        bool valid;
        float value;
    } steps[] = {
        {0, 0, true, true, 45.0F},   {1, 0, true, true, 46.5F},
        {2, 0, true, true, 47.0F},   {40, 0, true, true, 48.0F},
        {41, 40, true, true, 49.0F}, {42, 40, false, true, 50.0F},
        {43, 40, true, false, 0.0F}, {44, 40, true, true, -200.0F},
    };
    for (const auto& step : steps) {
        panostitchkit::DjiEisCpuTemperatureFrame legacyFrame;
        legacyFrame.frame_index = step.frame;
        legacyFrame.direction_lock_last_frame_index = step.lock;
        legacyFrame.both_temperature_compensation_enabled = step.enabled;
        legacyFrame.master = {step.valid, step.value};
        legacyFrame.slave = {step.valid, step.value + 0.5F};
        recipe::EisCpuTemperatureFrame frame;
        frame.frameIndex = step.frame;
        frame.directionLockLastFrameIndex = step.lock;
        frame.bothTemperatureCompensationEnabled = step.enabled;
        frame.master = {step.valid, step.value};
        frame.slave = {step.valid, step.value + 0.5F};

        const auto legacyTemps = panostitchkit::updateDjiEisCpuTemperatures(
            legacyState, a.master.intrinsic, a.slave.intrinsic, legacyFrame);
        const auto temps = recipe::updateEisCpuTemperatures(
            state, b.master.intrinsic, b.slave.intrinsic, frame);
        if (!sameBits(legacyTemps.master, temps.master) ||
            !sameBits(legacyTemps.slave, temps.slave)) {
            note("updateEisCpuTemperatures");
            return;
        }
    }
    ++comparisons;
}

void compareRaysAndMesh(std::size_t width, std::size_t height,
                        std::int32_t lensType, int cameraLensType) {
    auto legacyStandard =
        panostitchkit::buildDjiEisStandardPanoRays(width, height);
    auto standard = recipe::buildEisStandardPanoRays(width, height);
    if (!legacyStandard || !standard) {
        note("buildEisStandardPanoRays status");
        return;
    }
    if (!sameVertices(std::move(legacyStandard).value(),
                      std::move(standard).value())) {
        note("buildEisStandardPanoRays");
        return;
    }

    auto legacyRays = panostitchkit::buildDjiEisDualCameraPanoRays(
        width, height, lensType);
    auto rays = recipe::buildEisDualCameraPanoRays(width, height, lensType);
    if (!legacyRays || !rays) {
        note("buildEisDualCameraPanoRays status");
        return;
    }
    const auto ra = std::move(legacyRays).value();
    const auto rb = std::move(rays).value();
    if (!sameVertices(ra.master, rb.master) ||
        !sameVertices(ra.slave, rb.slave)) {
        note("buildEisDualCameraPanoRays");
        return;
    }
    ++comparisons;

    const auto masterLens = makeLegacyLens(0.0);
    const auto slaveLens = makeLegacyLens(1.0);
    panostitchkit::PanoramaCalibration legacyPair;
    legacyPair.master = masterLens;
    legacyPair.slave = slaveLens;
    recipe::DualLensCalibration pair;
    pair.master = toRecipeLens(masterLens);
    pair.slave = toRecipeLens(slaveLens);
    auto legacyCameras =
        panostitchkit::makeDjiEisDualCameraParameters(legacyPair);
    auto cameras = recipe::makeEisDualCameraParameters(pair);
    if (!legacyCameras || !cameras) {
        note("camera parameters status");
        return;
    }
    const auto ca = std::move(legacyCameras).value();
    const auto cb = std::move(cameras).value();

    panostitchkit::DjiEisCpuMeshOptions legacyOptions;
    legacyOptions.grid_width = width;
    legacyOptions.grid_height = height;
    legacyOptions.sensor_width = 3840;
    legacyOptions.sensor_height = 3840;
    legacyOptions.camera_lens_type =
        static_cast<panostitchkit::DjiEisCameraLensType>(cameraLensType);
    legacyOptions.pano_lens_type = lensType;
    recipe::EisCpuMeshOptions options;
    options.gridWidth = width;
    options.gridHeight = height;
    options.sensorWidth = 3840;
    options.sensorHeight = 3840;
    options.cameraLensType =
        static_cast<recipe::EisCameraLensType>(cameraLensType);
    options.panoLensType = lensType;

    auto legacyMesh = panostitchkit::buildDjiEisDualCameraCpuMesh(
        legacyOptions, ca.master, ca.slave);
    auto mesh = recipe::buildEisDualCameraCpuMesh(options, cb.master,
                                                  cb.slave);
    if (static_cast<bool>(legacyMesh) != static_cast<bool>(mesh)) {
        note("buildEisDualCameraCpuMesh status");
        return;
    }
    if (!legacyMesh) return;
    const auto ma = std::move(legacyMesh).value();
    const auto mb = std::move(mesh).value();
    if (!sameMesh(ma, mb)) {
        note("buildEisDualCameraCpuMesh");
        return;
    }
    ++comparisons;

    // 索引生成与三档 rolling 分派。
    auto legacyIndices =
        panostitchkit::buildDjiEisPanoRollingRotationIndices(ma.master);
    auto indices = recipe::buildEisPanoRollingRotationIndices(mb.master);
    if (!legacyIndices || !indices) {
        note("rollingRotationIndices status");
        return;
    }
    if (std::move(legacyIndices).value() != std::move(indices).value()) {
        note("rollingRotationIndices");
        return;
    }
    for (std::int32_t requested : {0, 1, 2, 3, 7}) {
        for (std::int32_t videoMode : {0, 2, 4}) {
            const auto x = panostitchkit::resolveDjiEisPanoRollingLevel(
                requested, videoMode);
            const auto y =
                recipe::resolveEisPanoRollingLevel(requested, videoMode);
            if (static_cast<int>(x) != static_cast<int>(y)) {
                note("resolveEisPanoRollingLevel");
                return;
            }
        }
    }
    ++comparisons;
}

// 有状态的 rolling 分派：level 1/2/3 走三条不同的路径，其中 level 2 会
// 在首次命中时捕获静态 mesh 并在之后忽略逐帧输入。只比一次调用发现不了
// 缓存行为的差异，所以这里连续跑多帧。
void compareRollingDispatch(std::size_t width, std::size_t height) {
    const auto masterLens = makeLegacyLens(0.0);
    const auto slaveLens = makeLegacyLens(1.0);
    panostitchkit::PanoramaCalibration legacyPair;
    legacyPair.master = masterLens;
    legacyPair.slave = slaveLens;
    recipe::DualLensCalibration pair;
    pair.master = toRecipeLens(masterLens);
    pair.slave = toRecipeLens(slaveLens);
    auto legacyCameras =
        panostitchkit::makeDjiEisDualCameraParameters(legacyPair);
    auto cameras = recipe::makeEisDualCameraParameters(pair);
    if (!legacyCameras || !cameras) {
        note("rolling camera parameters");
        return;
    }
    auto ca = std::move(legacyCameras).value();
    auto cb = std::move(cameras).value();

    // 每一档切片给一个略微不同的旋转，这样索引选错切片就会显现。
    constexpr std::size_t kSlices = 64;
    for (std::size_t index = 0; index < kSlices; ++index) {
        const float angle = 0.0005F * static_cast<float>(index);
        panostitchkit::DjiEisMatrix4 legacyMatrix;
        recipe::EisMatrix4 matrix;
        legacyMatrix.values = {1.0F, 0.0F,  0.0F, 0.0F, 0.0F, 1.0F,
                               0.0F, 0.0F,  0.0F, 0.0F, 1.0F, 0.0F,
                               angle, angle, 0.0F, 1.0F};
        matrix.values = legacyMatrix.values;
        ca.master.rotations.push_back(legacyMatrix);
        ca.slave.rotations.push_back(legacyMatrix);
        cb.master.rotations.push_back(matrix);
        cb.slave.rotations.push_back(matrix);
    }

    panostitchkit::DjiEisCpuMeshOptions legacyOptions;
    legacyOptions.grid_width = width;
    legacyOptions.grid_height = height;
    legacyOptions.sensor_width = 3840;
    legacyOptions.sensor_height = 3840;
    recipe::EisCpuMeshOptions options;
    options.gridWidth = width;
    options.gridHeight = height;
    options.sensorWidth = 3840;
    options.sensorHeight = 3840;

    panostitchkit::DjiEisPanoRollingIndexOptions legacyIndexOptions;
    legacyIndexOptions.slice_count = kSlices;
    legacyIndexOptions.slice_offset = 8;
    legacyIndexOptions.source_height = height;
    recipe::EisPanoRollingIndexOptions indexOptions;
    indexOptions.sliceCount = kSlices;
    indexOptions.sliceOffset = 8;
    indexOptions.sourceHeight = height;

    for (std::int32_t level : {1, 2, 3}) {
        panostitchkit::DjiEisPanoRollingCpuMeshState legacyState;
        recipe::EisPanoRollingCpuMeshState state;
        for (unsigned frame = 0; frame < 3; ++frame) {
            auto legacy = panostitchkit::updateDjiEisPanoRollingCpuMesh(
                legacyState, legacyOptions, ca.master, ca.slave, level, 0,
                legacyIndexOptions);
            auto other = recipe::updateEisPanoRollingCpuMesh(
                state, options, cb.master, cb.slave, level, 0, indexOptions);
            if (static_cast<bool>(legacy) != static_cast<bool>(other)) {
                note("updateEisPanoRollingCpuMesh status");
                return;
            }
            if (!legacy) break;
            if (!sameMesh(std::move(legacy).value(),
                          std::move(other).value())) {
                note("updateEisPanoRollingCpuMesh");
                return;
            }
            if (legacyState.master_static_cached != state.masterStaticCached ||
                legacyState.slave_static_cached != state.slaveStaticCached) {
                note("rolling cache state");
                return;
            }
        }
        // reset 后缓存必须同时清空。
        panostitchkit::resetDjiEisPanoRollingCpuMeshState(legacyState);
        recipe::resetEisPanoRollingCpuMeshState(state);
        if (legacyState.master_static_cached != state.masterStaticCached) {
            note("rolling reset");
            return;
        }
        ++comparisons;
    }
}

}  // namespace

int main() {
    std::mt19937 random(20260911U);
    for (std::size_t step : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        compareStaticGrids(random, 16, 12, step);
    }
    compareStaticGrids(random, 7, 5, 1);

    compareCpuGrids(8, 6, 1.0F);
    compareCpuGrids(5, 5, 0.5F);
    compareTables();
    comparePaddingAndMasks();
    compareCameraParameters();

    // 两种相机模型 × 四种 pano lens type（0 走标准射线，1/2/3 各查一张表）。
    for (int cameraLensType : {5, 8}) {
        for (std::int32_t lensType : {0, 1, 2, 3}) {
            compareRaysAndMesh(24, 16, lensType, cameraLensType);
        }
    }

    compareRollingDispatch(24, 16);

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "pano mesh migration equivalence ok (" << comparisons
              << " groups)\n";
    return 0;
}
