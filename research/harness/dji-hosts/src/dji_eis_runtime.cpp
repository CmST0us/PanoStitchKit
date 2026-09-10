#include "panostitchkit/harness/dji_eis_runtime.hpp"

#include "panostitchkit/dji_studio_resources.hpp"
#include "panostitchkit/math.hpp"
#include "panostitchkit/video_metadata.hpp"

#include "dji_eis_runtime_internal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#endif

namespace panostitchkit {

namespace internal {

Result<std::int32_t> resolveDjiOq101RuntimeVsyncPhase(
    const VideoImuFrame& frame) {
    // ImuVsyncPos.vsync_pos 是 8 相位的 proto3 隐式 uint32；相位 0 会从
    // wire 省略。DeviceAttitude.vsync 则是持续递增的 IMU 计数，两者不是
    // 同一字段，缺省时必须取 0，不能把累计计数传入 Runtime ABI。
    const std::uint32_t vsync = frame.vsync_position.value_or(0U);
    if (vsync > 7U) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI OQ101 EIS runtime 的 vsync 相位必须在 0..7");
    }
    return static_cast<std::int32_t>(vsync);
}

}  // namespace internal

namespace {

// 指纹与矩阵辅助函数只服务于下面的 macOS arm64 runtime 分支；放在闸门外会在
// 其他平台上留下一整串未使用的静态函数。
#if defined(__APPLE__) && defined(__aarch64__)

constexpr char kRuntimeSha256[] =
    "c9eca0d225137107c8524b90352f6ad742f46d4a546f434d5ff0c630929b0b6e";

DjiEisRuntimeMatrix3 multiplyMatrix(const DjiEisRuntimeMatrix3& first,
                                    const DjiEisRuntimeMatrix3& second) {
    DjiEisRuntimeMatrix3 output;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            double value = 0.0;
            for (int inner = 0; inner < 3; ++inner) {
                value += first(row, inner) * second(inner, column);
            }
            output.row_major[static_cast<std::size_t>(row * 3 + column)] =
                value;
        }
    }
    return output;
}

DjiEisRuntimeMatrix3 multiplyStudioFloatMatrix(
    const DjiEisRuntimeMatrix3& first,
    const DjiEisRuntimeMatrix3& second) noexcept {
    DjiEisRuntimeMatrix3 output;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            // EisWrapper 会先把 native double D/E 的每项收窄为
            // float，再以 inner=1 的普通乘法起始，依次融合
            // inner=0 和 inner=2。顺序不同会让实机素材相差最多
            // 数十 ULP，因此不能先用 double 乘完再统一收窄。
            const float middle =
                static_cast<float>(first(row, 1)) *
                static_cast<float>(second(1, column));
            const float with_first = std::fma(
                static_cast<float>(first(row, 0)),
                static_cast<float>(second(0, column)),
                middle);
            const float value = std::fma(
                static_cast<float>(first(row, 2)),
                static_cast<float>(second(2, column)),
                with_first);
            output.row_major[static_cast<std::size_t>(row * 3 + column)] =
                static_cast<double>(value);
        }
    }
    return output;
}

DjiEisRuntimeMatrix3 transposeMatrix(
    const DjiEisRuntimeMatrix3& matrix) noexcept {
    DjiEisRuntimeMatrix3 output;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            output.row_major[static_cast<std::size_t>(row * 3 + column)] =
                matrix(column, row);
        }
    }
    return output;
}

DjiEisRuntimeMatrix3 studioCoordinateChange(
    const DjiEisRuntimeMatrix3& direction_lock,
    const DjiEisRuntimeMatrix3& eis_horizontal) {
    DjiEisRuntimeMatrix3 basis;
    basis.row_major = {{
        0.0, 0.0, 1.0,
        0.0, -1.0, 0.0,
        1.0, 0.0, 0.0,
    }};
    // Cylinder wrapper 先生成 row-major 的 C^T*(D*E)*C，但随后
    // 把这 9 个 float 的每三项原样作为 GLK/Metal 的一列。
    // shader 执行 M*d 时实际看到的数学矩阵因而是其转置；
    // 对旋转矩阵来说这也就是用逆旋转做反向采样。C 对称且
    // 正交，所以此处 C^T==C，但最后这次整体转置不能省略。
    const DjiEisRuntimeMatrix3 product = multiplyStudioFloatMatrix(
        direction_lock, eis_horizontal);
    const DjiEisRuntimeMatrix3 wrapper_rows = multiplyMatrix(
        multiplyMatrix(basis, product), basis);
    return transposeMatrix(wrapper_rows);
}

bool finiteMatrix(const DjiEisRuntimeMatrix3& matrix) noexcept {
    return std::all_of(
        matrix.row_major.begin(), matrix.row_major.end(),
        [](double value) { return std::isfinite(value); });
}

namespace fs = std::filesystem;

struct RuntimeQuaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct RuntimeIntrinsic {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::vector<double> k;
    std::vector<double> p;
    double xi = 0.0;
    double s = 0.0;
    float temperature = 0.0F;
    bool temperature_compensation_enabled = false;
    std::uint8_t padding[3]{};
    float temperature_compensation_k = 0.0F;
    std::uint32_t vector_alignment_padding = 0U;
    std::vector<float> temperature_compensation_k1;
};

struct RuntimeExtrinsic {
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    RuntimeQuaternion camera_imu{};
    RuntimeQuaternion camera{};
    std::vector<double> rotation;
    bool camera_imu_calibration_enabled = false;
    std::uint8_t padding[7]{};
};

struct RuntimeFrameMetaOfImu {
    std::uint64_t current_timestamp = 0U;
    std::vector<RuntimeQuaternion> current_attitudes;
    float current_offset = 0.0F;
    std::uint32_t current_alignment_padding = 0U;
    std::uint64_t previous_timestamp = 0U;
    std::vector<RuntimeQuaternion> previous_attitudes;
    float previous_offset = 0.0F;
    std::uint32_t previous_alignment_padding = 0U;
    std::uint64_t next_timestamp = 0U;
    std::vector<RuntimeQuaternion> next_attitudes;
    float next_offset = 0.0F;
    std::uint32_t next_alignment_padding = 0U;
    std::int32_t vsync_position = 0;
    std::uint32_t tail_alignment_padding = 0U;
};

static_assert(sizeof(RuntimeQuaternion) == 0x20U,
              "DJI EIS Quaternion ABI 不匹配");
static_assert(sizeof(RuntimeIntrinsic) == 0x88U,
              "DJI EIS Intrinsic ABI 不匹配");
static_assert(sizeof(RuntimeExtrinsic) == 0x78U,
              "DJI EIS Extrinsic ABI 不匹配");
static_assert(sizeof(RuntimeFrameMetaOfImu) == 0x80U,
              "DJI EIS FrameMetaOfIMU ABI 不匹配");
static_assert(offsetof(RuntimeFrameMetaOfImu, current_attitudes) == 0x08U);
static_assert(offsetof(RuntimeFrameMetaOfImu, previous_timestamp) == 0x28U);
static_assert(offsetof(RuntimeFrameMetaOfImu, next_timestamp) == 0x50U);
static_assert(offsetof(RuntimeFrameMetaOfImu, vsync_position) == 0x78U);

constexpr const char* kEisInitSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS7EisInitEPPvNSt3__112basic_stringIcNS2_"
    "11char_traitsIcEENS2_9allocatorIcEEEES8_NS_13VideoResourceENS_"
    "9VideoModeEfiNS_9IntrinsicESB_NS_9ExtrinsicESC_lidiiiiiiiiNS_"
    "8LensTypeES8_NS_11CamLensTypeENS_13ExtrinsicTypeEi";
constexpr const char* kDirectionLockSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS28EisGetMatrixForDirectionLockEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_lllRNSt3__16vectorINS_10QuaternionENS4_"
    "9allocatorIS6_EEEESA_iiii";
constexpr const char* kDirectionSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS24EisGetMatrixForDirectionEPviRNSt3__1"
    "6vectorINS_10QuaternionENS1_9allocatorIS3_EEEEllllidi";
constexpr const char* kEisHorizontalSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS31EisGetMatrixForEisAndHorizontalEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_llli";
constexpr const char* kEisReleaseSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS10EisReleaseEPv";

using EisInitFunction = int (*)(
    void**, std::string, std::string, int, int, float, int,
    RuntimeIntrinsic, RuntimeIntrinsic, RuntimeExtrinsic, RuntimeExtrinsic,
    long, int, double, int, int, int, int, int, int, int, int, int,
    std::string, int, int, int);
using DirectionLockFunction = double* (*)(
    void*, int, const RuntimeFrameMetaOfImu&, const RuntimeFrameMetaOfImu&,
    const RuntimeFrameMetaOfImu&, long, long, long,
    std::vector<RuntimeQuaternion>&, std::vector<RuntimeQuaternion>&,
    int, int, int, int);
using DirectionFunction = double* (*)(
    void*, int, std::vector<RuntimeQuaternion>&,
    long, long, long, long, int, double, int);
using EisHorizontalFunction = double* (*)(
    void*, int, const RuntimeFrameMetaOfImu&, const RuntimeFrameMetaOfImu&,
    const RuntimeFrameMetaOfImu&, long, long, long, int);
using EisReleaseFunction = int (*)(void*);

Result<std::string> canonicalRuntimeFile(const std::string& path) {
    if (path.empty() || !fs::path(path).is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI EIS runtime 路径必须是非空绝对路径");
    }
    std::error_code error;
    const fs::path canonical = fs::canonical(path, error);
    if (error || !fs::is_regular_file(canonical, error)) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 DJI EIS runtime 文件: " + path);
    }
    return canonical.string();
}

Result<std::string> sha256File(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return Status::error(ErrorCode::io_error,
                             "无法读取 DJI EIS runtime 指纹");
    }
    const std::streamoff end = stream.tellg();
    if (end <= 0 || static_cast<std::uint64_t>(end) >
                        std::numeric_limits<CC_LONG>::max()) {
        return Status::error(ErrorCode::invalid_format,
                             "DJI EIS runtime 文件尺寸无效");
    }
    std::vector<unsigned char> bytes(static_cast<std::size_t>(end));
    stream.seekg(0, std::ios::beg);
    stream.read(reinterpret_cast<char*>(bytes.data()), end);
    if (!stream) {
        return Status::error(ErrorCode::io_error,
                             "读取 DJI EIS runtime 指纹失败");
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH]{};
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
    constexpr char kHex[] = "0123456789abcdef";
    std::string output;
    output.resize(CC_SHA256_DIGEST_LENGTH * 2U);
    for (std::size_t index = 0U; index < CC_SHA256_DIGEST_LENGTH; ++index) {
        output[index * 2U] = kHex[digest[index] >> 4U];
        output[index * 2U + 1U] = kHex[digest[index] & 0x0fU];
    }
    return output;
}

RuntimeQuaternion runtimeQuaternion(const Quaternion& value) noexcept {
    return {value.x, value.y, value.z, value.w};
}

Status validateLens(const FactoryLensCalibration& lens,
                    const char* label) {
    if (!std::isfinite(lens.fx) || !std::isfinite(lens.fy) ||
        !std::isfinite(lens.cx) || !std::isfinite(lens.cy) ||
        lens.fx <= 0.0 || lens.fy <= 0.0 ||
        lens.radial_count < 5U || lens.radial_count > lens.radial.size() ||
        lens.tangential_count < 2U ||
        lens.tangential_count > lens.tangential.size()) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("DJI EIS runtime 的 ") + label +
                " 镜头标定不完整");
    }
    return Status::success();
}

RuntimeIntrinsic runtimeIntrinsic(const FactoryLensCalibration& lens) {
    RuntimeIntrinsic output;
    output.fx = lens.fx;
    output.fy = lens.fy;
    output.cx = lens.cx;
    output.cy = lens.cy;
    output.k.assign(lens.radial.begin(),
                    lens.radial.begin() + lens.radial_count);
    output.p.assign(lens.tangential.begin(),
                    lens.tangential.begin() + lens.tangential_count);
    output.xi = lens.xi;
    output.s = lens.scalar_0f8;
    output.temperature = static_cast<float>(lens.calibration_temperature);
    output.temperature_compensation_enabled =
        lens.temperature_compensation_enabled;
    output.temperature_compensation_k =
        static_cast<float>(lens.temperature_compensation_k);
    return output;
}

RuntimeExtrinsic runtimeExtrinsic(const FactoryLensCalibration& lens) {
    RuntimeExtrinsic output;
    output.yaw = lens.yaw;
    output.pitch = lens.pitch;
    output.roll = lens.roll;
    output.camera_imu = runtimeQuaternion(lens.camera_imu_extrinsic);
    output.camera = runtimeQuaternion(lens.camera_extrinsic);
    const Mat3 rotation = djiExtrinsicRotation(
        lens.pitch, lens.yaw, lens.roll);
    output.rotation.resize(9U);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            output.rotation[static_cast<std::size_t>(row * 3 + column)] =
                rotation(row, column);
        }
    }
    output.camera_imu_calibration_enabled =
        lens.camera_imu_calibration_enabled;
    return output;
}

Status copyAttitudes(const TimedVideoAttitude* source,
                     std::uint64_t& timestamp,
                     std::vector<RuntimeQuaternion>& attitudes,
                     float& offset,
                     const char* label) {
    if (source == nullptr || source->imu_to_world.empty()) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("DJI EIS runtime 缺少 ") + label + " 姿态组");
    }
    timestamp = source->timestamp;
    offset = source->offset;
    attitudes.reserve(source->imu_to_world.size());
    for (const Quaternion& value : source->imu_to_world) {
        const double length_squared = value.x * value.x + value.y * value.y +
            value.z * value.z + value.w * value.w;
        if (!std::isfinite(length_squared) || length_squared <= 0.0) {
            return Status::error(
                ErrorCode::invalid_format,
                std::string("DJI EIS runtime 的 ") + label +
                    " 姿态包含无效四元数");
        }
        attitudes.push_back(runtimeQuaternion(value));
    }
    return Status::success();
}

Result<RuntimeFrameMetaOfImu> runtimeFrame(const VideoImuFrame& frame) {
    const TimedVideoAttitude* current = frame.preferredAttitude();
    if (current == nullptr || current->imu_to_world.empty()) {
        return Status::error(ErrorCode::invalid_format,
                             "DJI EIS runtime 缺少 current 姿态组");
    }
    const TimedVideoAttitude* previous =
        frame.multi_previous && !frame.multi_previous->imu_to_world.empty()
        ? &*frame.multi_previous : current;
    const TimedVideoAttitude* next =
        frame.multi_next && !frame.multi_next->imu_to_world.empty()
        ? &*frame.multi_next : current;

    RuntimeFrameMetaOfImu output;
    Status status = copyAttitudes(
        current,
        output.current_timestamp,
        output.current_attitudes,
        output.current_offset,
        "current");
    if (!status) return status;
    status = copyAttitudes(
        previous,
        output.previous_timestamp,
        output.previous_attitudes,
        output.previous_offset,
        "previous");
    if (!status) return status;
    status = copyAttitudes(
        next,
        output.next_timestamp,
        output.next_attitudes,
        output.next_offset,
        "next");
    if (!status) return status;
    auto vsync = internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    if (!vsync) return vsync.status();
    output.vsync_position = vsync.value();
    return output;
}

DjiEisRuntimeMatrix3 copyRuntimeMatrix(const double* values) {
    DjiEisRuntimeMatrix3 output;
    std::copy(values, values + 9, output.row_major.begin());
    return output;
}

template <typename Function>
Result<Function> loadSymbol(void* image, const char* symbol) {
    dlerror();
    void* address = dlsym(image, symbol);
    const char* error = dlerror();
    if (error != nullptr || address == nullptr) {
        return Status::error(
            ErrorCode::unsupported,
            std::string("DJI EIS runtime 缺少版本锁定符号: ") + symbol);
    }
    return reinterpret_cast<Function>(address);
}

#endif

}  // namespace

class DjiEisRuntimeHost::Impl {
public:
    mutable std::mutex mutex;
    bool initialized = false;
    std::size_t next_frame_index = 0U;
    const DjiVideoMetadata* metadata_identity = nullptr;

#if defined(__APPLE__) && defined(__aarch64__)
    void* image = nullptr;
    void* handle = nullptr;
    DirectionFunction direction = nullptr;
    DirectionLockFunction direction_lock = nullptr;
    EisHorizontalFunction eis_horizontal = nullptr;
    EisReleaseFunction release = nullptr;
    std::int32_t camera_direction = 0;
    bool direction_lock_enabled = false;
    std::vector<std::vector<RuntimeQuaternion>> physical_by_frame;
    std::vector<std::int64_t> container_pts_us;

    void releaseRuntime() noexcept {
        if (handle != nullptr && release != nullptr) {
            release(handle);
        }
        handle = nullptr;
        direction = nullptr;
        direction_lock = nullptr;
        eis_horizontal = nullptr;
        release = nullptr;
        if (image != nullptr) {
            dlclose(image);
            image = nullptr;
        }
        physical_by_frame.clear();
        container_pts_us.clear();
    }
#endif

    void resetUnlocked() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
        releaseRuntime();
#endif
        initialized = false;
        next_frame_index = 0U;
        metadata_identity = nullptr;
    }
};

DjiEisRuntimeHost::DjiEisRuntimeHost()
    : impl_(std::make_unique<Impl>()) {}

DjiEisRuntimeHost::~DjiEisRuntimeHost() {
    reset();
}

DjiEisRuntimeHost::DjiEisRuntimeHost(DjiEisRuntimeHost&&) noexcept = default;

DjiEisRuntimeHost& DjiEisRuntimeHost::operator=(
    DjiEisRuntimeHost&& other) noexcept {
    if (this != &other) {
        reset();
        impl_ = std::move(other.impl_);
    }
    return *this;
}

Status DjiEisRuntimeHost::initialize(
    const DjiVideoMetadata& metadata,
    const DjiEisRuntimeOptions& options) {
    if (impl_ == nullptr) impl_ = std::make_unique<Impl>();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->resetUnlocked();

#if !defined(__APPLE__) || !defined(__aarch64__)
    (void)metadata;
    (void)options;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 EIS Runtime Host 仅验证 macOS arm64");
#else
    if (metadata.product_schema != "oq101" ||
        metadata.product_name != "Osmo 360" ||
        metadata.proto_file_name != "dvtm_oq101.proto" ||
        !metadata.calibration || !metadata.readout_time ||
        !metadata.imu_sampling_rate || !metadata.sensor_frame_rate ||
        !metadata.eis_itd_value || !metadata.lro_value ||
        !metadata.sensor_width || !metadata.sensor_height ||
        metadata.imu_frames.empty()) {
        return Status::error(
            ErrorCode::invalid_format,
            "DJI EIS runtime 只接受字段完整的 OQ101/Osmo 360 元数据");
    }
    if (*metadata.sensor_width != 3840U ||
        *metadata.sensor_height != 3840U ||
        !std::isfinite(*metadata.sensor_frame_rate) ||
        *metadata.sensor_frame_rate <= 0.0F ||
        *metadata.readout_time == 0U ||
        *metadata.imu_sampling_rate == 0U ||
        *metadata.lro_value == 0U ||
        *metadata.readout_time > static_cast<std::uint64_t>(LONG_MAX) ||
        *metadata.imu_sampling_rate > static_cast<std::uint32_t>(INT_MAX) ||
        *metadata.lro_value > static_cast<std::uint32_t>(INT_MAX)) {
        return Status::error(
            ErrorCode::invalid_format,
            "DJI EIS runtime 的 OQ101 时序或传感器尺寸不在正式输入域");
    }
    const Status master_status = validateLens(
        metadata.calibration->master, "master");
    if (!master_status) return master_status;
    const Status slave_status = validateLens(
        metadata.calibration->slave, "slave");
    if (!slave_status) return slave_status;

    std::string runtime_path = options.bundle_path;
    if (runtime_path.empty()) {
        // 产品资源解析器只描述可安全重定位的数据文件；由 DJI 真实可执行
        // 文件派生的 bundle 只属于本 harness，因此在这里单独定位。
        auto resources = resolveDjiStudio1145Resources(options.resource_root);
        if (!resources) return resources.status();
        auto canonical_bundle = canonicalRuntimeFile(
            resources.value().root + "/runtime/PanoPreview.full.bundle");
        if (!canonical_bundle) {
            return Status::error(ErrorCode::unsupported,
                                 "资源包不包含可选的私有 EIS oracle bundle");
        }
        runtime_path = std::move(canonical_bundle).value();
    } else {
        auto canonical = canonicalRuntimeFile(runtime_path);
        if (!canonical) return canonical.status();
        runtime_path = std::move(canonical).value();
    }
    auto fingerprint = sha256File(runtime_path);
    if (!fingerprint) return fingerprint.status();
    if (fingerprint.value() != kRuntimeSha256) {
        return Status::error(
            ErrorCode::unsupported,
            "拒绝加载非 DJI Studio 1.1.45 build 26798 的 EIS runtime 指纹");
    }

    impl_->image = dlopen(runtime_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (impl_->image == nullptr) {
        const char* error = dlerror();
        const std::string reason = error == nullptr ? "未知错误" : error;
        impl_->resetUnlocked();
        return Status::error(
            ErrorCode::unsupported,
            "无法加载 DJI EIS runtime 及其同版本依赖: " + reason);
    }
    auto init = loadSymbol<EisInitFunction>(impl_->image, kEisInitSymbol);
    auto direction = loadSymbol<DirectionFunction>(
        impl_->image, kDirectionSymbol);
    auto direction_lock = loadSymbol<DirectionLockFunction>(
        impl_->image, kDirectionLockSymbol);
    auto horizontal = loadSymbol<EisHorizontalFunction>(
        impl_->image, kEisHorizontalSymbol);
    auto release = loadSymbol<EisReleaseFunction>(
        impl_->image, kEisReleaseSymbol);
    if (!init || !direction || !direction_lock || !horizontal || !release) {
        const Status status = !init ? init.status() :
            (!direction ? direction.status() :
             (!direction_lock ? direction_lock.status() :
              (!horizontal ? horizontal.status() : release.status())));
        impl_->resetUnlocked();
        return status;
    }
    impl_->direction = direction.value();
    impl_->direction_lock = direction_lock.value();
    impl_->eis_horizontal = horizontal.value();
    impl_->release = release.value();
    impl_->camera_direction = options.camera_direction;
    impl_->direction_lock_enabled = options.direction_lock_enabled;

    constexpr double kOq101FrameRate = 30000.0 / 1001.0;
    if (std::abs(static_cast<double>(*metadata.sensor_frame_rate) -
                 kOq101FrameRate) > 1.0e-3) {
        impl_->resetUnlocked();
        return Status::error(
            ErrorCode::unsupported,
            "DJI EIS runtime 当前只锁定 OQ101 30000/1001 容器时基");
    }
    if (impl_->direction_lock_enabled) {
        impl_->physical_by_frame.reserve(metadata.imu_frames.size());
        impl_->container_pts_us.reserve(metadata.imu_frames.size());
        for (std::size_t frame_index = 0U;
             frame_index < metadata.imu_frames.size();
             ++frame_index) {
            const VideoImuFrame& frame = metadata.imu_frames[frame_index];
            if (!frame.multi_current ||
                frame.multi_current->imu_to_world.empty()) {
                impl_->resetUnlocked();
                return Status::error(
                    ErrorCode::invalid_format,
                    "OQ101 帧缺少构造 DirectionLock PTS 窗口的当前物理姿态组");
            }
            std::vector<RuntimeQuaternion> physical;
            physical.reserve(frame.multi_current->imu_to_world.size());
            for (const Quaternion& value :
                 frame.multi_current->imu_to_world) {
                physical.push_back(runtimeQuaternion(value));
            }
            impl_->physical_by_frame.push_back(std::move(physical));
            if (frame_index > static_cast<std::size_t>(
                                  std::numeric_limits<std::int64_t>::max() /
                                  INT64_C(100100))) {
                impl_->resetUnlocked();
                return Status::error(ErrorCode::out_of_bounds,
                                     "OQ101 容器 PTS 计算溢出");
            }
            // 视频 stts=1001/30000；换算微秒后按最近整数，得到
            // 0,33367,66733,100100,133467,...。
            impl_->container_pts_us.push_back(
                (static_cast<std::int64_t>(frame_index) *
                     INT64_C(100100) +
                 INT64_C(1)) /
                INT64_C(3));
        }
    }

    const RuntimeIntrinsic slave_intrinsic = runtimeIntrinsic(
        metadata.calibration->slave);
    const RuntimeIntrinsic master_intrinsic = runtimeIntrinsic(
        metadata.calibration->master);
    const RuntimeExtrinsic slave_extrinsic = runtimeExtrinsic(
        metadata.calibration->slave);
    const RuntimeExtrinsic master_extrinsic = runtimeExtrinsic(
        metadata.calibration->master);
    const int status = init.value()(
        &impl_->handle,
        "10.1.0",
        metadata.proto_file_name,
        0,
        0,
        *metadata.sensor_frame_rate,
        0,
        slave_intrinsic,
        master_intrinsic,
        slave_extrinsic,
        master_extrinsic,
        static_cast<long>(*metadata.readout_time),
        static_cast<int>(*metadata.imu_sampling_rate),
        static_cast<double>(*metadata.sensor_frame_rate),
        *metadata.eis_itd_value,
        static_cast<int>(*metadata.lro_value),
        static_cast<int>(*metadata.sensor_width),
        static_cast<int>(*metadata.sensor_height),
        240,
        120,
        3840,
        3840,
        0,
        // Studio 的 OQ101 Pano/MetaHelper 调用点均传空 resourcePath；模型与
        // 蒙版由独立拼接资源链解析，不能把 case_00 路径误塞进此 ABI。
        std::string{},
        8,
        0,
        0);
    if (status != 0 || impl_->handle == nullptr) {
        impl_->resetUnlocked();
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio EisInit 失败，status=" + std::to_string(status));
    }
    impl_->metadata_identity = &metadata;
    impl_->initialized = true;
    return Status::success();
#endif
}

Result<DjiEisRuntimeFrameMatrices> DjiEisRuntimeHost::matrices(
    const DjiVideoMetadata& metadata,
    std::size_t frame_index) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "DJI EIS Runtime Host 尚未初始化");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    // Host 生命周期状态与平台无关：未初始化或 metadata 不匹配时所有平台都必须
    // 先报 invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
    if (!impl_->initialized || impl_->metadata_identity != &metadata) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI EIS Runtime Host 未初始化或 metadata 不是初始化时的同一片段");
    }
#if !defined(__APPLE__) || !defined(__aarch64__)
    (void)frame_index;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 EIS Runtime Host 仅验证 macOS arm64");
#else
    if (impl_->handle == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI EIS Runtime Host 未初始化或 metadata 不是初始化时的同一片段");
    }
    if (frame_index != impl_->next_frame_index ||
        frame_index >= metadata.imu_frames.size() ||
        frame_index > static_cast<std::size_t>(INT_MAX)) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "DJI EIS 矩阵必须从第 0 帧开始严格递增调用且帧号不能越界");
    }
    const std::size_t front_index = frame_index == 0U
        ? 0U : frame_index - 1U;
    const std::size_t back_index = std::min(
        frame_index + 1U, metadata.imu_frames.size() - 1U);
    auto front = runtimeFrame(metadata.imu_frames[front_index]);
    if (!front) return front.status();
    auto current = runtimeFrame(metadata.imu_frames[frame_index]);
    if (!current) return current.status();
    auto back = runtimeFrame(metadata.imu_frames[back_index]);
    if (!back) return back.status();
    const VideoImuFrame& frame = metadata.imu_frames[frame_index];
    if (frame.exposure_time.size() < 2U) {
        return Status::error(
            ErrorCode::invalid_format,
            "DJI EIS runtime 当前帧缺少两项曝光时间");
    }
    if (frame.frame_timestamp > static_cast<std::uint64_t>(LONG_MAX)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI EIS runtime 帧时间戳超出 long");
    }

    const long exposure_0 = static_cast<long>(frame.exposure_time[0]);
    const long exposure_1 = static_cast<long>(frame.exposure_time[1]);
    const long timestamp = static_cast<long>(frame.frame_timestamp);
    const double* direction_values = nullptr;
    const char* direction_label = nullptr;
    if (impl_->direction_lock_enabled) {
        const auto nearest_frame = [&](std::int64_t time_us) {
            const auto iterator = std::lower_bound(
                impl_->container_pts_us.begin(),
                impl_->container_pts_us.end(),
                time_us);
            if (iterator == impl_->container_pts_us.begin()) {
                return std::size_t{0};
            }
            if (iterator == impl_->container_pts_us.end()) {
                return impl_->container_pts_us.size() - 1U;
            }
            const std::size_t right = static_cast<std::size_t>(
                iterator - impl_->container_pts_us.begin());
            const std::size_t left = right - 1U;
            const std::int64_t left_distance =
                time_us - impl_->container_pts_us[left];
            const std::int64_t right_distance =
                impl_->container_pts_us[right] - time_us;
            // MetaCollector 仅在左侧严格更近时替换 lower_bound；等距时
            // 保留 lower_bound 指向的右侧帧。
            return left_distance < right_distance ? left : right;
        };
        const auto physical_interval = [&](std::int64_t begin_us,
                                           std::int64_t end_us) {
            const std::size_t begin = nearest_frame(begin_us);
            const std::size_t end = nearest_frame(end_us);
            std::vector<RuntimeQuaternion> output;
            if (begin >= end) return output;
            std::size_t count = 0U;
            for (std::size_t index = begin; index < end; ++index) {
                count += impl_->physical_by_frame[index].size();
            }
            output.reserve(count);
            for (std::size_t index = begin; index < end; ++index) {
                output.insert(output.end(),
                              impl_->physical_by_frame[index].begin(),
                              impl_->physical_by_frame[index].end());
            }
            return output;
        };
        const std::int64_t pts_us = impl_->container_pts_us[frame_index];
        std::vector<RuntimeQuaternion> first_front = physical_interval(
            pts_us - INT64_C(4000), pts_us);
        std::vector<RuntimeQuaternion> first_back = physical_interval(
            pts_us + INT64_C(1), pts_us + INT64_C(4001));
        direction_values = impl_->direction_lock(
            impl_->handle,
            static_cast<int>(frame_index),
            front.value(),
            current.value(),
            back.value(),
            exposure_0,
            exposure_1,
            timestamp,
            first_front,
            first_back,
            impl_->camera_direction,
            0,
            0,
            0);
        direction_label = "EisGetMatrixForDirectionLock";
    } else {
        // filter_mika_panorama_effect 在普通全景每帧都显式调用
        // MetaCollector::getFrameMetaEx(0)。EisWrapper 只把该 FrameMeta 的
        // index、fusion vector、IMU timestamp、两项曝光、frame timestamp、
        // vsync 与 fusion offset 转发给 EisGetMatrixForDirection；温度字段
        // 不进入此 ABI。这里不能用当前帧，也不能退化成 DirectionLock。
        const VideoImuFrame& anchor_frame = metadata.imu_frames.front();
        auto anchor = runtimeFrame(anchor_frame);
        if (!anchor) return anchor.status();
        if (anchor_frame.exposure_time.size() < 2U) {
            return Status::error(
                ErrorCode::invalid_format,
                "DJI 默认方向锚缺少 frame0 的两项曝光时间");
        }
        if (anchor_frame.frame_timestamp >
            static_cast<std::uint64_t>(LONG_MAX)) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "DJI 默认方向锚的 frame0 时间戳超出 long");
        }
        std::vector<RuntimeQuaternion> fusion =
            anchor.value().current_attitudes;
        direction_values = impl_->direction(
            impl_->handle,
            0,
            fusion,
            static_cast<long>(anchor.value().current_timestamp),
            static_cast<long>(anchor_frame.exposure_time[0]),
            static_cast<long>(anchor_frame.exposure_time[1]),
            static_cast<long>(anchor_frame.frame_timestamp),
            anchor.value().vsync_position,
            static_cast<double>(anchor.value().current_offset),
            0);
        direction_label = "EisGetMatrixForDirection";
    }
    if (direction_values == nullptr) {
        // 私有 Runtime 可能已经推进时域状态；失败后禁止以相同帧号重试。
        impl_->initialized = false;
        return Status::error(ErrorCode::unsupported,
                             std::string(direction_label) + " 返回空指针");
    }
    DjiEisRuntimeFrameMatrices output;
    output.frame_index = frame_index;
    output.direction_lock = copyRuntimeMatrix(direction_values);

    const double* horizontal_values = impl_->eis_horizontal(
        impl_->handle,
        static_cast<int>(frame_index),
        front.value(),
        current.value(),
        back.value(),
        exposure_0,
        exposure_1,
        timestamp,
        0);
    if (horizontal_values == nullptr) {
        impl_->initialized = false;
        return Status::error(ErrorCode::unsupported,
                             "EisGetMatrixForEisAndHorizontal 返回空指针");
    }
    output.eis_and_horizontal = copyRuntimeMatrix(horizontal_values);
    output.studio_view = studioCoordinateChange(
        output.direction_lock, output.eis_and_horizontal);
    if (!finiteMatrix(output.direction_lock) ||
        !finiteMatrix(output.eis_and_horizontal) ||
        !finiteMatrix(output.studio_view)) {
        impl_->initialized = false;
        return Status::error(ErrorCode::invalid_format,
                             "DJI EIS runtime 返回非有限矩阵");
    }
    ++impl_->next_frame_index;
    return output;
#endif
}

void DjiEisRuntimeHost::reset() noexcept {
    if (impl_ == nullptr) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->resetUnlocked();
}

bool DjiEisRuntimeHost::ready() const noexcept {
    if (impl_ == nullptr) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->initialized;
}

std::size_t DjiEisRuntimeHost::nextFrameIndex() const noexcept {
    if (impl_ == nullptr) return 0U;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->next_frame_index;
}

}  // namespace panostitchkit
