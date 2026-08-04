// DJI Studio 1.1.45 内嵌 EIS 对真实 OQ101 视频的数值研究入口。
//
// 本程序不进入正式构建，也不作为公开 Host。它只用于加载经研究处理的
// PanoPreview bundle，把本项目已经解析出的 OSV 元数据送入私有 ABI，并输出
// 前若干帧的 DirectionLock、EIS+水平化及 cylinder 后置矩阵 oracle。

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "panostitchkit/panostitchkit.hpp"

namespace {

struct Quaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct Intrinsic {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::vector<double> k;
    std::vector<double> p;
    double xi = 0.0;
    double skew = 0.0;
    float calibration_temperature = 0.0F;
    bool temperature_compensation_enabled = false;
    std::uint8_t padding[3]{};
    float temperature_compensation_k = 0.0F;
    std::uint32_t vector_alignment_padding = 0;
    std::vector<float> temperature_compensation_k1;
};

struct Extrinsic {
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    Quaternion camera_imu{};
    Quaternion camera{};
    std::vector<double> rotation;
    bool camera_imu_calibration_enabled = false;
    std::uint8_t padding[7]{};
};

// FrameMetaOfIMU 的字段和偏移来自 Studio Objective-C type encoding，并由
// VideoMetadataInformationExtractor 的赋值顺序交叉确认。
struct FrameMetaOfIMU {
    std::uint64_t current_timestamp = 0;
    std::vector<Quaternion> current_attitudes;
    float current_offset = 0.0F;
    std::uint32_t current_alignment_padding = 0;
    std::uint64_t previous_timestamp = 0;
    std::vector<Quaternion> previous_attitudes;
    float previous_offset = 0.0F;
    std::uint32_t previous_alignment_padding = 0;
    std::uint64_t next_timestamp = 0;
    std::vector<Quaternion> next_attitudes;
    float next_offset = 0.0F;
    std::uint32_t next_alignment_padding = 0;
    std::int32_t vsync_position = 0;
    std::uint32_t tail_alignment_padding = 0;
};

static_assert(sizeof(Quaternion) == 0x20, "Quaternion ABI 不匹配");
static_assert(sizeof(Intrinsic) == 0x88, "Intrinsic ABI 不匹配");
static_assert(sizeof(Extrinsic) == 0x78, "Extrinsic ABI 不匹配");
static_assert(sizeof(FrameMetaOfIMU) == 0x80,
              "FrameMetaOfIMU ABI 不匹配");
static_assert(offsetof(FrameMetaOfIMU, current_attitudes) == 0x08,
              "当前姿态向量偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, previous_timestamp) == 0x28,
              "前一组时间戳偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, next_timestamp) == 0x50,
              "后一组时间戳偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, vsync_position) == 0x78,
              "vsync 偏移不匹配");

constexpr const char* kEisInitSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS7EisInitEPPvNSt3__112basic_stringIcNS2_"
    "11char_traitsIcEENS2_9allocatorIcEEEES8_NS_13VideoResourceENS_"
    "9VideoModeEfiNS_9IntrinsicESB_NS_9ExtrinsicESC_lidiiiiiiiiNS_"
    "8LensTypeES8_NS_11CamLensTypeENS_13ExtrinsicTypeEi";
constexpr const char* kDirectionLockSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS28EisGetMatrixForDirectionLockEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_lllRNSt3__16vectorINS_10QuaternionENS4_"
    "9allocatorIS6_EEEESA_iiii";
constexpr const char* kEisAndHorizontalSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS31EisGetMatrixForEisAndHorizontalEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_llli";
constexpr const char* kEisReleaseSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS10EisReleaseEPv";

using EisInit = int (*)(void**,
                        std::string,
                        std::string,
                        int,
                        int,
                        float,
                        int,
                        Intrinsic,
                        Intrinsic,
                        Extrinsic,
                        Extrinsic,
                        long,
                        int,
                        double,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        int,
                        std::string,
                        int,
                        int,
                        int);
using EisGetMatrixForDirectionLock = double* (*)(
    void*, int, const FrameMetaOfIMU&, const FrameMetaOfIMU&,
    const FrameMetaOfIMU&, long, long, long, std::vector<Quaternion>&,
    std::vector<Quaternion>&, int, int, int, int);
using EisGetMatrixForEisAndHorizontal = double* (*)(
    void*, int, const FrameMetaOfIMU&, const FrameMetaOfIMU&,
    const FrameMetaOfIMU&, long, long, long, int);
using EisRelease = int (*)(void*);

template <typename Function>
Function loadFunction(void* image, const char* symbol) {
    dlerror();
    void* address = dlsym(image, symbol);
    if (const char* error = dlerror()) {
        throw std::runtime_error(std::string("dlsym 失败: ") + error);
    }
    return reinterpret_cast<Function>(address);
}

Quaternion convert(const panostitchkit::Quaternion& value) {
    return {value.x, value.y, value.z, value.w};
}

std::vector<Quaternion> convert(
    const std::vector<panostitchkit::Quaternion>& values) {
    std::vector<Quaternion> output;
    output.reserve(values.size());
    for (const auto& value : values) output.push_back(convert(value));
    return output;
}

Intrinsic makeIntrinsic(
    const panostitchkit::FactoryLensCalibration& calibration) {
    Intrinsic output;
    output.fx = calibration.fx;
    output.fy = calibration.fy;
    output.cx = calibration.cx;
    output.cy = calibration.cy;
    output.k.assign(calibration.radial.begin(),
                    calibration.radial.begin() + calibration.radial_count);
    output.p.assign(
        calibration.tangential.begin(),
        calibration.tangential.begin() + calibration.tangential_count);
    output.xi = calibration.xi;
    output.skew = calibration.scalar_0f8;
    output.calibration_temperature =
        static_cast<float>(calibration.calibration_temperature);
    output.temperature_compensation_enabled =
        calibration.temperature_compensation_enabled;
    output.temperature_compensation_k =
        static_cast<float>(calibration.temperature_compensation_k);
    return output;
}

Extrinsic makeExtrinsic(
    const panostitchkit::FactoryLensCalibration& calibration) {
    Extrinsic output;
    output.yaw = calibration.yaw;
    output.pitch = calibration.pitch;
    output.roll = calibration.roll;
    output.camera_imu = convert(calibration.camera_imu_extrinsic);
    output.camera = convert(calibration.camera_extrinsic);
    output.camera_imu_calibration_enabled =
        calibration.camera_imu_calibration_enabled;
    return output;
}

const panostitchkit::TimedVideoAttitude* groupOrFallback(
    const std::optional<panostitchkit::TimedVideoAttitude>& group,
    const panostitchkit::TimedVideoAttitude* fallback) {
    return group && !group->imu_to_world.empty() ? &*group : fallback;
}

FrameMetaOfIMU makeFrameMeta(
    const panostitchkit::VideoImuFrame& frame) {
    const panostitchkit::TimedVideoAttitude* current =
        frame.preferredAttitude();
    if (current == nullptr || current->imu_to_world.empty()) {
        throw std::runtime_error("视频帧缺少当前 IMU 姿态");
    }
    const auto* previous = groupOrFallback(frame.multi_previous, current);
    const auto* next = groupOrFallback(frame.multi_next, current);

    FrameMetaOfIMU output;
    output.current_timestamp = current->timestamp;
    output.current_attitudes = convert(current->imu_to_world);
    output.current_offset = current->offset;
    output.previous_timestamp = previous->timestamp;
    output.previous_attitudes = convert(previous->imu_to_world);
    output.previous_offset = previous->offset;
    output.next_timestamp = next->timestamp;
    output.next_attitudes = convert(next->imu_to_world);
    output.next_offset = next->offset;
    // ImuVsyncPos.vsync_pos 的 proto3 默认值为 0；DeviceAttitude.vsync 是
    // 另一套累计计数，不能作为相位缺省值，否则 oracle 会复制生产 bug。
    const std::uint32_t vsync = frame.vsync_position.value_or(0U);
    if (vsync > 7U) {
        throw std::runtime_error("OQ101 vsync 相位超出 0..7");
    }
    output.vsync_position = static_cast<std::int32_t>(vsync);
    return output;
}

std::array<double, 9> copyMatrix(const double* value, const char* label) {
    if (value == nullptr) {
        throw std::runtime_error(std::string(label) + " 返回空矩阵");
    }
    std::array<double, 9> output{};
    std::copy_n(value, output.size(), output.begin());
    return output;
}

std::array<double, 9> multiply(const std::array<double, 9>& left,
                               const std::array<double, 9>& right) {
    std::array<double, 9> output{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            for (int inner = 0; inner < 3; ++inner) {
                output[static_cast<std::size_t>(row * 3 + column)] +=
                    left[static_cast<std::size_t>(row * 3 + inner)] *
                    right[static_cast<std::size_t>(inner * 3 + column)];
            }
        }
    }
    return output;
}

std::array<double, 9> multiplyStudioDAndE(
    const std::array<double, 9>& direction,
    const std::array<double, 9>& eis) {
    std::array<double, 9> output{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const auto index = [](int r, int c) {
                return static_cast<std::size_t>(r * 3 + c);
            };
            // 与 EisWrapper arm64 一致：先收窄每项，再用
            // inner=1 的普通乘法及 inner=0/2 的两次 FMA。
            const float middle =
                static_cast<float>(direction[index(row, 1)]) *
                static_cast<float>(eis[index(1, column)]);
            const float with_first = std::fma(
                static_cast<float>(direction[index(row, 0)]),
                static_cast<float>(eis[index(0, column)]),
                middle);
            output[index(row, column)] = static_cast<double>(std::fma(
                static_cast<float>(direction[index(row, 2)]),
                static_cast<float>(eis[index(2, column)]),
                with_first));
        }
    }
    return output;
}

std::array<double, 9> transpose(const std::array<double, 9>& value) {
    return {{value[0], value[3], value[6],
             value[1], value[4], value[7],
             value[2], value[5], value[8]}};
}

void printMatrix(const char* label, const std::array<double, 9>& value) {
    std::cout << label << '=';
    for (std::size_t index = 0; index < value.size(); ++index) {
        if (index != 0) std::cout << ',';
        std::cout << value[index];
    }
    std::cout << '\n';
}

std::array<double, 3> apply(const std::array<double, 9>& matrix,
                            int basis) {
    return {{matrix[static_cast<std::size_t>(basis)],
             matrix[static_cast<std::size_t>(3 + basis)],
             matrix[static_cast<std::size_t>(6 + basis)]}};
}

void printBasis(const std::array<double, 9>& matrix) {
    for (int basis = 0; basis < 3; ++basis) {
        const auto value = apply(matrix, basis);
        std::cout << "M*" << "XYZ"[basis] << '=' << value[0] << ','
                  << value[1] << ',' << value[2] << '\n';
    }
}

// Studio 先用 getPtsUsAtPosition(position) 取当前帧容器 PTS（微秒），
// 再查 [pts-4000,pts] 与 [pts+1,pts+4001]。MetaCollector 对两个时间
// 端点分别做最近帧映射，然后取帧索引半开区间 [first,last)，并展平
// 其中每帧的全部姿态。普通 29.97 fps 视频的 ±4 ms 窗口通常会
// 同时映射到当前帧，因此返回空向量是 Studio 的实际结果。
std::vector<long long> presentationTimesUs(
    const panostitchkit::DjiVideoMetadata& metadata) {
    if (!metadata.sensor_frame_rate ||
        !std::isfinite(*metadata.sensor_frame_rate) ||
        *metadata.sensor_frame_rate <= 0.0F) {
        throw std::runtime_error("缺少用于研究探针的有效帧率");
    }
    const double period_us =
        1000000.0 / static_cast<double>(*metadata.sensor_frame_rate);
    std::vector<long long> output;
    output.reserve(metadata.imu_frames.size());
    for (const auto& frame : metadata.imu_frames) {
        output.push_back(static_cast<long long>(std::llround(
            static_cast<double>(frame.metadata_sample) * period_us)));
    }
    return output;
}

std::size_t nearestPresentationIndex(
    const std::vector<long long>& times,
    long long value) {
    const auto next = std::lower_bound(times.begin(), times.end(), value);
    if (next == times.end()) return times.size() - 1U;
    const std::size_t next_index = static_cast<std::size_t>(next - times.begin());
    if (next_index == 0U) return 0U;
    const std::size_t previous_index = next_index - 1U;
    const auto previous_distance = std::llabs(value - times[previous_index]);
    const auto next_distance = std::llabs(times[next_index] - value);
    // MetaCollector 只在严格更近时替换；距离相等保留 lower_bound。
    return previous_distance < next_distance ? previous_index : next_index;
}

std::vector<Quaternion> physicalWindow(
    const panostitchkit::DjiVideoMetadata& metadata,
    const std::vector<long long>& times,
    long long begin,
    long long end) {
    if (times.empty() || begin > end) return {};
    begin = std::max(begin, times.front());
    end = std::min(end, times.back());
    const std::size_t first = nearestPresentationIndex(times, begin);
    const std::size_t last = nearestPresentationIndex(times, end);
    if (first >= last) return {};
    std::vector<Quaternion> output;
    for (std::size_t index = first; index < last; ++index) {
        const auto* attitude = metadata.imu_frames[index].preferredAttitude();
        if (attitude != nullptr && !attitude->imu_to_world.empty()) {
            const auto converted = convert(attitude->imu_to_world);
            output.insert(output.end(), converted.begin(), converted.end());
        }
    }
    return output;
}

}  // 命名空间

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "用法: research_oq101_eis_oracle "
                     "PanoPreview.full.bundle INPUT.OSV [帧数]\n";
        return EXIT_FAILURE;
    }

    try {
        const int requested_frames = argc == 4 ? std::stoi(argv[3]) : 5;
        if (requested_frames <= 0) {
            throw std::runtime_error("帧数必须为正数");
        }
        auto metadata_result = panostitchkit::readDjiVideoMetadata(argv[2]);
        if (!metadata_result) {
            throw std::runtime_error(metadata_result.status().message);
        }
        const auto& metadata = metadata_result.value();
        if (!metadata.calibration || !metadata.readout_time ||
            !metadata.imu_sampling_rate || !metadata.sensor_frame_rate ||
            !metadata.eis_itd_value || !metadata.lro_value ||
            !metadata.sensor_width || !metadata.sensor_height) {
            throw std::runtime_error("OQ101 EIS 初始化元数据不完整");
        }

        for (const char* framework : {
                 "/System/Library/Frameworks/GLKit.framework/Versions/A/GLKit",
                 "/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate",
                 "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation",
                 "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit",
             }) {
            (void)dlopen(framework, RTLD_NOW | RTLD_GLOBAL);
        }
        void* image = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (image == nullptr) {
            throw std::runtime_error(std::string("dlopen 失败: ") + dlerror());
        }
        const auto eis_init = loadFunction<EisInit>(image, kEisInitSymbol);
        const auto get_direction = loadFunction<EisGetMatrixForDirectionLock>(
            image, kDirectionLockSymbol);
        const auto get_eis = loadFunction<EisGetMatrixForEisAndHorizontal>(
            image, kEisAndHorizontalSymbol);
        const auto eis_release =
            loadFunction<EisRelease>(image, kEisReleaseSymbol);

        const auto& calibration = *metadata.calibration;
        void* handle = nullptr;
        // Osmo 360 普通视频的 Studio 内部产品标识是 10.1.0；ClipHeader 中的
        // “Osmo 360”不是该构造参数。普通资源/模式/hyperlapseRate 都为 0。
        // Pano grid 由 getInnateMeta(240) 写成 240x120；rolling grid 两项并未
        // 进入 EisInit ABI。LensType=0、CamLensType=8、ExtrinsicType=0。
        const int status = eis_init(
            &handle,
            "10.1.0",
            metadata.proto_file_name,
            0,
            0,
            *metadata.sensor_frame_rate,
            0,
            makeIntrinsic(calibration.slave),
            makeIntrinsic(calibration.master),
            makeExtrinsic(calibration.slave),
            makeExtrinsic(calibration.master),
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
            "/Applications/DJI Studio.app/Contents/Resources",
            8,
            0,
            0);
        if (status != 0 || handle == nullptr) {
            throw std::runtime_error("EisInit 失败，status=" +
                                     std::to_string(status));
        }

        const auto* bytes = static_cast<const std::uint8_t*>(handle);
        std::cout << std::fixed << std::setprecision(12)
                  << "init.product=10.1.0\n"
                  << "init.proto=" << metadata.proto_file_name << '\n'
                  << "init.resource="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x8b0)
                  << '\n'
                  << "init.mode="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x8b4)
                  << '\n'
                  << "init.osv_fps="
                  << *reinterpret_cast<const float*>(bytes + 0x8b8) << '\n'
                  << "init.readout=" << *metadata.readout_time << '\n'
                  << "init.imu_rate=" << *metadata.imu_sampling_rate << '\n'
                  << "init.sensor_fps=" << *metadata.sensor_frame_rate << '\n'
                  << "init.itd=" << *metadata.eis_itd_value << '\n'
                  << "init.lro=" << *metadata.lro_value << '\n'
                  << "init.sensor=" << *metadata.sensor_width << 'x'
                  << *metadata.sensor_height << '\n'
                  << "init.pano_grid=240x120\n"
                  << "init.calibration=3840x3840\n"
                  << "init.lens_type=0\n"
                  << "init.cam_lens_type=8\n"
                  << "init.extrinsic_type=0\n";

        const std::array<double, 9> coordinate{{
            0.0, 0.0, 1.0,
            0.0, -1.0, 0.0,
            1.0, 0.0, 0.0,
        }};
        const std::size_t frame_count = std::min<std::size_t>(
            static_cast<std::size_t>(requested_frames),
            metadata.imu_frames.size());
        const auto pts_us = presentationTimesUs(metadata);
        try {
            for (std::size_t index = 0; index < frame_count; ++index) {
                const std::size_t front_index = index == 0 ? 0 : index - 1;
                const std::size_t back_index = std::min(
                    index + 1, metadata.imu_frames.size() - 1);
                const FrameMetaOfIMU front =
                    makeFrameMeta(metadata.imu_frames[front_index]);
                const FrameMetaOfIMU current =
                    makeFrameMeta(metadata.imu_frames[index]);
                const FrameMetaOfIMU back =
                    makeFrameMeta(metadata.imu_frames[back_index]);
                const long long presentation_time = pts_us[index];
                auto first_front = physicalWindow(
                    metadata, pts_us, presentation_time - 4000LL,
                    presentation_time);
                auto first_back = physicalWindow(
                    metadata, pts_us, presentation_time + 1LL,
                    presentation_time + 4001LL);
                const auto& frame = metadata.imu_frames[index];
                if (frame.exposure_time.size() < 2) {
                    throw std::runtime_error("当前帧曝光数组不足两项");
                }
                const long exposure_0 = frame.exposure_time[0];
                const long exposure_1 = frame.exposure_time[1];
                const long timestamp = static_cast<long>(frame.frame_timestamp);

                // 两个私有函数可能复用句柄内的临时返回区，因此每次调用后立即
                // 拷贝 9 个 double，不能跨下一次调用保存裸指针。
                const auto direction = copyMatrix(get_direction(
                    handle, static_cast<int>(index), front, current, back,
                    exposure_0, exposure_1, timestamp,
                    first_front, first_back, 0, 0, 0, 0), "DirectionLock");
                const auto eis = copyMatrix(get_eis(
                    handle, static_cast<int>(index), front, current, back,
                    exposure_0, exposure_1, timestamp, 0), "EIS+Horizontal");
                const auto product = multiplyStudioDAndE(direction, eis);
                // Cylinder wrapper 先把下列 row-major 行值写入连续
                // 9 floats；Matrix_GLKMatrix3Tofloat3x3 再把每三项
                // 原样作为 Metal 一列，因而 shader M*d 看到其转置。
                const auto cylinder_wrapper_rows = multiply(
                    transpose(coordinate), multiply(product, coordinate));
                const auto metal_cylinder = transpose(cylinder_wrapper_rows);

                std::cout << "\nframe=" << index
                          << " sequence=" << frame.frame_sequence
                          << " pts_us=" << presentation_time
                          << " timestamp=" << frame.frame_timestamp
                          << " exposure=" << exposure_0 << '/' << exposure_1
                          << " frame_meta_counts="
                          << current.previous_attitudes.size() << ','
                          << current.current_attitudes.size() << ','
                          << current.next_attitudes.size()
                          << " vsync=" << current.vsync_position
                          << " anchor_counts=" << first_front.size() << ','
                          << first_back.size() << '\n';
                printMatrix("D", direction);
                printMatrix("E", eis);
                printMatrix("D_times_E", product);
                printMatrix("Cylinder_wrapper_row_values",
                            cylinder_wrapper_rows);
                printMatrix("Metal_transpose_C_transpose_D_times_E_C",
                            metal_cylinder);
                printBasis(metal_cylinder);
            }
        } catch (...) {
            eis_release(handle);
            dlclose(image);
            throw;
        }
        eis_release(handle);
        dlclose(image);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
