// DJI Studio 内嵌 EIS ABI 的研究入口。
//
// 该程序不进入正式构建，只用于在 Rosetta 下加载 PanoPreview 的 x86_64
// 切片并调用数值 oracle；PanoStitchKit 正式库不会链接或加载产品代码。

#include <dlfcn.h>
#include <objc/runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Quaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

// 字段顺序来自 EisWrapper._innateMeta 的 Objective-C type encoding。
struct Intrinsic {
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
    std::uint32_t vector_alignment_padding = 0;
    std::vector<float> temperature_compensation_k1;
};

// 字段顺序来自 EisWrapper._innateMeta 的 Objective-C type encoding。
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

// DUALFISHEYEVIDEOEIS::FrameMetaOfIMU 的 ABI 布局。
//
// 字段语义和偏移由 DJI Studio 的
// VideoMetadataInformationExtractor::getFrameMetaOfIMU 与
// MetaCollector::_parseDataRaw 两段转换代码交叉确认：protobuf 的
// DeviceMultiAttitude.current_frame/prev_frame/next_frame 依次落入三组
// timestamp + vector<Quaternion> + offset，末尾保存 IMU vsync 位置。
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
              "当前帧姿态偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, current_offset) == 0x20,
              "当前帧 offset 偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, previous_timestamp) == 0x28,
              "前一帧时间戳偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, previous_attitudes) == 0x30,
              "前一帧姿态偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, previous_offset) == 0x48,
              "前一帧 offset 偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, next_timestamp) == 0x50,
              "后一帧时间戳偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, next_attitudes) == 0x58,
              "后一帧姿态偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, next_offset) == 0x70,
              "后一帧 offset 偏移不匹配");
static_assert(offsetof(FrameMetaOfIMU, vsync_position) == 0x78,
              "vsyncPos 偏移不匹配");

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
constexpr const char* kEisHorizontalSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS31EisGetMatrixForEisAndHorizontalEPviRKNS_"
    "14FrameMetaOfIMUES3_S3_llli";
constexpr const char* kEisReleaseSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS10EisReleaseEPv";
constexpr const char* kFilteredAnchorSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS30getQuaternionForFilteredAnchorEiiRKNSt3__1"
    "6vectorINS_10QuaternionENS0_9allocatorIS2_EEEERKS2_S7_i";
constexpr const char* kControlPointSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS15getControlPointENS_10QuaternionES0_S0_";
constexpr const char* kQuaternionFtrSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS13quaternionFTRENSt3__16vectorINS_10Quaternion"
    "ENS0_9allocatorIS2_EEEES5_S2_f";
constexpr const char* kIdentityQuaternionSymbol =
    "_ZN19DUALFISHEYEVIDEOEIS18identityQuaternionERNSt3__16vectorINS_10"
    "QuaternionENS0_9allocatorIS2_EEEERS2_S6_S7_";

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
    void*,
    int,
    const FrameMetaOfIMU&,
    const FrameMetaOfIMU&,
    const FrameMetaOfIMU&,
    long,
    long,
    long,
    std::vector<Quaternion>&,
    std::vector<Quaternion>&,
    int,
    int,
    int,
    int);

using EisGetMatrixForEisAndHorizontal = double* (*)(
    void*,
    int,
    const FrameMetaOfIMU&,
    const FrameMetaOfIMU&,
    const FrameMetaOfIMU&,
    long,
    long,
    long,
    int);
using EisGetMatrixForEisAndHorizontal = double* (*)(
    void*,
    int,
    const FrameMetaOfIMU&,
    const FrameMetaOfIMU&,
    const FrameMetaOfIMU&,
    long,
    long,
    long,
    int);

using EisRelease = int (*)(void*);
using GetQuaternionForFilteredAnchor = Quaternion (*)(
    int,
    int,
    const std::vector<Quaternion>&,
    const Quaternion&,
    const std::vector<Quaternion>&,
    int);
using GetControlPoint = Quaternion (*)(Quaternion, Quaternion, Quaternion);
using QuaternionFtr = Quaternion (*)(std::vector<Quaternion>,
                                     std::vector<Quaternion>,
                                     Quaternion,
                                     float);
using IdentityQuaternion = void (*)(std::vector<Quaternion>&,
                                    Quaternion&,
                                    std::vector<Quaternion>&,
                                    Quaternion&);

template <typename Function>
Function loadFunction(void* image, const char* symbol) {
    dlerror();
    void* address = dlsym(image, symbol);
    if (const char* error = dlerror()) {
        throw std::runtime_error(std::string("dlsym(") + symbol +
                                 ") 失败: " + error);
    }
    return reinterpret_cast<Function>(address);
}

void printClass(const char* name) {
    Class object_class = objc_getClass(name);
    if (object_class == Nil) {
        std::cout << "未找到类 " << name << '\n';
        return;
    }

    std::cout << "\n== " << name << " ==\n";
    unsigned int count = 0;
    Ivar* ivars = class_copyIvarList(object_class, &count);
    std::cout << "ivars(" << count << "), instanceSize="
              << class_getInstanceSize(object_class) << ":\n";
    for (unsigned int index = 0; index < count; ++index) {
        std::cout << "  +0x" << std::hex << ivar_getOffset(ivars[index])
                  << std::dec << ' ' << ivar_getName(ivars[index]) << " : "
                  << ivar_getTypeEncoding(ivars[index]) << '\n';
    }
    std::free(ivars);

    Method* methods = class_copyMethodList(object_class, &count);
    std::cout << "methods(" << count << "):\n";
    for (unsigned int index = 0; index < count; ++index) {
        std::cout << "  -" << sel_getName(method_getName(methods[index]))
                  << " : " << method_getTypeEncoding(methods[index]) << '\n';
    }
    std::free(methods);
}

Quaternion axisAngle(double x, double y, double z, double angle) {
    const double half = angle * 0.5;
    const double sine = std::sin(half);
    return {x * sine, y * sine, z * sine, std::cos(half)};
}

Quaternion multiply(const Quaternion& first, const Quaternion& second) {
    const Quaternion value{
        first.w * second.x + first.x * second.w +
            first.y * second.z - first.z * second.y,
        first.w * second.y - first.x * second.z +
            first.y * second.w + first.z * second.x,
        first.w * second.z + first.x * second.y -
            first.y * second.x + first.z * second.w,
        first.w * second.w - first.x * second.x -
            first.y * second.y - first.z * second.z,
    };
    const double length = std::sqrt(
        value.x * value.x + value.y * value.y + value.z * value.z +
        value.w * value.w);
    return {value.x / length, value.y / length,
            value.z / length, value.w / length};
}

FrameMetaOfIMU makeFrame(int frame_index, const Quaternion& attitude) {
    FrameMetaOfIMU frame;
    const auto timestamp = static_cast<std::uint64_t>(frame_index);
    frame.current_timestamp = timestamp;
    frame.previous_timestamp = timestamp;
    frame.next_timestamp = timestamp;
    frame.vsync_position = 0;

    constexpr std::size_t kSamples = 128;
    std::vector<Quaternion> samples(kSamples, attitude);
    frame.current_attitudes = samples;
    frame.previous_attitudes = samples;
    frame.next_attitudes = std::move(samples);
    return frame;
}

FrameMetaOfIMU makeFrameGroups(
    int frame_index,
    const Quaternion& current,
    const Quaternion& previous,
    const Quaternion& next) {
    FrameMetaOfIMU frame;
    const auto timestamp = static_cast<std::uint64_t>(
        1000000LL + static_cast<long long>(frame_index) * 33333LL);
    frame.current_timestamp = timestamp;
    frame.previous_timestamp = timestamp - 33333U;
    frame.next_timestamp = timestamp + 33333U;
    frame.vsync_position = 0;

    constexpr std::size_t kSamples = 128;
    frame.current_attitudes.assign(kSamples, current);
    frame.previous_attitudes.assign(kSamples, previous);
    frame.next_attitudes.assign(kSamples, next);
    return frame;
}

std::vector<Quaternion> makeZRamp(double first_angle,
                                  double last_angle,
                                  std::size_t count = 128) {
    std::vector<Quaternion> values;
    values.reserve(count);
    if (count == 0) {
        return values;
    }
    for (std::size_t index = 0; index < count; ++index) {
        const double interpolation = count == 1
            ? 0.0
            : static_cast<double>(index) /
                  static_cast<double>(count - 1);
        values.push_back(axisAngle(
            0.0, 0.0, 1.0,
            first_angle + (last_angle - first_angle) * interpolation));
    }
    return values;
}

Intrinsic makeIntrinsic() {
    Intrinsic intrinsic;
    intrinsic.fx = 1000.0;
    intrinsic.fy = 1000.0;
    intrinsic.cx = 960.0;
    intrinsic.cy = 960.0;
    intrinsic.k.assign(10, 0.0);
    intrinsic.p.assign(2, 0.0);
    return intrinsic;
}

Extrinsic makeExtrinsic() {
    Extrinsic extrinsic;
    extrinsic.rotation = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    return extrinsic;
}

void printMatrix(int frame_index,
                 const double* matrix,
                 std::size_t front_anchor_count,
                 std::size_t back_anchor_count) {
    if (matrix == nullptr) {
        throw std::runtime_error("DirectionLock 返回了空矩阵指针");
    }
    std::cout << "frame=" << frame_index
              << " anchors=" << front_anchor_count << ','
              << back_anchor_count << " matrix=";
    std::cout << std::fixed << std::setprecision(12);
    for (int index = 0; index < 9; ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << matrix[index];
    }
    std::cout << '\n';
}

void printNamedMatrix(const char* name,
                      int frame_index,
                      const double* matrix) {
    if (matrix == nullptr) {
        throw std::runtime_error(std::string(name) + " 返回空矩阵指针");
    }
    std::cout << name << " frame=" << frame_index << " rowMajor=";
    std::cout << std::fixed << std::setprecision(12);
    for (int index = 0; index < 9; ++index) {
        if (index != 0) std::cout << ',';
        std::cout << matrix[index];
    }
    std::cout << '\n';
}

void printQuaternion(const char* label, const Quaternion& value) {
    std::cout << label << '=' << std::fixed << std::setprecision(12)
              << value.x << ',' << value.y << ',' << value.z << ','
              << value.w << '\n';
}

void printDirectionLockState(const void* handle, int video_mode) {
    const auto* bytes = static_cast<const std::uint8_t*>(handle);
    if (video_mode == 0) {
        std::cout << "  panState indices="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x998)
                  << ','
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x99c)
                  << ','
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x9a0)
                  << ','
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x9a4)
                  << " axis="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0xda0)
                  << " axisValues="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0xda8)
                  << ','
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0xdac)
                  << " threshold="
                  << *reinterpret_cast<const float*>(bytes + 0xd9c)
                  << " anchors=";
        for (std::size_t offset : {std::size_t{0xaa8}, std::size_t{0xac8},
                                   std::size_t{0xae8}, std::size_t{0xb08}}) {
            if (offset != 0xaa8) {
                std::cout << ';';
            }
            const auto& quaternion =
                *reinterpret_cast<const Quaternion*>(bytes + offset);
            std::cout << quaternion.x << ',' << quaternion.y << ','
                      << quaternion.z << ',' << quaternion.w;
        }
        std::cout << '\n';
    } else if (video_mode == 3) {
        const auto& quaternion =
            *reinterpret_cast<const Quaternion*>(bytes + 0x728);
        std::cout << "  hyperState initialized="
                  << static_cast<int>(*(bytes + 0x748))
                  << " lastFrame="
                  << *reinterpret_cast<const std::int64_t*>(bytes + 0x750)
                  << " anchor=" << quaternion.x << ',' << quaternion.y
                  << ',' << quaternion.z << ',' << quaternion.w << '\n';
    }
}

void runHelperOracles(void* image) {
    const auto filtered = loadFunction<GetQuaternionForFilteredAnchor>(
        image, kFilteredAnchorSymbol);
    const auto control =
        loadFunction<GetControlPoint>(image, kControlPointSymbol);
    const auto ftr = loadFunction<QuaternionFtr>(image, kQuaternionFtrSymbol);
    const auto identity = loadFunction<IdentityQuaternion>(
        image, kIdentityQuaternionSymbol);

    Quaternion current = axisAngle(0.0, 0.0, 1.0, 0.10);
    std::vector<Quaternion> front = makeZRamp(-0.60, 0.00, 8);
    std::vector<Quaternion> back = makeZRamp(0.20, 0.70, 6);
    Quaternion stored = axisAngle(0.0, 0.0, 1.0, -0.20);
    identity(front, current, back, stored);
    std::cout << "\n== helper identityQuaternion ==\n";
    printQuaternion("current", current);
    printQuaternion("stored", stored);
    for (int radius : {0, 1, 2, 4, 20}) {
        for (int target : {-10, -8, -7, -1, 0, 1, 5, 6, 10}) {
            const Quaternion value = filtered(
                target, 0, front, current, back, radius);
            std::cout << "filtered target=" << target
                      << " radius=" << radius << ' ';
            printQuaternion("q", value);
        }
    }

    std::cout << "\n== helper getControlPoint ==\n";
    printQuaternion("control", control(
        axisAngle(0.0, 0.0, 1.0, -0.30), current,
        axisAngle(0.0, 0.0, 1.0, 0.55)));
    const Quaternion mixed0 = multiply(
        axisAngle(0.0, 0.0, 1.0, -0.30),
        axisAngle(1.0, 0.0, 0.0, 0.20));
    const Quaternion mixed1 = multiply(
        axisAngle(0.0, 0.0, 1.0, 0.10),
        axisAngle(0.0, 1.0, 0.0, -0.25));
    const Quaternion mixed2 = multiply(
        axisAngle(0.0, 0.0, 1.0, 0.55),
        axisAngle(1.0, 0.0, 0.0, -0.35));
    printQuaternion("controlMixed", control(mixed0, mixed1, mixed2));

    std::cout << "\n== helper quaternionFTR ==\n";
    for (std::size_t front_count : {std::size_t{0}, std::size_t{1},
                                    std::size_t{2}, std::size_t{3},
                                    std::size_t{4}, std::size_t{5},
                                    std::size_t{8}, std::size_t{128}}) {
        for (std::size_t back_count : {std::size_t{0}, std::size_t{1},
                                       std::size_t{2}, std::size_t{3},
                                       std::size_t{4}, std::size_t{5},
                                       std::size_t{8}}) {
            const Quaternion value = ftr(
                makeZRamp(-0.60, 0.00, front_count),
                makeZRamp(0.20, 0.70, back_count), current, 0.25F);
            std::cout << "ftr counts=" << front_count << ',' << back_count
                      << ' ';
            printQuaternion("q", value);
        }
    }
}

void runDirectionLockOracle(void* image,
                            int video_mode,
                            const char* label,
                            const Quaternion& anchor,
                            bool mutate_anchor = false) {
    const auto eis_init = loadFunction<EisInit>(image, kEisInitSymbol);
    const auto get_direction_lock =
        loadFunction<EisGetMatrixForDirectionLock>(
            image, kDirectionLockSymbol);
    const auto get_eis_and_horizontal =
        loadFunction<EisGetMatrixForEisAndHorizontal>(
            image, kEisAndHorizontalSymbol);
    const auto get_eis_horizontal =
        loadFunction<EisGetMatrixForEisAndHorizontal>(
            image, kEisHorizontalSymbol);
    const auto eis_release =
        loadFunction<EisRelease>(image, kEisReleaseSymbol);

    void* handle = nullptr;
    const int status = eis_init(
        &handle,
        "oracle",
        "0.0.0",
        0,
        video_mode,
        30.0F,
        0,
        makeIntrinsic(),
        makeIntrinsic(),
        makeExtrinsic(),
        makeExtrinsic(),
        0L,
        1000,
        30.0,
        0,
        4702,
        1920,
        1920,
        16,
        16,
        240,
        240,
        0,
        "",
        8,
        0,
        0);
    if (status != 0 || handle == nullptr) {
        throw std::runtime_error("EisInit 失败，status=" +
                                 std::to_string(status));
    }

    const Quaternion identity{};
    std::vector<Quaternion> first_front(128, anchor);
    std::vector<Quaternion> first_back(128, anchor);
    const std::vector<Quaternion> poses{
        identity,
        axisAngle(0.0, 0.0, 1.0, 0.30),
        axisAngle(1.0, 0.0, 0.0, 0.25),
        axisAngle(0.0, 1.0, 0.0, -0.20),
        multiply(axisAngle(0.0, 0.0, 1.0, 0.40),
                 multiply(axisAngle(0.0, 1.0, 0.0, 0.25),
                          axisAngle(1.0, 0.0, 0.0, -0.20))),
        axisAngle(0.0, 0.0, 1.0, -0.50),
        axisAngle(1.0, 0.0, 0.0, -0.35),
        identity,
    };
    std::cout << "\n== DirectionLock VideoMode=" << video_mode
              << " anchor=" << label << " ==\n";
    try {
        for (int frame_index = 0;
             frame_index < static_cast<int>(poses.size()); ++frame_index) {
            const int front_index = frame_index == 0 ? 0 : frame_index - 1;
            const int back_index =
                frame_index + 1 < static_cast<int>(poses.size())
                    ? frame_index + 1
                    : frame_index;
            const FrameMetaOfIMU front =
                makeFrame(frame_index - 1, poses[front_index]);
            const FrameMetaOfIMU current =
                makeFrame(frame_index, poses[frame_index]);
            const FrameMetaOfIMU back =
                makeFrame(frame_index + 1, poses[back_index]);
            double* matrix = get_direction_lock(
                handle,
                frame_index,
                front,
                current,
                back,
                1L,
                120L,
                static_cast<long>(frame_index) * 33333L,
                first_front,
                first_back,
                0,
                0,
                0,
                0);
            printMatrix(frame_index, matrix,
                        first_front.size(), first_back.size());
            // DirectionLock 与 rolling mesh 是分路的；正式全景渲染还会独立
            // 读取这张 EIS+Horizontal 矩阵，不能把前者塞回切片旋转表。
            double* eis_matrix = get_eis_and_horizontal(
                handle,
                frame_index,
                front,
                current,
                back,
                1L,
                120L,
                static_cast<long>(frame_index) * 33333L,
                0);
            printMatrix(frame_index, eis_matrix, 0U, 0U);
            const double* eis_horizontal = get_eis_horizontal(
                handle,
                frame_index,
                front,
                current,
                back,
                1L,
                120L,
                static_cast<long>(frame_index) * 33333L,
                0);
            printNamedMatrix("E", frame_index, eis_horizontal);
            if (frame_index == 0 && mutate_anchor) {
                const Quaternion replacement =
                    axisAngle(0.0, 0.0, 1.0, -0.45);
                first_front.assign(first_front.size(), replacement);
                first_back.assign(first_back.size(), replacement);
            }
        }
    } catch (...) {
        eis_release(handle);
        throw;
    }
    eis_release(handle);
}

void* initializeDirectionLockOracle(EisInit eis_init, int video_mode) {
    void* handle = nullptr;
    const int status = eis_init(
        &handle,
        "oracle",
        "0.0.0",
        0,
        video_mode,
        30.0F,
        0,
        makeIntrinsic(),
        makeIntrinsic(),
        makeExtrinsic(),
        makeExtrinsic(),
        0L,
        1000,
        30.0,
        0,
        4702,
        1920,
        1920,
        16,
        16,
        240,
        240,
        0,
        "",
        8,
        0,
        0);
    if (status != 0 || handle == nullptr) {
        throw std::runtime_error("EisInit 失败，status=" +
                                 std::to_string(status));
    }
    static bool printed_mode[4]{};
    if (video_mode >= 0 && video_mode < 4 &&
        !printed_mode[video_mode]) {
        const auto* bytes = static_cast<const std::uint8_t*>(handle);
        std::cout << "句柄配置 resource="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x8b0)
                  << " mode="
                  << *reinterpret_cast<const std::int32_t*>(bytes + 0x8b4)
                  << " osvFps="
                  << *reinterpret_cast<const float*>(bytes + 0x8b8)
                  << '\n';
        printed_mode[video_mode] = true;
    }
    return handle;
}

struct DirectionLockCall {
    int frame_index = 0;
    FrameMetaOfIMU front;
    FrameMetaOfIMU current;
    FrameMetaOfIMU back;
    long exposure_time_0 = 1L;
    long exposure_time_1 = 120L;
    long frame_timestamp = 0L;
    int camera_direction = 0;
    bool print_result = true;
};

// 每个标签使用独立 EIS 句柄；同一标签内连续调用，用于区分输入响应与
// 跨帧持久状态。首帧物理姿态向量保持为同一对象，保留产品的原地符号修正。
void runDifferentialCase(void* image,
                         int video_mode,
                         const char* label,
                         const std::vector<DirectionLockCall>& calls,
                         std::vector<Quaternion> first_front,
                         std::vector<Quaternion> first_back) {
    const auto eis_init = loadFunction<EisInit>(image, kEisInitSymbol);
    const auto get_direction_lock =
        loadFunction<EisGetMatrixForDirectionLock>(
            image, kDirectionLockSymbol);
    const auto eis_release =
        loadFunction<EisRelease>(image, kEisReleaseSymbol);
    void* handle = initializeDirectionLockOracle(eis_init, video_mode);

    std::cout << "\n== diff mode=" << video_mode
              << " case=" << label << " ==\n";
    try {
        for (const DirectionLockCall& call : calls) {
            double* matrix = get_direction_lock(
                handle,
                call.frame_index,
                call.front,
                call.current,
                call.back,
                call.exposure_time_0,
                call.exposure_time_1,
                call.frame_timestamp,
                first_front,
                first_back,
                call.camera_direction,
                0,
                0,
                0);
            if (call.print_result) {
                printMatrix(call.frame_index, matrix,
                            first_front.size(), first_back.size());
                printDirectionLockState(handle, video_mode);
            }
        }
    } catch (...) {
        eis_release(handle);
        throw;
    }
    eis_release(handle);
}

DirectionLockCall makeDifferentialCall(
    int frame_index,
    const Quaternion& current,
    const Quaternion& previous,
    const Quaternion& next,
    int camera_direction = 0) {
    DirectionLockCall call;
    call.frame_index = frame_index;
    call.front = makeFrame(frame_index - 1, previous);
    call.current = makeFrameGroups(
        frame_index, current, previous, next);
    call.back = makeFrame(frame_index + 1, next);
    call.frame_timestamp =
        1000000L + static_cast<long>(frame_index) * 33333L;
    call.camera_direction = camera_direction;
    return call;
}

std::vector<DirectionLockCall> makeIdentitySequence(int frame_count) {
    std::vector<DirectionLockCall> calls;
    calls.reserve(static_cast<std::size_t>(frame_count));
    const Quaternion identity{};
    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        DirectionLockCall call = makeDifferentialCall(
            frame_index, identity, identity, identity);
        call.print_result = frame_index < 12 || frame_index % 15 == 0 ||
                            frame_index + 5 >= frame_count;
        calls.push_back(std::move(call));
    }
    return calls;
}

std::vector<Quaternion> makeMixedRamp(std::size_t count = 128) {
    std::vector<Quaternion> values;
    values.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double t = count == 1
            ? 0.0
            : static_cast<double>(index) /
                  static_cast<double>(count - 1);
        const Quaternion yaw = axisAngle(
            0.0, 0.0, 1.0, -0.75 + 1.50 * t);
        const Quaternion pitch = axisAngle(
            0.0, 1.0, 0.0, 0.35 * std::sin(t * 6.283185307179586));
        const Quaternion roll = axisAngle(
            1.0, 0.0, 0.0, -0.25 + 0.50 * t);
        values.push_back(multiply(yaw, multiply(pitch, roll)));
    }
    return values;
}

void runDifferentialOracles(void* image, int video_mode) {
    const Quaternion identity{};
    const Quaternion z_positive = axisAngle(0.0, 0.0, 1.0, 0.30);
    const Quaternion z_negative = axisAngle(0.0, 0.0, 1.0, -0.45);
    const std::vector<DirectionLockCall> one_identity{
        makeDifferentialCall(0, identity, identity, identity)};
    const std::vector<DirectionLockCall> long_identity =
        makeIdentitySequence(160);

    runDifferentialCase(
        image, video_mode, "anchor-ramp-same", one_identity,
        makeZRamp(-0.60, 0.60), makeZRamp(-0.60, 0.60));
    runDifferentialCase(
        image, video_mode, "anchor-ramp-sequence", long_identity,
        makeZRamp(-0.60, 0.00), makeZRamp(0.00, 0.60));
    runDifferentialCase(
        image, video_mode, "anchor-mixed-sequence", long_identity,
        makeMixedRamp(), makeMixedRamp());
    runDifferentialCase(
        image, video_mode, "anchor-ramp-split", one_identity,
        makeZRamp(-0.60, 0.00), makeZRamp(0.00, 0.60));
    runDifferentialCase(
        image, video_mode, "anchor-constant-different", one_identity,
        std::vector<Quaternion>(128, z_positive),
        std::vector<Quaternion>(128, z_negative));

    runDifferentialCase(
        image, video_mode, "groups-current-only",
        {makeDifferentialCall(0, z_positive, identity, identity)}, {}, {});
    runDifferentialCase(
        image, video_mode, "groups-previous-only",
        {makeDifferentialCall(0, identity, z_positive, identity)}, {}, {});
    runDifferentialCase(
        image, video_mode, "groups-next-only",
        {makeDifferentialCall(0, identity, identity, z_positive)}, {}, {});

    std::vector<DirectionLockCall> empty_anchor_sequence;
    const std::vector<Quaternion> poses{
        identity,
        z_positive,
        axisAngle(0.0, 0.0, 1.0, 0.60),
        z_negative,
        identity,
    };
    for (int index = 0; index < static_cast<int>(poses.size()); ++index) {
        const Quaternion& previous = poses[
            index == 0 ? 0 : static_cast<std::size_t>(index - 1)];
        const Quaternion& next = poses[
            index + 1 < static_cast<int>(poses.size())
                ? static_cast<std::size_t>(index + 1)
                : static_cast<std::size_t>(index)];
        empty_anchor_sequence.push_back(makeDifferentialCall(
            index, poses[static_cast<std::size_t>(index)], previous, next));
    }
    runDifferentialCase(
        image, video_mode, "empty-anchor-sequence",
        empty_anchor_sequence, {}, {});

    // 三组姿态全部相等时，时序采样结果严格等于给定姿态，可用于把
    // DirectionLock 动态窗口与采样位置两个变量解耦。
    std::vector<DirectionLockCall> exact_sample_sequence;
    for (int index = 0; index < static_cast<int>(poses.size()); ++index) {
        const Quaternion& pose = poses[static_cast<std::size_t>(index)];
        exact_sample_sequence.push_back(makeDifferentialCall(
            index, pose, pose, pose));
    }
    runDifferentialCase(
        image, video_mode, "exact-sampled-pose-sequence",
        exact_sample_sequence,
        std::vector<Quaternion>(128, z_positive),
        std::vector<Quaternion>(128, z_negative));

    for (int direction = 0; direction <= 5; ++direction) {
        const std::string label = "camera-direction-" +
                                  std::to_string(direction);
        runDifferentialCase(
            image, video_mode, label.c_str(),
            {makeDifferentialCall(
                0, identity, identity, identity, direction)},
            std::vector<Quaternion>(128, z_positive),
            std::vector<Quaternion>(128, z_positive));
    }

    // 空锚点下可直接观察水平化约定；覆盖普通姿态和俯仰奇点附近，
    // 用来对抗性检查“直接取标准 ZYX yaw”是否存在隐藏分支。
    const std::vector<Quaternion> horizontal_cases{
        multiply(axisAngle(0.0, 0.0, 1.0, 0.40),
                 multiply(axisAngle(0.0, 1.0, 0.0, 0.25),
                          axisAngle(1.0, 0.0, 0.0, -0.20))),
        multiply(axisAngle(0.0, 0.0, 1.0, -1.20),
                 multiply(axisAngle(0.0, 1.0, 0.0, 1.20),
                          axisAngle(1.0, 0.0, 0.0, 0.80))),
        multiply(axisAngle(0.0, 0.0, 1.0, 0.70),
                 multiply(axisAngle(0.0, 1.0, 0.0, 1.55),
                          axisAngle(1.0, 0.0, 0.0, -0.90))),
        multiply(axisAngle(0.0, 0.0, 1.0, 0.70),
                 multiply(axisAngle(0.0, 1.0, 0.0, 1.5707963267948966),
                          axisAngle(1.0, 0.0, 0.0, -0.90))),
        multiply(axisAngle(0.0, 0.0, 1.0, -2.20),
                 multiply(axisAngle(0.0, 1.0, 0.0, -1.55),
                          axisAngle(1.0, 0.0, 0.0, 1.10))),
    };
    for (std::size_t index = 0; index < horizontal_cases.size(); ++index) {
        const Quaternion& pose = horizontal_cases[index];
        const double heading = std::atan2(
            2.0 * (pose.w * pose.z + pose.x * pose.y),
            1.0 - 2.0 * (pose.y * pose.y + pose.z * pose.z));
        const std::string label = "horizontal-" + std::to_string(index) +
            "-zyx-" + std::to_string(heading);
        runDifferentialCase(
            image, video_mode, label.c_str(),
            {makeDifferentialCall(0, pose, pose, pose)}, {}, {});
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "用法: research_eis_runtime <研究用 Mach-O> "
                     "[--inspect|--differential|--helpers]\n";
        return EXIT_FAILURE;
    }

    try {
        std::cout << "开始加载 EIS oracle\n";
#if defined(__APPLE__)
        // 依赖名被研究 bundle 弱化时，先把系统实现发布到全局符号空间。
        // 正常保留 LC_LOAD_DYLIB 的 bundle 重复加载这些框架也是安全的。
        const char* frameworks[] = {
            "/System/Library/Frameworks/GLKit.framework/Versions/A/GLKit",
            "/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate",
            "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation",
            "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit",
        };
        for (const char* framework : frameworks) {
            (void)dlopen(framework, RTLD_NOW | RTLD_GLOBAL);
        }
#endif
        void* image = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (image == nullptr) {
            throw std::runtime_error(std::string("dlopen 失败: ") +
                                     dlerror());
        }
        std::cout << "EIS oracle 已加载\n";

        if (argc == 3 && std::string(argv[2]) == "--inspect") {
            printClass("EisWrapper");
        } else if (argc == 3 && std::string(argv[2]) == "--helpers") {
            runHelperOracles(image);
        } else if (argc == 3 &&
                   std::string(argv[2]) == "--differential") {
            runDifferentialOracles(image, 0);
            runDifferentialOracles(image, 3);
        } else {
            const Quaternion identity{};
            const Quaternion anchor_x = axisAngle(1.0, 0.0, 0.0, 0.30);
            const Quaternion anchor_y = axisAngle(0.0, 1.0, 0.0, 0.30);
            const Quaternion anchor_z = axisAngle(0.0, 0.0, 1.0, 0.30);
            const Quaternion anchor_mixed =
                multiply(axisAngle(0.0, 0.0, 1.0, 0.40),
                         multiply(axisAngle(0.0, 1.0, 0.0, 0.25),
                                  axisAngle(1.0, 0.0, 0.0, -0.20)));
            runDirectionLockOracle(image, 0, "identity", identity);
            runDirectionLockOracle(image, 0, "x+0.30", anchor_x);
            runDirectionLockOracle(image, 0, "y+0.30", anchor_y);
            runDirectionLockOracle(image, 0, "z+0.30", anchor_z);
            runDirectionLockOracle(image, 0, "mixed", anchor_mixed);
            runDirectionLockOracle(image, 0, "z mutate", anchor_z, true);
            runDirectionLockOracle(image, 3, "identity", identity);
            runDirectionLockOracle(image, 3, "x+0.30", anchor_x);
            runDirectionLockOracle(image, 3, "y+0.30", anchor_y);
            runDirectionLockOracle(image, 3, "z+0.30", anchor_z);
            runDirectionLockOracle(image, 3, "mixed", anchor_mixed);
            runDirectionLockOracle(image, 3, "z mutate", anchor_z, true);
        }
        dlclose(image);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
