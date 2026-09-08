#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "panostitchkit/math.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct DjiVideoMetadata;
struct PanoramaCalibration;
struct VideoImuFrame;

// DJI EIS 使用的 4×4 单精度列主序矩阵：values[row + 4 * column]。
// getSliceRotations 把 3×3 旋转写入左上角，其余部分补为仿射单位矩阵。
struct DjiEisMatrix4 {
    std::array<float, 16> values{};

    float operator()(int row, int column) const noexcept {
        return values[static_cast<std::size_t>(row + 4 * column)];
    }
};

// Studio 1.2.11 getSliceRotations 的两个外参参数。下方链序使用标准
// Hamilton 记法；原版 quaternionMul 的参数顺序与 Hamilton 相反。
struct DjiEisSliceRotationOptions {
    std::size_t reference_index = 0;
    Quaternion post_rotation_0{};
    Quaternion post_rotation_1{};
};

// 双相机滚动快门路径的独立旋转结果。master 和 slave 可以使用不同的
// 姿态样本、参考样本和后置旋转，避免把两颗传感器错误地绑定到同一行姿态。
struct DjiEisDualCameraSliceRotations {
    std::vector<DjiEisMatrix4> master;
    std::vector<DjiEisMatrix4> slave;
};

// EisGetMatrixForDirectionLock 在 DJI Studio 1.1.45 中使用的是 VideoMode，
// 不是 VideoResource。EisBase 的分发字段位于 +0x8b4；0 进入全景 SQUAD
// 锚点窗口，3 进入延时摄影 FTR/时序低通。VideoResource 位于 +0x8b0，
// 只参与姿态组选择，不能拿来选择这两个状态机。
enum class DjiDirectionLockVideoMode : int {
    panoramic = 0,
    hyperlapse = 3,
};

// 兼容早期头文件中的类型名。名称虽保留，枚举值的真实 ABI 语义是
// VideoMode；新代码应使用 DjiDirectionLockVideoMode。
using DjiDirectionLockResource = DjiDirectionLockVideoMode;

// DirectionLock 一次逐帧更新所需的 EIS 输入。panoramic 读取
// current_attitudes.front()，与产品一致，不使用 sampled_attitude；
// hyperlapse 使用经过前一/当前/后一姿态组与曝光时序采样后的
// sampled_attitude。updateDjiDirectionLockFromVideoMetadata 可完成该采样。
struct DjiDirectionLockFrame {
    std::int32_t frame_index = 0;
    std::vector<Quaternion> current_attitudes;
    Quaternion sampled_attitude{};

    // product_name=="53.0.0" 使用相反的第二水平参考轴；全景模式的
    // 首帧还会强制选中该轴。元数据便捷入口会自动设置此标志。
    bool product_53_0_0 = false;
};

// DirectionLock 的完整持久状态。initialized 对应 EisBase 内部 +0xda4
// 的首次调用标志；Objective-C EisWrapper.firstDirectionLockFlag 只是未被
// 此数值路径读取的属性，不能驱动状态机。
//
// panoramic_knot_*、continuity_anchor、hyperlapse_filtered_anchor 和
// last_frame_index 是产品的跨帧状态镜像。调用方只需设置 video_mode 与
// output_frame_rate，不应直接修改其余内部镜像字段。两项配置应在首帧前
// 固定；如需切换，先 reset，再写入新配置，以匹配产品对象的生命周期。
struct DjiDirectionLockState {
    union {
        DjiDirectionLockVideoMode video_mode =
            DjiDirectionLockVideoMode::panoramic;
        // 旧字段名与 video_mode 共享存储，仅用于源码兼容。
        DjiDirectionLockResource resource;
    };
    float output_frame_rate = 30.0F;
    bool initialized = false;
    double heading_radians = 0.0;
    Quaternion anchor{};
    std::size_t update_count = 0;

    std::array<std::int32_t, 4> panoramic_knot_frames{};
    std::array<Quaternion, 4> panoramic_knots{};
    Quaternion continuity_anchor{};
    Quaternion hyperlapse_filtered_anchor{};
    std::int64_t last_frame_index = 0;
    bool hyperlapse_initialized = false;
    std::int32_t panoramic_horizontal_axis = 0;
    std::int32_t hyperlapse_horizontal_axis = 0;
};

// DJIStudio 1.1.45 的 Camera -> Gimbal 轴置换：(x,y,z,w) -> (z,x,y,w)。
Quaternion djiEisCameraToGimbal(const Quaternion& camera) noexcept;

// DJIStudio 1.1.45 的 Gimbal -> Camera 轴置换：(x,y,z,w) -> (y,z,x,w)。
Quaternion djiEisGimbalToCamera(const Quaternion& gimbal) noexcept;

// 复现 EIS quaternionMul：Hamilton 乘法后归一化；长度小于 1e-5 时
// 返回单位四元数。它不同于 math.hpp 中不归一化的通用 multiply。
Quaternion djiEisQuaternionMultiply(const Quaternion& first,
                                    const Quaternion& second) noexcept;

// 复现 EIS quaternionInverse：共轭除以四元数长度（不是长度平方）。
// Studio 不检查零长度；调用方须传入有限且非零的四元数。
Quaternion djiEisQuaternionInverse(const Quaternion& input) noexcept;

// 复现 EIS quaternionSlerp：先用原始输入计算点积和最短弧，插值权重
// 降为 float，最后才归一化输出。它与先归一化输入的通用插值并不等价。
Quaternion djiEisQuaternionSlerp(const Quaternion& first,
                                 const Quaternion& second,
                                 double interpolation) noexcept;

// 复现 EIS quaternionToRotation。函数按 Studio 的有效输入约定直接使用
// 四元数分量，不额外归一化；通常应传入 djiEisQuaternionMultiply 的结果。
DjiEisMatrix4 djiEisQuaternionToMatrix(const Quaternion& input) noexcept;

// 复现 getSliceRotations 已确认的“采样之后”链：
// post_rotation_0 * inverse(reference) * sample * post_rotation_1，
// 然后执行 Gimbal -> Camera 轴置换并生成 4×4 矩阵。
// 本函数不负责姿态组选择、时间采样或 DirectionLock 状态机。
Result<std::vector<DjiEisMatrix4>> buildDjiEisSliceRotations(
    const std::vector<Quaternion>& samples,
    const DjiEisSliceRotationOptions& options);

// 可移植的实验扩展：使用序列外的统一参考姿态生成切片旋转：
// sample * inverse(external_reference) * post_rotation_0 * post_rotation_1。
// 该扩展可在没有产品后置投影器时，让一张矩阵同时包含本帧逐行去滚动和
// 首帧视角保持，也不要求参考姿态恰好出现在本帧样本数组中。
//
// 重要：这不是 DJI Studio 的正式 DirectionLock 组合。正式链把 rolling mesh
// 与全局视图矩阵分路；后者先算 D*E，再经坐标基变换并在 sphere/cylinder
// 投影阶段后置。当前接口既不把 external_reference 冒充 D，也不包含 E。
Result<std::vector<DjiEisMatrix4>>
buildDjiEisSliceRotationsWithExternalReference(
    const std::vector<Quaternion>& samples,
    const Quaternion& external_reference,
    const Quaternion& post_rotation_0 = {},
    const Quaternion& post_rotation_1 = {});

// 分别运行 master/slave 的采样后链，为两颗相机生成互不耦合的滚动快门
// 旋转序列。网格投影层可以据此独立构造两套相机 mesh。
Result<DjiEisDualCameraSliceRotations> buildDjiEisDualCameraSliceRotations(
    const std::vector<Quaternion>& master_samples,
    const DjiEisSliceRotationOptions& master_options,
    const std::vector<Quaternion>& slave_samples,
    const DjiEisSliceRotationOptions& slave_options);

// 从一帧 DJI 视频元数据直接生成 Pano rolling 使用的两套 2400 张旋转矩阵。
// reference_index 固定为产品中心项 1199；两颗相机仍可分别提供两个后置外参
// 四元数。普通 Osmo 360 视频 calculation_mode/video_mode 均为 0。
struct DjiEisVideoPanoRollingOptions {
    std::int32_t calculation_mode = 0;
    std::int32_t video_mode = 0;
    Quaternion master_post_rotation_0{};
    Quaternion master_post_rotation_1{};
    Quaternion slave_post_rotation_0{};
    Quaternion slave_post_rotation_1{};
};

// Studio 1.2.11 OQ101 camera/IMU post rotations, generated from calibration.
Result<DjiEisVideoPanoRollingOptions> makeDjiOq101PanoRollingOptions(
    const PanoramaCalibration& calibration);

// Studio 1.2.11 product 10.2.0 uses both camera-IMU enable flags.
Result<DjiEisVideoPanoRollingOptions> makeDjiOq102PanoRollingOptions(
    const PanoramaCalibration& calibration);

Result<DjiEisDualCameraSliceRotations>
buildDjiEisVideoPanoRollingRotations(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const DjiEisVideoPanoRollingOptions& options = {},
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

// 实验性的便捷入口：与上一个入口使用完全相同的 2400 项 OQ101/Pano 时序，
// 但不把本帧
// 1199 项当参考，而是把调用方持久保存的片段级姿态直接传给上述 external
// reference 链。首帧可先用 sampleVideoSliceAttitudes(...,
// djiPanoRollingSliceTiming(...)) 取得中心项 1199，后续所有帧复用该值；如此
// 每个切片都直接得到 sample*inverse(first_center)。它是缺少正式 sphere/
// cylinder 后置矩阵时的可用 fallback，不代表 DJI Studio 1:1 DirectionLock。
Result<DjiEisDualCameraSliceRotations>
buildDjiEisVideoPanoStabilizedRollingRotations(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& clip_reference_imu_to_world,
    const DjiEisVideoPanoRollingOptions& options = {},
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

// 清空 DirectionLock 的窗口、最近锚点和更新计数，但保留 VideoMode 与帧率。
void resetDjiDirectionLock(DjiDirectionLockState& state) noexcept;

// 复现完整 DirectionLock 逐帧状态机。
//
// panoramic=0：对首帧前/后物理姿态做连续符号修正，以 1.5×fps 间隔
// 维护四个动态锚点，并以 2×fps 半径进行产品特有的排除中心均值滤波，
// 最后执行 SQUAD。产品会原地修正 first_physical_front/back 的符号，
// 本接口同样保留这一可观察行为。
//
// hyperlapse=3：用 sampled_attitude 与前后锚点各 25% 的窗口构造 FTR
// 四元数，再按帧号间隔和最大 24 样本窗口执行 0.95 系数的时序低通。
Result<DjiEisMatrix4> updateDjiDirectionLock(
    DjiDirectionLockState& state,
    const DjiDirectionLockFrame& frame,
    std::vector<Quaternion>& first_physical_front,
    std::vector<Quaternion>& first_physical_back);

// 从已解析视频元数据直接运行 DirectionLock。该重载用中心传感器行调用
// sampleVideoSliceAttitudes，因而包含前一/当前/后一姿态组、33 ms 前缀、
// ITD/LRO/vsync、曝光时间、float 舍入及 product_name=="53.0.0" 分支。
// calculation_mode 与 VideoSliceTiming 同义；常规视频为 0，居中读出为 1。
Result<DjiEisMatrix4> updateDjiDirectionLockFromVideoMetadata(
    DjiDirectionLockState& state,
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    std::int32_t frame_index,
    std::vector<Quaternion>& first_physical_front,
    std::vector<Quaternion>& first_physical_back,
    std::int32_t calculation_mode = 0,
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

// 恒定等价锚点的便捷入口，保留给已有调用方。它以锚点本身作为当前与
// 时序采样姿态，并转交完整状态机；非恒定输入应直接调用上面的逐帧接口。
Result<DjiEisMatrix4> updateDjiDirectionLockConstantAnchor(
    DjiDirectionLockState& state,
    const Quaternion& front_anchor,
    const Quaternion& back_anchor);

}  // namespace panostitchkit
