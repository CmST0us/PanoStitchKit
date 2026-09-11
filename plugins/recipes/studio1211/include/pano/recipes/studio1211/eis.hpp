#pragma once

// EIS 的四元数运算、逐切片旋转表与方向锁定。
//
// 这里的四元数乘法用标准 Hamilton 记法，而参考实现的 quaternionMul 参数
// 顺序与 Hamilton **相反**。迁移时保留了链的语义而不是照抄参数顺序——
// 照抄会让每一处调用都要在心里做一次转置。

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/eis_rotation.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/slice_sampling.hpp"

namespace pano::recipes::studio1211 {

struct DualLensCalibration;

// Studio 1.2.11 getSliceRotations 的两个外参参数。下方链序使用标准
// Hamilton 记法；原版 quaternionMul 的参数顺序与 Hamilton 相反。
struct EisSliceRotationOptions {
    std::size_t referenceIndex = 0;
    Quaternion postRotation0{};
    Quaternion postRotation1{};
};

// 双相机滚动快门路径的独立旋转结果。master 和 slave 可以使用不同的
// 姿态样本、参考样本和后置旋转，避免把两颗传感器错误地绑定到同一行姿态。
struct EisDualCameraSliceRotations {
    std::vector<EisMatrix4> master;
    std::vector<EisMatrix4> slave;
};

// EisGetMatrixForDirectionLock 在 DJI Studio 1.1.45 中使用的是 VideoMode，
// 不是 VideoResource。EisBase 的分发字段位于 +0x8b4；0 进入全景 SQUAD
// 锚点窗口，3 进入延时摄影 FTR/时序低通。VideoResource 位于 +0x8b0，
// 只参与姿态组选择，不能拿来选择这两个状态机。
enum class DirectionLockVideoMode : int {
    panoramic = 0,
    hyperlapse = 3,
};

// 兼容早期头文件中的类型名。名称虽保留，枚举值的真实 ABI 语义是
// VideoMode；新代码应使用 DirectionLockVideoMode。
using DirectionLockResource = DirectionLockVideoMode;

// DirectionLock 一次逐帧更新所需的 EIS 输入。panoramic 读取
// currentAttitudes.front()，与产品一致，不使用 sampledAttitude；
// hyperlapse 使用经过前一/当前/后一姿态组与曝光时序采样后的
// sampledAttitude。updateDjiDirectionLockFromVideoMetadata 可完成该采样。
struct DirectionLockFrame {
    std::int32_t frameIndex = 0;
    std::vector<Quaternion> currentAttitudes;
    Quaternion sampledAttitude{};

    // product_name=="53.0.0" 使用相反的第二水平参考轴；全景模式的
    // 首帧还会强制选中该轴。元数据便捷入口会自动设置此标志。
    bool product53_0_0 = false;
};

// DirectionLock 的完整持久状态。initialized 对应 EisBase 内部 +0xda4
// 的首次调用标志；Objective-C EisWrapper.firstDirectionLockFlag 只是未被
// 此数值路径读取的属性，不能驱动状态机。
//
// panoramic_knot_*、continuityAnchor、hyperlapseFilteredAnchor 和
// lastFrameIndex 是产品的跨帧状态镜像。调用方只需设置 videoMode 与
// output_frame_rate，不应直接修改其余内部镜像字段。两项配置应在首帧前
// 固定；如需切换，先 reset，再写入新配置，以匹配产品对象的生命周期。
struct DirectionLockState {
    union {
        DirectionLockVideoMode videoMode =
            DirectionLockVideoMode::panoramic;
        // 旧字段名与 videoMode 共享存储，仅用于源码兼容。
        DirectionLockResource resource;
    };
    float output_frame_rate = 30.0F;
    bool initialized = false;
    double headingRadians = 0.0;
    Quaternion anchor{};
    std::size_t updateCount = 0;

    std::array<std::int32_t, 4> panoramicKnotFrames{};
    std::array<Quaternion, 4> panoramicKnots{};
    Quaternion continuityAnchor{};
    Quaternion hyperlapseFilteredAnchor{};
    std::int64_t lastFrameIndex = 0;
    bool hyperlapseInitialized = false;
    std::int32_t panoramic_horizontal_axis = 0;
    std::int32_t hyperlapse_horizontal_axis = 0;
};

// DJIStudio 1.1.45 的 Camera -> Gimbal 轴置换：(x,y,z,w) -> (z,x,y,w)。
Quaternion eisCameraToGimbal(const Quaternion& camera) noexcept;

// DJIStudio 1.1.45 的 Gimbal -> Camera 轴置换：(x,y,z,w) -> (y,z,x,w)。
Quaternion eisGimbalToCamera(const Quaternion& gimbal) noexcept;

// 复现 EIS quaternionMul：Hamilton 乘法后归一化；长度小于 1e-5 时
// 返回单位四元数。它不同于 math.hpp 中不归一化的通用 multiply。
Quaternion eisQuaternionMultiply(const Quaternion& first,
                                    const Quaternion& second) noexcept;

// 复现 EIS quaternionInverse：共轭除以四元数长度（不是长度平方）。
// Studio 不检查零长度；调用方须传入有限且非零的四元数。
Quaternion eisQuaternionInverse(const Quaternion& input) noexcept;

// EIS 的 quaternionSlerp 声明在 `slice_sampling.hpp`（切片采样也用它）。
// 这里原本留着它的注释而没有声明——注释悬空会让人以为函数漏迁了。


// 复现 EIS quaternionToRotation。函数按 Studio 的有效输入约定直接使用
// 四元数分量，不额外归一化；通常应传入 eisQuaternionMultiply 的结果。
EisMatrix4 eisQuaternionToMatrix(const Quaternion& input) noexcept;

// 复现 getSliceRotations 已确认的“采样之后”链：
// postRotation0 * inverse(reference) * sample * postRotation1，
// 然后执行 Gimbal -> Camera 轴置换并生成 4×4 矩阵。
// 本函数不负责姿态组选择、时间采样或 DirectionLock 状态机。
Result<std::vector<EisMatrix4>> buildEisSliceRotations(
    const std::vector<Quaternion>& samples,
    const EisSliceRotationOptions& options);

// 可移植的实验扩展：使用序列外的统一参考姿态生成切片旋转：
// sample * inverse(external_reference) * postRotation0 * postRotation1。
// 该扩展可在没有产品后置投影器时，让一张矩阵同时包含本帧逐行去滚动和
// 首帧视角保持，也不要求参考姿态恰好出现在本帧样本数组中。
//
// 重要：这不是 DJI Studio 的正式 DirectionLock 组合。正式链把 rolling mesh
// 与全局视图矩阵分路；后者先算 D*E，再经坐标基变换并在 sphere/cylinder
// 投影阶段后置。当前接口既不把 external_reference 冒充 D，也不包含 E。
Result<std::vector<EisMatrix4>>
buildEisSliceRotationsWithExternalReference(
    const std::vector<Quaternion>& samples,
    const Quaternion& external_reference,
    const Quaternion& postRotation0 = {},
    const Quaternion& postRotation1 = {});

// 分别运行 master/slave 的采样后链，为两颗相机生成互不耦合的滚动快门
// 旋转序列。网格投影层可以据此独立构造两套相机 mesh。
Result<EisDualCameraSliceRotations> buildEisDualCameraSliceRotations(
    const std::vector<Quaternion>& masterSamples,
    const EisSliceRotationOptions& masterOptions,
    const std::vector<Quaternion>& slaveSamples,
    const EisSliceRotationOptions& slaveOptions);

// 从一帧 DJI 视频元数据直接生成 Pano rolling 使用的两套 2400 张旋转矩阵。
// referenceIndex 固定为产品中心项 1199；两颗相机仍可分别提供两个后置外参
// 四元数。普通 Osmo 360 视频 calculationMode/videoMode 均为 0。
struct EisPanoRollingRotationOptions {
    std::int32_t calculationMode = 0;
    std::int32_t videoMode = 0;
    Quaternion masterPostRotation0{};
    Quaternion masterPostRotation1{};
    Quaternion slavePostRotation0{};
    Quaternion slavePostRotation1{};
};

// Studio 1.2.11 OQ101 camera/IMU post rotations, generated from calibration.
Result<EisPanoRollingRotationOptions> makeOq101PanoRollingOptions(
    const DualLensCalibration& calibration);

// Studio 1.2.11 product 10.2.0 uses both camera-IMU enable flags.
Result<EisPanoRollingRotationOptions> makeOq102PanoRollingOptions(
    const DualLensCalibration& calibration);

// 用已经采样好的逐切片姿态构建两颗相机的旋转表。
//
// 姿态从哪里来（哪一帧、怎么插值）是组合层的事：这里只做"姿态 → 旋转表"
// 这一步，因此不依赖任何相机元数据类型。
Result<EisDualCameraSliceRotations> buildEisPanoRollingRotations(
    const std::vector<Quaternion>& samples,
    const EisPanoRollingRotationOptions& options);

// 实验性的便捷入口：与上一个入口使用完全相同的 2400 项 OQ101/Pano 时序，
// 但不把本帧
// 1199 项当参考，而是把调用方持久保存的片段级姿态直接传给上述 external
// reference 链。首帧可先用 sampleVideoSliceAttitudes(...,
// panoRollingSliceProfile(...)) 取得中心项 1199，后续所有帧复用该值；如此
// 每个切片都直接得到 sample*inverse(first_center)。它是缺少正式 sphere/
// cylinder 后置矩阵时的可用 fallback，不代表 DJI Studio 1:1 DirectionLock。
// 同上，但用片段级的参考姿态而不是表内参考项——增稳时参考姿态跨帧固定，
// 用表内参考项会让每一帧各自对齐到自己的中心，画面反而抖。
Result<EisDualCameraSliceRotations> buildEisPanoStabilizedRollingRotations(
    const std::vector<Quaternion>& samples,
    const Quaternion& clipReferenceImuToWorld,
    const EisPanoRollingRotationOptions& options);

// 清空 DirectionLock 的窗口、最近锚点和更新计数，但保留 VideoMode 与帧率。
void resetDirectionLock(DirectionLockState& state) noexcept;

// 复现完整 DirectionLock 逐帧状态机。
//
// panoramic=0：对首帧前/后物理姿态做连续符号修正，以 1.5×fps 间隔
// 维护四个动态锚点，并以 2×fps 半径进行产品特有的排除中心均值滤波，
// 最后执行 SQUAD。产品会原地修正 first_physical_front/back 的符号，
// 本接口同样保留这一可观察行为。
//
// hyperlapse=3：用 sampledAttitude 与前后锚点各 25% 的窗口构造 FTR
// 四元数，再按帧号间隔和最大 24 样本窗口执行 0.95 系数的时序低通。
Result<EisMatrix4> updateDirectionLock(
    DirectionLockState& state,
    const DirectionLockFrame& frame,
    std::vector<Quaternion>& first_physical_front,
    std::vector<Quaternion>& first_physical_back);

// 从已解析视频元数据直接运行 DirectionLock。该重载用中心传感器行调用
// sampleVideoSliceAttitudes，因而包含前一/当前/后一姿态组、33 ms 前缀、
// ITD/LRO/vsync、曝光时间、float 舍入及 product_name=="53.0.0" 分支。
// calculationMode 与 VideoSliceTiming 同义；常规视频为 0，居中读出为 1。


// 恒定等价锚点的便捷入口，保留给已有调用方。它以锚点本身作为当前与
// 时序采样姿态，并转交完整状态机；非恒定输入应直接调用上面的逐帧接口。
Result<EisMatrix4> updateDirectionLockConstantAnchor(
    DirectionLockState& state,
    const Quaternion& front_anchor,
    const Quaternion& back_anchor);

}  // namespace pano::recipes::studio1211
