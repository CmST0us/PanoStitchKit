#pragma once

// OQ101 每帧的几何：**rolling 网格**与**全局视图矩阵**。
//
// 这是 P5 清单的第 1 项。它不产图像，所以不在 stage 图里——`Oq101Bindings` 收的
// 是算好的结果。在这之前这一步只存在于旧实现的 `prepareGeometryUnlocked` 里，
// 而那个函数同时还认识容器、元数据与 Metal 会话。
//
// ## 这里只有顺序与状态，没有算法
//
// 切片旋转、温度滤波、静态网格、三轮整数索引迭代、`D*E` 的收窄与基变换都在别处，
// 也都各自逐位对照过。这个文件负责把它们按参考实现的顺序串起来，并且守住几件
// **不报错就发现不了**的事：
//
//   1. **逐帧旋转要写进基准相机的副本，不是基准相机本身。** 写回去会让下一帧
//      带着上一帧的旋转表进来，而旋转表是整条链上唯一决定画面朝向的东西。
//   2. **温度滤波在网格之前。** 有效温度要先写进 `effectiveSensorTemperature`
//      才轮到 `updateEisPanoRollingCpuMesh` 去用它。反过来这一帧用的是上一帧的
//      温度——画面只是畸变略有不同。
//   3. **两份跨帧状态整份换出去，失败时原封不动。** 温度滤波与 level-2 网格
//      缓存都是跨帧的；半帧成功不能污染下一帧。旧实现在这一点上更松（它先更新
//      温度状态，网格失败也不回滚），但那个差别在产品上不可观察：那条失败路径
//      会让整个片段中止。
//   4. **方向矩阵 D 是片段级的，只算一次；E 每帧重算。** 旧实现把 D 固定成
//      frame0 的缺省方向（`direction_lock=false` 那条路），每帧只重算 E 再合成
//      Studio 视图矩阵。每帧重算 D 不会报错，画面会跟着相机慢慢转过去——增稳
//      失效，而不是出错。
//   5. **帧号必须从 0 严格递增。** 旧实现的 stabilizer 明确要求这一条。放宽它
//      会让温度滤波的"距 DirectionLock 多少帧"算在一个错的差上。
//
// ## 它不认识容器
//
// 姿态由调用方先采好（`sampleSliceAttitudes` 配 `panoRollingSliceProfile`），
// 温度读数同理。这条界线与 `eis_runtime.hpp` 立的是同一条：哪一帧、怎么插值是
// 组合层的事。

#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/eis.hpp"
#include "pano/recipes/studio1211/eis_runtime.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::recipes::studio1211 {

// 片段级、构造一次的那一批。
struct Oq101GeometrySetup {
    EisCpuMeshOptions meshOptions;
    // **基准**相机：标定得来的 intrinsic 与 extrinsic，不含逐帧旋转表。
    // 传进来时 `rotations` 为空——非空说明调用方把某一帧的表当成了标定的一部分。
    EisCpuCameraParameters master;
    EisCpuCameraParameters slave;
    EisPanoRollingRotationOptions rollingRotations;
    EisPanoRollingIndexOptions rollingIndices;
    // 两颗 intrinsic 的 tempCompenEnable 逻辑与（EisBase+0xd99）。为 false 时
    // 两颗相机都回退到各自的标定温度。
    bool temperatureCompensationEnabled = false;
    // `EisBase::DeRollingLevel` 的请求值与 VideoMode。普通 Osmo 360 视频都是 0，
    // 而 0 会落到三轮分支——**这不是"默认关掉"**，见 `resolveEisPanoRollingLevel`。
    std::int32_t requestedDerollingLevel = 0;
    std::int32_t videoMode = 0;

    // —— 全局视图矩阵那一半 ——
    //
    // 六个全局校准字段，来自 `makeOq101EisFineTuning(calibration)`。
    EisFineTuningParameters fineTuning;
    // 片段级的方向矩阵 D。`direction_lock=false` 这条路上它是
    // `buildEisDefaultDirection(frame0 的姿态组)`，**整段固定**。
    //
    // 它是设置项而不是驱动自己算的：驱动不认识容器，也就拿不到 frame0 的姿态组。
    // 这条界线与切片姿态那一条是同一条。
    EisRotation3d direction;

    Status validate() const;
};

// 每帧变的那一批。
struct Oq101FrameAttitudes {
    std::int32_t frameIndex = 0;
    // 切片姿态，数量必须等于 `rollingIndices.sliceCount`（产品是 2400）。
    // 少一张不会报错：网格的整数索引会夹到末项，表现是顶底一圈不随运动变化。
    std::vector<Quaternion> sliceAttitudes;
    // 全局那一路的单个采样姿态，来自 `sampleOq101EisAttitude(...)`。它用的是
    // **固定 1920 行域的中心 959**，与切片采样不是同一条时序——共用一个采样结果
    // 不会报错，增稳会差半帧。
    Quaternion globalAttitude{};
    EisSensorTemperature masterTemperature;
    EisSensorTemperature slaveTemperature;
    // DirectionLock 最近一帧的帧号。温度滤波只在距离它 29 帧以内才生效。
    std::int64_t directionLockLastFrameIndex = 0;
};

struct Oq101FrameGeometry {
    EisDualCameraCpuMesh mesh;
    EisDualCameraEffectiveTemperature temperature;

    // 片段级的 D，逐帧原样带出来——诊断时要能看出它真的没变。
    EisRotation3d direction;
    // 本帧的 E。
    EisRotation3d eisAndHorizontal;
    // 交给 GPU 的那一份：`(C^T·(D·E)·C)^T`。
    EisRuntimeMatrix3 studioView;
};

// 一条片段一个。**串行使用**：两份跨帧状态都在里面。
class Oq101GeometryDriver {
public:
    static Result<Oq101GeometryDriver> create(Oq101GeometrySetup setup);

    // 推进一帧。失败时两份跨帧状态原封不动。
    Result<Oq101FrameGeometry> advance(const Oq101FrameAttitudes& frame);

    // 等价于销毁并重建 EisBase：清掉 level-2 网格缓存与温度滤波。
    // **seek 不该自动调它**——`EisPanoRollingCpuMeshState` 的抬头写明了缓存只受
    // EisBase 实例生命周期约束。
    void reset() noexcept;

    // 已经推进过几帧。诊断用，也是"这条驱动真的在跑"的凭据。
    std::size_t frameCount() const noexcept { return frames_; }

    const Oq101GeometrySetup& setup() const noexcept { return setup_; }

private:
    explicit Oq101GeometryDriver(Oq101GeometrySetup setup);

    Oq101GeometrySetup setup_;
    EisPanoRollingCpuMeshState meshState_;
    EisCpuTemperatureState temperatureState_;
    std::size_t frames_ = 0;
};

}  // namespace pano::recipes::studio1211
