#pragma once

// 从标定与姿态样本构造 `ViewHoldOptions`。
//
// **这里不解析任何容器。** 旧实现有五个入口，分别吃 DNG 元数据、视频元数据、视频
// 元数据 + 切片时序……差别全在"从哪儿把这几个值取出来"，而真正的计算只有两行：
//
//     panoramaToImu = normalize(cameraImuExtrinsic × extrinsicQuaternion(p, y, r))
//     reverseScan   = sensorDirection < 0
//
// 把取值和计算缝在一起，就得为每一种元数据来源复制一遍那两行——旧实现正是如此，
// 五个入口里有四个是转发壳。所以这里只收**已经取出来的**值：容器解析留在调用方，
// 配方不认识 DNG 也不认识 MP4。
//
// ## panorama_to_imu 的乘法顺序不能反
//
// `cameraImuExtrinsic × panoramaToRaw`——先把全景方向转到原始相机系，再转到 IMU 系。
// 反过来写同样能得到一个单位四元数，画面也不会崩，只是整体转了一个固定角度；在静止
// 画面上几乎看不出来，一转动就散。

#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/view_hold.hpp"

namespace pano::recipes::studio1211 {

// 主镜头标定 → 全景到 IMU 的旋转。
//
// 只读 master：两颗镜头的外参不同，但 ViewHold 是**整幅全景**的稳定，全景的基准就是
// 主镜头。改用 slave 会让稳定的参考系偏转一个双目夹角。
Result<Quaternion> panoramaToImuFromCalibration(const LensCalibration& master);

// 逐行姿态的 ViewHold。
//
// `sensorDirection` 是 DNG/视频元数据里的扫描方向，为负表示自底向上，此时样本序要
// 反着用。取不到时传 0——**不是**猜一个方向：猜错会让 ViewHold 的校正随时间倒放。
Result<ViewHoldOptions> buildViewHold(
    const LensCalibration& master,
    const std::vector<Quaternion>& currentImuToWorld,
    const Quaternion& referenceImuToWorld, int sensorDirection);

// 已知 panoramaToImu 时的重载：静态 remap 复用同一份表，不必每帧再从标定算一次。
Result<ViewHoldOptions> buildViewHoldFromPanoramaToImu(
    const Quaternion& panoramaToImu,
    const std::vector<Quaternion>& currentImuToWorld,
    const Quaternion& referenceImuToWorld, int sensorDirection);

// 滚动快门：姿态由 `sampleSliceAttitudes()` 按**切片中心**求出。
//
// 与上面那对只差一件事——`sampleLayout` 变成 `sliceCenters`。单列成入口就是为了
// 把这个耦合钉死：样本是按切片中心算出来的，再按行的归一化端点去索引会整体错半个
// 切片，而画面只是略微错位，不报错。
Result<ViewHoldOptions> buildSliceViewHold(
    const LensCalibration& master,
    const std::vector<Quaternion>& sliceCentreAttitudes,
    const Quaternion& referenceImuToWorld, int sensorDirection);

Result<ViewHoldOptions> buildSliceViewHoldFromPanoramaToImu(
    const Quaternion& panoramaToImu,
    const std::vector<Quaternion>& sliceCentreAttitudes,
    const Quaternion& referenceImuToWorld, int sensorDirection);

}  // namespace pano::recipes::studio1211
