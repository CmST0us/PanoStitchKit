#pragma once

// 相机与 rig。
//
// rig 可以有 N 路相机；具体配方限定 N 的取值（当前发布的配方只验证 N=2）。
// 每一路由 CameraID 标识，rig 里的顺序不承载 master/slave 语义。

#include <optional>
#include <string>
#include <vector>

#include "pano/contracts/geometry.hpp"
#include "pano/core/identifiers.hpp"
#include "pano/core/time.hpp"

namespace pano {

// 镜头模型。不同模型的畸变参数含义不同，因此模型本身必须显式声明，
// 不能靠"有几个系数"推断。
enum class LensModel : std::uint8_t {
    // 针孔 + 径向/切向畸变。
    pinholeBrownConrady,
    // 等距鱼眼。
    fisheyeEquidistant,
    // 等立体角鱼眼。
    fisheyeEquisolid,
};

// 内参。单位是像素，主点使用像素中心约定（见 geometry.hpp）。
struct CameraIntrinsics {
    LensModel model = LensModel::fisheyeEquidistant;
    double focalLengthX = 0.0;
    double focalLengthY = 0.0;
    double principalPointX = 0.0;
    double principalPointY = 0.0;
    // 畸变系数。含义由 model 决定，数量也由它决定。
    std::vector<double> distortion;
    // 传感器有效成像圆的半径（像素）。鱼眼用它界定有效区域。
    std::optional<double> imageCircleRadius;

    bool valid() const noexcept;
};

// 卷帘读出方向。rolling shutter 的姿态补偿依赖它；未知不是"逐行从上到下"。
enum class ReadoutDirection : std::uint8_t {
    unspecified,
    topToBottom,
    bottomToTop,
    leftToRight,
    rightToLeft,
};

// 一路相机的完整描述。
struct CameraDescriptor {
    CameraID id;
    CameraIntrinsics intrinsics;
    // 相机光学系相对 rig 的外参。
    Transform<CameraOpticalFrame, RigFrame> cameraToRig;
    ReadoutDirection readout = ReadoutDirection::unspecified;
    // 整帧读出耗时。卷帘补偿需要它；全局快门为零。
    MediaTime readoutDuration;
    // 该路输入图像的尺寸。
    std::uint32_t width = 0;
    std::uint32_t height = 0;

    bool valid() const noexcept;
};

// 多相机装配体。
class CameraRig {
public:
    CameraRig() = default;
    static Result<CameraRig> make(std::vector<CameraDescriptor> cameras,
                                  Transform<ImuFrame, RigFrame> imuToRig);

    const std::vector<CameraDescriptor>& cameras() const noexcept {
        return cameras_;
    }
    std::size_t cameraCount() const noexcept { return cameras_.size(); }
    // 按 CameraID 取。缺该路返回 nullptr，不返回"第 0 路"。
    const CameraDescriptor* camera(CameraID id) const noexcept;
    const Transform<ImuFrame, RigFrame>& imuToRig() const noexcept {
        return imuToRig_;
    }

    // 从一路相机的光学系到另一路的光学系。重叠区投影需要它，
    // 由两路各自的外参推导，而不是另存一份"相对外参"再期待两者一致。
    Result<Transform<CameraOpticalFrame, CameraOpticalFrame>> between(
        CameraID from, CameraID to) const;

private:
    CameraRig(std::vector<CameraDescriptor> cameras,
              Transform<ImuFrame, RigFrame> imuToRig)
        : cameras_(std::move(cameras)), imuToRig_(imuToRig) {}

    std::vector<CameraDescriptor> cameras_;
    Transform<ImuFrame, RigFrame> imuToRig_;
};

// 采集内容的描述。由 Importer 提供，只读。
struct CaptureDescriptor {
    ClipID clip;
    // 机型标识。领域算法不解析它，只有 CameraProfile 在边界上转换一次。
    std::string productSchema;
    // 该采集使用的时间轴 timescale。
    std::int32_t timescale = 0;
    std::uint64_t frameCount = 0;
    // 元数据是否包含标定与 IMU。缺失与"值为零"必须不同。
    bool hasCalibration = false;
    bool hasImuSamples = false;

    bool valid() const noexcept {
        return clip.valid() && !productSchema.empty() && timescale > 0;
    }
};

}  // namespace pano
