#include "pano/contracts/camera.hpp"

namespace pano {

Transform<RigFrame, CameraOpticalFrame> rigToCameraOpticalConvention()
    noexcept {
    // rig: +X 右, +Y 上, +Z 后
    // 光学: +X 右, +Y 下, +Z 前
    // 因此 Y 与 Z 取反，X 不变。行列式为 +1，仍是右手系到右手系。
    Matrix3 flip;
    flip.rows[0][0] = 1.0;
    flip.rows[0][1] = 0.0;
    flip.rows[0][2] = 0.0;
    flip.rows[1][0] = 0.0;
    flip.rows[1][1] = -1.0;
    flip.rows[1][2] = 0.0;
    flip.rows[2][0] = 0.0;
    flip.rows[2][1] = 0.0;
    flip.rows[2][2] = -1.0;
    return Transform<RigFrame, CameraOpticalFrame>{flip};
}

bool CameraIntrinsics::valid() const noexcept {
    if (focalLengthX <= 0.0 || focalLengthY <= 0.0) return false;
    if (imageCircleRadius && *imageCircleRadius <= 0.0) return false;
    // 系数数量由模型决定。xi 与 skew 只属于 f-theta 模型：把它们带到
    // 别的模型上没有定义，静默忽略会让标定看起来被接受了。
    switch (model) {
        case LensModel::pinholeBrownConrady:
            if (xi || skew) return false;
            return (radial.size() == 3 || radial.size() == 6) &&
                tangential.size() == 2;
        case LensModel::fisheyeEquidistant:
        case LensModel::fisheyeEquisolid:
            if (xi || skew) return false;
            return radial.size() <= 4 && tangential.empty();
        case LensModel::fThetaPolynomial:
            return radial.size() <= 10 && tangential.size() <= 2;
    }
    return false;
}

bool CameraDescriptor::valid() const noexcept {
    if (!id.valid()) return false;
    if (width == 0 || height == 0) return false;
    if (!intrinsics.valid()) return false;
    // 卷帘读出时长非零却没声明方向，是缺失而不是"默认从上到下"。
    if (readoutDuration.valid() && readoutDuration.value() != 0 &&
        readout == ReadoutDirection::unspecified) {
        return false;
    }
    return true;
}

Result<CameraRig> CameraRig::make(std::vector<CameraDescriptor> cameras,
                                  Transform<ImuFrame, RigFrame> imuToRig) {
    if (cameras.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "rig 至少需要一路相机");
    }
    for (const CameraDescriptor& camera : cameras) {
        if (!camera.valid()) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "相机描述不完整")
                .with("camera", std::to_string(camera.id.value()));
        }
    }
    // CameraID 必须唯一：它是标签，不是下标。
    for (std::size_t outer = 0; outer < cameras.size(); ++outer) {
        for (std::size_t inner = outer + 1; inner < cameras.size(); ++inner) {
            if (cameras[outer].id == cameras[inner].id) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "同一个 CameraID 在 rig 中出现多次")
                    .with("camera", std::to_string(cameras[outer].id.value()));
            }
        }
    }
    return CameraRig{std::move(cameras), imuToRig};
}

const CameraDescriptor* CameraRig::camera(CameraID id) const noexcept {
    for (const CameraDescriptor& camera : cameras_) {
        if (camera.id == id) return &camera;
    }
    return nullptr;
}

Result<Transform<CameraOpticalFrame, CameraOpticalFrame>> CameraRig::between(
    CameraID from, CameraID to) const {
    const CameraDescriptor* source = camera(from);
    const CameraDescriptor* target = camera(to);
    if (source == nullptr || target == nullptr) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "rig 中不存在该相机")
            .with("from", std::to_string(from.value()))
            .with("to", std::to_string(to.value()));
    }
    // 由各自的外参推导，而不是另存一份"相对外参"再期待两者保持一致。
    return target->cameraToRig.inverse() * source->cameraToRig;
}

}  // namespace pano
