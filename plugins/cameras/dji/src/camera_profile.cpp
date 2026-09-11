#include "pano/cameras/dji/camera_profile.hpp"

#include "pano/cameras/dji/quaternion.hpp"
#include <utility>

namespace pano::cameras::dji {
namespace {

// 从 djmd 的原始编码解出读出方向。
//
// 编码来自 dvtm_library.proto 的 SensorReadDirection.SenorReadDirectionType：
//
//   0 TOP_LEFT   1 TOP_RIGHT    2 BOTTOM_RIGHT  3 BOTTOM_LEFT
//   4 LEFT_TOP   5 RIGHT_TOP    6 RIGHT_BOTTOM  7 LEFT_BOTTOM
//
// 它是「起始角点 + 主扫描轴」的组合，不是一个二值的正反标志：首个词给出
// 主扫描轴的起点，TOP_*/BOTTOM_* 按行扫描，LEFT_*/RIGHT_* 按列扫描。
//
// 未知编码是缺失，不是"默认从上到下"——rolling 补偿用错方向会让画面在
// 快速运动时朝反方向撕，而这在静止画面上完全看不出来。
ReadoutDirection decodeReadout(std::optional<std::int32_t> sensorDirection) {
    if (!sensorDirection) return ReadoutDirection::unspecified;
    switch (*sensorDirection) {
        case 0:  // TOP_LEFT
        case 1:  // TOP_RIGHT
            return ReadoutDirection::topToBottom;
        case 2:  // BOTTOM_RIGHT
        case 3:  // BOTTOM_LEFT
            return ReadoutDirection::bottomToTop;
        case 4:  // LEFT_TOP
        case 7:  // LEFT_BOTTOM
            return ReadoutDirection::leftToRight;
        case 5:  // RIGHT_TOP
        case 6:  // RIGHT_BOTTOM
            return ReadoutDirection::rightToLeft;
        default:
            return ReadoutDirection::unspecified;
    }
}

Result<CameraDescriptor> makeCamera(CameraID id,
                                    const LensCalibrationInput& calibration,
                                    ReadoutDirection readout,
                                    MediaTime readoutDuration) {
    if (calibration.imageWidth == 0 || calibration.imageHeight == 0) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "标定缺少图像尺寸")
            .with("camera", std::to_string(id.value()));
    }
    CameraDescriptor camera;
    camera.id = id;
    camera.width = calibration.imageWidth;
    camera.height = calibration.imageHeight;
    // OQ 系列的出厂标定是 f-theta 多项式，最多 10 个径向 + 2 个切向系数，
    // 外加统一模型的 xi 与传感器 skew。用等距鱼眼模型描述它会丢掉高阶项。
    camera.intrinsics.model = LensModel::fThetaPolynomial;
    camera.intrinsics.focalLengthX = calibration.focalLengthX;
    camera.intrinsics.focalLengthY = calibration.focalLengthY;
    camera.intrinsics.principalPointX = calibration.principalPointX;
    camera.intrinsics.principalPointY = calibration.principalPointY;
    if (calibration.radial.size() > 10 || calibration.tangential.size() > 2) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "畸变系数数量超出 f-theta 模型")
            .with("camera", std::to_string(id.value()))
            .with("radial", std::to_string(calibration.radial.size()))
            .with("tangential", std::to_string(calibration.tangential.size()));
    }
    camera.intrinsics.radial = calibration.radial;
    camera.intrinsics.tangential = calibration.tangential;
    camera.intrinsics.xi = calibration.xi;
    camera.intrinsics.skew = calibration.skew;
    camera.readout = readout;
    camera.readoutDuration = readoutDuration;
    camera.cameraToRig = Transform<CameraOpticalFrame, RigFrame>{
        normalizedDjiCompatible(calibration.cameraExtrinsic)};
    if (!camera.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "由标定构造的相机描述不完整")
            .with("camera", std::to_string(id.value()));
    }
    return camera;
}

}  // namespace

std::string_view describe(ProductModel model) noexcept {
    switch (model) {
        case ProductModel::oq101: return "oq101";
        case ProductModel::oq102: return "oq102";
    }
    return "unknown";
}

Result<ProductModel> parseProductModel(std::string_view schema,
                                       std::string_view productName) {
    if (schema == "oq101") return ProductModel::oq101;
    if (schema == "oq102") return ProductModel::oq102;
    return makeError(domain::contracts, ErrorCode::unsupported,
                     "未知机型；profile 不猜测未验证的机型")
        .with("productSchema", std::string{schema})
        .with("productName", std::string{productName});
}

const LensCalibrationInput* ResolvedProfile::calibrationFor(
    CameraID camera) const noexcept {
    if (camera == kStream0) return &stream0Calibration;
    if (camera == kStream1) return &stream1Calibration;
    return nullptr;
}

Result<ResolvedProfile> resolveProfile(const RigInput& input, ClipID clip) {
    auto model = parseProductModel(input.productSchema, input.productName);
    if (!model) return std::move(model).error();

    const ReadoutDirection readout = decodeReadout(input.sensorDirection);
    MediaTime readoutDuration;
    if (input.readoutTime) {
        auto duration = MediaTime::make(
            static_cast<std::int64_t>(*input.readoutTime),
            input.readoutTimescale, clocks::sensor);
        if (!duration) return std::move(duration).error();
        readoutDuration = duration.value();
    }

    auto stream0 = makeCamera(kStream0, input.stream0, readout, readoutDuration);
    if (!stream0) return std::move(stream0).error();
    auto stream1 = makeCamera(kStream1, input.stream1, readout, readoutDuration);
    if (!stream1) return std::move(stream1).error();

    // IMU 外参取两路中启用了相机-IMU 标定的那一路；都未启用时保持单位变换，
    // 并在 capture 中如实标注"没有 IMU 标定"。
    Transform<ImuFrame, RigFrame> imuToRig =
        Transform<ImuFrame, RigFrame>::identity();
    bool hasImuCalibration = false;
    if (input.stream0.cameraImuCalibrationEnabled) {
        imuToRig = Transform<ImuFrame, RigFrame>{
            normalizedDjiCompatible(input.stream0.cameraImuExtrinsic)};
        hasImuCalibration = true;
    } else if (input.stream1.cameraImuCalibrationEnabled) {
        imuToRig = Transform<ImuFrame, RigFrame>{
            normalizedDjiCompatible(input.stream1.cameraImuExtrinsic)};
        hasImuCalibration = true;
    }

    auto rig = CameraRig::make(
        {std::move(stream0).value(), std::move(stream1).value()}, imuToRig);
    if (!rig) return std::move(rig).error();

    ResolvedProfile resolved;
    resolved.model = model.value();
    resolved.rig = std::move(rig).value();
    resolved.stream0Calibration = input.stream0;
    resolved.stream1Calibration = input.stream1;

    // 机型差异到此为止：10.1.0 在原生渲染边界交换两路，10.2.0 不交换。
    resolved.projectionOrder = resolved.model == ProductModel::oq102
        ? std::vector<CameraID>{kStream0, kStream1}
        : std::vector<CameraID>{kStream1, kStream0};

    if (input.imuSamplingRate && *input.imuSamplingRate != 0) {
        // 采样间隔是有理数：1/rate 秒。写成浮点会在长序列上漂。
        auto interval = MediaTime::make(
            1, static_cast<std::int32_t>(*input.imuSamplingRate),
            clocks::sensor);
        if (!interval) return std::move(interval).error();
        resolved.imuSampleInterval = interval.value();
    }

    resolved.capture.clip = clip;
    resolved.capture.productSchema = input.productSchema;
    resolved.capture.timescale = input.readoutTimescale;
    resolved.capture.frameCount = input.frameCount;
    resolved.capture.hasCalibration = true;
    resolved.capture.hasImuSamples = hasImuCalibration;
    if (!resolved.capture.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "采集描述不完整");
    }
    return resolved;
}

}  // namespace pano::cameras::dji
