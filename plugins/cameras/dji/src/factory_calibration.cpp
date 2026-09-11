#include "pano/cameras/dji/factory_calibration.hpp"

#include "pano/cameras/dji/quaternion.hpp"
#include <cmath>
#include <limits>
#include <vector>

#include "pano/core/wire.hpp"

namespace pano::cameras::dji {
namespace {

using wire::Field;
using wire::WireType;

Error malformed(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     std::move(message));
}

// k1..k4 在 5..8，k5..k9 在 15..19。这个断档是 schema 演进留下的，
// 不是笔误。
constexpr std::uint32_t kRadialFields[] = {5U,  6U,  7U,  8U, 15U,
                                           16U, 17U, 18U, 19U};

// 显式 presence：字段不存在就是不存在。
bool readPresentFloat(const std::vector<Field>& fields, std::uint32_t number,
                      double& output) {
    const std::optional<float> value = wire::presentFloat32(fields, number);
    if (!value.has_value()) return false;
    output = static_cast<double>(*value);
    return true;
}

// proto3 隐式 presence：字段不存在读成 0。
Result<double> readImplicitFloat(const std::vector<Field>& fields,
                                 std::uint32_t number, const char* label) {
    Result<float> value = wire::proto3Float32(fields, number);
    if (!value) {
        return malformed(std::string("出厂标定的 ") + label + " 非有限");
    }
    return static_cast<double>(std::move(value).value());
}

// 图像尺寸以 float 传输，但必须是整数：非整数说明这不是尺寸字段，
// 或者流被破坏了。1e-3 的容差覆盖 float 表示误差。
Result<std::uint16_t> toImageDimension(double value, const char* label) {
    const double rounded = std::round(value);
    if (!std::isfinite(value) || rounded <= 0.0 ||
        rounded > static_cast<double>(
                      std::numeric_limits<std::uint16_t>::max()) ||
        std::abs(value - rounded) > 1.0e-3) {
        return malformed(std::string("出厂标定的 ") + label + " 无效");
    }
    return static_cast<std::uint16_t>(rounded);
}

// 嵌套的四元数 message。分量按 wxyz 编号，本 SDK 对外统一 xyzw。
Result<std::optional<Quaternion>> readQuaternionMessage(const Field* field,
                                                        const char* label) {
    if (field == nullptr) return std::optional<Quaternion>{};
    Result<std::vector<Field>> fields = wire::decodeFields(
        std::span<const std::uint8_t>(field->bytes, field->size));
    if (!fields) return std::move(fields).error();

    double parts[4]{};
    for (std::uint32_t number = 1U; number <= 4U; ++number) {
        Result<double> value = readImplicitFloat(fields.value(), number, label);
        if (!value) return std::move(value).error();
        parts[number - 1U] = std::move(value).value();
    }
    const Quaternion quaternion{parts[1], parts[2], parts[3], parts[0]};
    if (quaternion.norm() <= 1.0e-12) {
        return malformed(std::string("出厂标定的 ") + label + " 是零四元数");
    }
    return std::optional<Quaternion>{normalizedDjiCompatible(quaternion)};
}

Status readPackedInto(const Field* field, std::span<double> destination,
                      const char* label, std::size_t* written = nullptr) {
    Result<std::vector<float>> packed = wire::packedFloat32(field);
    if (!packed) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         std::string("出厂标定的 ") + label + " 无效");
    }
    const std::vector<float> values = std::move(packed).value();
    if (values.size() > destination.size()) {
        return malformed(std::string("出厂标定的 ") + label + " 过长");
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        destination[index] = static_cast<double>(values[index]);
    }
    if (written != nullptr) *written = values.size();
    return success();
}

}  // namespace

Result<FactoryLensCalibration> parseDewarpParams(
    std::span<const std::uint8_t> data) {
    Result<std::vector<Field>> decoded = wire::decodeFields(data);
    if (!decoded) return std::move(decoded).error();
    const std::vector<Field>& fields = decoded.value();

    FactoryLensCalibration out;
    double* const intrinsics[] = {&out.fx, &out.fy, &out.cx, &out.cy};
    for (std::uint32_t number = 1U; number <= 4U; ++number) {
        Result<double> value =
            readImplicitFloat(fields, number, "fx/fy/cx/cy");
        if (!value) return std::move(value).error();
        *intrinsics[number - 1U] = std::move(value).value();
    }
    if (out.fx <= 0.0 || out.fy <= 0.0) {
        return malformed("出厂标定的焦距必须为正数");
    }

    // 计数覆盖最后一个实际出现的项，中间缺省的读作零。按"连续非零"
    // 截断会丢掉高阶项。
    for (std::size_t index = 0; index < std::size(kRadialFields); ++index) {
        double value = 0.0;
        if (readPresentFloat(fields, kRadialFields[index], value)) {
            out.radial[index] = value;
            out.radialCount = static_cast<std::uint8_t>(index + 1U);
        }
    }
    readPresentFloat(fields, 9U, out.xi);

    Result<double> width = readImplicitFloat(fields, 10U, "传感器宽高");
    if (!width) return std::move(width).error();
    Result<double> height = readImplicitFloat(fields, 11U, "传感器宽高");
    if (!height) return std::move(height).error();
    Result<std::uint16_t> imageWidth =
        toImageDimension(std::move(width).value(), "width");
    if (!imageWidth) return std::move(imageWidth).error();
    Result<std::uint16_t> imageHeight =
        toImageDimension(std::move(height).value(), "height");
    if (!imageHeight) return std::move(imageHeight).error();
    out.imageWidth = std::move(imageWidth).value();
    out.imageHeight = std::move(imageHeight).value();

    const struct {
        std::uint32_t number;
        const char* label;
        double* target;
    } angles[] = {{12U, "yaw", &out.yaw},
                  {13U, "pitch", &out.pitch},
                  {14U, "roll", &out.roll}};
    for (const auto& angle : angles) {
        Result<double> value =
            readImplicitFloat(fields, angle.number, angle.label);
        if (!value) return std::move(value).error();
        *angle.target = std::move(value).value();
    }

    // 切向系数：新 schema 是 tangent_coeff（27），旧的是 p 数组（20）。
    const Field* tangent =
        wire::firstField(fields, 27U, WireType::lengthDelimited);
    if (tangent == nullptr) {
        tangent = wire::firstField(fields, 20U, WireType::lengthDelimited);
    }
    std::size_t tangentialCount = 0;
    if (Status status = readPackedInto(tangent, out.tangential,
                                       "tangent_coeff/p", &tangentialCount);
        !status) {
        return std::move(status).error();
    }
    out.tangentialCount = static_cast<std::uint8_t>(tangentialCount);

    if (Status status = readPackedInto(
            wire::firstField(fields, 22U, WireType::lengthDelimited),
            out.occlusionX, "occlusion_pt_x");
        !status) {
        return std::move(status).error();
    }
    if (Status status = readPackedInto(
            wire::firstField(fields, 23U, WireType::lengthDelimited),
            out.occlusionY, "occlusion_pt_y");
        !status) {
        return std::move(status).error();
    }

    // 旧版 packed wxyz 相机外参。新 schema 的 cam_extri_q 会覆盖它。
    Result<std::vector<float>> legacyExtrinsic = wire::packedFloat32(
        wire::firstField(fields, 21U, WireType::lengthDelimited));
    if (!legacyExtrinsic) return std::move(legacyExtrinsic).error();
    const std::vector<float> quaternionParts =
        std::move(legacyExtrinsic).value();
    if (!quaternionParts.empty()) {
        if (quaternionParts.size() != 4U) {
            return malformed("出厂标定的 q 不是四元数");
        }
        out.cameraExtrinsic = normalizedDjiCompatible(
            Quaternion{quaternionParts[1], quaternionParts[2],
                       quaternionParts[3], quaternionParts[0]});
    }

    Result<std::optional<Quaternion>> cameraExtrinsic = readQuaternionMessage(
        wire::firstField(fields, 28U, WireType::lengthDelimited),
        "cam_extri_q");
    if (!cameraExtrinsic) return std::move(cameraExtrinsic).error();
    if (cameraExtrinsic.value().has_value()) {
        out.cameraExtrinsic = *cameraExtrinsic.value();
    }
    Result<std::optional<Quaternion>> imuExtrinsic = readQuaternionMessage(
        wire::firstField(fields, 26U, WireType::lengthDelimited),
        "cam_imu_extri_q");
    if (!imuExtrinsic) return std::move(imuExtrinsic).error();
    if (imuExtrinsic.value().has_value()) {
        out.cameraImuExtrinsic = *imuExtrinsic.value();
    }

    if (const Field* enabled =
            wire::firstField(fields, 29U, WireType::varint)) {
        out.cameraImuCalibrationEnabled = enabled->scalar != 0U;
    }
    if (const Field* enabled =
            wire::firstField(fields, 30U, WireType::varint)) {
        out.temperatureCompensationEnabled = enabled->scalar != 0U;
    }
    readPresentFloat(fields, 31U, out.temperatureCompensationK);

    double temperature = 0.0;
    if (readPresentFloat(fields, 25U, temperature)) {
        const double rounded = std::round(temperature);
        // 超出范围时保持 0：一个被截断的温度比没有温度更糟，
        // 它看起来是有效值。
        if (rounded >= static_cast<double>(
                           std::numeric_limits<std::int16_t>::min()) &&
            rounded <= static_cast<double>(
                           std::numeric_limits<std::int16_t>::max())) {
            out.calibrationTemperature = static_cast<std::int16_t>(rounded);
        }
    }
    return out;
}

Result<std::optional<PanoramaCalibration>> parsePanoramaCalibration(
    std::span<const std::uint8_t> productMeta, std::string_view schema) {
    if (schema != "oq101" && schema != "oqb101" && schema != "oq102") {
        return std::optional<PanoramaCalibration>{};
    }
    Result<std::vector<Field>> product = wire::decodeFields(productMeta);
    if (!product) return std::move(product).error();

    const Field* stream =
        wire::firstField(product.value(), 2U, WireType::lengthDelimited);
    if (stream == nullptr) return std::optional<PanoramaCalibration>{};
    Result<std::vector<Field>> streamFields = wire::decodeFields(
        std::span<const std::uint8_t>(stream->bytes, stream->size));
    if (!streamFields) return std::move(streamFields).error();

    // oq101 的 2.0.x 把 pano_dewarp_params 放在 StreamMeta 字段 6；
    // 旧的 oqb101 descriptor 用字段 5。先按当前 schema 读，再退回另一个。
    const std::uint32_t preferred = schema == "oq101" ? 6U : 5U;
    const Field* pano = wire::firstField(streamFields.value(), preferred,
                                         WireType::lengthDelimited);
    if (pano == nullptr) {
        pano = wire::firstField(streamFields.value(),
                                preferred == 6U ? 5U : 6U,
                                WireType::lengthDelimited);
    }
    if (pano == nullptr) return std::optional<PanoramaCalibration>{};

    Result<std::vector<Field>> panoFields = wire::decodeFields(
        std::span<const std::uint8_t>(pano->bytes, pano->size));
    if (!panoFields) return std::move(panoFields).error();
    const Field* slave =
        wire::firstField(panoFields.value(), 1U, WireType::lengthDelimited);
    const Field* master =
        wire::firstField(panoFields.value(), 2U, WireType::lengthDelimited);
    // 结构存在但缺一路是真的坏了：单路标定拼不出全景。
    if (slave == nullptr || master == nullptr) {
        return malformed("PanoDewarpParams 缺少 native_refine 的 master/slave");
    }

    PanoramaCalibration calibration;
    Result<FactoryLensCalibration> masterLens = parseDewarpParams(
        std::span<const std::uint8_t>(master->bytes, master->size));
    if (!masterLens) return std::move(masterLens).error();
    calibration.master = std::move(masterLens).value();
    Result<FactoryLensCalibration> slaveLens = parseDewarpParams(
        std::span<const std::uint8_t>(slave->bytes, slave->size));
    if (!slaveLens) return std::move(slaveLens).error();
    calibration.slave = std::move(slaveLens).value();

    Result<std::vector<Field>> masterFields = wire::decodeFields(
        std::span<const std::uint8_t>(master->bytes, master->size));
    if (!masterFields) return std::move(masterFields).error();
    Result<float> lensModel = wire::proto3Float32(masterFields.value(), 24U);
    if (!lensModel) return malformed("出厂标定的镜头模型编号非有限");
    calibration.lensModel = std::move(lensModel).value();
    return std::optional<PanoramaCalibration>{std::move(calibration)};
}

}  // namespace pano::cameras::dji
