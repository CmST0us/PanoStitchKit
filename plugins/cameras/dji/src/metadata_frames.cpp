#include "pano/cameras/dji/metadata_frames.hpp"

#include <cmath>
#include <cstring>

#include "pano/core/wire.hpp"

namespace pano::cameras::dji {
namespace {

using wire::Field;
using wire::WireType;

// 曝光时间向量的上限。参考实现取 64；超出说明这不是曝光字段。
constexpr std::size_t kMaximumExposureElements = 64;

Error malformed(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     std::move(message));
}

Result<std::vector<Field>> decode(const Field* field) {
    return wire::decodeFields(
        std::span<const std::uint8_t>(field->bytes, field->size));
}

// varint 的低 32 位按有符号解释。ITD 等字段在 wire 上是 uint64，
// 但语义是 int32——直接截断会把负值读成一个巨大的正数。
std::int32_t lowSigned32(std::uint64_t value) noexcept {
    const auto low = static_cast<std::uint32_t>(value);
    std::int32_t output = 0;
    std::memcpy(&output, &low, sizeof(output));
    return output;
}

// 外层 message 有 presence，内层标量按 proto3 隐式 presence 读成 0。
struct NestedScalar {
    bool present = false;
    std::uint64_t value = 0;
};

Result<NestedScalar> nestedVarint(const std::vector<Field>& parent,
                                  std::uint32_t number) {
    NestedScalar out;
    const Field* nested =
        wire::firstField(parent, number, WireType::lengthDelimited);
    if (nested == nullptr) return out;
    out.present = true;
    Result<std::vector<Field>> fields = decode(nested);
    if (!fields) return std::move(fields).error();
    if (const Field* scalar =
            wire::firstField(fields.value(), 1, WireType::varint)) {
        out.value = scalar->scalar;
    }
    return out;
}

// 浮点的嵌套读法与整数不同：内层缺失或非有限时**不算存在**，
// 因为 0 帧率和"没有帧率"是两件事。
Result<std::optional<float>> nestedFloat(const std::vector<Field>& parent,
                                         std::uint32_t number) {
    const Field* nested =
        wire::firstField(parent, number, WireType::lengthDelimited);
    if (nested == nullptr) return std::optional<float>{};
    Result<std::vector<Field>> fields = decode(nested);
    if (!fields) return std::move(fields).error();
    const Field* scalar =
        wire::firstField(fields.value(), 1, WireType::fixed32);
    if (scalar == nullptr) return std::optional<float>{};
    const float value = wire::readFloat32(scalar->bytes);
    if (!std::isfinite(value)) return std::optional<float>{};
    return std::optional<float>{value};
}

Status assignClipString(const std::vector<Field>& header, std::uint32_t number,
                        const char* label, std::string& destination) {
    const Field* field =
        wire::firstField(header, number, WireType::lengthDelimited);
    if (field == nullptr) return success();
    std::string value(reinterpret_cast<const char*>(field->bytes),
                      field->size);
    if (!destination.empty() && destination != value) {
        return malformed(std::string("样本声明了冲突的") + label);
    }
    destination = std::move(value);
    return success();
}

template <typename Value>
Status mergeScalar(std::optional<Value>& destination, Value candidate,
                   const char* label) {
    // 空 wrapper 给出的 0 是占位，不能覆盖已观察到的非零值；
    // 后来的非零值应当替换早先的占位 0。
    if (!destination || *destination == Value{}) {
        destination = candidate;
        return success();
    }
    if (candidate == Value{} || candidate == *destination) return success();
    return malformed(std::string("样本声明了冲突的") + label);
}

// 四元数按 wxyz 编号，本 SDK 对外统一 xyzw。
//
// 非有限或零范数**静默忽略**而不是报错：一帧姿态坏掉不该让整个片段失败，
// 后面的择优会自然跳过它。这与出厂标定不同——那里一个坏四元数意味着这台
// 设备的标定不可用。这里也不归一化，与参考实现一致。
Result<std::optional<Quaternion>> parseQuaternion(
    std::span<const std::uint8_t> data) {
    Result<std::vector<Field>> fields = wire::decodeFields(data);
    if (!fields) return std::move(fields).error();

    float parts[4]{};
    bool any = false;
    for (std::uint32_t number = 1; number <= 4; ++number) {
        if (const Field* field =
                wire::firstField(fields.value(), number, WireType::fixed32)) {
            parts[number - 1U] = wire::readFloat32(field->bytes);
            any = true;
        }
    }
    if (!any) return std::optional<Quaternion>{};
    const Quaternion quaternion{parts[1], parts[2], parts[3], parts[0]};
    if (!std::isfinite(quaternion.x) || !std::isfinite(quaternion.y) ||
        !std::isfinite(quaternion.z) || !std::isfinite(quaternion.w) ||
        quaternion.norm() <= 1.0e-12) {
        return std::optional<Quaternion>{};
    }
    return std::optional<Quaternion>{quaternion};
}

Result<std::optional<TimedAttitude>> parseDeviceAttitude(
    std::span<const std::uint8_t> data) {
    Result<std::vector<Field>> fields = wire::decodeFields(data);
    if (!fields) return std::move(fields).error();

    TimedAttitude candidate;
    if (const Field* timestamp =
            wire::firstField(fields.value(), 1, WireType::varint)) {
        candidate.timestamp = static_cast<std::uint32_t>(timestamp->scalar);
    }
    if (const Field* vsync =
            wire::firstField(fields.value(), 2, WireType::varint)) {
        candidate.vsync = static_cast<std::uint32_t>(vsync->scalar);
    }
    if (const Field* offset =
            wire::firstField(fields.value(), 4, WireType::fixed32)) {
        candidate.offset = wire::readFloat32(offset->bytes);
        // 非有限偏移让整条姿态作废，而不是当作 0 用下去。
        if (!std::isfinite(candidate.offset)) {
            return std::optional<TimedAttitude>{};
        }
    }
    for (const Field& field : fields.value()) {
        if (field.number != 3 || field.type != WireType::lengthDelimited) {
            continue;
        }
        Result<std::optional<Quaternion>> quaternion = parseQuaternion(
            std::span<const std::uint8_t>(field.bytes, field.size));
        if (!quaternion) return std::move(quaternion).error();
        if (quaternion.value().has_value()) {
            candidate.imuToWorld.push_back(*quaternion.value());
        }
    }
    // 没有任何姿态四元数的记录不保留：它只有时间戳，用不上。
    if (candidate.imuToWorld.empty()) return std::optional<TimedAttitude>{};
    return std::optional<TimedAttitude>{std::move(candidate)};
}

Status parseMultiAttitude(std::span<const std::uint8_t> data,
                          ImuFrame& output) {
    Result<std::vector<Field>> fields = wire::decodeFields(data);
    if (!fields) return std::move(fields).error();
    std::optional<TimedAttitude>* destinations[] = {
        &output.multiCurrent, &output.multiPrevious, &output.multiNext};
    for (std::uint32_t number = 1; number <= 3; ++number) {
        const Field* field =
            wire::firstField(fields.value(), number, WireType::lengthDelimited);
        if (field == nullptr) continue;
        Result<std::optional<TimedAttitude>> attitude = parseDeviceAttitude(
            std::span<const std::uint8_t>(field->bytes, field->size));
        if (!attitude) return std::move(attitude).error();
        *destinations[number - 1U] = std::move(attitude).value();
    }
    return success();
}

Status parseFrameHeader(const std::vector<Field>& frame, ImuFrame& output) {
    const Field* field = wire::firstField(frame, 1, WireType::lengthDelimited);
    if (field == nullptr) return success();
    output.frameHeaderPresent = true;
    Result<std::vector<Field>> header = decode(field);
    if (!header) return std::move(header).error();
    if (const Field* sequence =
            wire::firstField(header.value(), 1, WireType::varint)) {
        output.frameSequence = sequence->scalar;
    }
    if (const Field* timestamp =
            wire::firstField(header.value(), 2, WireType::varint)) {
        output.frameTimestamp = timestamp->scalar;
    }
    if (const Field* stream =
            wire::firstField(header.value(), 3, WireType::varint)) {
        output.streamId = static_cast<std::uint32_t>(stream->scalar);
    }
    return success();
}

Status appendExposure(std::uint64_t value, std::vector<std::int32_t>& output) {
    if (output.size() >= kMaximumExposureElements) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "曝光时间向量长度不合理");
    }
    output.push_back(lowSigned32(value));
    return success();
}

// 曝光时间既可能逐个写成 varint，也可能 packed。两种都要认。
Status parseExposureTime(std::span<const std::uint8_t> data,
                         std::vector<std::int32_t>& output) {
    Result<std::vector<Field>> fields = wire::decodeFields(data);
    if (!fields) return std::move(fields).error();
    for (const Field& field : fields.value()) {
        if (field.number != 1) continue;
        if (field.type == WireType::varint) {
            if (Status status = appendExposure(field.scalar, output); !status) {
                return status;
            }
        } else if (field.type == WireType::lengthDelimited) {
            // packed varint 不能交给 decodeFields——那会把每个值当成字段
            // 键去解。这里按裸 varint 序列手工走一遍。
            std::size_t offset = 0;
            while (offset < field.size) {
                std::uint64_t value = 0;
                unsigned shift = 0;
                bool complete = false;
                while (offset < field.size && shift < 70) {
                    const std::uint8_t byte = field.bytes[offset++];
                    if (shift == 63 && (byte & 0xFEU) != 0) break;
                    value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
                    if ((byte & 0x80U) == 0) {
                        complete = true;
                        break;
                    }
                    shift += 7;
                }
                if (!complete) return malformed("packed 曝光时间向量被截断");
                if (Status status = appendExposure(value, output); !status) {
                    return status;
                }
            }
        }
    }
    return success();
}

Status parseFrameExposure(const std::vector<Field>& frame,
                          std::uint32_t exposureField,
                          bool readSensorTemperature, ImuFrame& output) {
    if (exposureField == 0) return success();
    const Field* camera = wire::firstField(frame, 2, WireType::lengthDelimited);
    if (camera == nullptr) return success();
    Result<std::vector<Field>> cameraFields = decode(camera);
    if (!cameraFields) return std::move(cameraFields).error();

    if (readSensorTemperature) {
        if (const Field* temperature = wire::firstField(
                cameraFields.value(), 16, WireType::lengthDelimited)) {
            Result<std::vector<Field>> nested = decode(temperature);
            if (!nested) return std::move(nested).error();
            const Field* value =
                wire::firstField(nested.value(), 1, WireType::fixed32);
            // 空的 SensorTemperature 消息表示 0 度，不是"没有温度"。
            output.sensorTemperature =
                value != nullptr ? wire::readFloat32(value->bytes) : 0.0F;
        }
    }

    const Field* exposure = wire::firstField(cameraFields.value(),
                                             exposureField,
                                             WireType::lengthDelimited);
    if (exposure == nullptr) return success();
    output.exposureTime.clear();
    output.exposureTimePresent = true;
    return parseExposureTime(
        std::span<const std::uint8_t>(exposure->bytes, exposure->size),
        output.exposureTime);
}

Status parseImuMessage(std::span<const std::uint8_t> data,
                       std::uint32_t primaryField, AttitudeKind primaryKind,
                       std::uint32_t singleField, std::uint32_t vsyncField,
                       ImuFrame& output) {
    Result<std::vector<Field>> fields = wire::decodeFields(data);
    if (!fields) return std::move(fields).error();

    if (const Field* device =
            wire::firstField(fields.value(), 1, WireType::lengthDelimited)) {
        Result<std::vector<Field>> header = decode(device);
        if (!header) return std::move(header).error();
        if (const Field* frequency =
                wire::firstField(header.value(), 5, WireType::fixed32)) {
            const float value = wire::readFloat32(frequency->bytes);
            if (std::isfinite(value)) output.deviceFrequency = value;
        }
        if (const Field* timestamp =
                wire::firstField(header.value(), 6, WireType::varint)) {
            output.deviceTimestamp = timestamp->scalar;
        }
    }

    if (primaryKind != AttitudeKind::none) {
        if (const Field* primary = wire::firstField(
                fields.value(), primaryField, WireType::lengthDelimited)) {
            const std::span<const std::uint8_t> payload(primary->bytes,
                                                        primary->size);
            if (primaryKind == AttitudeKind::single) {
                Result<std::optional<TimedAttitude>> attitude =
                    parseDeviceAttitude(payload);
                if (!attitude) return std::move(attitude).error();
                output.attitudeAfterFusion = std::move(attitude).value();
            } else if (Status status = parseMultiAttitude(payload, output);
                       !status) {
                return status;
            }
        }
    }
    if (singleField != 0) {
        if (const Field* single = wire::firstField(
                fields.value(), singleField, WireType::lengthDelimited)) {
            Result<std::optional<TimedAttitude>> attitude = parseDeviceAttitude(
                std::span<const std::uint8_t>(single->bytes, single->size));
            if (!attitude) return std::move(attitude).error();
            output.attitudeAfterFusion = std::move(attitude).value();
        }
    }
    if (vsyncField != 0) {
        if (const Field* vsync = wire::firstField(
                fields.value(), vsyncField, WireType::lengthDelimited)) {
            // 外层 ImuVsyncPos 保留 presence；内部相位是 proto3 隐式
            // uint32，相位 0 不写入 wire，但 message 在时语义仍是 0。
            output.vsyncPosition = 0U;
            Result<std::vector<Field>> nested = decode(vsync);
            if (!nested) return std::move(nested).error();
            if (const Field* position =
                    wire::firstField(nested.value(), 1, WireType::varint)) {
                output.vsyncPosition =
                    static_cast<std::uint32_t>(position->scalar);
            }
        }
    }
    return success();
}

Status parseFrameKnown(std::span<const std::uint8_t> data,
                       const MetadataSchema& schema, ImuFrame& output) {
    Result<std::vector<Field>> frame = wire::decodeFields(data);
    if (!frame) return std::move(frame).error();
    if (Status status = parseFrameHeader(frame.value(), output); !status) {
        return status;
    }
    // 只有 OQ101/OQB101 在相机消息里带传感器温度。
    const bool sensorTemperature =
        schema.name == "oq101" || schema.name == "oqb101";
    if (Status status = parseFrameExposure(frame.value(),
                                           schema.cameraExposureField,
                                           sensorTemperature, output);
        !status) {
        return status;
    }
    const Field* imu = wire::firstField(frame.value(), schema.imuFrameField,
                                        WireType::lengthDelimited);
    if (imu == nullptr) return success();
    return parseImuMessage(std::span<const std::uint8_t>(imu->bytes, imu->size),
                           schema.primaryAttitudeField, schema.primaryKind,
                           schema.singleAttitudeField, schema.vsyncField,
                           output);
}

// schema 未知时的布局推断。
//
// 候选按“更具体在前”排列，但选的是**得分最高**的那个，不是第一个能解出
// 东西的——读错字段号通常解出零个姿态，得分自然落后。
Status parseFrameInferred(std::span<const std::uint8_t> data,
                          ImuFrame& output) {
    Result<std::vector<Field>> frame = wire::decodeFields(data);
    if (!frame) return std::move(frame).error();

    ImuFrame base;
    if (Status status = parseFrameHeader(frame.value(), base); !status) {
        return status;
    }
    // 曝光字段先试 4，没有再试 10：两种布局都出现过。
    if (Status status = parseFrameExposure(frame.value(), 4, false, base);
        !status) {
        return status;
    }
    if (base.exposureTime.empty()) {
        if (Status status = parseFrameExposure(frame.value(), 10, false, base);
            !status) {
            return status;
        }
    }

    struct Candidate {
        std::uint32_t imuField;
        AttitudeKind kind;
        std::uint32_t singleField;
        std::uint32_t vsyncField;
    };
    constexpr Candidate candidates[] = {
        {3, AttitudeKind::multi, 4, 3},  {3, AttitudeKind::multi, 0, 3},
        {3, AttitudeKind::single, 0, 3}, {3, AttitudeKind::single, 0, 0},
        {5, AttitudeKind::single, 0, 3}, {5, AttitudeKind::single, 0, 0},
    };
    std::size_t bestScore = 0;
    output = base;
    for (const Candidate& candidate : candidates) {
        const Field* imu = wire::firstField(frame.value(), candidate.imuField,
                                            WireType::lengthDelimited);
        if (imu == nullptr) continue;
        ImuFrame attempt = base;
        if (Status status = parseImuMessage(
                std::span<const std::uint8_t>(imu->bytes, imu->size), 2,
                candidate.kind, candidate.singleField, candidate.vsyncField,
                attempt);
            !status) {
            return status;
        }
        const std::size_t score = attitudeScore(attempt);
        if (score > bestScore) {
            bestScore = score;
            output = std::move(attempt);
        }
    }
    return success();
}

Status parseClip(std::span<const std::uint8_t> data,
                 const MetadataSchema* schema, ClipMetadata& output) {
    Result<std::vector<Field>> clip = wire::decodeFields(data);
    if (!clip) return std::move(clip).error();

    if (const Field* headerField =
            wire::firstField(clip.value(), 1, WireType::lengthDelimited)) {
        Result<std::vector<Field>> header = decode(headerField);
        if (!header) return std::move(header).error();
        const struct {
            std::uint32_t number;
            const char* label;
            std::string* target;
        } strings[] = {{1, "proto 文件名", &output.protoFileName},
                       {2, "库 proto 版本", &output.libraryProtoVersion},
                       {3, "产品 proto 版本", &output.productProtoVersion},
                       {10, "产品名", &output.productName}};
        for (const auto& item : strings) {
            if (Status status = assignClipString(header.value(), item.number,
                                                 item.label, *item.target);
                !status) {
                return status;
            }
        }
    }
    // 没有 schema 就只能读到 header 里的字符串：其余字段的编号未知。
    if (schema == nullptr) return success();

    Result<NestedScalar> readout = nestedVarint(clip.value(), 4);
    if (!readout) return std::move(readout).error();
    if (readout.value().present) {
        if (Status status = mergeScalar(output.readoutTime,
                                        readout.value().value, "读出时间");
            !status) {
            return status;
        }
    }
    Result<NestedScalar> direction = nestedVarint(clip.value(), 5);
    if (!direction) return std::move(direction).error();
    if (direction.value().present) {
        if (Status status =
                mergeScalar(output.sensorDirection,
                            lowSigned32(direction.value().value), "读出方向");
            !status) {
            return status;
        }
    }

    if (schema->clipSamplingField != 0) {
        Result<NestedScalar> sampling =
            nestedVarint(clip.value(), schema->clipSamplingField);
        if (!sampling) return std::move(sampling).error();
        if (sampling.value().present) {
            if (Status status = mergeScalar(
                    output.imuSamplingRate,
                    static_cast<std::uint32_t>(sampling.value().value),
                    "IMU 采样率");
                !status) {
                return status;
            }
        }
    }
    if (schema->clipSensorFpsField != 0) {
        Result<std::optional<float>> fps =
            nestedFloat(clip.value(), schema->clipSensorFpsField);
        if (!fps) return std::move(fps).error();
        // 帧率**不**走 mergeScalar：它是浮点，且后来的值直接覆盖。
        if (fps.value().has_value() && *fps.value() > 0.0F) {
            output.sensorFrameRate = *fps.value();
        }
    }
    if (schema->clipItdField != 0) {
        Result<NestedScalar> itd =
            nestedVarint(clip.value(), schema->clipItdField);
        if (!itd) return std::move(itd).error();
        if (itd.value().present) {
            if (Status status = mergeScalar(
                    output.itdValue, lowSigned32(itd.value().value), "ITD");
                !status) {
                return status;
            }
        }
    }
    if (schema->clipLroField != 0) {
        Result<NestedScalar> lro =
            nestedVarint(clip.value(), schema->clipLroField);
        if (!lro) return std::move(lro).error();
        if (lro.value().present) {
            if (Status status = mergeScalar(
                    output.lroValue,
                    static_cast<std::uint32_t>(lro.value().value), "LRO");
                !status) {
                return status;
            }
        }
    }
    if (schema->clipSensorResolutionField != 0) {
        if (const Field* sensor =
                wire::firstField(clip.value(), schema->clipSensorResolutionField,
                                 WireType::lengthDelimited)) {
            Result<std::vector<Field>> fields = decode(sensor);
            if (!fields) return std::move(fields).error();
            // 分辨率直接覆盖，不走冲突检查：参考实现如此。
            if (const Field* width =
                    wire::firstField(fields.value(), 1, WireType::varint)) {
                output.sensorWidth = static_cast<std::uint32_t>(width->scalar);
            }
            if (const Field* height =
                    wire::firstField(fields.value(), 2, WireType::varint)) {
                output.sensorHeight =
                    static_cast<std::uint32_t>(height->scalar);
            }
        }
    }
    return success();
}

}  // namespace

const TimedAttitude* ImuFrame::preferredAttitude() const noexcept {
    const std::optional<TimedAttitude>* candidates[] = {
        &attitudeAfterFusion, &multiCurrent, &multiPrevious, &multiNext};
    for (const std::optional<TimedAttitude>* candidate : candidates) {
        if (candidate->has_value()) return &**candidate;
    }
    return nullptr;
}

std::size_t attitudeScore(const ImuFrame& frame) noexcept {
    std::size_t score = 0;
    const std::optional<TimedAttitude>* values[] = {
        &frame.attitudeAfterFusion, &frame.multiCurrent, &frame.multiPrevious,
        &frame.multiNext};
    for (const std::optional<TimedAttitude>* value : values) {
        // 每存在一组记 1000，再加上它的四元数个数：先比"有几组"，
        // 同样多时才比"每组多密"。
        if (value->has_value()) score += 1000U + (*value)->imuToWorld.size();
    }
    return score;
}

Status mergeClipMetadata(ClipMetadata& destination,
                         const ClipMetadata& candidate) {
    const struct {
        const char* label;
        std::string* target;
        const std::string* source;
    } strings[] = {
        {"proto 文件名", &destination.protoFileName, &candidate.protoFileName},
        {"库 proto 版本", &destination.libraryProtoVersion,
         &candidate.libraryProtoVersion},
        {"产品 proto 版本", &destination.productProtoVersion,
         &candidate.productProtoVersion},
        {"产品名", &destination.productName, &candidate.productName}};
    for (const auto& item : strings) {
        if (item.source->empty()) continue;
        if (!item.target->empty() && *item.target != *item.source) {
            return malformed(std::string("样本声明了冲突的") + item.label);
        }
        *item.target = *item.source;
    }

    if (candidate.readoutTime.has_value()) {
        if (Status status = mergeScalar(destination.readoutTime,
                                        *candidate.readoutTime, "读出时间");
            !status) {
            return status;
        }
    }
    if (candidate.sensorDirection.has_value()) {
        if (Status status = mergeScalar(destination.sensorDirection,
                                        *candidate.sensorDirection, "读出方向");
            !status) {
            return status;
        }
    }
    if (candidate.imuSamplingRate.has_value()) {
        if (Status status = mergeScalar(destination.imuSamplingRate,
                                        *candidate.imuSamplingRate,
                                        "IMU 采样率");
            !status) {
            return status;
        }
    }
    if (candidate.itdValue.has_value()) {
        if (Status status =
                mergeScalar(destination.itdValue, *candidate.itdValue, "ITD");
            !status) {
            return status;
        }
    }
    if (candidate.lroValue.has_value()) {
        if (Status status =
                mergeScalar(destination.lroValue, *candidate.lroValue, "LRO");
            !status) {
            return status;
        }
    }
    // 帧率与分辨率直接覆盖，与解析时一致。
    if (candidate.sensorFrameRate.has_value()) {
        destination.sensorFrameRate = candidate.sensorFrameRate;
    }
    if (candidate.sensorWidth.has_value()) {
        destination.sensorWidth = candidate.sensorWidth;
    }
    if (candidate.sensorHeight.has_value()) {
        destination.sensorHeight = candidate.sensorHeight;
    }
    return success();
}

Result<SampleContents> parseProductSample(std::span<const std::uint8_t> sample,
                                          const MetadataSchema* schema,
                                          std::size_t track,
                                          std::size_t sample_index) {
    Result<std::vector<Field>> product = wire::decodeFields(sample);
    if (!product) return std::move(product).error();

    SampleContents out;
    for (const Field& field : product.value()) {
        if (field.number != 1 || field.type != WireType::lengthDelimited) {
            continue;
        }
        if (Status status = parseClip(
                std::span<const std::uint8_t>(field.bytes, field.size), schema,
                out.clip);
            !status) {
            return std::move(status).error();
        }
    }

    for (const Field& field : product.value()) {
        if (field.number != 3 || field.type != WireType::lengthDelimited) {
            continue;
        }
        ImuFrame frame;
        frame.metadataTrack = track;
        frame.metadataSample = sample_index;
        const std::span<const std::uint8_t> payload(field.bytes, field.size);
        Status status = schema != nullptr
                            ? parseFrameKnown(payload, *schema, frame)
                            : parseFrameInferred(payload, frame);
        if (!status) return std::move(status).error();

        if (frame.sensorTemperature.has_value()) {
            out.temperatureFrames.push_back({frame.frameSequence,
                                             frame.frameTimestamp,
                                             frame.streamId, track,
                                             sample_index,
                                             *frame.sensorTemperature});
        }
        // 曝光记录要求帧头也在：没有帧头就无法把它挂到时间轴上。
        if (frame.frameHeaderPresent && frame.exposureTimePresent) {
            out.exposureFrames.push_back({frame.frameSequence,
                                          frame.frameTimestamp, frame.streamId,
                                          track, sample_index,
                                          frame.exposureTime});
        }
        // 没有任何姿态的帧不保留。
        if (attitudeScore(frame) != 0) {
            out.imuFrames.push_back(std::move(frame));
        }
    }
    return out;
}

}  // namespace pano::cameras::dji
