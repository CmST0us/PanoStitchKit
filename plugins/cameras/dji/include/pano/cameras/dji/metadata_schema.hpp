#pragma once

// djmd 元数据的机型 schema。
//
// DJI 的每个产品用同一套 protobuf 线格式，但**字段号的含义按机型不同**：
// OQ102 的 clip 计时字段从 10..14 挪到了 8..12，WAB341 的 IMU 帧在字段 5
// 而不是 3。字段号是唯一能区分它们的东西——线格式本身不携带名字。
//
// 所以这张表是这个插件存在的理由：机型语义在这里转换一次，之后整条链路
// 只见字段的含义，不见机型。
//
// schema 名从 clip header 里的 proto 文件名认出来。这是 DJI 自己写进
// 流里的，比任何启发式都可靠——但它是**外部数据**，认不出来时返回空，
// 不猜。

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "pano/core/result.hpp"

namespace pano::cameras::dji {

// 姿态在流里的组织方式。
enum class AttitudeKind : std::uint8_t {
    // 没有姿态字段。
    none,
    // 单个姿态消息。
    single,
    // 每帧多条候选姿态，按可信度择一。
    multi,
};

// 一个机型的字段号布局。0 表示这个机型没有该字段。
struct MetadataSchema {
    std::string_view name;
    std::uint32_t imuFrameField = 0;
    std::uint32_t primaryAttitudeField = 0;
    AttitudeKind primaryKind = AttitudeKind::none;
    std::uint32_t singleAttitudeField = 0;
    std::uint32_t vsyncField = 0;
    std::uint32_t cameraExposureField = 0;
    std::uint32_t clipSamplingField = 0;
    std::uint32_t clipSensorFpsField = 0;
    std::uint32_t clipItdField = 0;
    std::uint32_t clipLroField = 0;
    std::uint32_t clipSensorResolutionField = 0;
};

// 已知的 schema 名，按表中出现的顺序。文件名匹配用的是子串包含，
// 因此顺序会影响结果：更长的名字必须排在它的前缀之前。
std::span<const std::string_view> knownSchemaNames() noexcept;

// 从 proto 文件名认 schema。大小写不敏感，认不出来返回空串。
std::string schemaFromProtoFilename(std::string_view filename);

// 找到该机型的字段布局；没有该机型时返回 nullptr。
// 注意：有 schema 名不等于有布局——名字认得出、布局没收录是正常状态，
// 那意味着这台设备的元数据本项目还读不了，而不是数据坏了。
const MetadataSchema* schemaFor(std::string_view name);

// 从 ProductMeta 的字节流里认 schema。
//
// 路径是 ProductMeta.clip[*].header.protoFilename。找不到时返回空串而不是
// 报错：没有 header 的流是合法的（比如只带 IMU 的补充轨道），只是认不出
// 机型。真正的格式错误才返回错误。
Result<std::string> discoverSchema(std::span<const std::uint8_t> productMeta);

}  // namespace pano::cameras::dji
