#include "pano/cameras/dji/metadata_schema.hpp"

#include <algorithm>
#include <array>
#include <vector>

#include "pano/core/wire.hpp"

namespace pano::cameras::dji {
namespace {

// 顺序即匹配优先级：子串包含匹配，所以更长的名字必须排在它的前缀之前。
// 目前表里没有互为前缀的名字，但新增时要守住这条。
constexpr std::array<std::string_view, 15> kNames = {
    "acb202", "acb203", "acb204", "hgb212",   "oq101",
    "oqb101", "oq102",  "wab140", "wab234",   "wab341",
    "wab520", "wab521", "wab530", "wmb261",   "assemble",
};

// 字段布局。0 表示该机型没有这个字段。
constexpr MetadataSchema kSchemas[] = {
    {"acb203", 3, 2, AttitudeKind::single, 0, 0, 4, 10, 11, 0, 0, 0},
    {"acb204", 3, 2, AttitudeKind::single, 0, 3, 4, 10, 11, 12, 13, 0},
    // Osmo 360 的 2.0.x ProductMeta 把文件名从 dvtm_oqb101.proto 改成了
    // dvtm_oq101.proto，但 clip/frame 的 wire 字段仍与 OQB101 相同。
    // 这条布局已用 DJI Studio 1.1.45 读过的真实双 djmd 轨素材逐字段核对。
    {"oq101", 3, 2, AttitudeKind::multi, 0, 3, 4, 10, 11, 12, 13, 14},
    {"oqb101", 3, 2, AttitudeKind::multi, 0, 3, 4, 10, 11, 12, 13, 14},
    // OQ102 2.1.6：clip 计时字段整体挪到 8..12；逐帧的 IMU 与曝光仍是
    // 普通双鱼眼布局。
    {"oq102", 3, 2, AttitudeKind::multi, 0, 3, 4, 8, 9, 10, 11, 12},
    {"wab341", 5, 2, AttitudeKind::single, 0, 3, 10, 0, 0, 0, 0, 0},
    {"wab520", 3, 2, AttitudeKind::single, 0, 0, 4, 10, 11, 12, 13, 0},
    {"wab521", 3, 2, AttitudeKind::single, 0, 0, 4, 10, 11, 12, 13, 0},
    {"wab530", 3, 2, AttitudeKind::multi, 4, 3, 4, 8, 9, 10, 11, 12},
    {"assemble", 5, 2, AttitudeKind::single, 0, 3, 4, 10, 11, 12, 13, 15},
};

char lower(char value) noexcept {
    return value >= 'A' && value <= 'Z'
               ? static_cast<char>(value - 'A' + 'a')
               : value;
}

}  // namespace

std::span<const std::string_view> knownSchemaNames() noexcept {
    return std::span<const std::string_view>(kNames.data(), kNames.size());
}

std::string schemaFromProtoFilename(std::string_view filename) {
    std::string normalized(filename);
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   lower);
    for (std::string_view name : kNames) {
        if (normalized.find(name) != std::string::npos) {
            return std::string(name);
        }
    }
    return {};
}

const MetadataSchema* schemaFor(std::string_view name) {
    const auto found = std::find_if(
        std::begin(kSchemas), std::end(kSchemas),
        [name](const MetadataSchema& schema) { return schema.name == name; });
    return found == std::end(kSchemas) ? nullptr : &*found;
}

Result<std::string> discoverSchema(std::span<const std::uint8_t> productMeta) {
    Result<std::vector<wire::Field>> product = wire::decodeFields(productMeta);
    if (!product) return std::move(product).error();

    for (const wire::Field& clipField : product.value()) {
        // ProductMeta.clip 是字段 1，可重复。
        if (clipField.number != 1 ||
            clipField.type != wire::WireType::lengthDelimited) {
            continue;
        }
        Result<std::vector<wire::Field>> clip = wire::decodeFields(
            std::span<const std::uint8_t>(clipField.bytes, clipField.size));
        if (!clip) return std::move(clip).error();

        const wire::Field* headerField = wire::firstField(
            clip.value(), 1, wire::WireType::lengthDelimited);
        if (headerField == nullptr) continue;
        Result<std::vector<wire::Field>> header = wire::decodeFields(
            std::span<const std::uint8_t>(headerField->bytes,
                                          headerField->size));
        if (!header) return std::move(header).error();

        const wire::Field* filename = wire::firstField(
            header.value(), 1, wire::WireType::lengthDelimited);
        if (filename == nullptr) continue;
        std::string candidate = schemaFromProtoFilename(std::string_view(
            reinterpret_cast<const char*>(filename->bytes), filename->size));
        // 第一个认得出的就采用。同一份流里出现两种机型名不是本项目见过的
        // 情况；真出现了，取第一个与参考实现一致。
        if (!candidate.empty()) return candidate;
    }
    return std::string{};
}

}  // namespace pano::cameras::dji
