// djmd 机型 schema 的契约测试。
//
// 这张表决定"字段 10 是采样率还是 ITD"。认错机型不会让解析失败，会让
// 每一个字段都被读成别的东西——时间轴、快门角、传感器分辨率一起错位，
// 而流本身完全合法。所以这里逐条钉住表的内容，不只是"能查到"。

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "pano/cameras/dji/metadata_schema.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';              \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;
using namespace pano::cameras::dji;

void appendVarint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80U) {
        out.push_back(static_cast<std::uint8_t>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

void appendBytesField(std::vector<std::uint8_t>& out, std::uint32_t number,
                      const std::vector<std::uint8_t>& payload) {
    appendVarint(out, (static_cast<std::uint64_t>(number) << 3U) | 2U);
    appendVarint(out, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
}

std::vector<std::uint8_t> asBytes(const std::string& text) {
    return std::vector<std::uint8_t>(text.begin(), text.end());
}

// ProductMeta { clip[1] { header[1] { protoFilename[1] } } }
std::vector<std::uint8_t> makeProductMeta(const std::string& filename,
                                          bool withHeader = true,
                                          bool withClip = true) {
    std::vector<std::uint8_t> header;
    if (!filename.empty()) appendBytesField(header, 1, asBytes(filename));
    std::vector<std::uint8_t> clip;
    if (withHeader) appendBytesField(clip, 1, header);
    std::vector<std::uint8_t> product;
    if (withClip) appendBytesField(product, 1, clip);
    return product;
}

void testFilenameRecognition() {
    CHECK(schemaFromProtoFilename("dvtm_oqb101.proto") == "oqb101");
    CHECK(schemaFromProtoFilename("dvtm_oq102.proto") == "oq102");
    // 大小写不敏感：文件名是外部数据，不保证小写。
    CHECK(schemaFromProtoFilename("DVTM_OQ102.PROTO") == "oq102");
    CHECK(schemaFromProtoFilename("dvtm_assemble.proto") == "assemble");
    // 认不出来返回空，不猜。
    CHECK(schemaFromProtoFilename("dvtm_unknown.proto").empty());
    CHECK(schemaFromProtoFilename("").empty());
    // 表里每个名字都必须能被自己认出来——新增一条却忘了排序时会响。
    for (std::string_view name : knownSchemaNames()) {
        CHECK(schemaFromProtoFilename(std::string("dvtm_") +
                                      std::string(name) + ".proto") == name);
    }
}

void testFieldLayoutsAreDistinct() {
    // OQ101 与 OQB101 是同一套布局，只是文件名改了。
    const MetadataSchema* oq101 = schemaFor("oq101");
    const MetadataSchema* oqb101 = schemaFor("oqb101");
    CHECK(oq101 != nullptr && oqb101 != nullptr);
    if (oq101 == nullptr || oqb101 == nullptr) return;
    CHECK(oq101->clipSamplingField == oqb101->clipSamplingField);
    CHECK(oq101->clipSensorResolutionField ==
          oqb101->clipSensorResolutionField);

    // OQ102 的 clip 计时字段整体挪了位置。这条差异是本项目区分两个机型的
    // 主要依据，写错会让整条时间轴读到别的字段上。
    const MetadataSchema* oq102 = schemaFor("oq102");
    CHECK(oq102 != nullptr);
    if (oq102 == nullptr) return;
    CHECK(oq101->clipSamplingField == 10);
    CHECK(oq102->clipSamplingField == 8);
    CHECK(oq101->clipSensorFpsField == 11);
    CHECK(oq102->clipSensorFpsField == 9);
    CHECK(oq101->clipItdField == 12);
    CHECK(oq102->clipItdField == 10);
    CHECK(oq101->clipLroField == 13);
    CHECK(oq102->clipLroField == 11);
    CHECK(oq101->clipSensorResolutionField == 14);
    CHECK(oq102->clipSensorResolutionField == 12);
    // 逐帧的 IMU 与曝光布局两者相同。
    CHECK(oq101->imuFrameField == oq102->imuFrameField);
    CHECK(oq101->cameraExposureField == oq102->cameraExposureField);

    // WAB341 的 IMU 帧在 5，曝光在 10，且没有 clip 计时。
    const MetadataSchema* wab341 = schemaFor("wab341");
    CHECK(wab341 != nullptr);
    if (wab341 != nullptr) {
        CHECK(wab341->imuFrameField == 5);
        CHECK(wab341->cameraExposureField == 10);
        CHECK(wab341->clipSamplingField == 0);
    }

    // WAB530 是唯一一个 multi 且带独立 single 字段的机型。
    const MetadataSchema* wab530 = schemaFor("wab530");
    CHECK(wab530 != nullptr);
    if (wab530 != nullptr) {
        CHECK(wab530->primaryKind == AttitudeKind::multi);
        CHECK(wab530->singleAttitudeField == 4);
    }
}

void testNameWithoutLayoutIsNotAnError() {
    // 名字认得出、布局没收录是正常状态：那意味着这台设备的元数据本项目
    // 还读不了，而不是数据坏了。
    CHECK(schemaFromProtoFilename("dvtm_acb202.proto") == "acb202");
    CHECK(schemaFor("acb202") == nullptr);
    CHECK(schemaFor("wmb261") == nullptr);
    CHECK(schemaFor("") == nullptr);
    CHECK(schemaFor("nonexistent") == nullptr);
}

void testDiscoverySkipsClipsWithoutHeaders() {
    auto found = discoverSchema(makeProductMeta("dvtm_oq102.proto"));
    CHECK(static_cast<bool>(found));
    if (found) CHECK(std::move(found).value() == "oq102");

    // 没有 header 的 clip 是合法的（只带 IMU 的补充轨道），认不出机型
    // 而已，不是错误。
    auto noHeader = discoverSchema(makeProductMeta("", false));
    CHECK(static_cast<bool>(noHeader));
    if (noHeader) CHECK(std::move(noHeader).value().empty());

    auto noFilename = discoverSchema(makeProductMeta(""));
    CHECK(static_cast<bool>(noFilename));
    if (noFilename) CHECK(std::move(noFilename).value().empty());

    auto noClip = discoverSchema(makeProductMeta("dvtm_oq102.proto", true,
                                                 false));
    CHECK(static_cast<bool>(noClip));
    if (noClip) CHECK(std::move(noClip).value().empty());

    // 空输入同样不是错误。
    auto empty = discoverSchema(std::span<const std::uint8_t>{});
    CHECK(static_cast<bool>(empty));
    if (empty) CHECK(std::move(empty).value().empty());
}

void testMalformedProductMetaIsRejected() {
    // 截断的变长字段：这是真正的格式错误，必须报错而不是当作"认不出"。
    std::vector<std::uint8_t> truncated;
    appendVarint(truncated, (1U << 3U) | 2U);
    appendVarint(truncated, 40);
    truncated.push_back('x');
    CHECK(!discoverSchema(truncated));

    // 内层 clip 损坏也要报错，而不是跳过这个 clip。
    std::vector<std::uint8_t> badClip;
    appendVarint(badClip, (1U << 3U) | 2U);
    appendVarint(badClip, 20);
    CHECK(!discoverSchema(badClip));
}

}  // namespace

int main() {
    testFilenameRecognition();
    testFieldLayoutsAreDistinct();
    testNameWithoutLayoutIsNotAnError();
    testDiscoverySkipsClipsWithoutHeaders();
    testMalformedProductMetaIsRejected();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "dji metadata schema contract ok\n";
    return 0;
}
