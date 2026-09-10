// 迁移等价性：新的容器层 + 线格式解码 + 机型 schema 与旧的 video_metadata
// 在同一批合成文件上给出同一个结论。
//
// 这三层各自的契约测试证明它们"自己是对的"；这里证明**接起来之后与旧实现
// 一致**。三层里任何一层的偏差都会在这里显现：容器层找错样本、线格式切错
// 字段、schema 认错机型，最终的 product_schema 就不一样。
//
// 用例故意包含旧实现会拒绝的输入。等价性不只是"都成功时结果相同"，还包括
// "都失败" ——只比成功路径会放过一个把损坏数据当合法数据吃下去的实现。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/video_metadata.hpp"
#include "pano/cameras/dji/factory_calibration.hpp"
#include "pano/cameras/dji/metadata_schema.hpp"
#include "pano/containers/isobmff/reader.hpp"

namespace {

int failures = 0;
int calibrationsCompared = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace isobmff = pano::containers::isobmff;
namespace dji = pano::cameras::dji;

void appendBe32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value >> 24));
    out.push_back(static_cast<std::uint8_t>(value >> 16));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
    out.push_back(static_cast<std::uint8_t>(value));
}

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

std::vector<std::uint8_t> box(const char (&type)[5],
                              const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> out;
    appendBe32(out, static_cast<std::uint32_t>(payload.size() + 8));
    for (unsigned index = 0; index < 4; ++index) {
        out.push_back(static_cast<std::uint8_t>(type[index]));
    }
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// ProductMeta { clip[1] { header[1] { protoFilename[1] } } }
std::vector<std::uint8_t> makeProductMeta(const std::string& filename) {
    std::vector<std::uint8_t> header;
    if (!filename.empty()) {
        appendBytesField(header, 1,
                         std::vector<std::uint8_t>(filename.begin(),
                                                   filename.end()));
    }
    std::vector<std::uint8_t> clip;
    appendBytesField(clip, 1, header);
    std::vector<std::uint8_t> product;
    appendBytesField(product, 1, clip);
    return product;
}

// 一个带 djmd 轨道的最小 MP4：ftyp / mdat / moov，样本表用 stsz+stsc+stco。
std::vector<std::uint8_t> makeMp4(
    const std::vector<std::vector<std::uint8_t>>& samples,
    const char (&entryType)[5]) {
    std::vector<std::uint8_t> ftypPayload{'i', 's', 'o', 'm', 0, 0, 0, 0,
                                          'i', 's', 'o', 'm'};
    const std::vector<std::uint8_t> ftyp = box("ftyp", ftypPayload);
    std::vector<std::uint8_t> mdatPayload;
    for (const std::vector<std::uint8_t>& sample : samples) {
        mdatPayload.insert(mdatPayload.end(), sample.begin(), sample.end());
    }
    const std::vector<std::uint8_t> mdat = box("mdat", mdatPayload);

    std::vector<std::uint8_t> stsd(4, 0);
    appendBe32(stsd, 1);
    appendBe32(stsd, 8);
    for (unsigned index = 0; index < 4; ++index) {
        stsd.push_back(static_cast<std::uint8_t>(entryType[index]));
    }

    std::vector<std::uint8_t> stsz(4, 0);
    appendBe32(stsz, 0);
    appendBe32(stsz, static_cast<std::uint32_t>(samples.size()));
    for (const std::vector<std::uint8_t>& sample : samples) {
        appendBe32(stsz, static_cast<std::uint32_t>(sample.size()));
    }

    std::vector<std::uint8_t> stsc(4, 0);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);

    std::vector<std::uint8_t> stco(4, 0);
    appendBe32(stco, static_cast<std::uint32_t>(samples.size()));
    auto chunkOffset = static_cast<std::uint32_t>(ftyp.size() + 8U);
    for (const std::vector<std::uint8_t>& sample : samples) {
        appendBe32(stco, chunkOffset);
        chunkOffset += static_cast<std::uint32_t>(sample.size());
    }

    std::vector<std::uint8_t> stbl;
    for (const std::vector<std::uint8_t>& child :
         {box("stsd", stsd), box("stsz", stsz), box("stsc", stsc),
          box("stco", stco)}) {
        stbl.insert(stbl.end(), child.begin(), child.end());
    }
    const std::vector<std::uint8_t> moov = box(
        "moov",
        box("trak", box("mdia", box("minf", box("stbl", stbl)))));

    std::vector<std::uint8_t> output;
    output.insert(output.end(), ftyp.begin(), ftyp.end());
    output.insert(output.end(), mdat.begin(), mdat.end());
    output.insert(output.end(), moov.begin(), moov.end());
    return output;
}

// 用新的三层重做旧实现在 product_schema 上做的事。
struct Rebuilt {
    bool ok = false;
    std::string schema;
    std::size_t sampleCount = 0;
    std::size_t trackCount = 0;
};

Rebuilt rebuild(const std::vector<std::uint8_t>& mp4) {
    Rebuilt out;
    const isobmff::MemorySource source(mp4.data(), mp4.size());
    const std::uint32_t accepted[] = {
        isobmff::fourcc('d', 'j', 'm', 'd'),
        isobmff::fourcc('x', 't', 'm', 'd'),
    };
    auto index = isobmff::findSamples(source, accepted, 2);
    if (!index) return out;
    const isobmff::SampleIndex value = std::move(index).value();
    out.sampleCount = value.samples.size();
    out.trackCount = value.trackCount;

    for (const isobmff::SampleReference& reference : value.samples) {
        auto bytes = isobmff::readSample(source, reference);
        if (!bytes) return out;
        const std::vector<std::uint8_t> sample = std::move(bytes).value();
        auto candidate = dji::discoverSchema(sample);
        if (!candidate) return out;
        const std::string name = std::move(candidate).value();
        if (name.empty()) continue;
        // 旧实现在两条轨道声明不同机型时拒绝整份文件。
        if (!out.schema.empty() && out.schema != name) return out;
        out.schema = name;
    }
    out.ok = true;
    return out;
}

void compare(const std::vector<std::uint8_t>& mp4, const char* label) {
    auto legacy = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    const Rebuilt migrated = rebuild(mp4);
    if (static_cast<bool>(legacy) != migrated.ok) {
        note(label);
        return;
    }
    if (!legacy) return;
    const panostitchkit::DjiVideoMetadata& value = legacy.value();
    if (value.product_schema != migrated.schema ||
        value.metadata_sample_count != migrated.sampleCount ||
        value.metadata_track_count != migrated.trackCount) {
        note(label);
    }
}

void appendFixed32(std::vector<std::uint8_t>& out, std::uint32_t number,
                   float value) {
    appendVarint(out, (static_cast<std::uint64_t>(number) << 3U) | 5U);
    std::uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    for (unsigned index = 0; index < 4; ++index) {
        out.push_back(static_cast<std::uint8_t>(raw >> (index * 8U)));
    }
}

void appendVarintField(std::vector<std::uint8_t>& out, std::uint32_t number,
                       std::uint64_t value) {
    appendVarint(out, static_cast<std::uint64_t>(number) << 3U);
    appendVarint(out, value);
}

void appendPackedFloats(std::vector<std::uint8_t>& out, std::uint32_t number,
                        const std::vector<float>& values) {
    std::vector<std::uint8_t> payload;
    for (float value : values) {
        std::uint32_t raw = 0;
        std::memcpy(&raw, &value, sizeof(raw));
        for (unsigned index = 0; index < 4; ++index) {
            payload.push_back(static_cast<std::uint8_t>(raw >> (index * 8U)));
        }
    }
    appendBytesField(out, number, payload);
}

// 一路 DewarpParams。variant 控制走新写法还是旧写法，以及带不带可选项。
std::vector<std::uint8_t> makeDewarp(float seed, unsigned variant) {
    std::vector<std::uint8_t> out;
    appendFixed32(out, 1, 1200.5F + seed);
    appendFixed32(out, 2, 1201.25F + seed);
    appendFixed32(out, 3, 960.0F + seed);
    appendFixed32(out, 4, 540.0F + seed);
    // 径向系数分两段。variant 2 刻意跳过中间几项，验证计数覆盖的是
    // 最后一个出现的项，而不是连续非零的前缀。
    const std::uint32_t radialFields[] = {5, 6, 7, 8, 15, 16, 17, 18, 19};
    for (unsigned index = 0; index < 9; ++index) {
        if (variant == 2 && index > 1 && index < 7) continue;
        appendFixed32(out, radialFields[index],
                      0.001F * static_cast<float>(index + 1) + seed);
    }
    if (variant != 3) appendFixed32(out, 9, 0.75F + seed);
    appendFixed32(out, 10, 1920.0F);
    appendFixed32(out, 11, 1080.0F);
    appendFixed32(out, 12, 0.5F + seed);
    appendFixed32(out, 13, -0.25F + seed);
    appendFixed32(out, 14, 0.125F + seed);
    appendFixed32(out, 24, 2.0F);
    appendFixed32(out, 25, 41.7F);
    appendFixed32(out, 31, 0.002F);
    appendVarintField(out, 29, 1);
    appendVarintField(out, 30, variant % 2);

    if (variant == 0) {
        // 旧写法：p 数组与 packed q。
        appendPackedFloats(out, 20, {0.01F, -0.02F});
        appendPackedFloats(out, 21, {0.9F, 0.1F, 0.2F, 0.3F});
    } else {
        appendPackedFloats(out, 27, {0.03F, -0.04F});
        // 新写法：嵌套的 wxyz message。同时保留旧的 packed q，
        // 验证新的确实覆盖旧的。
        appendPackedFloats(out, 21, {0.9F, 0.1F, 0.2F, 0.3F});
        std::vector<std::uint8_t> quaternion;
        appendFixed32(quaternion, 1, 0.5F);
        appendFixed32(quaternion, 2, 0.5F);
        appendFixed32(quaternion, 3, 0.5F);
        appendFixed32(quaternion, 4, 0.5F);
        appendBytesField(out, 28, quaternion);
        std::vector<std::uint8_t> imu;
        appendFixed32(imu, 1, 1.0F);
        appendFixed32(imu, 2, 0.0F);
        appendFixed32(imu, 3, 0.0F);
        appendFixed32(imu, 4, 0.0F);
        appendBytesField(out, 26, imu);
    }
    appendPackedFloats(out, 22, {1.0F, 2.0F, 3.0F});
    appendPackedFloats(out, 23, {4.0F, 5.0F, 6.0F});
    return out;
}

// ProductMeta 里同时带 clip header 与 StreamMeta 的标定。
std::vector<std::uint8_t> makeProductMetaWithCalibration(
    const std::string& filename, std::uint32_t panoField, unsigned variant) {
    std::vector<std::uint8_t> header;
    appendBytesField(header, 1,
                     std::vector<std::uint8_t>(filename.begin(),
                                               filename.end()));
    std::vector<std::uint8_t> clip;
    appendBytesField(clip, 1, header);

    std::vector<std::uint8_t> pano;
    appendBytesField(pano, 1, makeDewarp(1.0F, variant));
    appendBytesField(pano, 2, makeDewarp(0.0F, variant));
    std::vector<std::uint8_t> stream;
    appendBytesField(stream, panoField, pano);

    std::vector<std::uint8_t> product;
    appendBytesField(product, 1, clip);
    appendBytesField(product, 2, stream);
    return product;
}

bool sameLens(const panostitchkit::FactoryLensCalibration& a,
              const dji::FactoryLensCalibration& b) {
    if (a.fx != b.fx || a.fy != b.fy || a.cx != b.cx || a.cy != b.cy ||
        a.xi != b.xi) {
        return false;
    }
    if (a.radial_count != b.radialCount ||
        a.tangential_count != b.tangentialCount) {
        return false;
    }
    for (std::size_t index = 0; index < a.radial.size(); ++index) {
        if (a.radial[index] != b.radial[index]) return false;
    }
    for (std::size_t index = 0; index < a.tangential.size(); ++index) {
        if (a.tangential[index] != b.tangential[index]) return false;
    }
    if (a.image_width != b.imageWidth || a.image_height != b.imageHeight) {
        return false;
    }
    if (a.yaw != b.yaw || a.pitch != b.pitch || a.roll != b.roll) return false;
    if (a.camera_extrinsic.x != b.cameraExtrinsic.x ||
        a.camera_extrinsic.y != b.cameraExtrinsic.y ||
        a.camera_extrinsic.z != b.cameraExtrinsic.z ||
        a.camera_extrinsic.w != b.cameraExtrinsic.w) {
        return false;
    }
    if (a.camera_imu_extrinsic.x != b.cameraImuExtrinsic.x ||
        a.camera_imu_extrinsic.y != b.cameraImuExtrinsic.y ||
        a.camera_imu_extrinsic.z != b.cameraImuExtrinsic.z ||
        a.camera_imu_extrinsic.w != b.cameraImuExtrinsic.w) {
        return false;
    }
    for (std::size_t index = 0; index < a.coefficients_168.size(); ++index) {
        if (a.coefficients_168[index] != b.occlusionX[index]) return false;
        if (a.coefficients_1d8[index] != b.occlusionY[index]) return false;
    }
    return a.camera_imu_calibration_enabled == b.cameraImuCalibrationEnabled &&
           a.temperature_compensation_enabled ==
               b.temperatureCompensationEnabled &&
           a.temperature_compensation_k == b.temperatureCompensationK &&
           a.calibration_temperature == b.calibrationTemperature;
}

void compareCalibration(const std::string& filename, const std::string& schema,
                        std::uint32_t panoField, unsigned variant,
                        const char* label) {
    const std::vector<std::uint8_t> sample =
        makeProductMetaWithCalibration(filename, panoField, variant);
    const std::vector<std::uint8_t> mp4 = makeMp4({sample}, "djmd");

    auto legacy = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    auto migrated = dji::parsePanoramaCalibration(sample, schema);
    if (!legacy || !migrated) {
        note(label);
        return;
    }
    const panostitchkit::DjiVideoMetadata& value = legacy.value();
    const std::optional<dji::PanoramaCalibration> other =
        std::move(migrated).value();
    if (value.calibration.has_value() != other.has_value()) {
        note(label);
        return;
    }
    // 两侧都是 nullopt 时比较是恒真的。数一下真正看过标定的次数。
    if (!other.has_value()) return;
    ++calibrationsCompared;
    if (!sameLens(value.calibration->master, other->master) ||
        !sameLens(value.calibration->slave, other->slave)) {
        note(label);
        return;
    }
    if (value.calibration_lens_model.value_or(-1.0F) != other->lensModel) {
        note(label);
    }
}

}  // namespace

int main() {
    // 认得出的机型、认不出的机型、以及完全没有文件名。
    const char* filenames[] = {
        "dvtm_oqb101.proto", "dvtm_oq101.proto", "dvtm_oq102.proto",
        "dvtm_wab530.proto", "dvtm_assemble.proto", "DVTM_OQ102.PROTO",
        "dvtm_unknown.proto", "",
    };
    for (const char* filename : filenames) {
        compare(makeMp4({makeProductMeta(filename)}, "djmd"), filename);
    }

    // 多个样本：容器层必须把它们都找出来，schema 只认第一个非空的。
    compare(makeMp4({makeProductMeta("dvtm_oq102.proto"),
                     makeProductMeta(""),
                     makeProductMeta("dvtm_oq102.proto")},
                    "djmd"),
            "multiple samples");

    // 两个样本声明不同机型：两侧都必须拒绝。
    compare(makeMp4({makeProductMeta("dvtm_oq101.proto"),
                     makeProductMeta("dvtm_oq102.proto")},
                    "djmd"),
            "conflicting schemas");

    // xtmd 轨道同样被接受。
    compare(makeMp4({makeProductMeta("dvtm_oq102.proto")}, "xtmd"), "xtmd");

    // 非元数据轨道：两侧都该说"没有目标轨道"。
    compare(makeMp4({makeProductMeta("dvtm_oq102.proto")}, "vide"), "vide");

    // 截断的文件与损坏的样本内容。
    std::vector<std::uint8_t> truncated =
        makeMp4({makeProductMeta("dvtm_oq102.proto")}, "djmd");
    truncated.resize(truncated.size() / 2);
    compare(truncated, "truncated file");

    std::vector<std::uint8_t> badSample;
    appendVarint(badSample, (1U << 3U) | 2U);
    appendVarint(badSample, 200);
    badSample.push_back('x');
    compare(makeMp4({badSample}, "djmd"), "malformed sample");

    // 出厂标定：两种 pano_dewarp_params 字段位置 × 四种写法变体。
    compareCalibration("dvtm_oq101.proto", "oq101", 6, 0, "calib oq101 f6 v0");
    compareCalibration("dvtm_oq101.proto", "oq101", 5, 1, "calib oq101 f5 v1");
    compareCalibration("dvtm_oqb101.proto", "oqb101", 5, 1,
                       "calib oqb101 f5 v1");
    compareCalibration("dvtm_oqb101.proto", "oqb101", 6, 2,
                       "calib oqb101 f6 v2");
    compareCalibration("dvtm_oq102.proto", "oq102", 5, 2, "calib oq102 f5 v2");
    compareCalibration("dvtm_oq102.proto", "oq102", 5, 3, "calib oq102 f5 v3");

    // 六组标定用例必须都真的解出了标定；两侧同为"没有标定"时上面的比较
    // 是恒真的，那样这一批就等于没测。
    if (calibrationsCompared != 6) {
        std::cerr << "calibration comparisons: " << calibrationsCompared
                  << " of 6\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "video metadata migration equivalence ok\n";
    return 0;
}
