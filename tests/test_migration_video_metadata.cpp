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
#include "pano/cameras/dji/metadata_frames.hpp"
#include "pano/cameras/dji/temperature_timeline.hpp"
#include <limits>
#include "panostitchkit/math.hpp"
#include "pano/cameras/dji/quaternion.hpp"
#include "pano/cameras/dji/video_metadata.hpp"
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
        // **不能用"漂亮"的值。** 原来这里是 (0.5, 0.5, 0.5, 0.5)：平方和正好为
        // 1，`x * (1/len)` 与 `x / len` 得到同一个数，两种归一化实现分辨不出来。
        // 换成 (0.8, 0.5, 0.25, 0.125) 也不行——尾数都是 2 的幂，照样恒等。
        // 下面这组实测四个分量里有两个逐位不同；两种实现在一般输入上约 62% 不同。
        std::vector<std::uint8_t> quaternion;
        appendFixed32(quaternion, 1, 0.1234F);
        appendFixed32(quaternion, 2, 0.5678F);
        appendFixed32(quaternion, 3, 0.9012F);
        appendFixed32(quaternion, 4, 0.3456F);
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

// ---- 逐帧记录与片段常量 ----

// DeviceAttitude { timestamp[1], vsync[2], q[3]*, offset[4] }
std::vector<std::uint8_t> makeAttitude(std::uint32_t timestamp,
                                       unsigned quaternionCount,
                                       bool withOffset) {
    std::vector<std::uint8_t> out;
    appendVarintField(out, 1, timestamp);
    appendVarintField(out, 2, timestamp * 2);
    for (unsigned index = 0; index < quaternionCount; ++index) {
        std::vector<std::uint8_t> quaternion;
        const float base = 0.1F * static_cast<float>(index + 1);
        appendFixed32(quaternion, 1, 1.0F - base);
        appendFixed32(quaternion, 2, base);
        appendFixed32(quaternion, 3, base * 0.5F);
        appendFixed32(quaternion, 4, base * 0.25F);
        appendBytesField(out, 3, quaternion);
    }
    if (withOffset) appendFixed32(out, 4, 0.375F);
    return out;
}

struct FrameOptions {
    unsigned quaternionCount = 2;
    bool multi = true;
    bool withVsync = true;
    bool withExposure = true;
    bool packedExposure = false;
    bool withTemperature = true;
    // WAB530 把单独的融合姿态放在 IMU 字段 4，与多组姿态并存。
    bool withSingleAttitude = false;
    std::uint32_t imuField = 3;
    std::uint32_t exposureField = 4;
};

std::vector<std::uint8_t> makeFrame(std::uint64_t sequence,
                                    const FrameOptions& options) {
    std::vector<std::uint8_t> out;
    std::vector<std::uint8_t> header;
    appendVarintField(header, 1, sequence);
    appendVarintField(header, 2, sequence * 33367);
    appendVarintField(header, 3, sequence % 2);
    appendBytesField(out, 1, header);

    std::vector<std::uint8_t> camera;
    if (options.withExposure) {
        std::vector<std::uint8_t> exposure;
        if (options.packedExposure) {
            std::vector<std::uint8_t> packed;
            appendVarint(packed, 1000);
            appendVarint(packed, 1000000);
            appendVarint(packed, 7);
            appendBytesField(exposure, 1, packed);
        } else {
            appendVarintField(exposure, 1, 1000);
            appendVarintField(exposure, 1, 1000000);
        }
        appendBytesField(camera, options.exposureField, exposure);
    }
    if (options.withTemperature) {
        std::vector<std::uint8_t> temperature;
        appendFixed32(temperature, 1, 38.5F);
        appendBytesField(camera, 16, temperature);
    }
    if (!camera.empty()) appendBytesField(out, 2, camera);

    std::vector<std::uint8_t> imu;
    std::vector<std::uint8_t> device;
    appendFixed32(device, 5, 200.0F);
    appendVarintField(device, 6, sequence * 5000);
    appendBytesField(imu, 1, device);
    if (options.multi) {
        std::vector<std::uint8_t> multi;
        appendBytesField(multi, 1,
                         makeAttitude(static_cast<std::uint32_t>(sequence),
                                      options.quaternionCount, true));
        appendBytesField(multi, 2,
                         makeAttitude(static_cast<std::uint32_t>(sequence) - 1,
                                      options.quaternionCount, false));
        appendBytesField(multi, 3,
                         makeAttitude(static_cast<std::uint32_t>(sequence) + 1,
                                      options.quaternionCount, true));
        appendBytesField(imu, 2, multi);
    } else {
        appendBytesField(imu, 2,
                         makeAttitude(static_cast<std::uint32_t>(sequence),
                                      options.quaternionCount, true));
    }
    if (options.withSingleAttitude) {
        // 时间戳刻意与 multi_current 不同，这样"选了哪一个"是可观察的。
        appendBytesField(imu, 4,
                         makeAttitude(static_cast<std::uint32_t>(sequence) + 500,
                                      options.quaternionCount, true));
    }
    if (options.withVsync) {
        std::vector<std::uint8_t> vsync;
        appendVarintField(vsync, 1, sequence % 8);
        appendBytesField(imu, 3, vsync);
    }
    appendBytesField(out, options.imuField, imu);
    return out;
}

// ClipMeta { header[1], readout[4], direction[5], sampling[10], fps[11],
//            itd[12], lro[13], resolution[14] }
std::vector<std::uint8_t> makeClip(const std::string& filename,
                                   bool oq102Layout, bool emptyWrappers) {
    std::vector<std::uint8_t> header;
    appendBytesField(header, 1,
                     std::vector<std::uint8_t>(filename.begin(),
                                               filename.end()));
    const std::string library = "02.01.16";
    appendBytesField(header, 2,
                     std::vector<std::uint8_t>(library.begin(), library.end()));
    const std::string product = "02.00.03";
    appendBytesField(header, 3,
                     std::vector<std::uint8_t>(product.begin(), product.end()));
    const std::string name = "Osmo 360";
    appendBytesField(header, 10,
                     std::vector<std::uint8_t>(name.begin(), name.end()));

    std::vector<std::uint8_t> clip;
    appendBytesField(clip, 1, header);

    const auto wrapped = [&](std::uint32_t number, std::uint64_t value) {
        std::vector<std::uint8_t> nested;
        // 空 wrapper 走 proto3 的隐式 presence：外层在、内层缺。
        if (!emptyWrappers) appendVarintField(nested, 1, value);
        appendBytesField(clip, number, nested);
    };
    wrapped(4, 21500);
    wrapped(5, 3);
    const std::uint32_t sampling = oq102Layout ? 8 : 10;
    const std::uint32_t fps = oq102Layout ? 9 : 11;
    const std::uint32_t itd = oq102Layout ? 10 : 12;
    const std::uint32_t lro = oq102Layout ? 11 : 13;
    const std::uint32_t resolution = oq102Layout ? 12 : 14;
    wrapped(sampling, 1000);
    {
        std::vector<std::uint8_t> nested;
        if (!emptyWrappers) appendFixed32(nested, 1, 29.97F);
        appendBytesField(clip, fps, nested);
    }
    // ITD 在实机上是负值；低 32 位按有符号解释，直接截断会读成巨大正数。
    wrapped(itd, static_cast<std::uint64_t>(static_cast<std::uint32_t>(-275)));
    wrapped(lro, 12);
    {
        std::vector<std::uint8_t> nested;
        appendVarintField(nested, 1, 3840);
        appendVarintField(nested, 2, 3840);
        appendBytesField(clip, resolution, nested);
    }
    return clip;
}

std::vector<std::uint8_t> makeFullProductMeta(
    const std::string& filename, bool oq102Layout, bool emptyWrappers,
    const std::vector<FrameOptions>& frames) {
    std::vector<std::uint8_t> product;
    appendBytesField(product, 1,
                     makeClip(filename, oq102Layout, emptyWrappers));
    std::uint64_t sequence = 100;
    for (const FrameOptions& options : frames) {
        appendBytesField(product, 3, makeFrame(sequence++, options));
    }
    return product;
}

bool sameAttitude(const std::optional<panostitchkit::TimedVideoAttitude>& a,
                  const std::optional<dji::TimedAttitude>& b) {
    if (a.has_value() != b.has_value()) return false;
    if (!a.has_value()) return true;
    if (a->timestamp != b->timestamp || a->vsync != b->vsync ||
        a->offset != b->offset ||
        a->imu_to_world.size() != b->imuToWorld.size()) {
        return false;
    }
    for (std::size_t index = 0; index < a->imu_to_world.size(); ++index) {
        const auto& left = a->imu_to_world[index];
        const auto& right = b->imuToWorld[index];
        if (left.x != right.x || left.y != right.y || left.z != right.z ||
            left.w != right.w) {
            return false;
        }
    }
    return true;
}

bool sameFrame(const panostitchkit::VideoImuFrame& a, const dji::ImuFrame& b) {
    return a.frame_sequence == b.frameSequence &&
           a.frame_timestamp == b.frameTimestamp &&
           a.stream_id == b.streamId &&
           a.device_timestamp == b.deviceTimestamp &&
           a.device_frequency == b.deviceFrequency &&
           a.vsync_position == b.vsyncPosition &&
           a.exposure_time == b.exposureTime &&
           a.exposure_time_present == b.exposureTimePresent &&
           a.frame_header_present == b.frameHeaderPresent &&
           a.sensor_temperature == b.sensorTemperature &&
           a.metadata_track == b.metadataTrack &&
           a.metadata_sample == b.metadataSample &&
           sameAttitude(a.attitude_after_fusion, b.attitudeAfterFusion) &&
           sameAttitude(a.multi_current, b.multiCurrent) &&
           sameAttitude(a.multi_previous, b.multiPrevious) &&
           sameAttitude(a.multi_next, b.multiNext);
}

int framesCompared = 0;

void compareFrames(const std::string& filename, const std::string& schema,
                   bool oq102Layout, bool emptyWrappers,
                   const std::vector<FrameOptions>& frames, const char* label) {
    const std::vector<std::uint8_t> sample =
        makeFullProductMeta(filename, oq102Layout, emptyWrappers, frames);
    const std::vector<std::uint8_t> mp4 = makeMp4({sample}, "djmd");

    auto legacy = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    const dji::MetadataSchema* layout = dji::schemaFor(schema);
    auto migrated = dji::parseProductSample(sample, layout, 0, 0);
    if (!legacy || !migrated) {
        note(label);
        return;
    }
    const panostitchkit::DjiVideoMetadata& value = legacy.value();
    const dji::SampleContents contents = std::move(migrated).value();

    if (value.proto_file_name != contents.clip.protoFileName ||
        value.library_proto_version != contents.clip.libraryProtoVersion ||
        value.product_proto_version != contents.clip.productProtoVersion ||
        value.product_name != contents.clip.productName ||
        value.imu_sampling_rate != contents.clip.imuSamplingRate ||
        value.sensor_frame_rate != contents.clip.sensorFrameRate ||
        value.readout_time != contents.clip.readoutTime ||
        value.sensor_direction != contents.clip.sensorDirection ||
        value.itd_value != contents.clip.itdValue ||
        value.lro_value != contents.clip.lroValue ||
        value.sensor_width != contents.clip.sensorWidth ||
        value.sensor_height != contents.clip.sensorHeight) {
        note(label);
        return;
    }

    if (value.imu_frames.size() != contents.imuFrames.size() ||
        value.exposure_frames.size() != contents.exposureFrames.size() ||
        value.sensor_temperature_frames.size() !=
            contents.temperatureFrames.size()) {
        note(label);
        return;
    }
    for (std::size_t index = 0; index < value.imu_frames.size(); ++index) {
        if (!sameFrame(value.imu_frames[index], contents.imuFrames[index])) {
            note(label);
            return;
        }
        // 择一的顺序也要一致。同时存在 multi 与融合姿态时两者会选不同的
        // 那一个，而所有字段仍然逐一相等——只比字段发现不了。
        const auto* left = value.imu_frames[index].preferredAttitude();
        const auto* right = contents.imuFrames[index].preferredAttitude();
        if ((left == nullptr) != (right == nullptr)) {
            note(label);
            return;
        }
        if (left != nullptr &&
            (left->timestamp != right->timestamp ||
             left->imu_to_world.size() != right->imuToWorld.size())) {
            note(label);
            return;
        }
        ++framesCompared;
    }
    for (std::size_t index = 0; index < value.exposure_frames.size(); ++index) {
        const auto& a = value.exposure_frames[index];
        const auto& b = contents.exposureFrames[index];
        if (a.frame_sequence != b.frameSequence ||
            a.frame_timestamp != b.frameTimestamp ||
            a.stream_id != b.streamId || a.exposure_time != b.exposureTime) {
            note(label);
            return;
        }
    }
    for (std::size_t index = 0;
         index < value.sensor_temperature_frames.size(); ++index) {
        const auto& a = value.sensor_temperature_frames[index];
        const auto& b = contents.temperatureFrames[index];
        if (a.frame_sequence != b.frameSequence || a.value != b.value ||
            a.stream_id != b.streamId) {
            note(label);
            return;
        }
    }
}

int timelinesCompared = 0;

// 温度时间轴：温度记录自己不带时间戳，时间轴来自曝光记录，两者按序号
// 配对。数量不符时整条作废——这条正是最容易被"修好"成截断的地方。
void compareTemperatureTimeline(const std::vector<FrameOptions>& frames,
                                const char* label) {
    const std::vector<std::uint8_t> sample =
        makeFullProductMeta("dvtm_oqb101.proto", false, false, frames);
    const std::vector<std::uint8_t> mp4 = makeMp4({sample}, "djmd");

    auto legacy = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    auto parsed = dji::parseProductSample(sample, dji::schemaFor("oqb101"), 0, 0);
    if (!legacy || !parsed) {
        note(label);
        return;
    }
    const dji::SampleContents contents = std::move(parsed).value();
    auto legacyTimeline =
        panostitchkit::VideoTemperatureTimeline::fromMetadata(legacy.value(), 0);
    auto migratedTimeline = dji::TemperatureTimeline::build(
        contents.exposureFrames, contents.temperatureFrames, 0);
    if (!legacyTimeline || !migratedTimeline) {
        note(label);
        return;
    }
    const panostitchkit::VideoTemperatureTimeline a =
        std::move(legacyTimeline).value();
    const dji::TemperatureTimeline b = std::move(migratedTimeline).value();
    if (a.valid() != b.valid()) {
        note(label);
        return;
    }
    ++timelinesCompared;
    for (std::int64_t index = -2; index < 8; ++index) {
        if (a.atIndex(index) != b.atIndex(index)) {
            note(label);
            return;
        }
    }
    // 时间查询覆盖起点之前、区间内（含正中点，规则是取后一条）与末尾之后。
    for (std::int64_t time = -50; time <= 400; time += 5) {
        if (a.atTimeMilliseconds(time) != b.atTimeMilliseconds(time)) {
            note(label);
            return;
        }
    }
}

int wholeFilesCompared = 0;

// 组装层：整份文件走一遍，和旧的 parseDjiVideoMetadata 比全部字段。
// 前面几批分别验证了每一层；这一条验证串起来之后没有漏掉任何东西。
void compareWholeFile(const std::vector<std::uint8_t>& mp4, const char* label) {
    auto legacy = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    auto migrated = dji::parseVideoMetadata(mp4);
    if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
        note(label);
        return;
    }
    if (!legacy) return;
    const panostitchkit::DjiVideoMetadata& a = legacy.value();
    const dji::VideoMetadata b = std::move(migrated).value();

    if (a.product_schema != b.productSchema ||
        a.metadata_track_count != b.trackCount ||
        a.metadata_track_indices != b.trackIndices ||
        a.metadata_sample_count != b.sampleCount ||
        a.proto_file_name != b.clip.protoFileName ||
        a.library_proto_version != b.clip.libraryProtoVersion ||
        a.product_proto_version != b.clip.productProtoVersion ||
        a.product_name != b.clip.productName ||
        a.imu_sampling_rate != b.clip.imuSamplingRate ||
        a.sensor_frame_rate != b.clip.sensorFrameRate ||
        a.readout_time != b.clip.readoutTime ||
        a.sensor_direction != b.clip.sensorDirection ||
        a.itd_value != b.clip.itdValue || a.lro_value != b.clip.lroValue ||
        a.sensor_width != b.clip.sensorWidth ||
        a.sensor_height != b.clip.sensorHeight ||
        a.eis_itd_value != b.eisItdValue ||
        a.calibration_lens_model != b.calibrationLensModel ||
        a.calibration.has_value() != b.calibration.has_value()) {
        note(label);
        return;
    }
    if (a.calibration.has_value() &&
        (!sameLens(a.calibration->master, b.calibration->master) ||
         !sameLens(a.calibration->slave, b.calibration->slave))) {
        note(label);
        return;
    }
    if (a.imu_frames.size() != b.imuFrames.size() ||
        a.exposure_frames.size() != b.exposureFrames.size() ||
        a.sensor_temperature_frames.size() != b.temperatureFrames.size()) {
        note(label);
        return;
    }
    for (std::size_t index = 0; index < a.imu_frames.size(); ++index) {
        if (!sameFrame(a.imu_frames[index], b.imuFrames[index])) {
            note(label);
            return;
        }
    }
    ++wholeFilesCompared;
}

}  // namespace

int main() {
    // ---- 四元数归一化：直接对照函数本身 ----
    //
    // 解析路径上只有一组标定值，扫不到退化分支；而 DJI 的归一化与 Core 的
    // `Quaternion::normalized()` 差的**不止最后一位**——长度落在 0 与 1e-15 之间
    // 时，前者返回单位四元数，后者照除不误，得到绕 X 轴 180° 的旋转。畸形元数据
    // 上这不是末位差异，是朝向反了。所以这里单独扫一遍，含退化输入。
    {
        std::size_t compared = 0;
        std::size_t divergentFromCore = 0;
        std::size_t degenerate = 0;
        const double values[][4] = {
            {0.5, 0.5, 0.5, 0.5},
            {0.1234, 0.5678, 0.9012, 0.3456},
            {0.3, 0.7, 0.11, 0.91},
            {0.9, 0.1, 0.2, 0.3},
            {1.0, 2.0, 3.0, 4.0},
            {-0.37, 0.82, -0.11, 0.44},
            {1e-8, 2e-8, 3e-8, 4e-8},
            // 退化：长度不超过 1e-15。
            {1e-16, 0.0, 0.0, 0.0},
            {0.0, 0.0, 0.0, 0.0},
            {1e-20, -1e-20, 1e-20, -1e-20},
            // 非有限：Inf 是唯一能区分 isfinite 检查的输入——NaN 走的是
            // `!(NaN > 1e-15)` 那条，没有 isfinite 也一样回落到单位四元数；
            // Inf 的长度是 Inf，`Inf > 1e-15` 为真，少了 isfinite 就会除成全零。
            // float32 的线上数据能表示 Inf，所以这条是够得到的。
            {std::numeric_limits<double>::infinity(), 0.0, 0.0, 1.0},
            {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.0},
        };
        for (const auto& value : values) {
            const panostitchkit::Quaternion legacy =
                panostitchkit::normalized({value[0], value[1], value[2], value[3]});
            const pano::Quaternion migrated =
                pano::cameras::dji::normalizedDjiCompatible(
                    pano::Quaternion{value[0], value[1], value[2], value[3]});
            ++compared;
            if (legacy.x != migrated.x || legacy.y != migrated.y ||
                legacy.z != migrated.z || legacy.w != migrated.w) {
                std::cerr << "normalizedDjiCompatible mismatch\n";
                ++failures;
            }
            const pano::Quaternion core =
                pano::Quaternion{value[0], value[1], value[2], value[3]}
                    .normalized();
            if (core.x != migrated.x || core.y != migrated.y ||
                core.z != migrated.z || core.w != migrated.w) {
                ++divergentFromCore;
            }
            const double length = std::sqrt(value[0] * value[0] +
                                            value[1] * value[1] +
                                            value[2] * value[2] +
                                            value[3] * value[3]);
            if (!(length > 1e-15) || !std::isfinite(length)) ++degenerate;
        }
        // 非空性：Core 那条必须在其中一些取值上给出不同结果，否则这组对照
        // 证明不了"选对了实现"；退化输入也必须真的扫到。
        if (compared != 12U || divergentFromCore < 3U || degenerate < 5U) {
            std::cerr << "quaternion normalization sweep is vacuous\n";
            ++failures;
        }
    }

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

    // 逐帧记录与片段常量。
    const std::vector<FrameOptions> multiFrames = {FrameOptions{},
                                                   FrameOptions{}};
    compareFrames("dvtm_oqb101.proto", "oqb101", false, false, multiFrames,
                  "frames oqb101");
    compareFrames("dvtm_oq101.proto", "oq101", false, false, multiFrames,
                  "frames oq101");
    compareFrames("dvtm_oq102.proto", "oq102", true, false, multiFrames,
                  "frames oq102");

    // 空 wrapper：外层 message 在、内层标量缺，必须读成 0 而不是"缺项"。
    compareFrames("dvtm_oqb101.proto", "oqb101", false, true, multiFrames,
                  "frames empty wrappers");

    // packed 曝光、单姿态、无 vsync、无温度、以及完全没有姿态的帧。
    FrameOptions packed;
    packed.packedExposure = true;
    FrameOptions single;
    single.multi = false;
    FrameOptions bare;
    bare.withVsync = false;
    bare.withTemperature = false;
    bare.quaternionCount = 0;
    FrameOptions noExposure;
    noExposure.withExposure = false;
    compareFrames("dvtm_oqb101.proto", "oqb101", false, false,
                  {packed, single, bare, noExposure}, "frames variants");

    // WAB530：multi 与独立 single 字段**并存**。这一组是唯一能观察到
    // preferredAttitude 择一顺序的用例——两者都在时，选错的那一个所有
    // 字段仍然合法，只有时间戳不同。
    FrameOptions wab;
    wab.multi = true;
    wab.withSingleAttitude = true;
    compareFrames("dvtm_wab530.proto", "wab530", true, false, {wab, wab},
                  "frames wab530");

    // 认不出机型时按结构推断布局。
    compareFrames("dvtm_unknown.proto", "", false, false, multiFrames,
                  "frames inferred");

    // 温度时间轴：数量相等、温度多于曝光、曝光多于温度、以及都没有。
    FrameOptions warm;
    FrameOptions noTemperature;
    noTemperature.withTemperature = false;
    FrameOptions noExposureFrame;
    noExposureFrame.withExposure = false;
    compareTemperatureTimeline({warm, warm, warm}, "timeline matched");
    compareTemperatureTimeline({warm, noTemperature, warm},
                               "timeline fewer temperatures");
    compareTemperatureTimeline({warm, noExposureFrame, warm},
                               "timeline fewer exposures");
    compareTemperatureTimeline({noTemperature, noExposureFrame},
                               "timeline empty");
    if (timelinesCompared == 0) {
        std::cerr << "no temperature timelines were compared\n";
        ++failures;
    }

    // 组装层：单样本、多样本、双轨道、带标定、以及旧实现会拒绝的输入。
    const std::vector<FrameOptions> assembled = {FrameOptions{},
                                                 FrameOptions{}};
    compareWholeFile(
        makeMp4({makeFullProductMeta("dvtm_oq101.proto", false, false,
                                     assembled)},
                "djmd"),
        "whole oq101");
    compareWholeFile(
        makeMp4({makeFullProductMeta("dvtm_oq102.proto", true, false,
                                     assembled),
                 makeFullProductMeta("dvtm_oq102.proto", true, false,
                                     assembled)},
                "djmd"),
        "whole oq102 two samples");
    compareWholeFile(
        makeMp4({makeProductMetaWithCalibration("dvtm_oq101.proto", 6, 1)},
                "djmd"),
        "whole with calibration");
    compareWholeFile(
        makeMp4({makeFullProductMeta("dvtm_unknown.proto", false, false,
                                     assembled)},
                "djmd"),
        "whole inferred");
    compareWholeFile(makeMp4({makeProductMeta("dvtm_oq102.proto")}, "vide"),
                     "whole non-metadata track");
    if (wholeFilesCompared == 0) {
        std::cerr << "no whole files were compared\n";
        ++failures;
    }

    if (framesCompared == 0) {
        std::cerr << "no IMU frames were compared\n";
        ++failures;
    }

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
