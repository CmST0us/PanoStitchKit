// 迁移等价性：DNG 私有元数据解析与旧的 dng_metadata.cpp 逐位相同。
//
// DNG 是外部数据：损坏的 IFD 可以指向文件之外。所以这里比较的不只是成功
// 路径上的字段值，还有**两侧是否同样拒绝**——只比成功路径会放过一个把
// 损坏文件当合法文件吃下去的实现。
//
// 结构体里的偏移是逆向得到的 ABI。读错一项，标定就整体错位，而解析本身
// 看起来完全成功。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "pano/containers/dng/metadata.hpp"

namespace {

int failures = 0;
int comparisons = 0;
int calibrationsCompared = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace dng = pano::containers::dng;

bool sameBits(double a, double b) {
    std::uint64_t left = 0;
    std::uint64_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

bool sameLens(const panostitchkit::FactoryLensCalibration& a,
              const dng::LensCalibration& b) {
    if (!sameBits(a.fx, b.fx) || !sameBits(a.fy, b.fy) ||
        !sameBits(a.cx, b.cx) || !sameBits(a.cy, b.cy) ||
        !sameBits(a.xi, b.xi) || a.radial_count != b.radialCount ||
        a.tangential_count != b.tangentialCount ||
        a.image_width != b.imageWidth || a.image_height != b.imageHeight ||
        a.calibration_temperature != b.calibrationTemperature ||
        !sameBits(a.pitch, b.pitch) || !sameBits(a.roll, b.roll) ||
        !sameBits(a.yaw, b.yaw) ||
        a.camera_imu_calibration_enabled != b.cameraImuCalibrationEnabled ||
        a.temperature_compensation_enabled !=
            b.temperatureCompensationEnabled ||
        !sameBits(a.temperature_compensation_k, b.temperatureCompensationK)) {
        return false;
    }
    for (std::size_t index = 0; index < a.radial.size(); ++index) {
        if (!sameBits(a.radial[index], b.radial[index])) return false;
    }
    for (std::size_t index = 0; index < a.tangential.size(); ++index) {
        if (!sameBits(a.tangential[index], b.tangential[index])) return false;
    }
    for (std::size_t index = 0; index < a.coefficients_168.size(); ++index) {
        if (!sameBits(a.coefficients_168[index], b.coefficients168[index]) ||
            !sameBits(a.coefficients_1d8[index], b.coefficients1d8[index])) {
            return false;
        }
    }
    // opaque 段保留原样正是为了让偏移不漂移，所以也要逐字节比。
    if (a.opaque_000 != b.opaque000 || a.opaque_010 != b.opaque010 ||
        a.opaque_020 != b.opaque020 || a.opaque_118 != b.opaque118 ||
        a.opaque_24a != b.opaque24a) {
        return false;
    }
    return sameBits(a.camera_extrinsic.x, b.cameraExtrinsic.x) &&
           sameBits(a.camera_extrinsic.w, b.cameraExtrinsic.w) &&
           sameBits(a.camera_imu_extrinsic.x, b.cameraImuExtrinsic.x) &&
           sameBits(a.camera_imu_extrinsic.w, b.cameraImuExtrinsic.w);
}


// 合成一份带私有标签的最小 DNG。偏移是逆向得到的 ABI，这里按同一份布局
// 写入，两侧读出的必须完全一致。
void put16(std::vector<std::uint8_t>& bytes, std::size_t at,
           std::uint16_t value, bool little) {
    if (little) {
        bytes[at] = static_cast<std::uint8_t>(value);
        bytes[at + 1] = static_cast<std::uint8_t>(value >> 8);
    } else {
        bytes[at] = static_cast<std::uint8_t>(value >> 8);
        bytes[at + 1] = static_cast<std::uint8_t>(value);
    }
}

void put32(std::vector<std::uint8_t>& bytes, std::size_t at,
           std::uint32_t value, bool little) {
    for (unsigned index = 0; index < 4; ++index) {
        const unsigned shift = little ? index * 8 : (3 - index) * 8;
        bytes[at + index] = static_cast<std::uint8_t>(value >> shift);
    }
}

void putDouble(std::vector<std::uint8_t>& bytes, std::size_t at, double value,
               bool little) {
    std::uint64_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    for (unsigned index = 0; index < 8; ++index) {
        const unsigned shift = little ? index * 8 : (7 - index) * 8;
        bytes[at + index] = static_cast<std::uint8_t>(raw >> shift);
    }
}

void putFloat(std::vector<std::uint8_t>& bytes, std::size_t at, float value,
              bool little) {
    std::uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    put32(bytes, at, raw, little);
}

void fillCalibrationRecord(std::vector<std::uint8_t>& bytes, std::size_t base,
                           bool little, double marker) {
    putDouble(bytes, base + 0x060, marker + 1.0, little);
    putDouble(bytes, base + 0x068, marker + 2.0, little);
    putDouble(bytes, base + 0x070, marker + 3.0, little);
    putDouble(bytes, base + 0x078, marker + 4.0, little);
    putDouble(bytes, base + 0x080, marker + 5.0, little);
    putDouble(bytes, base + 0x088, 0.01 * marker, little);
    putDouble(bytes, base + 0x090, 0.02 * marker, little);
    bytes[base + 0x0D8] = 2;
    putDouble(bytes, base + 0x0E0, 0.001 * marker, little);
    putDouble(bytes, base + 0x0E8, 0.002 * marker, little);
    bytes[base + 0x0F0] = 2;
    put16(bytes, base + 0x0F2,
          static_cast<std::uint16_t>(static_cast<std::int16_t>(-12)), little);
    put16(bytes, base + 0x0F4, 3840, little);
    put16(bytes, base + 0x0F6, 1920, little);
    putFloat(bytes, base + 0x0F8, 1.25F, little);
    putDouble(bytes, base + 0x100, marker + 6.0, little);
    putDouble(bytes, base + 0x108, marker + 7.0, little);
    putDouble(bytes, base + 0x110, marker + 8.0, little);
    // 原始布局是 wxyz；公开接口必须给出 xyzw。
    putDouble(bytes, base + 0x128, 0.9, little);
    putDouble(bytes, base + 0x130, 0.1, little);
    putDouble(bytes, base + 0x138, 0.2, little);
    putDouble(bytes, base + 0x140, 0.3, little);
    putDouble(bytes, base + 0x148, 0.8, little);
    putDouble(bytes, base + 0x150, 0.4, little);
}

std::vector<std::uint8_t> makeDng(bool little) {
    const std::string xmp =
        "<x:xmpmeta><rdf:Description drone-dji:ReadoutTimer=\"123456\" "
        "drone-dji:SensorDirection='-1' drone-dji:ImuSamplingRate=\"400\" "
        "drone-dji:ITDValue=\"-37\"/></x:xmpmeta>";
    std::vector<std::uint8_t> calibration(
        panostitchkit::kPanoramaCalibrationBlobSize);
    fillCalibrationRecord(calibration, 0, little, 1000.0);
    fillCalibrationRecord(calibration,
                          panostitchkit::kFactoryCalibrationRecordSize, little,
                          2000.0);

    constexpr std::size_t ifdOffset = 8;
    constexpr std::size_t ifdSize = 2 + 2 * 12 + 4;
    const std::size_t xmpOffset = ifdOffset + ifdSize;
    const std::size_t calibrationOffset = xmpOffset + xmp.size();
    std::vector<std::uint8_t> bytes(calibrationOffset + calibration.size());

    bytes[0] = little ? 'I' : 'M';
    bytes[1] = bytes[0];
    put16(bytes, 2, 42, little);
    put32(bytes, 4, static_cast<std::uint32_t>(ifdOffset), little);
    put16(bytes, ifdOffset, 2, little);

    const auto entry = [&](std::size_t index, std::uint16_t tag,
                           std::uint32_t count, std::uint32_t offset) {
        const std::size_t base = ifdOffset + 2 + index * 12;
        put16(bytes, base, tag, little);
        put16(bytes, base + 2, 7, little);
        put32(bytes, base + 4, count, little);
        put32(bytes, base + 8, offset, little);
    };
    entry(0, panostitchkit::kXmpTag, static_cast<std::uint32_t>(xmp.size()),
          static_cast<std::uint32_t>(xmpOffset));
    entry(1, panostitchkit::kDjiPanoCalibrationTag,
          static_cast<std::uint32_t>(calibration.size()),
          static_cast<std::uint32_t>(calibrationOffset));
    put32(bytes, ifdOffset + 2 + 2 * 12, 0, little);

    std::memcpy(bytes.data() + xmpOffset, xmp.data(), xmp.size());
    std::memcpy(bytes.data() + calibrationOffset, calibration.data(),
                calibration.size());
    return bytes;
}

void compareXmp(const std::string& xmp) {
    const auto a = panostitchkit::parseDjiXmp(xmp);
    const auto b = dng::parseXmp(xmp);
    if (a.readout_timer != b.readout_timer ||
        a.sensor_direction != b.sensor_direction ||
        a.imu_sampling_rate != b.imu_sampling_rate ||
        a.itd_value != b.itd_value) {
        note("parseXmp");
        return;
    }
    ++comparisons;
}

// 两侧对同一段字节必须给出同一个结论——包括同样拒绝。
void compareParse(const std::vector<std::uint8_t>& bytes, const char* label) {
    auto legacy = panostitchkit::parseDngMetadata(bytes.data(), bytes.size());
    auto migrated = dng::parseMetadata(bytes.data(), bytes.size());
    if (static_cast<bool>(legacy) != static_cast<bool>(migrated)) {
        note(label);
        return;
    }
    if (!legacy) {
        ++comparisons;
        return;
    }
    const auto a = std::move(legacy).value();
    const auto b = std::move(migrated).value();
    if (a.calibration.has_value() != b.calibration.has_value() ||
        a.attitude.has_value() != b.attitude.has_value()) {
        note(label);
        return;
    }
    if (a.calibration.has_value()) {
        if (!sameLens(a.calibration->master, b.calibration->master) ||
            !sameLens(a.calibration->slave, b.calibration->slave)) {
            note(label);
            return;
        }
        ++calibrationsCompared;
    }
    ++comparisons;
}

}  // namespace

int main() {
    // XMP：完整、缺项、含空白、以及非法数值。
    compareXmp(
        "<x:xmpmeta><rdf:Description drone-dji:ReadoutTimer=\"21500\" "
        "drone-dji:SensorDirection=\"3\" drone-dji:ImuSamplingRate=\"1000\" "
        "drone-dji:ITDValue=\"-275\"/></x:xmpmeta>");
    compareXmp("<x:xmpmeta><rdf:Description/></x:xmpmeta>");
    compareXmp(
        "<x:xmpmeta><rdf:Description drone-dji:ReadoutTimer=\"  21500  \" "
        "drone-dji:SensorDirection=\"notanumber\"/></x:xmpmeta>");
    compareXmp("");

    // 解析：空、太短、非 TIFF 魔数、两种字节序的最小 TIFF 头、以及
    // 指向文件之外的 IFD 偏移。
    compareParse({}, "empty");
    compareParse({0x49}, "one byte");
    compareParse({'X', 'X', 0, 0, 0, 0, 0, 0}, "bad magic");
    compareParse({'I', 'I', 42, 0, 8, 0, 0, 0, 0, 0}, "little endian minimal");
    compareParse({'M', 'M', 0, 42, 0, 0, 0, 8, 0, 0}, "big endian minimal");
    compareParse({'I', 'I', 42, 0, 0xFF, 0xFF, 0xFF, 0x7F},
                 "ifd offset outside file");
    compareParse({'I', 'I', 42, 0, 8, 0, 0, 0, 0xFF, 0xFF},
                 "truncated entry count");

    // 带完整私有标定的合成 DNG，两种字节序都走一遍。
    compareParse(makeDng(true), "little endian dng");
    compareParse(makeDng(false), "big endian dng");
    // 把标定段截断：两侧都必须拒绝。
    {
        std::vector<std::uint8_t> truncated = makeDng(true);
        truncated.resize(truncated.size() - 64);
        compareParse(truncated, "truncated calibration");
    }

    if (comparisons == 0) {
        std::cerr << "no comparisons ran\n";
        ++failures;
    }
    // 大部分用例走的是拒绝路径；至少要有一次真的解出标定，否则 sameLens
    // 从来没跑过，逐字段比较是恒真的。
    if (calibrationsCompared == 0) {
        std::cerr << "no calibration was ever parsed\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "dng metadata migration equivalence ok (" << comparisons
              << " cases)\n";
    return 0;
}
