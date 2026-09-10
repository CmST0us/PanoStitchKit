#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "panostitchkit/panostitchkit.hpp"
#include "fixtures/rolling_slice_1211_golden.hpp"
#include "../src/configuration_generation.hpp"
#include "../src/dji_eis_runtime_internal.hpp"
#include "../src/ml_fis_runtime_lease.hpp"

namespace {

using panostitchkit::ByteOrder;

int failures = 0;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __FILE__ << ':' << __LINE__                            \
                      << ": CHECK failed: " #condition << '\n';                \
            ++failures;                                                         \
        }                                                                       \
    } while (false)

void testDjiEisRuntimeOptionDefaults() {
    const panostitchkit::DjiEisRuntimeOptions options;
    CHECK(!options.direction_lock_enabled);
}

void testDjiEisRuntimeVsyncPhase() {
    panostitchkit::VideoImuFrame frame;
    panostitchkit::TimedVideoAttitude attitude;
    attitude.vsync = 107353U;
    frame.multi_current = attitude;

    auto missing =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(missing.ok());
    if (missing) CHECK(missing.value() == 0);

    frame.vsync_position = 0U;
    auto zero =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(zero.ok());
    if (zero) CHECK(zero.value() == 0);

    frame.vsync_position = 7U;
    auto seven =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(seven.ok());
    if (seven) CHECK(seven.value() == 7);

    frame.vsync_position = 8U;
    auto invalid =
        panostitchkit::internal::resolveDjiOq101RuntimeVsyncPhase(frame);
    CHECK(!invalid.ok());
    if (!invalid) {
        CHECK(invalid.status().code == panostitchkit::ErrorCode::out_of_bounds);
    }
}

bool near(double a, double b, double tolerance = 1.0e-6) {
    return std::abs(a - b) <= tolerance;
}

std::uint32_t floatBits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float floatFromBits(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// 部分 golden 位型来自产品在 Apple arm64 上锁定的 sinf/cosf/atan2f/tan 指令
// 序列。这些 libm 结果在各平台之间允许有最后一位的差异，而 findThetaOut 的
// 相减会把 1 ULP 放大到个位数 ULP，所以只有在同一 libm 上才能要求位相等；
// 其他平台改为相对容差比较，仍能抓住任何结构性错误。
bool matchesArm64GoldenFloat(float actual, std::uint32_t expected_bits) {
#if defined(__APPLE__) && defined(__aarch64__)
    return floatBits(actual) == expected_bits;
#else
    const float expected = floatFromBits(expected_bits);
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        return floatBits(actual) == expected_bits;
    }
    const double scale = std::max(std::abs(static_cast<double>(expected)),
                                  1.0e-30);
    return std::abs(static_cast<double>(actual) -
                    static_cast<double>(expected)) / scale <= 1.0e-5;
#endif
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::uint32_t rotateRight32(std::uint32_t value,
                            unsigned int count) noexcept {
    return (value >> count) | (value << (32U - count));
}

// 测试侧独立实现 SHA-256，避免只抽查少量表项而让中间数据漂移漏检。
std::string sha256Hex(const std::vector<std::uint8_t>& input) {
    static constexpr std::array<std::uint32_t, 64> round_constants{{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
    }};
    std::array<std::uint32_t, 8> state{{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    }};

    std::vector<std::uint8_t> bytes = input;
    const std::uint64_t bit_count =
        static_cast<std::uint64_t>(bytes.size()) * 8U;
    bytes.push_back(0x80U);
    while (bytes.size() % 64U != 56U) {
        bytes.push_back(0U);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        bytes.push_back(static_cast<std::uint8_t>(bit_count >> shift));
    }

    for (std::size_t block = 0; block < bytes.size(); block += 64U) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16U; ++index) {
            const std::size_t offset = block + index * 4U;
            words[index] =
                (static_cast<std::uint32_t>(bytes[offset]) << 24U) |
                (static_cast<std::uint32_t>(bytes[offset + 1U]) << 16U) |
                (static_cast<std::uint32_t>(bytes[offset + 2U]) << 8U) |
                static_cast<std::uint32_t>(bytes[offset + 3U]);
        }
        for (std::size_t index = 16U; index < words.size(); ++index) {
            const std::uint32_t sigma_0 =
                rotateRight32(words[index - 15U], 7U) ^
                rotateRight32(words[index - 15U], 18U) ^
                (words[index - 15U] >> 3U);
            const std::uint32_t sigma_1 =
                rotateRight32(words[index - 2U], 17U) ^
                rotateRight32(words[index - 2U], 19U) ^
                (words[index - 2U] >> 10U);
            words[index] = words[index - 16U] + sigma_0 +
                words[index - 7U] + sigma_1;
        }

        std::uint32_t a = state[0];
        std::uint32_t b = state[1];
        std::uint32_t c = state[2];
        std::uint32_t d = state[3];
        std::uint32_t e = state[4];
        std::uint32_t f = state[5];
        std::uint32_t g = state[6];
        std::uint32_t h = state[7];
        for (std::size_t index = 0; index < words.size(); ++index) {
            const std::uint32_t choice = (e & f) ^ ((~e) & g);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t sum_0 =
                rotateRight32(a, 2U) ^ rotateRight32(a, 13U) ^
                rotateRight32(a, 22U);
            const std::uint32_t sum_1 =
                rotateRight32(e, 6U) ^ rotateRight32(e, 11U) ^
                rotateRight32(e, 25U);
            const std::uint32_t temporary_1 = h + sum_1 + choice +
                round_constants[index] + words[index];
            const std::uint32_t temporary_2 = sum_0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary_1;
            d = c;
            c = b;
            b = a;
            a = temporary_1 + temporary_2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    static constexpr char hex_digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64U);
    for (const std::uint32_t word : state) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            hex.push_back(hex_digits[(word >> shift) & 0x0fU]);
        }
    }
    return hex;
}

template <std::size_t Size>
std::string sha256FloatTableLittleEndian(
    const std::array<float, Size>& table) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(table.size() * sizeof(float));
    for (const float value : table) {
        const std::uint32_t bits = floatBits(value);
        bytes.push_back(static_cast<std::uint8_t>(bits));
        bytes.push_back(static_cast<std::uint8_t>(bits >> 8U));
        bytes.push_back(static_cast<std::uint8_t>(bits >> 16U));
        bytes.push_back(static_cast<std::uint8_t>(bits >> 24U));
    }
    return sha256Hex(bytes);
}

panostitchkit::Image makeSunGlarePattern(
    std::size_t width,
    std::size_t height,
    panostitchkit::PixelFormat format,
    bool second) {
    auto allocated = panostitchkit::Image::allocate(width, height, format);
    CHECK(allocated.ok());
    if (!allocated) {
        return {};
    }
    panostitchkit::Image image = std::move(allocated).value();
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t offset = y * image.row_stride + x * 4;
            if (!second) {
                image.pixels[offset] = static_cast<std::uint8_t>(
                    (17 * x + 3 * y + 19) & 255U);
                image.pixels[offset + 1] = static_cast<std::uint8_t>(
                    (5 * x + 11 * y + 47) & 255U);
                image.pixels[offset + 2] = static_cast<std::uint8_t>(
                    (13 * x + 7 * y + 83) & 255U);
                image.pixels[offset + 3] = static_cast<std::uint8_t>(
                    (9 * x + 15 * y + 131) & 255U);
            } else {
                image.pixels[offset] = static_cast<std::uint8_t>(
                    (23 * x + 7 * y + 211) & 255U);
                image.pixels[offset + 1] = static_cast<std::uint8_t>(
                    (3 * x + 17 * y + 157) & 255U);
                image.pixels[offset + 2] = static_cast<std::uint8_t>(
                    (19 * x + 5 * y + 101) & 255U);
                image.pixels[offset + 3] = static_cast<std::uint8_t>(
                    (15 * x + 9 * y + 29) & 255U);
            }
        }
    }
    return image;
}

std::size_t djiBoxReflectOracle(std::ptrdiff_t coordinate,
                                std::size_t length) {
    if (length <= 1) {
        return 0;
    }
    const std::ptrdiff_t size = static_cast<std::ptrdiff_t>(length);
    while (coordinate < 0 || coordinate >= size) {
        coordinate = std::abs(coordinate);
        if (coordinate >= size) {
            coordinate = size * 2 - coordinate - 1;
        }
    }
    return static_cast<std::size_t>(coordinate);
}

std::vector<double> djiMergedFlowOracle(
    const panostitchkit::FlowField& first_to_second,
    const panostitchkit::FlowField& second_to_first) {
    const std::size_t width = first_to_second.width;
    const std::size_t height = first_to_second.height;
    std::vector<double> horizontal(width * height * 2, 0.0);
    std::vector<double> output(width * height * 2, 0.0);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t component = 0; component < 2; ++component) {
                double sum = 0.0;
                for (int offset = -2; offset <= 2; ++offset) {
                    std::ptrdiff_t sx =
                        static_cast<std::ptrdiff_t>(x) + offset;
                    if (sx < 0) {
                        sx += static_cast<std::ptrdiff_t>(width);
                    } else if (sx >= static_cast<std::ptrdiff_t>(width)) {
                        sx -= static_cast<std::ptrdiff_t>(width);
                    }
                    const std::size_t source =
                        y * first_to_second.row_stride +
                        static_cast<std::size_t>(sx) * 2 + component;
                    sum += (static_cast<double>(
                                first_to_second.values[source]) -
                            static_cast<double>(
                                second_to_first.values[source])) * 0.5;
                }
                horizontal[(y * width + x) * 2 + component] = sum / 5.0;
            }
        }
    }
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t component = 0; component < 2; ++component) {
                double sum = 0.0;
                for (int offset = -2; offset <= 2; ++offset) {
                    const std::size_t sy = djiBoxReflectOracle(
                        static_cast<std::ptrdiff_t>(y) + offset, height);
                    sum += horizontal[(sy * width + x) * 2 + component];
                }
                output[(y * width + x) * 2 + component] = sum / 5.0;
            }
        }
    }
    return output;
}

void put16(std::vector<std::uint8_t>& bytes,
           std::size_t offset,
           std::uint16_t value,
           ByteOrder order) {
    if (order == ByteOrder::little_endian) {
        bytes[offset] = static_cast<std::uint8_t>(value);
        bytes[offset + 1] = static_cast<std::uint8_t>(value >> 8U);
    } else {
        bytes[offset] = static_cast<std::uint8_t>(value >> 8U);
        bytes[offset + 1] = static_cast<std::uint8_t>(value);
    }
}

void put32(std::vector<std::uint8_t>& bytes,
           std::size_t offset,
           std::uint32_t value,
           ByteOrder order) {
    for (std::size_t index = 0; index < 4; ++index) {
        const std::size_t target = order == ByteOrder::little_endian
                                       ? offset + index
                                       : offset + 3 - index;
        bytes[target] = static_cast<std::uint8_t>(value >> (index * 8U));
    }
}

void put64(std::vector<std::uint8_t>& bytes,
           std::size_t offset,
           std::uint64_t value,
           ByteOrder order) {
    for (std::size_t index = 0; index < 8; ++index) {
        const std::size_t target = order == ByteOrder::little_endian
                                       ? offset + index
                                       : offset + 7 - index;
        bytes[target] = static_cast<std::uint8_t>(value >> (index * 8U));
    }
}

void putFloat(std::vector<std::uint8_t>& bytes,
              std::size_t offset,
              float value,
              ByteOrder order) {
    std::uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    put32(bytes, offset, raw, order);
}

void putDouble(std::vector<std::uint8_t>& bytes,
               std::size_t offset,
               double value,
               ByteOrder order) {
    std::uint64_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    put64(bytes, offset, raw, order);
}

std::vector<std::uint8_t> makeAttitude(ByteOrder order) {
    std::vector<std::uint8_t> bytes(panostitchkit::kDeviceAttitudeBlobSize);
    put32(bytes, 0, 0x11223344U, order);
    put32(bytes, 4, 0xAABBCCDDU, order);
    put32(bytes, 8, 2, order);
    putFloat(bytes, 12, 1.0F, order);
    putFloat(bytes, 16, 0.1F, order);
    putFloat(bytes, 20, 0.2F, order);
    putFloat(bytes, 24, 0.3F, order);
    putFloat(bytes, 28, 0.5F, order);
    putFloat(bytes, 32, -0.5F, order);
    putFloat(bytes, 36, 0.25F, order);
    putFloat(bytes, 40, -0.25F, order);
    putFloat(bytes, 0xC8C, 42.25F, order);
    return bytes;
}

void fillCalibrationRecord(std::vector<std::uint8_t>& bytes,
                           std::size_t base,
                           ByteOrder order,
                           double marker) {
    putDouble(bytes, base + 0x060, marker + 1.0, order);
    putDouble(bytes, base + 0x068, marker + 2.0, order);
    putDouble(bytes, base + 0x070, marker + 3.0, order);
    putDouble(bytes, base + 0x078, marker + 4.0, order);
    putDouble(bytes, base + 0x080, marker + 5.0, order);
    putDouble(bytes, base + 0x088, 0.01 * marker, order);
    putDouble(bytes, base + 0x090, 0.02 * marker, order);
    bytes[base + 0x0D8] = 2;
    putDouble(bytes, base + 0x0E0, 0.001 * marker, order);
    putDouble(bytes, base + 0x0E8, 0.002 * marker, order);
    bytes[base + 0x0F0] = 2;
    put16(bytes, base + 0x0F2,
          static_cast<std::uint16_t>(static_cast<std::int16_t>(-12)), order);
    put16(bytes, base + 0x0F4, 3840, order);
    put16(bytes, base + 0x0F6, 1920, order);
    putFloat(bytes, base + 0x0F8, 1.25F, order);
    putDouble(bytes, base + 0x100, marker + 6.0, order);  // 俯仰
    putDouble(bytes, base + 0x108, marker + 7.0, order);  // 横滚
    putDouble(bytes, base + 0x110, marker + 8.0, order);  // 偏航

    // 原始元数据顺序为 wxyz；公开 API 必须转换为 xyzw。
    putDouble(bytes, base + 0x128, 0.9, order);
    putDouble(bytes, base + 0x130, 0.1, order);
    putDouble(bytes, base + 0x138, 0.2, order);
    putDouble(bytes, base + 0x140, 0.3, order);
    putDouble(bytes, base + 0x148, 0.8, order);
    putDouble(bytes, base + 0x150, 0.4, order);
    putDouble(bytes, base + 0x158, 0.5, order);
    putDouble(bytes, base + 0x160, 0.6, order);
    for (std::size_t index = 0; index < 14; ++index) {
        putDouble(bytes, base + 0x168 + index * 8,
                  marker + 20.0 + static_cast<double>(index), order);
        putDouble(bytes, base + 0x1D8 + index * 8,
                  marker + 40.0 + static_cast<double>(index), order);
    }
    bytes[base + 0x248] = 1;
    bytes[base + 0x249] = marker > 1500.0 ? 1 : 0;
    putDouble(bytes, base + 0x250, marker + 9.0, order);
}

std::vector<std::uint8_t> makeCalibration(ByteOrder order) {
    std::vector<std::uint8_t> bytes(panostitchkit::kPanoramaCalibrationBlobSize);
    fillCalibrationRecord(bytes, 0, order, 1000.0);
    fillCalibrationRecord(bytes, panostitchkit::kFactoryCalibrationRecordSize,
                          order, 2000.0);
    return bytes;
}

std::string makeXmp() {
    return "<x:xmpmeta><rdf:Description "
           "drone-dji:ReadoutTimer=\"123456\" "
           "drone-dji:SensorDirection='-1' "
           "drone-dji:ImuSamplingRate=\"400\" "
           "drone-dji:ITDValue=\"-37\" "
           "drone-dji:SensorWidth=\"3840\" "
           "drone-dji:SensorHeight=\"1920\" "
           "drone-dji:EposureEIMode=\"7\"/></x:xmpmeta>";
}

void appendVarint(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
    while (value >= 0x80U) {
        bytes.push_back(static_cast<std::uint8_t>(value) | 0x80U);
        value >>= 7U;
    }
    bytes.push_back(static_cast<std::uint8_t>(value));
}

void appendProtoKey(std::vector<std::uint8_t>& bytes,
                    std::uint32_t field,
                    std::uint8_t wire) {
    appendVarint(bytes, (static_cast<std::uint64_t>(field) << 3U) | wire);
}

void appendProtoVarint(std::vector<std::uint8_t>& bytes,
                       std::uint32_t field,
                       std::uint64_t value) {
    appendProtoKey(bytes, field, 0);
    appendVarint(bytes, value);
}

void appendProtoMessage(std::vector<std::uint8_t>& bytes,
                        std::uint32_t field,
                        const std::vector<std::uint8_t>& message) {
    appendProtoKey(bytes, field, 2);
    appendVarint(bytes, message.size());
    bytes.insert(bytes.end(), message.begin(), message.end());
}

void appendProtoString(std::vector<std::uint8_t>& bytes,
                       std::uint32_t field,
                       const std::string& value) {
    appendProtoKey(bytes, field, 2);
    appendVarint(bytes, value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
}

void appendProtoFloat(std::vector<std::uint8_t>& bytes,
                      std::uint32_t field,
                      float value) {
    appendProtoKey(bytes, field, 5);
    std::uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    for (unsigned shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>(raw >> shift));
    }
}

void appendProtoPackedFloats(std::vector<std::uint8_t>& bytes,
                             std::uint32_t field,
                             const std::vector<float>& values) {
    std::vector<std::uint8_t> packed;
    packed.reserve(values.size() * sizeof(float));
    for (const float value : values) {
        std::uint32_t raw = 0U;
        std::memcpy(&raw, &value, sizeof(raw));
        for (unsigned shift = 0U; shift < 32U; shift += 8U) {
            packed.push_back(static_cast<std::uint8_t>(raw >> shift));
        }
    }
    appendProtoMessage(bytes, field, packed);
}

std::vector<std::uint8_t> protoScalar(std::uint64_t value) {
    std::vector<std::uint8_t> output;
    appendProtoVarint(output, 1, value);
    return output;
}

std::vector<std::uint8_t> makeVideoQuaternion(float w,
                                              float x,
                                              float y,
                                              float z,
                                              bool omit_proto3_zero = false) {
    std::vector<std::uint8_t> output;
    const float values[] = {w, x, y, z};
    for (std::uint32_t field = 1U; field <= 4U; ++field) {
        const float value = values[field - 1U];
        if (!omit_proto3_zero || value != 0.0F) {
            appendProtoFloat(output, field, value);
        }
    }
    return output;
}

std::vector<std::uint8_t> makeTimedVideoAttitude(
    std::uint32_t timestamp,
    float marker,
    bool two_quaternions) {
    std::vector<std::uint8_t> output;
    appendProtoVarint(output, 1, timestamp);
    appendProtoVarint(output, 2, 73);
    appendProtoMessage(output, 3,
                       makeVideoQuaternion(1.0F, marker, 0.2F, 0.3F));
    if (two_quaternions) {
        appendProtoMessage(output, 3,
                           makeVideoQuaternion(0.9F, marker + 0.1F,
                                               0.25F, 0.35F));
    }
    appendProtoFloat(output, 4, 0.25F);
    return output;
}

std::vector<std::uint8_t> makeOq101Dewarp(float marker,
                                          float yaw,
                                          float pitch,
                                          float roll,
                                          bool omit_proto3_zero = false) {
    std::vector<std::uint8_t> output;
    appendProtoFloat(output, 1, marker + 1.0F);
    appendProtoFloat(output, 2, marker + 2.0F);
    // cx/cy=0 是合法光心；proto3 生成代码不会把这两个默认值写入 wire。
    if (!omit_proto3_zero) {
        appendProtoFloat(output, 3, marker + 3.0F);
        appendProtoFloat(output, 4, marker + 4.0F);
    }
    appendProtoFloat(output, 5, 0.1F);
    appendProtoFloat(output, 6, -0.02F);
    appendProtoFloat(output, 7, 0.003F);
    appendProtoFloat(output, 8, -0.0004F);
    appendProtoFloat(output, 10, 3840.0F);
    appendProtoFloat(output, 11, 1920.0F);
    appendProtoFloat(output, 24, marker == 2000.0F ? 8.0F : 3.0F);
    if (!omit_proto3_zero || yaw != 0.0F) {
        appendProtoFloat(output, 12, yaw);
    }
    if (!omit_proto3_zero || pitch != 0.0F) {
        appendProtoFloat(output, 13, pitch);
    }
    if (!omit_proto3_zero || roll != 0.0F) {
        appendProtoFloat(output, 14, roll);
    }
    appendProtoFloat(output, 15, 0.00005F);
    appendProtoPackedFloats(output, 20, {0.001F, -0.002F});
    // DewarpParams.q 和 Quaternion message 均采用 wxyz。
    appendProtoPackedFloats(output, 21, {1.0F, 0.0F, 0.0F, 0.0F});
    std::vector<float> occlusion_x(14U);
    std::vector<float> occlusion_y(14U);
    for (std::size_t index = 0U; index < 14U; ++index) {
        occlusion_x[index] = static_cast<float>(index);
        occlusion_y[index] = static_cast<float>(100U + index);
    }
    appendProtoPackedFloats(output, 22, occlusion_x);
    appendProtoPackedFloats(output, 23, occlusion_y);
    appendProtoFloat(output, 24, 8.0F);
    appendProtoFloat(output, 25, -1000.0F);
    appendProtoPackedFloats(output, 27, {0.001F, -0.002F});
    appendProtoMessage(output, 28,
                       makeVideoQuaternion(
                           1.0F, 0.0F, 0.0F, 0.0F,
                           omit_proto3_zero));
    return output;
}

std::vector<std::uint8_t> makeOqb101ProductMetaSample(
    const std::string& proto_file_name = "dvtm_oqb101.proto",
    bool proto3_zero_defaults = false,
    bool omit_vsync_message = false,
    bool omit_readout_message = false,
    std::optional<float> temperature = std::nullopt,
    bool omit_imu = false,
    bool omit_exposure = false,
    bool empty_exposure = false) {
    const bool oq102 = proto_file_name == "dvtm_OQ102.proto";
    const unsigned timing_shift = oq102 ? 2U : 0U;
    std::vector<std::uint8_t> clip_header;
    appendProtoString(clip_header, 1, proto_file_name);
    appendProtoString(clip_header, 2, "1.2.3");
    appendProtoString(clip_header, 3, "4.5.6");
    appendProtoString(clip_header, 10, "01.00");

    std::vector<std::uint8_t> sensor_res;
    appendProtoVarint(sensor_res, 1, 3840);
    appendProtoVarint(sensor_res, 2, 1920);

    std::vector<std::uint8_t> clip;
    appendProtoMessage(clip, 1, clip_header);
    if (!omit_readout_message && proto3_zero_defaults) {
        appendProtoMessage(clip, 4, {});
    } else if (!omit_readout_message) {
        appendProtoMessage(clip, 4, protoScalar(123456));
    }
    if (proto3_zero_defaults) {
        // 外层 message 有 presence，但内部 uint32=0 按 proto3 规则省略。
        appendProtoMessage(clip, 5, {});
    } else {
        appendProtoMessage(clip, 5,
                           protoScalar(static_cast<std::uint64_t>(
                               static_cast<std::int64_t>(-1))));
    }
    if (proto3_zero_defaults) {
        appendProtoMessage(clip, 10 - timing_shift, {});
    } else {
        appendProtoMessage(clip, 10 - timing_shift, protoScalar(400));
    }
    std::vector<std::uint8_t> sensor_fps;
    appendProtoFloat(sensor_fps, 1, 30.0F);
    appendProtoMessage(clip, 11 - timing_shift, sensor_fps);
    if (proto3_zero_defaults) {
        appendProtoMessage(clip, 12 - timing_shift, {});
    } else {
        appendProtoMessage(clip, 12 - timing_shift,
                           protoScalar(static_cast<std::uint64_t>(
                               static_cast<std::int64_t>(-37))));
    }
    if (proto3_zero_defaults) {
        appendProtoMessage(clip, 13 - timing_shift, {});
    } else {
        appendProtoMessage(clip, 13 - timing_shift, protoScalar(4702));
    }
    appendProtoMessage(clip, 14 - timing_shift, sensor_res);

    std::vector<std::uint8_t> frame_header;
    appendProtoVarint(frame_header, 1, 42);
    appendProtoVarint(frame_header, 2, 987654321);
    appendProtoVarint(frame_header, 3, 7);

    std::vector<std::uint8_t> device_header;
    appendProtoFloat(device_header, 5, 400.0F);
    appendProtoVarint(device_header, 6, 123460);

    std::vector<std::uint8_t> multi;
    appendProtoMessage(multi, 1, makeTimedVideoAttitude(1000, 0.1F, true));
    appendProtoMessage(multi, 2, makeTimedVideoAttitude(900, 0.0F, false));
    appendProtoMessage(multi, 3, makeTimedVideoAttitude(1100, 0.2F, false));

    std::vector<std::uint8_t> imu;
    appendProtoMessage(imu, 1, device_header);
    appendProtoMessage(imu, 2, multi);
    if (!omit_vsync_message) {
        if (proto3_zero_defaults) {
            appendProtoMessage(imu, 3, {});
        } else {
            appendProtoMessage(imu, 3, protoScalar(37));
        }
    }

    std::vector<std::uint8_t> exposure_time;
    appendProtoVarint(exposure_time, 1, 1);
    appendProtoVarint(exposure_time, 1, 120);
    std::vector<std::uint8_t> camera;
    if (!omit_exposure) appendProtoMessage(camera, 4,
        empty_exposure ? std::vector<std::uint8_t>{} : exposure_time);
    if (temperature) {
        std::vector<std::uint8_t> value;
        if (*temperature != 0.0F) appendProtoFloat(value, 1, *temperature);
        appendProtoMessage(camera, 16, value);
    }

    std::vector<std::uint8_t> frame;
    appendProtoMessage(frame, 1, frame_header);
    appendProtoMessage(frame, 2, camera);
    if (!omit_imu) appendProtoMessage(frame, 3, imu);

    std::vector<std::uint8_t> product;
    appendProtoMessage(product, 1, clip);
    std::vector<std::uint8_t> pano_dewarp;
    appendProtoMessage(pano_dewarp, 1,
                       makeOq101Dewarp(
                           1000.0F, -180.0F, 90.0F,
                           proto3_zero_defaults ? 0.0F : 0.25F,
                           proto3_zero_defaults));
    appendProtoMessage(pano_dewarp, 2,
                       makeOq101Dewarp(
                           2000.0F,
                           proto3_zero_defaults ? 0.0F : 0.5F,
                           90.25F,
                           proto3_zero_defaults ? 0.0F : 0.75F,
                           proto3_zero_defaults));
    std::vector<std::uint8_t> stream;
    appendProtoMessage(stream, oq102 ? 5U : 6U, pano_dewarp);
    appendProtoMessage(product, 2, stream);
    appendProtoMessage(product, 3, frame);
    return product;
}

void appendBe32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value >> 24U));
    bytes.push_back(static_cast<std::uint8_t>(value >> 16U));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8U));
    bytes.push_back(static_cast<std::uint8_t>(value));
}

std::vector<std::uint8_t> makeBox(
    const char type[5],
    const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> output;
    appendBe32(output, static_cast<std::uint32_t>(payload.size() + 8U));
    output.insert(output.end(), type, type + 4);
    output.insert(output.end(), payload.begin(), payload.end());
    return output;
}

void appendBytes(std::vector<std::uint8_t>& destination,
                 const std::vector<std::uint8_t>& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

std::vector<std::uint8_t> makeDjiMetadataMp4FromSamples(
    const std::vector<std::vector<std::uint8_t>>& samples) {
    std::vector<std::uint8_t> ftyp_payload{'i', 's', 'o', 'm', 0, 0, 0, 0,
                                           'i', 's', 'o', 'm'};
    const auto ftyp = makeBox("ftyp", ftyp_payload);
    std::vector<std::uint8_t> mdat_payload;
    for (const auto& sample : samples) {
        appendBytes(mdat_payload, sample);
    }
    const auto mdat = makeBox("mdat", mdat_payload);

    std::vector<std::uint8_t> stsd_payload(4);
    appendBe32(stsd_payload, 1);
    appendBe32(stsd_payload, 8);
    stsd_payload.insert(stsd_payload.end(), {'d', 'j', 'm', 'd'});

    std::vector<std::uint8_t> stsz_payload(4);
    appendBe32(stsz_payload, 0);
    appendBe32(stsz_payload, static_cast<std::uint32_t>(samples.size()));
    for (const auto& sample : samples) {
        appendBe32(stsz_payload, static_cast<std::uint32_t>(sample.size()));
    }

    std::vector<std::uint8_t> stsc_payload(4);
    appendBe32(stsc_payload, 1);
    appendBe32(stsc_payload, 1);
    appendBe32(stsc_payload, 1);
    appendBe32(stsc_payload, 1);

    std::vector<std::uint8_t> stco_payload(4);
    appendBe32(stco_payload, static_cast<std::uint32_t>(samples.size()));
    std::uint32_t chunk_offset =
        static_cast<std::uint32_t>(ftyp.size() + 8U);
    for (const auto& sample : samples) {
        appendBe32(stco_payload, chunk_offset);
        chunk_offset += static_cast<std::uint32_t>(sample.size());
    }

    std::vector<std::uint8_t> stbl_payload;
    appendBytes(stbl_payload, makeBox("stsd", stsd_payload));
    appendBytes(stbl_payload, makeBox("stsz", stsz_payload));
    appendBytes(stbl_payload, makeBox("stsc", stsc_payload));
    appendBytes(stbl_payload, makeBox("stco", stco_payload));
    const auto stbl = makeBox("stbl", stbl_payload);
    const auto minf = makeBox("minf", stbl);
    const auto mdia = makeBox("mdia", minf);
    const auto trak = makeBox("trak", mdia);
    const auto moov = makeBox("moov", trak);

    std::vector<std::uint8_t> output;
    appendBytes(output, ftyp);
    appendBytes(output, mdat);
    appendBytes(output, moov);
    return output;
}

std::vector<std::uint8_t> makeDjiMetadataMp4(
    const std::string& proto_file_name = "dvtm_oqb101.proto",
    bool proto3_zero_defaults = false,
    bool omit_vsync_message = false,
    bool omit_readout_message = false) {
    return makeDjiMetadataMp4FromSamples({makeOqb101ProductMetaSample(
        proto_file_name, proto3_zero_defaults, omit_vsync_message,
        omit_readout_message)});
}

std::vector<std::uint8_t> makeClassicDng(ByteOrder order) {
    const std::string xmp = makeXmp();
    const auto calibration = makeCalibration(order);
    const auto attitude = makeAttitude(order);
    constexpr std::size_t ifd_offset = 8;
    constexpr std::size_t ifd_size = 2 + 3 * 12 + 4;
    const std::size_t xmp_offset = ifd_offset + ifd_size;
    const std::size_t calibration_offset = xmp_offset + xmp.size();
    const std::size_t attitude_offset = calibration_offset + calibration.size();
    std::vector<std::uint8_t> bytes(attitude_offset + attitude.size());

    bytes[0] = order == ByteOrder::little_endian ? 'I' : 'M';
    bytes[1] = bytes[0];
    put16(bytes, 2, 42, order);
    put32(bytes, 4, static_cast<std::uint32_t>(ifd_offset), order);
    put16(bytes, ifd_offset, 3, order);

    auto entry = [&](std::size_t index, std::uint16_t tag,
                     std::uint32_t count, std::uint32_t offset) {
        const std::size_t base = ifd_offset + 2 + index * 12;
        put16(bytes, base, tag, order);
        put16(bytes, base + 2, 7, order);  // TIFF 未定义类型
        put32(bytes, base + 4, count, order);
        put32(bytes, base + 8, offset, order);
    };
    entry(0, panostitchkit::kXmpTag, static_cast<std::uint32_t>(xmp.size()),
          static_cast<std::uint32_t>(xmp_offset));
    entry(1, panostitchkit::kDjiPanoCalibrationTag,
          static_cast<std::uint32_t>(calibration.size()),
          static_cast<std::uint32_t>(calibration_offset));
    entry(2, panostitchkit::kDjiDeviceAttitudeTag,
          static_cast<std::uint32_t>(attitude.size()),
          static_cast<std::uint32_t>(attitude_offset));
    put32(bytes, ifd_offset + 2 + 3 * 12, 0, order);

    std::memcpy(bytes.data() + xmp_offset, xmp.data(), xmp.size());
    std::memcpy(bytes.data() + calibration_offset,
                calibration.data(), calibration.size());
    std::memcpy(bytes.data() + attitude_offset, attitude.data(), attitude.size());
    return bytes;
}

std::vector<std::uint8_t> makeBigTiff(ByteOrder order) {
    const std::string xmp = makeXmp();
    const auto calibration = makeCalibration(order);
    const auto attitude = makeAttitude(order);
    constexpr std::size_t ifd_offset = 16;
    constexpr std::size_t ifd_size = 8 + 3 * 20 + 8;
    const std::size_t xmp_offset = ifd_offset + ifd_size;
    const std::size_t calibration_offset = xmp_offset + xmp.size();
    const std::size_t attitude_offset = calibration_offset + calibration.size();
    std::vector<std::uint8_t> bytes(attitude_offset + attitude.size());

    bytes[0] = order == ByteOrder::little_endian ? 'I' : 'M';
    bytes[1] = bytes[0];
    put16(bytes, 2, 43, order);
    put16(bytes, 4, 8, order);
    put16(bytes, 6, 0, order);
    put64(bytes, 8, ifd_offset, order);
    put64(bytes, ifd_offset, 3, order);

    auto entry = [&](std::size_t index, std::uint16_t tag,
                     std::uint64_t count, std::uint64_t offset) {
        const std::size_t base = ifd_offset + 8 + index * 20;
        put16(bytes, base, tag, order);
        put16(bytes, base + 2, 7, order);
        put64(bytes, base + 4, count, order);
        put64(bytes, base + 12, offset, order);
    };
    entry(0, panostitchkit::kXmpTag, xmp.size(), xmp_offset);
    entry(1, panostitchkit::kDjiPanoCalibrationTag,
          calibration.size(), calibration_offset);
    entry(2, panostitchkit::kDjiDeviceAttitudeTag,
          attitude.size(), attitude_offset);
    put64(bytes, ifd_offset + 8 + 3 * 20, 0, order);

    std::memcpy(bytes.data() + xmp_offset, xmp.data(), xmp.size());
    std::memcpy(bytes.data() + calibration_offset,
                calibration.data(), calibration.size());
    std::memcpy(bytes.data() + attitude_offset, attitude.data(), attitude.size());
    return bytes;
}

void verifyParsedDng(const panostitchkit::DngMetadata& metadata,
                     ByteOrder expected_order,
                     bool expected_bigtiff) {
    CHECK(metadata.byte_order == expected_order);
    CHECK(metadata.is_bigtiff == expected_bigtiff);
    CHECK(metadata.attitude.has_value());
    CHECK(metadata.calibration.has_value());
    CHECK(metadata.xmp.readout_timer == 123456U);
    CHECK(metadata.xmp.sensor_direction == -1);
    CHECK(metadata.xmp.imu_sampling_rate == 400U);
    CHECK(metadata.xmp.itd_value == -37);
    CHECK(metadata.xmp.sensor_width == 3840U);
    CHECK(metadata.xmp.sensor_height == 1920U);
    CHECK(metadata.xmp.eposure_ei_mode == 7U);

    if (metadata.attitude) {
        CHECK(metadata.attitude->word0 == 0x11223344U);
        CHECK(metadata.attitude->word1 == 0xAABBCCDDU);
        CHECK(metadata.attitude->packedWordsLowFirst() == 0xAABBCCDD11223344ULL);
        CHECK(metadata.attitude->imu_to_world.size() == 2);
        CHECK(near(metadata.attitude->imu_to_world[0].w, 1.0));
        CHECK(near(metadata.attitude->imu_to_world[0].x, 0.1));
        CHECK(near(metadata.attitude->imu_to_world[0].y, 0.2));
        CHECK(near(metadata.attitude->imu_to_world[0].z, 0.3));
        CHECK(near(metadata.attitude->trailing_scalar, 42.25));
    }
    if (metadata.calibration) {
        const auto& master = metadata.calibration->master;
        const auto& slave = metadata.calibration->slave;
        CHECK(near(master.cx, 1001.0));
        CHECK(near(master.fx, 1003.0));
        CHECK(master.radial_count == 2);
        CHECK(master.tangential_count == 2);
        CHECK(master.calibration_temperature == -12);
        CHECK(master.image_width == 3840);
        CHECK(master.image_height == 1920);
        CHECK(near(master.camera_extrinsic.w, 0.9));
        CHECK(near(master.camera_extrinsic.x, 0.1));
        CHECK(near(master.camera_imu_extrinsic.z, 0.6));
        CHECK(master.camera_imu_calibration_enabled);
        CHECK(!master.temperature_compensation_enabled);
        CHECK(slave.temperature_compensation_enabled);
        CHECK(near(slave.cx, 2001.0));
        CHECK(near(slave.coefficients_1d8[13], 2053.0));
    }
}

void testMetadataBlobs() {
    for (const ByteOrder order : {ByteOrder::little_endian,
                                  ByteOrder::big_endian}) {
        const auto attitude_blob = makeAttitude(order);
        auto attitude = panostitchkit::parseDeviceAttitude(
            attitude_blob.data(), attitude_blob.size(), order);
        CHECK(attitude.ok());
        if (attitude) {
            CHECK(attitude.value().imu_to_world.size() == 2);
            CHECK(near(attitude.value().imu_to_world[1].x, -0.5));
        }

        const auto calibration_blob = makeCalibration(order);
        auto calibration = panostitchkit::parsePanoramaCalibration(
            calibration_blob.data(), calibration_blob.size(), order);
        CHECK(calibration.ok());
        if (calibration) {
            CHECK(near(calibration.value().master.yaw, 1008.0));
            CHECK(near(calibration.value().slave.pitch, 2006.0));
        }
    }

    auto malformed = makeAttitude(ByteOrder::little_endian);
    put32(malformed, 8, 201, ByteOrder::little_endian);
    CHECK(!panostitchkit::parseDeviceAttitude(
               malformed.data(), malformed.size(), ByteOrder::little_endian)
               .ok());

    auto short_calibration = makeCalibration(ByteOrder::little_endian);
    short_calibration.resize(panostitchkit::kFactoryCalibrationRecordSize);
    CHECK(!panostitchkit::parsePanoramaCalibration(
               short_calibration.data(), short_calibration.size(),
               ByteOrder::little_endian)
               .ok());
}

void testTiffReaders() {
    for (const ByteOrder order : {ByteOrder::little_endian,
                                  ByteOrder::big_endian}) {
        const auto bytes = makeClassicDng(order);
        auto metadata = panostitchkit::parseDngMetadata(bytes.data(), bytes.size());
        CHECK(metadata.ok());
        if (metadata) {
            verifyParsedDng(metadata.value(), order, false);
            auto innate = panostitchkit::makeInnateMetadata(metadata.value());
            CHECK(innate.ok());
            if (innate) {
                CHECK(near(innate.value().sensor_frame_rate, 30.0));
                CHECK(innate.value().lro_value == 4702);
                CHECK(innate.value().panorama_grid_width == 240);
                CHECK(innate.value().calibration_width == 3840);
                CHECK(innate.value().camera_lens_type == 8);
            }
        }
    }

    const auto big = makeBigTiff(ByteOrder::little_endian);
    auto big_metadata = panostitchkit::parseDngMetadata(big.data(), big.size());
    CHECK(big_metadata.ok());
    if (big_metadata) {
        verifyParsedDng(big_metadata.value(), ByteOrder::little_endian, true);
    }

    const std::uint8_t invalid[] = {'N', 'O', 0, 0, 0, 0, 0, 0};
    CHECK(!panostitchkit::parseDngMetadata(invalid, sizeof(invalid)).ok());
}

void testQuaternionMath() {
    constexpr double pi = 3.14159265358979323846;
    const panostitchkit::Quaternion identity{};
    const panostitchkit::Quaternion quarter_turn{
        0.0, 0.0, std::sin(pi / 4.0), std::cos(pi / 4.0)};
    const auto rotated = panostitchkit::rotate(quarter_turn, {1.0, 0.0, 0.0});
    CHECK(near(rotated.x, 0.0));
    CHECK(near(rotated.y, 1.0));
    CHECK(near(rotated.z, 0.0));

    const auto matrix = panostitchkit::rotationMatrixColumnMajor(quarter_turn);
    CHECK(near(matrix(0, 0), 0.0));
    CHECK(near(matrix(1, 0), 1.0));
    CHECK(near(matrix(0, 1), -1.0));

    const panostitchkit::Quaternion half_turn{0.0, 0.0, 1.0, 0.0};
    const auto halfway = panostitchkit::slerpDjiCompatible(identity, half_turn, 0.5);
    CHECK(near(std::abs(halfway.z), std::sqrt(0.5), 1.0e-5));
    CHECK(near(std::abs(halfway.w), std::sqrt(0.5), 1.0e-5));

    const auto correction = panostitchkit::viewHoldCorrection(
        quarter_turn, half_turn);
    const auto corrected = panostitchkit::rotate(correction, {1.0, 0.0, 0.0});
    CHECK(near(corrected.x, 0.0, 1.0e-5));
    CHECK(near(corrected.y, 1.0, 1.0e-5));

    const auto yaw = panostitchkit::djiExtrinsicRotation(0.0, 90.0, 0.0);
    const auto yawed = panostitchkit::transform(yaw, {0.0, 0.0, 1.0});
    CHECK(near(yawed.x, 1.0));
    CHECK(near(yawed.y, 0.0));
    CHECK(near(yawed.z, 0.0));
    const auto yaw_quaternion = panostitchkit::djiExtrinsicQuaternion(
        0.0, 90.0, 0.0);
    const auto yawed_by_quaternion = panostitchkit::rotate(
        yaw_quaternion, {0.0, 0.0, 1.0});
    CHECK(near(yawed_by_quaternion.x, 1.0));
}

void testDjiEisPrimitives() {
    constexpr double pi = 3.14159265358979323846;
    const double half_sqrt = std::sin(pi / 4.0);
    const panostitchkit::Quaternion identity{};

    // 轴置换数值来自 DJIStudio 1.1.45 对应函数的逐字段写入顺序。
    const panostitchkit::Quaternion camera{1.0, 2.0, 3.0, 4.0};
    const auto gimbal = panostitchkit::djiEisCameraToGimbal(camera);
    CHECK(near(gimbal.x, 3.0));
    CHECK(near(gimbal.y, 1.0));
    CHECK(near(gimbal.z, 2.0));
    CHECK(near(gimbal.w, 4.0));
    const auto camera_round_trip =
        panostitchkit::djiEisGimbalToCamera(gimbal);
    CHECK(near(camera_round_trip.x, camera.x));
    CHECK(near(camera_round_trip.y, camera.y));
    CHECK(near(camera_round_trip.z, camera.z));
    CHECK(near(camera_round_trip.w, camera.w));

    // Studio 的 inverse 除以长度，因此缩放后的单位姿态仍得到单位逆姿态。
    const auto scaled_inverse = panostitchkit::djiEisQuaternionInverse(
        {0.0, 0.0, 0.0, 2.0});
    CHECK(near(scaled_inverse.x, 0.0));
    CHECK(near(scaled_inverse.y, 0.0));
    CHECK(near(scaled_inverse.z, 0.0));
    CHECK(near(scaled_inverse.w, 1.0));

    const auto tiny_product = panostitchkit::djiEisQuaternionMultiply(
        {0.0, 0.0, 0.0, 1.0e-6}, identity);
    CHECK(near(tiny_product.x, 0.0));
    CHECK(near(tiny_product.y, 0.0));
    CHECK(near(tiny_product.z, 0.0));
    CHECK(near(tiny_product.w, 1.0));

    // 此用例区分“原始输入点积”和“先归一化再点积”两种实现。
    const auto raw_dot_slerp = panostitchkit::djiEisQuaternionSlerp(
        {0.0, 0.0, 0.0, 2.0}, {0.0, 0.0, 1.0, 0.0}, 0.5);
    CHECK(near(raw_dot_slerp.z, 0.4472135955, 1.0e-6));
    CHECK(near(raw_dot_slerp.w, 0.8944271910, 1.0e-6));

    const panostitchkit::Quaternion gimbal_z_90{
        0.0, 0.0, half_sqrt, half_sqrt};
    panostitchkit::DjiEisSliceRotationOptions options;
    options.reference_index = 0;
    auto rotations = panostitchkit::buildDjiEisSliceRotations(
        {identity, gimbal_z_90}, options);
    CHECK(rotations.ok());
    if (rotations) {
        CHECK(rotations.value().size() == 2);
        const auto& first = rotations.value()[0];
        CHECK(near(first(0, 0), 1.0));
        CHECK(near(first(1, 1), 1.0));
        CHECK(near(first(2, 2), 1.0));
        CHECK(near(first(3, 3), 1.0));

        // Gimbal Z+90 经过轴置换后是 Camera Y+90。
        const auto& second = rotations.value()[1];
        CHECK(near(second(0, 0), 0.0, 1.0e-5));
        CHECK(near(second(2, 0), -1.0, 1.0e-5));
        CHECK(near(second(0, 2), 1.0, 1.0e-5));
        CHECK(near(second(1, 1), 1.0, 1.0e-5));
        CHECK(near(second(3, 3), 1.0));
    }

    auto external =
        panostitchkit::buildDjiEisSliceRotationsWithExternalReference(
            {identity, gimbal_z_90}, gimbal_z_90);
    CHECK(external.ok());
    if (external) {
        // 外部参考不必是 index 0；参考姿态自身应落为单位矩阵，另一项保留
        // 逆向相对旋转。该接口只锁定可移植 fallback，不把它冒充正式 D*E。
        CHECK(near(external.value()[1](0, 0), 1.0, 1.0e-6));
        CHECK(near(external.value()[1](1, 1), 1.0, 1.0e-6));
        CHECK(near(external.value()[1](2, 2), 1.0, 1.0e-6));
        CHECK(near(external.value()[0](0, 2), -1.0, 1.0e-5));
        CHECK(near(external.value()[0](2, 0), 1.0, 1.0e-5));
    }
    CHECK(!panostitchkit::buildDjiEisSliceRotationsWithExternalReference(
               {identity}, {0.0, 0.0, 0.0, 0.0})
               .ok());

    panostitchkit::PanoramaCalibration native_calibration;
    native_calibration.master.fx = native_calibration.master.fy = 1000;
    native_calibration.slave.fx = native_calibration.slave.fy = 1000;
    native_calibration.master.calibration_temperature = -1000;
    native_calibration.slave.calibration_temperature = -1000;
    native_calibration.slave.pitch = 90.001914978027344;
    native_calibration.slave.yaw = -179.96781921386719;
    native_calibration.slave.roll = 0.25080037117004395;
    native_calibration.master.pitch = 90.076484680175781;
    native_calibration.master.yaw = 0.16214357316493988;
    native_calibration.master.roll = 0.79082530736923218;
    auto native_post = panostitchkit::makeDjiOq101PanoRollingOptions(native_calibration);
    CHECK(native_post.ok());
    if (native_post) {
        const auto& slave = rolling_slice_1211_fixture::cases[0];
        const auto& master = rolling_slice_1211_fixture::cases[1];
        CHECK(std::memcmp(&native_post.value().slave_post_rotation_0, &slave.post0, sizeof(slave.post0)) == 0);
        CHECK(std::memcmp(&native_post.value().slave_post_rotation_1, &slave.post1, sizeof(slave.post1)) == 0);
        CHECK(std::memcmp(&native_post.value().master_post_rotation_0, &master.post0, sizeof(master.post0)) == 0);
        CHECK(std::memcmp(&native_post.value().master_post_rotation_1, &master.post1, sizeof(master.post1)) == 0);
    }

    // Independent native captures isolate matrix construction from temporal sampling.
    for (const auto& fixture : rolling_slice_1211_fixture::cases) {
        panostitchkit::DjiEisSliceRotationOptions native_options;
        native_options.reference_index = 1;
        native_options.post_rotation_0 = fixture.post0;
        native_options.post_rotation_1 = fixture.post1;
        auto result = panostitchkit::buildDjiEisSliceRotations(
            {fixture.samples.begin(), fixture.samples.end()}, native_options);
        CHECK(result.ok());
        if (result) {
            CHECK(result.value().size() == 3);
            for (std::size_t i = 0; i < 3; ++i) {
                CHECK(std::memcmp(result.value()[i].values.data(),
                    fixture.words.data() + i * 16, 16 * sizeof(float)) == 0);
            }
        }
    }

    // 1.2.11 非交换旋转链序：X90 * Z90 * Y90，随后再做轴置换。
    options.post_rotation_0 = {half_sqrt, 0.0, 0.0, half_sqrt};
    options.post_rotation_1 = {0.0, half_sqrt, 0.0, half_sqrt};
    auto ordered = panostitchkit::buildDjiEisSliceRotations(
        {identity, gimbal_z_90}, options);
    CHECK(ordered.ok());
    if (ordered) {
        const auto& matrix = ordered.value()[1];
        CHECK(near(matrix(0, 0), 0.0, 1.0e-5));
        CHECK(near(matrix(1, 0), 0.0, 1.0e-5));
        CHECK(near(matrix(0, 1), 0.0, 1.0e-5));
        CHECK(near(matrix(1, 1), 1.0, 1.0e-5));
        CHECK(near(matrix(2, 0), -1.0, 1.0e-5));
        CHECK(near(matrix(0, 2), 1.0, 1.0e-5));
        CHECK(near(matrix(2, 2), 0.0, 1.0e-5));
    }

    panostitchkit::DjiEisSliceRotationOptions identity_options;
    auto dual = panostitchkit::buildDjiEisDualCameraSliceRotations(
        {identity, gimbal_z_90}, identity_options,
        {identity}, identity_options);
    CHECK(dual.ok());
    if (dual) {
        CHECK(dual.value().master.size() == 2);
        CHECK(dual.value().slave.size() == 1);
        CHECK(near(dual.value().master[1](2, 0), -1.0, 1.0e-5));
        CHECK(near(dual.value().slave[0](2, 0), 0.0, 1.0e-5));
        CHECK(near(dual.value().slave[0](2, 2), 1.0, 1.0e-5));
    }

    CHECK(!panostitchkit::buildDjiEisSliceRotations({}, options).ok());
    panostitchkit::DjiEisSliceRotationOptions invalid_reference;
    invalid_reference.reference_index = 1;
    CHECK(!panostitchkit::buildDjiEisSliceRotations(
               {identity}, invalid_reference)
               .ok());

    // quaternionMul 对长度小于 1e-5 的乘积回退为单位四元数；后置旋转
    // 退化时也必须保留这一产品行为，而不是生成全零矩阵或 NaN。
    panostitchkit::DjiEisSliceRotationOptions degenerate_post;
    degenerate_post.post_rotation_0 = {0.0, 0.0, 0.0, 0.0};
    auto degenerate_rotation = panostitchkit::buildDjiEisSliceRotations(
        {gimbal_z_90}, degenerate_post);
    CHECK(degenerate_rotation.ok());
    if (degenerate_rotation) {
        const auto& matrix = degenerate_rotation.value().front();
        CHECK(near(matrix(0, 0), 1.0));
        CHECK(near(matrix(1, 1), 1.0));
        CHECK(near(matrix(2, 2), 1.0));
        CHECK(near(matrix(3, 3), 1.0));
    }

    // 以下逐帧数值来自 Rosetta 下直接调用 DJI Studio 1.1.45 内嵌 EIS。
    const auto axis_angle = [](double x, double y, double z, double angle) {
        const double sine = std::sin(angle * 0.5);
        return panostitchkit::Quaternion{
            x * sine, y * sine, z * sine, std::cos(angle * 0.5)};
    };
    const auto anchor_z = axis_angle(0.0, 0.0, 1.0, 0.30);
    const auto replacement = axis_angle(0.0, 0.0, 1.0, -0.45);
    const auto z_ramp = [&axis_angle](double first_angle,
                                      double last_angle,
                                      std::size_t count) {
        std::vector<panostitchkit::Quaternion> values;
        values.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double t = count == 1
                ? 0.0
                : static_cast<double>(index) /
                      static_cast<double>(count - 1U);
            values.push_back(axis_angle(
                0.0, 0.0, 1.0,
                first_angle + (last_angle - first_angle) * t));
        }
        return values;
    };

    // VideoMode=0：30 fps 产生 45 帧 SQUAD 节点间隔和 60 帧滤波半径。
    // 非恒定前/后锚点的前 12 帧是产品逐帧 golden，不再局限于恒定锚点。
    panostitchkit::DjiDirectionLockState panoramic;
    std::vector<panostitchkit::Quaternion> panoramic_front =
        z_ramp(-0.60, 0.00, 128);
    std::vector<panostitchkit::Quaternion> panoramic_back =
        z_ramp(0.00, 0.60, 128);
    constexpr std::array<double, 12> panoramic_cosine{
        0.999997209996, 0.999997362007, 0.999975643226,
        0.999931744752, 0.999865388175, 0.999776325935,
        0.999664341634, 0.999529250394, 0.999370899154,
        0.999189166701, 0.998983964184, 0.998755235204,
    };
    constexpr std::array<double, 12> panoramic_sine{
        -0.002362202528, 0.002296949862, 0.006979466651,
        0.011683571215, 0.016407483943, 0.021149423158,
        0.025907606310, 0.030680247839, 0.035465559677,
        0.040261757876, 0.045067053417, 0.049879656699,
    };
    for (std::int32_t frame_index = 0; frame_index < 12; ++frame_index) {
        panostitchkit::DjiDirectionLockFrame frame;
        frame.frame_index = frame_index;
        frame.current_attitudes.push_back(identity);
        auto locked = panostitchkit::updateDjiDirectionLock(
            panoramic, frame, panoramic_front, panoramic_back);
        CHECK(locked.ok());
        if (locked) {
            CHECK(near(locked.value()(0, 0),
                       panoramic_cosine[static_cast<std::size_t>(frame_index)],
                       2.0e-6));
            CHECK(near(locked.value()(1, 0),
                       panoramic_sine[static_cast<std::size_t>(frame_index)],
                       2.0e-6));
            CHECK(near(locked.value()(0, 1),
                       -panoramic_sine[static_cast<std::size_t>(frame_index)],
                       2.0e-6));
        }
    }
    CHECK(panoramic.panoramic_knot_frames[0] == -45);
    CHECK(panoramic.panoramic_knot_frames[1] == 0);
    CHECK(panoramic.panoramic_knot_frames[2] == 45);
    CHECK(panoramic.panoramic_knot_frames[3] == 90);
    CHECK(panoramic.update_count == 12);

    constexpr std::array<std::int32_t, 9> sparse_frames{
        15, 30, 45, 60, 75, 90, 105, 120, 135};
    constexpr std::array<double, 9> sparse_cosine{
        0.997605064992, 0.990102976246, 0.978703669063,
        0.963998898624, 0.947364492597, 0.934103515597,
        0.929852972105, 0.931994264049, 0.934103515597,
    };
    constexpr std::array<double, 9> sparse_sine{
        0.069167436716, 0.140342781893, 0.205278172639,
        0.265906230561, 0.320157021109, 0.357002271910,
        0.367931311888, 0.362473022140, 0.357002271910,
    };
    std::size_t sparse_index = 0;
    for (std::int32_t frame_index = 12; frame_index <= 135;
         ++frame_index) {
        panostitchkit::DjiDirectionLockFrame frame;
        frame.frame_index = frame_index;
        frame.current_attitudes.push_back(identity);
        auto locked = panostitchkit::updateDjiDirectionLock(
            panoramic, frame, panoramic_front, panoramic_back);
        CHECK(locked.ok());
        if (locked && sparse_index < sparse_frames.size() &&
            frame_index == sparse_frames[sparse_index]) {
            CHECK(near(locked.value()(0, 0),
                       sparse_cosine[sparse_index], 2.0e-6));
            CHECK(near(locked.value()(1, 0),
                       sparse_sine[sparse_index], 2.0e-6));
            ++sparse_index;
        }
    }
    CHECK(sparse_index == sparse_frames.size());
    CHECK(panoramic.panoramic_knot_frames[0] == 90);
    CHECK(panoramic.panoramic_knot_frames[1] == 135);
    CHECK(panoramic.panoramic_knot_frames[2] == 180);
    CHECK(panoramic.panoramic_knot_frames[3] == 225);

    // Studio 先把 float 帧率提升为 double 再计算 1.5 倍间隔，因此
    // 29.97 fps 截断为 44；窗口只平移一次，倒退或越过第四节点则重建。
    panostitchkit::DjiDirectionLockState discontinuous_pan;
    discontinuous_pan.output_frame_rate = 29.97F;
    std::vector<panostitchkit::Quaternion> identity_front(256, identity);
    std::vector<panostitchkit::Quaternion> identity_back(256, identity);
    const auto update_discontinuous_pan =
        [&](std::int32_t frame_index) {
            panostitchkit::DjiDirectionLockFrame frame;
            frame.frame_index = frame_index;
            frame.current_attitudes.push_back(identity);
            return panostitchkit::updateDjiDirectionLock(
                discontinuous_pan, frame, identity_front, identity_back);
        };
    CHECK(update_discontinuous_pan(-17).ok());
    CHECK(discontinuous_pan.panoramic_knot_frames ==
          (std::array<std::int32_t, 4>{-61, -17, 27, 71}));
    CHECK(update_discontinuous_pan(27).ok());
    CHECK(discontinuous_pan.panoramic_knot_frames ==
          (std::array<std::int32_t, 4>{-17, 27, 71, 115}));
    CHECK(update_discontinuous_pan(-18).ok());
    CHECK(discontinuous_pan.panoramic_knot_frames ==
          (std::array<std::int32_t, 4>{-62, -18, 26, 70}));
    CHECK(update_discontinuous_pan(200).ok());
    CHECK(discontinuous_pan.panoramic_knot_frames ==
          (std::array<std::int32_t, 4>{156, 200, 244, 288}));

    // 带俯仰/横滚的动态锚点仍只保留水平 heading；这组 golden 同时
    // 约束过滤后水平化，而不只是纯 Z 轴的简化情形。
    const auto mixed_ramp = [&axis_angle](std::size_t count) {
        std::vector<panostitchkit::Quaternion> values;
        values.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double t = count == 1
                ? 0.0
                : static_cast<double>(index) /
                      static_cast<double>(count - 1U);
            const auto yaw = axis_angle(
                0.0, 0.0, 1.0, -0.75 + 1.50 * t);
            const auto pitch = axis_angle(
                0.0, 1.0, 0.0,
                0.35 * std::sin(t * 6.283185307179586));
            const auto roll = axis_angle(
                1.0, 0.0, 0.0, -0.25 + 0.50 * t);
            values.push_back(panostitchkit::djiEisQuaternionMultiply(
                yaw, panostitchkit::djiEisQuaternionMultiply(
                         pitch, roll)));
        }
        return values;
    };
    panostitchkit::DjiDirectionLockState mixed_state;
    auto mixed_front = mixed_ramp(128);
    auto mixed_back = mixed_front;
    constexpr std::array<double, 6> mixed_cosine{
        0.999951577559, 0.999959740839, 0.999967935518,
        0.999975829304, 0.999983094784, 0.999989415692,
    };
    constexpr std::array<double, 6> mixed_sine{
        0.009840860606, 0.008973109950, 0.008007991950,
        0.006952755370, 0.005814649359, 0.004600924272,
    };
    for (std::int32_t frame_index = 0; frame_index < 6; ++frame_index) {
        panostitchkit::DjiDirectionLockFrame frame;
        frame.frame_index = frame_index;
        frame.current_attitudes.push_back(identity);
        auto locked = panostitchkit::updateDjiDirectionLock(
            mixed_state, frame, mixed_front, mixed_back);
        CHECK(locked.ok());
        if (locked) {
            CHECK(near(locked.value()(0, 0),
                       mixed_cosine[static_cast<std::size_t>(frame_index)],
                       3.0e-6));
            CHECK(near(locked.value()(1, 0),
                       mixed_sine[static_cast<std::size_t>(frame_index)],
                       3.0e-6));
        }
    }

    // 空锚点把四个节点都夹到当前帧，因此每帧直接跟随 current.front；
    // previous/next 或 sampled_attitude 不会误入 panoramic 分支。
    panostitchkit::DjiDirectionLockState current_only;
    std::vector<panostitchkit::Quaternion> empty_front;
    std::vector<panostitchkit::Quaternion> empty_back;
    const std::array<double, 5> current_angles{0.0, 0.30, 0.60, -0.45, 0.0};
    for (std::int32_t frame_index = 0; frame_index < 5; ++frame_index) {
        panostitchkit::DjiDirectionLockFrame frame;
        frame.frame_index = frame_index;
        frame.current_attitudes.push_back(axis_angle(
            0.0, 0.0, 1.0,
            current_angles[static_cast<std::size_t>(frame_index)]));
        frame.sampled_attitude = replacement;
        auto locked = panostitchkit::updateDjiDirectionLock(
            current_only, frame, empty_front, empty_back);
        CHECK(locked.ok());
        if (locked) {
            CHECK(near(locked.value()(0, 0),
                       std::cos(current_angles[
                           static_cast<std::size_t>(frame_index)]),
                       1.0e-6));
            CHECK(near(locked.value()(1, 0),
                       std::sin(current_angles[
                           static_cast<std::size_t>(frame_index)]),
                       1.0e-6));
        }
    }

    // DJI 水平化不是全域的标准 ZYX yaw：全景分支在两条相机轴之间按
    // 0.5 投影阈值切换，延时分支使用叉积投影及 0.5/√3/2 滞回。
    const auto high_pitch = panostitchkit::djiEisQuaternionMultiply(
        axis_angle(0.0, 0.0, 1.0, -1.20),
        panostitchkit::djiEisQuaternionMultiply(
            axis_angle(0.0, 1.0, 0.0, 1.20),
            axis_angle(1.0, 0.0, 0.0, 0.80)));
    panostitchkit::DjiDirectionLockFrame high_pitch_frame;
    high_pitch_frame.current_attitudes.push_back(high_pitch);
    high_pitch_frame.sampled_attitude = high_pitch;
    panostitchkit::DjiDirectionLockState high_pitch_pan;
    std::vector<panostitchkit::Quaternion> high_pitch_front;
    std::vector<panostitchkit::Quaternion> high_pitch_back;
    auto high_pitch_pan_matrix = panostitchkit::updateDjiDirectionLock(
        high_pitch_pan, high_pitch_frame,
        high_pitch_front, high_pitch_back);
    CHECK(high_pitch_pan_matrix.ok());
    if (high_pitch_pan_matrix) {
        CHECK(near(high_pitch_pan_matrix.value()(0, 0),
                   0.447809452090, 1.0e-6));
        CHECK(near(high_pitch_pan_matrix.value()(1, 0),
                   0.894129014527, 1.0e-6));
    }
    panostitchkit::DjiDirectionLockState high_pitch_hyper;
    high_pitch_hyper.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    high_pitch_front.clear();
    high_pitch_back.clear();
    auto high_pitch_hyper_matrix = panostitchkit::updateDjiDirectionLock(
        high_pitch_hyper, high_pitch_frame,
        high_pitch_front, high_pitch_back);
    CHECK(high_pitch_hyper_matrix.ok());
    if (high_pitch_hyper_matrix) {
        CHECK(near(high_pitch_hyper_matrix.value()(0, 0),
                   -0.383904667277, 1.0e-6));
        CHECK(near(high_pitch_hyper_matrix.value()(1, 0),
                   -0.923372734297, 1.0e-6));
    }

    // product 53.0.0 把第二水平参考轴从 -Y 翻为 +Y；全景首帧还会
    // 强制选择该轴。以下高俯仰输入同时区分两种产品分支。
    panostitchkit::DjiDirectionLockFrame product_53_frame = high_pitch_frame;
    product_53_frame.product_53_0_0 = true;
    panostitchkit::DjiDirectionLockState product_53_pan;
    high_pitch_front.clear();
    high_pitch_back.clear();
    auto product_53_pan_matrix = panostitchkit::updateDjiDirectionLock(
        product_53_pan, product_53_frame,
        high_pitch_front, high_pitch_back);
    CHECK(product_53_pan_matrix.ok());
    if (product_53_pan_matrix) {
        CHECK(near(product_53_pan_matrix.value()(0, 0),
                   -0.447809457779, 1.0e-6));
        CHECK(near(product_53_pan_matrix.value()(1, 0),
                   -0.894129037857, 1.0e-6));
        CHECK(product_53_pan.panoramic_horizontal_axis == 1);
    }
    panostitchkit::DjiDirectionLockState product_53_hyper;
    product_53_hyper.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    high_pitch_front.clear();
    high_pitch_back.clear();
    auto product_53_hyper_matrix = panostitchkit::updateDjiDirectionLock(
        product_53_hyper, product_53_frame,
        high_pitch_front, high_pitch_back);
    CHECK(product_53_hyper_matrix.ok());
    if (product_53_hyper_matrix) {
        CHECK(near(product_53_hyper_matrix.value()(0, 0),
                   0.383904665709, 1.0e-6));
        CHECK(near(product_53_hyper_matrix.value()(1, 0),
                   0.923372745514, 1.0e-6));
    }

    const auto pitch_singularity =
        panostitchkit::djiEisQuaternionMultiply(
            axis_angle(0.0, 0.0, 1.0, 0.70),
            panostitchkit::djiEisQuaternionMultiply(
                axis_angle(0.0, 1.0, 0.0, pi * 0.5),
                axis_angle(1.0, 0.0, 0.0, -0.90)));
    panostitchkit::DjiDirectionLockFrame singular_frame;
    singular_frame.current_attitudes.push_back(pitch_singularity);
    singular_frame.sampled_attitude = pitch_singularity;
    panostitchkit::DjiDirectionLockState singular_pan;
    high_pitch_front.clear();
    high_pitch_back.clear();
    auto singular_pan_matrix = panostitchkit::updateDjiDirectionLock(
        singular_pan, singular_frame, high_pitch_front, high_pitch_back);
    CHECK(singular_pan_matrix.ok());
    if (singular_pan_matrix) {
        CHECK(near(singular_pan_matrix.value()(0, 0),
                   0.029199522301, 1.0e-6));
        CHECK(near(singular_pan_matrix.value()(1, 0),
                   -0.999573603042, 1.0e-6));
    }
    panostitchkit::DjiDirectionLockState singular_hyper;
    singular_hyper.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    high_pitch_front.clear();
    high_pitch_back.clear();
    auto singular_hyper_matrix = panostitchkit::updateDjiDirectionLock(
        singular_hyper, singular_frame, high_pitch_front, high_pitch_back);
    CHECK(singular_hyper_matrix.ok());
    if (singular_hyper_matrix) {
        CHECK(near(singular_hyper_matrix.value()(0, 0),
                   -0.029199522301, 1.0e-6));
        CHECK(near(singular_hyper_matrix.value()(1, 0),
                   0.999573603042, 1.0e-6));
    }

    // identityQuaternion 会原地把首帧物理向量修正到连续半球，并把当前
    // 姿态写入跨帧 continuity_anchor；这就是内部首次调用锚点更新。
    panostitchkit::DjiDirectionLockState sign_state;
    panostitchkit::DjiDirectionLockFrame sign_frame;
    sign_frame.current_attitudes.push_back(anchor_z);
    const panostitchkit::Quaternion negative_anchor_z{
        -anchor_z.x, -anchor_z.y, -anchor_z.z, -anchor_z.w};
    std::vector<panostitchkit::Quaternion> negative_front{
        negative_anchor_z, negative_anchor_z};
    std::vector<panostitchkit::Quaternion> positive_back{
        anchor_z, anchor_z};
    auto sign_lock = panostitchkit::updateDjiDirectionLock(
        sign_state, sign_frame, negative_front, positive_back);
    CHECK(sign_lock.ok());
    CHECK(panostitchkit::dot(
              negative_front.back(), sign_frame.current_attitudes.front()) >
          0.0);
    CHECK(panostitchkit::dot(
              sign_state.continuity_anchor,
              sign_frame.current_attitudes.front()) > 0.999999);

    // VideoMode=3：三组姿态相等时采样值就是给定姿态，可单独锁定
    // FTR 25% 动态窗口、24 样本上限和跨帧 0.95 低通。
    panostitchkit::DjiDirectionLockState hyperlapse;
    hyperlapse.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    std::vector<panostitchkit::Quaternion> hyper_front(128, anchor_z);
    std::vector<panostitchkit::Quaternion> hyper_back(128, replacement);
    constexpr std::array<double, 5> hyper_cosine{
        0.996822829395, 0.996877283468, 0.996975597387,
        0.996872594246, 0.996865402653,
    };
    constexpr std::array<double, 5> hyper_sine{
        -0.079650780271, -0.078966332728, -0.077715237978,
        -0.079025507530, -0.079116174035,
    };
    for (std::int32_t frame_index = 0; frame_index < 5; ++frame_index) {
        panostitchkit::DjiDirectionLockFrame frame;
        frame.frame_index = frame_index;
        frame.sampled_attitude = axis_angle(
            0.0, 0.0, 1.0,
            current_angles[static_cast<std::size_t>(frame_index)]);
        auto locked = panostitchkit::updateDjiDirectionLock(
            hyperlapse, frame, hyper_front, hyper_back);
        CHECK(locked.ok());
        if (locked) {
            CHECK(near(locked.value()(0, 0),
                       hyper_cosine[static_cast<std::size_t>(frame_index)],
                       2.0e-6));
            CHECK(near(locked.value()(1, 0),
                       hyper_sine[static_cast<std::size_t>(frame_index)],
                       2.0e-6));
        }
    }
    CHECK(hyperlapse.hyperlapse_initialized);
    CHECK(hyperlapse.last_frame_index == 4);
    CHECK(hyperlapse.update_count == 5);

    // 相同帧号不重复执行时序 slerp；倒退十帧与前进十帧一样把距离
    // 夹到 10，此时 alpha 为零，结果必须等于该帧新计算的水平锚点。
    panostitchkit::DjiDirectionLockState duplicate_hyper;
    duplicate_hyper.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    std::vector<panostitchkit::Quaternion> temporal_front(96, identity);
    std::vector<panostitchkit::Quaternion> temporal_back(96, identity);
    panostitchkit::DjiDirectionLockFrame duplicate_frame;
    duplicate_frame.sampled_attitude = anchor_z;
    auto duplicate_first = panostitchkit::updateDjiDirectionLock(
        duplicate_hyper, duplicate_frame, temporal_front, temporal_back);
    CHECK(duplicate_first.ok());
    duplicate_frame.sampled_attitude = replacement;
    auto duplicate_second = panostitchkit::updateDjiDirectionLock(
        duplicate_hyper, duplicate_frame, temporal_front, temporal_back);
    CHECK(duplicate_second.ok());
    if (duplicate_first && duplicate_second) {
        CHECK(near(duplicate_second.value()(0, 0),
                   duplicate_first.value()(0, 0), 1.0e-7));
        CHECK(near(duplicate_second.value()(1, 0),
                   duplicate_first.value()(1, 0), 1.0e-7));
    }
    duplicate_frame.frame_index = -10;
    auto backward_jump = panostitchkit::updateDjiDirectionLock(
        duplicate_hyper, duplicate_frame, temporal_front, temporal_back);
    panostitchkit::DjiDirectionLockState fresh_backward_hyper;
    fresh_backward_hyper.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    auto fresh_backward = panostitchkit::updateDjiDirectionLock(
        fresh_backward_hyper, duplicate_frame, temporal_front, temporal_back);
    CHECK(backward_jump.ok());
    CHECK(fresh_backward.ok());
    if (backward_jump && fresh_backward) {
        CHECK(near(backward_jump.value()(0, 0),
                   fresh_backward.value()(0, 0), 1.0e-7));
        CHECK(near(backward_jump.value()(1, 0),
                   fresh_backward.value()(1, 0), 1.0e-7));
    }
    CHECK(duplicate_hyper.last_frame_index == -10);
    CHECK(duplicate_hyper.update_count == 3);

    // 元数据重载必须使用中心传感器行，并让前一/当前/后一帧参与同一
    // sampleVideoSliceAttitudes 时间轴。空 FTR 锚点令输出直接等于采样姿态。
    panostitchkit::DjiVideoMetadata timing_metadata;
    timing_metadata.imu_sampling_rate = 1000;
    timing_metadata.itd_value = 308;
    timing_metadata.lro_value = 1000;
    timing_metadata.sensor_height = 1000;
    panostitchkit::VideoImuFrame timing_previous;
    panostitchkit::TimedVideoAttitude previous_attitude;
    previous_attitude.imu_to_world.push_back(identity);
    timing_previous.multi_current = previous_attitude;
    panostitchkit::VideoImuFrame timing_current;
    timing_current.exposure_time = {1, 100};
    timing_current.vsync_position = 8;
    panostitchkit::TimedVideoAttitude current_attitude;
    current_attitude.imu_to_world.push_back(anchor_z);
    timing_current.multi_current = current_attitude;
    panostitchkit::VideoImuFrame timing_next;
    panostitchkit::TimedVideoAttitude next_attitude;
    next_attitude.imu_to_world.push_back(
        axis_angle(0.0, 0.0, 1.0, 0.60));
    timing_next.multi_current = next_attitude;

    panostitchkit::VideoSliceTiming center_timing;
    center_timing.slice_count = 1;
    center_timing.slice_start = -499;
    center_timing.slice_extent = 1000;
    center_timing.video_mode = 3;
    auto center_sample = panostitchkit::sampleVideoSliceAttitudes(
        timing_metadata, timing_current, center_timing,
        &timing_previous, &timing_next);
    CHECK(center_sample.ok());
    panostitchkit::DjiDirectionLockState metadata_lock;
    metadata_lock.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    std::vector<panostitchkit::Quaternion> metadata_front;
    std::vector<panostitchkit::Quaternion> metadata_back;
    auto metadata_matrix =
        panostitchkit::updateDjiDirectionLockFromVideoMetadata(
            metadata_lock, timing_metadata, timing_current, 0,
            metadata_front, metadata_back, 0,
            &timing_previous, &timing_next);
    CHECK(metadata_matrix.ok());
    if (center_sample && metadata_matrix) {
        const auto expected = panostitchkit::djiEisQuaternionToMatrix(
            center_sample.value().front());
        CHECK(near(metadata_matrix.value()(0, 0), expected(0, 0), 1.0e-6));
        CHECK(near(metadata_matrix.value()(1, 0), expected(1, 0), 1.0e-6));
    }

    // 元数据便捷入口除特殊采样时序外，还必须把 product 53 的水平轴
    // 约定传入 DirectionLock；恒等姿态会因此得到绕 Z 的 180 度 heading。
    panostitchkit::DjiVideoMetadata product_53_metadata = timing_metadata;
    product_53_metadata.product_name = "53.0.0";
    product_53_metadata.sensor_frame_rate = 30.0F;
    panostitchkit::VideoImuFrame product_53_current;
    product_53_current.exposure_time = {1, 100};
    product_53_current.vsync_position = 8;
    panostitchkit::TimedVideoAttitude product_53_attitude;
    product_53_attitude.imu_to_world.push_back(identity);
    product_53_current.multi_current = product_53_attitude;
    panostitchkit::DjiDirectionLockState product_53_metadata_lock;
    product_53_metadata_lock.video_mode =
        panostitchkit::DjiDirectionLockVideoMode::hyperlapse;
    metadata_front.clear();
    metadata_back.clear();
    auto product_53_metadata_matrix =
        panostitchkit::updateDjiDirectionLockFromVideoMetadata(
            product_53_metadata_lock, product_53_metadata,
            product_53_current, 0, metadata_front, metadata_back);
    CHECK(product_53_metadata_matrix.ok());
    if (product_53_metadata_matrix) {
        CHECK(near(product_53_metadata_matrix.value()(0, 0), -1.0));
        CHECK(near(product_53_metadata_matrix.value()(1, 1), -1.0));
        CHECK(near(product_53_metadata_matrix.value()(2, 2), 1.0));
    }

    // 旧便捷入口仍接受 q/-q 等价锚点，但非等价输入必须走完整向量接口。
    panostitchkit::DjiDirectionLockState constant_state;
    auto constant_lock =
        panostitchkit::updateDjiDirectionLockConstantAnchor(
            constant_state, anchor_z, negative_anchor_z);
    CHECK(constant_lock.ok());
    const auto unsupported =
        panostitchkit::updateDjiDirectionLockConstantAnchor(
            constant_state, anchor_z, replacement);
    CHECK(!unsupported.ok());
    CHECK(unsupported.status().code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiDirectionLockState invalid_mode;
    invalid_mode.video_mode =
        static_cast<panostitchkit::DjiDirectionLockVideoMode>(1);
    const auto invalid_mode_lock =
        panostitchkit::updateDjiDirectionLockConstantAnchor(
            invalid_mode, anchor_z, anchor_z);
    CHECK(!invalid_mode_lock.ok());
    CHECK(invalid_mode_lock.status().code ==
          panostitchkit::ErrorCode::unsupported);
    CHECK(!invalid_mode.initialized);

    // reset 清除全部跨帧镜像，但产品对象级的 VideoMode 与输出帧率保留。
    panostitchkit::DjiDirectionLockState reset_state = duplicate_hyper;
    reset_state.output_frame_rate = 29.97F;
    reset_state.panoramic_horizontal_axis = 1;
    panostitchkit::resetDjiDirectionLock(reset_state);
    CHECK(reset_state.video_mode ==
          panostitchkit::DjiDirectionLockVideoMode::hyperlapse);
    CHECK(near(reset_state.output_frame_rate, 29.97, 1.0e-5));
    CHECK(!reset_state.initialized);
    CHECK(!reset_state.hyperlapse_initialized);
    CHECK(reset_state.update_count == 0);
    CHECK(reset_state.last_frame_index == 0);
    CHECK(reset_state.panoramic_knot_frames ==
          (std::array<std::int32_t, 4>{0, 0, 0, 0}));
    CHECK(reset_state.panoramic_horizontal_axis == 0);
    CHECK(reset_state.hyperlapse_horizontal_axis == 0);
    CHECK(near(reset_state.anchor.x, 0.0));
    CHECK(near(reset_state.anchor.y, 0.0));
    CHECK(near(reset_state.anchor.z, 0.0));
    CHECK(near(reset_state.anchor.w, 1.0));
    CHECK(near(reset_state.hyperlapse_filtered_anchor.w, 1.0));
}

std::vector<std::uint8_t> encodeDjiRemapLittleEndian(
    const std::vector<panostitchkit::DjiPanoRemapEntry>& entries) {
    std::vector<std::uint8_t> bytes(entries.size() * 8U);
    for (std::size_t index = 0; index < entries.size(); ++index) {
        put32(bytes, index * 8U, entries[index].x_centipixel,
              ByteOrder::little_endian);
        put32(bytes, index * 8U + 4U, entries[index].y_centipixel,
              ByteOrder::little_endian);
    }
    return bytes;
}

void testDjiPanoRemapRectGrids() {
    using panostitchkit::DjiPanoRemap;
    using panostitchkit::DjiPanoRemapEntry;

    // 显式使用非对称字节，防止实现错误地按宿主端序 memcpy。
    const std::vector<DjiPanoRemapEntry> endian_entries{
        {UINT32_C(0x01020304), UINT32_C(0xa1b2c3d4)},
        {UINT32_C(0xffffffff), UINT32_C(0x80000000)},
        {UINT32_C(0x10203040), UINT32_C(0x50607080)},
        {UINT32_C(0x7f00ff55), UINT32_C(0x00aa11ee)},
    };
    const std::vector<std::uint8_t> endian_bytes =
        encodeDjiRemapLittleEndian(endian_entries);
    CHECK(endian_bytes[0] == 0x04U);
    CHECK(endian_bytes[1] == 0x03U);
    CHECK(endian_bytes[4] == 0xd4U);
    CHECK(endian_bytes[7] == 0xa1U);
    auto decoded = panostitchkit::decodeDjiPanoRemapLittleEndian(
        endian_bytes, 2U, 2U);
    CHECK(decoded.ok());
    if (decoded) {
        CHECK(decoded.value().width == 2U);
        CHECK(decoded.value().height == 2U);
        CHECK(decoded.value().entries.size() == endian_entries.size());
        for (std::size_t index = 0; index < endian_entries.size(); ++index) {
            CHECK(decoded.value().entries[index].x_centipixel ==
                  endian_entries[index].x_centipixel);
            CHECK(decoded.value().entries[index].y_centipixel ==
                  endian_entries[index].y_centipixel);
        }
    }

    auto short_bytes = endian_bytes;
    short_bytes.pop_back();
    auto short_decode = panostitchkit::decodeDjiPanoRemapLittleEndian(
        short_bytes, 2U, 2U);
    CHECK(!short_decode.ok());
    if (!short_decode) {
        CHECK(short_decode.status().code ==
              panostitchkit::ErrorCode::invalid_format);
    }
    auto trailing_bytes = endian_bytes;
    trailing_bytes.push_back(0U);
    auto trailing_decode = panostitchkit::decodeDjiPanoRemapLittleEndian(
        trailing_bytes, 2U, 2U);
    CHECK(!trailing_decode.ok());
    if (!trailing_decode) {
        CHECK(trailing_decode.status().code ==
              panostitchkit::ErrorCode::invalid_format);
    }

    auto zero_dimension = panostitchkit::decodeDjiPanoRemapLittleEndian(
        {}, 0U, 2U);
    CHECK(!zero_dimension.ok());
    if (!zero_dimension) {
        CHECK(zero_dimension.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    const std::size_t over_i32 = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max()) + 1U;
    auto over_product_dimension =
        panostitchkit::decodeDjiPanoRemapLittleEndian({}, over_i32, 1U);
    CHECK(!over_product_dimension.ok());
    if (!over_product_dimension) {
        CHECK(over_product_dimension.status().code ==
              panostitchkit::ErrorCode::out_of_bounds);
    }
    auto byte_count_overflow = panostitchkit::decodeDjiPanoRemapLittleEndian(
        {},
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()));
    CHECK(!byte_count_overflow.ok());
    if (!byte_count_overflow) {
        CHECK(byte_count_overflow.status().code ==
              panostitchkit::ErrorCode::out_of_bounds);
    }

    // 文件入口也必须先核对精确长度，并保持同一 little-endian 结果。
    const std::filesystem::path remap_path =
        std::filesystem::temp_directory_path() /
        "panostitchkit_dji_remap_loader_test.bin";
    {
        std::ofstream stream(remap_path, std::ios::binary | std::ios::trunc);
        CHECK(stream.good());
        stream.write(reinterpret_cast<const char*>(endian_bytes.data()),
                     static_cast<std::streamsize>(endian_bytes.size()));
        CHECK(stream.good());
    }
    auto loaded = panostitchkit::loadDjiPanoRemapLittleEndian(
        remap_path.string(), 2U, 2U);
    CHECK(loaded.ok());
    if (loaded) {
        CHECK(loaded.value().entries[0].x_centipixel == UINT32_C(0x01020304));
        CHECK(loaded.value().entries[3].y_centipixel == UINT32_C(0x00aa11ee));
    }
    auto wrong_file_shape = panostitchkit::loadDjiPanoRemapLittleEndian(
        remap_path.string(), 1U, 1U);
    CHECK(!wrong_file_shape.ok());
    if (!wrong_file_shape) {
        CHECK(wrong_file_shape.status().code ==
              panostitchkit::ErrorCode::invalid_format);
    }
    std::error_code remove_error;
    std::filesystem::remove(remap_path, remove_error);
    CHECK(!remove_error);
    auto missing_file = panostitchkit::loadDjiPanoRemapLittleEndian(
        remap_path.string(), 2U, 2U);
    CHECK(!missing_file.ok());
    if (!missing_file) {
        CHECK(missing_file.status().code ==
              panostitchkit::ErrorCode::io_error);
    }

    // 正式 case_00 remap 锚定到 DJI Studio 1.1.45 build 26798；每次只保留
    // 一眼的 58,982,400 字节解码结果，避免测试峰值内存无谓翻倍。
    auto resources = panostitchkit::resolveDjiStudio1145Resources();
    // Legacy data is optional and no longer distributed with the SDK.
    CHECK(resources.ok() || resources.status().code ==
          panostitchkit::ErrorCode::unsupported);
    if (resources) {
        {
            auto actual_0 = panostitchkit::loadDjiPanoRemapLittleEndian(
                resources.value().remap_0, 3840U, 1920U);
            CHECK(actual_0.ok());
            if (actual_0) {
                CHECK(actual_0.value().entries.size() == 7372800U);
                CHECK(actual_0.value().entries[0].x_centipixel == 191409U);
                CHECK(actual_0.value().entries[0].y_centipixel == 193635U);
                CHECK(actual_0.value().entries[3688320U].x_centipixel ==
                      189251U);
                CHECK(actual_0.value().entries[3688320U].y_centipixel ==
                      15360U);
                CHECK(actual_0.value().entries[7372799U].x_centipixel == 0U);
                CHECK(actual_0.value().entries[7372799U].y_centipixel == 0U);
            }
        }
        {
            auto actual_1 = panostitchkit::loadDjiPanoRemapLittleEndian(
                resources.value().remap_1, 3840U, 1920U);
            CHECK(actual_1.ok());
            if (actual_1) {
                CHECK(actual_1.value().entries.size() == 7372800U);
                CHECK(actual_1.value().entries[0].x_centipixel == 0U);
                CHECK(actual_1.value().entries[0].y_centipixel == 0U);
                CHECK(actual_1.value().entries[3688320U].x_centipixel ==
                      191588U);
                CHECK(actual_1.value().entries[3688320U].y_centipixel ==
                      13381U);
                CHECK(actual_1.value().entries[7372799U].x_centipixel ==
                      193511U);
                CHECK(actual_1.value().entries[7372799U].y_centipixel ==
                      189293U);
            }
        }
    }

    DjiPanoRemap grid_0;
    DjiPanoRemap grid_1;
    grid_0.width = grid_1.width = 3U;
    grid_0.height = grid_1.height = 3U;
    for (std::size_t index = 0; index < 9U; ++index) {
        grid_0.entries.push_back({
            static_cast<std::uint32_t>(100000U + index * 1000U),
            static_cast<std::uint32_t>(200000U + index * 1000U),
        });
        grid_1.entries.push_back({
            static_cast<std::uint32_t>(300000U + index * 1000U),
            static_cast<std::uint32_t>(400000U + index * 1000U),
        });
    }
    auto grid_int = panostitchkit::buildDjiPanoRectGridInt(grid_0, grid_1);
    CHECK(grid_int.ok());
    if (grid_int) {
        const auto& result = grid_int.value();
        CHECK(result.geometry.width == 3U);
        CHECK(result.geometry.height == 3U);
        CHECK(result.geometry.primitive ==
              panostitchkit::DjiPanoMeshPrimitive::triangle_strip);
        CHECK(result.geometry.model_texcoords.empty());
        CHECK(result.geometry.vertices.size() == 9U);
        CHECK(result.camera_0_texcoords.size() == 9U);
        CHECK(result.camera_1_texcoords.size() == 9U);
        CHECK(result.geometry.indices ==
              (std::vector<std::uint32_t>{
                  0, 3, 1, 4, 2, 5,
                  5, 3,
                  3, 6, 4, 7, 5, 8}));

        CHECK(floatBits(result.geometry.vertices[0].x) ==
              floatBits(-1.0F));
        CHECK(floatBits(result.geometry.vertices[0].y) ==
              floatBits(-1.0F));
        CHECK(floatBits(result.geometry.vertices[4].x) == 0U);
        CHECK(floatBits(result.geometry.vertices[4].y) == 0U);
        CHECK(floatBits(result.geometry.vertices[8].x) ==
              floatBits(1.0F));
        CHECK(floatBits(result.geometry.vertices[8].y) ==
              floatBits(1.0F));

        // 输出首行取磁盘末行；每一分量严格执行 raw/3840/100。
        const auto normalized_grid_int = [](std::uint32_t raw) {
            return static_cast<float>(
                (static_cast<double>(raw) / 3840.0) / 100.0);
        };
        CHECK(floatBits(result.camera_0_texcoords[0].u) ==
              floatBits(normalized_grid_int(106000U)));
        CHECK(floatBits(result.camera_0_texcoords[0].v) ==
              floatBits(normalized_grid_int(206000U)));
        CHECK(floatBits(result.camera_1_texcoords[2].u) ==
              floatBits(normalized_grid_int(308000U)));
        CHECK(floatBits(result.camera_1_texcoords[2].v) ==
              floatBits(normalized_grid_int(408000U)));
        CHECK(floatBits(result.camera_0_texcoords[6].u) ==
              floatBits(normalized_grid_int(100000U)));
        CHECK(floatBits(result.camera_1_texcoords[8].v) ==
              floatBits(normalized_grid_int(402000U)));
    }

    DjiPanoRemap mismatched = grid_1;
    mismatched.width = 4U;
    auto mismatch_result =
        panostitchkit::buildDjiPanoRectGridInt(grid_0, mismatched);
    CHECK(!mismatch_result.ok());
    if (!mismatch_result) {
        CHECK(mismatch_result.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    DjiPanoRemap truncated = grid_1;
    truncated.entries.pop_back();
    auto truncated_result =
        panostitchkit::buildDjiPanoRectGridInt(grid_0, truncated);
    CHECK(!truncated_result.ok());
    if (!truncated_result) {
        CHECK(truncated_result.status().code ==
              panostitchkit::ErrorCode::invalid_format);
    }

    DjiPanoRemap csv_0;
    DjiPanoRemap csv_1;
    csv_0.width = csv_1.width = 6U;
    csv_0.height = csv_1.height = 6U;
    for (std::size_t row = 0; row < 6U; ++row) {
        for (std::size_t column = 0; column < 6U; ++column) {
            const std::uint32_t marker = static_cast<std::uint32_t>(
                row * 10U + column);
            csv_0.entries.push_back({marker * 100U, (marker + 1U) * 100U});
            csv_1.entries.push_back({
                (marker + 2U) * 100U, (marker + 3U) * 100U});
        }
    }
    panostitchkit::DjiPanoRectCsvOptions csv_options;
    csv_options.source_width = 101U;
    csv_options.source_height = 201U;
    csv_options.sample_step = 2U;
    auto csv = panostitchkit::buildDjiPanoRectCsvGrid(
        csv_0, csv_1, csv_options);
    CHECK(csv.ok());
    if (csv) {
        const auto& result = csv.value();
        CHECK(result.geometry.width == 3U);
        CHECK(result.geometry.height == 3U);
        CHECK(result.geometry.vertices.size() == 9U);
        CHECK(result.geometry.model_texcoords.size() == 9U);
        CHECK(result.geometry.indices ==
              (std::vector<std::uint32_t>{
                  0, 3, 1, 4, 2, 5,
                  5, 3,
                  3, 6, 4, 7, 5, 8}));
        CHECK(floatBits(result.geometry.vertices[0].y) ==
              floatBits(-1.0F));
        CHECK(floatBits(result.geometry.vertices[8].y) ==
              floatBits(1.0F));
        CHECK(floatBits(result.geometry.model_texcoords[0].u) == 0U);
        CHECK(floatBits(result.geometry.model_texcoords[0].v) ==
              floatBits(1.0F));
        CHECK(floatBits(result.geometry.model_texcoords[4].u) ==
              floatBits(0.5F));
        CHECK(floatBits(result.geometry.model_texcoords[4].v) ==
              floatBits(0.5F));
        CHECK(floatBits(result.geometry.model_texcoords[8].u) ==
              floatBits(1.0F));
        CHECK(floatBits(result.geometry.model_texcoords[8].v) == 0U);

        // 6×6、步长 2 时，camera_0 取行 4/2/0，camera_1 取行 5/3/1。
        CHECK(near(result.camera_0_texcoords[0].u, 0.40, 1.0e-7));
        CHECK(near(result.camera_0_texcoords[0].v, 0.205, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[0].u, 0.52, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[0].v, 0.265, 1.0e-7));
        CHECK(near(result.camera_0_texcoords[4].u, 0.22, 1.0e-7));
        CHECK(near(result.camera_0_texcoords[4].v, 0.115, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[4].u, 0.34, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[4].v, 0.175, 1.0e-7));
        CHECK(near(result.camera_0_texcoords[8].u, 0.04, 1.0e-7));
        CHECK(near(result.camera_0_texcoords[8].v, 0.025, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[8].u, 0.16, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[8].v, 0.085, 1.0e-7));
    }

    auto invalid_csv_options = csv_options;
    invalid_csv_options.sample_step = 0U;
    auto zero_step = panostitchkit::buildDjiPanoRectCsvGrid(
        csv_0, csv_1, invalid_csv_options);
    CHECK(!zero_step.ok());
    if (!zero_step) {
        CHECK(zero_step.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    invalid_csv_options = csv_options;
    invalid_csv_options.source_width = 1U;
    auto one_pixel_source = panostitchkit::buildDjiPanoRectCsvGrid(
        csv_0, csv_1, invalid_csv_options);
    CHECK(!one_pixel_source.ok());
    if (!one_pixel_source) {
        CHECK(one_pixel_source.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    invalid_csv_options = csv_options;
    invalid_csv_options.sample_step = 7U;
    auto one_vertex_grid = panostitchkit::buildDjiPanoRectCsvGrid(
        csv_0, csv_1, invalid_csv_options);
    CHECK(!one_vertex_grid.ok());
    if (!one_vertex_grid) {
        CHECK(one_vertex_grid.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testDjiPanoRemapSphereCsvGrids() {
    using panostitchkit::DjiPanoRemap;

    DjiPanoRemap remap_0;
    DjiPanoRemap remap_1;
    remap_0.width = remap_1.width = 6U;
    remap_0.height = remap_1.height = 6U;
    for (std::size_t row = 0; row < 6U; ++row) {
        for (std::size_t column = 0; column < 6U; ++column) {
            const std::uint32_t marker = static_cast<std::uint32_t>(
                row * 10U + column);
            remap_0.entries.push_back({
                marker * 100U,
                (marker + 1U) * 100U,
            });
            remap_1.entries.push_back({
                (marker + 2U) * 100U,
                (marker + 3U) * 100U,
            });
        }
    }

    panostitchkit::DjiPanoSphereCsvOptions options;
    options.source_width = 101U;
    options.source_height = 201U;
    options.sample_step = 2U;

    auto csv1 = panostitchkit::buildDjiPanoSphereCsvGrid(
        remap_0, remap_1, options);
    CHECK(csv1.ok());
    if (csv1) {
        const auto& result = csv1.value();
        // C=R=3；活动 CSV1 故意多分配一列和一行。
        CHECK(result.geometry.width == 4U);
        CHECK(result.geometry.height == 4U);
        CHECK(result.geometry.primitive ==
              panostitchkit::DjiPanoMeshPrimitive::triangles);
        CHECK(result.geometry.vertices.size() == 16U);
        CHECK(result.geometry.model_texcoords.size() == 16U);
        CHECK(result.camera_0_texcoords.size() == 16U);
        CHECK(result.camera_1_texcoords.size() == 16U);
        CHECK(result.geometry.indices ==
              (std::vector<std::uint32_t>{
                  0, 4, 5, 0, 5, 1,
                  1, 5, 6, 1, 6, 2,
                  2, 6, 7, 2, 7, 3,
                  3, 7, 8, 3, 8, 4,
                  4, 8, 9, 4, 9, 5,
                  5, 9, 10, 5, 10, 6,
                  6, 10, 11, 6, 11, 7,
                  7, 11, 12, 7, 12, 8,
              }));

        // 产品模型 UV 仍除以 C-1/R-1，因此额外列/行会超过 [0,1]。
        CHECK(floatBits(result.geometry.model_texcoords[3].u) ==
              floatBits(1.5F));
        CHECK(floatBits(result.geometry.model_texcoords[12].v) ==
              floatBits(-0.5F));
        CHECK(floatBits(result.geometry.vertices[4].x) ==
              floatBits(1.0F));
        CHECK(floatBits(result.geometry.vertices[4].y) == 0U);

        // 行采样为 camera0=4/2/0、camera1=5/3/1；CSV1 的额外末行
        // 复现负索引清零后读取 remap[0] 的行为。
        CHECK(near(result.camera_0_texcoords[0].u, 0.40, 1.0e-7));
        CHECK(near(result.camera_0_texcoords[0].v, 0.205, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[0].u, 0.52, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[0].v, 0.265, 1.0e-7));
        CHECK(floatBits(result.camera_0_texcoords[12].u) == 0U);
        CHECK(near(result.camera_0_texcoords[12].v, 0.005, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[12].u, 0.02, 1.0e-7));
        CHECK(near(result.camera_1_texcoords[12].v, 0.015, 1.0e-7));
    }

    auto csv2 = panostitchkit::buildDjiPanoSphereCsv2Grid(
        remap_0, remap_1, options);
    CHECK(csv2.ok());
    if (csv2) {
        const auto& result = csv2.value();
        CHECK(result.geometry.width == 4U);
        CHECK(result.geometry.height == 4U);
        CHECK(result.geometry.vertices.size() == 16U);
        // CSV2 的 C 行跨度和重复退化端点必须原样保留；calloc 分配的
        // 第四行没有进入顶点循环，必须连 w 在内保持全零。
        CHECK(result.geometry.indices ==
              (std::vector<std::uint32_t>{
                  0, 3, 1, 1, 4, 4,
                  1, 4, 2, 2, 5, 5,
                  3, 6, 4, 4, 7, 7,
                  4, 7, 5, 5, 8, 8,
              }));
        CHECK(floatBits(result.geometry.model_texcoords[3].u) ==
              floatBits(1.5F));
        CHECK(floatBits(result.geometry.model_texcoords[8].v) == 0U);
        CHECK(floatBits(result.geometry.vertices[5].x) ==
              floatBits(-1.0F));
        CHECK(std::fabs(result.geometry.vertices[5].y) < 1.0e-6F);
        for (std::size_t index = 12U; index < 16U; ++index) {
            CHECK(floatBits(result.geometry.vertices[index].x) == 0U);
            CHECK(floatBits(result.geometry.vertices[index].y) == 0U);
            CHECK(floatBits(result.geometry.vertices[index].z) == 0U);
            CHECK(floatBits(result.geometry.vertices[index].w) == 0U);
            CHECK(floatBits(result.geometry.model_texcoords[index].u) == 0U);
            CHECK(floatBits(result.geometry.model_texcoords[index].v) == 0U);
        }
    }

    auto quarter_turn_options = options;
    quarter_turn_options.context_8c_nonzero = true;
    auto quarter_turn = panostitchkit::buildDjiPanoSphereCsvGrid(
        remap_0, remap_1, quarter_turn_options);
    CHECK(quarter_turn.ok());
    if (quarter_turn) {
        // +0x8c 非零时，赤道首列从 +X 精确转到 +Y 方位。
        CHECK(std::fabs(quarter_turn.value().geometry.vertices[4].x) <
              1.0e-6F);
        CHECK(floatBits(quarter_turn.value().geometry.vertices[4].y) ==
              floatBits(1.0F));
    }

    auto invalid = options;
    invalid.sample_step = 0U;
    CHECK(!panostitchkit::buildDjiPanoSphereCsvGrid(
        remap_0, remap_1, invalid).ok());
    invalid = options;
    invalid.sample_step = 7U;
    CHECK(!panostitchkit::buildDjiPanoSphereCsv2Grid(
        remap_0, remap_1, invalid).ok());
    invalid = options;
    invalid.source_width = 1U;
    CHECK(!panostitchkit::buildDjiPanoSphereCsvGrid(
        remap_0, remap_1, invalid).ok());
    invalid = options;
    invalid.radius = std::numeric_limits<float>::infinity();
    CHECK(!panostitchkit::buildDjiPanoSphereCsvGrid(
        remap_0, remap_1, invalid).ok());
}

void testDjiEisLensTablesAndRays() {
    CHECK(sha256Hex({}) ==
          "e3b0c44298fc1c149afbf4c8996fb924"
          "27ae41e4649b934ca495991b7852b855");
    const auto& tables = panostitchkit::djiEisLensThetaTables1145();
    CHECK(tables.common.size() == panostitchkit::kDjiEisLensThetaSampleCount);
    CHECK(floatBits(tables.common[0]) == UINT32_C(0x00000000));
    CHECK(floatBits(tables.common[1]) == UINT32_C(0x3f800000));
    CHECK(floatBits(tables.common[60]) == UINT32_C(0x42700000));
    CHECK(floatBits(tables.common[120]) == UINT32_C(0x42f00000));
    CHECK(floatBits(tables.lens_type_1[1]) == UINT32_C(0x3f8312fa));
    CHECK(floatBits(tables.lens_type_1[60]) == UINT32_C(0x4272c322));
    CHECK(floatBits(tables.lens_type_1[120]) == UINT32_C(0x42f40000));
    CHECK(floatBits(tables.lens_type_2[1]) == UINT32_C(0x3f9cca4b));
    CHECK(floatBits(tables.lens_type_2[60]) == UINT32_C(0x426451eb));
    CHECK(floatBits(tables.lens_type_2[120]) == UINT32_C(0x42ca0000));
    CHECK(floatBits(tables.lens_type_3[1]) == UINT32_C(0x3f8c5b79));
    CHECK(floatBits(tables.lens_type_3[60]) == UINT32_C(0x426f0aa5));
    CHECK(floatBits(tables.lens_type_3[120]) == UINT32_C(0x42e60000));

    // 非法 LensType 必须在构造 W×H 标准射线之前失败。该尺寸若错误进入分配
    // 路径会申请数十 GiB；这里把校验顺序也固定成可回归的安全契约。
    auto invalid_huge_lens = panostitchkit::buildDjiEisDualCameraPanoRays(
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
        2U,
        4);
    CHECK(!invalid_huge_lens.ok());
    if (!invalid_huge_lens) {
        CHECK(invalid_huge_lens.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    // 四个 SHA 同时锁定 484 字节全表，而非只锁端点或单调性。
    CHECK(sha256FloatTableLittleEndian(tables.common) ==
          "bd6027cadbd48769ed300eeb688835f75"
          "fa48e813cda22a36a790e699b0d5a05");
    CHECK(sha256FloatTableLittleEndian(tables.lens_type_1) ==
          "9fad21f1bd68f232fe3c5daadfa49d90"
          "e17230273d35469136bdfa21e61a636d");
    CHECK(sha256FloatTableLittleEndian(tables.lens_type_2) ==
          "c3ba159233ca24f34603467716f6a8d67"
          "c712aebd2e30000518c883bd5239dc8");
    CHECK(sha256FloatTableLittleEndian(tables.lens_type_3) ==
          "e04f7ee9c24898b92bad21e1ffbf44a7"
          "acf2e3408e2d1532c5ffbeab34ddee99");

    auto standard = panostitchkit::buildDjiEisStandardPanoRays(7U, 7U);
    auto type_0 = panostitchkit::buildDjiEisDualCameraPanoRays(7U, 7U, 0);
    CHECK(standard.ok());
    CHECK(type_0.ok());
    if (standard && type_0) {
        CHECK(type_0.value().master.size() == standard.value().size());
        CHECK(type_0.value().slave.size() == standard.value().size());
        for (std::size_t index = 0; index < standard.value().size(); ++index) {
            CHECK(floatBits(type_0.value().master[index].x) ==
                  floatBits(standard.value()[index].x));
            CHECK(floatBits(type_0.value().master[index].y) ==
                  floatBits(standard.value()[index].y));
            CHECK(floatBits(type_0.value().master[index].z) ==
                  floatBits(standard.value()[index].z));
            CHECK(floatBits(type_0.value().slave[index].x) ==
                  floatBits(standard.value()[index].x));
            CHECK(floatBits(type_0.value().slave[index].y) ==
                  floatBits(standard.value()[index].y));
            CHECK(floatBits(type_0.value().slave[index].z) ==
                  floatBits(standard.value()[index].z));
        }
    }

    std::array<panostitchkit::DjiEisDualCameraPanoRays, 3> mapped{};
    for (std::int32_t lens_type = 1; lens_type <= 3; ++lens_type) {
        auto rays = panostitchkit::buildDjiEisDualCameraPanoRays(
            7U, 7U, lens_type);
        CHECK(rays.ok());
        if (rays) {
            mapped[static_cast<std::size_t>(lens_type - 1)] =
                std::move(rays).value();
            CHECK(mapped[static_cast<std::size_t>(lens_type - 1)].master.size()
                  == 49U);
            CHECK(mapped[static_cast<std::size_t>(lens_type - 1)].slave.size()
                  == 49U);
        }
    }
    if (standard && mapped[0].master.size() == 49U &&
        mapped[1].master.size() == 49U && mapped[2].master.size() == 49U) {
        // 变换只重算 y；同一点的三种表、主从符号都必须真正分叉。
        constexpr std::size_t equator = 3U * 7U + 1U;
        for (const auto& rays : mapped) {
            CHECK(floatBits(rays.master[equator].x) ==
                  floatBits(standard.value()[equator].x));
            CHECK(floatBits(rays.master[equator].z) ==
                  floatBits(standard.value()[equator].z));
            CHECK(floatBits(rays.slave[equator].x) ==
                  floatBits(standard.value()[equator].x));
            CHECK(floatBits(rays.slave[equator].z) ==
                  floatBits(standard.value()[equator].z));
            CHECK(std::isfinite(rays.master[equator].y));
            CHECK(std::isfinite(rays.slave[equator].y));
            CHECK(std::signbit(rays.master[equator].y) !=
                  std::signbit(rays.slave[equator].y));
        }
        CHECK(floatBits(mapped[0].master[equator].y) !=
              floatBits(mapped[1].master[equator].y));
        CHECK(floatBits(mapped[1].master[equator].y) !=
              floatBits(mapped[2].master[equator].y));
    }

    auto invalid_type = panostitchkit::buildDjiEisDualCameraPanoRays(
        7U, 7U, 4);
    CHECK(!invalid_type.ok());
    if (!invalid_type) {
        CHECK(invalid_type.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }
    CHECK(!panostitchkit::buildDjiEisDualCameraPanoRays(1U, 7U, 1).ok());

    // 7×8 的第 3 行对应非整数角度；以下位模式按已锁定的 arm64
    // findThetaOut/atan2/tan 指令序列生成，能区分 float 右端乘法与 double FMA。
    // Apple arm64 上要求位相等；其他 libm 允许最后一位差异，见
    // matchesArm64GoldenFloat。
    const std::array<std::uint32_t, 3> expected_master_y{{
        UINT32_C(0xbe846ad7),
        UINT32_C(0x3d4f1ab3),
        UINT32_C(0xbe09c4ab),
    }};
    const std::array<std::uint32_t, 3> expected_slave_y{{
        UINT32_C(0xbe534926),
        UINT32_C(0xbeb8ac34),
        UINT32_C(0xbe84d430),
    }};
    for (std::int32_t lens_type = 1; lens_type <= 3; ++lens_type) {
        auto interpolation = panostitchkit::buildDjiEisDualCameraPanoRays(
            7U, 8U, lens_type);
        CHECK(interpolation.ok());
        if (interpolation) {
            const std::size_t table_index =
                static_cast<std::size_t>(lens_type - 1);
            CHECK(matchesArm64GoldenFloat(
                interpolation.value().master[3U * 7U + 2U].y,
                expected_master_y[table_index]));
            CHECK(matchesArm64GoldenFloat(
                interpolation.value().slave[3U * 7U + 2U].y,
                expected_slave_y[table_index]));
        }
    }
}

void testDjiEisCpuMesh() {
    auto sphere = panostitchkit::buildDjiPanoSphereCpuGrid(3, 2);
    CHECK(sphere.ok());
    if (sphere) {
        CHECK(sphere.value().primitive ==
              panostitchkit::DjiPanoMeshPrimitive::triangles);
        CHECK(sphere.value().vertices.size() == 6);
        CHECK(sphere.value().model_texcoords.size() == 6);
        CHECK(sphere.value().indices ==
              (std::vector<std::uint32_t>{
                  0, 3, 1, 1, 3, 4,
                  1, 4, 2, 2, 4, 5}));
        CHECK(near(sphere.value().vertices[0].x, 0.0, 1.0e-6));
        CHECK(near(sphere.value().vertices[0].y, 0.0, 1.0e-6));
        CHECK(near(sphere.value().vertices[0].z, 1.0, 1.0e-6));
        CHECK(near(sphere.value().model_texcoords[0].u, 0.0));
        CHECK(near(sphere.value().model_texcoords[0].v, 1.0));
        CHECK(near(sphere.value().model_texcoords[5].u, 1.0));
        CHECK(near(sphere.value().model_texcoords[5].v, 0.0));
    }
    auto sphere_directions = panostitchkit::buildDjiPanoSphereCpuGrid(5, 3);
    CHECK(sphere_directions.ok());
    if (sphere_directions) {
        const auto& longitude_0 = sphere_directions.value().vertices[5];
        const auto& longitude_quarter = sphere_directions.value().vertices[6];
        const auto& longitude_half = sphere_directions.value().vertices[7];
        const auto& longitude_three_quarters =
            sphere_directions.value().vertices[8];
        CHECK(near(longitude_0.x, 0.0, 1.0e-6));
        CHECK(near(longitude_0.y, 1.0, 1.0e-6));
        CHECK(near(longitude_quarter.x, 1.0, 1.0e-6));
        CHECK(near(longitude_quarter.y, 0.0, 1.0e-6));
        CHECK(near(longitude_half.x, 0.0, 1.0e-6));
        CHECK(near(longitude_half.y, -1.0, 1.0e-6));
        CHECK(near(longitude_three_quarters.x, -1.0, 1.0e-6));
        CHECK(near(longitude_three_quarters.y, 0.0, 1.0e-6));
    }

    auto rect = panostitchkit::buildDjiPanoRectCpuGrid(3, 3);
    CHECK(rect.ok());
    if (rect) {
        CHECK(rect.value().primitive ==
              panostitchkit::DjiPanoMeshPrimitive::triangle_strip);
        CHECK(rect.value().model_texcoords.empty());
        CHECK(rect.value().indices ==
              (std::vector<std::uint32_t>{
                  0, 3, 1, 4, 2, 5,
                  5, 3,
                  3, 6, 4, 7, 5, 8}));
        CHECK(near(rect.value().vertices[0].x, -1.0));
        CHECK(near(rect.value().vertices[0].y, 1.0));
        CHECK(near(rect.value().vertices[4].x, 0.0));
        CHECK(near(rect.value().vertices[4].y, 0.0));
        CHECK(near(rect.value().vertices[8].x, 1.0));
        CHECK(near(rect.value().vertices[8].y, -1.0));
    }
    CHECK(!panostitchkit::buildDjiPanoSphereCpuGrid(1, 2).ok());
    CHECK(!panostitchkit::buildDjiPanoRectCpuGrid(2, 1).ok());

    // fragment buffer 0 固定是两个连续 int32；正式表中的高度和未知高度
    // 在 build 26798 都得到 padding=0，不能擅自套用比例 padding。
    static_assert(sizeof(panostitchkit::DjiPanoRectPaddingParams) == 8U);
    for (const std::int32_t height :
         {1472, 1920, 2880, 2976, 3840, 5632, 5984, 1234}) {
        const auto params =
            panostitchkit::buildDjiPanoRectPaddingParams(height);
        CHECK(params.texture_height == height);
        CHECK(params.padding == 0);
    }

    // mask00/mask01 的文件名顺序来自 writer 与 updateMask 消费链，不能按
    // master/slave、左右或 00/01 的字面名称重新排序。
    const auto mask_53 =
        panostitchkit::resolveDjiPanoRectMaskFilenames1145("53.0.0");
    CHECK(mask_53.mask00_inward == "default-mask-slave.png");
    CHECK(mask_53.mask01_outward == "default-mask-master.png");
    for (const std::string product : {"10.2.0", "00.1.0"}) {
        const auto masks =
            panostitchkit::resolveDjiPanoRectMaskFilenames1145(product);
        CHECK(masks.mask00_inward == "102_mask_01.png");
        CHECK(masks.mask01_outward == "102_mask_00.png");
    }
    for (const std::string product : {"10.1.0", "unknown"}) {
        const auto masks =
            panostitchkit::resolveDjiPanoRectMaskFilenames1145(product);
        CHECK(masks.mask00_inward == "101_mask_fisheye_91_8_l.png");
        CHECK(masks.mask01_outward == "101_mask_fisheye_91_8_r.png");
    }
    const auto overridden =
        panostitchkit::resolveDjiPanoRectMaskFilenames1145(
            "53.0.0", "custom-00.png", "custom-01.png");
    CHECK(overridden.mask00_inward == "custom-00.png");
    CHECK(overridden.mask01_outward == "custom-01.png");
    const auto partial_override =
        panostitchkit::resolveDjiPanoRectMaskFilenames1145(
            "10.2.0", "", "custom-01.png");
    CHECK(partial_override.mask00_inward == "102_mask_01.png");
    CHECK(partial_override.mask01_outward == "custom-01.png");
    const auto reverse_partial_override =
        panostitchkit::resolveDjiPanoRectMaskFilenames1145(
            "53.0.0", "custom-00.png", "");
    CHECK(reverse_partial_override.mask00_inward == "custom-00.png");
    CHECK(reverse_partial_override.mask01_outward ==
          "default-mask-master.png");

    auto rays = panostitchkit::buildDjiEisStandardPanoRays(5, 5);
    CHECK(rays.ok());
    if (rays) {
        CHECK(rays.value().size() == 25);
        const auto& center = rays.value()[2 * 5 + 2];
        CHECK(near(center.x, 0.0, 1.0e-6));
        CHECK(near(center.y, 0.0, 1.0e-6));
        CHECK(near(center.z, 1.0, 1.0e-6));
        const auto& left = rays.value()[2 * 5];
        const auto& right = rays.value()[2 * 5 + 4];
        CHECK(near(left.x, right.x, 1.0e-6));
        CHECK(near(left.y, right.y, 1.0e-6));
        CHECK(near(left.z, right.z, 1.0e-6));
    }

    panostitchkit::DjiEisCpuMeshOptions options;
    options.grid_width = 5;
    options.grid_height = 5;
    options.sensor_width = 101;
    options.sensor_height = 101;

    panostitchkit::DjiEisCpuCameraParameters camera;
    camera.intrinsic.fx = 10.0;
    camera.intrinsic.fy = 10.0;
    camera.intrinsic.cx = 50.0;
    camera.intrinsic.cy = 50.0;
    camera.intrinsic.radial.assign(5, 0.0);
    camera.intrinsic.tangential.assign(2, 0.0);
    camera.effective_sensor_temperature = 0.0F;

    panostitchkit::DjiEisCpuTemperatureState temperature_state;
    camera.intrinsic.calibration_temperature = 10.0F;
    panostitchkit::DjiEisCpuTemperatureFrame temperature_frame;
    temperature_frame.frame_index = 1;
    temperature_frame.direction_lock_last_frame_index = 0;
    temperature_frame.both_temperature_compensation_enabled = true;
    temperature_frame.master = {true, 20.0F};
    temperature_frame.slave = {true, 30.0F};
    auto effective = panostitchkit::updateDjiEisCpuTemperatures(
        temperature_state, camera.intrinsic, camera.intrinsic,
        temperature_frame);
    CHECK(near(effective.master, 18.0));
    CHECK(near(effective.slave, 26.0));
    temperature_frame.frame_index = 0;
    temperature_frame.master.value = 40.0F;
    temperature_frame.slave.value = 50.0F;
    effective = panostitchkit::updateDjiEisCpuTemperatures(
        temperature_state, camera.intrinsic, camera.intrinsic,
        temperature_frame);
    CHECK(near(effective.master, 40.0));
    CHECK(near(effective.slave, 50.0));
    temperature_frame.frame_index = 5;
    temperature_frame.both_temperature_compensation_enabled = false;
    effective = panostitchkit::updateDjiEisCpuTemperatures(
        temperature_state, camera.intrinsic, camera.intrinsic,
        temperature_frame);
    CHECK(near(effective.master, 10.0));
    CHECK(near(effective.slave, 10.0));

    // 产品 previous 权重的 double 位模式是 0x3fc9999999999998，不是最近的
    // 0.2。该抵消夹具会把两种常量区分为一个负次正规值与正零。
    panostitchkit::DjiEisCpuTemperatureState cancellation_state;
    auto cancellation_intrinsic = camera.intrinsic;
    cancellation_intrinsic.calibration_temperature = 4.0F;
    panostitchkit::DjiEisCpuTemperatureFrame cancellation_frame;
    cancellation_frame.frame_index = 1;
    cancellation_frame.direction_lock_last_frame_index = 0;
    cancellation_frame.both_temperature_compensation_enabled = true;
    cancellation_frame.master = {true, -1.0F};
    cancellation_frame.slave = {true, -1.0F};
    const auto cancellation = panostitchkit::updateDjiEisCpuTemperatures(
        cancellation_state,
        cancellation_intrinsic,
        cancellation_intrinsic,
        cancellation_frame);
    CHECK(floatBits(cancellation.master) == UINT32_C(0xa5800000));
    CHECK(floatBits(cancellation.slave) == UINT32_C(0xa5800000));
    camera.intrinsic.calibration_temperature = 0.0F;

    // 数值来自 Rosetta 下直接调用 build 26798 的公开 CPU mesh ABI。
    auto ftheta = panostitchkit::buildDjiEisDualCameraCpuMesh(
        options, camera, camera);
    CHECK(ftheta.ok());
    if (ftheta) {
        CHECK(ftheta.value().master_row_begin == 1);
        CHECK(ftheta.value().master_row_end == 5);
        CHECK(ftheta.value().slave_row_begin == 0);
        CHECK(ftheta.value().slave_row_end == 3);
        CHECK(near(ftheta.value().master[2 * 5 + 3].u,
                   0.657079637051, 1.0e-7));
        CHECK(near(ftheta.value().master[2 * 5 + 3].v,
                   0.5, 1.0e-7));
        CHECK(near(ftheta.value().master[2 * 5 + 1].u,
                   0.342920362949, 1.0e-7));
        CHECK(near(ftheta.value().slave[1 * 5 + 2].u,
                   0.5, 1.0e-7));
        CHECK(near(ftheta.value().slave[1 * 5 + 2].v,
                   0.421460181475, 1.0e-7));
        CHECK(near(ftheta.value().slave[4 * 5 + 2].u, 0.0));
        CHECK(near(ftheta.value().slave[4 * 5 + 2].v, 0.0));
        CHECK(near(ftheta.value().master[0 * 5 + 2].u, 0.0));
        CHECK(near(ftheta.value().master[0 * 5 + 2].v, 0.0));
    }

    // sensorWidth-1 在产品中先转 float 再提升 double；16777216 与
    // 16777217 因 binary32 ties-to-even 得到同一分母。
    auto large_sensor_options_a = options;
    auto large_sensor_options_b = options;
    large_sensor_options_a.sensor_width = 16777217U;
    large_sensor_options_b.sensor_width = 16777218U;
    auto large_sensor_camera = camera;
    large_sensor_camera.intrinsic.fx = 1.0e-9;
    large_sensor_camera.intrinsic.cx = 8388608.0;
    auto large_sensor_a = panostitchkit::buildDjiEisDualCameraCpuMesh(
        large_sensor_options_a, large_sensor_camera, large_sensor_camera);
    auto large_sensor_b = panostitchkit::buildDjiEisDualCameraCpuMesh(
        large_sensor_options_b, large_sensor_camera, large_sensor_camera);
    CHECK(large_sensor_a.ok());
    CHECK(large_sensor_b.ok());
    if (large_sensor_a && large_sensor_b) {
        CHECK(floatBits(large_sensor_a.value().master[2 * 5 + 3].u) ==
              floatBits(large_sensor_b.value().master[2 * 5 + 3].u));
    }

    // Pano rolling 使用上一轮 projected UV 的 v 建立整数切片索引；它不是
    // derollingMapHex 的连续相位路径。
    const std::vector<panostitchkit::DjiPanoMeshTexCoord> rolling_uv{
        {0.0F, -1.0F},
        {0.0F, 0.0F},
        {0.0F, 0.5F},
        {0.0F, 1.0F},
        {0.0F, 2.0F},
        {0.0F, std::numeric_limits<float>::quiet_NaN()},
        {0.0F, std::numeric_limits<float>::infinity()},
        {0.0F, -std::numeric_limits<float>::infinity()},
    };
    auto rolling_indices =
        panostitchkit::buildDjiEisPanoRollingRotationIndices(rolling_uv);
    CHECK(rolling_indices.ok());
    if (rolling_indices) {
        CHECK(rolling_indices.value() ==
              (std::vector<std::int32_t>{
                  0, 240, 1199, 2159, 2399, 0, 2399, 0}));
    }

    using RollingLevel = panostitchkit::DjiEisPanoRollingLevel;
    CHECK(panostitchkit::resolveDjiEisPanoRollingLevel(1, 0) ==
          RollingLevel::one_iteration);
    CHECK(panostitchkit::resolveDjiEisPanoRollingLevel(2, 0) ==
          RollingLevel::static_cache);
    CHECK(panostitchkit::resolveDjiEisPanoRollingLevel(0, 0) ==
          RollingLevel::three_iterations);
    CHECK(panostitchkit::resolveDjiEisPanoRollingLevel(3, 0) ==
          RollingLevel::three_iterations);
    CHECK(panostitchkit::resolveDjiEisPanoRollingLevel(99, 0) ==
          RollingLevel::three_iterations);
    for (const std::int32_t requested : {-7, 0, 1, 2, 3, 99}) {
        CHECK(panostitchkit::resolveDjiEisPanoRollingLevel(
                  requested, 4) == RollingLevel::static_cache);
    }

    if (ftheta) {
        panostitchkit::DjiEisMatrix4 identity_rotation;
        identity_rotation.values = {{
            1.0F, 0.0F, 0.0F, 0.0F,
            0.0F, 1.0F, 0.0F, 0.0F,
            0.0F, 0.0F, 1.0F, 0.0F,
            0.0F, 0.0F, 0.0F, 1.0F,
        }};
        auto rolling_camera = camera;
        rolling_camera.rotations.assign(2400U, identity_rotation);
        auto rolling_once = panostitchkit::refineDjiEisPanoRollingCpuMesh(
            options,
            rolling_camera,
            rolling_camera,
            ftheta.value(),
            1U);
        CHECK(rolling_once.ok());
        if (rolling_once) {
            const auto same_float = [](float first, float second) {
                return first == second ||
                       (std::isnan(first) && std::isnan(second));
            };
            for (std::size_t index = 0;
                 index < ftheta.value().master.size();
                 ++index) {
                CHECK(same_float(rolling_once.value().master[index].u,
                                 ftheta.value().master[index].u));
                CHECK(same_float(rolling_once.value().master[index].v,
                                 ftheta.value().master[index].v));
                CHECK(same_float(rolling_once.value().slave[index].u,
                                 ftheta.value().slave[index].u));
                CHECK(same_float(rolling_once.value().slave[index].v,
                                 ftheta.value().slave[index].v));
            }
        }
        CHECK(!panostitchkit::refineDjiEisPanoRollingCpuMesh(
                   options,
                   rolling_camera,
                   rolling_camera,
                   ftheta.value(),
                   2U)
                   .ok());

        const auto same_mesh_bits = [](
            const panostitchkit::DjiEisDualCameraCpuMesh& first,
            const panostitchkit::DjiEisDualCameraCpuMesh& second) {
            if (first.width != second.width ||
                first.height != second.height ||
                first.master_row_begin != second.master_row_begin ||
                first.master_row_end != second.master_row_end ||
                first.slave_row_begin != second.slave_row_begin ||
                first.slave_row_end != second.slave_row_end ||
                first.master.size() != second.master.size() ||
                first.slave.size() != second.slave.size()) {
                return false;
            }
            for (std::size_t index = 0;
                 index < first.master.size();
                 ++index) {
                if (floatBits(first.master[index].u) !=
                        floatBits(second.master[index].u) ||
                    floatBits(first.master[index].v) !=
                        floatBits(second.master[index].v) ||
                    floatBits(first.slave[index].u) !=
                        floatBits(second.slave[index].u) ||
                    floatBits(first.slave[index].v) !=
                        floatBits(second.slave[index].v)) {
                    return false;
                }
            }
            return true;
        };

        // 不同切片使用不同旋转，使一轮与三轮结果可区分；有状态入口必须
        // 精确选择已有低级函数的 1/3 轮，而不是把未知 level 当作关闭。
        auto varying_camera = camera;
        varying_camera.rotations.resize(2400U);
        for (std::size_t index = 0;
             index < varying_camera.rotations.size();
             ++index) {
            const float angle =
                (static_cast<float>(index) - 1200.0F) * 0.0001F;
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            varying_camera.rotations[index].values = {{
                1.0F, 0.0F, 0.0F, 0.0F,
                0.0F, cosine, sine, 0.0F,
                0.0F, -sine, cosine, 0.0F,
                0.0F, 0.0F, 0.0F, 1.0F,
            }};
        }
        auto direct_one = panostitchkit::refineDjiEisPanoRollingCpuMesh(
            options, varying_camera, varying_camera, ftheta.value(), 1U);
        auto direct_three = panostitchkit::refineDjiEisPanoRollingCpuMesh(
            options, varying_camera, varying_camera, ftheta.value(), 3U);
        CHECK(direct_one.ok());
        CHECK(direct_three.ok());
        panostitchkit::DjiEisPanoRollingCpuMeshState dynamic_state;
        auto selected_one = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            dynamic_state,
            options,
            varying_camera,
            varying_camera,
            1,
            0);
        auto selected_three = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            dynamic_state,
            options,
            varying_camera,
            varying_camera,
            0,
            0);
        CHECK(selected_one.ok());
        CHECK(selected_three.ok());
        CHECK(!dynamic_state.master_static_cached);
        CHECK(!dynamic_state.slave_static_cached);
        if (direct_one && direct_three && selected_one && selected_three) {
            // Low-level refinement preserves its caller-supplied partial baseline.
            // The native high-level rolling entry starts from full static rows.
            for (auto* direct : {&direct_one.value(), &direct_three.value()}) {
                for (std::size_t row = 0; row < direct->height; ++row) {
                    for (std::size_t column = 0; column < direct->width; ++column) {
                        const auto index = row * direct->width + column;
                        if (row < direct->master_row_begin) {
                            CHECK(floatBits(selected_one.value().master[index].u) ==
                                  floatBits(selected_three.value().master[index].u));
                            CHECK(floatBits(selected_one.value().master[index].v) ==
                                  floatBits(selected_three.value().master[index].v));
                            direct->master[index] = selected_one.value().master[index];
                        }
                        if (row >= direct->slave_row_end) {
                            CHECK(floatBits(selected_one.value().slave[index].u) ==
                                  floatBits(selected_three.value().slave[index].u));
                            CHECK(floatBits(selected_one.value().slave[index].v) ==
                                  floatBits(selected_three.value().slave[index].v));
                            direct->slave[index] = selected_one.value().slave[index];
                        }
                    }
                }
            }
            CHECK(selected_one.value().master.front().u != 0.0F ||
                  selected_one.value().master.front().v != 0.0F);
            CHECK(same_mesh_bits(direct_one.value(), selected_one.value()));
            CHECK(same_mesh_bits(direct_three.value(), selected_three.value()));
            CHECK(!same_mesh_bits(direct_one.value(), direct_three.value()));
        }

        // level 2 的两个指针没有任何逐帧 key。首次捕获后，即使温度、
        // intrinsic 和旋转都改变（甚至本帧 intrinsic 已无效），命中仍只
        // 返回首次字节；切去动态 level 也不能使缓存失效。
        auto cached_master = camera;
        auto cached_slave = camera;
        cached_master.intrinsic.temperature_compensation_k = 0.01F;
        cached_slave.intrinsic.temperature_compensation_k = -0.005F;
        cached_master.effective_sensor_temperature = 10.0F;
        cached_slave.effective_sensor_temperature = 20.0F;
        cached_master.intrinsic.cx = 48.0;
        cached_slave.intrinsic.cx = 52.0;
        cached_master.rotations = varying_camera.rotations;
        cached_slave.rotations = varying_camera.rotations;

        panostitchkit::DjiEisPanoRollingCpuMeshState cache_state;
        auto first_cached = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            cache_state,
            options,
            cached_master,
            cached_slave,
            2,
            0);
        CHECK(first_cached.ok());
        CHECK(cache_state.master_static_cached);
        CHECK(cache_state.slave_static_cached);
        auto expected_cached_master = cached_master;
        auto expected_cached_slave = cached_slave;
        expected_cached_master.rotation_indices.clear();
        expected_cached_master.rotations.clear();
        expected_cached_slave.rotation_indices.clear();
        expected_cached_slave.rotations.clear();
        auto expected_first_static =
            panostitchkit::buildDjiEisDualCameraCpuMesh(
                options, expected_cached_master, expected_cached_slave);
        CHECK(expected_first_static.ok());
        if (first_cached && expected_first_static) {
            CHECK(same_mesh_bits(
                first_cached.value(), expected_first_static.value()));
        }

        auto invalid_later_master = cached_slave;
        auto invalid_later_slave = cached_master;
        invalid_later_master.intrinsic.fx = -1.0;
        invalid_later_slave.intrinsic.fy = -1.0;
        invalid_later_master.rotations.clear();
        invalid_later_slave.rotations.clear();
        auto second_cached = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            cache_state,
            options,
            invalid_later_master,
            invalid_later_slave,
            2,
            0);
        CHECK(second_cached.ok());
        if (first_cached && second_cached) {
            CHECK(same_mesh_bits(first_cached.value(), second_cached.value()));
        }

        auto dynamic_between_cache_hits =
            panostitchkit::updateDjiEisPanoRollingCpuMesh(
                cache_state,
                options,
                varying_camera,
                varying_camera,
                1,
                0);
        CHECK(dynamic_between_cache_hits.ok());
        auto third_cached = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            cache_state,
            options,
            invalid_later_master,
            invalid_later_slave,
            2,
            0);
        CHECK(third_cached.ok());
        if (first_cached && third_cached) {
            CHECK(same_mesh_bits(first_cached.value(), third_cached.value()));
        }

        // VideoMode 4 不论请求 level 为何，都首次捕获并复用 level-2 cache。
        panostitchkit::DjiEisPanoRollingCpuMeshState forced_state;
        auto forced_static = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            forced_state,
            options,
            cached_master,
            cached_slave,
            1,
            4);
        CHECK(forced_static.ok());
        CHECK(forced_state.master_static_cached);
        CHECK(forced_state.slave_static_cached);
        auto forced_again = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            forced_state,
            options,
            invalid_later_master,
            invalid_later_slave,
            3,
            4);
        CHECK(forced_again.ok());
        if (forced_static && forced_again) {
            CHECK(same_mesh_bits(
                forced_static.value(), forced_again.value()));
        }

        // reset 是唯一公开失效点；下一次 level-2 调用重新捕获新温度/标定。
        auto changed_master = cached_master;
        auto changed_slave = cached_slave;
        changed_master.effective_sensor_temperature = 50.0F;
        changed_slave.effective_sensor_temperature = -20.0F;
        changed_master.intrinsic.cx = 55.0;
        changed_slave.intrinsic.cx = 45.0;
        panostitchkit::resetDjiEisPanoRollingCpuMeshState(cache_state);
        CHECK(!cache_state.master_static_cached);
        CHECK(!cache_state.slave_static_cached);
        CHECK(cache_state.level_2_static_mesh.master.empty());
        CHECK(cache_state.level_2_static_mesh.slave.empty());
        auto recaptured = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            cache_state,
            options,
            changed_master,
            changed_slave,
            2,
            0);
        CHECK(recaptured.ok());
        if (first_cached && recaptured) {
            CHECK(!same_mesh_bits(first_cached.value(), recaptured.value()));
        }
    }

    options.camera_lens_type =
        panostitchkit::DjiEisCameraLensType::unified_central_5;
    camera.intrinsic.xi = 1.0;
    auto unified = panostitchkit::buildDjiEisDualCameraCpuMesh(
        options, camera, camera);
    CHECK(unified.ok());
    if (unified) {
        CHECK(near(unified.value().master[2 * 5 + 3].u,
                   0.600000023842, 1.0e-7));
        CHECK(near(unified.value().master[2 * 5 + 1].u,
                   0.400000005960, 1.0e-7));
        CHECK(near(unified.value().slave[1 * 5 + 2].u,
                   0.5, 1.0e-7));
        CHECK(near(unified.value().slave[1 * 5 + 2].v,
                   0.458578646183, 1.0e-7));
        CHECK(near(unified.value().slave[2 * 5].u, 0.0));
        CHECK(near(unified.value().slave[2 * 5].v, 0.0));
    }

    // 非零径向/切向/skew/温补夹具锁定 build 26798 反汇编确认的 FMA 与 float
    // 收窄顺序；上面的 Rosetta 公开 ABI golden 另覆盖全零系数基线。
    panostitchkit::DjiEisCpuMeshOptions nonzero_options;
    nonzero_options.grid_width = 7;
    nonzero_options.grid_height = 7;
    nonzero_options.sensor_width = 401;
    nonzero_options.sensor_height = 301;
    panostitchkit::DjiEisCpuCameraParameters nonzero_camera;
    nonzero_camera.intrinsic.fx = 173.25;
    nonzero_camera.intrinsic.fy = 171.75;
    nonzero_camera.intrinsic.cx = 199.3;
    nonzero_camera.intrinsic.cy = 148.7;
    nonzero_camera.intrinsic.radial = {
        0.031, -0.004, 0.0007, -0.00008, 0.000009};
    nonzero_camera.intrinsic.tangential = {0.0013, -0.0009};
    nonzero_camera.intrinsic.calibration_temperature = 20.0F;
    nonzero_camera.intrinsic.temperature_compensation_k = 0.00031F;
    nonzero_camera.effective_sensor_temperature = 32.5F;
    auto nonzero_ftheta = panostitchkit::buildDjiEisDualCameraCpuMesh(
        nonzero_options, nonzero_camera, nonzero_camera);
    CHECK(nonzero_ftheta.ok());
    if (nonzero_ftheta) {
        CHECK(floatBits(nonzero_ftheta.value().master[3 * 7 + 4].u) ==
              UINT32_C(0x3f774364));
        CHECK(floatBits(nonzero_ftheta.value().master[3 * 7 + 4].v) ==
              UINT32_C(0x3efe39f4));
        CHECK(floatBits(nonzero_ftheta.value().slave[2 * 7 + 5].u) ==
              UINT32_C(0x3fa540f7));
        CHECK(floatBits(nonzero_ftheta.value().slave[2 * 7 + 5].v) ==
              UINT32_C(0xbe4dcb8f));
    }
    nonzero_options.camera_lens_type =
        panostitchkit::DjiEisCameraLensType::unified_central_5;
    nonzero_camera.intrinsic.xi = 1.17;
    nonzero_camera.intrinsic.skew = 0.27;
    nonzero_camera.intrinsic.radial = {0.031, -0.004, 0.0007};
    auto nonzero_unified = panostitchkit::buildDjiEisDualCameraCpuMesh(
        nonzero_options, nonzero_camera, nonzero_camera);
    CHECK(nonzero_unified.ok());
    if (nonzero_unified) {
        CHECK(floatBits(nonzero_unified.value().master[3 * 7 + 4].u) ==
              UINT32_C(0x3f39a8c8));
        CHECK(floatBits(nonzero_unified.value().master[3 * 7 + 4].v) ==
              UINT32_C(0x3efde25b));
        CHECK(floatBits(nonzero_unified.value().slave[2 * 7 + 5].u) ==
              UINT32_C(0x3f74a734));
        CHECK(floatBits(nonzero_unified.value().slave[2 * 7 + 5].v) ==
              UINT32_C(0x3dbdfea2));
    }

    std::array<std::uint32_t, 3> lens_master_v_bits{};
    std::array<std::uint32_t, 3> lens_slave_v_bits{};
    for (std::int32_t pano_lens_type = 1;
         pano_lens_type <= 3;
         ++pano_lens_type) {
        options.pano_lens_type = pano_lens_type;
        auto private_table = panostitchkit::buildDjiEisDualCameraCpuMesh(
            options, camera, camera);
        CHECK(private_table.ok());
        if (private_table) {
            CHECK(private_table.value().master.size() == 25U);
            CHECK(private_table.value().slave.size() == 25U);
            const std::size_t table_index =
                static_cast<std::size_t>(pano_lens_type - 1);
            lens_master_v_bits[table_index] = floatBits(
                private_table.value().master[2U * 5U + 3U].v);
            lens_slave_v_bits[table_index] = floatBits(
                private_table.value().slave[1U * 5U + 2U].v);
            CHECK(std::isfinite(
                private_table.value().master[2U * 5U + 3U].u));
            CHECK(std::isfinite(
                private_table.value().slave[1U * 5U + 2U].v));
        }
    }
    CHECK(lens_master_v_bits[0] != lens_master_v_bits[1]);
    CHECK(lens_master_v_bits[1] != lens_master_v_bits[2]);
    CHECK(lens_slave_v_bits[0] != lens_slave_v_bits[1]);
    CHECK(lens_slave_v_bits[1] != lens_slave_v_bits[2]);

    options.pano_lens_type = 4;
    auto invalid_pano_lens = panostitchkit::buildDjiEisDualCameraCpuMesh(
        options, camera, camera);
    CHECK(!invalid_pano_lens.ok());
    if (!invalid_pano_lens) {
        CHECK(invalid_pano_lens.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }
}

void testDjiPanoRectCpuRaster() {
    CHECK(panostitchkit::kDjiStudio101PanoRectGridWidth1145 == 240U);
    CHECK(panostitchkit::kDjiStudio101PanoRectGridHeight1145 == 120U);

    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = 2U;
    mesh.height = 2U;
    // 非共面 UV 可区分产品两片三角形插值与错误的双线性插值。
    mesh.master = {
        {0.0F, 0.0F}, {1.0F, 0.0F},
        {0.0F, 1.0F}, {0.2F, 0.2F},
    };
    mesh.slave.assign(4U, {1.0F, 1.0F});

    panostitchkit::DjiPanoRectMaskPair masks;
    masks.camera_0_master.width = 2U;
    masks.camera_0_master.height = 2U;
    masks.camera_0_master.encoded_red = {0U, 255U, 255U, 0U};
    masks.camera_1_slave.width = 2U;
    masks.camera_1_slave.height = 2U;
    masks.camera_1_slave.encoded_red.assign(4U, 128U);

    auto raster = panostitchkit::rasterizeDjiPanoRectCpuMesh(
        mesh, masks, 2U, 2U);
    CHECK(raster.ok());
    if (raster) {
        CHECK(raster.value().mesh_width == 2U);
        CHECK(raster.value().mesh_height == 2U);
        CHECK(raster.value().points.size() == 4U);
        const auto& top_left = raster.value().points[0U];
        CHECK(near(top_left.master_u, 0.25, 1.0e-6));
        CHECK(near(top_left.master_v, 0.25, 1.0e-6));
        CHECK(top_left.valid == 3U);
        CHECK(near(top_left.master_alpha, 0.0));

        // (tx,ty)=(0.75,0.75) 落在 TR,BL,BR 片：
        // 0.25*TR + 0.25*BL + 0.5*BR = (0.35,0.35)。
        const auto& bottom_right = raster.value().points[3U];
        CHECK(near(bottom_right.master_u, 0.35, 1.0e-6));
        CHECK(near(bottom_right.master_v, 0.35, 1.0e-6));
        CHECK(bottom_right.valid == 3U);
        const double encoded_128 = 128.0 / 255.0;
        const double linear_128 = std::pow(
            (encoded_128 + 0.055) / 1.055, 2.4);
        // mask 是 BGRA8Unorm_sRGB：必须先 EOTF，再在线性域滤波，并收窄 half。
        CHECK(near(bottom_right.slave_alpha, linear_128, 2.0e-4));
        // Apple 固定功能采样器把 0.2 权重量化为 51/256；线性域 checker
        // 得到 2*w*(1-w)，再按该 shader 的 half RTZ 收窄为 0x351a。
        // 若误用连续 0.2、RNE 或在 sRGB 码值域滤波，都会逐 bit 不同。
        CHECK(bottom_right.master_alpha ==
              panostitchkit::decodeIeee754Binary16(0x351aU));

        auto master_image = panostitchkit::Rgba16Image::allocate(2U, 2U);
        auto slave_image = panostitchkit::Rgba16Image::allocate(2U, 2U);
        CHECK(master_image.ok());
        CHECK(slave_image.ok());
        if (master_image && slave_image) {
            for (std::size_t index = 0U; index < 4U; ++index) {
                master_image.value().pixels[index * 4U] = 1000U;
                master_image.value().pixels[index * 4U + 1U] = 2000U;
                master_image.value().pixels[index * 4U + 2U] = 3000U;
                master_image.value().pixels[index * 4U + 3U] = 65000U;
                slave_image.value().pixels[index * 4U] = 40000U;
                slave_image.value().pixels[index * 4U + 1U] = 50000U;
                slave_image.value().pixels[index * 4U + 2U] = 60000U;
                slave_image.value().pixels[index * 4U + 3U] = 12345U;
            }
            auto rendered =
                panostitchkit::renderDjiPanoRectCpuRemapRgba16(
                    master_image.value().view(),
                    slave_image.value().view(),
                    raster.value());
            auto fused = panostitchkit::renderDjiPanoRectCpuMeshRgba16(
                mesh,
                masks,
                2U,
                2U,
                master_image.value().view(),
                slave_image.value().view());
            CHECK(rendered.ok());
            CHECK(fused.ok());
            if (rendered) {
                // upper=slave/camera1、lower=master/camera0；mask 只替换 alpha，
                // RGB 不随 alpha 预乘，也不沿用原图 alpha。
                CHECK(rendered.value().upper.pixels[0U] == 40000U);
                CHECK(rendered.value().upper.pixels[1U] == 50000U);
                CHECK(rendered.value().upper.pixels[2U] == 60000U);
                CHECK(rendered.value().upper.pixels[3U] ==
                      static_cast<std::uint16_t>(
                          top_left.slave_alpha * 65535.0F));
                CHECK(rendered.value().lower.pixels[0U] == 1000U);
                CHECK(rendered.value().lower.pixels[1U] == 2000U);
                CHECK(rendered.value().lower.pixels[2U] == 3000U);
                CHECK(rendered.value().lower.pixels[3U] == 0U);
            }
            if (rendered && fused) {
                // 8K 使用的融合入口必须与“先栅格化 remap、再采图”的参考
                // 路径逐 uint16 一致，不能因并行或省略中间缓冲改变数值。
                CHECK(fused.value().upper.pixels ==
                      rendered.value().upper.pixels);
                CHECK(fused.value().lower.pixels ==
                      rendered.value().lower.pixels);
            }
        }
    }

    // AIR 对 0/1 使用闭区间判断；normalized-linear 再 clamp_to_edge。
    panostitchkit::DjiEisDualCameraCpuMesh boundary_mesh;
    boundary_mesh.width = 2U;
    boundary_mesh.height = 2U;
    boundary_mesh.master.assign(4U, {0.0F, 0.0F});
    boundary_mesh.slave.assign(4U, {1.0F, 1.0F});
    auto boundary = panostitchkit::rasterizeDjiPanoRectCpuMesh(
        boundary_mesh, masks, 1U, 1U);
    CHECK(boundary.ok());
    if (boundary) {
        CHECK(boundary.value().points[0U].valid == 3U);
        CHECK(near(boundary.value().points[0U].master_alpha, 0.0));
        const double encoded_128 = 128.0 / 255.0;
        const double linear_128 = std::pow(
            (encoded_128 + 0.055) / 1.055, 2.4);
        CHECK(near(
            boundary.value().points[0U].slave_alpha,
            linear_128,
            2.0e-4));
    }
    boundary_mesh.slave.assign(4U, {1.0001F, 1.0F});
    auto outside = panostitchkit::rasterizeDjiPanoRectCpuMesh(
        boundary_mesh, masks, 1U, 1U);
    CHECK(outside.ok());
    if (outside) {
        CHECK(outside.value().points[0U].valid == 1U);
        CHECK(near(outside.value().points[0U].slave_alpha, 0.0));
    }

    // 默认 JPEG 经 MTKTextureLoader 解码后的码值指纹独立于 libjpeg/ffmpeg。
    auto product_masks =
        panostitchkit::loadDjiStudio101PanoRectMasks1145();
    const auto legacy_resources = panostitchkit::resolveDjiStudio1145Resources();
    if (legacy_resources) {
        CHECK(product_masks.ok());
    } else {
        CHECK(legacy_resources.status().code == panostitchkit::ErrorCode::unsupported);
        CHECK(!product_masks.ok());
        CHECK(product_masks.status().code == panostitchkit::ErrorCode::unsupported);
    }
    if (product_masks) {
        CHECK(product_masks.value().camera_0_master.width == 3840U);
        CHECK(product_masks.value().camera_0_master.height == 3840U);
        CHECK(fnv1a64(product_masks.value().camera_0_master.encoded_red) ==
              UINT64_C(0x6edd9a33e9b68c62));
        CHECK(fnv1a64(product_masks.value().camera_1_slave.encoded_red) ==
              UINT64_C(0x4c0d12cc6be1786c));
    }

    const auto current_resources = std::filesystem::path(__FILE__).parent_path().parent_path() /
        "resources/dji-studio/1.2.11-build28782";
    auto oq102_masks = panostitchkit::loadDjiStudio102PanoRectMasks1211(
        current_resources.string());
    CHECK(oq102_masks.ok());
    if (oq102_masks) {
        const auto& master = oq102_masks.value().camera_0_master;
        const auto& slave = oq102_masks.value().camera_1_slave;
        CHECK(master.width == 1920U && master.height == 1920U);
        CHECK(slave.width == 1920U && slave.height == 1920U);
        CHECK(!master.srgb_sampling && !slave.srgb_sampling);
        CHECK(fnv1a64(master.encoded_red) == UINT64_C(0xcd85b74ae9b989f9));
        CHECK(fnv1a64(slave.encoded_red) == UINT64_C(0xb59bddd2887898f3));
    }

    panostitchkit::DjiEisDualCameraCpuMesh wrong_product_mesh;
    wrong_product_mesh.width = 240U;
    wrong_product_mesh.height = 240U;
    wrong_product_mesh.master.resize(240U * 240U);
    wrong_product_mesh.slave.resize(240U * 240U);
    auto wrong_product =
        panostitchkit::rasterizeDjiStudio101PanoRectCpuMesh1145(
            wrong_product_mesh, 1U, 1U);
    CHECK(!wrong_product.ok());
}

void testProjection() {
    constexpr double theta = 0.5;
    panostitchkit::FThetaCalibration calibration;
    calibration.fx = 100.0;
    calibration.fy = 120.0;
    calibration.cx = 10.0;
    calibration.cy = 20.0;
    calibration.radial[0] = 0.1;
    calibration.radial_count = 1;
    auto projected = panostitchkit::projectFTheta(
        calibration, {std::sin(theta), 0.0, std::cos(theta)});
    CHECK(projected.ok());
    if (projected) {
        CHECK(near(projected.value().x, 61.25));
        CHECK(near(projected.value().y, 20.0));
    }

    auto center = panostitchkit::projectFTheta(calibration, {0.0, 0.0, 1.0});
    CHECK(center.ok());
    if (center) {
        CHECK(near(center.value().x, 10.0));
        CHECK(near(center.value().y, 20.0));
    }

    panostitchkit::EquidistantRectifiedCamera rectified{100.0, 0.0, 0.0};
    auto ray = panostitchkit::backProjectEquidistant(rectified, {50.0, 0.0});
    CHECK(ray.ok());
    if (ray) {
        CHECK(near(ray.value().x, std::sin(theta)));
        CHECK(near(ray.value().z, std::cos(theta)));
    }

    auto center_ray = panostitchkit::backProjectEquidistant(rectified, {0.0, 0.0});
    CHECK(center_ray.ok());
    if (center_ray) {
        CHECK(near(center_ray.value().z, 1.0));
    }

    auto top = panostitchkit::equirectangularRay(0, 0, 4, 4);
    auto bottom = panostitchkit::equirectangularRay(0, 3, 4, 4);
    CHECK(top.ok());
    CHECK(bottom.ok());
    if (top && bottom) {
        CHECK(top.value().y < 0.0);
        CHECK(bottom.value().y > 0.0);
    }
}

panostitchkit::FactoryLensCalibration makeWideLens() {
    panostitchkit::FactoryLensCalibration lens;
    lens.fx = 15.0;
    lens.fy = 15.0;
    lens.cx = 49.5;
    lens.cy = 49.5;
    lens.image_width = 100;
    lens.image_height = 100;
    lens.camera_extrinsic = {};
    lens.camera_imu_extrinsic = {};
    return lens;
}

void testVideoMetadata() {
    const auto mp4 = makeDjiMetadataMp4();
    auto parsed = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    CHECK(parsed.ok());
    if (!parsed) {
        return;
    }
    const auto& metadata = parsed.value();
    CHECK(metadata.product_schema == "oqb101");
    CHECK(metadata.proto_file_name == "dvtm_oqb101.proto");
    CHECK(metadata.library_proto_version == "1.2.3");
    CHECK(metadata.product_proto_version == "4.5.6");
    CHECK(metadata.product_name == "01.00");
    CHECK(metadata.metadata_track_count == 1);
    CHECK(metadata.metadata_sample_count == 1);
    CHECK(metadata.imu_sampling_rate == 400U);
    CHECK(metadata.sensor_frame_rate.has_value());
    if (metadata.sensor_frame_rate) {
        CHECK(near(*metadata.sensor_frame_rate, 30.0));
    }
    CHECK(metadata.readout_time == 123456U);
    CHECK(metadata.sensor_direction == -1);
    CHECK(metadata.itd_value == -37);
    CHECK(metadata.lro_value == 4702U);
    CHECK(metadata.sensor_width == 3840U);
    CHECK(metadata.sensor_height == 1920U);
    CHECK(metadata.calibration.has_value());
    if (metadata.calibration) {
        // wire 顺序是 slave(字段 1)、master(字段 2)，公开 Innate 必须换序。
        CHECK(near(metadata.calibration->master.fx, 2001.0));
        CHECK(metadata.calibration_lens_model == 8.0F);
        CHECK(near(metadata.calibration->slave.fx, 1001.0));
        CHECK(metadata.calibration->master.image_width == 3840U);
        CHECK(metadata.calibration->master.image_height == 1920U);
        CHECK(metadata.calibration->master.radial_count == 5U);
        CHECK(metadata.calibration->master.tangential_count == 2U);
        CHECK(near(metadata.calibration->master.radial[4], 0.00005));
        CHECK(near(metadata.calibration->master.tangential[1], -0.002));
        CHECK(near(metadata.calibration->master.camera_extrinsic.x, 0.0));
        CHECK(near(metadata.calibration->master.camera_extrinsic.w, 1.0));
        CHECK(near(metadata.calibration->master.camera_imu_extrinsic.w, 1.0));
        CHECK(!metadata.calibration->master.camera_imu_calibration_enabled);
    }
    auto panorama_to_imu =
        panostitchkit::djiVideoPanoramaToImu(metadata);
    CHECK(panorama_to_imu.ok());
    if (panorama_to_imu) {
        const auto expected = panostitchkit::djiExtrinsicQuaternion(
            90.25, 0.5, 0.75);
        CHECK(near(panorama_to_imu.value().x, expected.x, 1.0e-7));
        CHECK(near(panorama_to_imu.value().y, expected.y, 1.0e-7));
        CHECK(near(panorama_to_imu.value().z, expected.z, 1.0e-7));
        CHECK(near(panorama_to_imu.value().w, expected.w, 1.0e-7));
    }
    CHECK(metadata.imu_frames.size() == 1);
    if (metadata.imu_frames.empty()) {
        return;
    }

    const auto& frame = metadata.imu_frames.front();
    CHECK(frame.frame_sequence == 42U);
    CHECK(frame.frame_timestamp == 987654321U);
    CHECK(frame.stream_id == 7U);
    CHECK(frame.device_timestamp == 123460U);
    CHECK(frame.device_frequency.has_value());
    if (frame.device_frequency) {
        CHECK(near(*frame.device_frequency, 400.0));
    }
    CHECK(frame.vsync_position == 37U);
    CHECK(frame.exposure_time.size() == 2);
    if (frame.exposure_time.size() == 2) {
        CHECK(frame.exposure_time[0] == 1);
        CHECK(frame.exposure_time[1] == 120);
    }
    CHECK(frame.multi_current.has_value());
    CHECK(frame.multi_previous.has_value());
    CHECK(frame.multi_next.has_value());
    CHECK(!frame.attitude_after_fusion.has_value());
    const auto* attitude = frame.preferredAttitude();
    CHECK(attitude != nullptr);
    if (attitude != nullptr) {
        CHECK(attitude->timestamp == 1000U);
        CHECK(attitude->vsync == 73U);
        CHECK(near(attitude->offset, 0.25));
        CHECK(attitude->imu_to_world.size() == 2);
        if (!attitude->imu_to_world.empty()) {
            CHECK(near(attitude->imu_to_world[0].w, 1.0));
            CHECK(near(attitude->imu_to_world[0].x, 0.1));
            CHECK(near(attitude->imu_to_world[0].y, 0.2));
            CHECK(near(attitude->imu_to_world[0].z, 0.3));
        }
    }

    panostitchkit::PanoramaCalibration calibration;
    calibration.master = makeWideLens();
    calibration.slave = makeWideLens();
    auto view_hold = panostitchkit::makeVideoViewHold(
        metadata, frame, calibration, panostitchkit::Quaternion{});
    CHECK(view_hold.ok());
    if (view_hold) {
        CHECK(view_hold.value().enabled);
        CHECK(view_hold.value().reverse_scan);
        CHECK(view_hold.value().current_imu_to_world.size() == 2);
    }
    auto embedded_view_hold = panostitchkit::makeVideoViewHold(
        metadata, frame, panostitchkit::Quaternion{});
    CHECK(embedded_view_hold.ok());
    if (embedded_view_hold && panorama_to_imu) {
        CHECK(near(embedded_view_hold.value().panorama_to_imu.x,
                   panorama_to_imu.value().x, 1.0e-9));
        CHECK(near(embedded_view_hold.value().panorama_to_imu.w,
                   panorama_to_imu.value().w, 1.0e-9));
    }

    const std::uint8_t invalid[] = {0, 0, 0, 4, 'b', 'a', 'd', '!'};
    CHECK(!panostitchkit::parseDjiVideoMetadata(invalid, sizeof(invalid)).ok());

    // Osmo 360 2.0.x 使用 oq101 文件名，但沿用 OQB101 的 wire 布局。必须
    // 命中显式 profile，不能只靠姿态结构推断；否则 clip 级 EIS 时序会丢失。
    {
        const auto sample = makeDjiMetadataMp4FromSamples({
            makeOqb101ProductMetaSample("dvtm_OQ102.proto", false,
                                       false, false, 42.0F)});
        const auto parsed = panostitchkit::parseDjiVideoMetadata(sample.data(), sample.size());
        CHECK(parsed.ok());
        if (parsed) {
            const auto& m = parsed.value();
            CHECK(m.product_schema == "oq102");
            CHECK(m.proto_file_name == "dvtm_OQ102.proto");
            CHECK(m.imu_sampling_rate == 400U);
            CHECK(m.sensor_frame_rate == 30.0F);
            CHECK(m.itd_value == -37);
            CHECK(m.eis_itd_value == 267);
            CHECK(m.lro_value == 4702U);
            CHECK(m.calibration.has_value());
            CHECK(m.imu_frames.size() == 1U);
            CHECK(m.exposure_frames.size() == 1U);
            CHECK(m.sensor_temperature_frames.empty());
            if (!m.imu_frames.empty()) CHECK(!m.imu_frames.front().sensor_temperature);
        }
    }
    const auto oq101_mp4 = makeDjiMetadataMp4("dvtm_oq101.proto");
    for (const auto temperature : {std::optional<float>{},
                                   std::optional<float>{0.0F},
                                   std::optional<float>{42.25F}}) {
        const auto sample = makeDjiMetadataMp4FromSamples({
            makeOqb101ProductMetaSample("dvtm_oq101.proto", false,
                                       false, false, temperature)});
        const auto parsed = panostitchkit::parseDjiVideoMetadata(sample.data(), sample.size());
        CHECK(parsed.ok());
        if (parsed && !parsed.value().imu_frames.empty()) {
            CHECK(parsed.value().imu_frames.front().sensor_temperature == temperature);
        }
    }
    {
        const auto sample = makeDjiMetadataMp4FromSamples({
            makeOqb101ProductMetaSample("dvtm_oq101.proto", false,
                                       false, false, 43.5F, true)});
        const auto parsed = panostitchkit::parseDjiVideoMetadata(sample.data(), sample.size());
        CHECK(parsed.ok());
        if (parsed) {
            CHECK(parsed.value().imu_frames.empty());
            CHECK(parsed.value().exposure_frames.size() == 1U);
            CHECK(parsed.value().metadata_track_indices == std::vector<std::size_t>({0U}));
            if (!parsed.value().exposure_frames.empty()) {
                const auto& e = parsed.value().exposure_frames.front();
                CHECK(e.exposure_time == std::vector<std::int32_t>({1,120}));
                CHECK(e.frame_timestamp == 987654321U);
                CHECK(e.frame_sequence == 42U);
                CHECK(e.stream_id == 7U);
                CHECK(e.metadata_track == 0U && e.metadata_sample == 0U);
            }
            CHECK(parsed.value().sensor_temperature_frames.size() == 1U);
            if (!parsed.value().sensor_temperature_frames.empty()) {
                const auto& t = parsed.value().sensor_temperature_frames.front();
                CHECK(t.value == 43.5F);
                CHECK(t.frame_sequence == 42U);
                CHECK(t.frame_timestamp == 987654321U);
                CHECK(t.stream_id == 7U);
                CHECK(t.metadata_track == 0U);
                CHECK(t.metadata_sample == 0U);
            }
        }
    }
    for (bool absent : {false, true}) {
        const auto sample = makeDjiMetadataMp4FromSamples({
            makeOqb101ProductMetaSample("dvtm_oq101.proto", false,
                false, false, std::nullopt, true, absent, true)});
        const auto parsed = panostitchkit::parseDjiVideoMetadata(sample.data(), sample.size());
        CHECK(parsed.ok());
        if (parsed) {
            CHECK(parsed.value().imu_frames.empty());
            CHECK(parsed.value().sensor_temperature_frames.empty());
            CHECK(parsed.value().exposure_frames.size() == (absent ? 0U : 1U));
            if (!parsed.value().exposure_frames.empty())
                CHECK(parsed.value().exposure_frames.front().exposure_time.empty());
        }
    }
    {
        panostitchkit::DjiVideoMetadata input;
        for (unsigned i=0;i<3;++i) {
            input.exposure_frames.push_back({i,1000000U+i*20000U,0,4,i,{1,120}});
            input.sensor_temperature_frames.push_back({i,99U-i,0,4,i,float(11U*(i+1U))});
        }
        auto timeline = panostitchkit::VideoTemperatureTimeline::fromMetadata(input,4);
        CHECK(timeline.ok() && timeline.value().valid());
        if (timeline) {
            CHECK(timeline.value().atIndex(-1)==-1.0F);
            CHECK(timeline.value().atIndex(3)==-1.0F);
            CHECK(timeline.value().atTimeMilliseconds(9)==11.0F);
            CHECK(timeline.value().atTimeMilliseconds(10)==22.0F);
            CHECK(timeline.value().atTimeMilliseconds(30)==33.0F);
            CHECK(timeline.value().atTimeMilliseconds(INT64_MIN)==11.0F);
            CHECK(timeline.value().atTimeMilliseconds(INT64_MAX)==33.0F);
        }
        input.sensor_temperature_frames.pop_back();
        auto missing = panostitchkit::VideoTemperatureTimeline::fromMetadata(input,4);
        CHECK(missing.ok() && !missing.value().valid());
        if (missing) CHECK(missing.value().atTimeMilliseconds(0)==-1.0F);
        input.exposure_frames[1].frame_timestamp=0;
        CHECK(!panostitchkit::VideoTemperatureTimeline::fromMetadata(input,4).ok());
    }
    auto oq101 = panostitchkit::parseDjiVideoMetadata(
        oq101_mp4.data(), oq101_mp4.size());
    CHECK(oq101.ok());
    if (oq101) {
        CHECK(oq101.value().product_schema == "oq101");
        CHECK(oq101.value().imu_sampling_rate == 400U);
        CHECK(oq101.value().itd_value == -37);
        CHECK(oq101.value().eis_itd_value == 267);
        CHECK(oq101.value().lro_value == 4702U);
        CHECK(oq101.value().sensor_width == 3840U);
        CHECK(oq101.value().sensor_height == 1920U);
        CHECK(oq101.value().imu_frames.size() == 1U);
        if (!oq101.value().imu_frames.empty()) {
            CHECK(oq101.value().imu_frames.front().multi_current.has_value());
            CHECK(oq101.value().imu_frames.front().vsync_position == 37U);
        }
    }

    // DJI 的 proto3 生成器会省略隐式 presence 标量的零值。外层 wrapper/
    // quaternion message 存在时，解析结果仍须与 Studio getter 一致地取 0；
    // 外层 message 真正缺失时则继续保留 optional 的缺失语义。
    const auto proto3_zero_mp4 = makeDjiMetadataMp4(
        "dvtm_oq101.proto", true);
    auto proto3_zero = panostitchkit::parseDjiVideoMetadata(
        proto3_zero_mp4.data(), proto3_zero_mp4.size());
    CHECK(proto3_zero.ok());
    if (proto3_zero) {
        const auto& zero_metadata = proto3_zero.value();
        CHECK(zero_metadata.readout_time.has_value());
        CHECK(zero_metadata.readout_time == 0U);
        CHECK(zero_metadata.sensor_direction.has_value());
        CHECK(zero_metadata.sensor_direction == 0);
        CHECK(zero_metadata.imu_sampling_rate.has_value());
        CHECK(zero_metadata.imu_sampling_rate == 0U);
        CHECK(zero_metadata.itd_value.has_value());
        CHECK(zero_metadata.itd_value == 0);
        CHECK(zero_metadata.lro_value.has_value());
        CHECK(zero_metadata.lro_value == 0U);
        CHECK(zero_metadata.calibration.has_value());
        if (zero_metadata.calibration) {
            const auto& master = zero_metadata.calibration->master;
            const auto& slave = zero_metadata.calibration->slave;
            CHECK(near(master.cx, 0.0));
            CHECK(near(master.cy, 0.0));
            CHECK(near(master.yaw, 0.0));
            CHECK(near(master.roll, 0.0));
            CHECK(near(slave.cx, 0.0));
            CHECK(near(slave.cy, 0.0));
            CHECK(near(slave.roll, 0.0));
            CHECK(near(master.camera_extrinsic.x, 0.0));
            CHECK(near(master.camera_extrinsic.y, 0.0));
            CHECK(near(master.camera_extrinsic.z, 0.0));
            CHECK(near(master.camera_extrinsic.w, 1.0));
        }
        CHECK(zero_metadata.imu_frames.size() == 1U);
        if (!zero_metadata.imu_frames.empty()) {
            const auto& zero_frame = zero_metadata.imu_frames.front();
            CHECK(zero_frame.vsync_position.has_value());
            CHECK(zero_frame.vsync_position == 0U);
            CHECK(zero_frame.multi_current.has_value());
            if (zero_frame.multi_current) {
                // DeviceAttitude.vsync 是另一套累计计数，不能填入相位字段。
                CHECK(zero_frame.multi_current->vsync == 73U);
            }
        }
    }

    const auto missing_vsync_mp4 = makeDjiMetadataMp4(
        "dvtm_oq101.proto", false, true);
    auto missing_vsync = panostitchkit::parseDjiVideoMetadata(
        missing_vsync_mp4.data(), missing_vsync_mp4.size());
    CHECK(missing_vsync.ok());
    if (missing_vsync && !missing_vsync.value().imu_frames.empty()) {
        CHECK(!missing_vsync.value().imu_frames.front()
                   .vsync_position.has_value());
    }

    const auto missing_readout_mp4 = makeDjiMetadataMp4(
        "dvtm_oq101.proto", true, false, true);
    auto missing_readout = panostitchkit::parseDjiVideoMetadata(
        missing_readout_mp4.data(), missing_readout_mp4.size());
    CHECK(missing_readout.ok());
    if (missing_readout) {
        CHECK(!missing_readout.value().readout_time.has_value());
    }

    const auto populated_sample = makeOqb101ProductMetaSample(
        "dvtm_oq101.proto");
    const auto placeholder_sample = makeOqb101ProductMetaSample(
        "dvtm_oq101.proto", true);
    for (const auto& samples : {
             std::vector<std::vector<std::uint8_t>>{
                 populated_sample, placeholder_sample},
             std::vector<std::vector<std::uint8_t>>{
                 placeholder_sample, populated_sample},
         }) {
        // 双 djmd 轨和逐帧 ProductMeta 会重复 clip wrapper：非零片段常量
        // 必须优先于另一轨/后续帧的空 proto3 wrapper，与遍历顺序无关。
        const auto merged_mp4 = makeDjiMetadataMp4FromSamples(samples);
        auto merged = panostitchkit::parseDjiVideoMetadata(
            merged_mp4.data(), merged_mp4.size());
        CHECK(merged.ok());
        if (merged) {
            CHECK(merged.value().readout_time == 123456U);
            CHECK(merged.value().sensor_direction == -1);
            CHECK(merged.value().imu_sampling_rate == 400U);
            CHECK(merged.value().itd_value == -37);
            CHECK(merged.value().lro_value == 4702U);
        }
    }
}

void testVideoSliceTiming() {
    constexpr double pi = 3.14159265358979323846;
    const panostitchkit::Quaternion identity;
    const panostitchkit::Quaternion quarter_turn{
        0.0, 0.0, std::sin(pi / 4.0), std::cos(pi / 4.0)};

    panostitchkit::TimedVideoAttitude current_attitude;
    current_attitude.imu_to_world = {identity, quarter_turn};
    panostitchkit::VideoImuFrame frame;
    frame.vsync_position = 8;
    frame.exposure_time = {0, 1};
    frame.multi_current = current_attitude;

    panostitchkit::DjiVideoMetadata metadata;
    metadata.product_name = "01.00";
    metadata.imu_sampling_rate = 1000;
    metadata.sensor_frame_rate = 30.0F;
    metadata.itd_value = 264;
    metadata.lro_value = 1000;
    metadata.sensor_height = 1000;
    metadata.sensor_direction = -1;

    const auto pano_timing = panostitchkit::djiPanoRollingSliceTiming();
    CHECK(pano_timing.slice_count == 2400U);
    CHECK(pano_timing.slice_start == 240);
    CHECK(pano_timing.slice_extent == 1920);
    const auto active_pano_timing =
        panostitchkit::djiPanoRollingActiveSliceTiming();
    CHECK(active_pano_timing.slice_count == 1920U);
    CHECK(active_pano_timing.slice_start == 0);
    CHECK(active_pano_timing.slice_extent == 1920);

    panostitchkit::VideoSliceTiming timing;
    timing.slice_count = 3;
    timing.slice_extent = 2;
    auto sampled = panostitchkit::sampleVideoSliceAttitudes(
        metadata, frame, timing);
    CHECK(sampled.ok());
    if (sampled) {
        CHECK(sampled.value().size() == 3);
        CHECK(near(sampled.value()[0].z, 0.0));
        CHECK(near(sampled.value()[0].w, 1.0));
        CHECK(near(sampled.value()[1].z, std::sin(pi / 8.0), 1.0e-5));
        CHECK(near(sampled.value()[1].w, std::cos(pi / 8.0), 1.0e-5));
        CHECK(near(sampled.value()[2].z, quarter_turn.z, 1.0e-5));
        CHECK(near(sampled.value()[2].w, quarter_turn.w, 1.0e-5));
    }

    auto pano_rotations =
        panostitchkit::buildDjiEisVideoPanoRollingRotations(
            metadata, frame);
    CHECK(pano_rotations.ok());
    if (pano_rotations) {
        CHECK(pano_rotations.value().master.size() == 2400U);
        CHECK(pano_rotations.value().slave.size() == 2400U);
        const auto& center = pano_rotations.value().master[1199U];
        CHECK(near(center(0, 0), 1.0, 1.0e-6));
        CHECK(near(center(1, 1), 1.0, 1.0e-6));
        CHECK(near(center(2, 2), 1.0, 1.0e-6));
    }

    // 此单轴夹具中，external reference 与正式 rolling 数学上相同，但
    // 实验路径不保证原版浮点顺序；正式路径的逐位契约由原版捕获测试锁定。
    // 换成片段首帧参考后，中心项保留跨帧差值。
    auto pano_samples = panostitchkit::sampleVideoSliceAttitudes(
        metadata, frame, pano_timing);
    CHECK(pano_samples.ok());
    if (pano_rotations && pano_samples) {
        auto same_reference =
            panostitchkit::buildDjiEisVideoPanoStabilizedRollingRotations(
                metadata,
                frame,
                pano_samples.value()[1199U]);
        CHECK(same_reference.ok());
        if (same_reference) {
            CHECK(same_reference.value().master.size() == 2400U);
            for (std::size_t index = 0U; index < 2400U; ++index) {
                for (std::size_t cell = 0; cell < 16; ++cell) {
                    CHECK(near(same_reference.value().master[index].values[cell],
                               pano_rotations.value().master[index].values[cell], 1.0e-6));
                    CHECK(near(same_reference.value().slave[index].values[cell],
                               pano_rotations.value().slave[index].values[cell], 1.0e-6));
                }
            }
        }
        auto clip_reference =
            panostitchkit::buildDjiEisVideoPanoStabilizedRollingRotations(
                metadata, frame, identity);
        CHECK(clip_reference.ok());
        if (clip_reference) {
            const auto& center = clip_reference.value().master[1199U];
            CHECK(!near(center(0, 0), 1.0, 1.0e-6) ||
                  !near(center(2, 0), 0.0, 1.0e-6));
        }
    }

    // Studio 的专用产品名分支使用浮点采样周期和 32 kHz ITD 修正。该配置
    // 让首个切片与上方通用公式落在同一个当前缓冲区边界。
    metadata.product_name = "53.0.0";
    metadata.itd_value = -1088;
    frame.vsync_position = 0;
    auto special = panostitchkit::sampleVideoSliceAttitudes(
        metadata, frame, timing);
    CHECK(special.ok());
    if (special) {
        CHECK(special.value().size() == 3);
        CHECK(near(special.value()[0].z, 0.0));
        CHECK(near(special.value()[1].z, std::sin(pi / 8.0), 1.0e-5));
        CHECK(near(special.value()[2].z, quarter_turn.z, 1.0e-5));
    }

    panostitchkit::PanoramaCalibration calibration;
    calibration.master = makeWideLens();
    calibration.slave = makeWideLens();
    auto view_hold = panostitchkit::makeVideoViewHold(
        metadata, frame, calibration, identity, timing);
    CHECK(view_hold.ok());
    if (view_hold) {
        CHECK(view_hold.value().current_imu_to_world.size() == 3);
        CHECK(view_hold.value().reverse_scan);
        CHECK(view_hold.value().sample_layout ==
              panostitchkit::ViewHoldSampleLayout::slice_centers);

        // 切片数等于输出高度时，每一行必须直接使用对应切片姿态；反向扫描
        // 只反转样本顺序，不能再把行中心按首尾端点二次插值。
        panostitchkit::RemapOptions row_options;
        row_options.output_width = 12;
        row_options.output_height = 3;
        auto sliced_remap = panostitchkit::buildPanoramaRemap(
            calibration, 100, 100, 100, 100, row_options,
            view_hold.value());
        CHECK(sliced_remap.ok());
        if (sliced_remap) {
            for (std::size_t row = 0; row < 3; ++row) {
                panostitchkit::ViewHoldOptions reference =
                    view_hold.value();
                reference.current_imu_to_world = {
                    view_hold.value().current_imu_to_world[2 - row]};
                reference.reverse_scan = false;
                auto expected = panostitchkit::buildPanoramaRemap(
                    calibration, 100, 100, 100, 100, row_options,
                    reference);
                CHECK(expected.ok());
                if (!expected) {
                    continue;
                }
                std::size_t compared_coordinates = 0;
                for (std::size_t x = 0; x < row_options.output_width; ++x) {
                    const auto& actual_point = sliced_remap.value().points[
                        row * row_options.output_width + x];
                    const auto& expected_point = expected.value().points[
                        row * row_options.output_width + x];
                    CHECK(actual_point.valid == expected_point.valid);
                    if ((actual_point.valid & 1U) != 0U) {
                        CHECK(near(actual_point.master_x,
                                   expected_point.master_x, 1.0e-5));
                        CHECK(near(actual_point.master_y,
                                   expected_point.master_y, 1.0e-5));
                        ++compared_coordinates;
                    }
                    if ((actual_point.valid & 2U) != 0U) {
                        CHECK(near(actual_point.slave_x,
                                   expected_point.slave_x, 1.0e-5));
                        CHECK(near(actual_point.slave_y,
                                   expected_point.slave_y, 1.0e-5));
                        ++compared_coordinates;
                    }
                }
                CHECK(compared_coordinates != 0);
            }
        }
    }

    // 样本数与输出高度不同时仍按切片中心重采样：两个样本映射到四行时，
    // 中间两行分别取 25% 和 75%，首尾行则夹紧到对应切片中心。
    panostitchkit::ViewHoldOptions center_samples;
    center_samples.enabled = true;
    center_samples.reference_imu_to_world = identity;
    center_samples.current_imu_to_world = {identity, quarter_turn};
    center_samples.panorama_to_imu = identity;
    center_samples.sample_layout =
        panostitchkit::ViewHoldSampleLayout::slice_centers;
    panostitchkit::RemapOptions center_options;
    center_options.output_width = 12;
    center_options.output_height = 4;
    auto center_remap = panostitchkit::buildPanoramaRemap(
        calibration, 100, 100, 100, 100, center_options, center_samples);
    CHECK(center_remap.ok());
    if (center_remap) {
        const std::array<panostitchkit::Quaternion, 4> expected_attitudes{{
            identity,
            panostitchkit::slerpDjiCompatible(identity, quarter_turn, 0.25),
            panostitchkit::slerpDjiCompatible(identity, quarter_turn, 0.75),
            quarter_turn,
        }};
        for (std::size_t row = 0; row < expected_attitudes.size(); ++row) {
            panostitchkit::ViewHoldOptions reference = center_samples;
            reference.current_imu_to_world = {expected_attitudes[row]};
            auto expected = panostitchkit::buildPanoramaRemap(
                calibration, 100, 100, 100, 100, center_options,
                reference);
            CHECK(expected.ok());
            if (!expected) {
                continue;
            }
            std::size_t compared_coordinates = 0;
            for (std::size_t x = 0; x < center_options.output_width; ++x) {
                const auto& actual_point = center_remap.value().points[
                    row * center_options.output_width + x];
                const auto& expected_point = expected.value().points[
                    row * center_options.output_width + x];
                CHECK(actual_point.valid == expected_point.valid);
                if ((actual_point.valid & 1U) != 0U) {
                    CHECK(near(actual_point.master_x,
                               expected_point.master_x, 1.0e-5));
                    CHECK(near(actual_point.master_y,
                               expected_point.master_y, 1.0e-5));
                    ++compared_coordinates;
                }
                if ((actual_point.valid & 2U) != 0U) {
                    CHECK(near(actual_point.slave_x,
                               expected_point.slave_x, 1.0e-5));
                    CHECK(near(actual_point.slave_y,
                               expected_point.slave_y, 1.0e-5));
                    ++compared_coordinates;
                }
            }
            CHECK(compared_coordinates != 0);
        }
    }

    // 静态 DJI remap 后的经纬域也能直接消费同一份 ViewHold。坐标表与像素
    // 采样分离，单位姿态应逐像素保持 8/16 位输入，逐行姿态则必须产生动态表。
    panostitchkit::ViewHoldOptions equirect_hold;
    equirect_hold.enabled = true;
    equirect_hold.reference_imu_to_world = identity;
    equirect_hold.current_imu_to_world = {identity};
    equirect_hold.panorama_to_imu = identity;
    auto identity_map = panostitchkit::buildEquirectangularViewHoldMap(
        8U, 4U, equirect_hold);
    CHECK(identity_map.ok());
    auto image8 = panostitchkit::Image::allocate(
        8U, 4U, panostitchkit::PixelFormat::bgra8);
    CHECK(image8.ok());
    if (identity_map && image8) {
        for (std::size_t index = 0U;
             index < image8.value().pixels.size();
             ++index) {
            image8.value().pixels[index] = static_cast<std::uint8_t>(index);
        }
        auto warped = panostitchkit::applyEquirectangularViewHoldMap(
            image8.value().view(), identity_map.value());
        CHECK(warped.ok());
        if (warped) {
            CHECK(warped.value().pixels == image8.value().pixels);
        }
    }
    auto image16 = panostitchkit::Rgba16Image::allocate(8U, 4U);
    CHECK(image16.ok());
    if (identity_map && image16) {
        for (std::size_t index = 0U;
             index < image16.value().pixels.size();
             ++index) {
            image16.value().pixels[index] = static_cast<std::uint16_t>(
                index * 257U);
        }
        auto warped =
            panostitchkit::applyEquirectangularViewHoldMapRgba16(
                image16.value().view(), identity_map.value());
        CHECK(warped.ok());
        if (warped) {
            CHECK(warped.value().pixels == image16.value().pixels);
        }
    }
    equirect_hold.current_imu_to_world = {identity, quarter_turn};
    equirect_hold.sample_layout =
        panostitchkit::ViewHoldSampleLayout::slice_centers;
    auto rolling_map = panostitchkit::buildEquirectangularViewHoldMap(
        8U, 4U, equirect_hold);
    CHECK(rolling_map.ok());
    if (identity_map && rolling_map) {
        CHECK(!near(
            rolling_map.value().source_coordinates.back().x,
            identity_map.value().source_coordinates.back().x,
            1.0e-4));
    }

    frame.exposure_time.clear();
    CHECK(!panostitchkit::sampleVideoSliceAttitudes(
               metadata, frame, timing)
               .ok());
    timing.exposure_numerator = 0;
    timing.exposure_denominator = 1;
    CHECK(panostitchkit::sampleVideoSliceAttitudes(
              metadata, frame, timing)
              .ok());
}

void testStaticRemapAndBlend() {
    CHECK(near(panostitchkit::djiNovelLinearMasterWeight(65, 35, 100, 42),
               0.0));
    CHECK(near(panostitchkit::djiNovelLinearMasterWeight(65, 35, 100, 50),
               0.5));
    CHECK(near(panostitchkit::djiNovelLinearMasterWeight(65, 35, 100, 58),
               1.0));
    CHECK(near(panostitchkit::djiNovelLinearMasterWeight(99, 99, 100, 98),
               0.0));
    CHECK(near(panostitchkit::djiNovelLinearMasterWeight(99, 99, 100, 99),
               1.0));
    CHECK(near(panostitchkit::djiNovelLinearShrinkMasterWeight(
                   99, 0, 100, 35),
               0.0));
    CHECK(near(panostitchkit::djiNovelLinearShrinkMasterWeight(
                   99, 0, 100, 50),
               0.5));
    CHECK(near(panostitchkit::djiNovelLinearShrinkMasterWeight(
                   99, 0, 100, 65),
               1.0));
    CHECK(near(panostitchkit::djiNovelLinearShrinkMasterWeight(
                   99, 99, 100, 98),
               0.0));
    CHECK(near(panostitchkit::djiNovelLinearShrinkMasterWeight(
                   99, 99, 100, 99),
               1.0));
    CHECK(near(panostitchkit::djiSeamLinearMasterWeight(
                   100, 0, 50, 120, 0),
               0.0));
    CHECK(near(panostitchkit::djiSeamLinearMasterWeight(
                   100, 0, 50, 120, 50),
               0.5));
    CHECK(near(panostitchkit::djiSeamLinearMasterWeight(
                   100, 0, 50, 120, 100),
               1.0));
    CHECK(near(panostitchkit::djiSeamLinearMasterWeight(
                   99, 99, 99, 100, 99),
               0.0));

    panostitchkit::PanoramaCalibration calibration;
    calibration.master = makeWideLens();
    calibration.slave = makeWideLens();
    panostitchkit::RemapOptions options;
    options.output_width = 4;
    options.output_height = 4;
    auto remap = panostitchkit::buildPanoramaRemap(
        calibration, 100, 100, 100, 100, options);
    CHECK(remap.ok());
    if (remap) {
        CHECK(remap.value().points.size() == 16);
        CHECK(remap.value().imageL_last_valid_row.size() == 4);
        CHECK(remap.value().imageR_first_valid_row.size() == 4);
        for (std::size_t x = 0; x < 4; ++x) {
            CHECK(remap.value().points[x].valid == 2);
            CHECK(remap.value().points[12 + x].valid == 1);
            CHECK(remap.value().points[4 + x].valid == 3);
            CHECK(remap.value().points[8 + x].valid == 3);
            CHECK(remap.value().points[4 + x].master_weight <
                  remap.value().points[8 + x].master_weight);
            CHECK(remap.value().imageL_last_valid_row[x] == 2);
            CHECK(remap.value().imageR_first_valid_row[x] == 1);
        }
    }

    auto master_result = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::rgb8);
    auto slave_result = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::rgb8);
    CHECK(master_result.ok());
    CHECK(slave_result.ok());
    if (!master_result || !slave_result) {
        return;
    }
    auto master = std::move(master_result).value();
    auto slave = std::move(slave_result).value();
    for (std::size_t index = 0; index < 4; ++index) {
        master.pixels[index * 3] = 200;
        master.pixels[index * 3 + 1] = 0;
        master.pixels[index * 3 + 2] = 0;
        slave.pixels[index * 3] = 0;
        slave.pixels[index * 3 + 1] = 0;
        slave.pixels[index * 3 + 2] = 100;
    }

    panostitchkit::PanoramaRemap manual;
    manual.output_width = 1;
    manual.output_height = 3;
    manual.master_width = manual.master_height = 2;
    manual.slave_width = manual.slave_height = 2;
    manual.points.resize(3);
    manual.points[0].valid = 2;
    manual.points[0].slave_x = manual.points[0].slave_y = 0.5F;
    manual.points[1].valid = 3;
    manual.points[1].master_x = manual.points[1].master_y = 0.5F;
    manual.points[1].slave_x = manual.points[1].slave_y = 0.5F;
    manual.points[1].master_weight = 0.5F;
    manual.points[2].valid = 1;
    manual.points[2].master_x = manual.points[2].master_y = 0.5F;
    auto blended = panostitchkit::applyPanoramaRemap(
        master.view(), slave.view(), manual);
    CHECK(blended.ok());
    if (blended) {
        const auto& pixels = blended.value().pixels;
        CHECK(pixels[0] == 0 && pixels[1] == 0 && pixels[2] == 100);
        CHECK(pixels[3] == 100 && pixels[4] == 0 && pixels[5] == 50);
        CHECK(pixels[6] == 200 && pixels[7] == 0 && pixels[8] == 0);
    }

    manual.imageL_last_valid_row = {2};
    manual.imageR_first_valid_row = {0};
    panostitchkit::BlendOptions equal_blend;
    equal_blend.mode = panostitchkit::BlendMode::equal_weights;
    auto equal = panostitchkit::applyPanoramaRemap(
        master.view(), slave.view(), manual, equal_blend);
    CHECK(equal.ok());
    if (equal) {
        CHECK(equal.value().pixels[3] == 100);
        CHECK(equal.value().pixels[5] == 50);
    }

    panostitchkit::BlendOptions seam_blend;
    seam_blend.mode = panostitchkit::BlendMode::seam_linear;
    seam_blend.seam_y = {1};
    auto seam = panostitchkit::applyPanoramaRemap(
        master.view(), slave.view(), manual, seam_blend);
    CHECK(seam.ok());
}

void testRgba16RemapAndBlend() {
    auto allocated = panostitchkit::Rgba16Image::allocate(2U, 2U);
    CHECK(allocated.ok());
    if (allocated) {
        CHECK(allocated.value().row_stride == 16U);
        CHECK(allocated.value().pixels.size() == 16U);
        CHECK(allocated.value().view().validate().ok());
    }

    std::vector<std::uint16_t> padded(20U, 0U);
    const panostitchkit::ConstRgba16ImageView padded_view{
        padded.data(), 2U, 2U, 20U};
    CHECK(padded_view.validate().ok());
    panostitchkit::ConstRgba16ImageView misaligned = padded_view;
    misaligned.row_stride = 19U;
    const panostitchkit::Status misaligned_status = misaligned.validate();
    CHECK(!misaligned_status.ok());
    CHECK(misaligned_status.code ==
          panostitchkit::ErrorCode::invalid_argument);
    std::array<std::uint8_t, 17U> unaligned_storage{};
    const std::uint8_t* unaligned_bytes = unaligned_storage.data();
    if (reinterpret_cast<std::uintptr_t>(unaligned_bytes) % 2U == 0U) {
        ++unaligned_bytes;
    }
    const panostitchkit::ConstRgba16ImageView unaligned_data{
        reinterpret_cast<const std::uint16_t*>(unaligned_bytes),
        1U,
        1U,
        8U};
    const panostitchkit::Status unaligned_data_status =
        unaligned_data.validate();
    CHECK(!unaligned_data_status.ok());
    CHECK(unaligned_data_status.code ==
          panostitchkit::ErrorCode::invalid_argument);
    const panostitchkit::ConstRgba16ImageView overflow{
        padded.data(),
        std::numeric_limits<std::size_t>::max() / 8U + 1U,
        1U,
        std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    // 两行之间保留一个 uint16 padding，确保采样按字节 row_stride 寻址。
    const auto set_padded_pixel = [&](std::size_t x,
                                      std::size_t y,
                                      std::uint16_t red,
                                      std::uint16_t green,
                                      std::uint16_t blue) {
        const std::size_t offset = y * 10U + x * 4U;
        padded[offset] = red;
        padded[offset + 1U] = green;
        padded[offset + 2U] = blue;
        padded[offset + 3U] = 65535U;
    };
    set_padded_pixel(0U, 0U, 1000U, 65530U, 257U);
    set_padded_pixel(1U, 0U, 1001U, 65531U, 258U);
    set_padded_pixel(0U, 1U, 1022U, 65532U, 259U);
    set_padded_pixel(1U, 1U, 1023U, 65533U, 260U);
    CHECK((padded[0U] >> 2U) == (padded[4U] >> 2U));
    CHECK((padded[0U] & 0x3U) != (padded[4U] & 0x3U));

    auto slave_allocated = panostitchkit::Rgba16Image::allocate(2U, 2U);
    CHECK(slave_allocated.ok());
    if (!slave_allocated) return;
    panostitchkit::Rgba16Image slave =
        std::move(slave_allocated).value();
    for (std::size_t index = 0; index < 4U; ++index) {
        slave.pixels[index * 4U] = 999U;
        slave.pixels[index * 4U + 1U] = 500U;
        slave.pixels[index * 4U + 2U] = 300U;
        slave.pixels[index * 4U + 3U] = 65535U;
    }

    panostitchkit::PanoramaRemap remap;
    remap.output_width = 3U;
    remap.output_height = 1U;
    remap.master_width = remap.master_height = 2U;
    remap.slave_width = remap.slave_height = 2U;
    remap.points.resize(3U);
    remap.points[0].valid = 1U;
    remap.points[0].master_x = 0.0F;
    remap.points[0].master_y = 0.0F;
    remap.points[1].valid = 1U;
    remap.points[1].master_x = 1.0F;
    remap.points[1].master_y = 0.0F;
    remap.points[2].valid = 1U;
    remap.points[2].master_x = 0.5F;
    remap.points[2].master_y = 0.5F;

    auto panorama = panostitchkit::applyPanoramaRemapRgba16(
        padded_view, slave.view(), remap);
    CHECK(panorama.ok());
    if (panorama) {
        const auto& pixels = panorama.value().pixels;
        // 1000 与 1001 只差一个 10-bit LSB；两者都应原样保留，证明没有
        // 经过 8 位量化。中心双线性采样只在最终写回时舍入一次。
        CHECK(pixels[0U] == 1000U);
        CHECK(pixels[4U] == 1001U);
        CHECK(pixels[8U] == 1012U);
        CHECK(pixels[9U] == 65532U);
        CHECK(pixels[10U] == 259U);
        CHECK(pixels[3U] == 65535U && pixels[7U] == 65535U &&
              pixels[11U] == 65535U);
    }

    auto warped = panostitchkit::renderPanoramaRemapViewsRgba16(
        padded_view, slave.view(), remap);
    CHECK(warped.ok());
    if (warped) {
        CHECK(warped.value().lower.pixels[0U] == 1000U);
        CHECK(warped.value().lower.pixels[4U] == 1001U);
        CHECK(warped.value().lower.pixels[8U] == 1012U);
        CHECK(warped.value().upper.pixels[0U] == 0U);
    }

    // MNN/普通 PIS 仍可在 8 位 proxy 上估计 flow，但 proxy 只提供几何；
    // 原始 RGBA16 像素由独立 warp 采样，不能使用 8 位 warp 结果再升位。
    panostitchkit::DjiPisFlowAiResult proxy_flow;
    proxy_flow.alignment_grid.width = 2U;
    proxy_flow.alignment_grid.height = 2U;
    proxy_flow.alignment_grid.row_stride = 4U;
    proxy_flow.alignment_grid.values.assign(8U, 0.0F);
    proxy_flow.computation_width = 2U;
    proxy_flow.computation_height = 2U;
    proxy_flow.flow_scale_w = 1.0F;
    proxy_flow.flow_scale_h = 1.0F;
    proxy_flow.flow_thresholds.assign(2U, 0.0F);
    auto traditional_proxy_warp =
        panostitchkit::warpDjiFlowAlignedPairRgba16(
            padded_view,
            slave.view(),
            proxy_flow.alignment_grid.view());
    CHECK(traditional_proxy_warp.ok());
    if (traditional_proxy_warp) {
        CHECK(traditional_proxy_warp.value().upper.pixels[0U] == 1000U);
        CHECK(traditional_proxy_warp.value().upper.pixels[4U] == 1001U);
    }
    auto proxy_warp = panostitchkit::warpDjiPisFlowAiAlignedPairRgba16(
        padded_view, slave.view(), proxy_flow);
    CHECK(proxy_warp.ok());
    if (proxy_warp) {
        CHECK(proxy_warp.value().upper.pixels[0U] == 1000U);
        CHECK(proxy_warp.value().upper.pixels[4U] == 1001U);
        CHECK((proxy_warp.value().upper.pixels[0U] >> 2U) ==
              (proxy_warp.value().upper.pixels[4U] >> 2U));
        CHECK((proxy_warp.value().upper.pixels[0U] & 0x3U) !=
              (proxy_warp.value().upper.pixels[4U] & 0x3U));

        auto proxy_boundaries =
            panostitchkit::updateDjiWarpedMaskBoundariesRgba16(
                proxy_warp.value().upper.view(),
                proxy_warp.value().lower.view());
        CHECK(proxy_boundaries.ok());
        if (proxy_boundaries) {
            panostitchkit::BlendOptions proxy_blend;
            proxy_blend.mode = panostitchkit::BlendMode::novel_linear;
            auto proxy_panorama =
                panostitchkit::blendDjiWarpedPanoramaRgba16(
                    proxy_warp.value().upper.view(),
                    proxy_warp.value().lower.view(),
                    proxy_boundaries.value(),
                    proxy_blend);
            CHECK(proxy_panorama.ok());
            if (proxy_panorama) {
                CHECK(proxy_panorama.value().pixels[0U] == 1000U);
                CHECK(proxy_panorama.value().pixels[4U] == 1001U);
            }
        }
    }

    panostitchkit::PanoramaRemap equal_remap = remap;
    equal_remap.output_width = 1U;
    equal_remap.points.resize(1U);
    equal_remap.points[0].valid = 3U;
    equal_remap.points[0].master_x = 1.0F;
    equal_remap.points[0].master_y = 0.0F;
    equal_remap.points[0].slave_x = 0.0F;
    equal_remap.points[0].slave_y = 0.0F;
    panostitchkit::BlendOptions equal_options;
    equal_options.mode = panostitchkit::BlendMode::equal_weights;
    auto equal = panostitchkit::applyPanoramaRemapRgba16(
        padded_view, slave.view(), equal_remap, equal_options);
    CHECK(equal.ok());
    if (equal) {
        // (1001 + 999) / 2 恰为 1000，仍位于真实 10 位码值域。
        CHECK(equal.value().pixels[0U] == 1000U);
    }

    auto left_allocated = panostitchkit::Rgba16Image::allocate(1U, 1U);
    auto right_allocated = panostitchkit::Rgba16Image::allocate(1U, 1U);
    CHECK(left_allocated.ok() && right_allocated.ok());
    if (!left_allocated || !right_allocated) return;
    panostitchkit::Rgba16Image left = std::move(left_allocated).value();
    panostitchkit::Rgba16Image right = std::move(right_allocated).value();
    left.pixels = {1000U, 2001U, 3002U, 65535U};
    right.pixels = {1001U, 2002U, 3003U, 65535U};
    panostitchkit::DjiWarpedMaskBoundaries no_boundaries;
    auto blended_equal = panostitchkit::blendDjiWarpedPanoramaRgba16(
        left.view(), right.view(), no_boundaries, equal_options);
    CHECK(blended_equal.ok());
    if (blended_equal) {
        CHECK(blended_equal.value().pixels[0U] == 1001U);
        CHECK(blended_equal.value().pixels[1U] == 2002U);
        CHECK(blended_equal.value().pixels[2U] == 3003U);
        CHECK(blended_equal.value().pixels[3U] == 65535U);
    }

    panostitchkit::BlendOptions masked_options;
    masked_options.mode =
        panostitchkit::BlendMode::equal_weights_with_mask;
    right.pixels[3U] = 0U;
    auto masked = panostitchkit::blendDjiWarpedPanoramaRgba16(
        left.view(), right.view(), no_boundaries, masked_options);
    CHECK(masked.ok());
    if (masked) {
        CHECK(masked.value().pixels[0U] == 500U);
        CHECK(masked.value().pixels[3U] == 0U);
    }

    panostitchkit::BlendOptions unsupported_options;
    unsupported_options.mode = panostitchkit::BlendMode::multiband_low_high;
    auto unsupported = panostitchkit::applyPanoramaRemapRgba16(
        padded_view, slave.view(), remap, unsupported_options);
    CHECK(!unsupported.ok());
    if (!unsupported) {
        CHECK(unsupported.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }
}

void testStudioSimpleStitchModes() {
    CHECK(static_cast<int>(panostitchkit::BlendMode::multiband_low_high) == 5);
    CHECK(static_cast<int>(panostitchkit::BlendMode::multiband_ai_color) == 7);
    CHECK(static_cast<int>(
              panostitchkit::BlendMode::equal_weights_with_mask) == 8);
    CHECK(static_cast<int>(
              panostitchkit::BlendMode::novel_linear_shrink) == 9);

    panostitchkit::DjiStudioSeamGeometryOptions geometry_options;
    geometry_options.half_size = 3840.0;
    auto normal_geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(normal_geometry.ok());
    if (normal_geometry) {
        CHECK(normal_geometry.value().width == 7680);
        CHECK(normal_geometry.value().extracted_height == 292);
        CHECK(normal_geometry.value().core_height == 292);
        CHECK(!normal_geometry.value().uses_ai_wide_height);
    }
    geometry_options.stitch_type = 3;
    auto ai_geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(ai_geometry.ok());
    if (ai_geometry) {
        CHECK(ai_geometry.value().width == 7680);
        CHECK(ai_geometry.value().extracted_height == 768);
        CHECK(ai_geometry.value().core_height == 768);
        CHECK(ai_geometry.value().uses_ai_wide_height);
    }
    // 4K 试跑工具的产品几何必须保持为 3840x384；中央 overlap 为 0.5，
    // 因而在 1920 行全景中的近似回填起点固定为 (1920-384)/2=768。
    geometry_options.half_size = 1920.0;
    auto ai_4k_geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(ai_4k_geometry.ok());
    if (ai_4k_geometry) {
        CHECK(ai_4k_geometry.value().width == 3840);
        CHECK(ai_4k_geometry.value().extracted_height == 384);
        CHECK(ai_4k_geometry.value().core_height == 384);
        CHECK(ai_4k_geometry.value().uses_ai_wide_height);
    }
    geometry_options.half_size = 3840.0;
    geometry_options.stitch_type = 5;
    auto raw_geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(raw_geometry.ok());
    if (raw_geometry) {
        CHECK(raw_geometry.value().extracted_height == 768);
        CHECK(raw_geometry.value().core_height == 768);
        CHECK(raw_geometry.value().uses_ai_wide_height);
    }
    geometry_options.stitch_type = 99;
    auto unknown_geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(unknown_geometry.ok());
    if (unknown_geometry) {
        CHECK(unknown_geometry.value().extracted_height == 292);
        CHECK(!unknown_geometry.value().uses_ai_wide_height);
    }
    geometry_options.stitch_type = 3;
    geometry_options.ai_crop_ratio_bottom = 2.0F;
    auto asymmetric_geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(asymmetric_geometry.ok());
    if (asymmetric_geometry) {
        CHECK(asymmetric_geometry.value().extracted_height == 1152);
        CHECK(asymmetric_geometry.value().core_height == 768);
    }
    geometry_options = {};
    geometry_options.half_size = 10.0;
    geometry_options.high_precision = true;
    geometry_options.high_precision_ratio = 0.3F;
    auto half_even_boundary =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    CHECK(half_even_boundary.ok());
    if (half_even_boundary) {
        // 3/2 恰落在 frinta 半整数点，产品会远离零到 2，再乘回 2。
        CHECK(half_even_boundary.value().extracted_height == 4);
    }
    geometry_options.half_size = 0.0;
    CHECK(!panostitchkit::calculateDjiStudioSeamGeometry(
               geometry_options)
               .ok());

    // 这些像素结果来自 DJI Studio 1.1.45 metallib 的
    // EqualWeightsWithMaskViewBlendShader 实机数值探针。
    auto left_result = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::rgba8);
    auto right_result = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::rgba8);
    CHECK(left_result.ok());
    CHECK(right_result.ok());
    if (!left_result || !right_result) {
        return;
    }
    auto left = std::move(left_result).value();
    auto right = std::move(right_result).value();
    panostitchkit::BlendOptions masked_blend;
    masked_blend.mode =
        panostitchkit::BlendMode::equal_weights_with_mask;
    panostitchkit::DjiWarpedMaskBoundaries no_boundaries;

    const auto check_masked_pixel = [&](const std::array<std::uint8_t, 4>& l,
                                        const std::array<std::uint8_t, 4>& r,
                                        const std::array<std::uint8_t, 4>& expected) {
        std::copy(l.begin(), l.end(), left.pixels.begin());
        std::copy(r.begin(), r.end(), right.pixels.begin());
        auto blended = panostitchkit::blendDjiWarpedPanorama(
            left.view(), right.view(), no_boundaries, masked_blend);
        CHECK(blended.ok());
        if (blended) {
            CHECK(std::equal(expected.begin(), expected.end(),
                             blended.value().pixels.begin()));
        }
    };
    check_masked_pixel({200, 10, 20, 255}, {20, 100, 200, 255},
                       {110, 55, 110, 255});
    check_masked_pixel({200, 10, 20, 255}, {20, 100, 200, 0},
                       {100, 5, 10, 0});
    check_masked_pixel({200, 10, 20, 0}, {20, 100, 200, 255},
                       {10, 50, 100, 0});
    check_masked_pixel({200, 10, 20, 64}, {20, 100, 200, 192},
                       {33, 39, 78, 48});
    // rgba8Unorm 的精确半值向上取整；该探针区分 lround 与 ties-to-even。
    check_masked_pixel({1, 0, 0, 255}, {0, 0, 0, 0},
                       {1, 0, 0, 0});

    auto rgb = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::rgb8);
    CHECK(rgb.ok());
    if (rgb) {
        CHECK(!panostitchkit::blendDjiWarpedPanorama(
                   rgb.value().view(), rgb.value().view(), no_boundaries,
                   masked_blend)
                   .ok());
    }

    constexpr std::size_t source_size = 100;
    auto master_result = panostitchkit::Image::allocate(
        source_size, source_size, panostitchkit::PixelFormat::rgba8);
    auto slave_result = panostitchkit::Image::allocate(
        source_size, source_size, panostitchkit::PixelFormat::rgba8);
    CHECK(master_result.ok());
    CHECK(slave_result.ok());
    if (!master_result || !slave_result) {
        return;
    }
    auto master = std::move(master_result).value();
    auto slave = std::move(slave_result).value();
    for (std::size_t index = 0; index < source_size * source_size; ++index) {
        master.pixels[index * 4] = 100;
        master.pixels[index * 4 + 1] = 110;
        master.pixels[index * 4 + 2] = 120;
        master.pixels[index * 4 + 3] = 255;
        slave.pixels[index * 4] = 80;
        slave.pixels[index * 4 + 1] = 100;
        slave.pixels[index * 4 + 2] = 120;
        slave.pixels[index * 4 + 3] = 0;
    }

    panostitchkit::DjiWarpedMaskBoundaries shrink_boundaries;
    shrink_boundaries.imageL_last_valid_row = {99};
    shrink_boundaries.imageR_first_valid_row = {0};
    panostitchkit::BlendOptions shrink_blend;
    shrink_blend.mode = panostitchkit::BlendMode::novel_linear_shrink;
    panostitchkit::ConstImageView shrink_upper = slave.view();
    panostitchkit::ConstImageView shrink_lower = master.view();
    shrink_upper.width = 1;
    shrink_lower.width = 1;
    auto shrink_result = panostitchkit::blendDjiWarpedPanorama(
        shrink_upper, shrink_lower, shrink_boundaries, shrink_blend);
    CHECK(shrink_result.ok());
    if (shrink_result) {
        CHECK(shrink_result.value().pixels[35 * 4] == 80);
        CHECK(shrink_result.value().pixels[50 * 4] == 90);
        CHECK(shrink_result.value().pixels[65 * 4] == 100);
        CHECK(shrink_result.value().pixels[50 * 4 + 3] == 255);
    }

    panostitchkit::PanoramaCalibration calibration;
    calibration.master = makeWideLens();
    calibration.slave = makeWideLens();
    panostitchkit::RemapOptions small_options;
    small_options.output_width = 4;
    small_options.output_height = 4;

    // simple 路径必须扫描渲染纹理的真实 alpha；静态几何上界为 2，
    // 但 slave 全透明时渲染后的 imageL 上界应变为 0。
    auto transparent = panostitchkit::stitchDualFisheyeSimpleDji(
        master.view(), slave.view(), calibration, small_options);
    CHECK(transparent.ok());
    if (transparent) {
        CHECK(std::all_of(
            transparent.value().boundaries.imageL_last_valid_row.begin(),
            transparent.value().boundaries.imageL_last_valid_row.end(),
            [](std::int32_t row) { return row == 0; }));
    }

    for (std::size_t index = 0; index < source_size * source_size; ++index) {
        slave.pixels[index * 4 + 3] = 200;
    }
    auto half_threshold = panostitchkit::stitchDualFisheyeSimpleDji(
        master.view(), slave.view(), calibration, small_options);
    CHECK(half_threshold.ok());
    if (half_threshold) {
        CHECK(std::all_of(
            half_threshold.value().boundaries.imageL_last_valid_row.begin(),
            half_threshold.value().boundaries.imageL_last_valid_row.end(),
            [](std::int32_t row) { return row == 2; }));
    }

    // 只要实际应用补偿，Studio 就用 0.99 重扫边界；单位增益仍保留 alpha=200，
    // 因而同一渲染结果必须在首行判无效。
    panostitchkit::DjiExposureGainField identity_gains;
    identity_gains.upper.resize(small_options.output_width);
    identity_gains.lower.resize(small_options.output_width);
    panostitchkit::DjiSimpleStitchOptions compensated_options;
    compensated_options.exposure_gains = &identity_gains;
    auto strict_threshold = panostitchkit::stitchDualFisheyeSimpleDji(
        master.view(), slave.view(), calibration, small_options, {},
        compensated_options);
    CHECK(strict_threshold.ok());
    if (strict_threshold) {
        CHECK(strict_threshold.value().compensated);
        CHECK(std::all_of(
            strict_threshold.value().boundaries.imageL_last_valid_row.begin(),
            strict_threshold.value().boundaries.imageL_last_valid_row.end(),
            [](std::int32_t row) { return row == 0; }));
    }

    CHECK(panostitchkit::resolveDjiStudioStitchType(-1) ==
          panostitchkit::DjiStudioStitchType::simple);
    CHECK(panostitchkit::resolveDjiStudioStitchType(0) ==
          panostitchkit::DjiStudioStitchType::dynamic_flow);
    CHECK(panostitchkit::resolveDjiStudioStitchType(1) ==
          panostitchkit::DjiStudioStitchType::simple);
    CHECK(panostitchkit::resolveDjiStudioStitchType(2) ==
          panostitchkit::DjiStudioStitchType::equal_weights);
    CHECK(panostitchkit::resolveDjiStudioStitchType(3) ==
          panostitchkit::DjiStudioStitchType::ai_flow);
    CHECK(panostitchkit::resolveDjiStudioStitchType(4) ==
          panostitchkit::DjiStudioStitchType::equal_weights_with_mask);
    CHECK(panostitchkit::resolveDjiStudioStitchType(5) ==
          panostitchkit::DjiStudioStitchType::simple);
    CHECK(panostitchkit::resolveDjiStudioStitchType(99) ==
          panostitchkit::DjiStudioStitchType::simple);
    CHECK(panostitchkit::resolveDjiStudioWholeImageStitchType(-1) ==
          panostitchkit::DjiStudioStitchType::dynamic_flow);
    CHECK(panostitchkit::resolveDjiStudioWholeImageStitchType(5) ==
          panostitchkit::DjiStudioStitchType::raw);
    CHECK(panostitchkit::resolveDjiStudioWholeImageStitchType(99) ==
          panostitchkit::DjiStudioStitchType::dynamic_flow);
    CHECK(panostitchkit::resolveDjiStudioDeviceType("10.1.0") ==
          panostitchkit::DjiStudioDeviceType::type_2);
    CHECK(panostitchkit::resolveDjiStudioDeviceType("10.2.0") ==
          panostitchkit::DjiStudioDeviceType::type_4);
    CHECK(panostitchkit::resolveDjiStudioDeviceType("53.0.0") ==
          panostitchkit::DjiStudioDeviceType::type_3);
    CHECK(panostitchkit::resolveDjiStudioDeviceType("unknown") ==
          panostitchkit::DjiStudioDeviceType::type_2);

    // 并行路由有独立总开关，不能因 mask 缺省为 0xff 就默认启用。
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        0, "10.1.0", false, false, 0xffU));
    CHECK(panostitchkit::isDjiStudioParallelStitchingEnabled(
        0, "10.1.0", false, true, 0x01U));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        0, "10.1.0", false, true, 0x02U));
    CHECK(panostitchkit::isDjiStudioParallelStitchingEnabled(
        3, "10.2.0", false, true, 0x02U));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        3, "10.2.0", false, true, 0x01U));
    CHECK(panostitchkit::isDjiStudioParallelStitchingEnabled(
        0, "00.1.0", false, true, 0x01U));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        99, "00.1.0", false, true, 0x01U));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        1, "10.1.0", false, true, 0xffU));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        0, "10.1.0", true, true, 0xffU));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        0, "53.0.0", false, true, 0xffU));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        3, "53.0.0", false, true, 0xffU));
    CHECK(!panostitchkit::isDjiStudioParallelStitchingEnabled(
        3, "unknown", false, true, 0xffU));
    panostitchkit::DjiStudioStitchOptions packaged_defaults;
    CHECK(packaged_defaults.enable_parallel_stitching);
    CHECK(packaged_defaults.parallel_stitching_mask == 0xffU);

    // 打开线上 AB 总开关后，10.x dynamic/AI 必须进入独立 Sep 后端；缺少
    // 对应 Host 时应明确失败，绝不能继续执行 non-Sep 实现。
    panostitchkit::DjiStudioStitchOptions parallel_dynamic_options;
    parallel_dynamic_options.stitch_type = 0;
    parallel_dynamic_options.product_version = "10.1.0";
    parallel_dynamic_options.enable_parallel_stitching = true;
    parallel_dynamic_options.parallel_stitching_mask = 0x01U;
    auto parallel_dynamic =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), parallel_dynamic_options);
    CHECK(!parallel_dynamic.ok());
    if (!parallel_dynamic) {
        CHECK(parallel_dynamic.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    panostitchkit::DjiStudioStitchOptions parallel_001_options =
        parallel_dynamic_options;
    parallel_001_options.product_version = "00.1.0";
    auto parallel_001 =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), parallel_001_options);
    CHECK(!parallel_001.ok());
    if (!parallel_001) {
        CHECK(parallel_001.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    panostitchkit::DjiStudioStitchOptions parallel_ai_options =
        parallel_dynamic_options;
    parallel_ai_options.stitch_type = 3;
    parallel_ai_options.product_version = "10.2.0";
    parallel_ai_options.parallel_stitching_mask = 0x02U;
    auto parallel_ai =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), parallel_ai_options);
    CHECK(!parallel_ai.ok());
    if (!parallel_ai) {
        CHECK(parallel_ai.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    // seam 级 dispatcher 是产品算法的严格边界：等权 selector 不接收
    // compensate/SG，因此即使上层标志为真也必须直接成功。
    panostitchkit::DjiStudioStitchOptions seam_equal_options;
    seam_equal_options.stitch_type = 2;
    seam_equal_options.compensate = true;
    seam_equal_options.enable_sun_glare = true;
    auto seam_equal =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), seam_equal_options);
    CHECK(seam_equal.ok());
    if (seam_equal) {
        CHECK(seam_equal.value().resolved_type ==
              panostitchkit::DjiStudioStitchType::equal_weights);
        CHECK(!seam_equal.value().used_high_precision);
        CHECK(seam_equal.value().seam.width == source_size);
        CHECK(seam_equal.value().seam.height == source_size);
    }

    // equal selector 不进入 calcSunGlare。1×1000 若误跑 simple 的固定 60 行
    // low 会得到零宽并失败，因此这个极端几何能锁定真实旁路。
    auto tall_equal_image = panostitchkit::Image::allocate(
        1, 1000, panostitchkit::PixelFormat::rgba8);
    CHECK(tall_equal_image.ok());
    if (tall_equal_image) {
        std::fill(tall_equal_image.value().pixels.begin(),
                  tall_equal_image.value().pixels.end(), 255);
        auto tall_equal =
            panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
                tall_equal_image.value().view(),
                tall_equal_image.value().view(),
                seam_equal_options);
        CHECK(tall_equal.ok());
        if (tall_equal) {
            CHECK(tall_equal.value().seam.width == 1);
            CHECK(tall_equal.value().seam.height == 1000);
        }
    }

    panostitchkit::DjiStudioStitchOptions seam_sg_options;
    seam_sg_options.stitch_type = 1;
    seam_sg_options.enable_sun_glare = true;
    auto seam_sg =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), seam_sg_options);
    CHECK(seam_sg.ok());
    if (seam_sg) {
        // 产品在 enable=true 但 gamma=nil 时只刷新 low，不执行 SG render。
        CHECK(!seam_sg.value().sun_glare_gamma.has_value());
        CHECK(seam_sg.value().seam.width == source_size);
        CHECK(seam_sg.value().seam.height == source_size);
    }

    panostitchkit::DjiStudioStitchOptions dynamic_low_color_options;
    dynamic_low_color_options.stitch_type = 0;
    dynamic_low_color_options.low_level_color_adjust = true;
    auto dynamic_low_color =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), dynamic_low_color_options);
    // 未补偿时该属性不会进入 compensateWarpedSeams；默认 53.0.0/type 3
    // 必须像产品一样忽略并成功。补偿开启后 type 2/3 会改变 apply 阶段，
    // 已由 traditional Host 合同另行覆盖。
    CHECK(dynamic_low_color.ok());
    if (dynamic_low_color) {
        CHECK(!dynamic_low_color.value().used_nn_color_adjustment);
    }

    panostitchkit::DjiStudioStitchOptions dynamic_nn_color_options;
    dynamic_nn_color_options.stitch_type = 0;
    dynamic_nn_color_options.product_version = "10.2.0";
    dynamic_nn_color_options.enable_parallel_stitching = false;
    dynamic_nn_color_options.compensate = true;
    dynamic_nn_color_options.low_level_color_adjust = true;
    auto dynamic_nn_color =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), dynamic_nn_color_options);
    // strict seam dispatcher 只有完整产品 Host 才能声明 NNColor selector；
    // portable NNColor 仍由底层直接 API 的独立模型/融合测试覆盖。
    CHECK(!dynamic_nn_color.ok());
    if (!dynamic_nn_color) {
        CHECK(dynamic_nn_color.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    // NNColor 分支虽然跳过普通 Compensator/useLSC，但缺 Host 时同样不能
    // 静默落入 portable 实现。
    dynamic_nn_color_options.use_lsc = true;
    auto dynamic_nn_color_lsc =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), dynamic_nn_color_options);
    CHECK(!dynamic_nn_color_lsc.ok());
    if (!dynamic_nn_color_lsc) {
        CHECK(dynamic_nn_color_lsc.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    dynamic_nn_color_options.exposure_gains = &identity_gains;
    auto dynamic_nn_color_gains =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), dynamic_nn_color_options);
    CHECK(!dynamic_nn_color_gains.ok());
    if (!dynamic_nn_color_gains) {
        CHECK(dynamic_nn_color_gains.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    panostitchkit::DjiStudioStitchOptions seam_hp_options;
    seam_hp_options.stitch_type = 99;
    seam_hp_options.high_precision = true;
    seam_hp_options.enable_sun_glare = true;
    auto seam_hp =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), seam_hp_options);
    CHECK(!seam_hp.ok());
    if (!seam_hp) {
        CHECK(seam_hp.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    seam_hp_options.stitch_type = 5;
    auto seam_hp_raw_type =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), seam_hp_options);
    CHECK(!seam_hp_raw_type.ok());
    if (!seam_hp_raw_type) {
        CHECK(seam_hp_raw_type.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    // 正式整图路径的未知类型回退到 dynamic：RGB 输入会因 dynamic 只接受
    // 四通道 seam 而返回 unsupported。该规则与同步两 seam selector 不同。
    if (rgb) {
        panostitchkit::DjiStudioStitchOptions fallback_options;
        fallback_options.stitch_type = 99;
        fallback_options.allow_approximate_pano_passes = true;
        auto fallback =
            panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
                rgb.value().view(), rgb.value().view(), calibration,
                small_options, {}, fallback_options);
        CHECK(!fallback.ok());
        if (!fallback) {
            CHECK(fallback.status().code ==
                  panostitchkit::ErrorCode::unsupported);
        }
    }

    // 同步两 seam selector 会把直接传入的 type 5 当作 simple；正式整图路径
    // 则把 5 解释为四 seam RawStitcher，当前双鱼眼便捷入口必须明确拒绝。
    panostitchkit::DjiStudioStitchOptions raw_type_options;
    raw_type_options.stitch_type = 5;
    auto raw_two_seams =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            master.view(), slave.view(), raw_type_options);
    CHECK(raw_two_seams.ok());
    if (raw_two_seams) {
        CHECK(raw_two_seams.value().resolved_type ==
              panostitchkit::DjiStudioStitchType::simple);
    }
    auto raw_two_fisheyes =
        panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
            master.view(), slave.view(), calibration, small_options, {},
            raw_type_options);
    CHECK(!raw_two_fisheyes.ok());
    if (!raw_two_fisheyes) {
        CHECK(raw_two_fisheyes.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    // 缺少产品 PanoRect/PanoSphere 时，Studio 整图 dispatcher 默认必须
    // fail-closed；便携中央裁剪只能由调用方显式 opt-in。
    panostitchkit::DjiStudioStitchOptions strict_whole_image_options;
    strict_whole_image_options.stitch_type = 1;
    auto strict_whole_image =
        panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
            master.view(), slave.view(), calibration, small_options, {},
            strict_whole_image_options);
    CHECK(!strict_whole_image.ok());
    if (!strict_whole_image) {
        CHECK(strict_whole_image.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    for (const std::int32_t stitch_type : {1, 2, 4}) {
        panostitchkit::DjiStudioStitchOptions dispatch_options;
        dispatch_options.stitch_type = stitch_type;
        dispatch_options.allow_approximate_pano_passes = true;
        auto dispatched =
            panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
                master.view(), slave.view(), calibration, small_options, {},
                dispatch_options);
        CHECK(dispatched.ok());
        if (dispatched) {
            CHECK(dispatched.value().resolved_type ==
                  panostitchkit::resolveDjiStudioWholeImageStitchType(
                      stitch_type));
            CHECK(dispatched.value().panorama.width ==
                  small_options.output_width);
            CHECK(dispatched.value().panorama.height ==
                  small_options.output_height);
        }
    }

    panostitchkit::DjiStudioStitchOptions raw_equal_options;
    raw_equal_options.stitch_type = 2;
    raw_equal_options.allow_approximate_pano_passes = true;
    raw_equal_options.compensate = true;
    raw_equal_options.enable_sun_glare = true;
    auto raw_equal = panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
        master.view(), slave.view(), calibration, small_options, {},
        raw_equal_options);
    CHECK(raw_equal.ok());
    if (raw_equal) {
        CHECK(raw_equal.value().resolved_type ==
              panostitchkit::DjiStudioStitchType::equal_weights);
    }

    panostitchkit::DjiStudioStitchOptions ai_ab_options;
    ai_ab_options.stitch_type = 3;
    ai_ab_options.product_version = "53.0.0";
    auto ai_ab = panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
        master.view(), slave.view(), calibration, small_options, {},
        ai_ab_options);
    CHECK(!ai_ab.ok());
    if (!ai_ab) {
        CHECK(ai_ab.status().code == panostitchkit::ErrorCode::unsupported);
    }

    panostitchkit::DjiStudioStitchOptions unsupported_options;
    unsupported_options.stitch_type = 1;
    unsupported_options.high_precision = true;
    auto high_precision =
        panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
            master.view(), slave.view(), calibration, small_options, {},
            unsupported_options);
    CHECK(!high_precision.ok());
    if (!high_precision) {
        CHECK(high_precision.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }
    unsupported_options.high_precision = false;
    unsupported_options.enable_sun_glare = true;
    unsupported_options.allow_approximate_pano_passes = true;
    auto sun_glare = panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
        master.view(), slave.view(), calibration, small_options, {},
        unsupported_options);
    CHECK(sun_glare.ok());
    if (sun_glare) {
        CHECK(!sun_glare.value().sun_glare_gamma.has_value());
    }

    // 高层 compensate 开关必须真正跑完分析、求解和后处理，并返回实际使用的场。
    for (std::size_t index = 0; index < source_size * source_size; ++index) {
        slave.pixels[index * 4 + 3] = 255;
    }
    panostitchkit::RemapOptions exposure_options;
    exposure_options.output_width = 96;
    exposure_options.output_height = 60;
    panostitchkit::DjiSimpleStitchOptions analyzed_options;
    analyzed_options.compensate = true;
    auto analyzed = panostitchkit::stitchDualFisheyeSimpleDji(
        master.view(), slave.view(), calibration, exposure_options, {},
        analyzed_options);
    CHECK(analyzed.ok());
    if (analyzed) {
        CHECK(analyzed.value().compensated);
        CHECK(analyzed.value().computed_exposure_gains.upper.size() == 96);
        CHECK(analyzed.value().computed_exposure_gains.lower.size() == 96);
        CHECK(std::all_of(
            analyzed.value().computed_exposure_gains.upper.begin(),
            analyzed.value().computed_exposure_gains.upper.end(),
            [](const panostitchkit::DjiExposureGain& gain) {
                return std::isfinite(gain.y_gain) &&
                       std::isfinite(gain.cr_gain) &&
                       std::isfinite(gain.cb_gain);
            }));
    }
}

void testMultiBandBlend() {
    auto weights = panostitchkit::djiMultiBandLowHighWeights(
        65, 35, 100, 42);
    CHECK(near(weights.low_image_r, 0.0));
    CHECK(near(weights.high_image_r, 0.0));
    CHECK(near(weights.high_frequency_scale, 1.42, 1.0e-6));

    weights = panostitchkit::djiMultiBandLowHighWeights(
        65, 35, 100, 50);
    CHECK(near(weights.low_image_r, 0.5));
    CHECK(near(weights.high_image_r, 0.5));
    CHECK(near(weights.high_frequency_scale, 1.5));

    weights = panostitchkit::djiMultiBandLowHighWeights(
        65, 35, 100, 58);
    CHECK(near(weights.low_image_r, 1.0));
    CHECK(near(weights.high_image_r, 1.0));
    weights = panostitchkit::djiMultiBandLowHighWeights(
        65, 35, 100, 99);
    CHECK(near(weights.high_frequency_scale, 1.01, 1.0e-6));

    weights = panostitchkit::djiMultiBandSeamLowHighWeights(
        180, 0, 80, 200, 80);
    CHECK(near(weights.low_image_r, 0.5));
    CHECK(near(weights.high_image_r, 0.5));
    CHECK(near(weights.high_frequency_scale, 1.4));

    auto left_result = panostitchkit::Image::allocate(
        5, 100, panostitchkit::PixelFormat::gray8);
    auto right_result = panostitchkit::Image::allocate(
        5, 100, panostitchkit::PixelFormat::gray8);
    CHECK(left_result.ok());
    CHECK(right_result.ok());
    if (!left_result || !right_result) {
        return;
    }
    auto left = std::move(left_result).value();
    auto right = std::move(right_result).value();
    std::fill(left.pixels.begin(), left.pixels.end(), 20);
    std::fill(right.pixels.begin(), right.pixels.end(), 220);
    const std::vector<std::int32_t> image_l_boundary(5, 65);
    const std::vector<std::int32_t> image_r_boundary(5, 35);
    auto blended = panostitchkit::blendDjiMultiBandLowHigh(
        left.view(), right.view(), image_l_boundary, image_r_boundary);
    CHECK(blended.ok());
    if (blended) {
        CHECK(blended.value().pixels[2] == 20);
        CHECK(blended.value().pixels[50 * 5 + 2] == 120);
        CHECK(blended.value().pixels[99 * 5 + 2] == 220);
    }

    // 即使两路视图相同，shader 仍会在赤道附近把高频锐化到 1.5 倍；该夹具
    // 固定已恢复的 25 个卷积系数。
    std::fill(left.pixels.begin(), left.pixels.end(), 100);
    right.pixels = left.pixels;
    left.pixels[50 * 5 + 2] = 200;
    right.pixels = left.pixels;
    auto sharpened = panostitchkit::blendDjiMultiBandLowHigh(
        left.view(), right.view(), image_l_boundary, image_r_boundary);
    CHECK(sharpened.ok());
    if (sharpened) {
        CHECK(sharpened.value().pixels[50 * 5 + 2] == 242);
        CHECK(sharpened.value().pixels[50 * 5 + 1] == 95);
    }

    panostitchkit::DjiMultiBandOptions seam_options;
    seam_options.seam_y.assign(5, 50);
    auto seam_blended = panostitchkit::blendDjiMultiBandLowHigh(
        left.view(), right.view(), image_l_boundary, image_r_boundary,
        seam_options);
    CHECK(seam_blended.ok());
    seam_options.band_step = 0;
    CHECK(!panostitchkit::blendDjiMultiBandLowHigh(
               left.view(), right.view(), image_l_boundary,
               image_r_boundary, seam_options)
               .ok());

    const std::array<float, 4> gain = {2.0F, 1.5F, 0.5F, 0.25F};
    auto diffused = panostitchkit::djiApplyDiffuseGain(
        gain, 0.0F, 1.0F, 2);
    CHECK(near(diffused[0], 2.0));
    CHECK(near(diffused[1], 1.5));
    CHECK(near(diffused[2], 0.5));
    CHECK(near(diffused[3], 1.0));
    diffused = panostitchkit::djiApplyDiffuseGain(
        gain, 1.0F, 1.0F, 2);
    CHECK(near(diffused[0], 1.0));
    CHECK(near(diffused[1], 1.0));
    CHECK(near(diffused[2], 1.0));
    diffused = panostitchkit::djiApplyDiffuseGain(
        gain, 0.5F, 1.0F, 0);
    CHECK(near(diffused[0], 1.0, 2.0e-6));
    CHECK(near(diffused[1], 0.75, 2.0e-6));
    CHECK(near(diffused[2], 0.25, 2.0e-6));

    auto gain_left_result = panostitchkit::Image::allocate(
        5, 100, panostitchkit::PixelFormat::rgba8);
    auto gain_right_result = panostitchkit::Image::allocate(
        5, 100, panostitchkit::PixelFormat::rgba8);
    CHECK(gain_left_result.ok());
    CHECK(gain_right_result.ok());
    if (!gain_left_result || !gain_right_result) {
        return;
    }
    auto gain_left = std::move(gain_left_result).value();
    auto gain_right = std::move(gain_right_result).value();
    for (std::size_t i = 0; i < 5 * 100; ++i) {
        gain_left.pixels[i * 4] = 40;
        gain_left.pixels[i * 4 + 1] = 50;
        gain_left.pixels[i * 4 + 2] = 60;
        gain_left.pixels[i * 4 + 3] = 255;
        gain_right.pixels[i * 4] = 40;
        gain_right.pixels[i * 4 + 1] = 50;
        gain_right.pixels[i * 4 + 2] = 60;
        gain_right.pixels[i * 4 + 3] = 255;
    }
    panostitchkit::DjiGainTexture unity;
    unity.width = 1;
    unity.height = 100;
    unity.pixels.assign(100, {1.0F, 1.0F, 1.0F, 1.0F});
    panostitchkit::DjiGainTexture zero;
    zero.width = 1;
    zero.height = 100;
    zero.pixels.assign(100, {0.0F, 0.0F, 0.0F, 1.0F});
    panostitchkit::DjiMultiBandGainMaps maps;
    maps.upper = unity;
    maps.lower = unity;
    maps.upper_add = zero;
    maps.lower_add = zero;
    panostitchkit::DjiDiffuseGainParams diffuse;
    diffuse.seam_height = 100;
    // Studio Host 在这里使用完整画布坐标域，并非学习 seam 高度与两侧扩散
    // 宽度之和。
    diffuse.top_rows = 20;
    diffuse.bottom_rows = 30;
    diffuse.combined_height = 500;
    diffuse.chroma_ratio = 1.0F;
    diffuse.gain_mode = 2;
    auto identity_gain = panostitchkit::blendDjiMultiBandWithGain(
        gain_left.view(), gain_right.view(), image_l_boundary,
        image_r_boundary, maps, diffuse);
    auto identity_plain = panostitchkit::blendDjiMultiBandLowHigh(
        gain_left.view(), gain_right.view(), image_l_boundary,
        image_r_boundary);
    CHECK(identity_gain.ok());
    CHECK(identity_plain.ok());
    if (identity_gain && identity_plain) {
        CHECK(identity_gain.value().pixels == identity_plain.value().pixels);
    }

    maps.upper.pixels.assign(100, {2.0F, 2.0F, 2.0F, 1.0F});
    maps.lower = maps.upper;
    auto doubled = panostitchkit::blendDjiMultiBandWithGain(
        gain_left.view(), gain_right.view(), image_l_boundary,
        image_r_boundary, maps, diffuse);
    CHECK(doubled.ok());
    if (doubled) {
        // 第 14 行在两组环绕堆叠中都映射到学习 seam 条带。
        const std::size_t center = (14 * 5 + 2) * 4;
        CHECK(doubled.value().pixels[center] == 80);
        CHECK(doubled.value().pixels[center + 1] == 100);
        CHECK(doubled.value().pixels[center + 2] == 120);
        CHECK(doubled.value().pixels[center + 3] == 255);
    }

    diffuse.gain_mode = 0;
    maps.upper = zero;
    maps.lower = zero;
    auto additive_identity = panostitchkit::blendDjiMultiBandWithGain(
        gain_left.view(), gain_right.view(), image_l_boundary,
        image_r_boundary, maps, diffuse);
    CHECK(additive_identity.ok());
    if (additive_identity && identity_plain) {
        CHECK(additive_identity.value().pixels ==
              identity_plain.value().pixels);
    }

    const auto novel_identity = panostitchkit::blendDjiNovelLinearWithGain(
        gain_left.view(), gain_right.view(), image_l_boundary,
        image_r_boundary, maps, diffuse);
    CHECK(novel_identity.ok());
    if (novel_identity) {
        CHECK(novel_identity.value().pixels == gain_left.pixels);
    }
    const std::vector<std::int32_t> gain_seam(5, 50);
    const auto seam_identity = panostitchkit::blendDjiSeamLinearWithGain(
        gain_left.view(), gain_right.view(), image_l_boundary,
        image_r_boundary, gain_seam, maps, diffuse);
    CHECK(seam_identity.ok());
    if (seam_identity) {
        CHECK(seam_identity.value().pixels == gain_left.pixels);
    }
    CHECK(!panostitchkit::blendDjiSeamLinearWithGain(
               gain_left.view(), gain_right.view(), image_l_boundary,
               image_r_boundary, {}, maps, diffuse)
               .ok());
}

void testNnColorModel() {
    const auto compensation_1920 =
        panostitchkit::djiNnColorCompensationHeight(1920);
    CHECK(compensation_1920.ok());
    if (compensation_1920) CHECK(compensation_1920.value() == 730);
    const auto compensation_3840 =
        panostitchkit::djiNnColorCompensationHeight(3840);
    CHECK(compensation_3840.ok());
    if (compensation_3840) CHECK(compensation_3840.value() == 1460);
    const auto compensation_1080 =
        panostitchkit::djiNnColorCompensationHeight(1080);
    CHECK(compensation_1080.ok());
    if (compensation_1080) CHECK(compensation_1080.value() == 410);
    CHECK(!panostitchkit::djiNnColorCompensationHeight(0).ok());

    const auto seam_options = panostitchkit::makeDjiNnColorBlendOptions(
        1920, panostitchkit::DjiNnColorBlendPath::seam_linear);
    CHECK(seam_options.ok());
    if (seam_options) {
        CHECK(seam_options.value().crop_y == 595);
        CHECK(seam_options.value().crop_height == 730);
        CHECK(seam_options.value().diffuse.seam_height == 29);
        CHECK(seam_options.value().diffuse.top_rows == 24);
        CHECK(seam_options.value().diffuse.bottom_rows == 24);
        CHECK(seam_options.value().diffuse.combined_height == 77);
        CHECK(near(seam_options.value().diffuse.fraction_at_end,
                   595.0 / 2190.0, 1.0e-7));
        CHECK(near(seam_options.value().diffuse.chroma_ratio, 0.5));
        CHECK(seam_options.value().diffuse.gain_mode == 0);
    }
    const auto novel_options = panostitchkit::makeDjiNnColorBlendOptions(
        1920, panostitchkit::DjiNnColorBlendPath::novel_linear);
    CHECK(novel_options.ok());
    if (novel_options) {
        CHECK(novel_options.value().crop_y == 0);
        CHECK(novel_options.value().crop_height == 1920);
        CHECK(novel_options.value().diffuse.top_rows == 24);
    }
    const auto multiband_options =
        panostitchkit::makeDjiNnColorBlendOptions(
            1920, panostitchkit::DjiNnColorBlendPath::multiband);
    CHECK(multiband_options.ok());
    if (multiband_options) {
        CHECK(multiband_options.value().crop_y == 0);
        CHECK(multiband_options.value().crop_height == 1920);
        CHECK(multiband_options.value().diffuse.combined_height == 77);
    }

    const auto make_input = [](int input_index) {
        panostitchkit::DjiGainTexture texture;
        texture.width = 768;
        texture.height = 29;
        texture.pixels.resize(texture.width * texture.height);
        for (std::size_t y = 0; y < texture.height; ++y) {
            for (std::size_t x = 0; x < texture.width; ++x) {
                auto& pixel = texture.pixels[y * texture.width + x];
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const std::size_t nchw_index =
                        (channel * texture.height + y) * texture.width + x;
                    pixel[channel] = 0.75F * std::sin(
                        static_cast<float>(nchw_index + input_index * 17) *
                        0.0137F);
                }
                pixel[3] = 1.0F;
            }
        }
        return texture;
    };

    const auto model = panostitchkit::runDjiNnColorModel(
        make_input(0), make_input(1));
    CHECK(model.ok());
    if (model) {
        const auto& upper = model.value().upper_residual;
        const auto& lower = model.value().lower_residual;
        CHECK(upper.width == 192);
        CHECK(upper.height == 29);
        CHECK(lower.width == 192);
        CHECK(lower.height == 29);
        const auto sample = [](const panostitchkit::DjiGainTexture& texture,
                               std::size_t channel,
                               std::size_t y,
                               std::size_t x) {
            return texture.pixels[y * texture.width + x][channel];
        };
        // 应用内 MNN 3.1.2 CPU 后端 oracle：翻译后的浮点图在全部 33,408 个
        // RGB 输出样本上的误差均不超过 5.4e-6。
        CHECK(near(sample(upper, 0, 0, 0), 0.01709322, 8.0e-6));
        CHECK(near(sample(upper, 0, 0, 191), 0.01226336, 8.0e-6));
        CHECK(near(sample(upper, 0, 14, 96), 0.01800283, 8.0e-6));
        CHECK(near(sample(upper, 1, 14, 96), -0.0007622982, 8.0e-6));
        CHECK(near(sample(upper, 2, 28, 191), -0.009404134, 8.0e-6));
        CHECK(near(sample(lower, 0, 0, 0), -0.01779181, 8.0e-6));
        CHECK(near(sample(lower, 0, 0, 191), -0.01246926, 8.0e-6));
        CHECK(near(sample(lower, 0, 14, 96), -0.006160929, 8.0e-6));
        CHECK(near(sample(lower, 1, 14, 96), 0.01475317, 8.0e-6));
        CHECK(near(sample(lower, 2, 28, 191), 0.009571034, 8.0e-6));
        CHECK(std::all_of(
            upper.pixels.begin(), upper.pixels.end(),
            [](const std::array<float, 4>& pixel) {
                return pixel[3] == 1.0F;
            }));
    }

    auto invalid = make_input(0);
    invalid.width = 767;
    invalid.pixels.resize(invalid.width * invalid.height);
    CHECK(!panostitchkit::runDjiNnColorModel(invalid, make_input(1)).ok());

    auto bgra_result = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::bgra8);
    CHECK(bgra_result.ok());
    if (!bgra_result) return;
    auto upper_image = std::move(bgra_result).value();
    // 物理顺序 B/G/R/A；逻辑颜色为 R=31、G=63、B=127。
    upper_image.pixels = {127, 63, 31, 255};
    auto lower_result = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::bgra8);
    CHECK(lower_result.ok());
    if (!lower_result) return;
    auto lower_image = std::move(lower_result).value();
    // 逻辑颜色为 R=223、G=159、B=95。
    lower_image.pixels = {95, 159, 223, 255};

    const auto cropped = panostitchkit::makeDjiNnColorModelInput(
        upper_image.view());
    CHECK(cropped.ok());
    if (cropped) {
        CHECK(cropped.value().width == 768);
        CHECK(cropped.value().height == 29);
        CHECK(near(cropped.value().pixels.front()[0], 31.0 / 255.0));
        CHECK(near(cropped.value().pixels.front()[1], 63.0 / 255.0));
        CHECK(near(cropped.value().pixels.front()[2], 127.0 / 255.0));
        CHECK(near(cropped.value().pixels.back()[0], 31.0 / 255.0));
    }

    // TextureToCHWFloat 的真实 BGRA8 路径接受 alpha=129，拒绝 alpha=128。
    upper_image.pixels[3] = 128;
    const auto rejected_alpha =
        panostitchkit::makeDjiNnColorModelInput(upper_image.view());
    CHECK(rejected_alpha.ok());
    if (rejected_alpha) {
        CHECK(rejected_alpha.value().pixels.front()[0] == 0.0F);
        CHECK(rejected_alpha.value().pixels.front()[1] == 0.0F);
        CHECK(rejected_alpha.value().pixels.front()[2] == 0.0F);
    }
    upper_image.pixels[3] = 129;
    const auto accepted_alpha =
        panostitchkit::makeDjiNnColorModelInput(upper_image.view());
    CHECK(accepted_alpha.ok());
    if (accepted_alpha) {
        CHECK(near(accepted_alpha.value().pixels.front()[0], 31.0 / 255.0));
    }
    upper_image.pixels[3] = 255;
    CHECK(!panostitchkit::makeDjiNnColorModelInput(
               upper_image.view(), 1, 1)
               .ok());

    const auto prepared = panostitchkit::prepareDjiNnColorGains(
        upper_image.view(), lower_image.view());
    CHECK(prepared.ok());
    if (prepared) {
        const auto& color = prepared.value();
        CHECK(color.gain_maps.upper.width == 192);
        CHECK(color.gain_maps.upper.height == 29);
        CHECK(color.gain_maps.lower.width == 192);
        CHECK(color.gain_maps.lower.height == 29);
        CHECK(color.upper_edge.width == 192);
        CHECK(color.upper_edge.height == 1);
        CHECK(color.lower_edge.width == 192);
        CHECK(color.lower_edge.height == 1);
        CHECK(color.upper_edge.pixels.front() ==
              color.gain_maps.upper.pixels.front());
        CHECK(color.lower_edge.pixels.back() ==
              color.gain_maps.lower.pixels[28 * 192 + 191]);
        CHECK(color.diffuse.seam_height == 29);
        CHECK(color.diffuse.top_rows == 0);
        CHECK(color.diffuse.bottom_rows == 0);
        CHECK(color.diffuse.combined_height == 29);
        CHECK(near(color.diffuse.fraction_at_end, 1.0));
        CHECK(near(color.diffuse.chroma_ratio, 0.5));
        CHECK(color.diffuse.gain_mode == 0);

        const std::vector<std::int32_t> upper_boundary = {0};
        const std::vector<std::int32_t> lower_boundary = {0};
        const auto blended = panostitchkit::blendDjiMultiBandWithGain(
            upper_image.view(), lower_image.view(), upper_boundary,
            lower_boundary, color.gain_maps, color.diffuse);
        CHECK(blended.ok());
    }
}

void testBgraImageContract() {
    std::uint8_t dummy = 0;
    const panostitchkit::ConstImageView overflowing_stride{
        &dummy, 1, 2, std::numeric_limits<std::size_t>::max(),
        panostitchkit::PixelFormat::bgra8};
    CHECK(!overflowing_stride.validate().ok());

    constexpr std::size_t width = panostitchkit::kDjiPisFlowAiInputWidth;
    constexpr std::size_t height = panostitchkit::kDjiPisFlowAiInputHeight;
    constexpr std::size_t rgba_stride = width * 4 + 5;
    constexpr std::size_t bgra_stride = width * 4 + 11;
    std::vector<std::uint8_t> rgba_first(rgba_stride * height, 0xa5);
    std::vector<std::uint8_t> rgba_second(rgba_stride * height, 0x5a);
    std::vector<std::uint8_t> bgra_first(bgra_stride * height, 0xc3);
    std::vector<std::uint8_t> bgra_second(bgra_stride * height, 0x3c);
    constexpr std::array<std::uint8_t, 4> alpha_values{{0, 128, 129, 255}};

    const auto fill_logical = [&](std::vector<std::uint8_t>& storage,
                                  std::size_t stride,
                                  panostitchkit::PixelFormat format,
                                  unsigned bias) {
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                std::uint8_t* pixel =
                    storage.data() + y * stride + x * 4;
                const std::array<std::uint8_t, 4> logical{{
                    static_cast<std::uint8_t>((x * 13 + y * 7 + bias) & 0xffU),
                    static_cast<std::uint8_t>((x * 3 + y * 19 + bias + 41) & 0xffU),
                    static_cast<std::uint8_t>((x * 23 + y * 5 + bias + 97) & 0xffU),
                    alpha_values[(x + y + bias) % alpha_values.size()],
                }};
                for (std::size_t channel = 0; channel < 4; ++channel) {
                    pixel[panostitchkit::logicalChannelIndex(format, channel)] =
                        logical[channel];
                }
            }
        }
    };
    fill_logical(rgba_first, rgba_stride,
                 panostitchkit::PixelFormat::rgba8, 0);
    fill_logical(rgba_second, rgba_stride,
                 panostitchkit::PixelFormat::rgba8, 53);
    fill_logical(bgra_first, bgra_stride,
                 panostitchkit::PixelFormat::bgra8, 0);
    fill_logical(bgra_second, bgra_stride,
                 panostitchkit::PixelFormat::bgra8, 53);

    const panostitchkit::ConstImageView rgba_first_view{
        rgba_first.data(), width, height, rgba_stride,
        panostitchkit::PixelFormat::rgba8};
    const panostitchkit::ConstImageView rgba_second_view{
        rgba_second.data(), width, height, rgba_stride,
        panostitchkit::PixelFormat::rgba8};
    const panostitchkit::ConstImageView bgra_first_view{
        bgra_first.data(), width, height, bgra_stride,
        panostitchkit::PixelFormat::bgra8};
    const panostitchkit::ConstImageView bgra_second_view{
        bgra_second.data(), width, height, bgra_stride,
        panostitchkit::PixelFormat::bgra8};
    CHECK(rgba_first_view.validate().ok());
    CHECK(bgra_first_view.validate().ok());

    // 物理 R/B 顺序和行尾 padding 不应改变送入固定模型的逻辑张量。
    const auto rgba_model = panostitchkit::runDjiPisFlowAiModel(
        rgba_first_view, rgba_second_view);
    const auto bgra_model = panostitchkit::runDjiPisFlowAiModel(
        bgra_first_view, bgra_second_view);
    CHECK(rgba_model.ok());
    CHECK(bgra_model.ok());
    if (rgba_model && bgra_model) {
        CHECK(rgba_model.value().first_to_second.values ==
              bgra_model.value().first_to_second.values);
        CHECK(rgba_model.value().second_to_first.values ==
              bgra_model.value().second_to_first.values);
    }

    // 产品型成对入口不能接受两种物理布局混用。
    CHECK(!panostitchkit::runDjiPisFlowAiModel(
               rgba_first_view, bgra_second_view)
               .ok());
    CHECK(!panostitchkit::estimateDjiPisFlow(
               rgba_first_view, bgra_second_view)
               .ok());
    CHECK(!panostitchkit::prepareDjiPisFlowAiInputs(
               rgba_first_view, bgra_second_view, 3, 2)
               .ok());
    CHECK(!panostitchkit::calculateDjiPisFlowAiThresholds(
               rgba_first_view, bgra_second_view)
               .ok());

    // 诊断预处理明确输出规范化 RGBA；两种输入的逻辑结果必须逐字节相同。
    const panostitchkit::ConstImageView rgba_small{
        rgba_first.data(), 3, 4, rgba_stride,
        panostitchkit::PixelFormat::rgba8};
    const panostitchkit::ConstImageView rgba_small_second{
        rgba_second.data(), 3, 4, rgba_stride,
        panostitchkit::PixelFormat::rgba8};
    const panostitchkit::ConstImageView bgra_small{
        bgra_first.data(), 3, 4, bgra_stride,
        panostitchkit::PixelFormat::bgra8};
    const panostitchkit::ConstImageView bgra_small_second{
        bgra_second.data(), 3, 4, bgra_stride,
        panostitchkit::PixelFormat::bgra8};
    const auto rgba_prepared = panostitchkit::prepareDjiPisFlowAiInputs(
        rgba_small, rgba_small_second, 3, 2);
    const auto bgra_prepared = panostitchkit::prepareDjiPisFlowAiInputs(
        bgra_small, bgra_small_second, 3, 2);
    CHECK(rgba_prepared.ok());
    CHECK(bgra_prepared.ok());
    if (rgba_prepared && bgra_prepared) {
        const auto& rgba = rgba_prepared.value();
        const auto& bgra = bgra_prepared.value();
        CHECK(bgra.first_model.format == panostitchkit::PixelFormat::rgba8);
        CHECK(bgra.second_model.format == panostitchkit::PixelFormat::rgba8);
        CHECK(bgra.first_motion.format == panostitchkit::PixelFormat::rgba8);
        CHECK(bgra.second_motion.format == panostitchkit::PixelFormat::rgba8);
        CHECK(rgba.first_model.pixels == bgra.first_model.pixels);
        CHECK(rgba.second_model.pixels == bgra.second_model.pixels);
        CHECK(rgba.first_motion.pixels == bgra.first_motion.pixels);
        CHECK(rgba.second_motion.pixels == bgra.second_motion.pixels);
    }

    // 曝光统计与补偿必须使用逻辑 RGB，并保留调用方的输出像素格式。
    const auto rgba_histogram =
        panostitchkit::computeDjiExposureHistogramPrepass(
            rgba_small, rgba_small_second);
    const auto bgra_histogram =
        panostitchkit::computeDjiExposureHistogramPrepass(
            bgra_small, bgra_small_second);
    CHECK(rgba_histogram.ok());
    CHECK(bgra_histogram.ok());
    if (rgba_histogram && bgra_histogram) {
        CHECK(rgba_histogram.value().comparison_mask ==
              bgra_histogram.value().comparison_mask);
        for (std::size_t x = 0; x < 3; ++x) {
            CHECK(rgba_histogram.value().columns[x].upper_histogram ==
                  bgra_histogram.value().columns[x].upper_histogram);
            CHECK(rgba_histogram.value().columns[x].lower_histogram ==
                  bgra_histogram.value().columns[x].lower_histogram);
        }
    }

    panostitchkit::DjiExposureGainField gains;
    gains.upper.resize(3);
    gains.lower.resize(3);
    for (std::size_t x = 0; x < 3; ++x) {
        gains.upper[x].y_gain = 0.75F + static_cast<float>(x) * 0.1F;
        gains.upper[x].cr_gain = 0.8F;
        gains.upper[x].cb_gain = 1.2F;
        gains.lower[x].y_gain = 1.1F;
        gains.lower[x].cr_gain = 1.15F;
        gains.lower[x].cb_gain = 0.85F;
    }
    const auto rgba_compensated = panostitchkit::applyDjiExposureCompensation(
        rgba_small, rgba_small_second, gains);
    const auto bgra_compensated = panostitchkit::applyDjiExposureCompensation(
        bgra_small, bgra_small_second, gains);
    CHECK(rgba_compensated.ok());
    CHECK(bgra_compensated.ok());
    if (rgba_compensated && bgra_compensated) {
        CHECK(rgba_compensated.value().upper.format ==
              panostitchkit::PixelFormat::rgba8);
        CHECK(bgra_compensated.value().upper.format ==
              panostitchkit::PixelFormat::bgra8);
        const auto compare_logical = [](const panostitchkit::Image& rgba,
                                        const panostitchkit::Image& bgra) {
            if (rgba.width != bgra.width || rgba.height != bgra.height) {
                return false;
            }
            for (std::size_t y = 0; y < rgba.height; ++y) {
                for (std::size_t x = 0; x < rgba.width; ++x) {
                    const std::uint8_t* rgba_pixel =
                        rgba.pixels.data() + y * rgba.row_stride + x * 4;
                    const std::uint8_t* bgra_pixel =
                        bgra.pixels.data() + y * bgra.row_stride + x * 4;
                    for (std::size_t channel = 0; channel < 4; ++channel) {
                        if (rgba_pixel[panostitchkit::logicalChannelIndex(
                                rgba.format, channel)] !=
                            bgra_pixel[panostitchkit::logicalChannelIndex(
                                bgra.format, channel)]) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        CHECK(compare_logical(rgba_compensated.value().upper,
                              bgra_compensated.value().upper));
        CHECK(compare_logical(rgba_compensated.value().lower,
                              bgra_compensated.value().lower));
    }
}

void testPisFlowAiModel() {
    constexpr std::size_t width = panostitchkit::kDjiPisFlowAiInputWidth;
    constexpr std::size_t height = panostitchkit::kDjiPisFlowAiInputHeight;
    const std::size_t plane = width * height;
    std::vector<std::uint8_t> first(plane * 3);
    std::vector<std::uint8_t> second(plane * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t nchw = channel * plane + y * width + x;
                const std::size_t hwc = (y * width + x) * 3 + channel;
                first[hwc] = static_cast<std::uint8_t>((nchw * 37) % 256);
                second[hwc] = static_cast<std::uint8_t>(
                    (nchw * 37 + 53) % 256);
            }
        }
    }
    const panostitchkit::ConstImageView first_view{
        first.data(), width, height, width * 3,
        panostitchkit::PixelFormat::rgb8};
    const panostitchkit::ConstImageView second_view{
        second.data(), width, height, width * 3,
        panostitchkit::PixelFormat::rgb8};
    const auto model = panostitchkit::runDjiPisFlowAiModel(
        first_view, second_view);
    CHECK(model.ok());
    if (model) {
        const auto& forward = model.value().first_to_second;
        const auto& backward = model.value().second_to_first;
        CHECK(forward.width == panostitchkit::kDjiPisFlowAiOutputWidth);
        CHECK(forward.height == panostitchkit::kDjiPisFlowAiOutputHeight);
        CHECK(forward.row_stride == forward.width * 2);
        CHECK(backward.width == forward.width);
        CHECK(backward.height == forward.height);
        CHECK(forward.validate().ok());
        CHECK(backward.validate().ok());
        double forward_sum = 0.0;
        double backward_sum = 0.0;
        for (float value : forward.values) forward_sum += value;
        for (float value : backward.values) backward_sum += value;
        // 本机 DJI MNN 3.1.2 CPU oracle：整个输出最大误差小于 9e-5。
        CHECK(near(forward.values[0], 0.0127093, 1.0e-4));
        CHECK(near(backward.values[0], -0.0110471, 1.0e-4));
        CHECK(near(forward_sum / forward.values.size(),
                   -1.39651, 2.0e-4));
        CHECK(near(backward_sum / backward.values.size(),
                   1.36843, 2.0e-4));
    }

    auto invalid = first_view;
    invalid.width = width - 1;
    CHECK(!panostitchkit::runDjiPisFlowAiModel(
               invalid, second_view)
               .ok());
}

void testPisFlow() {
    constexpr std::size_t width = 96;
    constexpr std::size_t height = 60;
    auto first_result = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::rgba8);
    CHECK(first_result.ok());
    if (!first_result) {
        return;
    }
    auto first = std::move(first_result).value();
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const double wave =
                117.0 + 48.0 * std::sin(static_cast<double>(x) * 0.37) +
                51.0 * std::sin(static_cast<double>(y) * 0.29) +
                29.0 * std::sin(static_cast<double>(x + y) * 0.17);
            const auto value = static_cast<std::uint8_t>(
                std::clamp(std::lround(wave), 0L, 255L));
            const std::size_t index = y * first.row_stride + x * 4;
            first.pixels[index] = value;
            first.pixels[index + 1] = static_cast<std::uint8_t>(
                (static_cast<unsigned>(value) * 3U + 41U) & 0xffU);
            first.pixels[index + 2] = static_cast<std::uint8_t>(
                (static_cast<unsigned>(value) * 5U + 17U) & 0xffU);
            first.pixels[index + 3] = 255;
        }
    }

    auto identity = panostitchkit::estimateDjiPisFlow(
        first.view(), first.view());
    CHECK(identity.ok());
    if (identity) {
        CHECK(identity.value().computation_width == 48);
        CHECK(identity.value().computation_height == 30);
        CHECK(identity.value().horizontal_border == 16);
        CHECK(identity.value().first_to_second_grid.width == 48);
        CHECK(identity.value().first_to_second_grid.height == 30);
        CHECK(identity.value().first_to_second_grid.validate().ok());
        CHECK(identity.value().second_to_first_grid.validate().ok());
        CHECK(identity.value().alignment_grid.validate().ok());
        CHECK(near(identity.value().flow_scale_w, 2.0));
        CHECK(near(identity.value().flow_scale_h, 2.0));
        CHECK(identity.value().first_to_second.validate().ok());
        CHECK(identity.value().second_to_first.validate().ok());
        CHECK(identity.value().alignment.validate().ok());
        CHECK(std::all_of(
            identity.value().first_to_second.values.begin(),
            identity.value().first_to_second.values.end(),
            [](float value) { return std::abs(value) < 1.0e-6F; }));
        CHECK(std::all_of(
            identity.value().second_to_first.values.begin(),
            identity.value().second_to_first.values.end(),
            [](float value) { return std::abs(value) < 1.0e-6F; }));
        CHECK(std::all_of(
            identity.value().alignment.values.begin(),
            identity.value().alignment.values.end(),
            [](float value) { return std::abs(value) < 1.0e-6F; }));
    }

    panostitchkit::DjiPisFlowOptions large_options;
    large_options.coarsest_scale = 2;
    large_options.apply_product_filter = false;
    auto large_identity = panostitchkit::estimateDjiPisFlow(
        first.view(), first.view(), large_options);
    CHECK(large_identity.ok());
    if (large_identity) {
        CHECK(large_identity.value().computation_width == 96);
        CHECK(large_identity.value().computation_height == 60);
        CHECK(large_identity.value().horizontal_border == 32);
    }

    auto shifted_result = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::rgba8);
    CHECK(shifted_result.ok());
    if (!shifted_result) {
        return;
    }
    auto shifted = std::move(shifted_result).value();
    constexpr std::size_t vertical_shift = 4;
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t source_y = std::min(y + vertical_shift, height - 1);
        std::copy_n(first.pixels.begin() +
                        static_cast<std::ptrdiff_t>(source_y * first.row_stride),
                    first.row_stride,
                    shifted.pixels.begin() +
                        static_cast<std::ptrdiff_t>(y * shifted.row_stride));
    }

    auto prepared_low_result = panostitchkit::Image::allocate(
        48, 30, panostitchkit::PixelFormat::rgba8);
    CHECK(prepared_low_result.ok());
    if (prepared_low_result) {
        auto prepared_low = std::move(prepared_low_result).value();
        for (std::size_t y = 0; y < prepared_low.height; ++y) {
            for (std::size_t x = 0; x < prepared_low.width; ++x) {
                const std::size_t offset =
                    y * prepared_low.row_stride + x * 4U;
                prepared_low.pixels[offset] =
                    static_cast<std::uint8_t>((x * 7U + y * 3U) & 0xffU);
                prepared_low.pixels[offset + 1U] =
                    static_cast<std::uint8_t>((x * 5U + 31U) & 0xffU);
                prepared_low.pixels[offset + 2U] =
                    static_cast<std::uint8_t>((y * 11U + 17U) & 0xffU);
                prepared_low.pixels[offset + 3U] = 255;
            }
        }
        // 两路 prepared low 完全相同时光流必须为零，即使 full U/D 不同；
        // 这固定了 calcBidirection 在 SG 后不会从 full 重新下采样。
        auto prepared_identity =
            panostitchkit::estimateDjiPisFlowWithPreparedLow(
                first.view(), shifted.view(), prepared_low.view(),
                prepared_low.view());
        CHECK(prepared_identity.ok());
        if (prepared_identity) {
            CHECK(std::all_of(
                prepared_identity.value().alignment.values.begin(),
                prepared_identity.value().alignment.values.end(),
                [](float value) { return std::abs(value) < 1.0e-6F; }));
        }

        panostitchkit::ConstImageView wrong_low = prepared_low.view();
        wrong_low.height -= 1U;
        auto wrong_prepared =
            panostitchkit::estimateDjiPisFlowWithPreparedLow(
                first.view(), shifted.view(), wrong_low,
                prepared_low.view());
        CHECK(!wrong_prepared.ok());
        if (!wrong_prepared) {
            CHECK(wrong_prepared.status().code ==
                  panostitchkit::ErrorCode::invalid_argument);
        }
    }

    // MLT dynamic 构造按产品类型固定 coarsest：type 2/4 为 1，type 3 为 2。
    // 复用时域状态时切换这两组必须触发几何变化错误，也证明 dispatcher 会覆盖
    // 调用方在底层 flow 选项中给出的相反值。
    panostitchkit::DjiPisTemporalState dispatch_temporal;
    panostitchkit::DjiStudioStitchOptions dispatch_flow;
    dispatch_flow.stitch_type = 0;
    dispatch_flow.flow.temporal_state = &dispatch_temporal;
    dispatch_flow.flow.flow.coarsest_scale = 2;
    dispatch_flow.enable_parallel_stitching = false;
    dispatch_flow.product_version = "10.1.0";
    auto type2 = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
        first.view(), first.view(), dispatch_flow);
    CHECK(type2.ok());
    dispatch_flow.product_version = "10.2.0";
    auto type4 = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
        first.view(), first.view(), dispatch_flow);
    CHECK(type4.ok());
    dispatch_flow.flow.flow.coarsest_scale = 1;
    dispatch_flow.product_version = "53.0.0";
    auto type3_changed =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            first.view(), first.view(), dispatch_flow);
    CHECK(!type3_changed.ok());
    if (!type3_changed) {
        CHECK(type3_changed.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    dispatch_temporal.reset();
    auto type3 = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
        first.view(), first.view(), dispatch_flow);
    CHECK(type3.ok());
    dispatch_flow.product_version = "unknown";
    auto fallback_type2 =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            first.view(), first.view(), dispatch_flow);
    CHECK(!fallback_type2.ok());
    if (!fallback_type2) {
        CHECK(fallback_type2.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    auto translated = panostitchkit::estimateDjiPisFlow(
        first.view(), shifted.view());
    CHECK(translated.ok());
    if (translated) {
        double forward_vertical = 0.0;
        double backward_vertical = 0.0;
        double alignment_vertical = 0.0;
        double forward_horizontal = 0.0;
        std::size_t count = 0;
        for (std::size_t y = 15; y < 45; ++y) {
            for (std::size_t x = 12; x < 84; ++x) {
                const std::size_t index =
                    y * translated.value().first_to_second.row_stride + x * 2;
                forward_horizontal +=
                    translated.value().first_to_second.values[index];
                forward_vertical +=
                    translated.value().first_to_second.values[index + 1];
                backward_vertical +=
                    translated.value().second_to_first.values[index + 1];
                alignment_vertical +=
                    translated.value().alignment.values[index + 1];
                ++count;
            }
        }
        forward_horizontal /= static_cast<double>(count);
        forward_vertical /= static_cast<double>(count);
        backward_vertical /= static_cast<double>(count);
        alignment_vertical /= static_cast<double>(count);
        CHECK(std::abs(forward_horizontal) < 1.0);
        CHECK(forward_vertical < -1.0);
        CHECK(forward_vertical > -7.0);
        CHECK(backward_vertical > 1.0);
        CHECK(backward_vertical < 7.0);
        CHECK(std::abs(forward_vertical + backward_vertical) < 3.0);
        CHECK(alignment_vertical < -1.0);
        CHECK(alignment_vertical > -7.0);

        const std::vector<double> merged_oracle = djiMergedFlowOracle(
            translated.value().first_to_second_grid,
            translated.value().second_to_first_grid);
        CHECK(merged_oracle.size() ==
              translated.value().alignment_grid.values.size());
        for (std::size_t y = 0;
             y < translated.value().alignment_grid.height; ++y) {
            for (std::size_t x = 0;
                 x < translated.value().alignment_grid.width; ++x) {
                for (std::size_t component = 0; component < 2; ++component) {
                    const std::size_t packed =
                        y * translated.value().alignment_grid.row_stride +
                        x * 2 + component;
                    const std::size_t contiguous =
                        (y * translated.value().alignment_grid.width + x) * 2 +
                        component;
                    CHECK(near(
                        translated.value().alignment_grid.values[packed],
                        merged_oracle[contiguous], 2.0e-6));
                }
            }
        }
    }

    auto transparent = first;
    for (std::size_t index = 3; index < transparent.pixels.size(); index += 4) {
        transparent.pixels[index] = 0;
    }
    auto masked = panostitchkit::estimateDjiPisFlow(
        transparent.view(), shifted.view());
    CHECK(masked.ok());
    if (masked) {
        CHECK(std::all_of(
            masked.value().first_to_second.values.begin(),
            masked.value().first_to_second.values.end(),
            [](float value) { return std::abs(value) < 1.0e-6F; }));
    }

    // 产品时域行为：首次调用只缓存、不滤波。第二次调用仅 alpha 变化，
    // prepareMotionNewShader 因而观察到零 RGB 运动；EMA 的历史权重在中部
    // 为 0.8，在两侧四分之一区域为 0.5。
    panostitchkit::DjiPisTemporalState temporal_state;
    CHECK(!temporal_state.initialized());
    auto temporal_first = panostitchkit::estimateDjiPisFlow(
        first.view(), shifted.view(), {}, &temporal_state);
    CHECK(temporal_first.ok());
    CHECK(temporal_state.initialized());
    if (temporal_first && translated) {
        CHECK(temporal_first.value().first_to_second_grid.values ==
              translated.value().first_to_second_grid.values);
        CHECK(temporal_first.value().second_to_first_grid.values ==
              translated.value().second_to_first_grid.values);
    }
    auto temporal_second = panostitchkit::estimateDjiPisFlow(
        transparent.view(), shifted.view(), {}, &temporal_state);
    CHECK(temporal_second.ok());
    if (temporal_first && temporal_second && masked) {
        const auto& previous = temporal_first.value().first_to_second_grid;
        const auto& current = masked.value().first_to_second_grid;
        const auto& filtered = temporal_second.value().first_to_second_grid;
        for (std::size_t y = 0; y < filtered.height; ++y) {
            const float row = static_cast<float>(y);
            const float flow_height = static_cast<float>(filtered.height);
            const float alpha =
                row < flow_height * 0.25F || row > flow_height * 0.75F
                    ? 0.5F
                    : 0.8F;
            for (std::size_t x = 0; x < filtered.width; ++x) {
                for (std::size_t component = 0; component < 2; ++component) {
                    const std::size_t index =
                        y * filtered.row_stride + x * 2 + component;
                    const float expected = previous.values[index] +
                        (current.values[index] - previous.values[index]) *
                            alpha;
                    CHECK(near(filtered.values[index], expected, 2.0e-6));
                }
            }
        }
    }

    temporal_state.reset();
    CHECK(!temporal_state.initialized());
    auto temporal_after_reset = panostitchkit::estimateDjiPisFlow(
        transparent.view(), shifted.view(), {}, &temporal_state);
    CHECK(temporal_after_reset.ok());
    if (temporal_after_reset && masked) {
        CHECK(temporal_after_reset.value().first_to_second_grid.values ==
              masked.value().first_to_second_grid.values);
    }
    CHECK(!panostitchkit::estimateDjiPisFlow(
               transparent.view(), shifted.view(), large_options,
               &temporal_state)
               .ok());

    panostitchkit::DjiPisFlowOptions invalid_options;
    invalid_options.coarsest_scale = 0;
    const auto invalid_scale = panostitchkit::estimateDjiPisFlow(
        first.view(), first.view(), invalid_options);
    CHECK(!invalid_scale.ok());

    auto wrong_size = panostitchkit::Image::allocate(
        width - 1, height, panostitchkit::PixelFormat::rgba8);
    CHECK(wrong_size.ok());
    if (wrong_size) {
        const auto mismatch = panostitchkit::estimateDjiPisFlow(
            first.view(), wrong_size.value().view());
        CHECK(!mismatch.ok());
    }
}

void testFlowWarpAndBoundaries() {
    constexpr std::size_t width = 8;
    constexpr std::size_t height = 4;
    auto upper_result = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::rgba8);
    auto lower_result = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::rgba8);
    CHECK(upper_result.ok());
    CHECK(lower_result.ok());
    if (!upper_result || !lower_result) {
        return;
    }
    auto upper = std::move(upper_result).value();
    auto lower = std::move(lower_result).value();
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t offset = y * upper.row_stride + x * 4;
            upper.pixels[offset] = static_cast<std::uint8_t>(x * 10);
            upper.pixels[offset + 1] = static_cast<std::uint8_t>(y * 20);
            upper.pixels[offset + 2] = 11;
            upper.pixels[offset + 3] = 255;
            lower.pixels[offset] = static_cast<std::uint8_t>(x * 10);
            lower.pixels[offset + 1] = static_cast<std::uint8_t>(y * 20);
            lower.pixels[offset + 2] = 22;
            lower.pixels[offset + 3] = 255;
        }
    }

    panostitchkit::FlowField zero;
    zero.width = width;
    zero.height = height;
    zero.row_stride = width * 2;
    zero.values.assign(zero.row_stride * height, 0.0F);
    auto identity = panostitchkit::warpDjiFlowAlignedPair(
        upper.view(), lower.view(), zero.view());
    CHECK(identity.ok());
    if (identity) {
        CHECK(identity.value().upper.pixels == upper.pixels);
        CHECK(identity.value().lower.pixels == lower.pixels);
    }

    panostitchkit::FlowField horizontal = zero;
    for (std::size_t index = 0; index < horizontal.values.size(); index += 2) {
        horizontal.values[index] = 2.0F;
    }
    auto shifted = panostitchkit::warpDjiFlowAlignedPair(
        upper.view(), lower.view(), horizontal.view());
    CHECK(shifted.ok());
    if (shifted) {
        const std::size_t interior = 1 * shifted.value().upper.row_stride + 3 * 4;
        CHECK(shifted.value().upper.pixels[interior] == 23);
        CHECK(shifted.value().lower.pixels[interior] == 43);
        const std::size_t wrapped = 3 * shifted.value().upper.row_stride;
        CHECK(shifted.value().upper.pixels[wrapped] == 63);
    }

    panostitchkit::FlowField vertical = zero;
    for (std::size_t index = 0; index < vertical.values.size(); index += 2) {
        vertical.values[index + 1] = 4.0F;
    }
    auto clipped = panostitchkit::warpDjiFlowAlignedPair(
        upper.view(), lower.view(), vertical.view());
    CHECK(clipped.ok());
    if (clipped) {
        CHECK(clipped.value().upper.pixels[3] == 255);
        CHECK(clipped.value().lower.pixels[0] == 0);
        CHECK(clipped.value().lower.pixels[1] == 0);
        CHECK(clipped.value().lower.pixels[2] == 0);
        CHECK(clipped.value().lower.pixels[3] == 0);
    }

    for (std::size_t x = 0; x < width; ++x) {
        upper.pixels[3 * upper.row_stride + x * 4 + 3] = 0;
        lower.pixels[x * 4 + 3] = 0;
    }
    // 固定 updateSelfiStickMaskInfoShader 的两个端点特例。
    upper.pixels[3] = 0;
    lower.pixels[3 * lower.row_stride + (width - 1) * 4 + 3] = 0;
    auto boundaries = panostitchkit::updateDjiWarpedMaskBoundaries(
        upper.view(), lower.view());
    CHECK(boundaries.ok());
    if (boundaries) {
        CHECK(boundaries.value().imageL_last_valid_row[1] == 2);
        CHECK(boundaries.value().imageR_first_valid_row[1] == 1);
        CHECK(boundaries.value().imageL_last_valid_row[0] == 0);
        CHECK(boundaries.value().imageR_first_valid_row[width - 1] == 4);
    }

    CHECK(!panostitchkit::warpDjiFlowAlignedPair(
               upper.view(), lower.view(), horizontal.view(), {0.0F, 1.0F})
               .ok());
    CHECK(!panostitchkit::updateDjiWarpedMaskBoundaries(
               upper.view(), lower.view(), 1.1F)
               .ok());
}

void testFlowStitchPipeline() {
    constexpr std::size_t source_size = 100;
    auto master_result = panostitchkit::Image::allocate(
        source_size, source_size, panostitchkit::PixelFormat::rgba8);
    auto slave_result = panostitchkit::Image::allocate(
        source_size, source_size, panostitchkit::PixelFormat::rgba8);
    CHECK(master_result.ok());
    CHECK(slave_result.ok());
    if (!master_result || !slave_result) {
        return;
    }
    auto master = std::move(master_result).value();
    auto slave = std::move(slave_result).value();
    for (std::size_t y = 0; y < source_size; ++y) {
        for (std::size_t x = 0; x < source_size; ++x) {
            const std::size_t offset = y * master.row_stride + x * 4;
            const std::uint8_t red = static_cast<std::uint8_t>(
                (x * 7 + y * 3) & 0xffU);
            const std::uint8_t green = static_cast<std::uint8_t>(
                (x * 2 + y * 11) & 0xffU);
            const std::uint8_t blue = static_cast<std::uint8_t>(
                (x * 13 + y * 5) & 0xffU);
            master.pixels[offset] = red;
            master.pixels[offset + 1] = green;
            master.pixels[offset + 2] = blue;
            master.pixels[offset + 3] = 255;
            slave.pixels[offset] = red;
            slave.pixels[offset + 1] = green;
            slave.pixels[offset + 2] = blue;
            slave.pixels[offset + 3] = 255;
        }
    }

    panostitchkit::PanoramaCalibration calibration;
    calibration.master = makeWideLens();
    calibration.slave = makeWideLens();
    panostitchkit::RemapOptions remap_options;
    remap_options.output_width = 96;
    remap_options.output_height = 60;

    auto remap = panostitchkit::buildPanoramaRemap(
        calibration, source_size, source_size, source_size, source_size,
        remap_options);
    CHECK(remap.ok());
    if (remap) {
        auto views = panostitchkit::renderPanoramaRemapViews(
            master.view(), slave.view(), remap.value());
        CHECK(views.ok());
        if (views) {
            CHECK(views.value().upper.width == 96);
            CHECK(views.value().upper.height == 60);
            CHECK(views.value().lower.width == 96);
            CHECK(views.value().upper.format ==
                  panostitchkit::PixelFormat::rgba8);
        }
    }

    auto stitched = panostitchkit::stitchDualFisheyeWithDjiPisFlow(
        master.view(), slave.view(), calibration, remap_options);
    CHECK(stitched.ok());
    if (stitched) {
        CHECK(stitched.value().panorama.width == 96);
        CHECK(stitched.value().panorama.height == 60);
        CHECK(stitched.value().panorama.format ==
              panostitchkit::PixelFormat::rgba8);
        // 普通 FlowStitch 的产品默认 seam_overlap_ratio=0.038；96 像素宽按
        // binary32 最近偶数舍入得到 4 行，因此 30 行网格宽为 96/4*30=720。
        CHECK(stitched.value().flow.computation_width == 720);
        CHECK(stitched.value().flow.computation_height == 30);
        CHECK(stitched.value().seam_crop_y == 28);
        CHECK(stitched.value().seam_crop_height == 4);
        CHECK(stitched.value().boundaries.imageL_last_valid_row.size() == 96);
        CHECK(stitched.value().boundaries.imageR_first_valid_row.size() == 96);
        CHECK(std::all_of(
            stitched.value().boundaries.imageL_last_valid_row.begin(),
            stitched.value().boundaries.imageL_last_valid_row.end(),
            [](std::int32_t value) { return value >= 0 && value < 60; }));
        CHECK(std::all_of(
            stitched.value().boundaries.imageR_first_valid_row.begin(),
            stitched.value().boundaries.imageR_first_valid_row.end(),
            [](std::int32_t value) { return value >= 0 && value <= 60; }));
    }

    auto rgb = panostitchkit::Image::allocate(
        source_size, source_size, panostitchkit::PixelFormat::rgb8);
    CHECK(rgb.ok());
    if (rgb) {
        CHECK(!panostitchkit::stitchDualFisheyeWithDjiPisFlow(
                   rgb.value().view(), rgb.value().view(), calibration,
                   remap_options)
                  .ok());
    }

    // 同一夹具覆盖完整 AI 链：模型、动态接缝、三角形变与融合必须能够串联。
    panostitchkit::DjiPisFlowAiTemporalState ai_temporal_state;
    panostitchkit::DjiAiFlowStitchOptions ai_options;
    ai_options.temporal_state = &ai_temporal_state;
    auto ai_stitched = panostitchkit::stitchDualFisheyeWithDjiPisFlowAi(
        master.view(), slave.view(), calibration, remap_options, {},
        ai_options);
    CHECK(ai_stitched.ok());
    if (ai_stitched) {
        CHECK(ai_temporal_state.initialized());
        CHECK(ai_stitched.value().panorama.width == 96);
        CHECK(ai_stitched.value().panorama.height == 60);
        CHECK(ai_stitched.value().panorama.format ==
              panostitchkit::PixelFormat::rgba8);
        CHECK(ai_stitched.value().flow.model_output.first_to_second.width ==
              panostitchkit::kDjiPisFlowAiOutputWidth);
        CHECK(ai_stitched.value().flow.model_output.first_to_second.height ==
              panostitchkit::kDjiPisFlowAiOutputHeight);
        CHECK(ai_stitched.value().flow.computation_width == 460);
        CHECK(ai_stitched.value().flow.computation_height == 48);
        CHECK(ai_stitched.value().flow.first_to_second_grid.width == 460);
        CHECK(ai_stitched.value().flow.first_to_second_grid.height == 48);
        CHECK(ai_stitched.value().flow.second_to_first_grid.width == 460);
        CHECK(ai_stitched.value().flow.alignment_grid.width == 460);
        CHECK(near(ai_stitched.value().flow.flow_scale_w,
                   96.0 / 460.0, 1.0e-6));
        CHECK(near(ai_stitched.value().flow.flow_scale_h,
                   10.0 / 48.0, 1.0e-6));
        CHECK(ai_stitched.value().flow.alignment.width == 96);
        CHECK(ai_stitched.value().flow.alignment.height == 10);
        CHECK(ai_stitched.value().seam_y.size() == 96);
        CHECK(ai_stitched.value().seam_crop_height == 10);
        CHECK(ai_stitched.value().boundaries.imageL_last_valid_row.size() ==
              96);
        CHECK(ai_stitched.value().boundaries.imageR_first_valid_row.size() ==
              96);
    }

    // 普通非并行 AI 使用原始 float ratio 计算 runtime core，而不是复用
    // 上游 extractor 的整数截断比例。Hwide=12、1.9:2.1 得到 core=10、
    // cap=2、输出=14；比例交换后仍固定保留 upper 头部与 lower 尾部。
    auto ai_upper_result = panostitchkit::Image::allocate(
        32, 12, panostitchkit::PixelFormat::rgba8);
    auto ai_lower_result = panostitchkit::Image::allocate(
        32, 12, panostitchkit::PixelFormat::rgba8);
    CHECK(ai_upper_result.ok());
    CHECK(ai_lower_result.ok());
    if (ai_upper_result && ai_lower_result) {
        panostitchkit::Image ai_upper =
            std::move(ai_upper_result).value();
        panostitchkit::Image ai_lower =
            std::move(ai_lower_result).value();
        for (std::size_t y = 0; y < 12; ++y) {
            for (std::size_t x = 0; x < 32; ++x) {
                const std::size_t offset = y * ai_upper.row_stride + x * 4;
                ai_upper.pixels[offset] =
                    static_cast<std::uint8_t>(10 + y);
                ai_upper.pixels[offset + 1] =
                    static_cast<std::uint8_t>(30 + y);
                ai_upper.pixels[offset + 2] =
                    static_cast<std::uint8_t>(50 + y);
                ai_upper.pixels[offset + 3] = 255;
                ai_lower.pixels[offset] =
                    static_cast<std::uint8_t>(110 + y);
                ai_lower.pixels[offset + 1] =
                    static_cast<std::uint8_t>(130 + y);
                ai_lower.pixels[offset + 2] =
                    static_cast<std::uint8_t>(150 + y);
                ai_lower.pixels[offset + 3] = 255;
            }
        }

        const auto check_asymmetric_caps = [&ai_upper, &ai_lower](
            float top, float bottom) {
            panostitchkit::DjiAiFlowStitchOptions asymmetric;
            asymmetric.seam_crop_ratio_top = top;
            asymmetric.seam_crop_ratio_bottom = bottom;
            auto stitched_seam =
                panostitchkit::stitchDjiSeamsWithDjiPisFlowAi(
                    ai_upper.view(), ai_lower.view(), asymmetric);
            CHECK(stitched_seam.ok());
            if (!stitched_seam) {
                return;
            }
            const auto& value = stitched_seam.value();
            CHECK(value.seam.width == 32);
            CHECK(value.seam.height == 14);
            CHECK(value.flow.alignment.height == 10);
            CHECK(value.seam_y.size() == 32);
            CHECK(std::all_of(
                value.seam_y.begin(), value.seam_y.end(),
                [](std::int32_t row) { return row >= 2 && row < 12; }));
            CHECK(std::all_of(
                value.boundaries.imageL_last_valid_row.begin(),
                value.boundaries.imageL_last_valid_row.end(),
                [](std::int32_t row) { return row >= 2 && row < 14; }));
            CHECK(std::all_of(
                value.boundaries.imageR_first_valid_row.begin(),
                value.boundaries.imageR_first_valid_row.end(),
                [](std::int32_t row) { return row >= 2 && row <= 14; }));

            const std::size_t row_bytes = ai_upper.row_stride;
            for (std::size_t y = 0; y < 2; ++y) {
                CHECK(std::equal(
                    value.seam.pixels.begin() +
                        static_cast<std::ptrdiff_t>(y * row_bytes),
                    value.seam.pixels.begin() +
                        static_cast<std::ptrdiff_t>((y + 1) * row_bytes),
                    ai_upper.pixels.begin() +
                        static_cast<std::ptrdiff_t>(y * row_bytes)));
                CHECK(std::equal(
                    value.seam.pixels.begin() +
                        static_cast<std::ptrdiff_t>((12 + y) * row_bytes),
                    value.seam.pixels.begin() +
                        static_cast<std::ptrdiff_t>((13 + y) * row_bytes),
                    ai_lower.pixels.begin() +
                        static_cast<std::ptrdiff_t>((10 + y) * row_bytes)));
            }
        };
        check_asymmetric_caps(1.9F, 2.1F);
        check_asymmetric_caps(2.1F, 1.9F);

        panostitchkit::DjiAiFlowStitchOptions invalid_ratio;
        invalid_ratio.seam_crop_ratio_top = 0.5F;
        CHECK(!panostitchkit::stitchDjiSeamsWithDjiPisFlowAi(
                   ai_upper.view(), ai_lower.view(), invalid_ratio)
                   .ok());

        panostitchkit::DjiAiFlowStitchOptions overflow_ratio;
        overflow_ratio.seam_crop_ratio_top =
            std::numeric_limits<float>::max();
        overflow_ratio.seam_crop_ratio_bottom =
            std::numeric_limits<float>::max();
        CHECK(!panostitchkit::stitchDjiSeamsWithDjiPisFlowAi(
                   ai_upper.view(), ai_lower.view(), overflow_ratio)
                   .ok());
    }

    panostitchkit::DjiAiFlowStitchOptions asymmetric_whole_image;
    asymmetric_whole_image.seam_crop_ratio_top = 1.9F;
    asymmetric_whole_image.seam_crop_ratio_bottom = 2.1F;
    auto rejected_asymmetric_whole_image =
        panostitchkit::stitchDualFisheyeWithDjiPisFlowAi(
            master.view(), slave.view(), calibration, remap_options, {},
            asymmetric_whole_image);
    CHECK(!rejected_asymmetric_whole_image.ok());
    if (!rejected_asymmetric_whole_image) {
        CHECK(rejected_asymmetric_whole_image.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    // 普通 AI 的低级颜色调整仅在 type 4 + compensate 生效；此时应调用
    // seam NNColor 路径，并跳过普通 Compensator/useLSC。dynamic 在 type 2/3
    // 还会改变 Compensator apply 阶段，不能把两个 selector 的条件混为一谈。
    panostitchkit::DjiStudioStitchOptions ai_nn_color_options;
    ai_nn_color_options.stitch_type = 3;
    ai_nn_color_options.product_version = "10.2.0";
    ai_nn_color_options.enable_parallel_stitching = false;
    ai_nn_color_options.allow_approximate_pano_passes = true;
    ai_nn_color_options.compensate = true;
    ai_nn_color_options.low_level_color_adjust = true;
    ai_nn_color_options.use_lsc = true;
    auto ai_nn_color = panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
        master.view(), slave.view(), calibration, remap_options, {},
        ai_nn_color_options);
    CHECK(ai_nn_color.ok());
    if (ai_nn_color) {
        CHECK(ai_nn_color.value().used_nn_color_adjustment);
        CHECK(ai_nn_color.value().panorama.width == 96);
        CHECK(ai_nn_color.value().panorama.height == 60);
    }

    panostitchkit::DjiStudioStitchOptions ai_ignored_color_options;
    ai_ignored_color_options.stitch_type = 3;
    ai_ignored_color_options.product_version = "10.1.0";
    ai_ignored_color_options.enable_parallel_stitching = false;
    ai_ignored_color_options.allow_approximate_pano_passes = true;
    ai_ignored_color_options.low_level_color_adjust = true;
    auto ai_ignored_color =
        panostitchkit::stitchDualFisheyeWithDjiStudioDispatch(
            master.view(), slave.view(), calibration, remap_options, {},
            ai_ignored_color_options);
    CHECK(ai_ignored_color.ok());
    if (ai_ignored_color) {
        CHECK(!ai_ignored_color.value().used_nn_color_adjustment);
    }
}

void testDjiMcvLinearMaskResize() {
    // 期望值由 DJI Studio 1.1.45 随附 openmcv2.framework 在 arm64
    // 上直接运行 CV_8UC1/INTER_LINEAR 得到，覆盖 NEON 与标量尾部舍入。
    const std::vector<std::uint8_t> source{
        0, 1, 2, 126, 127, 128, 255,
        3, 17, 63, 129, 191, 251, 254,
        255, 200, 130, 128, 127, 64, 0,
    };
    const std::vector<std::uint8_t> expected{
        0, 0, 1, 2, 47, 126, 127, 127, 128, 197, 255,
        1, 4, 9, 21, 63, 127, 143, 159, 175, 219, 255,
        3, 9, 21, 50, 87, 129, 168, 207, 246, 253, 254,
        154, 142, 124, 109, 112, 128, 144, 149, 140, 118, 102,
        255, 230, 194, 149, 129, 128, 127, 110, 70, 29, 0,
    };
    const panostitchkit::MaskView source_view{
        source.data(), 7, 3, 7};
    auto resized = panostitchkit::resizeDjiMcvLinearMask(
        source_view, 11, 5);
    CHECK(resized.ok());
    if (resized) {
        CHECK(resized.value() == expected);
    }
}

void testDynamicSeam() {
    {
        // DJI FastHorizontalSeamFinder(6,42,120,36) 的直接运行时
        // oracle：480x48 零光流和全有效掩码应锁在中心行 23。
        std::vector<float> zero_flow(480 * 48 * 2, 0.0F);
        std::vector<std::uint8_t> full_mask(480 * 48, 255);
        const panostitchkit::FlowFieldView zero_flow_view{
            zero_flow.data(), 480, 48, 960};
        const panostitchkit::MaskView full_mask_view{
            full_mask.data(), 480, 48, 480};
        panostitchkit::DjiDynamicSeamFinder product_finder;
        auto product_identity = product_finder.compute(
            zero_flow_view, zero_flow_view,
            full_mask_view, full_mask_view);
        CHECK(product_identity.ok());
        if (product_identity) {
            CHECK(product_identity.value().seam_y ==
                  std::vector<std::int32_t>(120, 23));
            CHECK(near(product_identity.value().cost[0], 1000000.0));
            CHECK(near(product_identity.value().cost[120], 1000000.0));
            CHECK(near(product_identity.value().cost[17 * 120],
                       1.003166676, 1.0e-7));
            CHECK(near(product_identity.value().cost[18 * 120],
                       1.003166676, 1.0e-7));
            CHECK(near(product_identity.value().cost[34 * 120],
                       1000000.0));
            CHECK(near(product_identity.value().cost[35 * 120],
                       1000000.0));
        }
    }

    const std::vector<float> cost = {
        0.0F, 100.0F, 100.0F, 100.0F,
        1.0F,   0.0F,   0.0F,   0.0F,
        100.0F, 100.0F, 100.0F, 100.0F,
    };
    auto seam = panostitchkit::findDjiHorizontalSeam(cost, 4, 3, 0.1F);
    CHECK(seam.ok());
    if (seam) {
        CHECK(seam.value() == std::vector<std::int32_t>({0, 1, 1, 1}));
    }
    auto upscaled = panostitchkit::upscaleDjiSeamYPrecise(
        std::vector<std::int32_t>({0, 2}), 2, 4, 4, 8);
    CHECK(upscaled.ok());
    if (upscaled) {
        CHECK(upscaled.value() ==
              std::vector<std::int32_t>({1, 2, 4, 5}));
    }

    panostitchkit::DynamicSeamOptions options;
    options.crop_y0 = 0;
    options.crop_y1 = 5;
    options.seam_width = 6;
    options.seam_height = 5;
    panostitchkit::DjiDynamicSeamFinder finder(options);
    std::vector<float> flow(6 * 5 * 2, 0.0F);
    std::vector<std::uint8_t> mask(6 * 5, 255);
    panostitchkit::FlowFieldView flow_view{
        flow.data(), 6, 5, 12};
    panostitchkit::MaskView mask_view{
        mask.data(), 6, 5, 6};
    auto dynamic = finder.compute(flow_view, flow_view, mask_view, mask_view);
    CHECK(dynamic.ok());
    if (dynamic) {
        CHECK(dynamic.value().seam_y.size() == 6);
        CHECK(dynamic.value().cost.size() == 30);
        CHECK(dynamic.value().cost_width == 6);
        CHECK(dynamic.value().cost_height == 5);
        CHECK(dynamic.value().seam_y ==
              std::vector<std::int32_t>({2, 2, 2, 2, 2, 2}));
        CHECK(finder.previousSmallSeam() == dynamic.value().seam_y);
    }
    finder.resetTemporalState();
    CHECK(finder.previousSmallSeam().empty());
}

void testExposureCompensation() {
    const panostitchkit::DjiYCrCb100 red =
        panostitchkit::djiRgbToYCrCb100(1.0F, 0.0F, 0.0F);
    CHECK(near(red.y, 29.9, 1.0e-4));
    CHECK(near(red.cr, 99.9813, 1.0e-3));
    CHECK(near(red.cb, 33.1364, 1.0e-3));
    const std::array<float, 3> red_round_trip =
        panostitchkit::djiYCrCb100ToRgb(red);
    CHECK(near(red_round_trip[0], 1.0, 2.0e-6));
    CHECK(near(red_round_trip[1], 0.0, 2.0e-6));
    CHECK(near(red_round_trip[2], 0.0, 2.0e-6));

    panostitchkit::DjiExposureSceneMetrics scene;
    scene.cosine_similarity = 0.8F;
    scene.peak_mass = 0.8F;
    scene.spread_mass = 0.2F;
    const auto adjusted =
        panostitchkit::djiAdjustExposureSolveWeights(scene);
    // 数值采自 DualStitcher arm64 的 adjustGainFactors 例程。
    CHECK(near(adjusted.y.overlap_match, 0.943763733, 2.0e-6));
    CHECK(near(adjusted.y.unity_regularization, 112.561501, 2.0e-5));
    CHECK(near(adjusted.cr.overlap_match, 0.161823556, 2.0e-6));
    CHECK(near(adjusted.cb.overlap_match, 0.184139058, 2.0e-6));
    scene.valid = 2;
    const auto conservative =
        panostitchkit::djiAdjustExposureSolveWeights(scene);
    CHECK(near(conservative.y.overlap_match, 0.1));
    CHECK(near(conservative.y.unity_regularization, 120.0));

    const panostitchkit::DjiExposureChannelGainPair solved =
        panostitchkit::djiSolveExposureChannelGains(
            {{10.0F, 8.0F, 8.0F, 10.0F}}, 50.0F, 49.0F,
            {0.1F, 120.0F});
    // 数值采自 calcGains 后续自适应亮度夹取之前。
    CHECK(near(solved.upper, 0.992001295, 2.0e-6));
    CHECK(near(solved.lower, 1.007838726, 2.0e-6));
    const auto gray_bounds =
        panostitchkit::djiExposureLuminanceGainBounds(0.5F);
    // 数值采自 calcGains 建立边界后立即读取的 v17。
    CHECK(near(gray_bounds.minimum, 0.827551186, 2.0e-6));
    CHECK(near(gray_bounds.maximum, 1.194431067, 2.0e-6));

    panostitchkit::DjiExposureColumnStatistics solve_column;
    solve_column.sample_count = {{10, 8, 8, 10}};
    solve_column.sum_y = {{5.0F, 4.0F, 3.2F, 4.0F}};
    solve_column.sum_cr = {{5.0F, 4.0F, 4.0F, 5.0F}};
    solve_column.sum_cb = solve_column.sum_cr;
    auto block_statistics =
        panostitchkit::aggregateDjiExposureBlockStatistics(
            {solve_column}, {1});
    CHECK(block_statistics.ok());
    if (block_statistics) {
        const auto initial =
            panostitchkit::djiSolveInitialExposureBlockGains(
                block_statistics.value().front(),
                {{0.1F, 120.0F}, {0.1F, 120.0F}, {0.1F, 120.0F}},
                0.5F, 0.5F);
        CHECK(near(initial.upper.y_gain, 0.908256888, 2.0e-6));
        CHECK(near(initial.lower.y_gain, 1.073394537, 2.0e-6));
        CHECK(near(initial.upper.cr_gain, 1.0));
        CHECK(near(initial.lower.cb_gain, 1.0));

        panostitchkit::DjiExposureAnalyzedBlock gain_analysis;
        gain_analysis.mean_upper = 0.5F;
        gain_analysis.mean_lower = 0.5F;
        gain_analysis.invalid_pair_fraction = 0.1F;
        gain_analysis.mean_overlap_ratio = 0.5F;
        gain_analysis.histogram.cosine_similarity = 0.9F;
        gain_analysis.histogram.peak_mass = 0.95F;
        gain_analysis.histogram.spread_mass = 0.05F;
        gain_analysis.state = 1;
        const auto solved_block =
            panostitchkit::djiSolveExposureBlockGains(
                block_statistics.value().front(),
                {{0.1F, 120.0F}, {0.1F, 120.0F}, {0.1F, 120.0F}},
                gain_analysis);
        // 数值采自完整 arm64 calcGains 状态机之后。
        CHECK(solved_block.state == 1);
        CHECK(near(solved_block.gains.upper.y_gain,
                   0.882866442, 2.0e-6));
        CHECK(near(solved_block.gains.lower.y_gain,
                   1.099670529, 2.0e-6));
        CHECK(near(solved_block.gains.upper.cr_gain, 1.0));
        CHECK(near(solved_block.gains.lower.cb_gain, 1.0));

        gain_analysis.state = 4;
        panostitchkit::DjiExposureBlockGains previous;
        previous.upper.y_gain = 0.8F;
        previous.lower.y_gain = 1.2F;
        previous.upper.cr_gain = 0.7F;
        previous.lower.cr_gain = 1.3F;
        previous.upper.cb_gain = 0.6F;
        previous.lower.cb_gain = 1.4F;
        const auto saturated =
            panostitchkit::djiSolveExposureBlockGains(
                block_statistics.value().front(),
                {{0.1F, 120.0F}, {0.1F, 120.0F}, {0.1F, 120.0F}},
                gain_analysis, previous);
        CHECK(saturated.state == 4);
        CHECK(near(saturated.gains.upper.y_gain, 0.95, 2.0e-6));
        CHECK(near(saturated.gains.lower.y_gain, 1.05, 2.0e-6));
        CHECK(near(saturated.gains.upper.cr_gain, 1.0));
        CHECK(near(saturated.gains.lower.cb_gain, 1.0));

        gain_analysis.state = 1;
        gain_analysis.histogram.cosine_similarity = 0.2F;
        gain_analysis.histogram.peak_mass = 0.5F;
        gain_analysis.histogram.spread_mass = 0.4F;
        gain_analysis.invalid_pair_fraction = 0.2F;
        gain_analysis.mean_overlap_ratio = 0.8F;
        const auto rejected =
            panostitchkit::djiSolveExposureBlockGains(
                block_statistics.value().front(),
                {{0.1F, 120.0F}, {0.1F, 120.0F}, {0.1F, 120.0F}},
                gain_analysis);
        CHECK(rejected.state == 0);
        CHECK(near(rejected.gains.upper.y_gain, 1.0));
        CHECK(near(rejected.gains.lower.y_gain, 1.0));
    }

    std::vector<panostitchkit::DjiExposureBlockGains> invalid_gains(8);
    panostitchkit::DjiExposureBlockAnalysis invalid_analysis;
    invalid_analysis.filtered_upper_curve.assign(80, 0.0F);
    invalid_analysis.filtered_lower_curve.assign(80, 0.0F);
    invalid_analysis.layout.block_center_columns = {
        5, 15, 25, 35, 45, 55, 65, 75};
    invalid_analysis.secondary_valid.assign(8, 1);
    invalid_analysis.blocks.resize(8);
    const std::array<std::int32_t, 8> invalid_states{{
        0, 1, 0, 2, 3, 4, 1, 0}};
    const std::array<float, 8> invalid_fractions{{
        0.9F, 0.1F, 0.95F, 0.5F,
        0.2F, 0.91F, 0.1F, 0.85F}};
    const std::array<std::size_t, 8> invalid_upper_bins{{
        3, 4, 6, 8, 10, 12, 13, 16}};
    const std::array<std::size_t, 8> invalid_lower_bins{{
        4, 5, 7, 9, 11, 13, 14, 17}};
    for (std::size_t index = 0; index < invalid_gains.size(); ++index) {
        invalid_gains[index].upper = {
            0.72F + 0.07F * static_cast<float>(index),
            1.0F, 1.0F,
            0.12F + 0.08F * static_cast<float>(index)};
        invalid_gains[index].lower = {
            1.28F - 0.055F * static_cast<float>(index),
            1.0F, 1.0F,
            0.84F - 0.065F * static_cast<float>(index)};
        auto& block = invalid_analysis.blocks[index];
        block.state = invalid_states[index];
        block.invalid_pair_fraction = invalid_fractions[index];
        block.upper_histogram[invalid_upper_bins[index]] = 1;
        block.lower_histogram[invalid_lower_bins[index]] = 1;
    }
    const auto invalid_interpolation =
        panostitchkit::interpolateDjiInvalidExposureGains(
            invalid_gains, invalid_analysis);
    CHECK(invalid_interpolation.ok());
    // Oracle 数值覆盖直接替换、0.45/0.85/0.75 状态保留、环形端点修复，
    // 以及 Studio 跨缓冲区均值插值行为。
    CHECK(near(invalid_gains[0].upper.y_gain,
               0.912499964, 2.0e-6));
    CHECK(near(invalid_gains[2].upper.y_gain,
               0.884229124, 2.0e-6));
    CHECK(near(invalid_gains[3].lower.y_gain,
               1.098751187, 2.0e-6));
    CHECK(near(invalid_gains[4].upper.y_gain,
               0.999848545, 2.0e-6));
    CHECK(near(invalid_gains[5].lower.y_gain,
               1.002818346, 2.0e-6));
    CHECK(near(invalid_gains[7].lower.y_gain,
               1.046249986, 2.0e-6));
    CHECK(near(invalid_gains[2].upper.mean_gray,
               0.278204501, 2.0e-6));
    CHECK(near(invalid_gains[2].lower.mean_gray,
               0.709669113, 2.0e-6));
    CHECK(near(invalid_gains[5].upper.mean_gray,
               0.532308340, 2.0e-6));
    CHECK(near(invalid_gains[5].lower.mean_gray,
               0.515650809, 2.0e-6));
    CHECK(near(invalid_analysis.blocks[5].mean_lower,
               invalid_gains[5].lower.mean_gray));

    std::vector<panostitchkit::DjiExposureBlockGains> outlier_gains(16);
    panostitchkit::DjiExposureBlockAnalysis outlier_analysis;
    outlier_analysis.blocks.resize(outlier_gains.size());
    for (std::size_t index = 0; index < outlier_gains.size(); ++index) {
        outlier_gains[index].upper = {
            1.0F + 0.01F * static_cast<float>(
                static_cast<std::int32_t>(index % 3) - 1),
            1.0F + 0.005F * static_cast<float>(
                static_cast<std::int32_t>(index % 4) - 2),
            1.0F - 0.004F * static_cast<float>(
                static_cast<std::int32_t>(index % 5) - 2),
            0.0F};
        outlier_gains[index].lower = {
            1.0F - 0.008F * static_cast<float>(
                static_cast<std::int32_t>(index % 4) - 2),
            1.0F - 0.006F * static_cast<float>(
                static_cast<std::int32_t>(index % 3) - 1),
            1.0F + 0.005F * static_cast<float>(
                static_cast<std::int32_t>(index % 5) - 2),
            0.0F};
        outlier_analysis.blocks[index].strong_overlap = index >= 8 ? 1 : 0;
        outlier_analysis.blocks[index].state = 1;
    }
    outlier_analysis.blocks[3].state = 0;
    outlier_gains[5].upper = {1.35F, 1.2F, 0.75F, 0.0F};
    outlier_gains[5].lower = {0.7F, 0.78F, 1.25F, 0.0F};
    outlier_gains[11].upper = {0.72F, 0.8F, 1.23F, 0.0F};
    outlier_gains[11].lower = {1.3F, 1.22F, 0.76F, 0.0F};
    const auto outlier_status =
        panostitchkit::deleteDjiExposureGainOutliers(
            outlier_gains, outlier_analysis);
    CHECK(outlier_status.ok());
    // 弱重叠块：六个邻居和 0.98 修正。
    CHECK(near(outlier_gains[5].upper.y_gain,
               1.026920676, 2.0e-6));
    CHECK(near(outlier_gains[5].upper.cr_gain,
               1.010416150, 2.0e-6));
    CHECK(near(outlier_gains[5].upper.cb_gain,
               0.987459898, 2.0e-6));
    CHECK(near(outlier_gains[5].lower.y_gain,
               0.973984420, 2.0e-6));
    CHECK(near(outlier_gains[5].lower.cb_gain,
               1.012678027, 2.0e-6));
    // 强重叠块：四个邻居和 0.9 修正。
    CHECK(near(outlier_gains[11].upper.y_gain,
               0.958350956, 2.0e-6));
    CHECK(near(outlier_gains[11].upper.cr_gain,
               0.975178123, 2.0e-6));
    CHECK(near(outlier_gains[11].lower.y_gain,
               1.046613574, 2.0e-6));
    CHECK(near(outlier_gains[11].lower.cb_gain,
               0.972075105, 2.0e-6));
    // 即使邻居含异常值，状态 0 的块也会被跳过。
    CHECK(near(outlier_gains[3].upper.y_gain, 0.99F));
    CHECK(near(outlier_gains[3].lower.cr_gain, 1.006F));

    std::vector<panostitchkit::DjiExposureBlockGains> temporal_gains(6);
    panostitchkit::DjiExposureBlockAnalysis temporal_analysis;
    temporal_analysis.blocks.resize(temporal_gains.size());
    panostitchkit::DjiExposureTemporalState temporal_state;
    for (std::size_t index = 0; index < temporal_gains.size(); ++index) {
        temporal_gains[index].upper = {
            0.8F + 0.03F * static_cast<float>(index),
            0.9F + 0.01F * static_cast<float>(index),
            1.1F - 0.01F * static_cast<float>(index), 0.0F};
        temporal_gains[index].lower = {
            1.2F - 0.03F * static_cast<float>(index),
            1.1F - 0.01F * static_cast<float>(index),
            0.9F + 0.01F * static_cast<float>(index), 0.0F};
        auto& block = temporal_analysis.blocks[index];
        block.strong_overlap = index % 2 == 0 ? 0 : 1;
        block.histogram.peak_mass = 0.9F;
        block.state = 1;
        block.upper_histogram[3 + index] = 1;
        block.lower_histogram[3 + index] = 1;
    }
    const auto first_temporal =
        panostitchkit::smoothDjiExposureTemporalGains(
            temporal_gains, temporal_analysis, temporal_state);
    CHECK(first_temporal.ok());
    CHECK(near(temporal_gains[0].upper.y_gain, 0.8F));

    temporal_state.initialized = true;
    temporal_state.previous_gains.resize(6);
    temporal_state.filtered_upper_histograms.resize(6);
    temporal_state.filtered_lower_histograms.resize(6);
    temporal_state.previous_block_states.assign(6, 1);
    for (std::size_t index = 0; index < 6; ++index) {
        temporal_state.previous_gains[index].upper = {
            0.9F + 0.02F * static_cast<float>(index),
            0.95F + 0.01F * static_cast<float>(index),
            1.05F - 0.005F * static_cast<float>(index), 0.0F};
        temporal_state.previous_gains[index].lower = {
            1.1F - 0.02F * static_cast<float>(index),
            1.05F - 0.005F * static_cast<float>(index),
            0.95F + 0.006F * static_cast<float>(index), 0.0F};
        temporal_state.filtered_upper_histograms[index][3 + index] = 1.0F;
        temporal_state.filtered_lower_histograms[index][3 + index] = 1.0F;
    }
    const auto matched_temporal =
        panostitchkit::smoothDjiExposureTemporalGains(
            temporal_gains, temporal_analysis, temporal_state);
    CHECK(matched_temporal.ok());
    // 候选相等时保留最先访问的历史块（i-1），与已恢复的候选循环开区间
    // 上界一致。
    CHECK(near(temporal_gains[0].upper.y_gain,
               0.870000005, 2.0e-6));
    CHECK(near(temporal_gains[0].upper.cr_gain,
               0.917499959, 2.0e-6));
    CHECK(near(temporal_gains[1].upper.y_gain,
               0.878999949, 2.0e-6));
    CHECK(near(temporal_gains[1].lower.cb_gain,
               0.924000025, 2.0e-6));
    CHECK(near(temporal_gains[5].lower.y_gain,
               1.028999925, 2.0e-6));

    // 上图或下图直方图匹配失败时，以恰好 0.5 的权重使用同索引上一帧 Y，
    // 两个色度通道保持不变。
    std::vector<panostitchkit::DjiExposureBlockGains> fallback_gains(6);
    for (std::size_t index = 0; index < fallback_gains.size(); ++index) {
        fallback_gains[index].upper = {
            0.8F + 0.03F * static_cast<float>(index),
            0.9F + 0.01F * static_cast<float>(index),
            1.1F - 0.01F * static_cast<float>(index), 0.0F};
        fallback_gains[index].lower = {
            1.2F - 0.03F * static_cast<float>(index),
            1.1F - 0.01F * static_cast<float>(index),
            0.9F + 0.01F * static_cast<float>(index), 0.0F};
    }
    temporal_state.filtered_upper_histograms[2].fill(0.0F);
    temporal_state.filtered_upper_histograms[3].fill(0.0F);
    temporal_state.filtered_lower_histograms[2].fill(0.0F);
    temporal_state.filtered_lower_histograms[3].fill(0.0F);
    const auto fallback_temporal =
        panostitchkit::smoothDjiExposureTemporalGains(
            fallback_gains, temporal_analysis, temporal_state);
    CHECK(fallback_temporal.ok());
    CHECK(near(fallback_gains[3].upper.y_gain,
               0.924999952, 2.0e-6));
    CHECK(near(fallback_gains[3].lower.y_gain,
               1.075000048, 2.0e-6));
    CHECK(near(fallback_gains[3].upper.cr_gain, 0.93F));
    CHECK(near(fallback_gains[3].lower.cb_gain, 0.93F));

    panostitchkit::DjiExposureTemporalState refreshed_state;
    const auto initial_refresh =
        panostitchkit::refreshDjiExposureTemporalState(
            refreshed_state, fallback_gains, temporal_analysis);
    CHECK(initial_refresh.ok());
    CHECK(refreshed_state.initialized);
    CHECK(near(refreshed_state.filtered_upper_histograms[0][3], 1.0F));
    CHECK(refreshed_state.previous_block_states[0] == 1);
    temporal_analysis.blocks[0].upper_histogram.fill(0);
    temporal_analysis.blocks[0].upper_histogram[4] = 1;
    temporal_analysis.blocks[0].state = 3;
    fallback_gains[0].upper.y_gain = 1.23F;
    const auto later_refresh =
        panostitchkit::refreshDjiExposureTemporalState(
            refreshed_state, fallback_gains, temporal_analysis);
    CHECK(later_refresh.ok());
    CHECK(near(refreshed_state.filtered_upper_histograms[0][3], 0.75F));
    CHECK(near(refreshed_state.filtered_upper_histograms[0][4], 0.25F));
    CHECK(near(refreshed_state.previous_gains[0].upper.y_gain, 1.23F));
    CHECK(refreshed_state.previous_block_states[0] == 3);

    std::vector<panostitchkit::DjiExposureBlockGains> smooth_gains(6);
    for (std::size_t index = 0; index < smooth_gains.size(); ++index) {
        smooth_gains[index].upper.y_gain =
            0.8F + 0.04F * static_cast<float>(index);
        smooth_gains[index].upper.cr_gain =
            0.9F + 0.02F * static_cast<float>(index);
        smooth_gains[index].upper.cb_gain =
            1.1F - 0.01F * static_cast<float>(index);
        smooth_gains[index].upper.mean_gray =
            0.2F + 0.1F * static_cast<float>(index);
        smooth_gains[index].lower.y_gain =
            1.2F - 0.03F * static_cast<float>(index);
        smooth_gains[index].lower.cr_gain =
            1.1F - 0.01F * static_cast<float>(index);
        smooth_gains[index].lower.cb_gain =
            0.9F + 0.02F * static_cast<float>(index);
        smooth_gains[index].lower.mean_gray =
            0.8F - 0.08F * static_cast<float>(index);
    }
    const auto smooth_status =
        panostitchkit::smoothDjiExposureBlockYChannel(
            smooth_gains, {0, 0, 0, 1, 1, 1});
    CHECK(smooth_status.ok());
    CHECK(near(smooth_gains[0].upper.y_gain,
               0.892562091, 2.0e-6));
    CHECK(near(smooth_gains[3].upper.y_gain,
               0.913214564, 2.0e-6));
    CHECK(near(smooth_gains[5].lower.y_gain,
               1.114539266, 2.0e-6));
    CHECK(near(smooth_gains[0].upper.mean_gray,
               0.409350812, 2.0e-6));
    CHECK(near(smooth_gains[4].lower.mean_gray,
               0.519172788, 2.0e-6));
    CHECK(near(smooth_gains.front().upper.cr_gain, 1.0));
    CHECK(near(smooth_gains.back().lower.cb_gain, 1.0));

    // 数值采自 DualStitcher 的 extendGains 与 smoothExtendedGains。该夹具
    // 刻意同时跨越状态/分段转换和环形末尾到开头边界。
    std::vector<panostitchkit::DjiExposureBlockGains> extended_blocks(4);
    const std::array<std::array<float, 4>, 4> extended_upper{{
        {{0.8F, 0.9F, 1.1F, 0.2F}},
        {{0.9F, 1.0F, 1.0F, 0.5F}},
        {{1.1F, 1.1F, 0.9F, 0.8F}},
        {{1.0F, 1.0F, 1.0F, 0.4F}},
    }};
    const std::array<std::array<float, 4>, 4> extended_lower{{
        {{1.2F, 1.1F, 0.9F, 0.8F}},
        {{1.1F, 1.0F, 1.0F, 0.5F}},
        {{0.9F, 0.9F, 1.1F, 0.2F}},
        {{1.0F, 1.0F, 1.0F, 0.6F}},
    }};
    for (std::size_t index = 0; index < extended_blocks.size(); ++index) {
        extended_blocks[index].upper = {
            extended_upper[index][0], extended_upper[index][1],
            extended_upper[index][2], extended_upper[index][3]};
        extended_blocks[index].lower = {
            extended_lower[index][0], extended_lower[index][1],
            extended_lower[index][2], extended_lower[index][3]};
    }
    const std::vector<float> upper_curve{
        0.0F, 32.0F, 64.0F, 96.0F,
        128.0F, 160.0F, 192.0F, 224.0F};
    const std::vector<float> lower_curve{
        224.0F, 192.0F, 160.0F, 128.0F,
        96.0F, 64.0F, 32.0F, 0.0F};
    auto extended = panostitchkit::extendDjiExposureBlockGains(
        extended_blocks, {2, 4, 6, 8},
        upper_curve, lower_curve, 13);
    CHECK(extended.ok());
    if (extended) {
        CHECK(near(extended.value().upper[0].mean_gray,
                   0.180000007, 2.0e-6));
        CHECK(near(extended.value().upper[3].mean_gray,
                   0.470754147, 2.0e-6));
        CHECK(near(extended.value().upper[12].mean_gray,
                   0.430950224, 2.0e-6));
        CHECK(near(extended.value().lower[0].mean_gray,
                   0.807843149, 2.0e-6));

        panostitchkit::DjiExposureBlockAnalysis smoothing_analysis;
        smoothing_analysis.filtered_upper_curve = upper_curve;
        smoothing_analysis.filtered_lower_curve = lower_curve;
        smoothing_analysis.layout.block_end_columns = {2, 4, 6, 8};
        smoothing_analysis.layout.boundary_segment = {0, 0, 1, 1};
        smoothing_analysis.blocks.resize(4);
        const std::array<std::int32_t, 4> strong{{1, 1, 0, 0}};
        const std::array<std::int32_t, 4> states{{1, 1, 2, 2}};
        const std::array<float, 4> overlap{{0.8F, 0.8F, 0.5F, 0.5F}};
        for (std::size_t index = 0;
             index < smoothing_analysis.blocks.size(); ++index) {
            smoothing_analysis.blocks[index].strong_overlap = strong[index];
            smoothing_analysis.blocks[index].state = states[index];
            smoothing_analysis.blocks[index].mean_overlap_ratio =
                overlap[index];
        }
        const auto extended_smoothing =
            panostitchkit::smoothDjiExposureExtendedGains(
                extended.value(), smoothing_analysis);
        CHECK(extended_smoothing.ok());
        CHECK(near(extended.value().upper[0].y_gain,
                   0.934005022, 2.0e-6));
        CHECK(near(extended.value().upper[0].mean_gray,
                   0.376892924, 2.0e-6));
        CHECK(near(extended.value().upper[12].cb_gain,
                   1.044600487, 2.0e-6));
        CHECK(near(extended.value().upper[12].mean_gray,
                   0.328519344, 2.0e-6));
        CHECK(near(extended.value().lower[0].y_gain,
                   1.065994978, 2.0e-6));
        CHECK(near(extended.value().lower[12].cr_gain,
                   1.044600487, 2.0e-6));
        CHECK(near(extended.value().lower[12].mean_gray,
                   0.659323812, 2.0e-6));
    }

    std::array<std::int32_t, 24> upper_histogram{};
    std::array<std::int32_t, 24> lower_histogram{};
    upper_histogram[0] = 100;
    lower_histogram[23] = 100;
    const auto separated_histograms =
        panostitchkit::djiAnalyzeExposureHistograms(
            upper_histogram, lower_histogram);
    CHECK(near(separated_histograms.cosine_similarity,
               0.499994993, 2.0e-6));
    CHECK(near(separated_histograms.peak_mass, 1.0));
    CHECK(near(separated_histograms.spread_mass, 0.0));
    CHECK(separated_histograms.upper_peak_bin == 1);
    CHECK(separated_histograms.lower_peak_bin == 22);
    upper_histogram.fill(0);
    lower_histogram.fill(0);
    upper_histogram[5] = 100;
    lower_histogram[7] = 100;
    const auto nearby_histograms =
        panostitchkit::djiAnalyzeExposureHistograms(
            upper_histogram, lower_histogram);
    CHECK(near(nearby_histograms.cosine_similarity,
               0.916657448, 2.0e-6));

    // 这是 filterCurve -> searchBoundary -> updateIdxEndBuf ->
    // searchValidArea 的小型 oracle 夹具；递归无效比例采自 DualStitcher
    // arm64 实现。
    panostitchkit::DjiExposureHistogramPrepass block_prepass;
    block_prepass.width = 8;
    block_prepass.height = 8;
    block_prepass.mask_row_stride = 8;
    block_prepass.comparison_mask.assign(64, 255);
    block_prepass.columns.resize(8);
    const std::array<float, 8> curve{{0, 0, 0, 1, 1, 1, 0, 0}};
    const std::array<std::int32_t, 8> valid_pairs{{8, 8, 6, 5, 8, 2, 8, 8}};
    for (std::size_t column_index = 0; column_index < 8; ++column_index) {
        auto& column = block_prepass.columns[column_index];
        column.upper_valid_height = 8;
        column.lower_valid_height = 8;
        column.valid_pair_count = valid_pairs[column_index];
        column.gray_info = {{curve[column_index] / 255.0F,
                             1.0F,
                             curve[column_index] / 255.0F,
                             1.0F}};
        column.upper_histogram[12] = 1;
        column.lower_histogram[12] = 1;
    }
    panostitchkit::DjiExposureBlockAnalysisOptions block_options;
    block_options.block_count = 4;
    block_options.curve_filter_alpha = 0.5F;
    auto block_analysis =
        panostitchkit::computeDjiExposureBlockAnalysis(
            block_prepass, block_options);
    CHECK(block_analysis.ok());
    if (block_analysis) {
        const auto& analysis = block_analysis.value();
        CHECK(analysis.boundary_columns.empty());
        CHECK(analysis.layout.block_end_columns ==
              std::vector<std::int32_t>({2, 4, 6, 8}));
        CHECK(analysis.layout.column_to_block ==
              std::vector<std::int32_t>({0, 0, 1, 1, 2, 2, 3, 3}));
        CHECK(near(analysis.blocks[0].invalid_pair_fraction, 0.0, 2.0e-6));
        CHECK(near(analysis.blocks[1].invalid_pair_fraction,
                   0.312495947, 2.0e-6));
        CHECK(near(analysis.blocks[2].invalid_pair_fraction,
                   0.531243086, 2.0e-6));
        CHECK(near(analysis.blocks[3].invalid_pair_fraction,
                   0.265621424, 2.0e-6));
        CHECK(analysis.blocks[0].state == 2);
        CHECK(analysis.blocks[1].state == 3);
        CHECK(analysis.blocks[2].state == 3);
        CHECK(analysis.blocks[3].state == 2);
    }
    block_options.curve_filter_alpha = 0.0F;
    auto boundary_analysis =
        panostitchkit::computeDjiExposureBlockAnalysis(
            block_prepass, block_options);
    CHECK(boundary_analysis.ok());
    if (boundary_analysis) {
        const auto& analysis = boundary_analysis.value();
        CHECK(analysis.boundary_columns ==
              std::vector<std::int32_t>({2, 5}));
        CHECK(analysis.layout.block_end_columns ==
              std::vector<std::int32_t>({2, 4, 5, 8}));
        CHECK(analysis.layout.block_center_columns ==
              std::vector<std::int32_t>({1, 3, 4, 7}));
        CHECK(analysis.layout.column_to_block ==
              std::vector<std::int32_t>({0, 0, 1, 1, 2, 3, 3, 3}));
    }

    auto upper_result = panostitchkit::Image::allocate(
        1, 10, panostitchkit::PixelFormat::rgba8);
    auto lower_result = panostitchkit::Image::allocate(
        1, 10, panostitchkit::PixelFormat::rgba8);
    CHECK(upper_result.ok());
    CHECK(lower_result.ok());
    if (!upper_result || !lower_result) {
        return;
    }
    auto upper = std::move(upper_result).value();
    auto lower = std::move(lower_result).value();
    for (std::size_t y = 0; y < 10; ++y) {
        upper.pixels[y * 4] = 255;
        upper.pixels[y * 4 + 1] = 255;
        upper.pixels[y * 4 + 2] = 255;
        upper.pixels[y * 4 + 3] = 255;
        lower.pixels[y * 4] = 0;
        lower.pixels[y * 4 + 1] = 0;
        lower.pixels[y * 4 + 2] = 0;
        lower.pixels[y * 4 + 3] = 255;
    }
    std::vector<std::uint8_t> mask(10, 255);
    panostitchkit::MaskView mask_view{mask.data(), 1, 10, 1};
    panostitchkit::DjiExposureStatisticsOptions statistics_options;
    statistics_options.upper_valid_height = {10};
    statistics_options.lower_valid_height = {10};
    auto statistics = panostitchkit::computeDjiExposureColumnStatistics(
        upper.view(), lower.view(), mask_view, statistics_options);
    CHECK(statistics.ok());
    if (statistics) {
        const auto& column = statistics.value().front();
        const std::array<std::int32_t, 4> expected_counts{{10, 2, 2, 10}};
        CHECK(column.sample_count == expected_counts);
        CHECK(near(column.sum_y[0], 10.0));
        CHECK(near(column.sum_y[1], 2.0));
        CHECK(near(column.sum_y[2], 0.0));
        CHECK(near(column.sum_y[3], 0.0));
        CHECK(near(column.sum_cr[0], 5.0));
        CHECK(near(column.sum_cr[1], 1.0));
        CHECK(near(column.sum_cr[2], 1.0));
        CHECK(near(column.sum_cr[3], 5.0));
        CHECK(near(column.sum_cb[0], 5.0));
        CHECK(near(column.sum_cb[3], 5.0));
    }
    const auto histogram_prepass =
        panostitchkit::computeDjiExposureHistogramPrepass(
            upper.view(), lower.view());
    CHECK(histogram_prepass.ok());
    if (histogram_prepass) {
        const auto& column = histogram_prepass.value().columns.front();
        CHECK(column.upper_valid_height == 10);
        CHECK(column.lower_valid_height == 10);
        CHECK(column.valid_pair_count == 0);
        CHECK(column.upper_histogram[23] == 10);
        CHECK(column.lower_histogram[0] == 10);
        CHECK(std::all_of(
            histogram_prepass.value().comparison_mask.begin(),
            histogram_prepass.value().comparison_mask.end(),
            [](std::uint8_t value) { return value == 0; }));
    }

    panostitchkit::DjiExposureGainField identity;
    identity.upper.resize(1);
    identity.lower.resize(1);
    auto compensated = panostitchkit::applyDjiExposureCompensation(
        upper.view(), lower.view(), identity);
    CHECK(compensated.ok());
    if (compensated) {
        CHECK(compensated.value().upper.pixels == upper.pixels);
        CHECK(compensated.value().lower.pixels == lower.pixels);
    }

    identity.upper.front().y_gain = 0.5F;
    identity.upper_vertical_alpha.assign(10, 0.0F);
    auto zero_mix = panostitchkit::applyDjiExposureCompensation(
        upper.view(), lower.view(), identity);
    CHECK(zero_mix.ok());
    if (zero_mix) {
        CHECK(zero_mix.value().upper.pixels == upper.pixels);
    }

    lower.pixels[3] = 0;
    identity.device_type = 1;
    auto cleared = panostitchkit::applyDjiExposureCompensation(
        upper.view(), lower.view(), identity);
    CHECK(cleared.ok());
    if (cleared) {
        CHECK(cleared.value().lower.pixels[0] == 0);
        CHECK(cleared.value().lower.pixels[1] == 0);
        CHECK(cleared.value().lower.pixels[2] == 0);
        CHECK(cleared.value().lower.pixels[3] == 0);
    }
}

void testSunGlareOracle() {
    const auto run_case = [](
        panostitchkit::PixelFormat format,
        bool low_level,
        std::uint64_t expected_upper,
        std::uint64_t expected_lower,
        std::uint64_t expected_gamma) {
        auto upper = makeSunGlarePattern(512, 320, format, false);
        auto lower = makeSunGlarePattern(512, 320, format, true);
        auto upper_low = makeSunGlarePattern(128, 64, format, false);
        auto lower_low = makeSunGlarePattern(128, 64, format, true);
        panostitchkit::SunGlareOptions options;
        options.low_level = low_level;
        panostitchkit::SunGlarePass pass(options);
        auto rendered = pass.render(
            upper.view(), lower.view(), upper_low.view(), lower_low.view(),
            128, 64);
        CHECK(rendered.ok());
        if (!rendered) {
            return;
        }
        CHECK(pass.initialized());
        CHECK(fnv1a64(rendered.value().upper.pixels) == expected_upper);
        CHECK(fnv1a64(rendered.value().lower.pixels) == expected_lower);
        CHECK(fnv1a64(rendered.value().gamma.pixels) == expected_gamma);

        // 产品只在首帧分配资源；参考实现以显式错误固定同一几何约束。
        auto changed_geometry = pass.render(
            upper.view(), lower.view(), upper_low.view(), lower_low.view(),
            128, 68);
        CHECK(!changed_geometry.ok());
        pass.reset();
        CHECK(!pass.initialized());
    };

    run_case(panostitchkit::PixelFormat::rgba8,
             false,
             UINT64_C(0x575e625549f24a13),
             UINT64_C(0xb058fc920f157464),
             UINT64_C(0x27fded53d4479f25));
    run_case(panostitchkit::PixelFormat::bgra8,
             false,
             UINT64_C(0x7d5c8efcad45ea9c),
             UINT64_C(0xe3658aed70377345),
             UINT64_C(0x2a9032476c491105));
    run_case(panostitchkit::PixelFormat::rgba8,
             true,
             UINT64_C(0x3b071d23624cc618),
             UINT64_C(0xfa18f4bcee2468b9),
             UINT64_C(0x8c9ac5f2a4cd1945));
}

void testPisFlowAbSunGlareOracle() {
    auto upper_result = panostitchkit::Image::allocate(
        128, 16, panostitchkit::PixelFormat::rgba8);
    auto lower_result = panostitchkit::Image::allocate(
        128, 16, panostitchkit::PixelFormat::rgba8);
    auto gamma_result = panostitchkit::Image::allocate(
        128, 64, panostitchkit::PixelFormat::rgba8);
    CHECK(upper_result.ok());
    CHECK(lower_result.ok());
    CHECK(gamma_result.ok());
    if (!upper_result || !lower_result || !gamma_result) {
        return;
    }
    auto upper = std::move(upper_result).value();
    auto lower = std::move(lower_result).value();
    auto gamma = std::move(gamma_result).value();
    for (std::size_t y = 0; y < 16; ++y) {
        for (std::size_t x = 0; x < 128; ++x) {
            const std::size_t offset = y * upper.row_stride + x * 4U;
            upper.pixels[offset] = static_cast<std::uint8_t>(
                std::min<std::size_t>(255U,
                    168U + (x * 17U + y * 5U) % 83U));
            upper.pixels[offset + 1U] = static_cast<std::uint8_t>(
                72U + (x * 3U + y * 11U) % 91U);
            upper.pixels[offset + 2U] = static_cast<std::uint8_t>(
                35U + (x * 7U + y * 2U) % 67U);
            upper.pixels[offset + 3U] = 255;

            lower.pixels[offset] = static_cast<std::uint8_t>(
                24U + (x * 5U + y * 3U) % 61U);
            lower.pixels[offset + 1U] = static_cast<std::uint8_t>(
                96U + (x * 2U + y * 13U) % 77U);
            lower.pixels[offset + 2U] = static_cast<std::uint8_t>(
                171U + (x * 11U + y * 7U) % 79U);
            lower.pixels[offset + 3U] = 255;
        }
    }
    for (std::size_t y = 0; y < 64; ++y) {
        for (std::size_t x = 0; x < 128; ++x) {
            const std::size_t offset = y * gamma.row_stride + x * 4U;
            gamma.pixels[offset] = static_cast<std::uint8_t>(
                17U + (x + y) % 13U);
            gamma.pixels[offset + 1U] = static_cast<std::uint8_t>(
                33U + (3U * x + y) % 17U);
            gamma.pixels[offset + 2U] = static_cast<std::uint8_t>(
                49U + (x + 5U * y) % 19U);
            gamma.pixels[offset + 3U] = 91;
        }
    }

    panostitchkit::DjiPisFlowAbSunGlareOptions options;
    options.entry =
        panostitchkit::DjiPisFlowAbSunGlareEntry::simple_stitch;
    options.enable_sun_glare = true;
    const auto gamma_view = gamma.view();
    auto rendered = panostitchkit::applyDjiPisFlowAbSunGlare(
        upper.view(), lower.view(), &gamma_view, options);
    CHECK(rendered.ok());
    if (rendered) {
        CHECK(rendered.value().rendered);
        CHECK(rendered.value().gamma.has_value());
        CHECK(fnv1a64(rendered.value().upper_low.pixels) ==
              UINT64_C(0x7f3cb5f124e5caed));
        CHECK(fnv1a64(rendered.value().lower_low.pixels) ==
              UINT64_C(0x8f33b39b289eff74));
        CHECK(fnv1a64(rendered.value().upper.pixels) ==
              UINT64_C(0xdec869b89e924116));
        CHECK(fnv1a64(rendered.value().lower.pixels) ==
              UINT64_C(0x49a446b9b9d90a75));
        if (rendered.value().gamma) {
            CHECK(fnv1a64(rendered.value().gamma->pixels) ==
                  UINT64_C(0x2725be4540d6fddc));
        }
    }

    auto bgra_upper = upper;
    auto bgra_lower = lower;
    auto bgra_gamma = gamma;
    bgra_upper.format = panostitchkit::PixelFormat::bgra8;
    bgra_lower.format = panostitchkit::PixelFormat::bgra8;
    bgra_gamma.format = panostitchkit::PixelFormat::bgra8;
    const auto bgra_gamma_view = bgra_gamma.view();
    auto bgra_rendered = panostitchkit::applyDjiPisFlowAbSunGlare(
        bgra_upper.view(), bgra_lower.view(), &bgra_gamma_view, options);
    CHECK(bgra_rendered.ok());
    if (bgra_rendered) {
        CHECK(fnv1a64(bgra_rendered.value().upper.pixels) ==
              UINT64_C(0xf6b9d85cf27f7210));
        CHECK(fnv1a64(bgra_rendered.value().lower.pixels) ==
              UINT64_C(0x17518844b84f005f));
        CHECK(bgra_rendered.value().gamma.has_value());
        if (bgra_rendered.value().gamma) {
            CHECK(fnv1a64(bgra_rendered.value().gamma->pixels) ==
                  UINT64_C(0x5d6fc2b0dfbbf3bd));
        }
    }

    panostitchkit::DjiPisFlowAbSunGlareOptions dynamic_low_options;
    dynamic_low_options.entry =
        panostitchkit::DjiPisFlowAbSunGlareEntry::flow_stitch;
    dynamic_low_options.enable_sun_glare = true;
    dynamic_low_options.low_level = true;
    dynamic_low_options.coarsest_scale = 2;
    auto dynamic_low = panostitchkit::applyDjiPisFlowAbSunGlare(
        upper.view(), lower.view(), &gamma_view, dynamic_low_options);
    CHECK(dynamic_low.ok());
    if (dynamic_low) {
        CHECK(fnv1a64(dynamic_low.value().upper.pixels) ==
              UINT64_C(0xb3a11339d4f89e8e));
        CHECK(fnv1a64(dynamic_low.value().lower.pixels) ==
              UINT64_C(0x14c3b7ecb1725e6b));
        CHECK(dynamic_low.value().gamma.has_value());
        if (dynamic_low.value().gamma) {
            CHECK(fnv1a64(dynamic_low.value().gamma->pixels) ==
                  UINT64_C(0x22be12d7b75aa9e9));
        }
    }

    panostitchkit::DjiStudioStitchOptions dispatch_options;
    dispatch_options.stitch_type = 1;
    dispatch_options.product_version = "10.1.0";
    dispatch_options.enable_sun_glare = true;
    dispatch_options.sun_glare_gamma = &gamma_view;
    // simple 的惰性 PISFlowAB 构造固定正常档，顶层 low 标志必须被忽略。
    dispatch_options.sun_glare_low_level = true;
    auto dispatched =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.view(), lower.view(), dispatch_options);
    CHECK(dispatched.ok());
    if (dispatched) {
        CHECK(dispatched.value().sun_glare_gamma.has_value());
        if (dispatched.value().sun_glare_gamma) {
            CHECK(fnv1a64(dispatched.value().sun_glare_gamma->pixels) ==
                  UINT64_C(0x2725be4540d6fddc));
        }
    }

    // selector 的两个非活跃组合都应成功：enable=true/gamma=nil 与
    // enable=false/gamma!=nil 不运行 SG，后者还需原样保留 gamma。
    auto nil_gamma = panostitchkit::applyDjiPisFlowAbSunGlare(
        upper.view(), lower.view(), nullptr, options);
    CHECK(nil_gamma.ok());
    if (nil_gamma) {
        CHECK(!nil_gamma.value().rendered);
        CHECK(nil_gamma.value().upper.pixels == upper.pixels);
        CHECK(!nil_gamma.value().gamma.has_value());
    }
    options.enable_sun_glare = false;
    auto disabled = panostitchkit::applyDjiPisFlowAbSunGlare(
        upper.view(), lower.view(), &gamma_view, options);
    CHECK(disabled.ok());
    if (disabled) {
        CHECK(!disabled.value().rendered);
        CHECK(disabled.value().upper.pixels == upper.pixels);
        CHECK(disabled.value().lower.pixels == lower.pixels);
        CHECK(disabled.value().gamma.has_value());
        if (disabled.value().gamma) {
            CHECK(disabled.value().gamma->pixels == gamma.pixels);
        }
    }
}

void testDjiStudioResourceBundle() {
    namespace fs = std::filesystem;

    // Argument validation remains covered without an external legacy snapshot.
    const auto relative_root =
        panostitchkit::resolveDjiStudio1145Resources("relative/legacy-root");
    CHECK(!relative_root.ok());
    CHECK(relative_root.status().code == panostitchkit::ErrorCode::invalid_argument);

    auto resources = panostitchkit::resolveDjiStudio1145Resources();
    // Legacy data is optional and no longer distributed with the SDK.
    CHECK(resources.ok() || resources.status().code ==
          panostitchkit::ErrorCode::unsupported);
    if (!resources) return;

    const auto& paths = resources.value();
    CHECK(fs::path(paths.root).is_absolute());
    CHECK(fs::path(paths.stitcher_case_root).filename() == "case_00");
    CHECK(fs::path(paths.ai_model_root).filename() == "ai_stitcher_model");
    CHECK(fs::path(paths.high_precision_model_root).filename() == "model");
    CHECK(fs::path(paths.high_precision_config_root).filename() == "cfg");

    std::error_code error;
    CHECK(fs::file_size(paths.remap_0, error) == UINT64_C(58982400));
    CHECK(!error);
    error.clear();
    CHECK(fs::file_size(paths.remap_1, error) == UINT64_C(58982400));
    CHECK(!error);
    error.clear();
    CHECK(fs::file_size(paths.legacy_mnn_model, error) ==
          UINT64_C(38664372));
    CHECK(!error);

    // A data-only distribution must resolve without the research Mach-O bundle.
    const auto data_root = fs::temp_directory_path() /
        ("panostitchkit_data_only_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(data_root));
    fs::create_directory_symlink(fs::path(paths.root) / "Stitcher-Mac.bundle",
                                 data_root / "Stitcher-Mac.bundle");
    fs::create_directories(data_root / "ml_fis.framework");
    fs::create_directory_symlink(fs::path(paths.root) / "ml_fis.framework/Resources",
                                 data_root / "ml_fis.framework/Resources");
    auto data_only = panostitchkit::resolveDjiStudio1145Resources(data_root.string());
    CHECK(data_only.ok());
    if (data_only) {
        CHECK(data_only.value().eis_runtime_bundle.empty());
        CHECK(data_only.value().remap_0 == paths.remap_0);
    }
    fs::remove_all(data_root);

    auto explicit_ai =
        panostitchkit::resolveDjiStudio1145AiModelRoot(paths.ai_model_root);
    CHECK(explicit_ai.ok());
    if (explicit_ai) CHECK(explicit_ai.value() == paths.ai_model_root);

    auto explicit_hp =
        panostitchkit::resolveDjiStudio1145HighPrecisionModelRoot(
            paths.high_precision_model_root);
    CHECK(explicit_hp.ok());
    if (explicit_hp) {
        CHECK(explicit_hp.value() == paths.high_precision_model_root);
    }

    auto relative = panostitchkit::resolveDjiStudio1145AiModelRoot(
        "relative/legacy-resource-root");
    CHECK(!relative.ok());
    if (!relative) {
        CHECK(relative.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testDjiConfigurationGeneration() {
    using panostitchkit::internal::DjiConfigurationGeneration;
    constexpr std::uint64_t kMax =
        std::numeric_limits<std::uint64_t>::max();

    DjiConfigurationGeneration generation;
    CHECK(generation.value() == 0U);
    CHECK(generation.matches(0U));
    generation.advance();
    CHECK(generation.value() == 1U);
    CHECK(generation.matches(1U));
    CHECK(!generation.matches(0U));

    // 最大值本身仍是有效 token；再发生一次配置切换后进入耗尽态，数值不
    // 回绕，旧的 UINT64_MAX token 也必须失效。重复推进仍保持 fail-closed。
    DjiConfigurationGeneration near_limit(kMax - 1U);
    near_limit.advance();
    CHECK(near_limit.value() == kMax);
    CHECK(near_limit.matches(kMax));
    near_limit.advance();
    CHECK(near_limit.value() == kMax);
    CHECK(!near_limit.matches(kMax));
    CHECK(!near_limit.matches(0U));
    near_limit.advance();
    CHECK(!near_limit.matches(kMax));

    DjiConfigurationGeneration at_limit(kMax);
    CHECK(at_limit.matches(kMax));
    at_limit.advance();
    CHECK(!at_limit.matches(kMax));
}

void testDjiMlFisRuntimeLease() {
    using panostitchkit::ErrorCode;
    using panostitchkit::internal::DjiMlFisRuntimeLease;

    DjiMlFisRuntimeLease invalid_owner;
    const panostitchkit::Status invalid_owner_status =
        invalid_owner.acquire("");
    CHECK(!invalid_owner_status.ok());
    CHECK(invalid_owner_status.code == ErrorCode::invalid_argument);

    {
        DjiMlFisRuntimeLease legacy_host;
        DjiMlFisRuntimeLease compensation_host;
        CHECK(legacy_host.acquire("lease-test-legacy-host").ok());
        CHECK(legacy_host.owns());

        // 同一 Host 重入和另一种 Host 交叉初始化都必须失败；后者证明同一份
        // PanoStitchKit 链接镜像中的两种 HighPrecision 包装共用同一个
        // ml_fis 租约状态，而非各锁各的。
        const panostitchkit::Status repeated =
            legacy_host.acquire("lease-test-legacy-host");
        CHECK(!repeated.ok());
        CHECK(repeated.code == ErrorCode::invalid_argument);

        const panostitchkit::Status conflict =
            compensation_host.acquire("lease-test-compensation-host");
        CHECK(!conflict.ok());
        CHECK(conflict.code == ErrorCode::unsupported);
        CHECK(conflict.message.find("lease-test-legacy-host") !=
              std::string::npos);

        legacy_host.release();
        CHECK(!legacy_host.owns());
        CHECK(compensation_host.acquire(
                  "lease-test-compensation-host").ok());
        CHECK(compensation_host.owns());
        // 此处由析构函数释放，覆盖异常/提前返回以外的普通 RAII 路径。
    }

    DjiMlFisRuntimeLease after_scope;
    CHECK(after_scope.acquire("lease-test-after-scope").ok());
    after_scope.release();
    CHECK(!after_scope.owns());
}

void testHighPrecisionContracts() {
    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }
    std::fill(upper.value().pixels.begin(), upper.value().pixels.end(), 255);
    std::fill(lower.value().pixels.begin(), lower.value().pixels.end(), 255);

    panostitchkit::DjiHighPrecisionHost host;
    auto uninitialized = panostitchkit::stitchDjiHighPrecisionSeams(
        upper.value().view(), lower.value().view(), host);
    CHECK(!uninitialized.ok());
    if (!uninitialized) {
        CHECK(uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    panostitchkit::ConstImageView wrong_format = upper.value().view();
    wrong_format.format = panostitchkit::PixelFormat::rgba8;
    auto rgba = panostitchkit::stitchDjiHighPrecisionSeams(
        wrong_format, lower.value().view(), host);
    CHECK(!rgba.ok());
    if (!rgba) {
        CHECK(rgba.status().code == panostitchkit::ErrorCode::unsupported);
    }

    panostitchkit::ConstImageView wrong_size = lower.value().view();
    wrong_size.height = 1;
    auto mismatched = panostitchkit::stitchDjiHighPrecisionSeams(
        upper.value().view(), wrong_size, host);
    CHECK(!mismatched.ok());
    if (!mismatched) {
        CHECK(mismatched.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    std::uint8_t byte = 0;
    panostitchkit::DjiHighPrecisionBgraView overflow{
        &byte, 1, 2, std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    // 不加载产品模型也能固定三组发布尺寸以外的负向契约。
    panostitchkit::DjiHighPrecisionOptions unsupported_size;
    unsupported_size.seam_width = 2;
    unsupported_size.seam_height = 2;
    const panostitchkit::Status resource_status =
        panostitchkit::validateDjiHighPrecision1145Resources(
            unsupported_size);
    CHECK(!resource_status.ok());
    CHECK(resource_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiHighPrecisionCompensationHost compensation_host;
    CHECK(compensation_host.product().empty());
    auto compensation_uninitialized =
        panostitchkit::stitchDjiHighPrecisionSeamsWithCompensation(
            upper.value().view(), lower.value().view(), compensation_host,
            true, true);
    CHECK(!compensation_uninitialized.ok());
    if (!compensation_uninitialized) {
        CHECK(compensation_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    auto compensation_rgba =
        panostitchkit::stitchDjiHighPrecisionSeamsWithCompensation(
            wrong_format, lower.value().view(), compensation_host, false);
    CHECK(!compensation_rgba.ok());
    if (!compensation_rgba) {
        CHECK(compensation_rgba.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }

    const std::uint64_t compensation_generation =
        compensation_host.configurationGeneration();
    compensation_host.reset();
    CHECK(compensation_host.configurationGeneration() !=
          compensation_generation);
    const auto stale_compensation =
        compensation_host.stitchAtConfigurationGeneration(
            {upper.value().pixels.data(), 2, 2, upper.value().row_stride},
            {lower.value().pixels.data(), 2, 2, lower.value().row_stride},
            compensation_generation,
            false,
            false);
    CHECK(!stale_compensation.ok());
    if (!stale_compensation) {
        CHECK(stale_compensation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_compensation.status().message.find("配置") !=
              std::string::npos);
    }

    panostitchkit::DjiHighPrecisionCompensationOptions
        unsupported_compensation_size;
    unsupported_compensation_size.seam_width = 2;
    unsupported_compensation_size.seam_height = 2;
    const panostitchkit::Status compensation_resource_status =
        panostitchkit::validateDjiHighPrecisionCompensation1145Resources(
            unsupported_compensation_size);
    CHECK(!compensation_resource_status.ok());
    CHECK(compensation_resource_status.code ==
          panostitchkit::ErrorCode::unsupported);

    // Studio 的 HighPrecision 三参数入口忽略 use_lsc。只有 compensate 才要求
    // 完整 Host；旧 Host 未初始化时应到达 Host 契约并返回 invalid_argument，
    // 而不是因 use_lsc=true 提前报 unsupported。
    panostitchkit::DjiStudioStitchOptions high_precision_options;
    high_precision_options.high_precision = true;
    high_precision_options.use_lsc = true;
    high_precision_options.high_precision_host = &host;
    auto ignored_lsc =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(),
            high_precision_options);
    CHECK(!ignored_lsc.ok());
    if (!ignored_lsc) {
        CHECK(ignored_lsc.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    high_precision_options.high_precision_compensation_host =
        &compensation_host;
    auto two_hosts =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(),
            high_precision_options);
    CHECK(!two_hosts.ok());
    if (!two_hosts) {
        CHECK(two_hosts.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    high_precision_options.high_precision_host = nullptr;
    high_precision_options.compensate = true;
    // 未初始化 Host 的产品为空，不能接管默认 53.0.0 的严格 Studio 分发；
    // 必须在进入产品 ABI 前明确报产品字符串不匹配。
    auto full_host_uninitialized =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(),
            high_precision_options);
    CHECK(!full_host_uninitialized.ok());
    if (!full_host_uninitialized) {
        CHECK(full_host_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(full_host_uninitialized.status().message.find("产品字符串") !=
              std::string::npos);
    }

    panostitchkit::DjiExposureGainField injected_gains;
    high_precision_options.exposure_gains = &injected_gains;
    auto high_precision_gains =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(),
            high_precision_options);
    CHECK(!high_precision_gains.ok());
    if (!high_precision_gains) {
        CHECK(high_precision_gains.status().code ==
              panostitchkit::ErrorCode::unsupported);
    }
}

void testPisFlowAiAbContracts() {
    std::uint16_t gamma_word = 0;
    const panostitchkit::DjiPisFlowAiAbGammaView valid_gamma{
        &gamma_word, 1, 1, 8};
    CHECK(valid_gamma.validate().ok());

    panostitchkit::DjiPisFlowAiAbGammaView overflow_gamma{
        &gamma_word,
        std::numeric_limits<std::size_t>::max() / 8U + 1U,
        1,
        std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow_gamma.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    panostitchkit::DjiPisFlowAiAbOptions unsafe_metal;
    unsafe_metal.seam_width = 16385;
    unsafe_metal.seam_height = 96;
    const panostitchkit::Status metal_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(unsafe_metal);
    CHECK(!metal_status.ok());
    CHECK(metal_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiAbOptions unsafe_flow;
    unsafe_flow.seam_width = 16384;
    unsafe_flow.seam_height = 6;
    const panostitchkit::Status flow_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(unsafe_flow);
    CHECK(!flow_status.ok());
    CHECK(flow_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiAbOptions overflow_grid;
    overflow_grid.seam_width =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) /
            48U +
        1U;
    overflow_grid.seam_height = 96;
    const panostitchkit::Status grid_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(overflow_grid);
    CHECK(!grid_status.ok());
    CHECK(grid_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiAbOptions overflow_crop;
    overflow_crop.seam_width = 960;
    overflow_crop.seam_height = 96;
    overflow_crop.crop_ratio_top = std::numeric_limits<float>::max();
    overflow_crop.crop_ratio_bottom = std::numeric_limits<float>::max();
    const panostitchkit::Status crop_overflow_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(overflow_crop);
    CHECK(!crop_overflow_status.ok());
    CHECK(crop_overflow_status.code ==
          panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiAbOptions active_crop;
    active_crop.seam_width = 960;
    active_crop.seam_height = 96;
    active_crop.crop_ratio_top = 1.9F;
    active_crop.crop_ratio_bottom = 2.1F;
    const panostitchkit::Status active_crop_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(active_crop);
    CHECK(!active_crop_status.ok());
    CHECK(active_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiAbOptions unsafe_small;
    unsafe_small.seam_width = 19;
    unsafe_small.seam_height = 6;
    const panostitchkit::Status small_status =
        panostitchkit::validateDjiPisFlowAiAb1145Resources(unsafe_small);
    CHECK(!small_status.ok());
    CHECK(small_status.code == panostitchkit::ErrorCode::unsupported);

    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }

    // DEVICE_TYPE 3 必须进入独立 Host：缺 Host 与未初始化 Host 都应明确失败，
    // 不能静默落到普通 PISFlowAi。
    panostitchkit::DjiStudioStitchOptions options;
    options.stitch_type = 3;
    options.product_version = "53.0.0";
    auto missing_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), options);
    CHECK(!missing_host.ok());
    if (!missing_host) {
        CHECK(missing_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    panostitchkit::DjiPisFlowAiAbHost host;
    CHECK(host.cropRatioTop() == 1.0F);
    CHECK(host.cropRatioBottom() == 1.0F);
    CHECK(!host.sunGlareLowLevel());
    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }
    options.ai_ab_host = &host;

    options.ai_flow.seam_crop_ratio_top = 2.0F;
    auto mismatched_crop =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), options);
    CHECK(!mismatched_crop.ok());
    if (!mismatched_crop) {
        CHECK(mismatched_crop.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(mismatched_crop.status().message.find("crop ratio") !=
              std::string::npos);
    }
    options.ai_flow.seam_crop_ratio_top = 1.0F;

    options.sun_glare_low_level = true;
    auto mismatched_sun_glare =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), options);
    CHECK(!mismatched_sun_glare.ok());
    if (!mismatched_sun_glare) {
        CHECK(mismatched_sun_glare.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(mismatched_sun_glare.status().message.find("SunGlare") !=
              std::string::npos);
    }
    options.sun_glare_low_level = false;

    auto uninitialized_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), options);
    CHECK(!uninitialized_host.ok());
    if (!uninitialized_host) {
        CHECK(uninitialized_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testPisFlowAbSepContracts() {
    panostitchkit::DjiPisFlowAbSepOptions unsupported_product;
    unsupported_product.product_version = "unknown";
    unsupported_product.seam_width = 960;
    unsupported_product.seam_height = 96;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAbSepOptions unsupported_format;
    unsupported_format.product_version = "10.1.0";
    unsupported_format.seam_width = 960;
    unsupported_format.seam_height = 96;
    unsupported_format.pixel_format = panostitchkit::PixelFormat::rgb8;
    const panostitchkit::Status format_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(
            unsupported_format);
    CHECK(!format_status.ok());
    CHECK(format_status.code == panostitchkit::ErrorCode::invalid_format);

    panostitchkit::DjiPisFlowAbSepOptions too_narrow;
    too_narrow.product_version = "10.2.0";
    too_narrow.seam_width = 1;
    too_narrow.seam_height = 1000;
    const panostitchkit::Status narrow_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(too_narrow);
    CHECK(!narrow_status.ok());
    CHECK(narrow_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAbSepOptions non_product_crop;
    non_product_crop.product_version = "10.1.0";
    non_product_crop.seam_width = 960;
    non_product_crop.seam_height = 96;
    non_product_crop.crop_ratio_top = 1.25F;
    const panostitchkit::Status ab_crop_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(
            non_product_crop);
    CHECK(!ab_crop_status.ok());
    CHECK(ab_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAbSepOptions unsafe_metal;
    unsafe_metal.product_version = "10.1.0";
    unsafe_metal.seam_width = 16385;
    unsafe_metal.seam_height = 96;
    const panostitchkit::Status metal_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(unsafe_metal);
    CHECK(!metal_status.ok());
    CHECK(metal_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAbSepOptions unsafe_nn_color;
    unsafe_nn_color.product_version = "10.2.0";
    unsafe_nn_color.seam_width = 320;
    unsafe_nn_color.seam_height = 32;
    unsafe_nn_color.low_level_color_adjust = true;
    const panostitchkit::Status nn_color_status =
        panostitchkit::validateDjiPisFlowAbSep1145Resources(unsafe_nn_color);
    CHECK(!nn_color_status.ok());
    CHECK(nn_color_status.code == panostitchkit::ErrorCode::unsupported);

    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }

    panostitchkit::DjiPisFlowAbSepHost host;
    auto direct_uninitialized = host.stitch(
        upper.value().view(), lower.value().view());
    CHECK(!direct_uninitialized.ok());
    if (!direct_uninitialized) {
        CHECK(direct_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }

    panostitchkit::DjiStudioStitchOptions dispatch;
    dispatch.stitch_type = 0;
    dispatch.product_version = "10.1.0";
    dispatch.enable_parallel_stitching = true;
    dispatch.parallel_stitching_mask = 0x01U;
    dispatch.pis_flow_ab_sep_host = &host;
    auto dispatch_uninitialized =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!dispatch_uninitialized.ok());
    if (!dispatch_uninitialized) {
        CHECK(dispatch_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testPisFlowAiSepContracts() {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    CHECK(!cpst.validate().ok());
    cpst.factor_width = 3U;
    cpst.ext_alpha_h = 2;
    cpst.edge_ext_alpha_h = 0;
    cpst.valid = true;
    const std::vector<float> factors{0.5F, 1.0F, 1.5F};
    cpst.y00 = factors;
    cpst.cr00 = factors;
    cpst.cb00 = factors;
    cpst.y01 = factors;
    cpst.cr01 = factors;
    cpst.cb01 = factors;
    cpst.mean_gray00 = factors;
    cpst.mean_gray01 = factors;
    cpst.alpha00 = {0.0F, 1.0F};
    cpst.alpha01 = {0.25F, 0.75F};
    CHECK(cpst.validate().ok());

    cpst.edge_ext_alpha_h = 1;
    const std::vector<float> edge_factors{-0.25F, 0.0F, 0.25F};
    cpst.edge_y_00 = edge_factors;
    cpst.edge_cr_00 = edge_factors;
    cpst.edge_cb_00 = edge_factors;
    cpst.edge_y_01 = edge_factors;
    cpst.edge_cr_01 = edge_factors;
    cpst.edge_cb_01 = edge_factors;
    cpst.edge_alpha_00 = {0.5F};
    cpst.edge_alpha_01 = {1.0F};
    CHECK(cpst.validate().ok());

    constexpr std::int32_t independent_core_height = 5;
    constexpr std::int32_t independent_ext_alpha_height = 8;
    constexpr std::size_t cpst_source_height = 16U;
    auto independent_heights = cpst;
    independent_heights.ext_alpha_h = independent_ext_alpha_height;
    independent_heights.alpha00.resize(
        static_cast<std::size_t>(independent_ext_alpha_height), 0.5F);
    independent_heights.alpha01.resize(
        static_cast<std::size_t>(independent_ext_alpha_height), 0.5F);
    CHECK(independent_ext_alpha_height > independent_core_height);
    CHECK(independent_heights.validate().ok());
    CHECK(panostitchkit::validateDjiPisFlowAiSepCpstAlphaHeights(
              independent_heights.ext_alpha_h,
              independent_heights.edge_ext_alpha_h,
              cpst_source_height)
              .ok());
    CHECK(!panostitchkit::validateDjiPisFlowAiSepCpstAlphaHeights(
               static_cast<std::int32_t>(cpst_source_height + 1U),
               independent_heights.edge_ext_alpha_h,
               cpst_source_height)
               .ok());

    cpst.edge_alpha_01[0] = 1.01F;
    CHECK(!cpst.validate().ok());
    cpst.edge_alpha_01[0] = 1.0F;
    cpst.mean_gray00[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!cpst.validate().ok());

    panostitchkit::DjiPisFlowAiSepOptions unsupported_product;
    unsupported_product.product_version = "53.0.0";
    unsupported_product.seam_width = 960;
    unsupported_product.seam_height_wide = 96;
    unsupported_product.cpst_source_height = 3840;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsupported_format;
    unsupported_format.product_version = "10.1.0";
    unsupported_format.seam_width = 960;
    unsupported_format.seam_height_wide = 96;
    unsupported_format.cpst_source_height = 3840;
    unsupported_format.pixel_format = panostitchkit::PixelFormat::rgb8;
    const panostitchkit::Status format_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            unsupported_format);
    CHECK(!format_status.ok());
    CHECK(format_status.code == panostitchkit::ErrorCode::invalid_format);

    panostitchkit::DjiPisFlowAiSepOptions missing_cpst_source_height;
    missing_cpst_source_height.product_version = "10.1.0";
    missing_cpst_source_height.seam_width = 960;
    missing_cpst_source_height.seam_height_wide = 96;
    const panostitchkit::Status missing_cpst_source_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            missing_cpst_source_height);
    CHECK(!missing_cpst_source_status.ok());
    CHECK(missing_cpst_source_status.code ==
          panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiSepOptions invalid_crop;
    invalid_crop.product_version = "10.2.0";
    invalid_crop.seam_width = 960;
    invalid_crop.seam_height_wide = 96;
    invalid_crop.cpst_source_height = 3840;
    invalid_crop.crop_ratio_top = 0.5F;
    const panostitchkit::Status crop_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(invalid_crop);
    CHECK(!crop_status.ok());
    CHECK(crop_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_active_crop;
    unsafe_active_crop.product_version = "10.1.0";
    unsafe_active_crop.seam_width = 960;
    unsafe_active_crop.seam_height_wide = 96;
    unsafe_active_crop.cpst_source_height = 3840;
    unsafe_active_crop.crop_ratio_top = 1.9F;
    unsafe_active_crop.crop_ratio_bottom = 2.1F;
    const panostitchkit::Status active_crop_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(
            unsafe_active_crop);
    CHECK(!active_crop_status.ok());
    CHECK(active_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_small;
    unsafe_small.product_version = "10.1.0";
    unsafe_small.seam_width = 19;
    unsafe_small.seam_height_wide = 6;
    unsafe_small.cpst_source_height = 24;
    const panostitchkit::Status small_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(unsafe_small);
    CHECK(!small_status.ok());
    CHECK(small_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_metal;
    unsafe_metal.product_version = "10.1.0";
    unsafe_metal.seam_width = 16385;
    unsafe_metal.seam_height_wide = 96;
    unsafe_metal.cpst_source_height = 3840;
    const panostitchkit::Status metal_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(unsafe_metal);
    CHECK(!metal_status.ok());
    CHECK(metal_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiPisFlowAiSepOptions unsafe_nn_color;
    unsafe_nn_color.product_version = "10.2.0";
    unsafe_nn_color.seam_width = 320;
    unsafe_nn_color.seam_height_wide = 32;
    unsafe_nn_color.cpst_source_height = 1280;
    unsafe_nn_color.low_level_color_adjust = true;
    const panostitchkit::Status nn_color_status =
        panostitchkit::validateDjiPisFlowAiSep1145Resources(unsafe_nn_color);
    CHECK(!nn_color_status.ok());
    CHECK(nn_color_status.code == panostitchkit::ErrorCode::unsupported);

    std::vector<std::uint16_t> gamma_words(8U, 0U);
    panostitchkit::DjiPisFlowAiSepGammaView invalid_gamma{
        gamma_words.data(), 2, 1, 8};
    const panostitchkit::Status gamma_status = invalid_gamma.validate();
    CHECK(!gamma_status.ok());
    CHECK(gamma_status.code == panostitchkit::ErrorCode::invalid_argument);

    auto upper = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        2, 2, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }

    panostitchkit::DjiPisFlowAiSepHost host;
    CHECK(host.formalUseDInfer());
    auto direct_uninitialized = host.stitch(
        upper.value().view(), lower.value().view());
    CHECK(!direct_uninitialized.ok());
    if (!direct_uninitialized) {
        CHECK(direct_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }

    panostitchkit::DjiStudioStitchOptions dispatch;
    dispatch.stitch_type = 3;
    dispatch.product_version = "10.2.0";
    dispatch.enable_parallel_stitching = true;
    dispatch.parallel_stitching_mask = 0x02U;
    dispatch.pis_flow_ai_sep_host = &host;
    auto dispatch_uninitialized =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!dispatch_uninitialized.ok());
    if (!dispatch_uninitialized) {
        CHECK(dispatch_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testRawStitcherContracts() {
    std::array<std::uint16_t, 4> raw_pixel{};
    const panostitchkit::DjiRawRgba16UintView valid_raw{
        raw_pixel.data(), 1, 1, 8};
    CHECK(valid_raw.validate().ok());

    const panostitchkit::DjiRawRgba16UintView misaligned_stride{
        raw_pixel.data(), 1, 1, 9};
    const panostitchkit::Status stride_status =
        misaligned_stride.validate();
    CHECK(!stride_status.ok());
    CHECK(stride_status.code == panostitchkit::ErrorCode::invalid_argument);

    const panostitchkit::DjiRawRgba16UintView overflow_width{
        raw_pixel.data(),
        std::numeric_limits<std::size_t>::max() / 8U + 1U,
        1,
        std::numeric_limits<std::size_t>::max()};
    const panostitchkit::Status overflow_status = overflow_width.validate();
    CHECK(!overflow_status.ok());
    CHECK(overflow_status.code == panostitchkit::ErrorCode::out_of_bounds);

    // Raw 构造器的产品白名单和固定 110 行 line-match ROI 应在访问外部资源
    // 之前失败，保证错误契约可在无 DJI 安装的构建机上回归。
    panostitchkit::DjiRawStitcherOptions unsupported_product;
    unsupported_product.product_version = "53.0.0";
    unsupported_product.srgb_seam_width = 960;
    unsupported_product.srgb_seam_height = 110;
    unsupported_product.raw_seam_width = 7680;
    unsupported_product.raw_seam_height = 768;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiRawStitcher1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiRawStitcherOptions short_srgb = unsupported_product;
    short_srgb.product_version = "10.1.0";
    short_srgb.srgb_seam_height = 109;
    const panostitchkit::Status height_status =
        panostitchkit::validateDjiRawStitcher1145Resources(short_srgb);
    CHECK(!height_status.ok());
    CHECK(height_status.code == panostitchkit::ErrorCode::invalid_argument);

    auto srgb = panostitchkit::Image::allocate(
        1, 1, panostitchkit::PixelFormat::bgra8);
    CHECK(srgb.ok());
    if (!srgb) {
        return;
    }
    panostitchkit::DjiRawStitcherHost host;
    CHECK(host.state() == panostitchkit::DjiRawStitcherState::uninitialized);
    CHECK(!host.hasTemporalState());
    auto uninitialized = host.stitch(
        srgb.value().view(), srgb.value().view(), valid_raw, valid_raw);
    CHECK(!uninitialized.ok());
    if (!uninitialized) {
        CHECK(uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

void testTraditionalCompensationContracts() {
    panostitchkit::DjiTraditionalCompensationOptions unsupported_product;
    unsupported_product.product_version = "unknown";
    unsupported_product.seam_width = 960;
    unsupported_product.seam_height = 96;
    const panostitchkit::Status product_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsupported_product);
    CHECK(!product_status.ok());
    CHECK(product_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions invalid_dynamic_crop;
    invalid_dynamic_crop.product_version = "10.1.0";
    invalid_dynamic_crop.seam_width = 960;
    invalid_dynamic_crop.seam_height = 96;
    invalid_dynamic_crop.crop_ratio_top = 2.0F;
    const panostitchkit::Status dynamic_crop_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            invalid_dynamic_crop);
    CHECK(!dynamic_crop_status.ok());
    CHECK(dynamic_crop_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions overflow_ai_ratio;
    overflow_ai_ratio.backend =
        panostitchkit::DjiTraditionalCompensationBackend::ai_flow;
    overflow_ai_ratio.product_version = "10.2.0";
    overflow_ai_ratio.seam_width = 960;
    overflow_ai_ratio.seam_height = 96;
    overflow_ai_ratio.crop_ratio_top = std::numeric_limits<float>::max();
    overflow_ai_ratio.crop_ratio_bottom =
        std::numeric_limits<float>::max();
    const panostitchkit::Status ai_ratio_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            overflow_ai_ratio);
    CHECK(!ai_ratio_status.ok());
    CHECK(ai_ratio_status.code == panostitchkit::ErrorCode::invalid_argument);

    panostitchkit::DjiTraditionalCompensationOptions unsafe_dynamic;
    unsafe_dynamic.product_version = "10.1.0";
    unsafe_dynamic.seam_width = 203;
    unsafe_dynamic.seam_height = 32;
    const panostitchkit::Status unsafe_dynamic_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsafe_dynamic);
    CHECK(!unsafe_dynamic_status.ok());
    CHECK(unsafe_dynamic_status.code ==
          panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions unsafe_ai;
    unsafe_ai.backend =
        panostitchkit::DjiTraditionalCompensationBackend::ai_flow;
    unsafe_ai.product_version = "10.1.0";
    unsafe_ai.seam_width = 19;
    unsafe_ai.seam_height = 6;
    const panostitchkit::Status unsafe_ai_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsafe_ai);
    CHECK(!unsafe_ai_status.ok());
    CHECK(unsafe_ai_status.code == panostitchkit::ErrorCode::unsupported);

    panostitchkit::DjiTraditionalCompensationOptions unsafe_nn_color;
    unsafe_nn_color.product_version = "10.2.0";
    unsafe_nn_color.seam_width = 320;
    unsafe_nn_color.seam_height = 32;
    unsafe_nn_color.low_level_color_adjust = true;
    const panostitchkit::Status unsafe_nn_status =
        panostitchkit::validateDjiTraditionalCompensation1145Resources(
            unsafe_nn_color);
    CHECK(!unsafe_nn_status.ok());
    CHECK(unsafe_nn_status.code == panostitchkit::ErrorCode::unsupported);

    auto upper = panostitchkit::Image::allocate(
        32, 12, panostitchkit::PixelFormat::bgra8);
    auto lower = panostitchkit::Image::allocate(
        32, 12, panostitchkit::PixelFormat::bgra8);
    CHECK(upper.ok());
    CHECK(lower.ok());
    if (!upper || !lower) {
        return;
    }
    panostitchkit::DjiTraditionalCompensationHost host;
    CHECK(host.state() ==
          panostitchkit::DjiTraditionalCompensationState::uninitialized);
    auto direct_uninitialized = host.stitch(
        upper.value().view(), lower.value().view());
    CHECK(!direct_uninitialized.ok());
    if (!direct_uninitialized) {
        CHECK(direct_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    const std::uint64_t generation = host.configurationGeneration();
    const panostitchkit::Status temporal_status = host.resetTemporalState();
    CHECK(!temporal_status.ok());
    CHECK(host.configurationGeneration() == generation);
    host.reset();
    CHECK(host.configurationGeneration() != generation);
    const auto stale_generation = host.stitchAtConfigurationGeneration(
        upper.value().view(), lower.value().view(), generation);
    CHECK(!stale_generation.ok());
    if (!stale_generation) {
        CHECK(stale_generation.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
        CHECK(stale_generation.status().message.find("配置") !=
              std::string::npos);
    }

    // 只要显式提供 Host，完整 selector 就接管；未初始化不能静默落回 portable。
    panostitchkit::DjiStudioStitchOptions dispatch;
    dispatch.stitch_type = 0;
    dispatch.product_version = "10.1.0";
    dispatch.enable_parallel_stitching = false;
    dispatch.traditional_compensation_host = &host;
    auto dispatch_uninitialized =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!dispatch_uninitialized.ok());
    if (!dispatch_uninitialized) {
        CHECK(dispatch_uninitialized.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    // 只要 compensate=true，产品就会执行 Compensator/NNColor 与专用融合；
    // 即便 useLSC/color-adjust 都关闭，也不能由 portable gain 静默替代。
    dispatch.traditional_compensation_host = nullptr;
    dispatch.compensate = true;
    dispatch.use_lsc = false;
    auto missing_plain_compensator_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!missing_plain_compensator_host.ok());
    if (!missing_plain_compensator_host) {
        CHECK(missing_plain_compensator_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    dispatch.use_lsc = true;
    auto missing_lsc_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!missing_lsc_host.ok());
    if (!missing_lsc_host) {
        CHECK(missing_lsc_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    // 普通 AI 的 portable MNN 只保留给直接研究 API；严格 Studio seam
    // dispatcher 的非并行分支即便不补偿，也必须要求完整产品 selector Host。
    dispatch.stitch_type = 3;
    dispatch.compensate = false;
    dispatch.use_lsc = false;
    auto missing_plain_ai_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!missing_plain_ai_host.ok());
    if (!missing_plain_ai_host) {
        CHECK(missing_plain_ai_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    dispatch.stitch_type = 0;
    dispatch.compensate = true;
    dispatch.use_lsc = false;
    dispatch.low_level_color_adjust = true;
    auto missing_color_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!missing_color_host.ok());
    if (!missing_color_host) {
        CHECK(missing_color_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    dispatch.stitch_type = 3;
    dispatch.low_level_color_adjust = false;
    dispatch.use_lsc = true;
    auto missing_ai_lsc_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!missing_ai_lsc_host.ok());
    if (!missing_ai_lsc_host) {
        CHECK(missing_ai_lsc_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }

    dispatch.product_version = "10.2.0";
    dispatch.low_level_color_adjust = true;
    dispatch.use_lsc = false;
    auto missing_ai_nn_color_host =
        panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
            upper.value().view(), lower.value().view(), dispatch);
    CHECK(!missing_ai_nn_color_host.ok());
    if (!missing_ai_nn_color_host) {
        CHECK(missing_ai_nn_color_host.status().code ==
              panostitchkit::ErrorCode::invalid_argument);
    }
}

}  // namespace

int main() {
    testDjiEisRuntimeOptionDefaults();
    testDjiEisRuntimeVsyncPhase();
    testMetadataBlobs();
    testTiffReaders();
    testQuaternionMath();
    testDjiEisPrimitives();
    testDjiPanoRemapRectGrids();
    testDjiPanoRemapSphereCsvGrids();
    testDjiEisLensTablesAndRays();
    testDjiEisCpuMesh();
    testDjiPanoRectCpuRaster();
    testProjection();
    testVideoMetadata();
    testVideoSliceTiming();
    testStaticRemapAndBlend();
    testRgba16RemapAndBlend();
    testStudioSimpleStitchModes();
    testMultiBandBlend();
    testNnColorModel();
    testBgraImageContract();
    testPisFlowAiModel();
    testPisFlow();
    testFlowWarpAndBoundaries();
    testFlowStitchPipeline();
    testDjiMcvLinearMaskResize();
    testDynamicSeam();
    testExposureCompensation();
    testSunGlareOracle();
    testPisFlowAbSunGlareOracle();
    testDjiStudioResourceBundle();
    testDjiConfigurationGeneration();
    testDjiMlFisRuntimeLease();
    testHighPrecisionContracts();
    testPisFlowAbSepContracts();
    testPisFlowAiSepContracts();
    testPisFlowAiAbContracts();
    testRawStitcherContracts();
    testTraditionalCompensationContracts();

    if (failures != 0) {
        std::cerr << failures << " test assertion(s) failed\n";
        return 1;
    }
    std::cout << "all PanoStitchKit tests passed\n";
    return 0;
}
