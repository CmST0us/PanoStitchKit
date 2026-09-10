// protobuf 线格式解码的契约测试。
//
// 这些字节来自媒体文件，可以是损坏的。钉住的主要是拒绝路径——截断的
// varint、越界的长度、字段号 0、group——它们不出错时看不见，出错时是
// 读越界或后面的字段整体错位。
//
// 另一条是 proto3 的隐式 presence：缺失的标量必须读成 0，而不是判成
// “缺项”。在标定数据上这两者的区别是致命的。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "pano/core/wire.hpp"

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
using namespace pano::wire;

void appendVarint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80U) {
        out.push_back(static_cast<std::uint8_t>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

void appendKey(std::vector<std::uint8_t>& out, std::uint32_t number,
               std::uint8_t wire) {
    appendVarint(out, (static_cast<std::uint64_t>(number) << 3U) | wire);
}

void appendFloat(std::vector<std::uint8_t>& out, float value) {
    std::uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    for (unsigned index = 0; index < 4; ++index) {
        out.push_back(static_cast<std::uint8_t>(raw >> (index * 8U)));
    }
}

void testEveryWireTypeDecodes() {
    std::vector<std::uint8_t> bytes;
    appendKey(bytes, 1, 0);
    appendVarint(bytes, 300);
    appendKey(bytes, 2, 5);
    appendFloat(bytes, 1.5F);
    appendKey(bytes, 3, 2);
    appendVarint(bytes, 3);
    bytes.insert(bytes.end(), {'a', 'b', 'c'});
    appendKey(bytes, 4, 1);
    for (unsigned index = 0; index < 8; ++index) bytes.push_back(0);

    auto decoded = decodeFields(bytes);
    CHECK(static_cast<bool>(decoded));
    if (!decoded) return;
    const std::vector<Field> fields = std::move(decoded).value();
    CHECK(fields.size() == 4);
    if (fields.size() != 4) return;

    CHECK(fields[0].type == WireType::varint);
    CHECK(fields[0].scalar == 300);
    CHECK(fields[1].type == WireType::fixed32);
    CHECK(readFloat32(fields[1].bytes) == 1.5F);
    CHECK(fields[2].type == WireType::lengthDelimited);
    CHECK(fields[2].size == 3);
    CHECK(fields[3].type == WireType::fixed64);
    CHECK(readFloat64(fields[3].bytes) == 0.0);
}

void testRepeatedFieldsKeepTheirOrder() {
    std::vector<std::uint8_t> bytes;
    for (std::uint64_t value : {std::uint64_t{7}, std::uint64_t{8},
                                std::uint64_t{9}}) {
        appendKey(bytes, 5, 0);
        appendVarint(bytes, value);
    }
    auto decoded = decodeFields(bytes);
    CHECK(static_cast<bool>(decoded));
    if (!decoded) return;
    const std::vector<Field> fields = std::move(decoded).value();
    CHECK(fields.size() == 3);
    if (fields.size() != 3) return;
    CHECK(fields[0].scalar == 7);
    CHECK(fields[2].scalar == 9);
    // firstField 取的是第一个，不是最后一个。
    const Field* first = firstField(fields, 5);
    CHECK(first != nullptr && first->scalar == 7);
    // 线类型不匹配时找不到，而不是返回一个类型不对的字段。
    CHECK(firstField(fields, 5, WireType::fixed32) == nullptr);
}

void testMalformedInputIsRejected() {
    // 字段号 0 不合法。
    std::vector<std::uint8_t> zeroNumber;
    appendKey(zeroNumber, 0, 0);
    appendVarint(zeroNumber, 1);
    CHECK(!decodeFields(zeroNumber));

    // 截断的 varint。
    const std::vector<std::uint8_t> truncatedVarint = {0x08, 0x80};
    CHECK(!decodeFields(truncatedVarint));

    // 长度超出剩余字节。
    std::vector<std::uint8_t> longLength;
    appendKey(longLength, 1, 2);
    appendVarint(longLength, 100);
    longLength.push_back('x');
    CHECK(!decodeFields(longLength));

    // 截断的 fixed32 / fixed64。
    std::vector<std::uint8_t> shortFixed32;
    appendKey(shortFixed32, 1, 5);
    shortFixed32.insert(shortFixed32.end(), {1, 2, 3});
    CHECK(!decodeFields(shortFixed32));

    std::vector<std::uint8_t> shortFixed64;
    appendKey(shortFixed64, 1, 1);
    shortFixed64.insert(shortFixed64.end(), {1, 2, 3, 4});
    CHECK(!decodeFields(shortFixed64));

    // group 显式拒绝：静默跳过会让后面的字段整体错位。
    std::vector<std::uint8_t> group;
    appendKey(group, 1, 3);
    auto rejected = decodeFields(group);
    CHECK(!rejected);
    if (!rejected) {
        CHECK(std::move(rejected).error().code() == ErrorCode::unsupported);
    }

    // 超过 64 位的 varint。
    const std::vector<std::uint8_t> tooWide = {
        0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F};
    CHECK(!decodeFields(tooWide));
}

void testEmptyInputDecodesToNoFields() {
    auto decoded = decodeFields(std::span<const std::uint8_t>{});
    CHECK(static_cast<bool>(decoded));
    if (decoded) CHECK(std::move(decoded).value().empty());
}

void testPackedFloatsRejectBadLengthsAndValues() {
    // 缺失的字段返回空向量，不是错误。
    auto missing = packedFloat32(nullptr);
    CHECK(static_cast<bool>(missing));
    if (missing) CHECK(std::move(missing).value().empty());

    std::vector<std::uint8_t> bytes;
    appendKey(bytes, 1, 2);
    appendVarint(bytes, 8);
    appendFloat(bytes, 1.0F);
    appendFloat(bytes, -2.5F);
    auto decoded = decodeFields(bytes);
    CHECK(static_cast<bool>(decoded));
    if (!decoded) return;
    const std::vector<Field> fields = std::move(decoded).value();
    auto values = packedFloat32(firstField(fields, 1));
    CHECK(static_cast<bool>(values));
    if (values) {
        const std::vector<float> list = std::move(values).value();
        CHECK(list.size() == 2);
        if (list.size() == 2) {
            CHECK(list[0] == 1.0F);
            CHECK(list[1] == -2.5F);
        }
    }

    // 长度不是 4 的倍数。
    std::vector<std::uint8_t> ragged;
    appendKey(ragged, 1, 2);
    appendVarint(ragged, 5);
    ragged.insert(ragged.end(), {1, 2, 3, 4, 5});
    auto raggedFields = decodeFields(ragged);
    CHECK(static_cast<bool>(raggedFields));
    if (raggedFields) {
        const std::vector<Field> list = std::move(raggedFields).value();
        CHECK(!packedFloat32(firstField(list, 1)));
    }

    // 含 NaN。
    std::vector<std::uint8_t> nonFinite;
    appendKey(nonFinite, 1, 2);
    appendVarint(nonFinite, 4);
    appendFloat(nonFinite, std::nanf(""));
    auto nonFiniteFields = decodeFields(nonFinite);
    CHECK(static_cast<bool>(nonFiniteFields));
    if (nonFiniteFields) {
        const std::vector<Field> list = std::move(nonFiniteFields).value();
        CHECK(!packedFloat32(firstField(list, 1)));
    }
}

void testProto3ImplicitPresenceReadsAsZero() {
    // 空 message：字段缺失。proto3 的 getter 语义是 0，不是“缺项”。
    const std::vector<Field> empty;
    auto implicit = proto3Float32(empty, 1);
    CHECK(static_cast<bool>(implicit));
    if (implicit) CHECK(std::move(implicit).value() == 0.0F);
    // 显式 presence 的读法在同一个输入上必须说“没有”。
    CHECK(!presentFloat32(empty, 1).has_value());

    std::vector<std::uint8_t> bytes;
    appendKey(bytes, 1, 5);
    appendFloat(bytes, 3.25F);
    auto decoded = decodeFields(bytes);
    CHECK(static_cast<bool>(decoded));
    if (!decoded) return;
    const std::vector<Field> fields = std::move(decoded).value();
    auto present = proto3Float32(fields, 1);
    CHECK(static_cast<bool>(present));
    if (present) CHECK(std::move(present).value() == 3.25F);
    CHECK(presentFloat32(fields, 1).value_or(0.0F) == 3.25F);

    // 非有限值即使存在也要拒绝。
    std::vector<std::uint8_t> infinite;
    appendKey(infinite, 1, 5);
    appendFloat(infinite, std::numeric_limits<float>::infinity());
    auto infiniteFields = decodeFields(infinite);
    CHECK(static_cast<bool>(infiniteFields));
    if (infiniteFields) {
        const std::vector<Field> list = std::move(infiniteFields).value();
        CHECK(!proto3Float32(list, 1));
        CHECK(!presentFloat32(list, 1).has_value());
    }
}

}  // namespace

int main() {
    testEveryWireTypeDecodes();
    testRepeatedFieldsKeepTheirOrder();
    testMalformedInputIsRejected();
    testEmptyInputDecodesToNoFields();
    testPackedFloatsRejectBadLengthsAndValues();
    testProto3ImplicitPresenceReadsAsZero();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "protobuf wire contract ok\n";
    return 0;
}
