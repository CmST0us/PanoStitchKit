// 迁移等价性：新的 pano::Core binary16 转换与旧的
// panostitchkit::convertUnorm16ToIeee754Binary16 逐位相同。
//
// 这是每一次算法迁移都要有的那一步。没有它，"迁移完成"只是"新代码能编译"。
// 转换的输入空间只有 65536 个位型，因此这里穷举，不抽样。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <vector>

#include "panostitchkit/unorm16_half.hpp"
#include "pano/core/half.hpp"

namespace {

int failures = 0;
int reported = 0;

void report(const char* what, std::uint32_t input, std::uint16_t legacy,
            std::uint16_t migrated) {
    if (++reported <= 10) {
        std::cerr << what << ": input=0x" << std::hex << input << " legacy=0x"
                  << legacy << " migrated=0x" << migrated << std::dec << '\n';
    }
    ++failures;
}

std::vector<std::uint16_t> allBitPatterns() {
    std::vector<std::uint16_t> values(65536);
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<std::uint16_t>(index);
    }
    return values;
}

void compareUnormToHalf() {
    const std::vector<std::uint16_t> input = allBitPatterns();
    std::vector<std::uint16_t> legacy(input.size());
    std::vector<std::uint16_t> migrated(input.size());

    const panostitchkit::Status legacyStatus =
        panostitchkit::convertUnorm16ToIeee754Binary16(
            input.data(), legacy.data(), input.size());
    if (!legacyStatus.ok()) {
        std::cerr << "legacy conversion failed: " << legacyStatus.message
                  << '\n';
        ++failures;
        return;
    }
    const pano::Status migratedStatus =
        pano::convertUnorm16ToBinary16(input, migrated);
    if (!migratedStatus.hasValue()) {
        std::cerr << "migrated conversion failed: "
                  << migratedStatus.error().describe() << '\n';
        ++failures;
        return;
    }
    for (std::size_t index = 0; index < input.size(); ++index) {
        if (legacy[index] != migrated[index]) {
            report("unorm16->binary16", static_cast<std::uint32_t>(index),
                   legacy[index], migrated[index]);
        }
    }
}

void compareHalfToUnorm() {
    const std::vector<std::uint16_t> input = allBitPatterns();
    std::vector<std::uint16_t> legacy(input.size());
    std::vector<std::uint16_t> migrated(input.size());

    const panostitchkit::Status legacyStatus =
        panostitchkit::convertIeee754Binary16ToUnorm16(
            input.data(), legacy.data(), input.size());
    if (!legacyStatus.ok()) {
        std::cerr << "legacy conversion failed: " << legacyStatus.message
                  << '\n';
        ++failures;
        return;
    }
    const pano::Status migratedStatus =
        pano::convertBinary16ToUnorm16(input, migrated);
    if (!migratedStatus.hasValue()) {
        std::cerr << "migrated conversion failed: "
                  << migratedStatus.error().describe() << '\n';
        ++failures;
        return;
    }
    for (std::size_t index = 0; index < input.size(); ++index) {
        if (legacy[index] != migrated[index]) {
            report("binary16->unorm16", static_cast<std::uint32_t>(index),
                   legacy[index], migrated[index]);
        }
    }
}

void compareRoundTrip() {
    // 往返一次同样要逐位相同：单向相同但往返不同，说明两边在端点上的
    // 处理有分歧。
    const std::vector<std::uint16_t> input = allBitPatterns();
    std::vector<std::uint16_t> legacy = input;
    std::vector<std::uint16_t> migrated = input;

    (void)panostitchkit::convertUnorm16ToIeee754Binary16InPlace(legacy.data(),
                                                                legacy.size());
    (void)panostitchkit::convertIeee754Binary16ToUnorm16InPlace(legacy.data(),
                                                                legacy.size());
    (void)pano::convertUnorm16ToBinary16(migrated, migrated);
    (void)pano::convertBinary16ToUnorm16(migrated, migrated);

    for (std::size_t index = 0; index < input.size(); ++index) {
        if (legacy[index] != migrated[index]) {
            report("round trip", static_cast<std::uint32_t>(index),
                   legacy[index], migrated[index]);
        }
    }
}

}  // namespace

int main() {
    compareUnormToHalf();
    compareHalfToUnorm();
    compareRoundTrip();

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "binary16 migration is bit-identical to the legacy "
                 "implementation (backend="
              << static_cast<int>(
                     panostitchkit::unorm16HalfConversionBackend())
              << ", exhaustive over 65536 patterns)\n";
    return 0;
}
