// 迁移等价性：pano::Sha256 与旧的 internal::Sha256 逐字节相同。
//
// 摘要算法的正确性由标准向量定义（在模块自身的契约测试里），这里只验证
// 迁移没有改变行为——两者对同一输入给出同一摘要。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../src/internal/nn_sha256.hpp"
#include "pano/core/digest.hpp"

namespace {

int failures = 0;
int reported = 0;

void compare(const std::vector<std::uint8_t>& payload, const char* label) {
    panostitchkit::internal::Sha256 legacyHasher;
    legacyHasher.update(payload.data(), payload.size());
    const std::array<std::uint8_t, 32> legacy = legacyHasher.finish();

    pano::Sha256 migratedHasher;
    migratedHasher.update(std::span<const std::byte>{
        reinterpret_cast<const std::byte*>(payload.data()), payload.size()});
    const pano::Digest migrated = migratedHasher.finish();

    if (legacy == migrated) return;
    if (++reported <= 5) {
        std::cerr << label << ": size=" << payload.size()
                  << " digests differ\n";
    }
    ++failures;
}

}  // namespace

int main() {
    // 块边界与填充分支。
    for (std::size_t length = 0; length <= 200; ++length) {
        std::vector<std::uint8_t> payload(length);
        for (std::size_t index = 0; index < length; ++index) {
            payload[index] = static_cast<std::uint8_t>(index * 31U + 7U);
        }
        compare(payload, "boundary");
    }

    // 固定种子的随机负载，覆盖多块与非对齐长度。
    std::mt19937 generator{0x5348413aU};
    std::uniform_int_distribution<unsigned> bytes(0, 255);
    for (std::size_t round = 0; round < 32; ++round) {
        const std::size_t length = 1 + generator() % 8192;
        std::vector<std::uint8_t> payload(length);
        for (std::uint8_t& byte : payload) {
            byte = static_cast<std::uint8_t>(bytes(generator));
        }
        compare(payload, "random");
    }

    // 大负载：跨越大量块。
    compare(std::vector<std::uint8_t>(1000000, 'a'), "million");

    if (failures != 0) {
        std::cerr << failures << " migration mismatch(es)\n";
        return 1;
    }
    std::cout << "SHA-256 migration matches the legacy implementation\n";
    return 0;
}
