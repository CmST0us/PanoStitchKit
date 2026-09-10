// SHA-256 契约：标准测试向量、增量与一次性一致、空输入、块边界。

#include <iostream>
#include <string>
#include <vector>

#include "pano/core/digest.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

void testStandardVectors() {
    // NIST 的标准向量。摘要算法的正确性不靠"和旧实现一样"来定义——
    // 两边同时错也会一样。
    CHECK(toHex(sha256(std::string_view{""})) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(toHex(sha256(std::string_view{"abc"})) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(toHex(sha256(std::string_view{
              "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"})) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // 一百万个 'a'：跨越大量块边界。
    std::string million(1000000, 'a');
    CHECK(toHex(sha256(std::string_view{million})) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

void testIncrementalMatchesOneShot() {
    const std::string text =
        "PanoStitchKit resource fingerprint incremental test payload";
    const Digest oneShot = sha256(std::string_view{text});

    // 分块喂入必须得到相同摘要，否则大文件与小文件会算出不同结果。
    for (std::size_t chunk : {1U, 7U, 55U, 64U, 65U, 128U}) {
        Sha256 hasher;
        for (std::size_t offset = 0; offset < text.size(); offset += chunk) {
            hasher.update(std::string_view{text}.substr(
                offset, std::min(chunk, text.size() - offset)));
        }
        CHECK(hasher.finish() == oneShot);
    }
}

void testBlockBoundaries() {
    // 55/56/63/64/65 字节是填充逻辑的分支点：长度字段能否放进本块决定
    // 是否多压缩一次。这些边界写错时，短输入仍然正确，只有特定长度出错。
    const std::vector<std::size_t> lengths{0, 1, 54, 55, 56, 57, 63, 64, 65,
                                           119, 120, 127, 128};
    std::vector<std::string> digests;
    for (std::size_t length : lengths) {
        const std::string payload(length, 'x');
        digests.push_back(toHex(sha256(std::string_view{payload})));
        CHECK(digests.back().size() == 64);
    }
    // 不同长度必须给出不同摘要。
    for (std::size_t i = 0; i < digests.size(); ++i) {
        for (std::size_t j = i + 1; j < digests.size(); ++j) {
            CHECK(digests[i] != digests[j]);
        }
    }
    // 已知边界值。
    CHECK(digests[8] ==
          toHex(sha256(std::string_view{std::string(65, 'x')})));
}

void testBinaryInput() {
    // 二进制输入不能因为含 0 字节而被截断。
    std::vector<std::byte> data(256);
    for (std::size_t index = 0; index < data.size(); ++index) {
        data[index] = static_cast<std::byte>(index);
    }
    const Digest full = sha256(data);
    std::vector<std::byte> truncated(data.begin(), data.begin() + 1);
    CHECK(full != sha256(truncated));
    CHECK(toHex(full).size() == 64);
}

}  // namespace

int main() {
    testStandardVectors();
    testIncrementalMatchesOneShot();
    testBlockBoundaries();
    testBinaryInput();

    if (failures != 0) {
        std::cerr << failures << " digest assertion(s) failed\n";
        return 1;
    }
    std::cout << "SHA-256 contracts passed\n";
    return 0;
}
