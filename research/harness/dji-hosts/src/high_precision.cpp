#include "panostitchkit/harness/high_precision.hpp"
#include "panostitchkit/dji_studio_resources.hpp"

#include "ml_fis_runtime_lease.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <utility>

#if defined(__APPLE__) && defined(__aarch64__)
#include <dlfcn.h>
#include <unistd.h>

#include <filesystem>
#endif

namespace panostitchkit {

static_assert(static_cast<int>(DjiHighPrecisionState::ready) == 0);
static_assert(static_cast<int>(DjiHighPrecisionState::initialization_failed) == 1);
static_assert(static_cast<int>(DjiHighPrecisionState::image_info_failed) == 2);
static_assert(static_cast<int>(DjiHighPrecisionState::step_a_failed) == 3);
static_assert(static_cast<int>(DjiHighPrecisionState::step_b_failed) == 4);

Status DjiHighPrecisionBgraView::validate() const {
    if (data == nullptr || width == 0 || height == 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision BGRA8 视图缺少数据或尺寸为空");
    }
    if (width > std::numeric_limits<std::size_t>::max() / 4U ||
        row_stride < width * 4U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision BGRA8 行跨度小于紧密四通道行宽");
    }
    const std::size_t tight_row = width * 4U;
    if (height > 1U &&
        row_stride >
            (std::numeric_limits<std::size_t>::max() - tight_row) /
                (height - 1U)) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "HighPrecision BGRA8 视图的末行地址计算溢出");
    }
    return Status::success();
}

namespace {

#if defined(__APPLE__) && defined(__aarch64__)

constexpr char kMlFisSha256[] =
    "308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278";
constexpr char kInferenceDependencySha256[] =
    "ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9";

struct Fingerprint {
    const char* relative_path;
    const char* sha256;
};

constexpr std::array<Fingerprint, 3> kConfigFingerprints{{
    {"fis_cfg.json.eng.enc",
     "d4fd3284fad3210c1162836cf0964ef2f050ef02331baf249b436366921c93f5"},
    {"vpf_cfg.json.eng.enc",
     "74e95ba63c9b535e1563e2d34564b70e29bc433cd35545ac2d7398e73527de02"},
    {"vpf_storage.json",
     "f2a71b8d422a3a7f4a44421c56fa28019ae14da00d4351aaee32021b0bd91a26"},
}};

constexpr std::array<Fingerprint, 10> kCommonModelFingerprints{{
    {"NNBackbone.mlmodelc/analytics/coremldata.bin.eng.enc",
     "a1cf0456ac0d8f8080467b2c7f947a024e596caeb2705a02b04d23c5bddb10e5"},
    {"NNBackbone.mlmodelc/coremldata.bin.eng.enc",
     "3f4fe06baceaa4fc9d70aaf017378a6680f39e8e93271aca1d5712942f9f1438"},
    {"NNBackbone.mlmodelc/metadata.json.eng.enc",
     "5aba85944ebbb6b5571e72d1c7fc9bf867e496f704dfd424f402c4d6058bdb01"},
    {"NNBackbone.mlmodelc/model.mil.eng.enc",
     "33692b60c9c4e3d14d28ac0b4939dc2774f8f4fd1cf7d08e1b785c61460b6f2a"},
    {"NNBackbone.mlmodelc/weights/weight.bin.eng.enc",
     "f6909f645fe9516cdc4d6af7bb62535d0680efa86284ab84daf2b35263e896b3"},
    {"NNFlow.mlmodelc/analytics/coremldata.bin.eng.enc",
     "5f5c081b43cc8a6f5c2997e38e6af32969c4bcebd44c73cee884f8ec82808889"},
    {"NNFlow.mlmodelc/coremldata.bin.eng.enc",
     "37b392d73698984d3e889cd7cabfd39dbc18685666c578389832aceb11ec86de"},
    {"NNFlow.mlmodelc/metadata.json.eng.enc",
     "4f9e49811d8a76ffec86ef912844254a45d63027a5bf5aa5e29b841f9eb8a0a5"},
    {"NNFlow.mlmodelc/model.mil.eng.enc",
     "9b0a3f05a28198502c042f615a0160455e2bb5271cbc2025affe51a5f4bac909"},
    {"NNFlow.mlmodelc/weights/weight.bin.eng.enc",
     "2e56f00ea1d3ccdf6266552941f2961e7e1d002fd5f964e8ff5fa39e415fbbd6"},
}};

constexpr std::array<Fingerprint, 10> k3840ModelFingerprints{{
    {"PostProcesser+OnlyBlending_384x3840.mlmodelc/analytics/coremldata.bin.eng.enc",
     "0d89f7144fb9a801d63146db6d60f9dbe6257149a7abb948a3899eb0023b2e7a"},
    {"PostProcesser+OnlyBlending_384x3840.mlmodelc/coremldata.bin.eng.enc",
     "836d013d103c07acdb6ffa035ca56496500318c4b395cd354904a0335f734e1c"},
    {"PostProcesser+OnlyBlending_384x3840.mlmodelc/metadata.json.eng.enc",
     "1721cf1e232a97f82ee68bd52c1ba716d812bdf7ef05b8d609fc4a3cd464156b"},
    {"PostProcesser+OnlyBlending_384x3840.mlmodelc/model.mil.eng.enc",
     "f4fa92d69abbbb41df3b60470cd590f160fc150f7eaeab49c01d910ea64d37ec"},
    {"PostProcesser+OnlyBlending_384x3840.mlmodelc/weights/weight.bin.eng.enc",
     "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5"},
    {"PostProcesser+WithoutBlending_384x3840.mlmodelc/analytics/coremldata.bin.eng.enc",
     "1e8adbd198e17facb5fd48276f03f95c4c82b2881db2ba68c02d15082cc0a491"},
    {"PostProcesser+WithoutBlending_384x3840.mlmodelc/coremldata.bin.eng.enc",
     "dec34be50c06d28ab5b0e7346fe6c3c9a92d3e39b893138ceec8b2d98e4cf83c"},
    {"PostProcesser+WithoutBlending_384x3840.mlmodelc/metadata.json.eng.enc",
     "0d25a8350181cfa0e815e61941073dff9d1c392dcf19885a5a8c2d0f84a4992d"},
    {"PostProcesser+WithoutBlending_384x3840.mlmodelc/model.mil.eng.enc",
     "dfad8a8bb37274c4fa4ce52b677a7ed217c57afc2bdb22ec1867513f1cc6cd8c"},
    {"PostProcesser+WithoutBlending_384x3840.mlmodelc/weights/weight.bin.eng.enc",
     "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa"},
}};

constexpr std::array<Fingerprint, 10> k6000ModelFingerprints{{
    {"PostProcesser+OnlyBlending_600x6000.mlmodelc/analytics/coremldata.bin.eng.enc",
     "980d165d6a939b3c3db7572786c37440de17ffe1d1599c6a4b61adf7b4816942"},
    {"PostProcesser+OnlyBlending_600x6000.mlmodelc/coremldata.bin.eng.enc",
     "fa7a2d3fa68ee54fabb769453fec97f7109f331b58ea296c32e136082e7e0655"},
    {"PostProcesser+OnlyBlending_600x6000.mlmodelc/metadata.json.eng.enc",
     "0f3d695ffd335b9a57d3086e8c35666f99415013bd5a37bb077ed50cba503ecf"},
    {"PostProcesser+OnlyBlending_600x6000.mlmodelc/model.mil.eng.enc",
     "172a0a9caa620f7e8efa0b907ddc305ce9e726de4cb171d2c356f7ea3a31abdb"},
    {"PostProcesser+OnlyBlending_600x6000.mlmodelc/weights/weight.bin.eng.enc",
     "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5"},
    {"PostProcesser+WithoutBlending_600x6000.mlmodelc/analytics/coremldata.bin.eng.enc",
     "c7bb625bc145158193cc84cbc53230a420e68c5f2f853df0c6f0a3e3d0dc1af1"},
    {"PostProcesser+WithoutBlending_600x6000.mlmodelc/coremldata.bin.eng.enc",
     "8a7aeafe98e0e754d5b22bdcd0b75f19f14b391e60b4922a8396999c4eb03b21"},
    {"PostProcesser+WithoutBlending_600x6000.mlmodelc/metadata.json.eng.enc",
     "a59286e247c8b3a71048de45d8d4485a0d182af7cdbc43d53d67be76e487effd"},
    {"PostProcesser+WithoutBlending_600x6000.mlmodelc/model.mil.eng.enc",
     "0e93597eca4abb4070353497fa2d63c1214d0297c89fef4c8dbaff4619440e12"},
    {"PostProcesser+WithoutBlending_600x6000.mlmodelc/weights/weight.bin.eng.enc",
     "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa"},
}};

constexpr std::array<Fingerprint, 10> k7680ModelFingerprints{{
    {"PostProcesser+OnlyBlending_768x7680.mlmodelc/analytics/coremldata.bin.eng.enc",
     "b09c64b144602f0aa8cd099f756fe9156eaad5483263bdc6c946ded8ace522f4"},
    {"PostProcesser+OnlyBlending_768x7680.mlmodelc/coremldata.bin.eng.enc",
     "02cd58c3d695b8c09c055b2a3adddc3a59efd792d387f62696ea7225c47b852f"},
    {"PostProcesser+OnlyBlending_768x7680.mlmodelc/metadata.json.eng.enc",
     "4dd861e3a3e75307871a3bb48025996debb9e57317d1c3ce128568f30c962d23"},
    {"PostProcesser+OnlyBlending_768x7680.mlmodelc/model.mil.eng.enc",
     "121a9d3cde4469e26a787b0862501c97e5def560d1881fc19213b48fdc5a509a"},
    {"PostProcesser+OnlyBlending_768x7680.mlmodelc/weights/weight.bin.eng.enc",
     "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5"},
    {"PostProcesser+WithoutBlending_768x7680.mlmodelc/analytics/coremldata.bin.eng.enc",
     "24ea2fc98aaff03cdf3d2ba542d1ac885ceae504a3bc7652e822ac79be491b80"},
    {"PostProcesser+WithoutBlending_768x7680.mlmodelc/coremldata.bin.eng.enc",
     "265b07ed90be29cc173bc7584f497da462244a377f025dcf01834303389ea36d"},
    {"PostProcesser+WithoutBlending_768x7680.mlmodelc/metadata.json.eng.enc",
     "0e9bd2b51be54396bb60cbc64d5b15492fd25a11d0a95d1c46574bcccea9fe2e"},
    {"PostProcesser+WithoutBlending_768x7680.mlmodelc/model.mil.eng.enc",
     "b5cab6e44466208d014c2c3f9a3fbdfa3fd64d3233bf63e68ecd3b4b3838acfb"},
    {"PostProcesser+WithoutBlending_768x7680.mlmodelc/weights/weight.bin.eng.enc",
     "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa"},
}};

bool isSupportedSize(std::size_t width, std::size_t height) noexcept {
    return (width == 3840 && height == 384) ||
           (width == 6000 && height == 600) ||
           (width == 7680 && height == 768);
}

namespace fs = std::filesystem;

// 小型 SHA-256 只用于校验产品资源；不承担密码协议或密钥派生用途。
class Sha256 {
public:
    void update(const std::uint8_t* data, std::size_t size) noexcept {
        total_bytes_ += size;
        while (size != 0) {
            const std::size_t copied =
                std::min(size, block_.size() - block_size_);
            std::memcpy(block_.data() + block_size_, data, copied);
            block_size_ += copied;
            data += copied;
            size -= copied;
            if (block_size_ == block_.size()) {
                transform(block_.data());
                block_size_ = 0;
            }
        }
    }

    std::array<std::uint8_t, 32> finish() noexcept {
        const std::uint64_t bit_count = total_bytes_ * 8U;
        block_[block_size_++] = 0x80;
        if (block_size_ > 56) {
            std::fill(block_.begin() + block_size_, block_.end(), 0);
            transform(block_.data());
            block_size_ = 0;
        }
        std::fill(block_.begin() + block_size_, block_.begin() + 56, 0);
        for (int index = 0; index < 8; ++index) {
            block_[56 + index] = static_cast<std::uint8_t>(
                bit_count >> static_cast<unsigned>((7 - index) * 8));
        }
        transform(block_.data());

        std::array<std::uint8_t, 32> result{};
        for (std::size_t index = 0; index < state_.size(); ++index) {
            result[index * 4 + 0] =
                static_cast<std::uint8_t>(state_[index] >> 24U);
            result[index * 4 + 1] =
                static_cast<std::uint8_t>(state_[index] >> 16U);
            result[index * 4 + 2] =
                static_cast<std::uint8_t>(state_[index] >> 8U);
            result[index * 4 + 3] =
                static_cast<std::uint8_t>(state_[index]);
        }
        return result;
    }

private:
    static std::uint32_t rotateRight(std::uint32_t value,
                                     unsigned shift) noexcept {
        return (value >> shift) | (value << (32U - shift));
    }

    void transform(const std::uint8_t* block) noexcept {
        static constexpr std::array<std::uint32_t, 64> constants{{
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
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16; ++index) {
            const std::size_t offset = index * 4;
            words[index] =
                (static_cast<std::uint32_t>(block[offset]) << 24U) |
                (static_cast<std::uint32_t>(block[offset + 1]) << 16U) |
                (static_cast<std::uint32_t>(block[offset + 2]) << 8U) |
                static_cast<std::uint32_t>(block[offset + 3]);
        }
        for (std::size_t index = 16; index < words.size(); ++index) {
            const std::uint32_t first = words[index - 15];
            const std::uint32_t second = words[index - 2];
            const std::uint32_t sigma0 =
                rotateRight(first, 7) ^ rotateRight(first, 18) ^ (first >> 3U);
            const std::uint32_t sigma1 =
                rotateRight(second, 17) ^ rotateRight(second, 19) ^
                (second >> 10U);
            words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t index = 0; index < words.size(); ++index) {
            const std::uint32_t sum1 =
                rotateRight(e, 6) ^ rotateRight(e, 11) ^ rotateRight(e, 25);
            const std::uint32_t choice = (e & f) ^ (~e & g);
            const std::uint32_t temporary1 =
                h + sum1 + choice + constants[index] + words[index];
            const std::uint32_t sum0 =
                rotateRight(a, 2) ^ rotateRight(a, 13) ^ rotateRight(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temporary2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary1;
            d = c;
            c = b;
            b = a;
            a = temporary1 + temporary2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    }};
    std::array<std::uint8_t, 64> block_{};
    std::size_t block_size_ = 0;
    std::uint64_t total_bytes_ = 0;
};

Result<std::string> sha256File(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return Status::error(
            ErrorCode::io_error,
            "无法读取 HighPrecision 指纹文件: " + path.string());
    }
    Sha256 hash;
    std::array<std::uint8_t, 64 * 1024> buffer{};
    while (stream) {
        stream.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        const auto count = stream.gcount();
        if (count > 0) {
            hash.update(buffer.data(), static_cast<std::size_t>(count));
        }
    }
    if (!stream.eof()) {
        return Status::error(
            ErrorCode::io_error,
            "读取 HighPrecision 指纹文件失败: " + path.string());
    }
    const auto digest = hash.finish();
    static constexpr char digits[] = "0123456789abcdef";
    std::string text(digest.size() * 2U, '0');
    for (std::size_t index = 0; index < digest.size(); ++index) {
        text[index * 2] = digits[digest[index] >> 4U];
        text[index * 2 + 1] = digits[digest[index] & 0x0fU];
    }
    return text;
}

Status verifyRegularFile(const fs::path& path, const char* expected_hash) {
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "HighPrecision 必需文件不存在或不是普通文件: " + path.string());
    }
    auto actual = sha256File(path);
    if (!actual) {
        return actual.status();
    }
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision 文件指纹不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

template <std::size_t Count>
Status verifyManifest(const fs::path& root,
                      const std::array<Fingerprint, Count>& fingerprints) {
    for (const Fingerprint& fingerprint : fingerprints) {
        const Status status = verifyRegularFile(
            root / fingerprint.relative_path, fingerprint.sha256);
        if (!status) {
            return status;
        }
    }
    return Status::success();
}

Status validateAbsolutePath(const std::string& value, const char* name) {
    if (value.empty()) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string("HighPrecision 必须显式提供路径: ") + name);
    }
    if (!fs::path(value).is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string("HighPrecision 路径必须是绝对路径: ") + name);
    }
    return Status::success();
}

Status validateWritableLogRoot(const std::string& value) {
    Status absolute = validateAbsolutePath(value, "log_root");
    if (!absolute) {
        return absolute;
    }

    // validate 不创建目录；目标尚不存在时检查最接近的已存在父目录。
    fs::path writable_root(value);
    std::error_code error;
    while (!fs::exists(writable_root, error)) {
        if (error) {
            return Status::error(
                ErrorCode::io_error,
                "无法检查 HighPrecision 日志根目录: " +
                    error.message());
        }
        const fs::path parent = writable_root.parent_path();
        if (parent == writable_root || parent.empty()) {
            return Status::error(
                ErrorCode::io_error,
                "HighPrecision 日志根目录没有可检查的父目录");
        }
        writable_root = parent;
    }
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法检查 HighPrecision 日志根目录: " + error.message());
    }
    if (!fs::is_directory(writable_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "HighPrecision 日志根目录或其已存在父路径不是目录");
    }
    if (::access(writable_root.c_str(), W_OK | X_OK) != 0) {
        return Status::error(
            ErrorCode::io_error,
            "HighPrecision 日志根目录或其已存在父目录不可写");
    }
    return Status::success();
}

struct MlImageParam {
    std::int32_t pixel_type = 2;
    std::int32_t reserved = 0;
    std::uint64_t width = 0;
    std::uint64_t height = 0;
    std::uint64_t row_stride = 0;
};

struct MlConfigParam {
    const char* config_root = nullptr;
    const char* model_root = nullptr;
    const char* log_root = nullptr;
};

struct MlImageSize {
    std::uint64_t width = 0;
    std::uint64_t height = 0;
};

static_assert(sizeof(MlImageParam) == 32);
static_assert(offsetof(MlImageParam, width) == 8);
static_assert(offsetof(MlImageParam, height) == 16);
static_assert(offsetof(MlImageParam, row_stride) == 24);
static_assert(sizeof(MlConfigParam) == 24);
static_assert(sizeof(MlImageSize) == 16);

using InitFunction = int (*)(MlImageParam*, MlConfigParam*, void**);
using GetInfoFunction = int (*)(void*, MlImageParam*, MlImageSize*);
using StepAFunction = int (*)(void*, void*, void*, bool, void*, void*);
using StepBFunction = int (*)(void*, void*, void*, bool, void*);
using DeinitFunction = int (*)(void*);

template <typename Function>
Result<Function> loadSymbol(void* image, const char* name) {
    dlerror();
    void* symbol = dlsym(image, name);
    const char* error = dlerror();
    if (symbol == nullptr || error != nullptr) {
        return Status::error(
            ErrorCode::unsupported,
            std::string("ml_fis 缺少 DJI Studio 1.1.45 C ABI 符号 ") +
                name + ": " + (error == nullptr ? "未知错误" : error));
    }
    return reinterpret_cast<Function>(symbol);
}

#endif

}  // 匿名命名空间

namespace {

#if defined(__APPLE__) && defined(__aarch64__)
Result<DjiHighPrecisionOptions> resolveHighPrecisionOptions(
    const DjiHighPrecisionOptions& requested) {
    DjiHighPrecisionOptions resolved = requested;
    auto model_root = resolveDjiStudio1145HighPrecisionModelRoot(
        requested.paths.model_root);
    if (!model_root) {
        return model_root.status();
    }
    auto config_root = resolveDjiStudio1145HighPrecisionConfigRoot(
        requested.paths.config_root);
    if (!config_root) {
        return config_root.status();
    }
    resolved.paths.model_root = std::move(model_root).value();
    resolved.paths.config_root = std::move(config_root).value();
    return resolved;
}

Status validateResolvedHighPrecisionResources(
    const DjiHighPrecisionOptions& options) {
    if (!isSupportedSize(options.seam_width, options.seam_height)) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision 只接受产品发布的 3840x384、6000x600、7680x768");
    }
    const std::array<std::pair<const std::string*, const char*>, 4> paths{{
        {&options.paths.ml_fis_library, "ml_fis_library"},
        {&options.paths.inference_dependency_library,
         "inference_dependency_library"},
        {&options.paths.model_root, "model_root"},
        {&options.paths.config_root, "config_root"},
    }};
    for (const auto& path : paths) {
        const Status status = validateAbsolutePath(*path.first, path.second);
        if (!status) {
            return status;
        }
    }
    Status log_root = validateWritableLogRoot(options.paths.log_root);
    if (!log_root) {
        return log_root;
    }

    std::error_code error;
    if (!fs::is_directory(options.paths.model_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "HighPrecision 模型根目录不存在或不是目录");
    }
    error.clear();
    if (!fs::is_directory(options.paths.config_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "HighPrecision 配置根目录不存在或不是目录");
    }

    Status status = verifyRegularFile(
        options.paths.ml_fis_library, kMlFisSha256);
    if (!status) {
        return status;
    }
    status = verifyRegularFile(
        options.paths.inference_dependency_library,
        kInferenceDependencySha256);
    if (!status) {
        return status;
    }
    status = verifyManifest(
        fs::path(options.paths.config_root), kConfigFingerprints);
    if (!status) {
        return status;
    }
    status = verifyManifest(
        fs::path(options.paths.model_root), kCommonModelFingerprints);
    if (!status) {
        return status;
    }
    if (options.seam_width == 3840) {
        return verifyManifest(
            fs::path(options.paths.model_root), k3840ModelFingerprints);
    }
    if (options.seam_width == 6000) {
        return verifyManifest(
            fs::path(options.paths.model_root), k6000ModelFingerprints);
    }
    return verifyManifest(
        fs::path(options.paths.model_root), k7680ModelFingerprints);
}
#endif

}  // 匿名命名空间

Status validateDjiHighPrecision1145Resources(
    const DjiHighPrecisionOptions& requested) {
#if !defined(__APPLE__) || !defined(__aarch64__)
    (void)requested;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 HighPrecision 仅验证 macOS arm64");
#else
    auto resolved = resolveHighPrecisionOptions(requested);
    if (!resolved) {
        return resolved.status();
    }
    return validateResolvedHighPrecisionResources(resolved.value());
#endif
}

class DjiHighPrecisionHost::Impl {
public:
    std::mutex operation_mutex;
    std::atomic<int> state{
        static_cast<int>(DjiHighPrecisionState::uninitialized)};
    std::atomic<bool> first_frame{false};
    std::atomic<std::uint64_t> frame_count{0};
    std::atomic<std::size_t> seam_width{0};
    std::atomic<std::size_t> seam_height{0};

#if defined(__APPLE__) && defined(__aarch64__)
    DjiHighPrecisionOptions options;
    void* dependency_image = nullptr;
    void* backend_image = nullptr;
    void* handle = nullptr;
    InitFunction initialize = nullptr;
    GetInfoFunction get_info = nullptr;
    StepAFunction step_a = nullptr;
    StepBFunction step_b = nullptr;
    DeinitFunction deinitialize = nullptr;
    internal::DjiMlFisRuntimeLease ml_fis_lease;
    std::vector<std::uint8_t> packed_first;
    std::vector<std::uint8_t> packed_second;
    std::vector<std::uint8_t> warped_first;
    std::vector<std::uint8_t> warped_second;
    std::vector<std::uint8_t> stitched;

    void releaseHandle() noexcept {
        if (handle != nullptr && deinitialize != nullptr) {
            deinitialize(handle);
        }
        handle = nullptr;
    }

    void releaseLibraries() noexcept {
        if (backend_image != nullptr) {
            dlclose(backend_image);
            backend_image = nullptr;
        }
        if (dependency_image != nullptr) {
            dlclose(dependency_image);
            dependency_image = nullptr;
        }
        initialize = nullptr;
        get_info = nullptr;
        step_a = nullptr;
        step_b = nullptr;
        deinitialize = nullptr;
    }

#endif

    void resetUnlocked() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
        releaseHandle();
        releaseLibraries();
        ml_fis_lease.release();
        options = {};
        packed_first.clear();
        packed_second.clear();
        warped_first.clear();
        warped_second.clear();
        stitched.clear();
#endif
        state.store(static_cast<int>(DjiHighPrecisionState::uninitialized));
        first_frame.store(false);
        frame_count.store(0);
        seam_width.store(0);
        seam_height.store(0);
    }
};

DjiHighPrecisionHost::DjiHighPrecisionHost()
    : impl_(std::make_unique<Impl>()) {}

DjiHighPrecisionHost::~DjiHighPrecisionHost() {
    reset();
}

DjiHighPrecisionHost::DjiHighPrecisionHost(
    DjiHighPrecisionHost&&) noexcept = default;

DjiHighPrecisionHost& DjiHighPrecisionHost::operator=(
    DjiHighPrecisionHost&& other) noexcept {
    if (this != &other) {
        reset();
        impl_ = std::move(other.impl_);
    }
    return *this;
}

Status DjiHighPrecisionHost::initialize(
    const DjiHighPrecisionOptions& requested) {
    if (impl_ == nullptr) {
        impl_ = std::make_unique<Impl>();
    }
    std::lock_guard<std::mutex> operation_lock(impl_->operation_mutex);
    impl_->resetUnlocked();
    impl_->state.store(
        static_cast<int>(DjiHighPrecisionState::initialization_failed));

#if !defined(__APPLE__) || !defined(__aarch64__)
    (void)requested;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 HighPrecision 仅验证 macOS arm64");
#else
    auto resolved = resolveHighPrecisionOptions(requested);
    if (!resolved) {
        return resolved.status();
    }
    DjiHighPrecisionOptions resolved_options =
        std::move(resolved).value();
    const Status resource_status =
        validateResolvedHighPrecisionResources(resolved_options);
    if (!resource_status) {
        return resource_status;
    }

    Status lease = impl_->ml_fis_lease.acquire("DjiHighPrecisionHost");
    if (!lease) {
        return lease;
    }
    impl_->options = std::move(resolved_options);
    const DjiHighPrecisionOptions& options = impl_->options;

    std::error_code filesystem_error;
    fs::create_directories(options.paths.log_root, filesystem_error);
    if (filesystem_error ||
        !fs::is_directory(options.paths.log_root, filesystem_error) ||
        ::access(options.paths.log_root.c_str(), W_OK | X_OK) != 0) {
        impl_->resetUnlocked();
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::initialization_failed));
        return Status::error(
            ErrorCode::io_error,
            "无法创建或访问 HighPrecision 可写日志根目录");
    }

    impl_->dependency_image = dlopen(
        options.paths.inference_dependency_library.c_str(),
        RTLD_NOW | RTLD_GLOBAL);
    if (impl_->dependency_image == nullptr) {
        const char* error = dlerror();
        const std::string message =
            error == nullptr ? "未知动态加载错误" : error;
        impl_->resetUnlocked();
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::initialization_failed));
        return Status::error(
            ErrorCode::unsupported,
            "无法加载显式 inference 依赖: " + message);
    }
    impl_->backend_image = dlopen(
        options.paths.ml_fis_library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (impl_->backend_image == nullptr) {
        const char* error = dlerror();
        const std::string message =
            error == nullptr ? "未知动态加载错误" : error;
        impl_->resetUnlocked();
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::initialization_failed));
        return Status::error(
            ErrorCode::unsupported,
            "无法加载显式 ml_fis: " + message);
    }

    auto initialize = loadSymbol<InitFunction>(
        impl_->backend_image, "ML_ImageStitcherInit");
    auto get_info = loadSymbol<GetInfoFunction>(
        impl_->backend_image, "ML_GetStitcherImageInfo");
    auto step_a = loadSymbol<StepAFunction>(
        impl_->backend_image, "ML_ImageStitcherProcessStepA");
    auto step_b = loadSymbol<StepBFunction>(
        impl_->backend_image, "ML_ImageStitcherProcessStepB");
    auto deinitialize = loadSymbol<DeinitFunction>(
        impl_->backend_image, "ML_ImageStitcherDeInit");
    if (!initialize || !get_info || !step_a || !step_b || !deinitialize) {
        const Status symbol_status = !initialize ? initialize.status()
            : !get_info ? get_info.status()
            : !step_a ? step_a.status()
            : !step_b ? step_b.status()
            : deinitialize.status();
        impl_->resetUnlocked();
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::initialization_failed));
        return symbol_status;
    }
    impl_->initialize = initialize.value();
    impl_->get_info = get_info.value();
    impl_->step_a = step_a.value();
    impl_->step_b = step_b.value();
    impl_->deinitialize = deinitialize.value();

    // C ABI 的 source 是完整双鱼眼画布，不是 seam：
    // 3840×1920、6000×3000、7680×3840。配置中的 slice_ratio=0.2
    // 再导出三组 seam 高度。
    MlImageParam source;
    source.width = options.seam_width;
    source.height = options.seam_width / 2U;
    source.row_stride = source.width * 4U;
    MlConfigParam config{
        impl_->options.paths.config_root.c_str(),
        impl_->options.paths.model_root.c_str(),
        impl_->options.paths.log_root.c_str(),
    };
    const int init_result =
        impl_->initialize(&source, &config, &impl_->handle);
    if (init_result != 0 || impl_->handle == nullptr) {
        impl_->releaseHandle();
        return Status::error(
            ErrorCode::io_error,
            "ML_ImageStitcherInit 失败，产品返回码=" +
                std::to_string(init_result));
    }

    MlImageParam destination;
    MlImageSize expected;
    const int info_result =
        impl_->get_info(impl_->handle, &destination, &expected);
    if (info_result != 0) {
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::image_info_failed));
        impl_->releaseHandle();
        return Status::error(
            ErrorCode::io_error,
            "ML_GetStitcherImageInfo 失败，产品返回码=" +
                std::to_string(info_result));
    }
    if (destination.pixel_type != 2 ||
        destination.width != options.seam_width ||
        destination.height != options.seam_height ||
        destination.row_stride != options.seam_width * 4U ||
        expected.width != options.seam_width ||
        expected.height != options.seam_height) {
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::image_info_failed));
        impl_->releaseHandle();
        return Status::error(
            ErrorCode::unsupported,
            "ml_fis GetInfo 布局或尺寸与 DJI Studio 1.1.45 ABI 不一致");
    }
    if (options.seam_height >
        std::numeric_limits<std::size_t>::max() /
            destination.row_stride) {
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::image_info_failed));
        impl_->releaseHandle();
        return Status::error(
            ErrorCode::out_of_bounds,
            "HighPrecision 输出字节数溢出 size_t");
    }
    const std::size_t byte_count =
        static_cast<std::size_t>(destination.row_stride) *
        options.seam_height;
    impl_->packed_first.resize(byte_count);
    impl_->packed_second.resize(byte_count);
    impl_->warped_first.resize(byte_count);
    impl_->warped_second.resize(byte_count);
    impl_->stitched.resize(byte_count);
    impl_->seam_width.store(options.seam_width);
    impl_->seam_height.store(options.seam_height);
    impl_->first_frame.store(true);
    impl_->frame_count.store(0);
    impl_->state.store(static_cast<int>(DjiHighPrecisionState::ready));
    return Status::success();
#endif
}

Result<DjiHighPrecisionBgraImage> DjiHighPrecisionHost::stitch(
    const DjiHighPrecisionBgraView& first,
    const DjiHighPrecisionBgraView& second) {
    if (impl_ == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision Host 尚未初始化");
    }
    std::lock_guard<std::mutex> lock(impl_->operation_mutex);
    if (impl_->state.load() !=
        static_cast<int>(DjiHighPrecisionState::ready)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision Host 不处于可运行状态，state=" +
                std::to_string(impl_->state.load()));
    }
    const Status first_status = first.validate();
    if (!first_status) {
        return first_status;
    }
    const Status second_status = second.validate();
    if (!second_status) {
        return second_status;
    }
    const std::size_t width = impl_->seam_width.load();
    const std::size_t height = impl_->seam_height.load();
    if (first.width != width || first.height != height ||
        second.width != width || second.height != height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 输入尺寸必须与初始化 seam 尺寸完全一致");
    }

#if !defined(__APPLE__) || !defined(__aarch64__)
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 HighPrecision 仅验证 macOS arm64");
#else
    const std::size_t tight_row = width * 4U;
    for (std::size_t row = 0; row < height; ++row) {
        std::memcpy(impl_->packed_first.data() + row * tight_row,
                    first.data + row * first.row_stride,
                    tight_row);
        std::memcpy(impl_->packed_second.data() + row * tight_row,
                    second.data + row * second.row_stride,
                    tight_row);
    }

    const bool first_frame = impl_->first_frame.load();
    const int step_a_result = impl_->step_a(
        impl_->handle,
        impl_->packed_first.data(),
        impl_->packed_second.data(),
        first_frame,
        impl_->warped_first.data(),
        impl_->warped_second.data());
    if (step_a_result != 0) {
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::step_a_failed));
        impl_->releaseHandle();
        return Status::error(
            ErrorCode::io_error,
            "ML_ImageStitcherProcessStepA 失败，产品返回码=" +
                std::to_string(step_a_result));
    }

    const int step_b_result = impl_->step_b(
        impl_->handle,
        impl_->warped_first.data(),
        impl_->warped_second.data(),
        first_frame,
        impl_->stitched.data());
    if (step_b_result != 0) {
        impl_->state.store(
            static_cast<int>(DjiHighPrecisionState::step_b_failed));
        impl_->releaseHandle();
        return Status::error(
            ErrorCode::io_error,
            "ML_ImageStitcherProcessStepB 失败，产品返回码=" +
                std::to_string(step_b_result));
    }

    impl_->first_frame.store(false);
    impl_->frame_count.fetch_add(1);
    DjiHighPrecisionBgraImage output;
    output.width = width;
    output.height = height;
    output.row_stride = tight_row;
    output.pixels = impl_->stitched;
    return output;
#endif
}

void DjiHighPrecisionHost::reset() noexcept {
    if (impl_ == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->operation_mutex);
    impl_->resetUnlocked();
}

DjiHighPrecisionState DjiHighPrecisionHost::state() const noexcept {
    return impl_ == nullptr
        ? DjiHighPrecisionState::uninitialized
        : static_cast<DjiHighPrecisionState>(impl_->state.load());
}

bool DjiHighPrecisionHost::firstFrame() const noexcept {
    return impl_ != nullptr && impl_->first_frame.load();
}

std::uint64_t DjiHighPrecisionHost::frameCount() const noexcept {
    return impl_ == nullptr ? 0 : impl_->frame_count.load();
}

std::size_t DjiHighPrecisionHost::seamWidth() const noexcept {
    return impl_ == nullptr ? 0 : impl_->seam_width.load();
}

std::size_t DjiHighPrecisionHost::seamHeight() const noexcept {
    return impl_ == nullptr ? 0 : impl_->seam_height.load();
}

}  // panostitchkit 命名空间
