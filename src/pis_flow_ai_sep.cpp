#include "panostitchkit/pis_flow_ai_sep.hpp"

#include "panostitchkit/dji_studio_resources.hpp"
#include "configuration_generation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(__APPLE__) && defined(__aarch64__)
#include <dlfcn.h>

#include <filesystem>
#endif

namespace panostitchkit {

Status validateDjiPisFlowAiSepCpstAlphaHeights(
    std::int32_t ext_alpha_h,
    std::int32_t edge_ext_alpha_h,
    std::size_t cpst_source_height) {
    if (cpst_source_height == 0U) {
        return Status::error(ErrorCode::invalid_argument,
                             "CPST 源图高度不能为零");
    }
    if (ext_alpha_h < 0 || edge_ext_alpha_h < 0 ||
        static_cast<std::size_t>(ext_alpha_h) > cpst_source_height ||
        static_cast<std::size_t>(edge_ext_alpha_h) > cpst_source_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "CPST alpha 高度超出 CPST 源图高度");
    }
    return Status::success();
}

Status DjiPisFlowAiSepCpstPayload::validate() const {
    if (!valid) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep CPST payload 未标记为有效");
    }
    if (factor_width == 0U || ext_alpha_h < 0 || edge_ext_alpha_h < 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep CPST factor 宽度为空或 alpha 宽度为负");
    }

    const std::array<const std::vector<float>*, 8U> base_factors{{
        &y00,
        &cr00,
        &cb00,
        &y01,
        &cr01,
        &cb01,
        &mean_gray00,
        &mean_gray01,
    }};
    if (!std::all_of(base_factors.begin(),
                     base_factors.end(),
                     [this](const std::vector<float>* values) {
                         return values->size() == factor_width;
                     })) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep CPST 普通 factor/mean 宽度不一致");
    }
    const std::size_t alpha_width =
        static_cast<std::size_t>(ext_alpha_h);
    if (alpha00.size() != alpha_width || alpha01.size() != alpha_width) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep CPST alpha 宽度不一致");
    }

    const std::array<const std::vector<float>*, 8U> edge_values{{
        &edge_y_00,
        &edge_cr_00,
        &edge_cb_00,
        &edge_y_01,
        &edge_cr_01,
        &edge_cb_01,
        &edge_alpha_00,
        &edge_alpha_01,
    }};
    const std::size_t edge_alpha_width =
        static_cast<std::size_t>(edge_ext_alpha_h);
    if (edge_alpha_width == 0U) {
        if (!std::all_of(edge_values.begin(),
                         edge_values.end(),
                         [](const std::vector<float>* values) {
                             return values->empty();
                         })) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep CPST edge 高度为零但 edge 数据非空");
        }
    } else {
        const std::array<const std::vector<float>*, 6U> edge_factors{{
            &edge_y_00,
            &edge_cr_00,
            &edge_cb_00,
            &edge_y_01,
            &edge_cr_01,
            &edge_cb_01,
        }};
        if (!std::all_of(edge_factors.begin(),
                         edge_factors.end(),
                         [this](const std::vector<float>* values) {
                             return values->size() == factor_width;
                         }) ||
            edge_alpha_00.size() != edge_alpha_width ||
            edge_alpha_01.size() != edge_alpha_width) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep CPST edge 宽度不一致");
        }
    }

    const std::array<const std::vector<float>*, 18U> all_values{{
        &y00,
        &cr00,
        &cb00,
        &y01,
        &cr01,
        &cb01,
        &alpha00,
        &alpha01,
        &mean_gray00,
        &mean_gray01,
        &edge_y_00,
        &edge_cr_00,
        &edge_cb_00,
        &edge_y_01,
        &edge_cr_01,
        &edge_cb_01,
        &edge_alpha_00,
        &edge_alpha_01,
    }};
    for (const std::vector<float>* values : all_values) {
        if (!std::all_of(values->begin(), values->end(), [](float value) {
                return std::isfinite(value);
            })) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep CPST 包含非有限值");
        }
    }
    const auto alpha_valid = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float value) {
            return value >= 0.0F && value <= 1.0F;
        });
    };
    if (!alpha_valid(alpha00) || !alpha_valid(alpha01) ||
        !alpha_valid(edge_alpha_00) || !alpha_valid(edge_alpha_01)) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep CPST alpha 超出 [0,1]");
    }
    return Status::success();
}

Status DjiPisFlowAiSepGammaView::validate() const {
    constexpr std::size_t kBytesPerPixel = 8U;
    if (data == nullptr || width == 0U || height == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep gamma 视图缺少数据或尺寸为空");
    }
    if (width > std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
        return Status::error(ErrorCode::out_of_bounds,
                             "PISFlowAi_Sep gamma 紧密行宽计算溢出");
    }
    const std::size_t tight_row = width * kBytesPerPixel;
    if (row_stride < tight_row ||
        (row_stride % alignof(std::uint16_t)) != 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep gamma 行跨度必须容纳 RGBA16Float 且按 16 位对齐");
    }
    if (height > 1U &&
        row_stride >
            (std::numeric_limits<std::size_t>::max() - tight_row) /
                (height - 1U)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "PISFlowAi_Sep gamma 末行地址计算溢出");
    }
    return Status::success();
}

namespace {

constexpr std::size_t kFlowHeight = 48U;

#if defined(__APPLE__) && defined(__aarch64__)

namespace fs = std::filesystem;

constexpr char kDualStitcherSha256[] =
    "9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17";
constexpr char kOpenMcvSha256[] =
    "a083a0b1db932b40ed6393270e3c184b73f611232687c6cfdd8d65f441db57a9";
constexpr char kMlFisSha256[] =
    "308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278";
constexpr char kMnnSha256[] =
    "da33015df632cdfcb234bb261314301e42b09f87ce13e6f54a137e2f5df9810f";
constexpr char kDInferSha256[] =
    "ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9";
constexpr char kMetallibSha256[] =
    "77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e";
constexpr char kMnnModelSha256[] =
    "19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe";
constexpr char kDInferAnalyticsSha256[] =
    "a7dd72cc3d940c243ee2f64c505dca04dd131254cfc0b58fa8132cee98e9029c";
constexpr char kDInferCoreDataSha256[] =
    "df1641e45955caea650d04d50c5f8b5ddd8d63cf6599eb5bab9767ff0d77066e";
constexpr char kDInferMetadataSha256[] =
    "e57021052a77d713a90baa4e9a946e397dcec050c307ff9f542a0781203549fb";
constexpr char kDInferModelSha256[] =
    "c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c";
constexpr char kDInferWeightsSha256[] =
    "d991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652";
constexpr char kNnColorMnnSha256[] =
    "6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e";
constexpr char kNnColorAnalyticsSha256[] =
    "10c2e6ecbb6393a1876ab962626fc4d1558a7d31ca05b6435096ad470aec2ace";
constexpr char kNnColorCoreDataSha256[] =
    "fa0c0d86dfa7abb4154e322b8142ee1274daed7e5144443bd913f40fca571dd7";
constexpr char kNnColorMetadataSha256[] =
    "3676283eee49ec846b37d8a080b2fcd25832469756475342702b8ad865181508";
constexpr char kNnColorModelSha256[] =
    "8e0c7e3ec24f6ed69338c041c69eb679f82520a4f1237c54f7e1e131c412f298";
constexpr char kNnColorWeightsSha256[] =
    "6127cb98d899e58dabe8ed03438608dcfbb608b43a3cc43ad4d94b7a3413017d";

constexpr std::uint64_t kPixelFormatRgba8Unorm = 70U;
constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kPixelFormatRgba16Float = 115U;
constexpr std::uint64_t kPixelFormatRgba32Float = 125U;
constexpr std::uint64_t kTextureUsageReadWriteRender = 7U;
constexpr std::uint64_t kStorageModeShared = 0U;
constexpr std::size_t kGammaWidth = 789U;
constexpr std::size_t kGammaHeight = 394U;

// 以下偏移只属于已经在资源校验中锁定 SHA-256 的 build 26798 arm64。
// Stitcher 的 shared_ptr 首字是 PISFlowAi_Sep 原始对象指针；该对象内部的
// flow 是 CVMetalTextureRef，另外三个字段是 MTLBuffer/bool。
constexpr std::size_t kStitcherPisFlowAiSepOffset = 0xb8U;
constexpr std::size_t kStitcherImageLBoundaryOffset = 0x210U;
constexpr std::size_t kStitcherImageRBoundaryOffset = 0x218U;
constexpr std::size_t kStitcherCompensatorOffset = 0x128U;
constexpr std::size_t kStitcherEdgeCompensatorOffset = 0x138U;
constexpr std::size_t kPisFlowAiSepThresholdBufferOffset = 0x180U;
constexpr std::size_t kPisFlowAiSepAlignmentCvTextureOffset = 0x2a0U;
constexpr std::size_t kPisFlowAiSepFilterBgraOffset = 0x6b8U;
constexpr std::size_t kPisFlowAiSepBlendSeamBufferOffset = 0x6e0U;
constexpr std::size_t kCompensatorVerAlpha0Offset = 0x66c0U;
constexpr std::size_t kCompensatorVerAlpha1Offset = 0x66c8U;
constexpr std::size_t kCompensatorHorFactors0Offset = 0x6730U;
constexpr std::size_t kCompensatorHorFactors1Offset = 0x6738U;
constexpr std::size_t kEdgeCompensatorGains0Offset = 0x48U;
constexpr std::size_t kEdgeCompensatorGains1Offset = 0x50U;

// 只用于固定产品资源指纹校验的小型 SHA-256。
class Sha256 {
public:
    void update(const std::uint8_t* data, std::size_t size) noexcept {
        total_bytes_ += size;
        while (size != 0U) {
            const std::size_t copied =
                std::min(size, block_.size() - block_size_);
            std::memcpy(block_.data() + block_size_, data, copied);
            block_size_ += copied;
            data += copied;
            size -= copied;
            if (block_size_ == block_.size()) {
                transform(block_.data());
                block_size_ = 0U;
            }
        }
    }

    std::array<std::uint8_t, 32> finish() noexcept {
        const std::uint64_t bit_count = total_bytes_ * 8U;
        block_[block_size_++] = 0x80U;
        if (block_size_ > 56U) {
            std::fill(block_.begin() + block_size_, block_.end(), 0U);
            transform(block_.data());
            block_size_ = 0U;
        }
        std::fill(block_.begin() + block_size_, block_.begin() + 56, 0U);
        for (int index = 0; index < 8; ++index) {
            block_[56U + static_cast<std::size_t>(index)] =
                static_cast<std::uint8_t>(
                    bit_count >> static_cast<unsigned>((7 - index) * 8));
        }
        transform(block_.data());

        std::array<std::uint8_t, 32> digest{};
        for (std::size_t index = 0; index < state_.size(); ++index) {
            digest[index * 4U] =
                static_cast<std::uint8_t>(state_[index] >> 24U);
            digest[index * 4U + 1U] =
                static_cast<std::uint8_t>(state_[index] >> 16U);
            digest[index * 4U + 2U] =
                static_cast<std::uint8_t>(state_[index] >> 8U);
            digest[index * 4U + 3U] =
                static_cast<std::uint8_t>(state_[index]);
        }
        return digest;
    }

private:
    static std::uint32_t rotateRight(std::uint32_t value,
                                     unsigned shift) noexcept {
        return (value >> shift) | (value << (32U - shift));
    }

    void transform(const std::uint8_t* block) noexcept {
        static constexpr std::array<std::uint32_t, 64> kConstants{{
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
        for (std::size_t index = 0; index < 16U; ++index) {
            const std::size_t offset = index * 4U;
            words[index] =
                (static_cast<std::uint32_t>(block[offset]) << 24U) |
                (static_cast<std::uint32_t>(block[offset + 1U]) << 16U) |
                (static_cast<std::uint32_t>(block[offset + 2U]) << 8U) |
                static_cast<std::uint32_t>(block[offset + 3U]);
        }
        for (std::size_t index = 16U; index < words.size(); ++index) {
            const std::uint32_t first = words[index - 15U];
            const std::uint32_t second = words[index - 2U];
            const std::uint32_t sigma0 =
                rotateRight(first, 7U) ^ rotateRight(first, 18U) ^
                (first >> 3U);
            const std::uint32_t sigma1 =
                rotateRight(second, 17U) ^ rotateRight(second, 19U) ^
                (second >> 10U);
            words[index] = words[index - 16U] + sigma0 +
                           words[index - 7U] + sigma1;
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
                rotateRight(e, 6U) ^ rotateRight(e, 11U) ^
                rotateRight(e, 25U);
            const std::uint32_t choice = (e & f) ^ (~e & g);
            const std::uint32_t temporary1 =
                h + sum1 + choice + kConstants[index] + words[index];
            const std::uint32_t sum0 =
                rotateRight(a, 2U) ^ rotateRight(a, 13U) ^
                rotateRight(a, 22U);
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
    std::size_t block_size_ = 0U;
    std::uint64_t total_bytes_ = 0U;
};

Result<std::string> sha256File(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return Status::error(ErrorCode::io_error,
                             "无法读取 PISFlowAi_Sep 指纹文件: " +
                                 path.string());
    }
    Sha256 hash;
    std::array<std::uint8_t, 64U * 1024U> buffer{};
    while (stream) {
        stream.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        const std::streamsize count = stream.gcount();
        if (count > 0) {
            hash.update(buffer.data(), static_cast<std::size_t>(count));
        }
    }
    if (!stream.eof()) {
        return Status::error(ErrorCode::io_error,
                             "读取 PISFlowAi_Sep 指纹文件失败: " +
                                 path.string());
    }
    const auto digest = hash.finish();
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string text(digest.size() * 2U, '0');
    for (std::size_t index = 0; index < digest.size(); ++index) {
        text[index * 2U] = kDigits[digest[index] >> 4U];
        text[index * 2U + 1U] = kDigits[digest[index] & 0x0fU];
    }
    return text;
}

Status verifyFile(const fs::path& path, const char* expected_hash) {
    if (!path.is_absolute()) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep 资源路径必须是绝对路径: " +
                                 path.string());
    }
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "PISFlowAi_Sep 必需文件不存在或不是普通文件: " + path.string());
    }
    auto actual = sha256File(path);
    if (!actual) return actual.status();
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep 文件指纹不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

Status verifyMetallibOwner(const DjiPisFlowAiSepPaths& paths) {
    std::error_code error;
    const fs::path binary = fs::canonical(paths.dual_stitcher_library, error);
    if (error) {
        return Status::error(ErrorCode::io_error,
                             "无法解析 DualStitcher 实际路径: " +
                                 error.message());
    }
    const fs::path embedded = fs::canonical(
        binary.parent_path() / "Resources/default.metallib", error);
    if (error) {
        return Status::error(
            ErrorCode::unsupported,
            "DualStitcher framework 缺少实际使用的 default.metallib: " +
                error.message());
    }
    const fs::path supplied = fs::canonical(paths.default_metallib, error);
    if (error) {
        return Status::error(ErrorCode::io_error,
                             "无法解析所给 default.metallib: " +
                                 error.message());
    }
    if (embedded != supplied) {
        return Status::error(
            ErrorCode::unsupported,
            "default.metallib 不是当前 DualStitcher framework 实际资源");
    }
    return Status::success();
}

Status verifyModelResources(const DjiPisFlowAiSepOptions& options) {
    const fs::path supplied_root(options.paths.model_root);
    if (!supplied_root.is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep model_root 必须是绝对路径");
    }
    std::error_code error;
    const fs::path supplied = fs::canonical(supplied_root, error);
    if (error) {
        return Status::error(ErrorCode::io_error,
                             "无法解析所给 model_root: " +
                                 error.message());
    }
    if (!fs::is_directory(supplied, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "PISFlowAi_Sep model_root 不存在或不是目录");
    }

    const std::array<std::pair<fs::path, const char*>, 6> models{{
        {supplied / "abc023446689def0.bin", kMnnModelSha256},
        {supplied / "abc023476389def0.mlmodelc/analytics/"
                    "coremldata.bin.eng.enc",
         kDInferAnalyticsSha256},
        {supplied / "abc023476389def0.mlmodelc/coremldata.bin.eng.enc",
         kDInferCoreDataSha256},
        {supplied / "abc023476389def0.mlmodelc/metadata.json.eng.enc",
         kDInferMetadataSha256},
        {supplied / "abc023476389def0.mlmodelc/model.mil.eng.enc",
         kDInferModelSha256},
        {supplied / "abc023476389def0.mlmodelc/weights/weight.bin.eng.enc",
         kDInferWeightsSha256},
    }};
    for (const auto& model : models) {
        Status verified = verifyFile(model.first, model.second);
        if (!verified) return verified;
    }

    // 10.2.0 低级颜色调整会构造 NNColorSeamProcessor。正式 Sep setup
    // 固定 use_dinfer=true，所以产品先加载 CoreML，失败后才回退 MNN；
    // 两套资源都属于可达路径，必须一起锁定，不能只校验 fallback。
    if (options.product_version == "10.2.0" &&
        options.low_level_color_adjust) {
        const std::array<std::pair<fs::path, const char*>, 6> nn_models{{
            {supplied / "abc223406689def0.bin", kNnColorMnnSha256},
            {supplied / "abc223406389def0.mlmodelc/analytics/"
                        "coremldata.bin",
             kNnColorAnalyticsSha256},
            {supplied / "abc223406389def0.mlmodelc/coremldata.bin",
             kNnColorCoreDataSha256},
            {supplied / "abc223406389def0.mlmodelc/metadata.json",
             kNnColorMetadataSha256},
            {supplied / "abc223406389def0.mlmodelc/model.mil",
             kNnColorModelSha256},
            {supplied / "abc223406389def0.mlmodelc/weights/weight.bin",
             kNnColorWeightsSha256},
        }};
        for (const auto& model : nn_models) {
            Status verified = verifyFile(model.first, model.second);
            if (!verified) return verified;
        }
    }

    // build 26798 会生成 model_b 路径，但正式包本来就没有该目录。
    // 如果人为添加，dInfer 初始化可能改变，已不再是 1.1.45 语义。
    if (fs::exists(supplied / "abc023466389def0.mlmodelc", error)) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep model_root 含 1.1.45 正式包中不存在的 "
            "model_b");
    }
    if (error) {
        return Status::error(ErrorCode::io_error,
                             "检查 PISFlowAi_Sep model_b 失败: " +
                                 error.message());
    }
    return Status::success();
}

#endif

Result<std::size_t> calculateCoreHeight(
    const DjiPisFlowAiSepOptions& options) {
    const float denominator =
        options.crop_ratio_top + options.crop_ratio_bottom;
    if (!std::isfinite(denominator) || denominator <= 0.0F) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep crop ratio 之和溢出或无效");
    }
    const float factor =
        2.0F * std::min(options.crop_ratio_top, options.crop_ratio_bottom) /
        denominator;
    const float scaled =
        factor * static_cast<float>(options.seam_height_wide);
    if (!std::isfinite(factor) || !std::isfinite(scaled) || scaled < 0.5F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep crop ratio 导致 core seam 高度为零或溢出");
    }
    std::size_t core_height =
        static_cast<std::size_t>(std::round(scaled));
    // 产品先用 float 计算差值，再经 fcvt 提升为 double 与 1e-6 比较；
    // 这里保留相同的舍入顺序，而不是先把 factor 提升为 double 重算。
    const double factor_distance =
        static_cast<double>(std::fabs(factor - 1.0F));
    if (factor_distance > 1.0e-6) core_height &= ~std::size_t{1U};
    if (core_height == 0U) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep core seam 高度对齐后为零");
    }
    return core_height;
}

Status validateOptions(const DjiPisFlowAiSepOptions& options) {
    if (options.product_version != "00.1.0" &&
        options.product_version != "10.1.0" &&
        options.product_version != "10.2.0") {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep Host 只锁定 00.1.0、10.1.0 与 10.2.0");
    }
    if (options.pixel_format != PixelFormat::rgba8 &&
        options.pixel_format != PixelFormat::bgra8) {
        return Status::error(ErrorCode::invalid_format,
                             "PISFlowAi_Sep 只支持物理 RGBA8 或 BGRA8");
    }
    const std::size_t int_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (options.seam_width == 0U || options.seam_height_wide == 0U ||
        options.seam_width > int_max / kFlowHeight ||
        options.seam_height_wide > int_max) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep seam 尺寸无法安全进入产品的 32 位 AI 网格公式");
    }
    if (options.cpst_source_height == 0U ||
        options.cpst_source_height > int_max) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep CPST 源图高度必须可安全进入 32 位 alpha 高度标量");
    }
    if (!std::isfinite(options.crop_ratio_top) ||
        !std::isfinite(options.crop_ratio_bottom) ||
        options.crop_ratio_top < 1.0F || options.crop_ratio_bottom < 1.0F) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep crop ratio 必须是 >=1 的有限 float");
    }
    const bool need_crop =
        static_cast<double>(std::fabs(options.crop_ratio_top -
                                      options.crop_ratio_bottom)) >
        1.0e-6;
    if (need_crop) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep active crop 在 build 26798 GPU 上出现 flow 越界诊断；"
            "当前版本锁定 Host 只开放已验证的 non-crop 比例");
    }
    auto core_height = calculateCoreHeight(options);
    if (!core_height) return core_height.status();
    if (!need_crop && core_height.value() != options.seam_height_wide) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep 比例差未触发 crop，但 core 与 Hwide 不同，产品尺寸"
            "分支不安全");
    }
    if (core_height.value() > options.seam_height_wide) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep core seam 高度不能大于裁剪前 Hwide");
    }
    const std::size_t flow_width =
        options.seam_width * kFlowHeight / core_height.value();
    // 产品构造器会在初始化阶段直接创建输入、core 输出和外部 flow 纹理。
    // 目标 Metal 家族的 2D 纹理上限为 16384，不能等到私有 runtime assert。
    constexpr std::size_t kMetalTextureLimit = 16384U;
    if (options.seam_width > kMetalTextureLimit ||
        options.seam_height_wide > kMetalTextureLimit ||
        core_height.value() > kMetalTextureLimit ||
        flow_width > kMetalTextureLimit) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep 输入、core 或 flow 超过已审计 Metal 2D 上限 16384");
    }
    // ordinary AI 的故障探针锁定了这些最小安全几何；更小输入会让产品
    // 派生零尺寸纹理或在 flow/warp 中越界，不能仅凭 getAiFlowLrSize 成功放行。
    if (core_height.value() < 6U || options.seam_width < 20U ||
        flow_width < 160U) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep 的 width/core/48 行 flow 小于已验证安全下限");
    }
    // 10.2.0 的 NNColor 在更小输入上可能报告成功位，却找不到模型输出。
    // 只接受已有无诊断 golden 覆盖的最小 960x96 core。
    const bool uses_nn_color =
        options.product_version == "10.2.0" &&
        options.low_level_color_adjust;
    if (uses_nn_color &&
        (options.seam_width < 960U || core_height.value() < 96U)) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAi_Sep NNColor 仅接受不小于已验证 960x96 core 的输入");
    }
    return Status::success();
}

}  // 命名空间

Result<DjiPisFlowAiSepOptions> resolvePisFlowAiSepOptions(
    const DjiPisFlowAiSepOptions& requested) {
    DjiPisFlowAiSepOptions resolved = requested;
    auto model_root =
        resolveDjiStudio1145AiModelRoot(requested.paths.model_root);
    if (!model_root) return model_root.status();
    resolved.paths.model_root = std::move(model_root).value();
    return resolved;
}

Status validateDjiPisFlowAiSep1145Resources(
    const DjiPisFlowAiSepOptions& options) {
    Status valid = validateOptions(options);
    if (!valid) return valid;
#if defined(__APPLE__) && defined(__aarch64__)
    auto resolved = resolvePisFlowAiSepOptions(options);
    if (!resolved) return resolved.status();
    const DjiPisFlowAiSepOptions& effective = resolved.value();
    const std::array<std::pair<const std::string*, const char*>, 6> files{{
        {&effective.paths.dual_stitcher_library, kDualStitcherSha256},
        {&effective.paths.openmcv_library, kOpenMcvSha256},
        {&effective.paths.ml_fis_library, kMlFisSha256},
        {&effective.paths.mnn_library, kMnnSha256},
        {&effective.paths.dinfer_library, kDInferSha256},
        {&effective.paths.default_metallib, kMetallibSha256},
    }};
    for (const auto& file : files) {
        Status verified = verifyFile(*file.first, file.second);
        if (!verified) return verified;
    }
    Status metallib = verifyMetallibOwner(effective.paths);
    if (!metallib) return metallib;
    return verifyModelResources(effective);
#else
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 PISFlowAi_Sep Host 只支持 macOS arm64");
#endif
}

namespace {

#if defined(__APPLE__) && defined(__aarch64__)

struct MtlOrigin {
    std::size_t x;
    std::size_t y;
    std::size_t z;
};

struct MtlSize {
    std::size_t width;
    std::size_t height;
    std::size_t depth;
};

struct MtlRegion {
    MtlOrigin origin;
    MtlSize size;
};

MtlRegion region2d(std::size_t width, std::size_t height) noexcept {
    return {{0U, 0U, 0U}, {width, height, 1U}};
}

// runtime 编码：^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}
struct StitcherSetupInfo {
    void* device;
    void* command_queue;
    std::uint64_t pixel_format;
    std::int64_t stitch_method;
    void* mask_0_path;
    void* mask_1_path;
    void* resource_directory;
    void* field_38;
    void* field_40;
    std::int32_t seam_height;
    std::int32_t seam_width;
    std::int32_t field_50;
    std::int32_t field_54;
    std::int32_t field_58;
    std::int32_t field_5c;
    float crop_ratio_top;
    float crop_ratio_bottom;
    std::int32_t field_68;
    std::int32_t padding_6c;
    void* product;
    bool field_78;
    bool sun_glare_low_level;
    bool use_dinfer;
    bool low_level_color_adjust;
    std::int32_t field_7c;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);
static_assert(offsetof(StitcherSetupInfo, resource_directory) == 0x30U);
static_assert(offsetof(StitcherSetupInfo, seam_height) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70U);
static_assert(offsetof(StitcherSetupInfo, use_dinfer) == 0x7aU);
static_assert(offsetof(StitcherSetupInfo, low_level_color_adjust) == 0x7bU);

class ObjcRuntime {
public:
    using GetClass = void* (*)(const char*);
    using GetProtocol = void* (*)(const char*);
    using RegisterSelector = void* (*)(const char*);
    using MessageSend = void (*)();
    using MetalCreateDevice = void* (*)();

    Status resolveObjectiveC() {
        get_class_ = reinterpret_cast<GetClass>(
            dlsym(RTLD_DEFAULT, "objc_getClass"));
        get_protocol_ = reinterpret_cast<GetProtocol>(
            dlsym(RTLD_DEFAULT, "objc_getProtocol"));
        register_selector_ = reinterpret_cast<RegisterSelector>(
            dlsym(RTLD_DEFAULT, "sel_registerName"));
        message_send_ = reinterpret_cast<MessageSend>(
            dlsym(RTLD_DEFAULT, "objc_msgSend"));
        if (get_class_ == nullptr || get_protocol_ == nullptr ||
            register_selector_ == nullptr || message_send_ == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "当前进程无法解析 Objective-C runtime ABI");
        }
        return Status::success();
    }

    Status resolve(void* metal_handle) {
        Status objective_c = resolveObjectiveC();
        if (!objective_c) return objective_c;
        create_device_ = reinterpret_cast<MetalCreateDevice>(
            dlsym(metal_handle, "MTLCreateSystemDefaultDevice"));
        if (create_device_ == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "当前进程无法解析 Objective-C/Metal runtime ABI");
        }
        return Status::success();
    }

    void* objectClass(const char* name) const noexcept {
        return get_class_ != nullptr ? get_class_(name) : nullptr;
    }

    void* objectProtocol(const char* name) const noexcept {
        return get_protocol_ != nullptr ? get_protocol_(name) : nullptr;
    }

    void* selector(const char* name) const noexcept {
        return register_selector_ != nullptr ? register_selector_(name)
                                             : nullptr;
    }

    void* createDevice() const noexcept {
        return create_device_ != nullptr ? create_device_() : nullptr;
    }

    template <typename Return, typename... Args>
    Return send(void* object, const char* name, Args... args) const {
        using Function = Return (*)(void*, void*, Args...);
        const auto function = reinterpret_cast<Function>(message_send_);
        return function(object, selector(name), args...);
    }

private:
    GetClass get_class_ = nullptr;
    GetProtocol get_protocol_ = nullptr;
    RegisterSelector register_selector_ = nullptr;
    MessageSend message_send_ = nullptr;
    MetalCreateDevice create_device_ = nullptr;
};

using CvMetalTextureGetTexture = void* (*)(void* cv_metal_texture);

class AutoreleasePool {
public:
    explicit AutoreleasePool(const ObjcRuntime& runtime) : runtime_(runtime) {
        void* pool_class = runtime_.objectClass("NSAutoreleasePool");
        if (pool_class != nullptr) {
            void* allocated = runtime_.send<void*>(pool_class, "alloc");
            pool_ = runtime_.send<void*>(allocated, "init");
        }
    }

    ~AutoreleasePool() {
        if (pool_ != nullptr) runtime_.send<void>(pool_, "release");
    }

    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    const ObjcRuntime& runtime_;
    void* pool_ = nullptr;
};

Status dlopenError(const char* label) {
    const char* detail = dlerror();
    return Status::error(
        ErrorCode::unsupported,
        std::string("无法加载 PISFlowAi_Sep ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

std::atomic<bool> gRuntimeHostActive{false};

#endif

}  // 命名空间

struct MetalBgra8UnormFrame::Impl {
    ~Impl() {
#if defined(__APPLE__) && defined(__aarch64__)
        if (texture != nullptr) {
            runtime.send<void>(texture, "release");
            texture = nullptr;
        }
#endif
    }

#if defined(__APPLE__) && defined(__aarch64__)
    ObjcRuntime runtime;
    void* texture = nullptr;
#endif
    std::shared_ptr<void> owner_lease;
    std::size_t width = 0U;
    std::size_t height = 0U;
    MetalBgra8UnormTextureUsage usage =
        MetalBgra8UnormTextureUsage::none;
    std::uint64_t device_identity = 0U;
};

MetalBgra8UnormFrame::MetalBgra8UnormFrame() noexcept = default;
MetalBgra8UnormFrame::~MetalBgra8UnormFrame() = default;
MetalBgra8UnormFrame::MetalBgra8UnormFrame(
    MetalBgra8UnormFrame&&) noexcept = default;
MetalBgra8UnormFrame& MetalBgra8UnormFrame::operator=(
    MetalBgra8UnormFrame&&) noexcept = default;

MetalBgra8UnormFrame::MetalBgra8UnormFrame(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

bool MetalBgra8UnormFrame::valid() const noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return impl_ != nullptr && impl_->texture != nullptr &&
        impl_->width != 0U && impl_->height != 0U &&
        impl_->usage != MetalBgra8UnormTextureUsage::none &&
        impl_->device_identity != 0U && impl_->owner_lease != nullptr;
#else
    return false;
#endif
}

std::size_t MetalBgra8UnormFrame::width() const noexcept {
    return valid() ? impl_->width : 0U;
}

std::size_t MetalBgra8UnormFrame::height() const noexcept {
    return valid() ? impl_->height : 0U;
}

MetalBgra8UnormPixelFormat
MetalBgra8UnormFrame::pixelFormat() const noexcept {
    return MetalBgra8UnormPixelFormat::bgra8_unorm;
}

MetalBgra8UnormTextureUsage
MetalBgra8UnormFrame::usage() const noexcept {
    return valid() ? impl_->usage : MetalBgra8UnormTextureUsage::none;
}

std::uint64_t MetalBgra8UnormFrame::deviceIdentity() const noexcept {
    return valid() ? impl_->device_identity : 0U;
}

Result<MetalBgra8UnormFrame>
MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
    void* native_mtl_texture,
    std::shared_ptr<void> owner_lease) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (native_mtl_texture == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "原生 BGRA8 MTLTexture 指针为空");
    }
    if (owner_lease == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            "GPU BGRA8 frame 必须携带非空资源池 lease");
    }

    ObjcRuntime runtime;
    Status resolved = runtime.resolveObjectiveC();
    if (!resolved) return resolved;
    AutoreleasePool pool(runtime);
    void* texture_protocol = runtime.objectProtocol("MTLTexture");
    using Bool = signed char;
    if (texture_protocol == nullptr ||
        runtime.send<Bool>(native_mtl_texture,
                           "conformsToProtocol:",
                           texture_protocol) == 0) {
        return Status::error(ErrorCode::invalid_format,
                             "原生对象不符合 MTLTexture 协议");
    }

    void* device = runtime.send<void*>(native_mtl_texture, "device");
    const std::size_t texture_type =
        runtime.send<std::size_t>(native_mtl_texture, "textureType");
    const std::uint64_t pixel_format =
        runtime.send<std::uint64_t>(native_mtl_texture, "pixelFormat");
    const std::size_t width =
        runtime.send<std::size_t>(native_mtl_texture, "width");
    const std::size_t height =
        runtime.send<std::size_t>(native_mtl_texture, "height");
    const std::size_t depth =
        runtime.send<std::size_t>(native_mtl_texture, "depth");
    const std::size_t array_length =
        runtime.send<std::size_t>(native_mtl_texture, "arrayLength");
    const std::size_t sample_count =
        runtime.send<std::size_t>(native_mtl_texture, "sampleCount");
    const std::size_t mipmap_levels =
        runtime.send<std::size_t>(native_mtl_texture, "mipmapLevelCount");
    if (texture_type != 2U || pixel_format != kPixelFormatBgra8Unorm ||
        width == 0U || height == 0U || depth != 1U || array_length != 1U ||
        sample_count != 1U || mipmap_levels != 1U || device == nullptr) {
        return Status::error(
            ErrorCode::invalid_format,
            "GPU BGRA8 frame 只接受非空单层单采样 2D BGRA8Unorm 纹理");
    }

    const std::uint64_t native_usage =
        runtime.send<std::uint64_t>(native_mtl_texture, "usage");
    MetalBgra8UnormTextureUsage usage =
        MetalBgra8UnormTextureUsage::none;
    if ((native_usage & UINT64_C(1)) != 0U) {
        usage = usage | MetalBgra8UnormTextureUsage::shader_read;
    }
    if ((native_usage & UINT64_C(2)) != 0U) {
        usage = usage | MetalBgra8UnormTextureUsage::shader_write;
    }
    if ((native_usage & UINT64_C(4)) != 0U) {
        usage = usage | MetalBgra8UnormTextureUsage::render_target;
    }
    const std::uint64_t device_identity =
        runtime.send<std::uint64_t>(device, "registryID");
    if (usage == MetalBgra8UnormTextureUsage::none ||
        device_identity == 0U) {
        return Status::error(
            ErrorCode::invalid_format,
            "GPU BGRA8 纹理缺少受支持 usage 或 device identity");
    }

    std::unique_ptr<MetalBgra8UnormFrame::Impl> impl(
        new (std::nothrow) MetalBgra8UnormFrame::Impl);
    if (impl == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法分配 GPU BGRA8 frame 状态");
    }
    impl->runtime = runtime;
    impl->texture = runtime.send<void*>(native_mtl_texture, "retain");
    if (impl->texture == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法 retain GPU BGRA8 texture");
    }
    impl->owner_lease = std::move(owner_lease);
    impl->width = width;
    impl->height = height;
    impl->usage = usage;
    impl->device_identity = device_identity;
    return MetalBgra8UnormFrame(std::move(impl));
#else
    (void)native_mtl_texture;
    (void)owner_lease;
    return Status::error(
        ErrorCode::unsupported,
        "GPU BGRA8 Apple bridge 只支持 macOS arm64 Metal 平台");
#endif
}

void* MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(
    const MetalBgra8UnormFrame& frame) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return frame.valid() ? frame.impl_->texture : nullptr;
#else
    (void)frame;
    return nullptr;
#endif
}

void* MetalBgra8UnormFrameAppleBridge::borrowedAppleDevice(
    const MetalBgra8UnormFrame& frame) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return frame.valid()
        ? frame.impl_->runtime.send<void*>(frame.impl_->texture, "device")
        : nullptr;
#else
    (void)frame;
    return nullptr;
#endif
}

class DjiPisFlowAiSepHost::Impl {
public:
    ~Impl() { reset(); }

    Status initialize(const DjiPisFlowAiSepOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        Status validation = validateDjiPisFlowAiSep1145Resources(requested);
        if (!validation) {
            state_ = DjiPisFlowAiSepState::initialization_failed;
            return validation;
        }
        auto resolved_options = resolvePisFlowAiSepOptions(requested);
        if (!resolved_options) {
            state_ = DjiPisFlowAiSepState::initialization_failed;
            return resolved_options.status();
        }
        bool expected = false;
        if (!gRuntimeHostActive.compare_exchange_strong(expected, true)) {
            state_ = DjiPisFlowAiSepState::initialization_failed;
            return Status::error(
                ErrorCode::unsupported,
                "同一进程只允许一个已初始化的 PISFlowAi_Sep Host");
        }
        owns_runtime_slot_ = true;
        options_ = std::move(resolved_options).value();

        dinfer_handle_ = dlopen(
            options_.paths.dinfer_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (dinfer_handle_ == nullptr) {
            return failInitialize(dlopenError("libdInfer"));
        }
        mnn_handle_ = dlopen(
            options_.paths.mnn_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (mnn_handle_ == nullptr) {
            return failInitialize(dlopenError("libMNN"));
        }
        openmcv_handle_ = dlopen(
            options_.paths.openmcv_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (openmcv_handle_ == nullptr) {
            return failInitialize(dlopenError("openmcv2"));
        }
        ml_fis_handle_ = dlopen(
            options_.paths.ml_fis_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (ml_fis_handle_ == nullptr) {
            return failInitialize(dlopenError("ml_fis"));
        }
        dual_handle_ = dlopen(options_.paths.dual_stitcher_library.c_str(),
                              RTLD_NOW | RTLD_LOCAL);
        if (dual_handle_ == nullptr) {
            return failInitialize(dlopenError("DualStitcher"));
        }
        metal_handle_ = dlopen(
            "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
            RTLD_NOW | RTLD_LOCAL);
        if (metal_handle_ == nullptr) {
            return failInitialize(dlopenError("Metal.framework"));
        }
        Status resolved = runtime_.resolve(metal_handle_);
        if (!resolved) return failInitialize(resolved);
        cv_metal_texture_get_texture_ =
            reinterpret_cast<CvMetalTextureGetTexture>(
                dlsym(RTLD_DEFAULT, "CVMetalTextureGetTexture"));
        if (cv_metal_texture_get_texture_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "当前进程无法解析 PISFlowAi_Sep 的 CVMetalTextureGetTexture"));
        }

        AutoreleasePool pool(runtime_);
        device_ = runtime_.createDevice();
        if (device_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "当前进程无法取得 Metal device；沙箱可能禁止 GPU 访问"));
        }
        // MTLCreateSystemDefaultDevice 带 NS_RETURNS_RETAINED，直接接管 +1；
        // reset 时 release 一次，不能再额外 retain。
        command_queue_ = runtime_.send<void*>(device_, "newCommandQueue");
        if (command_queue_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "无法为 PISFlowAi_Sep 创建 Metal command queue"));
        }

        void* string_class = runtime_.objectClass("NSString");
        void* stitcher_class = runtime_.objectClass("Stitcher");
        if (string_class == nullptr || stitcher_class == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DualStitcher runtime 中缺少 NSString 或 Stitcher 类"));
        }
        void* product = runtime_.send<void*>(
            string_class,
            "stringWithUTF8String:",
            options_.product_version.c_str());
        void* model_root = runtime_.send<void*>(
            string_class,
            "stringWithUTF8String:",
            options_.paths.model_root.c_str());
        if (product == nullptr || model_root == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep 产品或模型路径无法转换为 NSString"));
        }

        auto core_height = calculateCoreHeight(options_);
        if (!core_height) return failInitialize(core_height.status());
        core_seam_height_ = core_height.value();

        StitcherSetupInfo setup{};
        setup.device = device_;
        setup.command_queue = command_queue_;
        setup.pixel_format = metalPixelFormat();
        setup.stitch_method = 1;
        // 正式 app 的 method=1 路由仅提供 AI model root，mask 与
        // +0x38/+0x40/+0x50..+0x5c 保持为零。
        setup.resource_directory = model_root;
        setup.seam_height =
            static_cast<std::int32_t>(options_.seam_height_wide);
        setup.seam_width = static_cast<std::int32_t>(options_.seam_width);
        setup.crop_ratio_top = options_.crop_ratio_top;
        setup.crop_ratio_bottom = options_.crop_ratio_bottom;
        setup.product = product;
        setup.sun_glare_low_level = options_.sun_glare_low_level;
        // true 复制正式 app 的 dInfer 优先路由；false 是显式研究模式，
        // 让同一个产品构造器直接加载版本锁定的 MNN .bin。
        setup.use_dinfer = options_.use_dinfer;
        // NNColor 分支会直接读 setup +0x7b，只调 Objective-C setter
        // 不能复制正式语义，因而两处必须同时写入。
        setup.low_level_color_adjust = options_.low_level_color_adjust;

        void* allocated = runtime_.send<void*>(stitcher_class, "alloc");
        stitcher_ = runtime_.send<void*>(
            allocated, "initWithStitcherInfoSep:", &setup);
        if (stitcher_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DJI Stitcher initWithStitcherInfoSep: 返回 nil"));
        }
        using Bool = signed char;
        runtime_.send<void>(
            stitcher_,
            "setLowLevelColorAdjust:",
            static_cast<Bool>(options_.low_level_color_adjust ? 1 : 0));
        runtime_.send<void>(
            stitcher_,
            "setLowLevelColorBlend:",
            static_cast<Bool>(options_.low_level_color_blend ? 1 : 0));

        const Bool allocated_all =
            runtime_.send<Bool>(stitcher_, "isAllAllocated");
        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        // method=1 的普通 PISFlowAi_Sep 成功位是 0x10，0x20 是失败位。
        if (allocated_all == 0 ||
            (stitch_status_ & UINT64_C(0x10)) == 0U ||
            (stitch_status_ & UINT64_C(0x20)) != 0U) {
            std::ostringstream stream;
            stream << "DJI PISFlowAi_Sep 初始化不完整，isAllAllocated="
                   << (allocated_all != 0 ? "YES" : "NO")
                   << "，stitch_status=0x" << std::hex << stitch_status_;
            return failInitialize(Status::error(ErrorCode::unsupported,
                                                stream.str()));
        }

        std::int32_t product_flow_height = -1;
        std::int32_t product_flow_width = -1;
        runtime_.send<void>(stitcher_,
                            "getAiFlowLrSize:flow_w:",
                            &product_flow_height,
                            &product_flow_width);
        const std::size_t expected_flow_width =
            options_.seam_width * kFlowHeight / core_seam_height_;
        if (product_flow_height != static_cast<std::int32_t>(kFlowHeight) ||
            product_flow_width <= 0 ||
            static_cast<std::size_t>(product_flow_width) !=
                expected_flow_width) {
            std::ostringstream stream;
            stream << "DJI PISFlowAi_Sep getAiFlowLrSize 与 build 26798 的 "
                      "core seam 几何不一致，实际="
                   << product_flow_width << 'x' << product_flow_height;
            return failInitialize(Status::error(ErrorCode::unsupported,
                                                stream.str()));
        }
        flow_width_ = static_cast<std::size_t>(product_flow_width);
        flow_height_ = static_cast<std::size_t>(product_flow_height);

        state_ = DjiPisFlowAiSepState::ready;
        return Status::success();
#else
        (void)requested;
        state_ = DjiPisFlowAiSepState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAi_Sep Host 只支持 macOS arm64");
#endif
    }

    Result<DjiPisFlowAiSepResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        DjiPisFlowAiSepFrameOptions frame_options,
        bool require_configuration_generation,
        std::uint64_t expected_configuration_generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (require_configuration_generation &&
            !configuration_generation_.matches(
                expected_configuration_generation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep Host 的初始化配置已在分发期间改变");
        }
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAiSepState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep Host 尚未成功初始化");
        }
        Status upper_status = validateSeam(upper, "upper");
        if (!upper_status) return upper_status;
        Status lower_status = validateSeam(lower, "lower");
        if (!lower_status) return lower_status;
        Status gamma_status = validateGamma(frame_options);
        if (!gamma_status) return gamma_status;

        // 所有 CPU 读回缓冲必须在两阶段 selector 前分配。否则产品已经推进
        // PISFlowAi/NNColor 时序后发生分配失败，Host frame_count 仍停在旧帧。
        if (flow_width_ >
                std::numeric_limits<std::size_t>::max() / flow_height_ ||
            flow_width_ * flow_height_ >
                std::numeric_limits<std::size_t>::max() / 4U) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "PISFlowAi_Sep flow CPU 读回尺寸溢出");
        }
        Image blended;
        DjiPisFlowAiResult internal_flow;
        DjiWarpedMaskBoundaries warped_boundaries;
        std::vector<std::int32_t> blend_seam_y;
        DjiPisFlowAiSepCompensationReplay compensation_replay;
        DjiPisFlowAiSepCpstPayload cylinder_cpst;
        std::vector<float> flow_rgba_scratch;
        std::optional<DjiPisFlowAiSepGammaImage> gamma_output;
        try {
            auto allocated = Image::allocate(options_.seam_width,
                                             core_seam_height_,
                                             options_.pixel_format);
            if (!allocated) return allocated.status();
            blended = std::move(allocated).value();

            internal_flow.alignment_grid.width = flow_width_;
            internal_flow.alignment_grid.height = flow_height_;
            internal_flow.alignment_grid.row_stride = flow_width_ * 2U;
            internal_flow.alignment_grid.values.resize(
                flow_width_ * flow_height_ * 2U);
            internal_flow.computation_width = flow_width_;
            internal_flow.computation_height = flow_height_;
            internal_flow.flow_scale_w =
                static_cast<float>(options_.seam_width) /
                static_cast<float>(flow_width_);
            internal_flow.flow_scale_h =
                static_cast<float>(core_seam_height_) /
                static_cast<float>(flow_height_);
            internal_flow.flow_thresholds.resize(options_.seam_width);
            internal_flow.filtered_vertical_alpha_edges = false;

            warped_boundaries.imageL_last_valid_row.resize(
                options_.seam_width);
            warped_boundaries.imageR_first_valid_row.resize(
                options_.seam_width);
            blend_seam_y.resize(options_.seam_width);
            flow_rgba_scratch.resize(flow_width_ * flow_height_ * 4U);
            if (frame_options.compensate) {
                compensation_replay.ver_alpha0.resize(core_seam_height_);
                compensation_replay.ver_alpha1.resize(core_seam_height_);
                compensation_replay.hor_factors0.resize(
                    options_.seam_width * 4U);
                compensation_replay.hor_factors1.resize(
                    options_.seam_width * 4U);
                compensation_replay.hor_edge_gains0.resize(
                    options_.seam_width * 3U);
                compensation_replay.hor_edge_gains1.resize(
                    options_.seam_width * 3U);

                // getter 的两个 alpha 宽度只有 WarpFusion 完成后才可读取。
                // 为保证 bad_alloc 不发生在产品时序已经推进之后，先按本帧
                // 允许的最大宽度分配；读取标量后只做不分配的收缩。
                cylinder_cpst.factor_width = options_.seam_width;
                const std::array<std::vector<float>*, 8U> cpst_factors{{
                    &cylinder_cpst.y00,
                    &cylinder_cpst.cr00,
                    &cylinder_cpst.cb00,
                    &cylinder_cpst.y01,
                    &cylinder_cpst.cr01,
                    &cylinder_cpst.cb01,
                    &cylinder_cpst.mean_gray00,
                    &cylinder_cpst.mean_gray01,
                }};
                for (std::vector<float>* values : cpst_factors) {
                    values->resize(options_.seam_width);
                }
                cylinder_cpst.alpha00.resize(options_.cpst_source_height);
                cylinder_cpst.alpha01.resize(options_.cpst_source_height);
                const std::array<std::vector<float>*, 6U> cpst_edge_factors{{
                    &cylinder_cpst.edge_y_00,
                    &cylinder_cpst.edge_cr_00,
                    &cylinder_cpst.edge_cb_00,
                    &cylinder_cpst.edge_y_01,
                    &cylinder_cpst.edge_cr_01,
                    &cylinder_cpst.edge_cb_01,
                }};
                for (std::vector<float>* values : cpst_edge_factors) {
                    values->resize(options_.seam_width);
                }
                cylinder_cpst.edge_alpha_00.resize(
                    options_.cpst_source_height);
                cylinder_cpst.edge_alpha_01.resize(
                    options_.cpst_source_height);
            }

            if (frame_options.sun_glare_gamma != nullptr) {
                const DjiPisFlowAiSepGammaView gamma =
                    *frame_options.sun_glare_gamma;
                gamma_output.emplace();
                gamma_output->width = gamma.width;
                gamma_output->height = gamma.height;
                gamma_output->row_stride = gamma.width * 8U;
                gamma_output->pixels.resize(
                    gamma.width * gamma.height * 4U);
            }
        } catch (const std::bad_alloc&) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAi_Sep 在推进产品时序前无法分配几何/CPST 读回缓冲");
        } catch (const std::length_error&) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAi_Sep 私有几何读回缓冲大小超出容器限制");
        }

        AutoreleasePool pool(runtime_);
        void* upper_texture = makeImageTexture(
            upper, kTextureUsageReadWriteRender, "PISFlowAi-Sep-upper");
        if (upper_texture == nullptr) {
            return executionError("无法创建 PISFlowAi_Sep upper Metal 纹理");
        }
        void* lower_texture = makeImageTexture(
            lower, kTextureUsageReadWriteRender, "PISFlowAi-Sep-lower");
        if (lower_texture == nullptr) {
            releaseObject(upper_texture);
            return executionError("无法创建 PISFlowAi_Sep lower Metal 纹理");
        }

        void* gamma_texture = nullptr;
        if (frame_options.sun_glare_gamma != nullptr) {
            const DjiPisFlowAiSepGammaView gamma =
                *frame_options.sun_glare_gamma;
            gamma_texture = makeTexture(kPixelFormatRgba16Float,
                                        gamma.width,
                                        gamma.height,
                                        gamma.data,
                                        gamma.row_stride,
                                        kTextureUsageReadWriteRender,
                                        "PISFlowAi-Sep-gamma");
            if (gamma_texture == nullptr) {
                releaseObjects(upper_texture, lower_texture, nullptr, nullptr,
                               nullptr);
                return executionError(
                    "无法创建 PISFlowAi_Sep gamma Metal 纹理");
            }
        }

        void* flow_texture = makeTexture(kPixelFormatRgba32Float,
                                         flow_width_,
                                         flow_height_,
                                         nullptr,
                                         0U,
                                         kTextureUsageReadWriteRender,
                                         "PISFlowAi-Sep-flow");
        void* output_texture = makeTexture(metalPixelFormat(),
                                           options_.seam_width,
                                           core_seam_height_,
                                           nullptr,
                                           0U,
                                           kTextureUsageReadWriteRender,
                                           "PISFlowAi-Sep-output");
        void* fence = runtime_.send<void*>(device_, "newFence");
        if (flow_texture == nullptr || output_texture == nullptr ||
            fence == nullptr) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "无法创建 PISFlowAi_Sep 两阶段 flow/output/fence 资源");
        }

        using Bool = signed char;
        runtime_.send<void>(
            stitcher_,
            "aiStitchCalcFlow:seam1:enableSG:sgGammaTex:flowLr:fence:",
            upper_texture,
            lower_texture,
            static_cast<Bool>(frame_options.enable_sun_glare ? 1 : 0),
            gamma_texture,
            flow_texture,
            fence);
        runtime_.send<void>(
            stitcher_,
            "aiStitchWarpFusion:seam1:flowLr:blended_out:fence:"
            "isCompensate:useLSC:",
            upper_texture,
            lower_texture,
            flow_texture,
            output_texture,
            fence,
            static_cast<Bool>(frame_options.compensate ? 1 : 0),
            static_cast<Bool>(frame_options.use_lsc ? 1 : 0));

        Status queue_status = waitForQueue();
        if (!queue_status) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            state_ = DjiPisFlowAiSepState::execution_failed;
            return queue_status;
        }

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        // PISFlowAi_Sep 与同步 ordinary AI 的状态写法不同：build 26798
        // 两阶段成功并完成 dInfer 推理后仍可保持 0x10，不一定写入 0x40。
        // Metal FIFO 已在上方同步完成；这里保留初始化成功位并拒绝两类失败位。
        if ((stitch_status_ & UINT64_C(0x10)) == 0U ||
            (stitch_status_ & UINT64_C(0x20)) != 0U ||
            (stitch_status_ & UINT64_C(0x80)) != 0U) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            std::ostringstream stream;
            stream << "DJI PISFlowAi_Sep 执行状态失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            state_ = DjiPisFlowAiSepState::execution_failed;
            return Status::error(ErrorCode::unsupported, stream.str());
        }

        bool has_cylinder_cpst = false;
        if (frame_options.compensate) {
            const auto cpst_error =
                [&](std::string message) -> Result<DjiPisFlowAiSepResult> {
                releaseObjects(upper_texture, lower_texture, gamma_texture,
                               flow_texture, output_texture);
                releaseObject(fence);
                state_ = DjiPisFlowAiSepState::execution_failed;
                return Status::error(ErrorCode::unsupported,
                                     std::move(message));
            };

            // aiStitchWarpFusion 的标准补偿分支会在返回前把本帧结果写入
            // Stitcher map。FIFO wait 后再调用同一公开 getter，可安全读取
            // MTLBuffer.contents；局部 payload 每帧重新构造，不保留上帧引用。
            void* dictionary = runtime_.send<void*>(
                stitcher_, "getCpstFactorsResult");
            void* dictionary_class = runtime_.objectClass("NSDictionary");
            void* string_class = runtime_.objectClass("NSString");
            void* number_class = runtime_.objectClass("NSNumber");
            if (dictionary == nullptr || dictionary_class == nullptr ||
                string_class == nullptr || number_class == nullptr ||
                runtime_.send<Bool>(dictionary, "isKindOfClass:",
                                    dictionary_class) == 0) {
                return cpst_error(
                    "PISFlowAi_Sep getCpstFactorsResult 未返回 NSDictionary");
            }

            const auto value_for_key = [&](const char* key) -> void* {
                void* key_string = runtime_.send<void*>(
                    string_class, "stringWithUTF8String:", key);
                return key_string != nullptr
                           ? runtime_.send<void*>(dictionary,
                                                  "objectForKey:",
                                                  key_string)
                           : nullptr;
            };
            const auto number_for_key = [&](const char* key,
                                            std::int32_t* destination) {
                void* value = value_for_key(key);
                if (value == nullptr ||
                    runtime_.send<Bool>(value, "isKindOfClass:",
                                        number_class) == 0) {
                    return false;
                }
                *destination =
                    runtime_.send<std::int32_t>(value, "intValue");
                return true;
            };
            if (!number_for_key("ext_alpha_h",
                                &cylinder_cpst.ext_alpha_h) ||
                !number_for_key("edge_ext_alpha_h",
                                &cylinder_cpst.edge_ext_alpha_h)) {
                return cpst_error(
                    "PISFlowAi_Sep CPST 缺少两个 NSNumber 高度标量");
            }
            const Status cpst_height_status =
                validateDjiPisFlowAiSepCpstAlphaHeights(
                    cylinder_cpst.ext_alpha_h,
                    cylinder_cpst.edge_ext_alpha_h,
                    options_.cpst_source_height);
            if (!cpst_height_status) {
                return cpst_error(cpst_height_status.message);
            }

            const auto copy_buffer =
                [&](const char* key,
                    std::vector<float>* destination,
                    std::size_t copied_count,
                    std::size_t minimum_count,
                    std::size_t maximum_count) -> Status {
                void* buffer = value_for_key(key);
                if (buffer == nullptr ||
                    runtime_.send<Bool>(
                        buffer,
                        "respondsToSelector:",
                        runtime_.selector("length")) == 0 ||
                    runtime_.send<Bool>(
                        buffer,
                        "respondsToSelector:",
                        runtime_.selector("contents")) == 0) {
                    return Status::error(
                        ErrorCode::unsupported,
                        std::string("PISFlowAi_Sep CPST 缺少 MTLBuffer key: ") +
                            key);
                }
                const std::size_t length =
                    runtime_.send<std::size_t>(buffer, "length");
                void* contents = runtime_.send<void*>(buffer, "contents");
                if (minimum_count >
                        std::numeric_limits<std::size_t>::max() /
                            sizeof(float) ||
                    maximum_count >
                        std::numeric_limits<std::size_t>::max() /
                            sizeof(float)) {
                    return Status::error(
                        ErrorCode::out_of_bounds,
                        "PISFlowAi_Sep CPST buffer 长度计算溢出");
                }
                const std::size_t minimum_bytes =
                    minimum_count * sizeof(float);
                const std::size_t maximum_bytes =
                    maximum_count * sizeof(float);
                if (contents == nullptr || length < minimum_bytes ||
                    length > maximum_bytes ||
                    (length % sizeof(float)) != 0U ||
                    destination->size() < copied_count) {
                    std::ostringstream stream;
                    stream << "PISFlowAi_Sep CPST MTLBuffer 长度/contents 无效: "
                           << key << "，length=" << length
                           << "，期望范围=[" << minimum_bytes << ','
                           << maximum_bytes << ']';
                    return Status::error(ErrorCode::unsupported,
                                         stream.str());
                }
                destination->resize(copied_count);
                if (copied_count != 0U) {
                    std::memcpy(destination->data(),
                                contents,
                                copied_count * sizeof(float));
                }
                return Status::success();
            };

            const std::array<std::pair<const char*, std::vector<float>*>, 8U>
                factors{{
                    {"y00", &cylinder_cpst.y00},
                    {"cr00", &cylinder_cpst.cr00},
                    {"cb00", &cylinder_cpst.cb00},
                    {"y01", &cylinder_cpst.y01},
                    {"cr01", &cylinder_cpst.cr01},
                    {"cb01", &cylinder_cpst.cb01},
                    {"mean_gray00", &cylinder_cpst.mean_gray00},
                    {"mean_gray01", &cylinder_cpst.mean_gray01},
                }};
            for (const auto& factor : factors) {
                const Status copied = copy_buffer(factor.first,
                                                  factor.second,
                                                  options_.seam_width,
                                                  options_.seam_width,
                                                  options_.seam_width);
                if (!copied) return cpst_error(copied.message);
            }

            const std::size_t alpha_width =
                static_cast<std::size_t>(cylinder_cpst.ext_alpha_h);
            Status copied = copy_buffer("alpha00",
                                        &cylinder_cpst.alpha00,
                                        alpha_width,
                                        alpha_width,
                                        options_.cpst_source_height);
            if (!copied) return cpst_error(copied.message);
            copied = copy_buffer("alpha01",
                                 &cylinder_cpst.alpha01,
                                 alpha_width,
                                 alpha_width,
                                 options_.cpst_source_height);
            if (!copied) return cpst_error(copied.message);

            const std::size_t edge_alpha_width =
                static_cast<std::size_t>(cylinder_cpst.edge_ext_alpha_h);
            if (edge_alpha_width == 0U) {
                cylinder_cpst.edge_y_00.clear();
                cylinder_cpst.edge_cr_00.clear();
                cylinder_cpst.edge_cb_00.clear();
                cylinder_cpst.edge_y_01.clear();
                cylinder_cpst.edge_cr_01.clear();
                cylinder_cpst.edge_cb_01.clear();
                cylinder_cpst.edge_alpha_00.clear();
                cylinder_cpst.edge_alpha_01.clear();
            } else {
                const std::array<
                    std::pair<const char*, std::vector<float>*>, 6U>
                    edge_factors{{
                        {"edge_y_00", &cylinder_cpst.edge_y_00},
                        {"edge_cr_00", &cylinder_cpst.edge_cr_00},
                        {"edge_cb_00", &cylinder_cpst.edge_cb_00},
                        {"edge_y_01", &cylinder_cpst.edge_y_01},
                        {"edge_cr_01", &cylinder_cpst.edge_cr_01},
                        {"edge_cb_01", &cylinder_cpst.edge_cb_01},
                    }};
                for (const auto& factor : edge_factors) {
                    copied = copy_buffer(factor.first,
                                         factor.second,
                                         options_.seam_width,
                                         options_.seam_width,
                                         options_.seam_width);
                    if (!copied) return cpst_error(copied.message);
                }
                copied = copy_buffer("edge_alpha_00",
                                     &cylinder_cpst.edge_alpha_00,
                                     edge_alpha_width,
                                     edge_alpha_width,
                                     options_.cpst_source_height);
                if (!copied) return cpst_error(copied.message);
                copied = copy_buffer("edge_alpha_01",
                                     &cylinder_cpst.edge_alpha_01,
                                     edge_alpha_width,
                                     edge_alpha_width,
                                     options_.cpst_source_height);
                if (!copied) return cpst_error(copied.message);
            }

            cylinder_cpst.valid = true;
            const Status cpst_status = cylinder_cpst.validate();
            if (!cpst_status) return cpst_error(cpst_status.message);
            has_cylinder_cpst = true;
        }

        if (runtime_.send<std::uint64_t>(output_texture, "pixelFormat") !=
                metalPixelFormat() ||
            runtime_.send<std::size_t>(output_texture, "width") !=
                options_.seam_width ||
            runtime_.send<std::size_t>(output_texture, "height") !=
                core_seam_height_) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep output 的尺寸或格式不符合初始化契约");
        }
        if (runtime_.send<std::uint64_t>(flow_texture, "pixelFormat") !=
                kPixelFormatRgba32Float ||
            runtime_.send<std::size_t>(flow_texture, "width") != flow_width_ ||
            runtime_.send<std::size_t>(flow_texture, "height") != flow_height_) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep flow 的尺寸或格式不符合初始化契约");
        }

        // build 26798 的两阶段 selector 虽要求传入 flowLr，但实际不写它。
        // 先锁定该反证，避免以后误把 ABI 占位纹理当成最终 AI 对齐场。
        runtime_.send<void>(
            flow_texture,
            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
            flow_rgba_scratch.data(),
            flow_width_ * 4U * sizeof(float),
            region2d(flow_width_, flow_height_),
            static_cast<std::size_t>(0));
        if (!std::all_of(flow_rgba_scratch.begin(),
                         flow_rgba_scratch.end(),
                         [](float value) { return value == 0.0F; })) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep 外部 flowLr 不再是全零 ABI 占位纹理");
        }

        // Stitcher::_pis_flow_ai_sep 是 libc++ shared_ptr，首字为原始对象指针。
        // 所有偏移都只在上方已校验 SHA-256 的 build 26798 上使用，并在读回前
        // 再核对 Metal 资源格式、尺寸与缓冲长度，ABI 漂移时立即关闭路径。
        const auto* stitcher_bytes =
            static_cast<const std::uint8_t*>(stitcher_);
        void* pis_flow_ai_sep = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherPisFlowAiSepOffset);
        if (pis_flow_ai_sep == nullptr) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError("Stitcher 没有已构造的 PISFlowAi_Sep 对象");
        }
        const auto* pis_bytes =
            static_cast<const std::uint8_t*>(pis_flow_ai_sep);
        if (pis_bytes[kPisFlowAiSepFilterBgraOffset] != 0U) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep filterBgra 已开启，超出正式 10.1.0 重放契约");
        }

        void* alignment_cv_texture = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiSepAlignmentCvTextureOffset);
        void* threshold_buffer = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiSepThresholdBufferOffset);
        void* blend_seam_buffer = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiSepBlendSeamBufferOffset);
        void* image_l_boundary_buffer = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherImageLBoundaryOffset);
        void* image_r_boundary_buffer = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherImageRBoundaryOffset);
        if (alignment_cv_texture == nullptr || threshold_buffer == nullptr ||
            blend_seam_buffer == nullptr ||
            image_l_boundary_buffer == nullptr ||
            image_r_boundary_buffer == nullptr) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep 私有 flow/threshold/boundary/seam 资源为空");
        }

        void* alignment_texture =
            cv_metal_texture_get_texture_(alignment_cv_texture);
        if (alignment_texture == nullptr ||
            runtime_.send<std::uint64_t>(alignment_texture, "pixelFormat") !=
                kPixelFormatRgba32Float ||
            runtime_.send<std::size_t>(alignment_texture, "width") !=
                flow_width_ ||
            runtime_.send<std::size_t>(alignment_texture, "height") !=
                flow_height_) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep 私有最终 flow 不是预期 RGBA32Float 几何");
        }

        const std::size_t column_bytes =
            options_.seam_width * sizeof(std::int32_t);
        const auto exact_buffer = [&](void* buffer) {
            return runtime_.send<std::size_t>(buffer, "length") ==
                       column_bytes &&
                   runtime_.send<void*>(buffer, "contents") != nullptr;
        };
        if (!exact_buffer(threshold_buffer) ||
            !exact_buffer(blend_seam_buffer) ||
            !exact_buffer(image_l_boundary_buffer) ||
            !exact_buffer(image_r_boundary_buffer)) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAi_Sep 私有逐列缓冲不是 seam_width×4 字节");
        }

        runtime_.send<void>(
            alignment_texture,
            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
            flow_rgba_scratch.data(),
            flow_width_ * 4U * sizeof(float),
            region2d(flow_width_, flow_height_),
            static_cast<std::size_t>(0));
        for (std::size_t y = 0U; y < flow_height_; ++y) {
            for (std::size_t x = 0U; x < flow_width_; ++x) {
                const std::size_t source =
                    (y * flow_width_ + x) * 4U;
                const std::size_t destination =
                    y * internal_flow.alignment_grid.row_stride + x * 2U;
                const float flow_x = flow_rgba_scratch[source];
                const float flow_y = flow_rgba_scratch[source + 1U];
                if (!std::isfinite(flow_x) || !std::isfinite(flow_y)) {
                    releaseObjects(upper_texture, lower_texture,
                                   gamma_texture, flow_texture,
                                   output_texture);
                    releaseObject(fence);
                    return executionError(
                        "PISFlowAi_Sep 私有最终 flow 包含非有限值");
                }
                internal_flow.alignment_grid.values[destination] = flow_x;
                internal_flow.alignment_grid.values[destination + 1U] =
                    flow_y;
            }
        }
        std::memcpy(
            internal_flow.flow_thresholds.data(),
            runtime_.send<void*>(threshold_buffer, "contents"),
            column_bytes);
        std::memcpy(
            warped_boundaries.imageL_last_valid_row.data(),
            runtime_.send<void*>(image_l_boundary_buffer, "contents"),
            column_bytes);
        std::memcpy(
            warped_boundaries.imageR_first_valid_row.data(),
            runtime_.send<void*>(image_r_boundary_buffer, "contents"),
            column_bytes);
        std::memcpy(
            blend_seam_y.data(),
            runtime_.send<void*>(blend_seam_buffer, "contents"),
            column_bytes);

        const std::int32_t last_row =
            static_cast<std::int32_t>(core_seam_height_ - 1U);
        const std::int32_t end_row =
            static_cast<std::int32_t>(core_seam_height_);
        for (std::size_t x = 0U; x < options_.seam_width; ++x) {
            const float threshold = internal_flow.flow_thresholds[x];
            if (!std::isfinite(threshold) || threshold < 0.0F ||
                warped_boundaries.imageL_last_valid_row[x] < 0 ||
                warped_boundaries.imageL_last_valid_row[x] > last_row ||
                warped_boundaries.imageR_first_valid_row[x] < 0 ||
                warped_boundaries.imageR_first_valid_row[x] > end_row ||
                blend_seam_y[x] < 0 || blend_seam_y[x] > last_row) {
                releaseObjects(upper_texture, lower_texture, gamma_texture,
                               flow_texture, output_texture);
                releaseObject(fence);
                return executionError(
                    "PISFlowAi_Sep 私有逐列 threshold/boundary/seam 数值越界");
            }
        }

        bool has_compensated_replay = false;
        if (frame_options.compensate) {
            void* compensator = *reinterpret_cast<void* const*>(
                stitcher_bytes + kStitcherCompensatorOffset);
            void* edge_compensator = *reinterpret_cast<void* const*>(
                stitcher_bytes + kStitcherEdgeCompensatorOffset);
            if (compensator == nullptr || edge_compensator == nullptr) {
                releaseObjects(upper_texture, lower_texture, gamma_texture,
                               flow_texture, output_texture);
                releaseObject(fence);
                return executionError(
                    "PISFlowAi_Sep compensate=true 但补偿器对象为空");
            }
            const auto* compensator_bytes =
                static_cast<const std::uint8_t*>(compensator);
            const auto* edge_compensator_bytes =
                static_cast<const std::uint8_t*>(edge_compensator);
            void* ver_alpha0 = *reinterpret_cast<void* const*>(
                compensator_bytes + kCompensatorVerAlpha0Offset);
            void* ver_alpha1 = *reinterpret_cast<void* const*>(
                compensator_bytes + kCompensatorVerAlpha1Offset);
            void* hor_factors0 = *reinterpret_cast<void* const*>(
                compensator_bytes + kCompensatorHorFactors0Offset);
            void* hor_factors1 = *reinterpret_cast<void* const*>(
                compensator_bytes + kCompensatorHorFactors1Offset);
            void* edge_gains0 = *reinterpret_cast<void* const*>(
                edge_compensator_bytes + kEdgeCompensatorGains0Offset);
            void* edge_gains1 = *reinterpret_cast<void* const*>(
                edge_compensator_bytes + kEdgeCompensatorGains1Offset);
            const std::array<void*, 6U> buffers{{
                ver_alpha0,
                ver_alpha1,
                hor_factors0,
                hor_factors1,
                edge_gains0,
                edge_gains1,
            }};
            const std::array<std::size_t, 6U> expected_bytes{{
                core_seam_height_ * sizeof(float),
                core_seam_height_ * sizeof(float),
                options_.seam_width * 4U * sizeof(float),
                options_.seam_width * 4U * sizeof(float),
                options_.seam_width * 3U * sizeof(float),
                options_.seam_width * 3U * sizeof(float),
            }};
            for (std::size_t index = 0U; index < buffers.size(); ++index) {
                if (buffers[index] == nullptr ||
                    runtime_.send<std::size_t>(
                        buffers[index], "length") != expected_bytes[index] ||
                    runtime_.send<void*>(
                        buffers[index], "contents") == nullptr) {
                    releaseObjects(upper_texture, lower_texture,
                                   gamma_texture, flow_texture,
                                   output_texture);
                    releaseObject(fence);
                    return executionError(
                        "PISFlowAi_Sep 六组补偿缓冲的精确长度或 contents 无效");
                }
            }
            const std::array<std::vector<float>*, 6U> destinations{{
                &compensation_replay.ver_alpha0,
                &compensation_replay.ver_alpha1,
                &compensation_replay.hor_factors0,
                &compensation_replay.hor_factors1,
                &compensation_replay.hor_edge_gains0,
                &compensation_replay.hor_edge_gains1,
            }};
            for (std::size_t index = 0U; index < buffers.size(); ++index) {
                std::memcpy(
                    destinations[index]->data(),
                    runtime_.send<void*>(buffers[index], "contents"),
                    expected_bytes[index]);
                if (!std::all_of(
                        destinations[index]->begin(),
                        destinations[index]->end(),
                        [](float value) { return std::isfinite(value); })) {
                    releaseObjects(upper_texture, lower_texture,
                                   gamma_texture, flow_texture,
                                   output_texture);
                    releaseObject(fence);
                    return executionError(
                        "PISFlowAi_Sep 补偿缓冲包含非有限值");
                }
            }
            const auto alpha_valid = [](const std::vector<float>& values) {
                return std::all_of(
                    values.begin(), values.end(), [](float value) {
                        return value >= 0.0F && value <= 1.0F;
                    });
            };
            if (!alpha_valid(compensation_replay.ver_alpha0) ||
                !alpha_valid(compensation_replay.ver_alpha1)) {
                releaseObjects(upper_texture, lower_texture, gamma_texture,
                               flow_texture, output_texture);
                releaseObject(fence);
                return executionError(
                    "PISFlowAi_Sep 垂直补偿 alpha 超出 [0,1]");
            }
            compensation_replay.valid = true;
            has_compensated_replay =
                options_.product_version == "00.1.0" ||
                options_.product_version == "10.1.0";
        }

        runtime_.send<void>(
            output_texture,
            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
            blended.pixels.data(),
            blended.row_stride,
            region2d(blended.width, blended.height),
            static_cast<std::size_t>(0));

        if (gamma_texture != nullptr &&
            frame_options.sun_glare_gamma != nullptr) {
            const DjiPisFlowAiSepGammaView gamma =
                *frame_options.sun_glare_gamma;
            runtime_.send<void>(
                gamma_texture,
                "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                gamma_output->pixels.data(),
                gamma_output->row_stride,
                region2d(gamma.width, gamma.height),
                static_cast<std::size_t>(0));
        }

        releaseObjects(upper_texture, lower_texture, gamma_texture,
                       flow_texture, output_texture);
        releaseObject(fence);
        ++frame_count_;
        const bool has_replay_geometry =
            (options_.product_version == "00.1.0" ||
             options_.product_version == "10.1.0") &&
            !frame_options.compensate && !frame_options.use_lsc &&
            !options_.low_level_color_adjust &&
            !options_.low_level_color_blend;
        return DjiPisFlowAiSepResult{
            std::move(blended),
            std::move(gamma_output),
            std::move(internal_flow),
            std::move(warped_boundaries),
            std::move(blend_seam_y),
            has_replay_geometry,
            std::move(compensation_replay),
            has_compensated_replay,
            std::move(cylinder_cpst),
            has_cylinder_cpst,
            stitch_status_,
            core_seam_height_,
            flow_width_,
            flow_height_,
        };
#else
        (void)upper;
        (void)lower;
        (void)frame_options;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAi_Sep Host 只支持 macOS arm64");
#endif
    }

    Result<DjiPisFlowAiSepMetalResult> stitchMetal(
        const MetalBgra8UnormFrame& upper,
        const MetalBgra8UnormFrame& lower,
        MetalBgra8UnormFrame& output,
        DjiPisFlowAiSepMetalFrameOptions frame_options,
        bool require_configuration_generation,
        std::uint64_t expected_configuration_generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (require_configuration_generation &&
            !configuration_generation_.matches(
                expected_configuration_generation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep Metal Host 的初始化配置已在分发期间改变");
        }
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAiSepState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep Host 尚未成功初始化");
        }

        void* upper_texture = nullptr;
        Status texture_status = validateBorrowedBgraTexture(
            upper,
            options_.seam_width,
            options_.seam_height_wide,
            "upper",
            upper_texture);
        if (!texture_status) return texture_status;
        void* lower_texture = nullptr;
        texture_status = validateBorrowedBgraTexture(
            lower,
            options_.seam_width,
            options_.seam_height_wide,
            "lower",
            lower_texture);
        if (!texture_status) return texture_status;
        void* output_texture = nullptr;
        texture_status = validateBorrowedBgraTexture(
            output,
            options_.seam_width,
            core_seam_height_,
            "output",
            output_texture);
        if (!texture_status) return texture_status;
        if (output_texture == upper_texture || output_texture == lower_texture) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep Metal output 不得与 upper/lower 输入纹理别名");
        }

        if (flow_width_ >
                std::numeric_limits<std::size_t>::max() / flow_height_ ||
            flow_width_ * flow_height_ >
                std::numeric_limits<std::size_t>::max() / 4U) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "PISFlowAi_Sep Metal flow 缓冲尺寸溢出");
        }

        // 与 CPU 产品入口相同，所有可能分配失败的 CPU 结果缓冲都必须在两个
        // selector 前完成，避免产品时序已推进而 Host frame_count 未推进。
        DjiPisFlowAiSepCpstPayload cylinder_cpst;
        std::vector<float> flow_rgba_scratch;
        try {
            flow_rgba_scratch.resize(flow_width_ * flow_height_ * 4U);
            if (frame_options.compensate) {
                allocateCylinderCpstScratch(cylinder_cpst);
            }
        } catch (const std::bad_alloc&) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAi_Sep Metal 在推进产品时序前无法分配 CPST/flow 缓冲");
        } catch (const std::length_error&) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAi_Sep Metal CPST/flow 缓冲大小超出容器限制");
        }

        Status cached = ensureBorrowedResources(flow_rgba_scratch);
        if (!cached) {
            state_ = DjiPisFlowAiSepState::execution_failed;
            return cached;
        }

        AutoreleasePool pool(runtime_);
        using Bool = signed char;
        runtime_.send<void>(
            stitcher_,
            "aiStitchCalcFlow:seam1:enableSG:sgGammaTex:flowLr:fence:",
            upper_texture,
            lower_texture,
            static_cast<Bool>(0),
            static_cast<void*>(nullptr),
            borrowed_flow_texture_,
            borrowed_fence_);
        runtime_.send<void>(
            stitcher_,
            "aiStitchWarpFusion:seam1:flowLr:blended_out:fence:"
            "isCompensate:useLSC:",
            upper_texture,
            lower_texture,
            borrowed_flow_texture_,
            output_texture,
            borrowed_fence_,
            static_cast<Bool>(frame_options.compensate ? 1 : 0),
            static_cast<Bool>(frame_options.use_lsc ? 1 : 0));

        Status queue_status = waitForQueue();
        if (!queue_status) {
            state_ = DjiPisFlowAiSepState::execution_failed;
            return queue_status;
        }

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        if ((stitch_status_ & UINT64_C(0x10)) == 0U ||
            (stitch_status_ & UINT64_C(0x20)) != 0U ||
            (stitch_status_ & UINT64_C(0x80)) != 0U) {
            std::ostringstream stream;
            stream << "DJI PISFlowAi_Sep Metal 执行状态失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            state_ = DjiPisFlowAiSepState::execution_failed;
            return Status::error(ErrorCode::unsupported, stream.str());
        }

        bool has_cylinder_cpst = false;
        if (frame_options.compensate) {
            Status cpst_status = readCylinderCpst(cylinder_cpst);
            if (!cpst_status) {
                state_ = DjiPisFlowAiSepState::execution_failed;
                return cpst_status;
            }
            has_cylinder_cpst = true;
        }

        texture_status = validateBorrowedBgraTexture(
            output,
            options_.seam_width,
            core_seam_height_,
            "output 完成态",
            output_texture);
        if (!texture_status) {
            state_ = DjiPisFlowAiSepState::execution_failed;
            return texture_status;
        }
        if (runtime_.send<std::uint64_t>(borrowed_flow_texture_,
                                        "pixelFormat") !=
                kPixelFormatRgba32Float ||
            runtime_.send<std::size_t>(borrowed_flow_texture_, "width") !=
                flow_width_ ||
            runtime_.send<std::size_t>(borrowed_flow_texture_, "height") !=
                flow_height_ ||
            runtime_.send<void*>(borrowed_flow_texture_, "device") != device_ ||
            runtime_.send<void*>(borrowed_fence_, "device") != device_) {
            state_ = DjiPisFlowAiSepState::execution_failed;
            return Status::error(
                ErrorCode::invalid_format,
                "PISFlowAi_Sep Metal 缓存 flow/fence 的设备或几何合同失配");
        }

        float flow_min = std::numeric_limits<float>::infinity();
        float flow_max = -std::numeric_limits<float>::infinity();
        Status summary = readFlowSummaryAndValidatePrivateResources(
            flow_rgba_scratch, flow_min, flow_max);
        if (!summary) {
            state_ = DjiPisFlowAiSepState::execution_failed;
            return summary;
        }

        ++frame_count_;
        return DjiPisFlowAiSepMetalResult{
            std::move(cylinder_cpst),
            has_cylinder_cpst,
            stitch_status_,
            flow_min,
            flow_max,
            core_seam_height_,
            flow_width_,
            flow_height_,
        };
#else
        (void)upper;
        (void)lower;
        (void)output;
        (void)frame_options;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAi_Sep Metal Host 只支持 macOS arm64");
#endif
    }

    Status resetTemporalState() {
        std::lock_guard<std::mutex> lock(mutex_);
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAiSepState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep Host 尚未成功初始化");
        }
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 resetTemporalState 没有复位普通 "
            "PISFlowAi_Sep；请 reset() 后重新 initialize()");
#else
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAi_Sep Host 只支持 macOS arm64");
#endif
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
    }

    DjiPisFlowAiSepState state() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_;
    }

    std::uint64_t frameCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return frame_count_;
    }

    std::uint64_t stitchStatus() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return stitch_status_;
    }

    std::size_t seamWidth() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.seam_width;
    }

    std::size_t seamHeightWide() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.seam_height_wide;
    }

    std::size_t coreSeamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return core_seam_height_;
    }

    std::size_t flowWidth() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return flow_width_;
    }

    std::size_t flowHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return flow_height_;
    }

    PixelFormat pixelFormat() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.pixel_format;
    }

    std::string productVersion() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.product_version;
    }

    float cropRatioTop() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.crop_ratio_top;
    }

    float cropRatioBottom() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.crop_ratio_bottom;
    }

    bool formalUseDInfer() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.use_dinfer;
    }

    bool sunGlareLowLevel() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.sun_glare_low_level;
    }

    bool lowLevelColorAdjust() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.low_level_color_adjust;
    }

    bool lowLevelColorBlend() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.low_level_color_blend;
    }

    std::uint64_t configurationGeneration() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return configuration_generation_.value();
    }

private:
#if defined(__APPLE__) && defined(__aarch64__)
    Status failInitialize(Status status) {
        resetUnlocked();
        state_ = DjiPisFlowAiSepState::initialization_failed;
        return status;
    }

    std::uint64_t metalPixelFormat() const noexcept {
        return options_.pixel_format == PixelFormat::bgra8
                   ? kPixelFormatBgra8Unorm
                   : kPixelFormatRgba8Unorm;
    }

    Status validateSeam(ConstImageView view, const char* label) const {
        Status valid = view.validate();
        if (!valid) return valid;
        if (view.format != options_.pixel_format) {
            return Status::error(
                ErrorCode::invalid_format,
                std::string("PISFlowAi_Sep ") + label +
                    " 的物理 RGBA/BGRA 格式必须与 Host 初始化值完全一致");
        }
        if (view.width != options_.seam_width ||
            view.height != options_.seam_height_wide) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("PISFlowAi_Sep ") + label +
                    " 尺寸必须与初始化 seam 完全一致");
        }
        return Status::success();
    }

    Status validateGamma(const DjiPisFlowAiSepFrameOptions& frame) const {
        if (frame.sun_glare_gamma == nullptr) return Status::success();
        const DjiPisFlowAiSepGammaView gamma = *frame.sun_glare_gamma;
        Status valid = gamma.validate();
        if (!valid) return valid;
        if (gamma.width != kGammaWidth || gamma.height != kGammaHeight) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep gamma 必须是正式 app 的 789x394 "
                "RGBA16Float 纹理");
        }
        return Status::success();
    }

    Status validateBorrowedBgraTexture(
        const MetalBgra8UnormFrame& frame,
        std::size_t expected_width,
        std::size_t expected_height,
        const char* label,
        void*& texture) const {
        texture = nullptr;
        if (!frame.valid()) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("PISFlowAi_Sep Metal ") + label +
                    " lease 为空或已经被 move");
        }
        constexpr MetalBgra8UnormTextureUsage kRequiredUsage =
            MetalBgra8UnormTextureUsage::shader_read |
            MetalBgra8UnormTextureUsage::shader_write |
            MetalBgra8UnormTextureUsage::render_target;
        if (frame.pixelFormat() !=
                MetalBgra8UnormPixelFormat::bgra8_unorm ||
            frame.width() != expected_width ||
            frame.height() != expected_height ||
            !hasMetalBgra8UnormTextureUsage(frame.usage(), kRequiredUsage)) {
            return Status::error(
                ErrorCode::invalid_format,
                std::string("PISFlowAi_Sep Metal ") + label +
                    " 必须是预期几何且具备 usage=ShaderRead|ShaderWrite|"
                    "RenderTarget 的 BGRA8Unorm lease");
        }

        texture = MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(frame);
        void* frame_device =
            MetalBgra8UnormFrameAppleBridge::borrowedAppleDevice(frame);
        const std::uint64_t host_identity =
            device_ != nullptr
                ? runtime_.send<std::uint64_t>(device_, "registryID")
                : 0U;
        if (texture == nullptr || frame_device == nullptr ||
            frame_device != device_ || host_identity == 0U ||
            frame.deviceIdentity() != host_identity ||
            runtime_.send<void*>(texture, "device") != device_) {
            texture = nullptr;
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("PISFlowAi_Sep Metal ") + label +
                    " 与 Host 不是同一个 MTLDevice");
        }

        const std::uint64_t native_usage =
            runtime_.send<std::uint64_t>(texture, "usage");
        if (runtime_.send<std::size_t>(texture, "textureType") != 2U ||
            runtime_.send<std::uint64_t>(texture, "pixelFormat") !=
                kPixelFormatBgra8Unorm ||
            runtime_.send<std::size_t>(texture, "width") != expected_width ||
            runtime_.send<std::size_t>(texture, "height") != expected_height ||
            runtime_.send<std::size_t>(texture, "depth") != 1U ||
            runtime_.send<std::size_t>(texture, "arrayLength") != 1U ||
            runtime_.send<std::size_t>(texture, "sampleCount") != 1U ||
            runtime_.send<std::size_t>(texture, "mipmapLevelCount") != 1U ||
            (native_usage & UINT64_C(7)) != UINT64_C(7)) {
            texture = nullptr;
            return Status::error(
                ErrorCode::invalid_format,
                std::string("PISFlowAi_Sep Metal ") + label +
                    " 的原生 MTLTexture 格式、几何或 usage 合同失配");
        }
        return Status::success();
    }

    void allocateCylinderCpstScratch(
        DjiPisFlowAiSepCpstPayload& cpst) const {
        cpst.factor_width = options_.seam_width;
        const std::array<std::vector<float>*, 8U> base{{
            &cpst.y00,
            &cpst.cr00,
            &cpst.cb00,
            &cpst.y01,
            &cpst.cr01,
            &cpst.cb01,
            &cpst.mean_gray00,
            &cpst.mean_gray01,
        }};
        for (std::vector<float>* values : base) {
            values->resize(options_.seam_width);
        }
        cpst.alpha00.resize(options_.cpst_source_height);
        cpst.alpha01.resize(options_.cpst_source_height);
        const std::array<std::vector<float>*, 6U> edges{{
            &cpst.edge_y_00,
            &cpst.edge_cr_00,
            &cpst.edge_cb_00,
            &cpst.edge_y_01,
            &cpst.edge_cr_01,
            &cpst.edge_cb_01,
        }};
        for (std::vector<float>* values : edges) {
            values->resize(options_.seam_width);
        }
        cpst.edge_alpha_00.resize(options_.cpst_source_height);
        cpst.edge_alpha_01.resize(options_.cpst_source_height);
    }

    Status ensureBorrowedResources(std::vector<float>& zero_scratch) {
        if (borrowed_flow_texture_ != nullptr && borrowed_fence_ != nullptr) {
            const std::uint64_t usage = runtime_.send<std::uint64_t>(
                borrowed_flow_texture_, "usage");
            if (runtime_.send<void*>(borrowed_flow_texture_, "device") !=
                    device_ ||
                runtime_.send<std::uint64_t>(borrowed_flow_texture_,
                                             "pixelFormat") !=
                    kPixelFormatRgba32Float ||
                runtime_.send<std::size_t>(borrowed_flow_texture_, "width") !=
                    flow_width_ ||
                runtime_.send<std::size_t>(borrowed_flow_texture_, "height") !=
                    flow_height_ ||
                (usage & UINT64_C(7)) != UINT64_C(7) ||
                runtime_.send<void*>(borrowed_fence_, "device") != device_) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "PISFlowAi_Sep Metal 缓存 flow/fence 合同失配");
            }
            return Status::success();
        }
        if (borrowed_flow_texture_ != nullptr || borrowed_fence_ != nullptr) {
            releaseObject(borrowed_fence_);
            borrowed_fence_ = nullptr;
            releaseObject(borrowed_flow_texture_);
            borrowed_flow_texture_ = nullptr;
        }
        if (zero_scratch.size() != flow_width_ * flow_height_ * 4U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep Metal flow 零初始化缓冲尺寸不一致");
        }
        std::fill(zero_scratch.begin(), zero_scratch.end(), 0.0F);
        borrowed_flow_texture_ = makeTexture(
            kPixelFormatRgba32Float,
            flow_width_,
            flow_height_,
            zero_scratch.data(),
            flow_width_ * 4U * sizeof(float),
            kTextureUsageReadWriteRender,
            "PISFlowAi-Sep-borrowed-flow");
        borrowed_fence_ = runtime_.send<void*>(device_, "newFence");
        if (borrowed_flow_texture_ == nullptr || borrowed_fence_ == nullptr) {
            releaseObject(borrowed_fence_);
            borrowed_fence_ = nullptr;
            releaseObject(borrowed_flow_texture_);
            borrowed_flow_texture_ = nullptr;
            return Status::error(
                ErrorCode::io_error,
                "无法创建 PISFlowAi_Sep Metal 缓存 flow/fence");
        }
        void* string_class = runtime_.objectClass("NSString");
        if (string_class != nullptr) {
            void* label = runtime_.send<void*>(
                string_class,
                "stringWithUTF8String:",
                "PISFlowAi-Sep-borrowed-fence");
            if (label != nullptr) {
                runtime_.send<void>(borrowed_fence_, "setLabel:", label);
            }
        }
        return Status::success();
    }

    Status readCylinderCpst(DjiPisFlowAiSepCpstPayload& cpst) {
        using Bool = signed char;
        void* dictionary = runtime_.send<void*>(
            stitcher_, "getCpstFactorsResult");
        void* dictionary_class = runtime_.objectClass("NSDictionary");
        void* string_class = runtime_.objectClass("NSString");
        void* number_class = runtime_.objectClass("NSNumber");
        if (dictionary == nullptr || dictionary_class == nullptr ||
            string_class == nullptr || number_class == nullptr ||
            runtime_.send<Bool>(dictionary,
                                "isKindOfClass:",
                                dictionary_class) == 0) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal getCpstFactorsResult 未返回 NSDictionary");
        }

        const auto value_for_key = [&](const char* key) -> void* {
            void* key_string = runtime_.send<void*>(
                string_class, "stringWithUTF8String:", key);
            return key_string != nullptr
                ? runtime_.send<void*>(
                      dictionary, "objectForKey:", key_string)
                : nullptr;
        };
        const auto number_for_key = [&](const char* key,
                                        std::int32_t* destination) {
            void* value = value_for_key(key);
            if (value == nullptr ||
                runtime_.send<Bool>(value,
                                    "isKindOfClass:",
                                    number_class) == 0) {
                return false;
            }
            *destination = runtime_.send<std::int32_t>(value, "intValue");
            return true;
        };
        if (!number_for_key("ext_alpha_h", &cpst.ext_alpha_h) ||
            !number_for_key("edge_ext_alpha_h", &cpst.edge_ext_alpha_h)) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal CPST 缺少两个 NSNumber 高度标量");
        }
        const Status cpst_height_status =
            validateDjiPisFlowAiSepCpstAlphaHeights(
                cpst.ext_alpha_h,
                cpst.edge_ext_alpha_h,
                options_.cpst_source_height);
        if (!cpst_height_status) {
            return Status::error(
                ErrorCode::unsupported,
                std::string("PISFlowAi_Sep Metal ") +
                    cpst_height_status.message);
        }

        const auto copy_buffer = [&](const char* key,
                                     std::vector<float>& destination,
                                     std::size_t copied_count,
                                     std::size_t minimum_count,
                                     std::size_t maximum_count) -> Status {
            void* buffer = value_for_key(key);
            if (buffer == nullptr ||
                runtime_.send<Bool>(
                    buffer,
                    "respondsToSelector:",
                    runtime_.selector("length")) == 0 ||
                runtime_.send<Bool>(
                    buffer,
                    "respondsToSelector:",
                    runtime_.selector("contents")) == 0) {
                return Status::error(
                    ErrorCode::unsupported,
                    std::string("PISFlowAi_Sep Metal CPST 缺少 MTLBuffer key: ") +
                        key);
            }
            const std::size_t length =
                runtime_.send<std::size_t>(buffer, "length");
            void* contents = runtime_.send<void*>(buffer, "contents");
            if (minimum_count >
                    std::numeric_limits<std::size_t>::max() /
                        sizeof(float) ||
                maximum_count >
                    std::numeric_limits<std::size_t>::max() /
                        sizeof(float)) {
                return Status::error(
                    ErrorCode::out_of_bounds,
                    "PISFlowAi_Sep Metal CPST buffer 长度计算溢出");
            }
            const std::size_t minimum_bytes = minimum_count * sizeof(float);
            const std::size_t maximum_bytes = maximum_count * sizeof(float);
            if (contents == nullptr || length < minimum_bytes ||
                length > maximum_bytes || (length % sizeof(float)) != 0U ||
                destination.size() < copied_count) {
                std::ostringstream stream;
                stream << "PISFlowAi_Sep Metal CPST MTLBuffer 长度/contents 无效: "
                       << key << "，length=" << length << "，期望范围=["
                       << minimum_bytes << ',' << maximum_bytes << ']';
                return Status::error(ErrorCode::unsupported, stream.str());
            }
            destination.resize(copied_count);
            if (copied_count != 0U) {
                std::memcpy(destination.data(),
                            contents,
                            copied_count * sizeof(float));
            }
            return Status::success();
        };

        const std::array<std::pair<const char*, std::vector<float>*>, 8U>
            factors{{
                {"y00", &cpst.y00},
                {"cr00", &cpst.cr00},
                {"cb00", &cpst.cb00},
                {"y01", &cpst.y01},
                {"cr01", &cpst.cr01},
                {"cb01", &cpst.cb01},
                {"mean_gray00", &cpst.mean_gray00},
                {"mean_gray01", &cpst.mean_gray01},
            }};
        for (const auto& factor : factors) {
            Status copied = copy_buffer(factor.first,
                                        *factor.second,
                                        options_.seam_width,
                                        options_.seam_width,
                                        options_.seam_width);
            if (!copied) return copied;
        }

        const std::size_t alpha_width =
            static_cast<std::size_t>(cpst.ext_alpha_h);
        Status copied = copy_buffer("alpha00",
                                    cpst.alpha00,
                                    alpha_width,
                                    alpha_width,
                                    options_.cpst_source_height);
        if (!copied) return copied;
        copied = copy_buffer("alpha01",
                             cpst.alpha01,
                             alpha_width,
                             alpha_width,
                             options_.cpst_source_height);
        if (!copied) return copied;

        const std::size_t edge_alpha_width =
            static_cast<std::size_t>(cpst.edge_ext_alpha_h);
        if (edge_alpha_width == 0U) {
            cpst.edge_y_00.clear();
            cpst.edge_cr_00.clear();
            cpst.edge_cb_00.clear();
            cpst.edge_y_01.clear();
            cpst.edge_cr_01.clear();
            cpst.edge_cb_01.clear();
            cpst.edge_alpha_00.clear();
            cpst.edge_alpha_01.clear();
        } else {
            const std::array<
                std::pair<const char*, std::vector<float>*>, 6U>
                edge_factors{{
                    {"edge_y_00", &cpst.edge_y_00},
                    {"edge_cr_00", &cpst.edge_cr_00},
                    {"edge_cb_00", &cpst.edge_cb_00},
                    {"edge_y_01", &cpst.edge_y_01},
                    {"edge_cr_01", &cpst.edge_cr_01},
                    {"edge_cb_01", &cpst.edge_cb_01},
                }};
            for (const auto& factor : edge_factors) {
                copied = copy_buffer(factor.first,
                                     *factor.second,
                                     options_.seam_width,
                                     options_.seam_width,
                                     options_.seam_width);
                if (!copied) return copied;
            }
            copied = copy_buffer("edge_alpha_00",
                                 cpst.edge_alpha_00,
                                 edge_alpha_width,
                                 edge_alpha_width,
                                 options_.cpst_source_height);
            if (!copied) return copied;
            copied = copy_buffer("edge_alpha_01",
                                 cpst.edge_alpha_01,
                                 edge_alpha_width,
                                 edge_alpha_width,
                                 options_.cpst_source_height);
            if (!copied) return copied;
        }

        cpst.valid = true;
        return cpst.validate();
    }

    Status readFlowSummaryAndValidatePrivateResources(
        std::vector<float>& flow_rgba_scratch,
        float& flow_min,
        float& flow_max) {
        if (flow_rgba_scratch.size() != flow_width_ * flow_height_ * 4U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep Metal 私有 flow scratch 尺寸不一致");
        }

        const auto* stitcher_bytes =
            static_cast<const std::uint8_t*>(stitcher_);
        void* pis_flow_ai_sep = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherPisFlowAiSepOffset);
        if (pis_flow_ai_sep == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal 没有已构造的私有 Sep 对象");
        }
        const auto* pis_bytes =
            static_cast<const std::uint8_t*>(pis_flow_ai_sep);
        if (pis_bytes[kPisFlowAiSepFilterBgraOffset] != 0U) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal filterBgra 已开启，超出 10.1.0 契约");
        }

        void* alignment_cv_texture = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiSepAlignmentCvTextureOffset);
        void* threshold_buffer = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiSepThresholdBufferOffset);
        void* blend_seam_buffer = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiSepBlendSeamBufferOffset);
        void* image_l_boundary_buffer = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherImageLBoundaryOffset);
        void* image_r_boundary_buffer = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherImageRBoundaryOffset);
        if (alignment_cv_texture == nullptr || threshold_buffer == nullptr ||
            blend_seam_buffer == nullptr ||
            image_l_boundary_buffer == nullptr ||
            image_r_boundary_buffer == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal 私有 flow/threshold/boundary/seam 资源为空");
        }

        void* alignment_texture =
            cv_metal_texture_get_texture_(alignment_cv_texture);
        if (alignment_texture == nullptr ||
            runtime_.send<void*>(alignment_texture, "device") != device_ ||
            runtime_.send<std::uint64_t>(alignment_texture, "pixelFormat") !=
                kPixelFormatRgba32Float ||
            runtime_.send<std::size_t>(alignment_texture, "width") !=
                flow_width_ ||
            runtime_.send<std::size_t>(alignment_texture, "height") !=
                flow_height_) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal 私有最终 flow 不是预期 RGBA32Float 几何");
        }

        const std::size_t column_bytes =
            options_.seam_width * sizeof(std::int32_t);
        const auto exact_buffer = [&](void* buffer) {
            return runtime_.send<std::size_t>(buffer, "length") ==
                       column_bytes &&
                runtime_.send<void*>(buffer, "contents") != nullptr;
        };
        if (!exact_buffer(threshold_buffer) ||
            !exact_buffer(blend_seam_buffer) ||
            !exact_buffer(image_l_boundary_buffer) ||
            !exact_buffer(image_r_boundary_buffer)) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal 私有逐列缓冲不是 seam_width×4 字节");
        }

        runtime_.send<void>(
            alignment_texture,
            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
            flow_rgba_scratch.data(),
            flow_width_ * 4U * sizeof(float),
            region2d(flow_width_, flow_height_),
            static_cast<std::size_t>(0));
        flow_min = std::numeric_limits<float>::infinity();
        flow_max = -std::numeric_limits<float>::infinity();
        for (std::size_t y = 0U; y < flow_height_; ++y) {
            for (std::size_t x = 0U; x < flow_width_; ++x) {
                const std::size_t source =
                    (y * flow_width_ + x) * 4U;
                const float flow_x = flow_rgba_scratch[source];
                const float flow_y = flow_rgba_scratch[source + 1U];
                if (!std::isfinite(flow_x) || !std::isfinite(flow_y)) {
                    return Status::error(
                        ErrorCode::unsupported,
                        "PISFlowAi_Sep Metal 私有最终 flow 包含非有限值");
                }
                flow_min = std::min(flow_min, std::min(flow_x, flow_y));
                flow_max = std::max(flow_max, std::max(flow_x, flow_y));
            }
        }
        if (!std::isfinite(flow_min) || !std::isfinite(flow_max)) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal 私有最终 flow 为空");
        }

        const auto* thresholds = static_cast<const float*>(
            runtime_.send<void*>(threshold_buffer, "contents"));
        const auto* image_l = static_cast<const std::int32_t*>(
            runtime_.send<void*>(image_l_boundary_buffer, "contents"));
        const auto* image_r = static_cast<const std::int32_t*>(
            runtime_.send<void*>(image_r_boundary_buffer, "contents"));
        const auto* seam = static_cast<const std::int32_t*>(
            runtime_.send<void*>(blend_seam_buffer, "contents"));
        const std::int32_t last_row =
            static_cast<std::int32_t>(core_seam_height_ - 1U);
        const std::int32_t end_row =
            static_cast<std::int32_t>(core_seam_height_);
        for (std::size_t x = 0U; x < options_.seam_width; ++x) {
            if (!std::isfinite(thresholds[x]) || thresholds[x] < 0.0F ||
                image_l[x] < 0 || image_l[x] > last_row ||
                image_r[x] < 0 || image_r[x] > end_row || seam[x] < 0 ||
                seam[x] > last_row) {
                return Status::error(
                    ErrorCode::unsupported,
                    "PISFlowAi_Sep Metal 私有 threshold/boundary/seam 数值越界");
            }
        }
        return Status::success();
    }

    void* makeTexture(std::uint64_t pixel_format,
                      std::size_t width,
                      std::size_t height,
                      const void* bytes,
                      std::size_t row_stride,
                      std::uint64_t usage,
                      const char* label) {
        void* descriptor_class = runtime_.objectClass("MTLTextureDescriptor");
        if (descriptor_class == nullptr) return nullptr;
        using Bool = signed char;
        void* descriptor = runtime_.send<void*>(
            descriptor_class,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            pixel_format,
            width,
            height,
            static_cast<Bool>(0));
        if (descriptor == nullptr) return nullptr;
        runtime_.send<void>(descriptor, "setUsage:", usage);
        runtime_.send<void>(descriptor, "setStorageMode:", kStorageModeShared);
        void* texture = runtime_.send<void*>(
            device_, "newTextureWithDescriptor:", descriptor);
        if (texture == nullptr) return nullptr;
        if (label != nullptr) {
            void* string_class = runtime_.objectClass("NSString");
            void* label_string = runtime_.send<void*>(
                string_class, "stringWithUTF8String:", label);
            runtime_.send<void>(texture, "setLabel:", label_string);
        }
        if (bytes != nullptr) {
            runtime_.send<void>(
                texture,
                "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                region2d(width, height),
                static_cast<std::size_t>(0),
                bytes,
                row_stride);
        }
        return texture;
    }

    void* makeImageTexture(ConstImageView view,
                           std::uint64_t usage,
                           const char* label) {
        const std::uint64_t format =
            view.format == PixelFormat::bgra8 ? kPixelFormatBgra8Unorm
                                              : kPixelFormatRgba8Unorm;
        return makeTexture(format,
                           view.width,
                           view.height,
                           view.data,
                           view.row_stride,
                           usage,
                           label);
    }

    Status waitForQueue() {
        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        if (command_buffer == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "无法创建 PISFlowAi_Sep Metal 完成栅栏 command buffer");
        }
        runtime_.send<void>(command_buffer, "commit");
        runtime_.send<void>(command_buffer, "waitUntilCompleted");
        const std::uint64_t status =
            runtime_.send<std::uint64_t>(command_buffer, "status");
        // MTLCommandBufferStatusError == 5。
        if (status == 5U) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAi_Sep Metal command buffer 执行失败");
        }
        return Status::success();
    }

    Result<DjiPisFlowAiSepResult> executionError(const char* message) {
        state_ = DjiPisFlowAiSepState::execution_failed;
        return Status::error(ErrorCode::unsupported, message);
    }

    void releaseObject(void* object) noexcept {
        if (object != nullptr) runtime_.send<void>(object, "release");
    }

    void releaseObjects(void* first,
                        void* second,
                        void* third,
                        void* fourth,
                        void* fifth) noexcept {
        releaseObject(fifth);
        releaseObject(fourth);
        releaseObject(third);
        releaseObject(second);
        releaseObject(first);
    }
#endif

    void resetUnlocked() noexcept {
        configuration_generation_.advance();
#if defined(__APPLE__) && defined(__aarch64__)
        if (borrowed_fence_ != nullptr) {
            runtime_.send<void>(borrowed_fence_, "release");
            borrowed_fence_ = nullptr;
        }
        if (borrowed_flow_texture_ != nullptr) {
            runtime_.send<void>(borrowed_flow_texture_, "release");
            borrowed_flow_texture_ = nullptr;
        }
        if (stitcher_ != nullptr) {
            runtime_.send<void>(stitcher_, "release");
            stitcher_ = nullptr;
        }
        if (command_queue_ != nullptr) {
            runtime_.send<void>(command_queue_, "release");
            command_queue_ = nullptr;
        }
        if (device_ != nullptr) {
            runtime_.send<void>(device_, "release");
            device_ = nullptr;
        }
        closeHandle(metal_handle_);
        closeHandle(dual_handle_);
        closeHandle(ml_fis_handle_);
        closeHandle(openmcv_handle_);
        closeHandle(mnn_handle_);
        closeHandle(dinfer_handle_);
        cv_metal_texture_get_texture_ = nullptr;
        if (owns_runtime_slot_) {
            gRuntimeHostActive.store(false);
            owns_runtime_slot_ = false;
        }
#endif
        options_ = {};
        state_ = DjiPisFlowAiSepState::uninitialized;
        frame_count_ = 0U;
        stitch_status_ = 0U;
        core_seam_height_ = 0U;
        flow_width_ = 0U;
        flow_height_ = 0U;
    }

#if defined(__APPLE__) && defined(__aarch64__)
    static void closeHandle(void*& handle) noexcept {
        if (handle != nullptr) {
            dlclose(handle);
            handle = nullptr;
        }
    }

    ObjcRuntime runtime_;
    void* dinfer_handle_ = nullptr;
    void* mnn_handle_ = nullptr;
    void* openmcv_handle_ = nullptr;
    void* ml_fis_handle_ = nullptr;
    void* dual_handle_ = nullptr;
    void* metal_handle_ = nullptr;
    void* device_ = nullptr;
    void* command_queue_ = nullptr;
    void* stitcher_ = nullptr;
    void* borrowed_flow_texture_ = nullptr;
    void* borrowed_fence_ = nullptr;
    CvMetalTextureGetTexture cv_metal_texture_get_texture_ = nullptr;
    bool owns_runtime_slot_ = false;
#endif
    mutable std::mutex mutex_;
    DjiPisFlowAiSepOptions options_;
    DjiPisFlowAiSepState state_ = DjiPisFlowAiSepState::uninitialized;
    std::uint64_t frame_count_ = 0U;
    std::uint64_t stitch_status_ = 0U;
    std::size_t core_seam_height_ = 0U;
    std::size_t flow_width_ = 0U;
    std::size_t flow_height_ = 0U;
    internal::DjiConfigurationGeneration configuration_generation_;
};

DjiPisFlowAiSepHost::DjiPisFlowAiSepHost()
    : impl_(std::make_unique<Impl>()) {}

DjiPisFlowAiSepHost::~DjiPisFlowAiSepHost() = default;

DjiPisFlowAiSepHost::DjiPisFlowAiSepHost(
    DjiPisFlowAiSepHost&&) noexcept = default;

DjiPisFlowAiSepHost& DjiPisFlowAiSepHost::operator=(
    DjiPisFlowAiSepHost&&) noexcept = default;

Status DjiPisFlowAiSepHost::initialize(
    const DjiPisFlowAiSepOptions& options) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    return impl_->initialize(options);
}

Result<DjiPisFlowAiSepResult> DjiPisFlowAiSepHost::stitch(
    ConstImageView upper,
    ConstImageView lower,
    DjiPisFlowAiSepFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(upper, lower, options, false, 0U);
}

Result<DjiPisFlowAiSepResult>
DjiPisFlowAiSepHost::stitchAtConfigurationGeneration(
    ConstImageView upper,
    ConstImageView lower,
    std::uint64_t expected_generation,
    DjiPisFlowAiSepFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(
        upper, lower, options, true, expected_generation);
}

Result<DjiPisFlowAiSepMetalResult> DjiPisFlowAiSepHost::stitchMetal(
    const MetalBgra8UnormFrame& upper,
    const MetalBgra8UnormFrame& lower,
    MetalBgra8UnormFrame& output,
    DjiPisFlowAiSepMetalFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->stitchMetal(upper, lower, output, options, false, 0U);
}

Result<DjiPisFlowAiSepMetalResult>
DjiPisFlowAiSepHost::stitchMetalAtConfigurationGeneration(
    const MetalBgra8UnormFrame& upper,
    const MetalBgra8UnormFrame& lower,
    MetalBgra8UnormFrame& output,
    std::uint64_t expected_generation,
    DjiPisFlowAiSepMetalFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->stitchMetal(
        upper, lower, output, options, true, expected_generation);
}

Status DjiPisFlowAiSepHost::resetTemporalState() {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->resetTemporalState();
}

void DjiPisFlowAiSepHost::reset() noexcept {
    if (impl_) impl_->reset();
}

DjiPisFlowAiSepState DjiPisFlowAiSepHost::state() const noexcept {
    return impl_ ? impl_->state() : DjiPisFlowAiSepState::uninitialized;
}

std::uint64_t DjiPisFlowAiSepHost::frameCount() const noexcept {
    return impl_ ? impl_->frameCount() : 0U;
}

std::uint64_t DjiPisFlowAiSepHost::stitchStatus() const noexcept {
    return impl_ ? impl_->stitchStatus() : 0U;
}

std::size_t DjiPisFlowAiSepHost::seamWidth() const noexcept {
    return impl_ ? impl_->seamWidth() : 0U;
}

std::size_t DjiPisFlowAiSepHost::seamHeightWide() const noexcept {
    return impl_ ? impl_->seamHeightWide() : 0U;
}

std::size_t DjiPisFlowAiSepHost::coreSeamHeight() const noexcept {
    return impl_ ? impl_->coreSeamHeight() : 0U;
}

std::size_t DjiPisFlowAiSepHost::flowWidth() const noexcept {
    return impl_ ? impl_->flowWidth() : 0U;
}

std::size_t DjiPisFlowAiSepHost::flowHeight() const noexcept {
    return impl_ ? impl_->flowHeight() : 0U;
}

PixelFormat DjiPisFlowAiSepHost::pixelFormat() const noexcept {
    return impl_ ? impl_->pixelFormat() : PixelFormat::bgra8;
}

std::string DjiPisFlowAiSepHost::productVersion() const {
    return impl_ ? impl_->productVersion() : std::string{};
}

float DjiPisFlowAiSepHost::cropRatioTop() const noexcept {
    return impl_ ? impl_->cropRatioTop() : 1.0F;
}

float DjiPisFlowAiSepHost::cropRatioBottom() const noexcept {
    return impl_ ? impl_->cropRatioBottom() : 1.0F;
}

bool DjiPisFlowAiSepHost::formalUseDInfer() const noexcept {
    return impl_ && impl_->formalUseDInfer();
}

bool DjiPisFlowAiSepHost::sunGlareLowLevel() const noexcept {
    return impl_ && impl_->sunGlareLowLevel();
}

bool DjiPisFlowAiSepHost::lowLevelColorAdjust() const noexcept {
    return impl_ && impl_->lowLevelColorAdjust();
}

bool DjiPisFlowAiSepHost::lowLevelColorBlend() const noexcept {
    return impl_ && impl_->lowLevelColorBlend();
}

std::uint64_t DjiPisFlowAiSepHost::configurationGeneration() const noexcept {
    return impl_ ? impl_->configurationGeneration() : 0U;
}

}  // panostitchkit 命名空间
