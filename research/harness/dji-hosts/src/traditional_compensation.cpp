#include "panostitchkit/harness/traditional_compensation.hpp"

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
#include <sstream>
#include <utility>

#if defined(__APPLE__) && defined(__aarch64__)
#include <dlfcn.h>

#include <filesystem>
#endif

namespace panostitchkit {
namespace {

bool usesNnColor(const DjiTraditionalCompensationOptions& options) noexcept {
    return options.low_level_color_adjust &&
           options.product_version == "10.2.0";
}

bool needsModelRoot(const DjiTraditionalCompensationOptions& options) noexcept {
    return options.backend == DjiTraditionalCompensationBackend::ai_flow ||
           usesNnColor(options);
}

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
constexpr char kPisFlowAiModelSha256[] =
    "19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe";
constexpr char kNnColorModelSha256[] =
    "6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e";

constexpr std::uint64_t kPixelFormatRgba8Unorm = 70U;
constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kTextureUsageReadWriteRender = 7U;
constexpr std::uint64_t kStorageModeShared = 0U;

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
                             "无法读取 traditional 补偿指纹文件: " +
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
                             "读取 traditional 补偿指纹文件失败: " +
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
        return Status::error(
            ErrorCode::invalid_argument,
            "traditional 补偿资源路径必须是绝对路径: " + path.string());
    }
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "traditional 补偿必需文件不存在或不是普通文件: " +
                path.string());
    }
    auto actual = sha256File(path);
    if (!actual) return actual.status();
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "traditional 补偿文件指纹不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

#endif

// seam 几何完全由产品的 float/fcvtas 序列定义，不触碰 Metal 或 dlopen，
// 因此在所有平台上都要参与计算并给出同一诊断。
struct TraditionalSeamGeometry {
    std::size_t core_height = 0U;
    std::size_t output_height = 0U;
};

Result<TraditionalSeamGeometry> calculateTraditionalSeamGeometry(
    const DjiTraditionalCompensationOptions& options) {
    if (options.backend ==
        DjiTraditionalCompensationBackend::dynamic_flow) {
        return TraditionalSeamGeometry{
            options.seam_height,
            options.seam_height,
        };
    }
    const float denominator =
        options.crop_ratio_top + options.crop_ratio_bottom;
    const float factor =
        2.0F * std::min(options.crop_ratio_top,
                        options.crop_ratio_bottom) /
        denominator;
    // 产品先做 float 减法/fabs，再把结果提升为 double 与 1e-6 比较。
    // need_crop 与下面是否偶数对齐 core 是两个独立判断，不能复用一个值。
    const bool need_crop =
        static_cast<double>(std::fabs(options.crop_ratio_top -
                                      options.crop_ratio_bottom)) >
        1.0e-6;
    const float scaled =
        factor * static_cast<float>(options.seam_height);
    if (!std::isfinite(denominator) || denominator <= 0.0F ||
        !std::isfinite(factor) || !std::isfinite(scaled) || scaled < 0.5F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "traditional 普通 AI crop ratio 导致 core seam 高度无效");
    }
    std::size_t core_height =
        static_cast<std::size_t>(std::round(scaled));
    // StitcherSharedContext：fcvtas 后，非 1.0 比例把结果向下对齐为偶数。
    if (static_cast<double>(std::fabs(factor - 1.0F)) > 1.0e-6) {
        core_height &= ~std::size_t{1U};
    }
    if (core_height == 0U || core_height > options.seam_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "traditional 普通 AI core seam 高度为零或大于 Hwide");
    }
    if (!need_crop) {
        // aiStitchSeams 只在 need_crop=true 时建立 cap/core 临时纹理；否则
        // 直接按 Hwide 返回。极端 float 输入若让独立 factor 计算得到不同 core，
        // 继续调用会令 selector 的尺寸分支互相矛盾，因此版本锁定 Host 拒绝。
        if (core_height != options.seam_height) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional 普通 AI crop 差值未触发裁剪，但 core 不等于 "
                "Hwide");
        }
        return TraditionalSeamGeometry{
            core_height,
            options.seam_height,
        };
    }
    const std::size_t cap_height = options.seam_height - core_height;
    if (options.seam_height >
        std::numeric_limits<std::size_t>::max() - cap_height) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "traditional 普通 AI cap 拼接后的输出高度溢出");
    }
    const std::size_t output_height =
        options.seam_height + cap_height;
    const std::size_t int_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (output_height > int_max) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "traditional 普通 AI cap 拼接后的输出高度超出 int32 范围");
    }
    return TraditionalSeamGeometry{core_height, output_height};
}

// backend/product/seam/crop 的合法性判定同样只依赖 DJI setup 结构体与已审计
// 的 Metal 纹理上限常量，不需要真正加载 framework；提取出来让所有平台共享。
Status validateTraditionalCompensationContract(
    const DjiTraditionalCompensationOptions& options) {
    if (options.backend != DjiTraditionalCompensationBackend::dynamic_flow &&
        options.backend != DjiTraditionalCompensationBackend::ai_flow) {
        return Status::error(ErrorCode::invalid_argument,
                             "traditional 补偿 backend 枚举无效");
    }
    const bool known_dynamic =
        options.product_version == "00.1.0" ||
        options.product_version == "10.1.0" ||
        options.product_version == "10.2.0" ||
        options.product_version == "53.0.0";
    const bool known_ai =
        options.product_version == "00.1.0" ||
        options.product_version == "10.1.0" ||
        options.product_version == "10.2.0";
    if ((options.backend == DjiTraditionalCompensationBackend::dynamic_flow &&
         !known_dynamic) ||
        (options.backend == DjiTraditionalCompensationBackend::ai_flow &&
         !known_ai)) {
        return Status::error(
            ErrorCode::unsupported,
            "该 product/backend 不属于已确认的 DJI 1.1.45 traditional 路由");
    }
    const std::size_t int_max =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (options.seam_width == 0U || options.seam_height == 0U ||
        options.seam_width > int_max || options.seam_height > int_max) {
        return Status::error(
            ErrorCode::invalid_argument,
            "traditional 补偿 seam 尺寸必须是非零 int32 范围");
    }
    if (options.seam_width >
        std::numeric_limits<std::size_t>::max() / 4U) {
        return Status::error(ErrorCode::out_of_bounds,
                             "traditional 补偿紧密行宽计算溢出");
    }
    if (options.pixel_format != PixelFormat::rgba8 &&
        options.pixel_format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::unsupported,
            "traditional 补偿只支持物理 RGBA8/BGRA8 seam");
    }
    if (!std::isfinite(options.crop_ratio_top) ||
        !std::isfinite(options.crop_ratio_bottom) ||
        options.crop_ratio_top < 1.0F || options.crop_ratio_bottom < 1.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "traditional 补偿 crop ratio 必须是大于等于 1 的有限 float");
    }
    if (options.backend == DjiTraditionalCompensationBackend::dynamic_flow &&
        (options.crop_ratio_top != 1.0F ||
         options.crop_ratio_bottom != 1.0F)) {
        return Status::error(
            ErrorCode::unsupported,
            "已确认的 traditional dynamic setup 固定使用 1.0/1.0 crop ratio");
    }
    auto geometry = calculateTraditionalSeamGeometry(options);
    if (!geometry) return geometry.status();

    // 目标 Metal 家族的 2D 纹理上限为 16384。产品在更小的派生 flow 上还会
    // 直接 assert/越界，不能把“能装进 int32”误当成可安全执行。
    constexpr std::size_t kMetalTextureLimit = 16384U;
    if (options.seam_width > kMetalTextureLimit ||
        options.seam_height > kMetalTextureLimit ||
        geometry.value().output_height > kMetalTextureLimit) {
        return Status::error(
            ErrorCode::unsupported,
            "traditional seam 或输出超过已审计 Metal 2D 纹理上限 16384");
    }
    if (options.backend ==
        DjiTraditionalCompensationBackend::dynamic_flow) {
        // DEVICE_TYPE 2 的故障边界实测为 noborder flow width 190 崩溃、191
        // 可运行；对其他 device 也采用更保守的同一下限，未知更小几何拒绝。
        if (options.seam_height < 2U) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional dynamic 的 Hwide 小于已验证安全下限 2");
        }
        const std::size_t flow_width =
            options.seam_width * 30U / options.seam_height;
        if (flow_width < 191U || flow_width > kMetalTextureLimit) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional dynamic 派生 flow 宽度不在已验证的 191..16384 "
                "安全范围");
        }
    } else {
        const std::size_t core_height = geometry.value().core_height;
        const std::size_t flow_width =
            options.seam_width * 48U / core_height;
        if (core_height < 6U || options.seam_width < 20U ||
            flow_width < 160U || flow_width > kMetalTextureLimit) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional ordinary AI 的 core/width/派生 flow 超出已验证"
                "安全范围");
        }
    }
    if (usesNnColor(options) &&
        (options.seam_width < 960U || geometry.value().core_height < 96U)) {
        return Status::error(
            ErrorCode::unsupported,
            "traditional NNColor 仅接受不小于已验证 960x96 core 的输入；"
            "更小尺寸会出现模型输出缺失但状态位假成功");
    }
    return Status::success();
}

#if defined(__APPLE__) && defined(__aarch64__)

Status verifyFrameworkOwnedResources(
    const DjiTraditionalCompensationPaths& paths,
    bool need_model_root) {
    std::error_code error;
    const fs::path binary = fs::canonical(paths.dual_stitcher_library, error);
    if (error) {
        return Status::error(ErrorCode::io_error,
                             "无法解析 DualStitcher 实际路径: " +
                                 error.message());
    }
    const fs::path embedded_metallib = fs::canonical(
        binary.parent_path() / "Resources/default.metallib", error);
    if (error) {
        return Status::error(
            ErrorCode::unsupported,
            "DualStitcher framework 缺少实际使用的 default.metallib: " +
                error.message());
    }
    const fs::path supplied_metallib =
        fs::canonical(paths.default_metallib, error);
    if (error || embedded_metallib != supplied_metallib) {
        return Status::error(
            ErrorCode::unsupported,
            "default.metallib 不是当前 DualStitcher framework 的实际资源");
    }
    if (!need_model_root) return Status::success();

    if (paths.model_root.empty() || !fs::path(paths.model_root).is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "普通 AI/NNColor 的 model_root 必须是绝对路径");
    }
    const fs::path supplied_model_root = fs::canonical(paths.model_root, error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析普通 AI/NNColor model_root: " + error.message());
    }
    if (!fs::is_directory(supplied_model_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "普通 AI/NNColor model_root 不存在或不是目录");
    }
    return Status::success();
}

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
    std::int32_t seam_height_wide;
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
static_assert(offsetof(StitcherSetupInfo, seam_height_wide) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, field_50) == 0x50U);
static_assert(offsetof(StitcherSetupInfo, field_54) == 0x54U);
static_assert(offsetof(StitcherSetupInfo, field_58) == 0x58U);
static_assert(offsetof(StitcherSetupInfo, field_5c) == 0x5cU);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70U);
static_assert(offsetof(StitcherSetupInfo, low_level_color_adjust) == 0x7bU);

class ObjcRuntime {
public:
    using GetClass = void* (*)(const char*);
    using RegisterSelector = void* (*)(const char*);
    using MessageSend = void (*)();
    using MetalCreateDevice = void* (*)();

    Status resolve(void* metal_handle) {
        get_class_ = reinterpret_cast<GetClass>(
            dlsym(RTLD_DEFAULT, "objc_getClass"));
        register_selector_ = reinterpret_cast<RegisterSelector>(
            dlsym(RTLD_DEFAULT, "sel_registerName"));
        message_send_ = reinterpret_cast<MessageSend>(
            dlsym(RTLD_DEFAULT, "objc_msgSend"));
        create_device_ = reinterpret_cast<MetalCreateDevice>(
            dlsym(metal_handle, "MTLCreateSystemDefaultDevice"));
        if (get_class_ == nullptr || register_selector_ == nullptr ||
            message_send_ == nullptr || create_device_ == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "当前进程无法解析 Objective-C/Metal runtime ABI");
        }
        return Status::success();
    }

    void* objectClass(const char* name) const noexcept {
        return get_class_ != nullptr ? get_class_(name) : nullptr;
    }

    void* selector(const char* name) const noexcept {
        return register_selector_ != nullptr
            ? register_selector_(name)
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
    RegisterSelector register_selector_ = nullptr;
    MessageSend message_send_ = nullptr;
    MetalCreateDevice create_device_ = nullptr;
};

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

std::atomic<bool> gTraditionalHostActive{false};

Status dlopenError(const char* label) {
    const char* detail = dlerror();
    return Status::error(
        ErrorCode::unsupported,
        std::string("无法加载 traditional 补偿 ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

#endif

}  // 匿名命名空间

Result<DjiTraditionalCompensationOptions> resolveTraditionalOptions(
    const DjiTraditionalCompensationOptions& requested) {
    DjiTraditionalCompensationOptions resolved = requested;
    if (!needsModelRoot(requested)) {
        return resolved;
    }
    auto model_root =
        resolveDjiStudio1145AiModelRoot(requested.paths.model_root);
    if (!model_root) {
        return model_root.status();
    }
    resolved.paths.model_root = std::move(model_root).value();
    return resolved;
}

Status validateDjiTraditionalCompensation1145Resources(
    const DjiTraditionalCompensationOptions& options) {
    // 参数与几何契约在所有平台上先行判定，让非 macOS arm64 的调用方也能拿到
    // 与产品一致的诊断，而不是被平台闸门统一改写成 unsupported。
    Status contract = validateTraditionalCompensationContract(options);
    if (!contract) {
        return contract;
    }
#if defined(__APPLE__) && defined(__aarch64__)
    auto resolved = resolveTraditionalOptions(options);
    if (!resolved) return resolved.status();
    const DjiTraditionalCompensationOptions& effective = resolved.value();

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
    const bool need_model_root = needsModelRoot(effective);
    Status owner =
        verifyFrameworkOwnedResources(effective.paths, need_model_root);
    if (!owner) return owner;
    if (effective.backend == DjiTraditionalCompensationBackend::ai_flow) {
        Status model = verifyFile(
            fs::path(effective.paths.model_root) / "abc023446689def0.bin",
            kPisFlowAiModelSha256);
        if (!model) return model;
    }
    if (usesNnColor(effective)) {
        Status model = verifyFile(
            fs::path(effective.paths.model_root) / "abc223406689def0.bin",
            kNnColorModelSha256);
        if (!model) return model;
    }
    return Status::success();
#else
    (void)options;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 traditional 补偿 Host 只支持 macOS arm64");
#endif
}

class DjiTraditionalCompensationHost::Impl {
public:
    ~Impl() { reset(); }

    Status initialize(const DjiTraditionalCompensationOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        Status validation =
            validateDjiTraditionalCompensation1145Resources(requested);
        if (!validation) {
            state_ = DjiTraditionalCompensationState::initialization_failed;
            return validation;
        }
        auto resolved_options = resolveTraditionalOptions(requested);
        if (!resolved_options) {
            state_ = DjiTraditionalCompensationState::initialization_failed;
            return resolved_options.status();
        }
        bool expected = false;
        if (!gTraditionalHostActive.compare_exchange_strong(expected, true)) {
            state_ = DjiTraditionalCompensationState::initialization_failed;
            return Status::error(
                ErrorCode::unsupported,
                "同一进程只允许一个已初始化的 traditional 补偿 Host");
        }
        owns_runtime_slot_ = true;
        options_ = std::move(resolved_options).value();
        auto geometry = calculateTraditionalSeamGeometry(options_);
        if (!geometry) return failInitialize(geometry.status());
        core_seam_height_ = geometry.value().core_height;
        output_seam_height_ = geometry.value().output_height;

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

        AutoreleasePool pool(runtime_);
        device_ = runtime_.createDevice();
        if (device_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "当前进程无法取得 Metal device；沙箱可能禁止 GPU 访问"));
        }
        // MTLCreateSystemDefaultDevice 带 NS_RETURNS_RETAINED；这里直接接管其
        // +1 所有权，reset 时 release 一次。额外 retain 会让每次重建泄漏设备。
        command_queue_ = runtime_.send<void*>(device_, "newCommandQueue");
        if (command_queue_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "无法为 traditional 补偿创建 Metal command queue"));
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
        void* model_root = nullptr;
        if (needsModelRoot(options_)) {
            model_root = runtime_.send<void*>(
                string_class,
                "stringWithUTF8String:",
                options_.paths.model_root.c_str());
        }
        if (product == nullptr ||
            (needsModelRoot(options_) && model_root == nullptr)) {
            return failInitialize(Status::error(
                ErrorCode::invalid_argument,
                "traditional 补偿路径或产品字符串无法转换为 NSString"));
        }

        StitcherSetupInfo setup{};
        setup.device = device_;
        setup.command_queue = command_queue_;
        setup.pixel_format = metalPixelFormat();
        setup.stitch_method = static_cast<std::int64_t>(options_.backend);
        setup.resource_directory = model_root;
        setup.seam_height_wide =
            static_cast<std::int32_t>(options_.seam_height);
        setup.seam_width = static_cast<std::int32_t>(options_.seam_width);
        // DJIStudio -[DualStitcher initWithPanoContext:] 先清零整块 setup；
        // 正式 nonparallel dynamic(method 0) 与普通 AI(method 1) 分支都不写
        // +0x50/+0x54/+0x58/+0x5c。值初始化在这里把四项严格固定为零，避免
        // 对外暴露正式应用不存在的自由度。
        setup.crop_ratio_top = options_.crop_ratio_top;
        setup.crop_ratio_bottom = options_.crop_ratio_bottom;
        setup.product = product;
        setup.sun_glare_low_level = options_.sun_glare_low_level;
        setup.use_dinfer = false;
        setup.low_level_color_adjust = options_.low_level_color_adjust;

        void* allocated = runtime_.send<void*>(stitcher_class, "alloc");
        stitcher_ = runtime_.send<void*>(
            allocated, "initWithStitcherInfo:", &setup);
        if (stitcher_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DJI Stitcher initWithStitcherInfo: 返回 nil"));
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

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        if (options_.backend ==
            DjiTraditionalCompensationBackend::dynamic_flow) {
            // method=0 成功位是 bit 0。bit 0x1000 还覆盖同步 selector 不使用的
            // 可选资源；产品 oracle 中它可与成功位同时出现，不能据此拒绝。
            if ((stitch_status_ & UINT64_C(1)) == 0U) {
                return failInitialize(statusError(
                    "DJI PISFlowAB 初始化失败", stitch_status_));
            }
        } else if ((stitch_status_ & UINT64_C(0x10)) == 0U ||
                   (stitch_status_ & UINT64_C(0x20)) != 0U) {
            return failInitialize(statusError(
                "DJI 普通 PISFlowAi 初始化失败", stitch_status_));
        }
        state_ = DjiTraditionalCompensationState::ready;
        return Status::success();
#else
        (void)requested;
        state_ = DjiTraditionalCompensationState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 traditional 补偿 Host 只支持 macOS arm64");
#endif
    }

    Result<DjiTraditionalCompensationResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        DjiTraditionalCompensationFrameOptions frame,
        bool require_configuration_generation,
        std::uint64_t expected_configuration_generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (require_configuration_generation &&
            !configuration_generation_.matches(
                expected_configuration_generation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "traditional 补偿 Host 的初始化配置已在分发期间改变");
        }
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiTraditionalCompensationState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "traditional 补偿 Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "traditional 补偿 Host 尚未成功初始化");
        }
        Status upper_status = validateSeam(upper, "upper");
        if (!upper_status) return upper_status;
        Status lower_status = validateSeam(lower, "lower");
        if (!lower_status) return lower_status;
        if (options_.backend ==
                DjiTraditionalCompensationBackend::dynamic_flow &&
            !frame.update_dynamic_boundaries) {
            return Status::error(
                ErrorCode::unsupported,
                "DJIStudio traditional setup 的 mask 路径为 nil；没有可复用的"
                "静态边界，update_dynamic_boundaries 必须为 true");
        }
        if (frame.sun_glare_gamma != nullptr) {
            Status gamma_status = frame.sun_glare_gamma->validate();
            if (!gamma_status) return gamma_status;
            if (frame.sun_glare_gamma->format != options_.pixel_format) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "traditional SunGlare gamma 必须与 seam 使用相同像素格式");
            }
        }
        if (options_.backend ==
                DjiTraditionalCompensationBackend::dynamic_flow &&
            frame.enable_sun_glare && frame.sun_glare_gamma != nullptr) {
            Status geometry = validateSunGlareGeometry(
                *frame.sun_glare_gamma);
            if (!geometry) return geometry;
        }

        // 所有可能失败的 CPU 分配都放在产品 selector 之前；否则 selector 已
        // 推进 EMA/Compensator 状态而 frame_count 未增加，重试同一帧会错位。
        auto output_allocated = Image::allocate(
            options_.seam_width, output_seam_height_, options_.pixel_format);
        if (!output_allocated) return output_allocated.status();
        Image blended = std::move(output_allocated).value();
        std::optional<Image> gamma_output;
        if (frame.sun_glare_gamma != nullptr) {
            auto gamma_allocated = Image::allocate(
                frame.sun_glare_gamma->width,
                frame.sun_glare_gamma->height,
                options_.pixel_format);
            if (!gamma_allocated) return gamma_allocated.status();
            gamma_output = std::move(gamma_allocated).value();
        }

        AutoreleasePool pool(runtime_);
        void* upper_texture = makeTexture(upper, "traditional-upper");
        if (upper_texture == nullptr) {
            return executionError(
                "无法创建 traditional 补偿 upper Metal 纹理");
        }
        void* lower_texture = makeTexture(lower, "traditional-lower");
        if (lower_texture == nullptr) {
            releaseTextures(upper_texture, nullptr, nullptr);
            return executionError(
                "无法创建 traditional 补偿 lower Metal 纹理");
        }
        void* gamma_texture = nullptr;
        if (frame.sun_glare_gamma != nullptr) {
            gamma_texture = makeTexture(
                *frame.sun_glare_gamma, "traditional-gamma");
            if (gamma_texture == nullptr) {
                releaseTextures(upper_texture, lower_texture, nullptr);
                return executionError(
                    "无法创建 traditional 补偿 gamma Metal 纹理");
            }
        }

        using Bool = signed char;
        void* output = nullptr;
        if (options_.backend ==
            DjiTraditionalCompensationBackend::dynamic_flow) {
            output = runtime_.send<void*>(
                stitcher_,
                "FlowStitchSeams:seam1:isDynamic:isCompensate:useLSC:"
                "deviceType:enableSunGlare:sgGammaTex:",
                upper_texture,
                lower_texture,
                static_cast<Bool>(frame.update_dynamic_boundaries ? 1 : 0),
                static_cast<Bool>(frame.compensate ? 1 : 0),
                static_cast<Bool>(frame.use_lsc ? 1 : 0),
                deviceType(),
                static_cast<Bool>(frame.enable_sun_glare ? 1 : 0),
                gamma_texture);
        } else {
            output = runtime_.send<void*>(
                stitcher_,
                "aiStitchSeams:seam1:isCompensate:useLSC:enableSunGlare:"
                "sgGammaTex:",
                upper_texture,
                lower_texture,
                static_cast<Bool>(frame.compensate ? 1 : 0),
                static_cast<Bool>(frame.use_lsc ? 1 : 0),
                static_cast<Bool>(frame.enable_sun_glare ? 1 : 0),
                gamma_texture);
        }
        if (output == nullptr) {
            releaseTextures(upper_texture, lower_texture, gamma_texture);
            return executionError("DJI traditional 完整 selector 返回 nil");
        }
        Status queue_status = waitForQueue();
        if (!queue_status) {
            releaseTextures(upper_texture, lower_texture, gamma_texture);
            state_ = DjiTraditionalCompensationState::execution_failed;
            return queue_status;
        }

        const std::uint64_t output_format =
            runtime_.send<std::uint64_t>(output, "pixelFormat");
        const std::size_t output_width =
            runtime_.send<std::size_t>(output, "width");
        const std::size_t output_height =
            runtime_.send<std::size_t>(output, "height");
        if (output_format != metalPixelFormat() ||
            output_width != options_.seam_width ||
            output_height != output_seam_height_) {
            releaseTextures(upper_texture, lower_texture, gamma_texture);
            return executionError(
                "DJI traditional selector 返回的尺寸或像素格式不符合 seam 契约");
        }
        runtime_.send<void>(output,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            blended.pixels.data(),
                            blended.row_stride,
                            region2d(output_width, output_height),
                            static_cast<std::size_t>(0));

        if (gamma_texture != nullptr && frame.sun_glare_gamma != nullptr) {
            Image& copied = *gamma_output;
            runtime_.send<void>(
                gamma_texture,
                "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                copied.pixels.data(),
                copied.row_stride,
                region2d(copied.width, copied.height),
                static_cast<std::size_t>(0));
        }
        releaseTextures(upper_texture, lower_texture, gamma_texture);

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        if (options_.backend == DjiTraditionalCompensationBackend::ai_flow &&
            ((stitch_status_ & UINT64_C(0x40)) == 0U ||
             (stitch_status_ & UINT64_C(0x80)) != 0U)) {
            state_ = DjiTraditionalCompensationState::execution_failed;
            return statusError(
                "DJI 普通 PISFlowAi 执行失败", stitch_status_);
        }
        const bool used_nn_color =
            frame.compensate && usesNnColor(options_);
        ++frame_count_;
        return DjiTraditionalCompensationResult{
            std::move(blended),
            std::move(gamma_output),
            stitch_status_,
            core_seam_height_,
            output_seam_height_,
            used_nn_color,
            frame.compensate && !used_nn_color,
        };
#else
        (void)upper;
        (void)lower;
        (void)frame;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 traditional 补偿 Host 只支持 macOS arm64");
#endif
    }

    Status resetTemporalState() {
        std::lock_guard<std::mutex> lock(mutex_);
#if defined(__APPLE__) && defined(__aarch64__)
        if (state_ != DjiTraditionalCompensationState::ready ||
            stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "traditional 补偿 Host 尚未成功初始化");
        }
        if (options_.backend ==
            DjiTraditionalCompensationBackend::ai_flow) {
            return Status::error(
                ErrorCode::unsupported,
                "DJI 1.1.45 resetTemporalState 不重置普通 PISFlowAi；请 "
                "reset 后重新 initialize");
        }
        AutoreleasePool pool(runtime_);
        runtime_.send<void>(stitcher_, "resetTemporalState");
        frame_count_ = 0;
        return Status::success();
#else
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 traditional 补偿 Host 只支持 macOS arm64");
#endif
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
    }

    DjiTraditionalCompensationState state() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_;
    }

    std::uint64_t configurationGeneration() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return configuration_generation_.value();
    }

    std::uint64_t frameCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return frame_count_;
    }

    std::uint64_t stitchStatus() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return stitch_status_;
    }

    DjiTraditionalCompensationBackend backend() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.backend;
    }

    std::size_t seamWidth() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.seam_width;
    }

    std::size_t seamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.seam_height;
    }

    std::size_t seamHeightWide() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.seam_height;
    }

    std::size_t coreSeamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return core_seam_height_;
    }

    std::size_t outputSeamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return output_seam_height_;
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

private:
#if defined(__APPLE__) && defined(__aarch64__)
    std::uint64_t metalPixelFormat() const noexcept {
        return options_.pixel_format == PixelFormat::rgba8
            ? kPixelFormatRgba8Unorm
            : kPixelFormatBgra8Unorm;
    }

    std::int32_t deviceType() const noexcept {
        if (options_.product_version == "10.2.0") return 4;
        if (options_.product_version == "53.0.0") return 3;
        return 2;
    }

    Status validateSeam(ConstImageView view, const char* label) const {
        Status status = view.validate();
        if (!status) return status;
        if (view.width != options_.seam_width ||
            view.height != options_.seam_height ||
            view.format != options_.pixel_format) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("traditional 补偿 ") + label +
                    " 的尺寸或像素格式与 Host setup 不一致");
        }
        return Status::success();
    }

    Status validateSunGlareGeometry(ConstImageView gamma) const {
        if (gamma.width == 0U || gamma.height < 4U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "traditional gamma 宽度必须非零且高度至少为 4");
        }
        const std::size_t minimum_width =
            options_.sun_glare_low_level ? 64U : 128U;
        if (gamma.width < minimum_width || gamma.width > 1538U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "traditional gamma 宽度超出 DJI SunGlare scratch 边界");
        }
        const std::size_t target_band = static_cast<std::size_t>(std::max(
            1.0,
            std::round(static_cast<double>(gamma.width) * 292.0 / 7680.0)));
        if (target_band > gamma.height / 4U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "traditional gamma 四分之一高度装不下中心 band");
        }
        return Status::success();
    }

    void* makeTexture(ConstImageView view, const char* label) {
        void* descriptor_class = runtime_.objectClass("MTLTextureDescriptor");
        if (descriptor_class == nullptr) return nullptr;
        using Bool = signed char;
        void* descriptor = runtime_.send<void*>(
            descriptor_class,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            metalPixelFormat(),
            view.width,
            view.height,
            static_cast<Bool>(0));
        if (descriptor == nullptr) return nullptr;
        runtime_.send<void>(descriptor, "setUsage:",
                            kTextureUsageReadWriteRender);
        runtime_.send<void>(descriptor, "setStorageMode:", kStorageModeShared);
        void* texture = runtime_.send<void*>(
            device_, "newTextureWithDescriptor:", descriptor);
        if (texture == nullptr) return nullptr;
        void* string_class = runtime_.objectClass("NSString");
        if (string_class != nullptr) {
            void* text = runtime_.send<void*>(
                string_class, "stringWithUTF8String:", label);
            if (text != nullptr) runtime_.send<void>(texture, "setLabel:", text);
        }
        runtime_.send<void>(texture,
                            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                            region2d(view.width, view.height),
                            static_cast<std::size_t>(0),
                            view.data,
                            view.row_stride);
        return texture;
    }

    Status waitForQueue() {
        void* fence = runtime_.send<void*>(command_queue_, "commandBuffer");
        if (fence == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "无法创建 traditional 补偿 Metal 完成栅栏");
        }
        runtime_.send<void>(fence, "commit");
        runtime_.send<void>(fence, "waitUntilCompleted");
        const std::uint64_t status =
            runtime_.send<std::uint64_t>(fence, "status");
        // MTLCommandBufferStatusError == 5。
        if (status == 5U) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional 补偿 Metal command buffer 执行失败");
        }
        return Status::success();
    }

    Result<DjiTraditionalCompensationResult> executionError(
        const char* message) {
        state_ = DjiTraditionalCompensationState::execution_failed;
        return Status::error(ErrorCode::unsupported, message);
    }

    static Status statusError(const char* prefix, std::uint64_t value) {
        std::ostringstream stream;
        stream << prefix << "，stitch_status=0x" << std::hex << value;
        return Status::error(ErrorCode::unsupported, stream.str());
    }

    Status failInitialize(Status status) {
        state_ = DjiTraditionalCompensationState::initialization_failed;
        releaseRuntimeUnlocked();
        return status;
    }

    void releaseTextures(void* upper, void* lower, void* gamma) {
        if (gamma != nullptr) runtime_.send<void>(gamma, "release");
        if (lower != nullptr) runtime_.send<void>(lower, "release");
        if (upper != nullptr) runtime_.send<void>(upper, "release");
    }

    static void closeHandle(void*& handle) noexcept {
        if (handle != nullptr) {
            dlclose(handle);
            handle = nullptr;
        }
    }

    void releaseRuntimeUnlocked() noexcept {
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
        if (owns_runtime_slot_) {
            gTraditionalHostActive.store(false);
            owns_runtime_slot_ = false;
        }
    }
#endif

    void resetUnlocked() noexcept {
        configuration_generation_.advance();
#if defined(__APPLE__) && defined(__aarch64__)
        releaseRuntimeUnlocked();
#endif
        options_ = {};
        state_ = DjiTraditionalCompensationState::uninitialized;
        frame_count_ = 0U;
        stitch_status_ = 0U;
        core_seam_height_ = 0U;
        output_seam_height_ = 0U;
    }

    mutable std::mutex mutex_;
    internal::DjiConfigurationGeneration configuration_generation_;
    DjiTraditionalCompensationOptions options_;
    DjiTraditionalCompensationState state_ =
        DjiTraditionalCompensationState::uninitialized;
    std::uint64_t frame_count_ = 0U;
    std::uint64_t stitch_status_ = 0U;
    std::size_t core_seam_height_ = 0U;
    std::size_t output_seam_height_ = 0U;

#if defined(__APPLE__) && defined(__aarch64__)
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
    bool owns_runtime_slot_ = false;
#endif
};

DjiTraditionalCompensationHost::DjiTraditionalCompensationHost()
    : impl_(std::make_unique<Impl>()) {}

DjiTraditionalCompensationHost::~DjiTraditionalCompensationHost() = default;

DjiTraditionalCompensationHost::DjiTraditionalCompensationHost(
    DjiTraditionalCompensationHost&&) noexcept = default;

DjiTraditionalCompensationHost&
DjiTraditionalCompensationHost::operator=(
    DjiTraditionalCompensationHost&&) noexcept = default;

Status DjiTraditionalCompensationHost::initialize(
    const DjiTraditionalCompensationOptions& options) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    return impl_->initialize(options);
}

Result<DjiTraditionalCompensationResult>
DjiTraditionalCompensationHost::stitch(
    ConstImageView upper,
    ConstImageView lower,
    DjiTraditionalCompensationFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "traditional 补偿 Host 已被移动");
    }
    return impl_->stitch(upper, lower, options, false, 0U);
}

Result<DjiTraditionalCompensationResult>
DjiTraditionalCompensationHost::stitchAtConfigurationGeneration(
    ConstImageView upper,
    ConstImageView lower,
    std::uint64_t expected_generation,
    DjiTraditionalCompensationFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "traditional 补偿 Host 已被移动");
    }
    return impl_->stitch(
        upper, lower, options, true, expected_generation);
}

Status DjiTraditionalCompensationHost::resetTemporalState() {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "traditional 补偿 Host 已被移动");
    }
    return impl_->resetTemporalState();
}

void DjiTraditionalCompensationHost::reset() noexcept {
    if (impl_) impl_->reset();
}

DjiTraditionalCompensationState
DjiTraditionalCompensationHost::state() const noexcept {
    return impl_ ? impl_->state()
                 : DjiTraditionalCompensationState::uninitialized;
}

std::uint64_t
DjiTraditionalCompensationHost::configurationGeneration() const noexcept {
    return impl_ ? impl_->configurationGeneration() : 0U;
}

std::uint64_t DjiTraditionalCompensationHost::frameCount() const noexcept {
    return impl_ ? impl_->frameCount() : 0U;
}

std::uint64_t DjiTraditionalCompensationHost::stitchStatus() const noexcept {
    return impl_ ? impl_->stitchStatus() : 0U;
}

DjiTraditionalCompensationBackend
DjiTraditionalCompensationHost::backend() const noexcept {
    return impl_ ? impl_->backend()
                 : DjiTraditionalCompensationBackend::dynamic_flow;
}

std::size_t DjiTraditionalCompensationHost::seamWidth() const noexcept {
    return impl_ ? impl_->seamWidth() : 0U;
}

std::size_t DjiTraditionalCompensationHost::seamHeight() const noexcept {
    return impl_ ? impl_->seamHeight() : 0U;
}

std::size_t DjiTraditionalCompensationHost::seamHeightWide() const noexcept {
    return impl_ ? impl_->seamHeightWide() : 0U;
}

std::size_t DjiTraditionalCompensationHost::coreSeamHeight() const noexcept {
    return impl_ ? impl_->coreSeamHeight() : 0U;
}

std::size_t DjiTraditionalCompensationHost::outputSeamHeight() const noexcept {
    return impl_ ? impl_->outputSeamHeight() : 0U;
}

PixelFormat DjiTraditionalCompensationHost::pixelFormat() const noexcept {
    return impl_ ? impl_->pixelFormat() : PixelFormat::bgra8;
}

std::string DjiTraditionalCompensationHost::productVersion() const {
    return impl_ ? impl_->productVersion() : std::string{};
}

float DjiTraditionalCompensationHost::cropRatioTop() const noexcept {
    return impl_ ? impl_->cropRatioTop() : 1.0F;
}

float DjiTraditionalCompensationHost::cropRatioBottom() const noexcept {
    return impl_ ? impl_->cropRatioBottom() : 1.0F;
}

bool DjiTraditionalCompensationHost::sunGlareLowLevel() const noexcept {
    return impl_ && impl_->sunGlareLowLevel();
}

bool DjiTraditionalCompensationHost::lowLevelColorAdjust() const noexcept {
    return impl_ && impl_->lowLevelColorAdjust();
}

bool DjiTraditionalCompensationHost::lowLevelColorBlend() const noexcept {
    return impl_ && impl_->lowLevelColorBlend();
}

}  // panostitchkit 命名空间
