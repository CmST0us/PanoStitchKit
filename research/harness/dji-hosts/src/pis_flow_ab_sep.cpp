#include "panostitchkit/harness/pis_flow_ab_sep.hpp"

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

bool usesNnColor(const DjiPisFlowAbSepOptions& options) noexcept {
    return options.product_version == "10.2.0" &&
           options.low_level_color_adjust;
}

constexpr std::size_t kFlowHeight = 30U;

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
constexpr char kNnColorModelFilename[] = "abc223406689def0.bin";
constexpr char kNnColorModelSha256[] =
    "6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e";

constexpr std::uint64_t kPixelFormatRgba8Unorm = 70U;
constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kPixelFormatRgba32Float = 125U;
constexpr std::uint64_t kTextureUsageReadWriteRender = 7U;
constexpr std::uint64_t kStorageModeShared = 0U;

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
                             "无法读取 PISFlowAB_Sep 指纹文件: " +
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
                             "读取 PISFlowAB_Sep 指纹文件失败: " +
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
                             "PISFlowAB_Sep 资源路径必须是绝对路径: " +
                                 path.string());
    }
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "PISFlowAB_Sep 必需文件不存在或不是普通文件: " + path.string());
    }
    auto actual = sha256File(path);
    if (!actual) return actual.status();
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAB_Sep 文件指纹不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

Status verifyMetallibOwner(const DjiPisFlowAbSepPaths& paths) {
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

Status verifyNnColorModelOwner(const DjiPisFlowAbSepPaths& paths) {
    const fs::path requested(paths.model_root);
    if (!requested.is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAB_Sep NNColor model_root 必须是绝对路径");
    }
    std::error_code error;
    const fs::path supplied_root = fs::canonical(requested, error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析所给 PISFlowAB_Sep model_root: " + error.message());
    }
    if (!fs::is_directory(supplied_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "PISFlowAB_Sep model_root 不存在或不是目录");
    }
    return verifyFile(
        supplied_root / kNnColorModelFilename, kNnColorModelSha256);
}

#endif

Status validateOptions(const DjiPisFlowAbSepOptions& options) {
    if (options.product_version != "00.1.0" &&
        options.product_version != "10.1.0" &&
        options.product_version != "10.2.0") {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAB_Sep Host 只锁定 00.1.0、10.1.0 与 10.2.0");
    }
    if (options.pixel_format != PixelFormat::rgba8 &&
        options.pixel_format != PixelFormat::bgra8) {
        return Status::error(ErrorCode::invalid_format,
                             "PISFlowAB_Sep 只支持物理 RGBA8 或 BGRA8");
    }
    const std::size_t int_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (options.seam_width == 0U || options.seam_height < kFlowHeight ||
        options.seam_width > int_max / kFlowHeight ||
        options.seam_height > int_max) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAB_Sep seam 尺寸无法安全进入产品的 32 位 scale=1 网格公式");
    }
    const std::size_t flow_width =
        options.seam_width * kFlowHeight / options.seam_height;
    if (flow_width < 8U || flow_width > int_max) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAB_Sep 的 30 行无边框 flow 宽度必须至少容纳 8 像素 patch");
    }
    constexpr std::size_t kMetalTextureLimit = 16384U;
    if (options.seam_width > kMetalTextureLimit ||
        options.seam_height > kMetalTextureLimit ||
        flow_width > kMetalTextureLimit) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAB_Sep 输入、输出或 flow 超过已审计 Metal 2D 上限 16384");
    }
    if (usesNnColor(options) &&
        (options.seam_width < 960U || options.seam_height < 96U)) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAB_Sep NNColor 仅接受不小于已验证 960x96 的输入");
    }
    if (!std::isfinite(options.crop_ratio_top) ||
        !std::isfinite(options.crop_ratio_bottom) ||
        options.crop_ratio_top < 1.0F || options.crop_ratio_bottom < 1.0F) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAB_Sep crop ratio 必须是 >=1 的有限 float");
    }
    if (options.crop_ratio_top != 1.0F ||
        options.crop_ratio_bottom != 1.0F) {
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 正式 PISFlowAB_Sep setup 固定使用 1.0/1.0 crop ratio");
    }
    return Status::success();
}

}  // 命名空间

Result<DjiPisFlowAbSepOptions> resolvePisFlowAbSepOptions(
    const DjiPisFlowAbSepOptions& requested) {
    DjiPisFlowAbSepOptions resolved = requested;
    if (!requested.low_level_color_adjust) {
        return resolved;
    }
    auto model_root =
        resolveDjiStudio1145AiModelRoot(requested.paths.model_root);
    if (!model_root) return model_root.status();
    resolved.paths.model_root = std::move(model_root).value();
    return resolved;
}

Status validateDjiPisFlowAbSep1145Resources(
    const DjiPisFlowAbSepOptions& options) {
    Status valid = validateOptions(options);
    if (!valid) return valid;
#if defined(__APPLE__) && defined(__aarch64__)
    auto resolved = resolvePisFlowAbSepOptions(options);
    if (!resolved) return resolved.status();
    const DjiPisFlowAbSepOptions& effective = resolved.value();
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
    Status owner = verifyMetallibOwner(effective.paths);
    if (!owner) return owner;
    if (usesNnColor(effective)) {
        return verifyNnColorModelOwner(effective.paths);
    }
    return Status::success();
#else
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 PISFlowAB_Sep Host 只支持 macOS arm64");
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
static_assert(offsetof(StitcherSetupInfo, seam_height) == 0x48U);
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

Status dlopenError(const char* label) {
    const char* detail = dlerror();
    return Status::error(
        ErrorCode::unsupported,
        std::string("无法加载 PISFlowAB_Sep ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

std::atomic<bool> gRuntimeHostActive{false};

#endif

}  // 命名空间

class DjiPisFlowAbSepHost::Impl {
public:
    ~Impl() { reset(); }

    Status initialize(const DjiPisFlowAbSepOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        Status validation = validateDjiPisFlowAbSep1145Resources(requested);
        if (!validation) {
            state_ = DjiPisFlowAbSepState::initialization_failed;
            return validation;
        }
        auto resolved_options = resolvePisFlowAbSepOptions(requested);
        if (!resolved_options) {
            state_ = DjiPisFlowAbSepState::initialization_failed;
            return resolved_options.status();
        }
        bool expected = false;
        if (!gRuntimeHostActive.compare_exchange_strong(expected, true)) {
            state_ = DjiPisFlowAbSepState::initialization_failed;
            return Status::error(
                ErrorCode::unsupported,
                "同一进程只允许一个已初始化的 PISFlowAB_Sep Host");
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
                "无法为 PISFlowAB_Sep 创建 Metal command queue"));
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
        if (options_.low_level_color_adjust) {
            model_root = runtime_.send<void*>(
                string_class,
                "stringWithUTF8String:",
                options_.paths.model_root.c_str());
        }
        if (product == nullptr ||
            (options_.low_level_color_adjust && model_root == nullptr)) {
            return failInitialize(Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAB_Sep 产品字符串或 NNColor 模型目录无法转换为 NSString"));
        }

        StitcherSetupInfo setup{};
        setup.device = device_;
        setup.command_queue = command_queue_;
        setup.pixel_format = metalPixelFormat();
        setup.stitch_method = 0;
        // method=0 的实际应用 setup 保持 mask 路径和 +0x50..+0x5c 为零。
        setup.resource_directory = model_root;
        setup.seam_height = static_cast<std::int32_t>(options_.seam_height);
        setup.seam_width = static_cast<std::int32_t>(options_.seam_width);
        setup.crop_ratio_top = options_.crop_ratio_top;
        setup.crop_ratio_bottom = options_.crop_ratio_bottom;
        setup.product = product;
        setup.sun_glare_low_level = options_.sun_glare_low_level;
        // 产品的 NNColor 分支读取初始化结构的 +0x7b；公开 setter 写入的是
        // 另一个运行时字段。两处必须保持一致，否则 getter 看似已开启，
        // 实际 WarpFusion 仍会绕过低级颜色调整。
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
        // initWithStitcherInfoSep: 在构造 method=0 Sep 后置位 bit 0。
        if (allocated_all == 0 || (stitch_status_ & UINT64_C(1)) == 0U) {
            std::ostringstream stream;
            stream << "DJI PISFlowAB_Sep 初始化不完整，isAllAllocated="
                   << (allocated_all != 0 ? "YES" : "NO")
                   << "，stitch_status=0x" << std::hex << stitch_status_;
            return failInitialize(Status::error(ErrorCode::unsupported,
                                                stream.str()));
        }

        std::int32_t product_flow_height = -1;
        std::int32_t product_flow_width = -1;
        runtime_.send<void>(stitcher_,
                            "getFlowSize:flow_w:",
                            &product_flow_height,
                            &product_flow_width);
        const std::size_t expected_flow_width =
            options_.seam_width * kFlowHeight / options_.seam_height;
        if (product_flow_height != static_cast<std::int32_t>(kFlowHeight) ||
            product_flow_width <= 0 ||
            static_cast<std::size_t>(product_flow_width) !=
                expected_flow_width) {
            std::ostringstream stream;
            stream << "DJI PISFlowAB_Sep getFlowSize 与 build 26798 的 "
                      "scale=1 无边框几何不一致，实际="
                   << product_flow_width << 'x' << product_flow_height;
            return failInitialize(Status::error(ErrorCode::unsupported,
                                                stream.str()));
        }
        flow_width_ = static_cast<std::size_t>(product_flow_width);
        flow_height_ = static_cast<std::size_t>(product_flow_height);

        state_ = DjiPisFlowAbSepState::ready;
        return Status::success();
#else
        (void)requested;
        state_ = DjiPisFlowAbSepState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAB_Sep Host 只支持 macOS arm64");
#endif
    }

    Result<DjiPisFlowAbSepResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        DjiPisFlowAbSepFrameOptions frame_options,
        bool require_configuration_generation,
        std::uint64_t expected_configuration_generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (require_configuration_generation &&
            !configuration_generation_.matches(
                expected_configuration_generation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAB_Sep Host 的初始化配置已在分发期间改变");
        }
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAbSepState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAB_Sep Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAB_Sep Host 尚未成功初始化");
        }
        Status upper_status = validateSeam(upper, "upper");
        if (!upper_status) return upper_status;
        Status lower_status = validateSeam(lower, "lower");
        if (!lower_status) return lower_status;
        Status gamma_status = validateGamma(frame_options);
        if (!gamma_status) return gamma_status;

        // 在产品 selector 前完成全部 CPU 读回分配，避免 Sep EMA/补偿状态已经
        // 推进而 Host frame_count 因分配失败仍停留在旧帧。
        auto allocated = Image::allocate(options_.seam_width,
                                         options_.seam_height,
                                         options_.pixel_format);
        if (!allocated) return allocated.status();
        Image blended = std::move(allocated).value();
        std::optional<Image> gamma_output;
        if (frame_options.sun_glare_gamma != nullptr) {
            const ConstImageView gamma = *frame_options.sun_glare_gamma;
            auto gamma_allocated =
                Image::allocate(gamma.width, gamma.height, gamma.format);
            if (!gamma_allocated) return gamma_allocated.status();
            gamma_output = std::move(gamma_allocated).value();
        }

        AutoreleasePool pool(runtime_);
        void* upper_texture = makeImageTexture(
            upper, kTextureUsageReadWriteRender, "PISFlowAB-Sep-upper");
        if (upper_texture == nullptr) {
            return executionError("无法创建 PISFlowAB_Sep upper Metal 纹理");
        }
        void* lower_texture = makeImageTexture(
            lower, kTextureUsageReadWriteRender, "PISFlowAB-Sep-lower");
        if (lower_texture == nullptr) {
            releaseObject(upper_texture);
            return executionError("无法创建 PISFlowAB_Sep lower Metal 纹理");
        }

        void* gamma_texture = nullptr;
        if (frame_options.sun_glare_gamma != nullptr) {
            gamma_texture = makeImageTexture(
                *frame_options.sun_glare_gamma,
                kTextureUsageReadWriteRender,
                "PISFlowAB-Sep-gamma");
            if (gamma_texture == nullptr) {
                releaseObjects(upper_texture, lower_texture, nullptr, nullptr,
                               nullptr);
                return executionError(
                    "无法创建 PISFlowAB_Sep gamma Metal 纹理");
            }
        }

        void* flow_texture = makeTexture(kPixelFormatRgba32Float,
                                         flow_width_,
                                         flow_height_,
                                         nullptr,
                                         0U,
                                         kTextureUsageReadWriteRender,
                                         "PISFlowAB-Sep-flow");
        void* output_texture = makeTexture(metalPixelFormat(),
                                           options_.seam_width,
                                           options_.seam_height,
                                           nullptr,
                                           0U,
                                           kTextureUsageReadWriteRender,
                                           "PISFlowAB-Sep-output");
        void* fence = runtime_.send<void*>(device_, "newFence");
        if (flow_texture == nullptr || output_texture == nullptr ||
            fence == nullptr) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "无法创建 PISFlowAB_Sep 两阶段 flow/output/fence 资源");
        }

        using Bool = signed char;
        runtime_.send<void>(
            stitcher_,
            "dynamicStitchCalcFlow:seam1:enableSG:sgGammaTex:bidir_flow:fence:",
            upper_texture,
            lower_texture,
            static_cast<Bool>(frame_options.enable_sun_glare ? 1 : 0),
            gamma_texture,
            flow_texture,
            fence);
        runtime_.send<void>(
            stitcher_,
            "dynamicStitchWarpFusion:seam1:bidir_flow:blended_out:fence:"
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
            state_ = DjiPisFlowAbSepState::execution_failed;
            return queue_status;
        }

        if (runtime_.send<std::uint64_t>(output_texture, "pixelFormat") !=
                metalPixelFormat() ||
            runtime_.send<std::size_t>(output_texture, "width") !=
                options_.seam_width ||
            runtime_.send<std::size_t>(output_texture, "height") !=
                options_.seam_height) {
            releaseObjects(upper_texture, lower_texture, gamma_texture,
                           flow_texture, output_texture);
            releaseObject(fence);
            return executionError(
                "PISFlowAB_Sep output 的尺寸或格式不符合初始化契约");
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
            const ConstImageView gamma = *frame_options.sun_glare_gamma;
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
        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        ++frame_count_;
        return DjiPisFlowAbSepResult{
            std::move(blended),
            std::move(gamma_output),
            stitch_status_,
            flow_width_,
            flow_height_,
        };
#else
        (void)upper;
        (void)lower;
        (void)frame_options;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAB_Sep Host 只支持 macOS arm64");
#endif
    }

    Status resetTemporalState() {
        std::lock_guard<std::mutex> lock(mutex_);
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAbSepState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAB_Sep Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAB_Sep Host 尚未成功初始化");
        }
        AutoreleasePool pool(runtime_);
        runtime_.send<void>(stitcher_, "resetTemporalState");
        frame_count_ = 0U;
        return Status::success();
#else
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAB_Sep Host 只支持 macOS arm64");
#endif
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
    }

    DjiPisFlowAbSepState state() const noexcept {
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

    std::size_t seamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.seam_height;
    }

    PixelFormat pixelFormat() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.pixel_format;
    }

    std::string productVersion() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.product_version;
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
        state_ = DjiPisFlowAbSepState::initialization_failed;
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
                std::string("PISFlowAB_Sep ") + label +
                    " 的物理 RGBA/BGRA 格式必须与 Host 初始化值完全一致");
        }
        if (view.width != options_.seam_width ||
            view.height != options_.seam_height) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("PISFlowAB_Sep ") + label +
                    " 尺寸必须与初始化 seam 完全一致");
        }
        return Status::success();
    }

    Status validateGamma(const DjiPisFlowAbSepFrameOptions& frame) const {
        if (frame.sun_glare_gamma == nullptr) return Status::success();
        const ConstImageView gamma = *frame.sun_glare_gamma;
        Status valid = gamma.validate();
        if (!valid) return valid;
        constexpr std::size_t kMetalTextureLimit = 16384U;
        if (gamma.width > kMetalTextureLimit ||
            gamma.height > kMetalTextureLimit) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAB_Sep gamma 超过已审计 Metal 2D 上限 16384");
        }
        if (gamma.format != options_.pixel_format) {
            return Status::error(
                ErrorCode::invalid_format,
                "PISFlowAB_Sep gamma 必须与 seam 使用相同 RGBA8/BGRA8 格式");
        }
        if (!frame.enable_sun_glare) {
            // 产品不读取该纹理，但 Host 仍会安全复制并原样返回。
            return Status::success();
        }
        const std::size_t minimum_width =
            options_.sun_glare_low_level ? 64U : 128U;
        if (gamma.width < minimum_width || gamma.width > 1538U ||
            gamma.height < 4U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAB_Sep 活跃 SunGlare gamma 不满足产品 box/scratch 边界");
        }
        const std::size_t band = static_cast<std::size_t>(std::max(
            1.0,
            std::round(static_cast<double>(gamma.width) * 292.0 / 7680.0)));
        if (band > gamma.height / 4U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAB_Sep gamma 四分之一高度装不下产品中心 band");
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
                "无法创建 PISFlowAB_Sep Metal 完成栅栏 command buffer");
        }
        runtime_.send<void>(command_buffer, "commit");
        runtime_.send<void>(command_buffer, "waitUntilCompleted");
        const std::uint64_t status =
            runtime_.send<std::uint64_t>(command_buffer, "status");
        // MTLCommandBufferStatusError == 5。
        if (status == 5U) {
            return Status::error(
                ErrorCode::unsupported,
                "PISFlowAB_Sep Metal command buffer 执行失败");
        }
        return Status::success();
    }

    Result<DjiPisFlowAbSepResult> executionError(const char* message) {
        state_ = DjiPisFlowAbSepState::execution_failed;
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
            gRuntimeHostActive.store(false);
            owns_runtime_slot_ = false;
        }
#endif
        options_ = {};
        state_ = DjiPisFlowAbSepState::uninitialized;
        frame_count_ = 0U;
        stitch_status_ = 0U;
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
    bool owns_runtime_slot_ = false;
#endif
    mutable std::mutex mutex_;
    DjiPisFlowAbSepOptions options_;
    DjiPisFlowAbSepState state_ = DjiPisFlowAbSepState::uninitialized;
    std::uint64_t frame_count_ = 0U;
    std::uint64_t stitch_status_ = 0U;
    std::size_t flow_width_ = 0U;
    std::size_t flow_height_ = 0U;
    internal::DjiConfigurationGeneration configuration_generation_;
};

DjiPisFlowAbSepHost::DjiPisFlowAbSepHost()
    : impl_(std::make_unique<Impl>()) {}

DjiPisFlowAbSepHost::~DjiPisFlowAbSepHost() = default;

DjiPisFlowAbSepHost::DjiPisFlowAbSepHost(
    DjiPisFlowAbSepHost&&) noexcept = default;

DjiPisFlowAbSepHost& DjiPisFlowAbSepHost::operator=(
    DjiPisFlowAbSepHost&&) noexcept = default;

Status DjiPisFlowAbSepHost::initialize(
    const DjiPisFlowAbSepOptions& options) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    return impl_->initialize(options);
}

Result<DjiPisFlowAbSepResult> DjiPisFlowAbSepHost::stitch(
    ConstImageView upper,
    ConstImageView lower,
    DjiPisFlowAbSepFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAB_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(upper, lower, options, false, 0U);
}

Result<DjiPisFlowAbSepResult>
DjiPisFlowAbSepHost::stitchAtConfigurationGeneration(
    ConstImageView upper,
    ConstImageView lower,
    std::uint64_t expected_generation,
    DjiPisFlowAbSepFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAB_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(
        upper, lower, options, true, expected_generation);
}

Status DjiPisFlowAbSepHost::resetTemporalState() {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAB_Sep Host 已被移动且尚未重新初始化");
    }
    return impl_->resetTemporalState();
}

void DjiPisFlowAbSepHost::reset() noexcept {
    if (impl_) impl_->reset();
}

DjiPisFlowAbSepState DjiPisFlowAbSepHost::state() const noexcept {
    return impl_ ? impl_->state() : DjiPisFlowAbSepState::uninitialized;
}

std::uint64_t DjiPisFlowAbSepHost::frameCount() const noexcept {
    return impl_ ? impl_->frameCount() : 0U;
}

std::uint64_t DjiPisFlowAbSepHost::stitchStatus() const noexcept {
    return impl_ ? impl_->stitchStatus() : 0U;
}

std::size_t DjiPisFlowAbSepHost::seamWidth() const noexcept {
    return impl_ ? impl_->seamWidth() : 0U;
}

std::size_t DjiPisFlowAbSepHost::seamHeight() const noexcept {
    return impl_ ? impl_->seamHeight() : 0U;
}

PixelFormat DjiPisFlowAbSepHost::pixelFormat() const noexcept {
    return impl_ ? impl_->pixelFormat() : PixelFormat::bgra8;
}

std::string DjiPisFlowAbSepHost::productVersion() const {
    return impl_ ? impl_->productVersion() : std::string{};
}

bool DjiPisFlowAbSepHost::sunGlareLowLevel() const noexcept {
    return impl_ && impl_->sunGlareLowLevel();
}

bool DjiPisFlowAbSepHost::lowLevelColorAdjust() const noexcept {
    return impl_ && impl_->lowLevelColorAdjust();
}

bool DjiPisFlowAbSepHost::lowLevelColorBlend() const noexcept {
    return impl_ && impl_->lowLevelColorBlend();
}

std::uint64_t DjiPisFlowAbSepHost::configurationGeneration() const noexcept {
    return impl_ ? impl_->configurationGeneration() : 0U;
}

}  // panostitchkit 命名空间
