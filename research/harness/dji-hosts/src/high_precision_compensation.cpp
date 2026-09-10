#include "panostitchkit/harness/high_precision_compensation.hpp"
#include "panostitchkit/dji_studio_resources.hpp"

#include "configuration_generation.hpp"
#include "ml_fis_runtime_lease.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
namespace {

#if defined(__APPLE__) && defined(__aarch64__)

namespace fs = std::filesystem;

constexpr char kDualStitcherSha256[] =
    "9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17";
constexpr char kOpenMcvSha256[] =
    "a083a0b1db932b40ed6393270e3c184b73f611232687c6cfdd8d65f441db57a9";
constexpr char kMnnSha256[] =
    "da33015df632cdfcb234bb261314301e42b09f87ce13e6f54a137e2f5df9810f";
constexpr char kMetallibSha256[] =
    "77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e";

constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kTextureUsageReadWrite = 3U;
constexpr std::uint64_t kStorageModeShared = 0U;
constexpr std::uint64_t kHpInitializationSucceeded = UINT64_C(0x100);
constexpr std::uint64_t kHpInitializationFailed = UINT64_C(0x200);
constexpr std::uint64_t kHpExecutionSucceeded = UINT64_C(0x400);
constexpr std::uint64_t kHpExecutionFailed = UINT64_C(0x800);

// 只用于产品文件指纹校验；不承担密码协议或密钥派生用途。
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
                h + sum1 + choice + constants[index] + words[index];
            const std::uint32_t sum0 =
                rotateRight(a, 2U) ^ rotateRight(a, 13U) ^
                rotateRight(a, 22U);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temporary2 = temporary1 + sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary1;
            d = c;
            c = b;
            b = a;
            a = temporary2;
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
        0x6a09e667U,
        0xbb67ae85U,
        0x3c6ef372U,
        0xa54ff53aU,
        0x510e527fU,
        0x9b05688cU,
        0x1f83d9abU,
        0x5be0cd19U,
    }};
    std::array<std::uint8_t, 64> block_{};
    std::size_t block_size_ = 0U;
    std::uint64_t total_bytes_ = 0U;
};

Result<std::string> sha256File(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return Status::error(
            ErrorCode::io_error,
            "无法读取 HighPrecision 补偿指纹文件: " + path.string());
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
        return Status::error(
            ErrorCode::io_error,
            "读取 HighPrecision 补偿指纹文件失败: " + path.string());
    }
    const auto digest = hash.finish();
    static constexpr char digits[] = "0123456789abcdef";
    std::string text(digest.size() * 2U, '0');
    for (std::size_t index = 0; index < digest.size(); ++index) {
        text[index * 2U] = digits[digest[index] >> 4U];
        text[index * 2U + 1U] = digits[digest[index] & 0x0fU];
    }
    return text;
}

Status verifyFile(const fs::path& path, const char* expected_hash) {
    if (!path.is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿资源路径必须是绝对路径: " + path.string());
    }
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "HighPrecision 补偿资源不存在或不是普通文件: " + path.string());
    }
    auto actual = sha256File(path);
    if (!actual) {
        return actual.status();
    }
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision 补偿资源不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

Status verifyMetallibOwner(
    const DjiHighPrecisionCompensationPaths& paths) {
    std::error_code error;
    const fs::path binary = fs::canonical(paths.dual_stitcher_library, error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 DualStitcher 实际路径: " + error.message());
    }
    // 标准 framework 布局为 Versions/A/DualStitcher；资源位于同层 Resources。
    const fs::path embedded =
        fs::canonical(binary.parent_path() / "Resources/default.metallib", error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 DualStitcher 内置 default.metallib: " + error.message());
    }
    const fs::path supplied = fs::canonical(paths.default_metallib, error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析调用方提供的 default.metallib: " + error.message());
    }
    if (embedded != supplied) {
        return Status::error(
            ErrorCode::unsupported,
            "default.metallib 指纹虽然正确，但不属于当前 DualStitcher framework");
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

// 运行时编码：^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}
struct StitcherSetupInfo {
    void* device;
    void* command_queue;
    std::uint64_t pixel_format;
    std::int64_t stitch_method;
    void* mask_0_path;
    void* mask_1_path;
    void* hp_model_root;
    void* hp_config_root;
    void* hp_log_root;
    std::int32_t seam_height;
    std::int32_t seam_width;
    std::int32_t single_fisheye_size;
    std::int32_t double_fisheye_size;
    std::int32_t field_58;
    std::int32_t field_5c;
    float crop_ratio_top;
    float crop_ratio_bottom;
    std::int32_t field_68;
    std::int32_t padding_6c;
    void* product;
    bool field_78;
    bool field_79;
    bool field_7a;
    bool allow_list;
    std::int32_t backend_type;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);
static_assert(offsetof(StitcherSetupInfo, hp_model_root) == 0x30U);
static_assert(offsetof(StitcherSetupInfo, hp_config_root) == 0x38U);
static_assert(offsetof(StitcherSetupInfo, hp_log_root) == 0x40U);
static_assert(offsetof(StitcherSetupInfo, seam_height) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70U);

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
                "当前进程无法解析 HighPrecision 补偿所需的 Objective-C/Metal ABI");
        }
        return Status::success();
    }

    void* objectClass(const char* name) const noexcept {
        return get_class_ != nullptr ? get_class_(name) : nullptr;
    }

    void* selector(const char* name) const noexcept {
        return register_selector_ != nullptr ? register_selector_(name) : nullptr;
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
        if (pool_ != nullptr) {
            runtime_.send<void>(pool_, "release");
        }
    }

    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    const ObjcRuntime& runtime_;
    void* pool_ = nullptr;
};

Status dynamicLoadError(const char* label) {
    const char* detail = dlerror();
    return Status::error(
        ErrorCode::unsupported,
        std::string("无法加载 HighPrecision 补偿依赖 ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

#endif

}  // 匿名命名空间

namespace {

#if defined(__APPLE__) && defined(__aarch64__)
Result<DjiHighPrecisionCompensationOptions> resolveCompensationOptions(
    const DjiHighPrecisionCompensationOptions& requested) {
    DjiHighPrecisionCompensationOptions resolved = requested;
    auto model_root = resolveDjiStudio1145HighPrecisionModelRoot(
        requested.paths.backend.model_root);
    if (!model_root) {
        return model_root.status();
    }
    auto config_root = resolveDjiStudio1145HighPrecisionConfigRoot(
        requested.paths.backend.config_root);
    if (!config_root) {
        return config_root.status();
    }
    resolved.paths.backend.model_root = std::move(model_root).value();
    resolved.paths.backend.config_root = std::move(config_root).value();
    return resolved;
}

Status validateResolvedCompensationResources(
    const DjiHighPrecisionCompensationOptions& options) {
    if (options.product.empty()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿必须显式提供非空产品字符串");
    }
    DjiHighPrecisionOptions backend_options;
    backend_options.paths = options.paths.backend;
    backend_options.seam_width = options.seam_width;
    backend_options.seam_height = options.seam_height;
    Status status = validateDjiHighPrecision1145Resources(backend_options);
    if (!status) {
        return status;
    }
    const std::array<std::pair<const std::string*, const char*>, 4> files{{
        {&options.paths.dual_stitcher_library, kDualStitcherSha256},
        {&options.paths.openmcv_library, kOpenMcvSha256},
        {&options.paths.mnn_library, kMnnSha256},
        {&options.paths.default_metallib, kMetallibSha256},
    }};
    for (const auto& file : files) {
        status = verifyFile(*file.first, file.second);
        if (!status) {
            return status;
        }
    }
    return verifyMetallibOwner(options.paths);
}
#endif

}  // 匿名命名空间

Status validateDjiHighPrecisionCompensation1145Resources(
    const DjiHighPrecisionCompensationOptions& requested) {
#if defined(__APPLE__) && defined(__aarch64__)
    auto resolved = resolveCompensationOptions(requested);
    if (!resolved) {
        return resolved.status();
    }
    return validateResolvedCompensationResources(resolved.value());
#else
    (void)requested;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 HighPrecision 补偿 Host 只支持 macOS arm64");
#endif
}

class DjiHighPrecisionCompensationHost::Impl {
public:
    ~Impl() { reset(); }

    Status initialize(
        const DjiHighPrecisionCompensationOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        auto options_result = resolveCompensationOptions(requested);
        if (!options_result) {
            state_ = DjiHighPrecisionCompensationState::initialization_failed;
            return options_result.status();
        }
        DjiHighPrecisionCompensationOptions resolved_options =
            std::move(options_result).value();
        Status validation =
            validateResolvedCompensationResources(resolved_options);
        if (!validation) {
            state_ = DjiHighPrecisionCompensationState::initialization_failed;
            return validation;
        }
        Status lease = ml_fis_lease_.acquire(
            "DjiHighPrecisionCompensationHost");
        if (!lease) {
            state_ = DjiHighPrecisionCompensationState::initialization_failed;
            return lease;
        }
        options_ = std::move(resolved_options);

        std::error_code filesystem_error;
        fs::create_directories(
            options_.paths.backend.log_root, filesystem_error);
        if (filesystem_error ||
            !fs::is_directory(
                options_.paths.backend.log_root, filesystem_error) ||
            ::access(options_.paths.backend.log_root.c_str(),
                     W_OK | X_OK) != 0) {
            return failInitialize(Status::error(
                ErrorCode::io_error,
                "无法创建或访问 HighPrecision 补偿日志根目录"));
        }

        dinfer_handle_ = dlopen(
            options_.paths.backend.inference_dependency_library.c_str(),
            RTLD_NOW | RTLD_LOCAL);
        if (dinfer_handle_ == nullptr) {
            return failInitialize(dynamicLoadError("libdInfer"));
        }
        mnn_handle_ = dlopen(
            options_.paths.mnn_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (mnn_handle_ == nullptr) {
            return failInitialize(dynamicLoadError("libMNN"));
        }
        openmcv_handle_ = dlopen(
            options_.paths.openmcv_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (openmcv_handle_ == nullptr) {
            return failInitialize(dynamicLoadError("openmcv2"));
        }
        ml_fis_handle_ = dlopen(
            options_.paths.backend.ml_fis_library.c_str(),
            RTLD_NOW | RTLD_LOCAL);
        if (ml_fis_handle_ == nullptr) {
            return failInitialize(dynamicLoadError("ml_fis"));
        }
        dual_handle_ = dlopen(
            options_.paths.dual_stitcher_library.c_str(),
            RTLD_NOW | RTLD_LOCAL);
        if (dual_handle_ == nullptr) {
            return failInitialize(dynamicLoadError("DualStitcher"));
        }
        metal_handle_ = dlopen(
            "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
            RTLD_NOW | RTLD_LOCAL);
        if (metal_handle_ == nullptr) {
            return failInitialize(dynamicLoadError("Metal.framework"));
        }
        Status resolved = runtime_.resolve(metal_handle_);
        if (!resolved) {
            return failInitialize(resolved);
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
                "无法为 HighPrecision 补偿创建 Metal command queue"));
        }

        void* string_class = runtime_.objectClass("NSString");
        void* stitcher_class = runtime_.objectClass("Stitcher");
        if (string_class == nullptr || stitcher_class == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DualStitcher runtime 中缺少 NSString 或 Stitcher 类"));
        }
        void* model_root = runtime_.send<void*>(
            string_class,
            "stringWithUTF8String:",
            options_.paths.backend.model_root.c_str());
        void* config_root = runtime_.send<void*>(
            string_class,
            "stringWithUTF8String:",
            options_.paths.backend.config_root.c_str());
        void* log_root = runtime_.send<void*>(
            string_class,
            "stringWithUTF8String:",
            options_.paths.backend.log_root.c_str());
        void* product = runtime_.send<void*>(
            string_class,
            "stringWithUTF8String:",
            options_.product.c_str());
        if (model_root == nullptr || config_root == nullptr ||
            log_root == nullptr || product == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::invalid_argument,
                "HighPrecision 补偿路径或产品字符串不是有效 UTF-8"));
        }

        StitcherSetupInfo setup{};
        setup.device = device_;
        setup.command_queue = command_queue_;
        setup.pixel_format = kPixelFormatBgra8Unorm;
        setup.stitch_method = 3;
        setup.hp_model_root = model_root;
        setup.hp_config_root = config_root;
        setup.hp_log_root = log_root;
        setup.seam_height = static_cast<std::int32_t>(options_.seam_height);
        setup.seam_width = static_cast<std::int32_t>(options_.seam_width);
        setup.single_fisheye_size =
            static_cast<std::int32_t>(options_.seam_width / 2U);
        setup.double_fisheye_size =
            static_cast<std::int32_t>(options_.seam_width);
        setup.field_58 = static_cast<std::int32_t>(options_.seam_height);
        setup.field_5c = static_cast<std::int32_t>(options_.seam_width);
        setup.crop_ratio_top = 1.0F;
        setup.crop_ratio_bottom = 1.0F;
        setup.product = product;

        void* allocated = runtime_.send<void*>(stitcher_class, "alloc");
        stitcher_ = runtime_.send<void*>(
            allocated, "initWithStitcherInfoSep:", &setup);
        if (stitcher_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DJI Stitcher initWithStitcherInfoSep: 返回 nil"));
        }
        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        // isAllAllocated 不覆盖 ml_fis 初始化；0x100/0x200 才是构造器按
        // PISFlowHp::state 写入的 HighPrecision 成功/失败位。
        if ((stitch_status_ & kHpInitializationSucceeded) == 0U ||
            (stitch_status_ & kHpInitializationFailed) != 0U) {
            std::ostringstream stream;
            stream << "DJI HighPrecision 初始化失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            return failInitialize(Status::error(
                ErrorCode::unsupported, stream.str()));
        }
        state_ = DjiHighPrecisionCompensationState::ready;
        return Status::success();
#else
        (void)requested;
        state_ = DjiHighPrecisionCompensationState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 HighPrecision 补偿 Host 只支持 macOS arm64");
#endif
    }

    Result<DjiHighPrecisionCompensationResult> stitch(
        const DjiHighPrecisionBgraView& first,
        const DjiHighPrecisionBgraView& second,
        bool compensate,
        bool use_lsc,
        bool require_configuration_generation,
        std::uint64_t expected_configuration_generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (require_configuration_generation &&
            !configuration_generation_.matches(
                expected_configuration_generation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "HighPrecision 补偿 Host 的初始化配置已在分发期间改变");
        }
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiHighPrecisionCompensationState::ready) {
            return Status::error(
                ErrorCode::invalid_argument,
                "HighPrecision 补偿 Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "HighPrecision 补偿 Host 尚未成功初始化");
        }
        Status first_status = validateInput(first, "first");
        if (!first_status) {
            return first_status;
        }
        Status second_status = validateInput(second, "second");
        if (!second_status) {
            return second_status;
        }

        AutoreleasePool pool(runtime_);
        void* first_texture = makeBgraTexture(first, "HighPrecision-first");
        if (first_texture == nullptr) {
            return executionError(
                "无法创建 HighPrecision first Metal 纹理");
        }
        void* second_texture = makeBgraTexture(second, "HighPrecision-second");
        if (second_texture == nullptr) {
            runtime_.send<void>(first_texture, "release");
            return executionError(
                "无法创建 HighPrecision second Metal 纹理");
        }

        using Bool = signed char;
        void* output = runtime_.send<void*>(
            stitcher_,
            "highPrecisionStitchSeams:seam1:isCompensate:useLSC:",
            first_texture,
            second_texture,
            static_cast<Bool>(compensate ? 1 : 0),
            static_cast<Bool>(use_lsc ? 1 : 0));
        if (output == nullptr) {
            releaseTextures(first_texture, second_texture);
            return executionError(
                "DJI highPrecisionStitchSeams 返回 nil 纹理");
        }
        const std::uint64_t output_format =
            runtime_.send<std::uint64_t>(output, "pixelFormat");
        const std::size_t output_width =
            runtime_.send<std::size_t>(output, "width");
        const std::size_t output_height =
            runtime_.send<std::size_t>(output, "height");
        if (output_format != kPixelFormatBgra8Unorm ||
            output_width != options_.seam_width ||
            output_height != options_.seam_height) {
            releaseTextures(first_texture, second_texture);
            return executionError(
                "DJI HighPrecision 返回的尺寸或像素格式不符合 BGRA8 seam 契约");
        }
        auto readback = readTexture(output, output_width, output_height);
        releaseTextures(first_texture, second_texture);
        if (!readback) {
            state_ = DjiHighPrecisionCompensationState::execution_failed;
            return readback.status();
        }

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        if ((stitch_status_ & kHpExecutionSucceeded) == 0U ||
            (stitch_status_ & kHpExecutionFailed) != 0U) {
            std::ostringstream stream;
            stream << "DJI HighPrecision 执行失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            state_ = DjiHighPrecisionCompensationState::execution_failed;
            return Status::error(ErrorCode::unsupported, stream.str());
        }
        ++frame_count_;
        return DjiHighPrecisionCompensationResult{
            std::move(readback).value(),
            stitch_status_,
            compensate,
            compensate && use_lsc,
        };
#else
        (void)first;
        (void)second;
        (void)compensate;
        (void)use_lsc;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 HighPrecision 补偿 Host 只支持 macOS arm64");
#endif
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
    }

    DjiHighPrecisionCompensationState state() const noexcept {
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

    std::string product() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == DjiHighPrecisionCompensationState::uninitialized ||
            state_ ==
                DjiHighPrecisionCompensationState::initialization_failed) {
            return {};
        }
        return options_.product;
    }

    std::uint64_t configurationGeneration() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return configuration_generation_.value();
    }

private:
#if defined(__APPLE__) && defined(__aarch64__)
    Status failInitialize(Status status) {
        resetUnlocked();
        state_ = DjiHighPrecisionCompensationState::initialization_failed;
        return status;
    }

    Status validateInput(const DjiHighPrecisionBgraView& view,
                         const char* name) const {
        Status valid = view.validate();
        if (!valid) {
            return valid;
        }
        if (view.width != options_.seam_width ||
            view.height != options_.seam_height) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("HighPrecision ") + name +
                    " 尺寸必须与初始化 seam 完全一致");
        }
        return Status::success();
    }

    void* makeBgraTexture(const DjiHighPrecisionBgraView& view,
                          const char* label) {
        void* descriptor_class = runtime_.objectClass("MTLTextureDescriptor");
        void* string_class = runtime_.objectClass("NSString");
        if (descriptor_class == nullptr || string_class == nullptr) {
            return nullptr;
        }
        using Bool = signed char;
        void* descriptor = runtime_.send<void*>(
            descriptor_class,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            kPixelFormatBgra8Unorm,
            view.width,
            view.height,
            static_cast<Bool>(0));
        if (descriptor == nullptr) {
            return nullptr;
        }
        runtime_.send<void>(descriptor, "setUsage:", kTextureUsageReadWrite);
        runtime_.send<void>(descriptor, "setStorageMode:", kStorageModeShared);
        void* texture = runtime_.send<void*>(
            device_, "newTextureWithDescriptor:", descriptor);
        if (texture == nullptr) {
            return nullptr;
        }
        void* label_string = runtime_.send<void*>(
            string_class, "stringWithUTF8String:", label);
        runtime_.send<void>(texture, "setLabel:", label_string);
        runtime_.send<void>(
            texture,
            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
            region2d(view.width, view.height),
            static_cast<std::size_t>(0),
            view.data,
            view.row_stride);
        return texture;
    }

    Result<DjiHighPrecisionBgraImage> readTexture(
        void* texture,
        std::size_t width,
        std::size_t height) {
        if (width > std::numeric_limits<std::size_t>::max() / 4U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "HighPrecision 补偿输出紧密行宽溢出");
        }
        const std::size_t tight_row = width * 4U;
        if (tight_row > std::numeric_limits<std::size_t>::max() - 255U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "HighPrecision 补偿输出对齐行宽溢出");
        }
        const std::size_t aligned_row = (tight_row + 255U) & ~255U;
        if (height > std::numeric_limits<std::size_t>::max() / aligned_row) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "HighPrecision 补偿输出读回缓冲大小溢出");
        }
        const std::size_t buffer_size = aligned_row * height;
        void* buffer = runtime_.send<void*>(
            device_,
            "newBufferWithLength:options:",
            buffer_size,
            static_cast<std::uint64_t>(0));
        if (buffer == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "无法创建 HighPrecision 补偿 Metal 读回缓冲");
        }
        void* command = runtime_.send<void*>(command_queue_, "commandBuffer");
        void* blit = command == nullptr
            ? nullptr
            : runtime_.send<void*>(command, "blitCommandEncoder");
        if (command == nullptr || blit == nullptr) {
            runtime_.send<void>(buffer, "release");
            return Status::error(
                ErrorCode::unsupported,
                "无法创建 HighPrecision 补偿 Metal blit command");
        }
        runtime_.send<void>(
            blit,
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:"
            "toBuffer:destinationOffset:destinationBytesPerRow:"
            "destinationBytesPerImage:",
            texture,
            static_cast<std::size_t>(0),
            static_cast<std::size_t>(0),
            MtlOrigin{0U, 0U, 0U},
            MtlSize{width, height, 1U},
            buffer,
            static_cast<std::size_t>(0),
            aligned_row,
            buffer_size);
        runtime_.send<void>(blit, "endEncoding");
        runtime_.send<void>(command, "commit");
        runtime_.send<void>(command, "waitUntilCompleted");
        const std::uint64_t status =
            runtime_.send<std::uint64_t>(command, "status");
        // MTLCommandBufferStatusError == 5。
        if (status == 5U) {
            runtime_.send<void>(buffer, "release");
            return Status::error(
                ErrorCode::unsupported,
                "HighPrecision 补偿 Metal 读回失败");
        }
        const auto* source = static_cast<const std::uint8_t*>(
            runtime_.send<void*>(buffer, "contents"));
        if (source == nullptr) {
            runtime_.send<void>(buffer, "release");
            return Status::error(
                ErrorCode::unsupported,
                "HighPrecision 补偿 Metal 读回缓冲没有 CPU 地址");
        }
        if (height > std::numeric_limits<std::size_t>::max() / tight_row) {
            runtime_.send<void>(buffer, "release");
            return Status::error(
                ErrorCode::out_of_bounds,
                "HighPrecision 补偿输出分配大小溢出");
        }
        DjiHighPrecisionBgraImage image;
        image.width = width;
        image.height = height;
        image.row_stride = tight_row;
        image.pixels.resize(tight_row * height);
        for (std::size_t row = 0U; row < height; ++row) {
            std::memcpy(image.pixels.data() + row * tight_row,
                        source + row * aligned_row,
                        tight_row);
        }
        runtime_.send<void>(buffer, "release");
        return image;
    }

    Result<DjiHighPrecisionCompensationResult> executionError(
        const char* message) {
        state_ = DjiHighPrecisionCompensationState::execution_failed;
        return Status::error(ErrorCode::unsupported, message);
    }

    void releaseTextures(void* first, void* second) {
        if (second != nullptr) {
            runtime_.send<void>(second, "release");
        }
        if (first != nullptr) {
            runtime_.send<void>(first, "release");
        }
    }

    static void closeHandle(void*& handle) noexcept {
        if (handle != nullptr) {
            dlclose(handle);
            handle = nullptr;
        }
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
        ml_fis_lease_.release();
#endif
        options_ = {};
        state_ = DjiHighPrecisionCompensationState::uninitialized;
        frame_count_ = 0U;
        stitch_status_ = 0U;
    }

    mutable std::mutex mutex_;
    DjiHighPrecisionCompensationOptions options_;
    DjiHighPrecisionCompensationState state_ =
        DjiHighPrecisionCompensationState::uninitialized;
    std::uint64_t frame_count_ = 0U;
    std::uint64_t stitch_status_ = 0U;
    internal::DjiConfigurationGeneration configuration_generation_;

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
    internal::DjiMlFisRuntimeLease ml_fis_lease_;
#endif
};

DjiHighPrecisionCompensationHost::DjiHighPrecisionCompensationHost()
    : impl_(std::make_unique<Impl>()) {}

DjiHighPrecisionCompensationHost::~DjiHighPrecisionCompensationHost() =
    default;

DjiHighPrecisionCompensationHost::DjiHighPrecisionCompensationHost(
    DjiHighPrecisionCompensationHost&&) noexcept = default;

DjiHighPrecisionCompensationHost&
DjiHighPrecisionCompensationHost::operator=(
    DjiHighPrecisionCompensationHost&&) noexcept = default;

Status DjiHighPrecisionCompensationHost::initialize(
    const DjiHighPrecisionCompensationOptions& options) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->initialize(options);
}

Result<DjiHighPrecisionCompensationResult>
DjiHighPrecisionCompensationHost::stitch(
    const DjiHighPrecisionBgraView& first,
    const DjiHighPrecisionBgraView& second,
    bool compensate,
    bool use_lsc) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿 Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(first, second, compensate, use_lsc, false, 0U);
}

Result<DjiHighPrecisionCompensationResult>
DjiHighPrecisionCompensationHost::stitchAtConfigurationGeneration(
    const DjiHighPrecisionBgraView& first,
    const DjiHighPrecisionBgraView& second,
    std::uint64_t expected_generation,
    bool compensate,
    bool use_lsc) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿 Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(
        first,
        second,
        compensate,
        use_lsc,
        true,
        expected_generation);
}

void DjiHighPrecisionCompensationHost::reset() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

DjiHighPrecisionCompensationState
DjiHighPrecisionCompensationHost::state() const noexcept {
    return impl_ ? impl_->state()
                 : DjiHighPrecisionCompensationState::uninitialized;
}

std::uint64_t DjiHighPrecisionCompensationHost::frameCount() const noexcept {
    return impl_ ? impl_->frameCount() : 0U;
}

std::uint64_t DjiHighPrecisionCompensationHost::stitchStatus() const noexcept {
    return impl_ ? impl_->stitchStatus() : 0U;
}

std::size_t DjiHighPrecisionCompensationHost::seamWidth() const noexcept {
    return impl_ ? impl_->seamWidth() : 0U;
}

std::size_t DjiHighPrecisionCompensationHost::seamHeight() const noexcept {
    return impl_ ? impl_->seamHeight() : 0U;
}

std::string DjiHighPrecisionCompensationHost::product() const {
    return impl_ ? impl_->product() : std::string{};
}

std::uint64_t
DjiHighPrecisionCompensationHost::configurationGeneration() const noexcept {
    return impl_ ? impl_->configurationGeneration() : 0U;
}

}  // panostitchkit 命名空间
