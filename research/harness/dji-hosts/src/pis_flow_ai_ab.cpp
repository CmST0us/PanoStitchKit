#include "panostitchkit/harness/pis_flow_ai_ab.hpp"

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

Status DjiPisFlowAiAbGammaView::validate() const {
    constexpr std::size_t kBytesPerPixel = 8U;
    if (data == nullptr || width == 0 || height == 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB gamma 视图缺少数据或尺寸为空");
    }
    if (width > std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
        return Status::error(ErrorCode::out_of_bounds,
                             "PISFlowAiAB gamma 紧密行宽计算溢出");
    }
    const std::size_t tight_row = width * kBytesPerPixel;
    if (row_stride < tight_row || (row_stride % alignof(std::uint16_t)) != 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB gamma 行跨度必须容纳 RGBA16Float 且按 16 位对齐");
    }
    if (height > 1U &&
        row_stride >
            (std::numeric_limits<std::size_t>::max() - tight_row) /
                (height - 1U)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "PISFlowAiAB gamma 末行地址计算溢出");
    }
    return Status::success();
}

namespace {

constexpr std::size_t kAiFlowHeight = 48U;
constexpr std::size_t kMetalTexture2dLimit = 16384U;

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
constexpr char kMnnModelFilename[] = "abc323446689def0.bin";
constexpr char kMnnModelSha256[] =
    "f1356b9695eb01b129186f5eb039701fd0d89e9ac6025b6805b28eefb3a082fa";

constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kPixelFormatRgba16Float = 115U;
constexpr std::uint64_t kPixelFormatRgba32Float = 125U;
constexpr std::uint64_t kTextureUsageReadWrite = 3U;
constexpr std::uint64_t kStorageModeShared = 0U;
constexpr std::size_t kStitcherPisFlowAiAbOffset = 0x38U;
constexpr std::size_t kPisFlowAiAbFilteredFlowOffset = 0x170U;
constexpr std::size_t kPisFlowAiAbThresholdBufferOffset = 0x198U;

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
                block_size_ = 0;
            }
        }
    }

    std::array<std::uint8_t, 32> finish() noexcept {
        const std::uint64_t bit_count = total_bytes_ * 8U;
        block_[block_size_++] = 0x80U;
        if (block_size_ > 56U) {
            std::fill(block_.begin() + block_size_, block_.end(), 0U);
            transform(block_.data());
            block_size_ = 0;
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
    std::size_t block_size_ = 0;
    std::uint64_t total_bytes_ = 0;
};

Result<std::string> sha256File(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return Status::error(ErrorCode::io_error,
                             "无法读取 PISFlowAiAB 指纹文件: " +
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
                             "读取 PISFlowAiAB 指纹文件失败: " +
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
                             "PISFlowAiAB 资源路径必须是绝对路径: " +
                                 path.string());
    }
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "PISFlowAiAB 必需文件不存在或不是普通文件: " + path.string());
    }
    auto actual = sha256File(path);
    if (!actual) {
        return actual.status();
    }
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAiAB 文件指纹不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

Status verifyMetallibBelongsToFramework(
    const DjiPisFlowAiAbPaths& paths) {
    std::error_code error;
    const fs::path dual_binary = fs::canonical(
        fs::path(paths.dual_stitcher_library), error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 PISFlowAiAB DualStitcher 实际路径: " +
                error.message());
    }
    const fs::path embedded_metallib = fs::canonical(
        dual_binary.parent_path() / "Resources/default.metallib", error);
    if (error) {
        return Status::error(
            ErrorCode::unsupported,
            "DualStitcher framework 内缺少实际加载的 default.metallib: " +
                error.message());
    }
    const fs::path supplied_metallib = fs::canonical(
        fs::path(paths.default_metallib), error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 PISFlowAiAB default.metallib 实际路径: " +
                error.message());
    }
    if (embedded_metallib != supplied_metallib) {
        return Status::error(
            ErrorCode::unsupported,
            "default.metallib 虽然指纹正确，但并非当前 DualStitcher "
            "framework 实际使用的资源");
    }
    return Status::success();
}

std::atomic<bool> gRuntimeHostActive{false};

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

// 不使用 std::function，避免错误路径本身再分配内存。用于产品 selector
// 已可能推进时序状态后的无条件清理与状态封锁。
template <typename Function>
class ScopeExit {
public:
    explicit ScopeExit(Function function)
        : function_(std::move(function)) {}

    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;

    ~ScopeExit() noexcept {
        try {
            function_();
        } catch (...) {
            // 析构期不能再抛异常；调用方应在回调最前面完成状态封锁。
        }
    }

private:
    Function function_;
};

template <typename Function>
ScopeExit<Function> makeScopeExit(Function function) {
    return ScopeExit<Function>(std::move(function));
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
    bool allow_list;
    std::int32_t field_7c;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);
static_assert(offsetof(StitcherSetupInfo, seam_height_wide) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70U);
static_assert(offsetof(StitcherSetupInfo, use_dinfer) == 0x7aU);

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

Status dlopenError(const char* label) {
    const char* detail = dlerror();
    return Status::error(
        ErrorCode::unsupported,
        std::string("无法加载 PISFlowAiAB ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

#endif

Result<std::size_t> calculateCoreHeight(
    const DjiPisFlowAiAbOptions& options) {
    const float denominator =
        options.crop_ratio_top + options.crop_ratio_bottom;
    if (!std::isfinite(denominator) || denominator <= 0.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB crop ratio 之和溢出或无效");
    }
    const float factor =
        2.0F * std::min(options.crop_ratio_top,
                        options.crop_ratio_bottom) /
        denominator;
    const float scaled =
        factor * static_cast<float>(options.seam_height);
    if (!std::isfinite(factor) || !std::isfinite(scaled) || scaled < 0.5F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB crop ratio 导致 core seam 高度为零或溢出");
    }
    std::size_t core_height =
        static_cast<std::size_t>(std::round(scaled));
    // SharedContext 先以 float 计算 factor 与差值，再提升为 double 比较 1e-6；
    // 这里保留同一收窄和舍入顺序，不能用全 double 公式替换。
    const double factor_distance =
        static_cast<double>(std::fabs(factor - 1.0F));
    if (factor_distance > 1.0e-6) {
        core_height &= ~std::size_t{1U};
    }
    if (core_height == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB core seam 高度偶数对齐后为零");
    }
    return core_height;
}

Status validateDimensions(const DjiPisFlowAiAbOptions& options) {
    const std::size_t int_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (options.seam_width == 0U || options.seam_height == 0U ||
        options.seam_width > int_max / kAiFlowHeight ||
        options.seam_height > int_max) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB seam 尺寸无法安全进入产品的 32 位 AI 网格公式");
    }
    if (!std::isfinite(options.crop_ratio_top) ||
        !std::isfinite(options.crop_ratio_bottom) ||
        options.crop_ratio_top < 1.0F || options.crop_ratio_bottom < 1.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB crop ratio 必须是大于等于 1 的有限 float");
    }

    const bool need_crop =
        static_cast<double>(std::fabs(options.crop_ratio_top -
                                      options.crop_ratio_bottom)) >
        1.0e-6;
    if (need_crop) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAiAB active crop 尚无 build 26798 的安全 GPU 合同；"
            "当前版本锁定 Host 只开放已验证的 non-crop 比例");
    }

    auto core_height = calculateCoreHeight(options);
    if (!core_height) {
        return core_height.status();
    }
    if (core_height.value() != options.seam_height) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAiAB 比例差未触发 crop，但派生 core 与 wide seam 不同");
    }
    if (core_height.value() > options.seam_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB core seam 高度不能大于裁剪前 wide seam");
    }

    const std::size_t flow_width =
        options.seam_width * kAiFlowHeight / core_height.value();
    if (options.seam_width > kMetalTexture2dLimit ||
        options.seam_height > kMetalTexture2dLimit ||
        core_height.value() > kMetalTexture2dLimit ||
        flow_width > kMetalTexture2dLimit) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAiAB 输入、core 或 flow 超过已审计 Metal 2D 上限 16384");
    }

    // 隔离进程产品探针锁定了边界：20x6（160x48 flow）成功；19x6 会崩溃，
    // 20x5 会派生零高纹理并触发 Metal assert。未验证的更小几何必须先拒绝。
    if (options.seam_width < 20U || core_height.value() < 6U ||
        flow_width < 160U) {
        return Status::error(
            ErrorCode::unsupported,
            "PISFlowAiAB 的 width/core/48 行 flow 小于已验证安全下限");
    }
    return Status::success();
}

}  // 命名空间

Result<DjiPisFlowAiAbOptions> resolvePisFlowAiAbOptions(
    const DjiPisFlowAiAbOptions& requested) {
    DjiPisFlowAiAbOptions resolved = requested;
    auto model_root =
        resolveDjiStudio1145AiModelRoot(requested.paths.model_root);
    if (!model_root) {
        return model_root.status();
    }
    resolved.paths.model_root = std::move(model_root).value();
    return resolved;
}

Status validateDjiPisFlowAiAb1145Resources(
    const DjiPisFlowAiAbOptions& requested) {
    Status dimensions = validateDimensions(requested);
    if (!dimensions) {
        return dimensions;
    }
#if defined(__APPLE__) && defined(__aarch64__)
    auto resolved = resolvePisFlowAiAbOptions(requested);
    if (!resolved) {
        return resolved.status();
    }
    const DjiPisFlowAiAbOptions& options = resolved.value();
    const std::array<std::pair<const std::string*, const char*>, 6> files{{
        {&options.paths.dual_stitcher_library, kDualStitcherSha256},
        {&options.paths.openmcv_library, kOpenMcvSha256},
        {&options.paths.ml_fis_library, kMlFisSha256},
        {&options.paths.mnn_library, kMnnSha256},
        {&options.paths.dinfer_library, kDInferSha256},
        {&options.paths.default_metallib, kMetallibSha256},
    }};
    for (const auto& file : files) {
        Status verified = verifyFile(*file.first, file.second);
        if (!verified) {
            return verified;
        }
    }
    Status metallib_owner = verifyMetallibBelongsToFramework(options.paths);
    if (!metallib_owner) {
        return metallib_owner;
    }
    const fs::path model_root(options.paths.model_root);
    if (!model_root.is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAiAB model_root 必须是绝对路径: " +
                model_root.string());
    }
    std::error_code error;
    if (!fs::is_directory(model_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "PISFlowAiAB model_root 不存在或不是目录: " +
                model_root.string());
    }
    return verifyFile(model_root / kMnnModelFilename, kMnnModelSha256);
#else
    (void)requested;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 PISFlowAiAB Host 只支持 macOS arm64");
#endif
}

class DjiPisFlowAiAbHost::Impl {
public:
    ~Impl() { reset(); }

    Status initialize(const DjiPisFlowAiAbOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        Status validation = validateDjiPisFlowAiAb1145Resources(requested);
        if (!validation) {
            state_ = DjiPisFlowAiAbState::initialization_failed;
            return validation;
        }
        auto resolved_options = resolvePisFlowAiAbOptions(requested);
        if (!resolved_options) {
            state_ = DjiPisFlowAiAbState::initialization_failed;
            return resolved_options.status();
        }
        bool expected = false;
        if (!gRuntimeHostActive.compare_exchange_strong(expected, true)) {
            state_ = DjiPisFlowAiAbState::initialization_failed;
            return Status::error(
                ErrorCode::unsupported,
                "同一进程只允许一个已初始化的 DJI PISFlowAiAB Host");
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
                "无法为 PISFlowAiAB 创建 Metal command queue"));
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
            options_.paths.model_root.c_str());
        void* product = runtime_.send<void*>(
            string_class, "stringWithUTF8String:", "53.0.0");
        if (model_root == nullptr || product == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAiAB 路径或产品字符串无法转换为 NSString"));
        }

        StitcherSetupInfo setup{};
        setup.device = device_;
        setup.command_queue = command_queue_;
        setup.pixel_format = kPixelFormatBgra8Unorm;
        setup.stitch_method = 1;
        setup.resource_directory = model_root;
        setup.seam_height_wide =
            static_cast<std::int32_t>(options_.seam_height);
        setup.seam_width = static_cast<std::int32_t>(options_.seam_width);
        setup.field_50 = setup.seam_height_wide;
        setup.field_54 = setup.seam_width;
        setup.field_58 = setup.seam_height_wide;
        setup.field_5c = setup.seam_width;
        setup.crop_ratio_top = options_.crop_ratio_top;
        setup.crop_ratio_bottom = options_.crop_ratio_bottom;
        setup.product = product;
        setup.sun_glare_low_level = options_.sun_glare_low_level;
        setup.use_dinfer = false;

        void* allocated = runtime_.send<void*>(stitcher_class, "alloc");
        stitcher_ = runtime_.send<void*>(
            allocated, "initWithStitcherInfo:", &setup);
        if (stitcher_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DJI Stitcher initWithStitcherInfo: 返回 nil"));
        }
        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        // 0x10 是构造器在 PISFlowAiAB +0x548==0 时写入的 MNN 初始化成功位；
        // 0x20 是互斥的失败位。isAllAllocated 还覆盖未参与 AB 同步路径的模块，
        // 因此产品 oracle 中它为 NO 也不能据此否定已成功的 AB 后端。
        if ((stitch_status_ & UINT64_C(0x10)) == 0U ||
            (stitch_status_ & UINT64_C(0x20)) != 0U) {
            std::ostringstream stream;
            stream << "DJI PISFlowAiAB MNN 初始化失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            return failInitialize(Status::error(ErrorCode::unsupported,
                                                stream.str()));
        }
        state_ = DjiPisFlowAiAbState::ready;
        return Status::success();
#else
        (void)requested;
        state_ = DjiPisFlowAiAbState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAiAB Host 只支持 macOS arm64");
#endif
    }

    Result<DjiPisFlowAiAbResult> stitch(
        ConstImageView upper,
        ConstImageView lower,
        bool enable_sun_glare,
        const DjiPisFlowAiAbGammaView* gamma,
        bool require_configuration_generation,
        std::uint64_t expected_configuration_generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (require_configuration_generation &&
            !configuration_generation_.matches(
                expected_configuration_generation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAiAB Host 的初始化配置已在分发期间改变");
        }
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAiAbState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAiAB Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAiAB Host 尚未成功初始化");
        }
        Status upper_status = validateBgra(upper, "upper");
        if (!upper_status) {
            return upper_status;
        }
        Status lower_status = validateBgra(lower, "lower");
        if (!lower_status) {
            return lower_status;
        }
        if (gamma != nullptr) {
            Status gamma_status = gamma->validate();
            if (!gamma_status) {
                return gamma_status;
            }
        }
        if (enable_sun_glare && gamma != nullptr) {
            // 这些是 1.1.45 SunGlarePass 活跃 kernel 的明确边界；提前报错可避免
            // 产品内部固定 292/30 行裁剪和 789×78 ai_cutTex 越界。
            // PISFlowAiAB::prepareBuffers 在 +0xa0 固定分配 789×394
            // RGBA16Float 翻转纹理；仅在 enable=true 且 gamma 非空的分支中，
            // calcBidirection 才会把 gamma 翻入该纹理再 CopyTo。
            if (options_.seam_height < 292U || gamma->width != 789U ||
                gamma->height != 394U) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAiAB SunGlare 要求 seam 高度至少 292，且 gamma 必须是"
                    "产品固定的 789×394 RGBA16Float");
            }
        }

        // PISFlowAiAB 会在 selector 内推进 EMA。所有可能失败的 CPU 读回分配
        // 必须在调用产品前完成，否则一次分配失败会让产品状态已前进、Host 的
        // frame_count 却未前进，随后重试即发生跨帧错位。
        Image blended;
        DjiPisFlowAiResult internal_flow;
        std::vector<float> flow_rgba_scratch;
        DjiPisFlowAiAbGammaImage gamma_output;
        try {
            auto allocated = Image::allocate(
                options_.seam_width,
                options_.seam_height,
                PixelFormat::bgra8);
            if (!allocated) {
                return allocated.status();
            }
            blended = std::move(allocated).value();

            // build 26798 的正式 AB 路径固定使用 48 行产品网格。先于产品
            // selector 完成全部 CPU 分配，避免 MNN/EMA 已推进后因分配失败留下
            // Host 帧计数与产品时域状态不一致。
            const std::size_t flow_width =
                options_.seam_width * kAiFlowHeight / options_.seam_height;
            internal_flow.alignment_grid.width = flow_width;
            internal_flow.alignment_grid.height = kAiFlowHeight;
            internal_flow.alignment_grid.row_stride = flow_width * 2U;
            internal_flow.alignment_grid.values.resize(
                flow_width * kAiFlowHeight * 2U);
            internal_flow.computation_width = flow_width;
            internal_flow.computation_height = kAiFlowHeight;
            internal_flow.flow_scale_w =
                static_cast<float>(options_.seam_width) /
                static_cast<float>(flow_width);
            internal_flow.flow_scale_h =
                static_cast<float>(options_.seam_height) /
                static_cast<float>(kAiFlowHeight);
            internal_flow.flow_thresholds.resize(options_.seam_width);
            flow_rgba_scratch.resize(flow_width * kAiFlowHeight * 4U);

            if (gamma != nullptr) {
                if (gamma->width >
                    std::numeric_limits<std::size_t>::max() /
                        4U / gamma->height) {
                    return Status::error(
                        ErrorCode::out_of_bounds,
                        "PISFlowAiAB gamma 输出分配大小溢出");
                }
                gamma_output.width = gamma->width;
                gamma_output.height = gamma->height;
                gamma_output.row_stride = gamma->width * 8U;
                gamma_output.pixels.resize(
                    gamma->width * gamma->height * 4U);
            }
        } catch (const std::bad_alloc&) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAiAB 在推进产品时序状态前无法分配读回缓冲");
        } catch (const std::length_error&) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "PISFlowAiAB 读回缓冲大小超出容器限制");
        }

        AutoreleasePool pool(runtime_);
        void* upper_texture = makeBgraTexture(upper, "PISFlowAiAB-upper");
        if (upper_texture == nullptr) {
            return executionError("无法创建 PISFlowAiAB upper Metal 纹理");
        }
        void* lower_texture = makeBgraTexture(lower, "PISFlowAiAB-lower");
        if (lower_texture == nullptr) {
            runtime_.send<void>(upper_texture, "release");
            return executionError("无法创建 PISFlowAiAB lower Metal 纹理");
        }
        void* gamma_texture = nullptr;
        if (gamma != nullptr) {
            gamma_texture = makeGammaTexture(*gamma);
            if (gamma_texture == nullptr) {
                runtime_.send<void>(lower_texture, "release");
                runtime_.send<void>(upper_texture, "release");
                return executionError("无法创建 PISFlowAiAB gamma Metal 纹理");
            }
        }

        bool selector_invoked = false;
        bool selector_committed = false;
        auto selector_guard = makeScopeExit([&] {
            // 先封锁状态；即使随后 release 遭遇异常，也不能允许同一 Host 重试。
            if (selector_invoked && !selector_committed) {
                state_ = DjiPisFlowAiAbState::execution_failed;
            }
            releaseTextures(upper_texture, lower_texture, gamma_texture);
        });

        using Bool = signed char;
        selector_invoked = true;
        void* output = runtime_.send<void*>(
            stitcher_,
            "aiStitchSeams:seam1:isCompensate:enableSunGlare:sgGammaTex:",
            upper_texture,
            lower_texture,
            static_cast<Bool>(0),
            static_cast<Bool>(enable_sun_glare ? 1 : 0),
            gamma_texture);
        if (output == nullptr) {
            return executionError("DJI aiStitchSeams 返回 nil 纹理");
        }
        Status fence_status = waitForQueue();
        if (!fence_status) {
            state_ = DjiPisFlowAiAbState::execution_failed;
            return fence_status;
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
            return executionError(
                "DJI aiStitchSeams 返回的尺寸或像素格式不符合 BGRA8 seam 契约");
        }
        runtime_.send<void>(output,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            blended.pixels.data(),
                            blended.row_stride,
                            region2d(output_width, output_height),
                            static_cast<std::size_t>(0));

        // Stitcher::_pis_flow_ai_ab 是 libc++ shared_ptr，首字就是对象指针。
        // 三个偏移只在上方已校验 SHA-256 的 build 26798 中使用；回读前再逐项
        // 校验 Metal 格式/尺寸/缓冲长度，任何 ABI 漂移都 fail-closed。
        const auto* stitcher_bytes =
            static_cast<const std::uint8_t*>(stitcher_);
        void* pis_flow_ai_ab = *reinterpret_cast<void* const*>(
            stitcher_bytes + kStitcherPisFlowAiAbOffset);
        if (pis_flow_ai_ab == nullptr) {
            return executionError("Stitcher 没有已构造的 PISFlowAiAB 对象");
        }
        const auto* pis_bytes =
            static_cast<const std::uint8_t*>(pis_flow_ai_ab);
        void* filtered_flow_texture = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiAbFilteredFlowOffset);
        void* threshold_buffer = *reinterpret_cast<void* const*>(
            pis_bytes + kPisFlowAiAbThresholdBufferOffset);
        if (filtered_flow_texture == nullptr || threshold_buffer == nullptr) {
            return executionError("PISFlowAiAB 的最终 flow 或 threshold 为空");
        }
        const std::uint64_t flow_format = runtime_.send<std::uint64_t>(
            filtered_flow_texture, "pixelFormat");
        const std::size_t flow_width = runtime_.send<std::size_t>(
            filtered_flow_texture, "width");
        const std::size_t flow_height = runtime_.send<std::size_t>(
            filtered_flow_texture, "height");
        if (flow_format != kPixelFormatRgba32Float ||
            flow_width != internal_flow.computation_width ||
            flow_height != internal_flow.computation_height) {
            return executionError(
                "PISFlowAiAB 最终 flow 的 RGBA32Float 几何不符合产品公式");
        }
        runtime_.send<void>(
            filtered_flow_texture,
            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
            flow_rgba_scratch.data(),
            flow_width * 4U * sizeof(float),
            region2d(flow_width, flow_height),
            static_cast<std::size_t>(0));
        for (std::size_t y = 0U; y < flow_height; ++y) {
            for (std::size_t x = 0U; x < flow_width; ++x) {
                const std::size_t source = (y * flow_width + x) * 4U;
                const std::size_t destination =
                    y * internal_flow.alignment_grid.row_stride + x * 2U;
                internal_flow.alignment_grid.values[destination] =
                    flow_rgba_scratch[source];
                internal_flow.alignment_grid.values[destination + 1U] =
                    flow_rgba_scratch[source + 1U];
            }
        }
        const std::size_t threshold_bytes = runtime_.send<std::size_t>(
            threshold_buffer, "length");
        void* threshold_data = runtime_.send<void*>(
            threshold_buffer, "contents");
        if (threshold_data == nullptr ||
            threshold_bytes < options_.seam_width * sizeof(float)) {
            return executionError(
                "PISFlowAiAB threshold 缓冲区长度不符合 seam 宽度");
        }
        std::memcpy(internal_flow.flow_thresholds.data(),
                    threshold_data,
                    options_.seam_width * sizeof(float));

        bool has_gamma = false;
        if (gamma_texture != nullptr && gamma != nullptr) {
            runtime_.send<void>(
                gamma_texture,
                "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                gamma_output.pixels.data(),
                gamma_output.row_stride,
                region2d(gamma->width, gamma->height),
                static_cast<std::size_t>(0));
            has_gamma = true;
        }

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        if ((stitch_status_ & UINT64_C(0x80)) != 0U ||
            (stitch_status_ & UINT64_C(0x40)) == 0U) {
            std::ostringstream stream;
            stream << "DJI PISFlowAiAB MNN 执行失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            state_ = DjiPisFlowAiAbState::execution_failed;
            return Status::error(ErrorCode::unsupported, stream.str());
        }
        Result<DjiPisFlowAiAbResult> success(DjiPisFlowAiAbResult{
            std::move(blended),
            std::move(internal_flow),
            true,
            std::move(gamma_output),
            has_gamma,
            stitch_status_,
        });
        ++frame_count_;
        selector_committed = true;
        return success;
#else
        (void)upper;
        (void)lower;
        (void)enable_sun_glare;
        (void)gamma;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAiAB Host 只支持 macOS arm64");
#endif
    }

    Status resetTemporalState() {
        std::lock_guard<std::mutex> lock(mutex_);
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiPisFlowAiAbState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAiAB Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAiAB Host 尚未成功初始化");
        }
        AutoreleasePool pool(runtime_);
        runtime_.send<void>(stitcher_, "resetTemporalState");
        frame_count_ = 0;
        return Status::success();
#else
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 PISFlowAiAB Host 只支持 macOS arm64");
#endif
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
    }

    DjiPisFlowAiAbState state() const noexcept {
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

    std::uint64_t configurationGeneration() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return configuration_generation_.value();
    }

private:
#if defined(__APPLE__) && defined(__aarch64__)
    Status failInitialize(Status status) {
        resetUnlocked();
        state_ = DjiPisFlowAiAbState::initialization_failed;
        return status;
    }

    Status validateBgra(ConstImageView view, const char* name) const {
        Status valid = view.validate();
        if (!valid) {
            return valid;
        }
        if (view.format != PixelFormat::bgra8) {
            return Status::error(
                ErrorCode::invalid_format,
                std::string("PISFlowAiAB ") + name +
                    " 必须是物理 BGRA8，不能把 RGBA8 静默重解释");
        }
        if (view.width != options_.seam_width ||
            view.height != options_.seam_height) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("PISFlowAiAB ") + name +
                    " 尺寸必须与初始化的 wide seam 完全一致");
        }
        return Status::success();
    }

    void* makeTexture(std::uint64_t pixel_format,
                      std::size_t width,
                      std::size_t height,
                      const void* bytes,
                      std::size_t row_stride,
                      const char* label) {
        void* descriptor_class = runtime_.objectClass("MTLTextureDescriptor");
        if (descriptor_class == nullptr) {
            return nullptr;
        }
        using Bool = signed char;
        void* descriptor = runtime_.send<void*>(
            descriptor_class,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            pixel_format,
            width,
            height,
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
        if (label != nullptr) {
            void* string_class = runtime_.objectClass("NSString");
            void* label_string = runtime_.send<void*>(
                string_class, "stringWithUTF8String:", label);
            runtime_.send<void>(texture, "setLabel:", label_string);
        }
        runtime_.send<void>(texture,
                            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                            region2d(width, height),
                            static_cast<std::size_t>(0),
                            bytes,
                            row_stride);
        return texture;
    }

    void* makeBgraTexture(ConstImageView view, const char* label) {
        return makeTexture(kPixelFormatBgra8Unorm,
                           view.width,
                           view.height,
                           view.data,
                           view.row_stride,
                           label);
    }

    void* makeGammaTexture(const DjiPisFlowAiAbGammaView& gamma) {
        return makeTexture(kPixelFormatRgba16Float,
                           gamma.width,
                           gamma.height,
                           gamma.data,
                           gamma.row_stride,
                           "PISFlowAiAB-gamma");
    }

    Status waitForQueue() {
        void* fence = runtime_.send<void*>(command_queue_, "commandBuffer");
        if (fence == nullptr) {
            return Status::error(ErrorCode::unsupported,
                                 "无法创建 PISFlowAiAB Metal 完成栅栏");
        }
        runtime_.send<void>(fence, "commit");
        runtime_.send<void>(fence, "waitUntilCompleted");
        const std::uint64_t status =
            runtime_.send<std::uint64_t>(fence, "status");
        // MTLCommandBufferStatusError == 5。
        if (status == 5U) {
            return Status::error(ErrorCode::unsupported,
                                 "PISFlowAiAB Metal command buffer 执行失败");
        }
        return Status::success();
    }

    Result<DjiPisFlowAiAbResult> executionError(const char* message) {
        state_ = DjiPisFlowAiAbState::execution_failed;
        return Status::error(ErrorCode::unsupported, message);
    }

    void releaseTextures(void* upper, void* lower, void* gamma) {
        if (gamma != nullptr) {
            runtime_.send<void>(gamma, "release");
        }
        if (lower != nullptr) {
            runtime_.send<void>(lower, "release");
        }
        if (upper != nullptr) {
            runtime_.send<void>(upper, "release");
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
        if (owns_runtime_slot_) {
            gRuntimeHostActive.store(false);
            owns_runtime_slot_ = false;
        }
#endif
        options_ = {};
        state_ = DjiPisFlowAiAbState::uninitialized;
        frame_count_ = 0;
        stitch_status_ = 0;
    }

#if defined(__APPLE__) && defined(__aarch64__)
    static void closeHandle(void*& handle) noexcept {
        if (handle != nullptr) {
            dlclose(handle);
            handle = nullptr;
        }
    }
#endif

    mutable std::mutex mutex_;
    DjiPisFlowAiAbOptions options_;
    DjiPisFlowAiAbState state_ = DjiPisFlowAiAbState::uninitialized;
    std::uint64_t frame_count_ = 0;
    std::uint64_t stitch_status_ = 0;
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
    bool owns_runtime_slot_ = false;
#endif
};

DjiPisFlowAiAbHost::DjiPisFlowAiAbHost() : impl_(std::make_unique<Impl>()) {}
DjiPisFlowAiAbHost::~DjiPisFlowAiAbHost() = default;
DjiPisFlowAiAbHost::DjiPisFlowAiAbHost(DjiPisFlowAiAbHost&&) noexcept = default;
DjiPisFlowAiAbHost& DjiPisFlowAiAbHost::operator=(
    DjiPisFlowAiAbHost&&) noexcept = default;

Status DjiPisFlowAiAbHost::initialize(const DjiPisFlowAiAbOptions& options) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->initialize(options);
}

Result<DjiPisFlowAiAbResult> DjiPisFlowAiAbHost::stitch(
    ConstImageView upper,
    ConstImageView lower,
    bool enable_sun_glare,
    const DjiPisFlowAiAbGammaView* gamma) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAiAB Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(
        upper, lower, enable_sun_glare, gamma, false, 0U);
}

Result<DjiPisFlowAiAbResult>
DjiPisFlowAiAbHost::stitchAtConfigurationGeneration(
    ConstImageView upper,
    ConstImageView lower,
    std::uint64_t expected_generation,
    bool enable_sun_glare,
    const DjiPisFlowAiAbGammaView* gamma) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAiAB Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(
        upper,
        lower,
        enable_sun_glare,
        gamma,
        true,
        expected_generation);
}

Status DjiPisFlowAiAbHost::resetTemporalState() {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAiAB Host 已被移动且尚未重新初始化");
    }
    return impl_->resetTemporalState();
}

void DjiPisFlowAiAbHost::reset() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

DjiPisFlowAiAbState DjiPisFlowAiAbHost::state() const noexcept {
    return impl_ ? impl_->state() : DjiPisFlowAiAbState::uninitialized;
}

std::uint64_t DjiPisFlowAiAbHost::frameCount() const noexcept {
    return impl_ ? impl_->frameCount() : 0U;
}

std::uint64_t DjiPisFlowAiAbHost::stitchStatus() const noexcept {
    return impl_ ? impl_->stitchStatus() : 0U;
}

std::size_t DjiPisFlowAiAbHost::seamWidth() const noexcept {
    return impl_ ? impl_->seamWidth() : 0U;
}

std::size_t DjiPisFlowAiAbHost::seamHeight() const noexcept {
    return impl_ ? impl_->seamHeight() : 0U;
}

float DjiPisFlowAiAbHost::cropRatioTop() const noexcept {
    return impl_ ? impl_->cropRatioTop() : 1.0F;
}

float DjiPisFlowAiAbHost::cropRatioBottom() const noexcept {
    return impl_ ? impl_->cropRatioBottom() : 1.0F;
}

bool DjiPisFlowAiAbHost::sunGlareLowLevel() const noexcept {
    return impl_ ? impl_->sunGlareLowLevel() : false;
}

std::uint64_t DjiPisFlowAiAbHost::configurationGeneration() const noexcept {
    return impl_ ? impl_->configurationGeneration() : 0U;
}

}  // panostitchkit 命名空间
