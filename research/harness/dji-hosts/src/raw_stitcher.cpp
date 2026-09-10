#include "panostitchkit/harness/raw_stitcher.hpp"

#include "panostitchkit/dji_studio_resources.hpp"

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

Status DjiRawRgba16UintView::validate() const {
    constexpr std::size_t kBytesPerPixel = 8U;
    if (data == nullptr || width == 0U || height == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RawStitcher RGBA16Uint 视图缺少数据或尺寸为空");
    }
    if (width > std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
        return Status::error(ErrorCode::out_of_bounds,
                             "RawStitcher RGBA16Uint 紧密行宽计算溢出");
    }
    const std::size_t tight_row = width * kBytesPerPixel;
    if (row_stride < tight_row ||
        (row_stride % alignof(std::uint16_t)) != 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RawStitcher RGBA16Uint 行跨度必须容纳四个 16 位通道并按 16 位对齐");
    }
    if (height > 1U &&
        row_stride >
            (std::numeric_limits<std::size_t>::max() - tight_row) /
                (height - 1U)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "RawStitcher RGBA16Uint 末行地址计算溢出");
    }
    return Status::success();
}

namespace {

// setup 字段与 line-match ROI 的几何契约完全由 DJI 的 32 位结构体定义决定，
// 不依赖 Metal/Objective-C runtime，因此在所有平台上都必须给出同一诊断。
Status validateDimensionsAndProduct(const DjiRawStitcherOptions& options) {
    const auto fits_i32 = [](std::size_t value) {
        return value != 0U &&
               value <= static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max());
    };
    if (!fits_i32(options.srgb_seam_width) ||
        !fits_i32(options.srgb_seam_height) ||
        !fits_i32(options.raw_seam_width) ||
        !fits_i32(options.raw_seam_height)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RawStitcher 的 sRGB/RAW seam 尺寸必须能由 DJI 32 位 setup 字段表示");
    }
    if (options.product_version != "10.1.0" &&
        options.product_version != "10.2.0") {
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 Raw AI 仅接受产品 10.1.0 或 10.2.0");
    }
    // calcLineMatch 固定截取 sRGB 中央 110 行，并把同一 y 区间应用到 RAW。
    constexpr std::size_t kLineMatchHeight = 110U;
    if (options.srgb_seam_height < kLineMatchHeight) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RawStitcher sRGB seam 高度必须至少为固定 line-match ROI 的 110 行");
    }
    const std::size_t line_match_y =
        (options.srgb_seam_height - kLineMatchHeight) / 2U;
    if (options.raw_seam_width < options.srgb_seam_width ||
        options.raw_seam_height < line_match_y + kLineMatchHeight) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RawStitcher RAW seam 必须覆盖以 sRGB 几何计算出的 110 行匹配区域");
    }
    constexpr std::size_t kWordsPerPixel = 4U;
    if (options.raw_seam_width >
            std::numeric_limits<std::size_t>::max() / kWordsPerPixel ||
        options.raw_seam_height >
            std::numeric_limits<std::size_t>::max() /
                (options.raw_seam_width * kWordsPerPixel)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "RawStitcher 输出 RGBA16Uint 分配大小溢出");
    }
    return Status::success();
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
constexpr char kRawModelFilename[] = "abc023446689def0.bin";
constexpr char kRawModelSha256[] =
    "19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe";

constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kPixelFormatRgba16Uint = 113U;
constexpr std::uint64_t kTextureUsageReadWriteRender = 7U;
constexpr std::uint64_t kStorageModeShared = 0U;
constexpr std::uint64_t kRawMnnInitOk = UINT64_C(0x10);
constexpr std::uint64_t kRawMnnInitFailed = UINT64_C(0x20);
constexpr std::uint64_t kRawMnnRunOk = UINT64_C(0x40);
constexpr std::uint64_t kRawMnnRunFailed = UINT64_C(0x80);

// 只用于锁定产品二进制与模型资源的小型 SHA-256。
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
        return Status::error(ErrorCode::io_error,
                             "无法读取 RawStitcher 指纹文件: " +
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
                             "读取 RawStitcher 指纹文件失败: " +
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
                             "RawStitcher 资源路径必须是绝对路径: " +
                                 path.string());
    }
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "RawStitcher 必需文件不存在或不是普通文件: " + path.string());
    }
    auto actual = sha256File(path);
    if (!actual) {
        return actual.status();
    }
    if (actual.value() != expected_hash) {
        return Status::error(
            ErrorCode::unsupported,
            "RawStitcher 文件指纹不属于 DJI Studio 1.1.45: " +
                path.string() + "，实际 SHA-256=" + actual.value());
    }
    return Status::success();
}

Status verifyMetallibBelongsToFramework(const DjiRawStitcherPaths& paths) {
    std::error_code error;
    const fs::path dual_binary =
        fs::canonical(fs::path(paths.dual_stitcher_library), error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 RawStitcher DualStitcher 实际路径: " +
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
    const fs::path supplied_metallib =
        fs::canonical(fs::path(paths.default_metallib), error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            "无法解析 RawStitcher default.metallib 实际路径: " +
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

std::atomic<bool> gRawRuntimeHostActive{false};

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
    std::int32_t raw_height;
    std::int32_t raw_width;
    float crop_ratio_top;
    float crop_ratio_bottom;
    std::int32_t field_68;
    std::int32_t padding_6c;
    void* product;
    bool field_78;
    bool sun_glare_low_level;
    bool use_dinfer;
    bool allow_list;
    std::int32_t backend_type;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);
static_assert(offsetof(StitcherSetupInfo, seam_height) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, raw_height) == 0x58U);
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
        std::string("无法加载 RawStitcher ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

#endif

}  // 匿名命名空间

Result<DjiRawStitcherOptions> resolveRawStitcherOptions(
    const DjiRawStitcherOptions& requested) {
    DjiRawStitcherOptions resolved = requested;
    auto model_root =
        resolveDjiStudio1145AiModelRoot(requested.paths.model_root);
    if (!model_root) return model_root.status();
    resolved.paths.model_root = std::move(model_root).value();
    return resolved;
}

Status validateDjiRawStitcher1145Resources(
    const DjiRawStitcherOptions& options) {
    // 几何/产品契约在所有平台上先行判定，让非 macOS arm64 的调用方也能拿到
    // 与产品一致的 invalid_argument/unsupported 诊断，而不是被平台闸门吞掉。
    Status dimensions = validateDimensionsAndProduct(options);
    if (!dimensions) {
        return dimensions;
    }
#if defined(__APPLE__) && defined(__aarch64__)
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
    auto resolved = resolveRawStitcherOptions(options);
    if (!resolved) return resolved.status();
    const fs::path model_root(resolved.value().paths.model_root);
    if (!model_root.is_absolute()) {
        return Status::error(ErrorCode::invalid_argument,
                             "RawStitcher model_root 必须是绝对路径: " +
                                 model_root.string());
    }
    std::error_code error;
    if (!fs::is_directory(model_root, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "RawStitcher model_root 不存在或不是目录: " +
                model_root.string());
    }
    const fs::path model = model_root / kRawModelFilename;
    if (!fs::is_regular_file(model, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            "RawStitcher 兼容模型不存在或不是普通文件: " +
                model.string());
    }
    Status stock_model = verifyFile(model, kRawModelSha256);
    if (!stock_model) {
        return stock_model;
    }
    return Status::error(
        ErrorCode::unsupported,
        "已确认 DJI Studio 1.1.45 原包 Raw 模型的精确指纹，但该 "
        "AES-GCM 封装与 PISFlowAiRaw 固定 XOR(\"101\") 解包路径不兼容；"
        "产品构造器会打印 Invalid model 并终止进程，正式 Host 因此安全拒绝，"
        "且不接受研究派生模型");
#else
    (void)options;
    return Status::error(
        ErrorCode::unsupported,
        "DJI Studio 1.1.45 RawStitcher Host 只支持 macOS arm64");
#endif
}

class DjiRawStitcherHost::Impl {
public:
    ~Impl() { reset(); }

    Status initialize(const DjiRawStitcherOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        Status validation = validateDjiRawStitcher1145Resources(requested);
        if (!validation) {
            state_ = DjiRawStitcherState::initialization_failed;
            return validation;
        }
        bool expected = false;
        if (!gRawRuntimeHostActive.compare_exchange_strong(expected, true)) {
            state_ = DjiRawStitcherState::initialization_failed;
            return Status::error(
                ErrorCode::unsupported,
                "同一进程只允许一个已初始化的 DJI RawStitcher Host");
        }
        owns_runtime_slot_ = true;
        options_ = requested;

        dinfer_handle_ = dlopen(
            options_.paths.dinfer_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (dinfer_handle_ == nullptr) {
            return failInitialize(dlopenError("libdInfer"));
        }
        mnn_handle_ = dlopen(options_.paths.mnn_library.c_str(),
                             RTLD_NOW | RTLD_LOCAL);
        if (mnn_handle_ == nullptr) {
            return failInitialize(dlopenError("libMNN"));
        }
        openmcv_handle_ = dlopen(options_.paths.openmcv_library.c_str(),
                                 RTLD_NOW | RTLD_LOCAL);
        if (openmcv_handle_ == nullptr) {
            return failInitialize(dlopenError("openmcv2"));
        }
        ml_fis_handle_ = dlopen(options_.paths.ml_fis_library.c_str(),
                                RTLD_NOW | RTLD_LOCAL);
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
                "无法为 RawStitcher 创建 Metal command queue"));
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
            string_class,
            "stringWithUTF8String:",
            options_.product_version.c_str());
        if (model_root == nullptr || product == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::invalid_argument,
                "RawStitcher 路径或产品字符串无法转换为 NSString"));
        }

        StitcherSetupInfo setup{};
        setup.device = device_;
        setup.command_queue = command_queue_;
        setup.pixel_format = kPixelFormatBgra8Unorm;
        setup.stitch_method = 2;
        setup.resource_directory = model_root;
        setup.seam_height =
            static_cast<std::int32_t>(options_.srgb_seam_height);
        setup.seam_width =
            static_cast<std::int32_t>(options_.srgb_seam_width);
        setup.raw_height =
            static_cast<std::int32_t>(options_.raw_seam_height);
        setup.raw_width =
            static_cast<std::int32_t>(options_.raw_seam_width);
        setup.crop_ratio_top = 1.645F;
        setup.crop_ratio_bottom = 1.645F;
        setup.product = product;
        setup.use_dinfer = false;

        void* allocated = runtime_.send<void*>(stitcher_class, "alloc");
        stitcher_ = runtime_.send<void*>(
            allocated, "initWithRawStitcherInfo:", &setup);
        if (stitcher_ == nullptr) {
            return failInitialize(Status::error(
                ErrorCode::unsupported,
                "DJI Stitcher initWithRawStitcherInfo: 返回 nil"));
        }
        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        // 仅研究派生模型 oracle 曾到达 0x1010：0x10 是 Raw MNN 成功位，
        // 0x1000 是与当前 Raw 路径无关的聚合分配位。正式原包模型会在上面的
        // preflight 被拒绝，绝不会运行到这里；保留此检查只为锁定 selector ABI。
        if ((stitch_status_ & kRawMnnInitOk) == 0U ||
            (stitch_status_ & kRawMnnInitFailed) != 0U) {
            std::ostringstream stream;
            stream << "DJI RawStitcher MNN 初始化失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            return failInitialize(Status::error(ErrorCode::unsupported,
                                                stream.str()));
        }
        state_ = DjiRawStitcherState::ready;
        return Status::success();
#else
        (void)requested;
        state_ = DjiRawStitcherState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 RawStitcher Host 只支持 macOS arm64");
#endif
    }

    Result<DjiRawStitcherResult> stitch(
        ConstImageView srgb_upper,
        ConstImageView srgb_lower,
        DjiRawRgba16UintView raw_upper,
        DjiRawRgba16UintView raw_lower,
        DjiRawStitcherFrameOptions frame_options) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Host 生命周期状态与平台无关：未成功初始化时所有平台都必须先报
        // invalid_argument，而不是被下面的 macOS arm64 闸门改写成 unsupported。
        if (state_ != DjiRawStitcherState::ready) {
            return Status::error(ErrorCode::invalid_argument,
                                 "RawStitcher Host 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (stitcher_ == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "RawStitcher Host 尚未成功初始化");
        }
        Status first = validateBgra(srgb_upper, "srgb_upper");
        if (!first) {
            return first;
        }
        Status second = validateBgra(srgb_lower, "srgb_lower");
        if (!second) {
            return second;
        }
        Status third = validateRaw(raw_upper, "raw_upper");
        if (!third) {
            return third;
        }
        Status fourth = validateRaw(raw_lower, "raw_lower");
        if (!fourth) {
            return fourth;
        }
        if (!std::isfinite(frame_options.ev_difference)) {
            return Status::error(ErrorCode::invalid_argument,
                                 "RawStitcher ev_difference 必须是有限 float");
        }
        if (frame_options.compensate) {
            if (frame_options.width_divisor <= 0 ||
                frame_options.height_divisor <= 0) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "RawStitcher 补偿分支要求 width_divisor/height_divisor 为正数");
            }
            if (options_.raw_seam_width != 7680U &&
                options_.raw_seam_width != 15360U) {
                return Status::error(
                    ErrorCode::unsupported,
                    "DJI 1.1.45 RAW 补偿 helper 只支持宽度 7680 或 15360");
            }
            const std::size_t width_divisor =
                static_cast<std::size_t>(frame_options.width_divisor);
            const std::size_t height_divisor =
                static_cast<std::size_t>(frame_options.height_divisor);
            if (width_divisor > options_.raw_seam_width ||
                height_divisor > options_.raw_seam_height) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "RawStitcher 补偿分块除数不能大于 RAW seam 对应尺寸");
            }
        }

        AutoreleasePool pool(runtime_);
        void* texture0 = makeTexture(kPixelFormatBgra8Unorm,
                                     srgb_upper.width,
                                     srgb_upper.height,
                                     srgb_upper.data,
                                     srgb_upper.row_stride,
                                     "RawStitcher-srgb-upper");
        if (texture0 == nullptr) {
            return executionError("无法创建 RawStitcher srgb_upper 纹理");
        }
        void* texture1 = makeTexture(kPixelFormatBgra8Unorm,
                                     srgb_lower.width,
                                     srgb_lower.height,
                                     srgb_lower.data,
                                     srgb_lower.row_stride,
                                     "RawStitcher-srgb-lower");
        if (texture1 == nullptr) {
            releaseTextures(texture0, nullptr, nullptr, nullptr);
            return executionError("无法创建 RawStitcher srgb_lower 纹理");
        }
        void* texture2 = makeTexture(kPixelFormatRgba16Uint,
                                     raw_upper.width,
                                     raw_upper.height,
                                     raw_upper.data,
                                     raw_upper.row_stride,
                                     "RawStitcher-raw-upper");
        if (texture2 == nullptr) {
            releaseTextures(texture0, texture1, nullptr, nullptr);
            return executionError("无法创建 RawStitcher raw_upper 纹理");
        }
        void* texture3 = makeTexture(kPixelFormatRgba16Uint,
                                     raw_lower.width,
                                     raw_lower.height,
                                     raw_lower.data,
                                     raw_lower.row_stride,
                                     "RawStitcher-raw-lower");
        if (texture3 == nullptr) {
            releaseTextures(texture0, texture1, texture2, nullptr);
            return executionError("无法创建 RawStitcher raw_lower 纹理");
        }

        using Bool = signed char;
        void* output = runtime_.send<void*>(
            stitcher_,
            "rawStitchSeams:seam1:seam2:seam3:ev_diff:w_div:h_div:"
            "isCompensate:useLSC:",
            texture0,
            texture1,
            texture2,
            texture3,
            frame_options.ev_difference,
            frame_options.width_divisor,
            frame_options.height_divisor,
            static_cast<Bool>(frame_options.compensate ? 1 : 0),
            static_cast<Bool>(frame_options.use_lsc ? 1 : 0));
        if (output == nullptr) {
            releaseTextures(texture0, texture1, texture2, texture3);
            return executionError("DJI rawStitchSeams 返回 nil 纹理");
        }
        Status fence_status = waitForQueue();
        if (!fence_status) {
            releaseTextures(texture0, texture1, texture2, texture3);
            state_ = DjiRawStitcherState::execution_failed;
            return fence_status;
        }

        stitch_status_ = runtime_.send<std::uint64_t>(
            stitcher_, "getStitchStatus");
        if ((stitch_status_ & kRawMnnRunFailed) != 0U ||
            (stitch_status_ & kRawMnnRunOk) == 0U) {
            releaseTextures(texture0, texture1, texture2, texture3);
            std::ostringstream stream;
            stream << "DJI RawStitcher MNN 执行失败，stitch_status=0x"
                   << std::hex << stitch_status_;
            state_ = DjiRawStitcherState::execution_failed;
            return Status::error(ErrorCode::unsupported, stream.str());
        }
        const std::uint64_t output_format =
            runtime_.send<std::uint64_t>(output, "pixelFormat");
        const std::size_t output_width =
            runtime_.send<std::size_t>(output, "width");
        const std::size_t output_height =
            runtime_.send<std::size_t>(output, "height");
        if (output_format != kPixelFormatRgba16Uint ||
            output_width != options_.raw_seam_width ||
            output_height != options_.raw_seam_height) {
            releaseTextures(texture0, texture1, texture2, texture3);
            return executionError(
                "DJI rawStitchSeams 返回值不是 setup RAW 尺寸的 RGBA16Uint");
        }

        DjiRawRgba16UintImage image;
        image.width = output_width;
        image.height = output_height;
        image.row_stride = output_width * 8U;
        image.pixels.resize(output_width * output_height * 4U);
        runtime_.send<void>(output,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            image.pixels.data(),
                            image.row_stride,
                            region2d(output_width, output_height),
                            static_cast<std::size_t>(0));
        releaseTextures(texture0, texture1, texture2, texture3);

        ++frame_count_;
        return DjiRawStitcherResult{
            std::move(image),
            stitch_status_,
            frame_options.compensate,
            false,
        };
#else
        (void)srgb_upper;
        (void)srgb_lower;
        (void)raw_upper;
        (void)raw_lower;
        (void)frame_options;
        return Status::error(
            ErrorCode::unsupported,
            "DJI Studio 1.1.45 RawStitcher Host 只支持 macOS arm64");
#endif
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        resetUnlocked();
    }

    DjiRawStitcherState state() const noexcept {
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

    std::size_t srgbSeamWidth() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.srgb_seam_width;
    }

    std::size_t srgbSeamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.srgb_seam_height;
    }

    std::size_t rawSeamWidth() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.raw_seam_width;
    }

    std::size_t rawSeamHeight() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.raw_seam_height;
    }

    std::string productVersion() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return options_.product_version;
    }

private:
#if defined(__APPLE__) && defined(__aarch64__)
    Status failInitialize(Status status) {
        resetUnlocked();
        state_ = DjiRawStitcherState::initialization_failed;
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
                std::string("RawStitcher ") + name +
                    " 必须是物理 BGRA8，不能把 RGBA8 静默重解释");
        }
        if (view.width != options_.srgb_seam_width ||
            view.height != options_.srgb_seam_height) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("RawStitcher ") + name +
                    " 尺寸必须与初始化的 sRGB seam 完全一致");
        }
        return Status::success();
    }

    Status validateRaw(DjiRawRgba16UintView view, const char* name) const {
        Status valid = view.validate();
        if (!valid) {
            return valid;
        }
        if (view.width != options_.raw_seam_width ||
            view.height != options_.raw_seam_height) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string("RawStitcher ") + name +
                    " 尺寸必须与初始化的 RAW seam 完全一致");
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
        runtime_.send<void>(descriptor,
                            "setUsage:",
                            kTextureUsageReadWriteRender);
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

    Status waitForQueue() {
        void* fence = runtime_.send<void*>(command_queue_, "commandBuffer");
        if (fence == nullptr) {
            return Status::error(ErrorCode::unsupported,
                                 "无法创建 RawStitcher Metal 完成栅栏");
        }
        runtime_.send<void>(fence, "commit");
        runtime_.send<void>(fence, "waitUntilCompleted");
        const std::uint64_t status =
            runtime_.send<std::uint64_t>(fence, "status");
        // MTLCommandBufferStatusError == 5。
        if (status == 5U) {
            return Status::error(ErrorCode::unsupported,
                                 "RawStitcher Metal command buffer 执行失败");
        }
        return Status::success();
    }

    Result<DjiRawStitcherResult> executionError(const char* message) {
        state_ = DjiRawStitcherState::execution_failed;
        return Status::error(ErrorCode::unsupported, message);
    }

    void releaseTextures(void* texture0,
                         void* texture1,
                         void* texture2,
                         void* texture3) {
        if (texture3 != nullptr) {
            runtime_.send<void>(texture3, "release");
        }
        if (texture2 != nullptr) {
            runtime_.send<void>(texture2, "release");
        }
        if (texture1 != nullptr) {
            runtime_.send<void>(texture1, "release");
        }
        if (texture0 != nullptr) {
            runtime_.send<void>(texture0, "release");
        }
    }
#endif

    void resetUnlocked() noexcept {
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
            gRawRuntimeHostActive.store(false);
            owns_runtime_slot_ = false;
        }
#endif
        options_ = {};
        state_ = DjiRawStitcherState::uninitialized;
        frame_count_ = 0U;
        stitch_status_ = 0U;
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
    DjiRawStitcherOptions options_;
    DjiRawStitcherState state_ = DjiRawStitcherState::uninitialized;
    std::uint64_t frame_count_ = 0U;
    std::uint64_t stitch_status_ = 0U;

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

DjiRawStitcherHost::DjiRawStitcherHost() : impl_(std::make_unique<Impl>()) {}
DjiRawStitcherHost::~DjiRawStitcherHost() = default;
DjiRawStitcherHost::DjiRawStitcherHost(DjiRawStitcherHost&&) noexcept =
    default;
DjiRawStitcherHost& DjiRawStitcherHost::operator=(
    DjiRawStitcherHost&&) noexcept = default;

Status DjiRawStitcherHost::initialize(const DjiRawStitcherOptions& options) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->initialize(options);
}

Result<DjiRawStitcherResult> DjiRawStitcherHost::stitch(
    ConstImageView srgb_upper,
    ConstImageView srgb_lower,
    DjiRawRgba16UintView raw_upper,
    DjiRawRgba16UintView raw_lower,
    DjiRawStitcherFrameOptions options) {
    if (!impl_) {
        return Status::error(ErrorCode::invalid_argument,
                             "RawStitcher Host 已被移动且尚未重新初始化");
    }
    return impl_->stitch(
        srgb_upper, srgb_lower, raw_upper, raw_lower, options);
}

void DjiRawStitcherHost::reset() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

DjiRawStitcherState DjiRawStitcherHost::state() const noexcept {
    return impl_ ? impl_->state() : DjiRawStitcherState::uninitialized;
}

std::uint64_t DjiRawStitcherHost::frameCount() const noexcept {
    return impl_ ? impl_->frameCount() : 0U;
}

std::uint64_t DjiRawStitcherHost::stitchStatus() const noexcept {
    return impl_ ? impl_->stitchStatus() : 0U;
}

std::size_t DjiRawStitcherHost::srgbSeamWidth() const noexcept {
    return impl_ ? impl_->srgbSeamWidth() : 0U;
}

std::size_t DjiRawStitcherHost::srgbSeamHeight() const noexcept {
    return impl_ ? impl_->srgbSeamHeight() : 0U;
}

std::size_t DjiRawStitcherHost::rawSeamWidth() const noexcept {
    return impl_ ? impl_->rawSeamWidth() : 0U;
}

std::size_t DjiRawStitcherHost::rawSeamHeight() const noexcept {
    return impl_ ? impl_->rawSeamHeight() : 0U;
}

std::string DjiRawStitcherHost::productVersion() const {
    return impl_ ? impl_->productVersion() : std::string{};
}

bool DjiRawStitcherHost::hasTemporalState() const noexcept {
    return false;
}

}  // panostitchkit 命名空间
