#pragma once

// Apple Objective-C 运行期辅助：消息发送、自动释放池与 Metal 结构体镜像。
// 只在 macOS arm64 生效，供本库的 Metal 资源类型与研究 harness 共用。
// 使用无名命名空间，调用处保持非限定名不变。

#include <cstddef>
#include <cstdint>

#include <string>
#include <utility>

#include "panostitchkit/status.hpp"

#if defined(__APPLE__) && defined(__aarch64__)
#include <dlfcn.h>
#endif

namespace panostitchkit {
namespace {

// MTLPixelFormat / MTLTextureUsage 的稳定数值，供 Metal 资源类型与 harness 共用。
constexpr std::uint64_t kPixelFormatRgba8Unorm = 70U;
constexpr std::uint64_t kPixelFormatBgra8Unorm = 80U;
constexpr std::uint64_t kPixelFormatRgba16Float = 115U;
constexpr std::uint64_t kPixelFormatRgba32Float = 125U;
constexpr std::uint64_t kTextureUsageReadWriteRender = 7U;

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

#endif

}  // 无名命名空间
}  // namespace panostitchkit
