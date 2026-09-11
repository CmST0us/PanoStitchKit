#pragma once

// Metal 的 Objective-C 运行期垫片。
//
// 这里刻意**不**用 Objective-C 语法，而是通过 dlopen + objc_msgSend 调用。
// 理由不是风格：这样 provider 的头文件可以被普通 C++ 翻译单元包含，非
// Apple 平台上整个目录不参与编译也不需要 .mm 后缀的连锁传染。代价是每次
// 消息发送都要自己写返回类型——这正是 send<T>() 存在的原因。
//
// 生存期用 RAII 管：AutoreleasePool 覆盖一段作用域，RetainedMetalObject
// 持有一个显式 retain 的对象。**顺序很重要**——错误清理必须发生在 pool 与
// 局部对象析构之后，否则先 dlclose 掉 Metal/Foundation 会让它们的 release
// 失去 ABI。

#include <cstddef>
#include <string>

#include "pano/core/result.hpp"

namespace pano::platforms::metal {

// Metal 结构体的稳定内存镜像。字段顺序与大小由 ABI 决定，static_assert
// 钉住它们——这些结构按值传给 objc_msgSend，布局错了不会编译报错。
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

struct MtlViewport {
    double originX;
    double originY;
    double width;
    double height;
    double nearZ;
    double farZ;
};

static_assert(sizeof(MtlOrigin) == 3U * sizeof(std::size_t));
static_assert(sizeof(MtlSize) == 3U * sizeof(std::size_t));
static_assert(sizeof(MtlRegion) == 6U * sizeof(std::size_t));
static_assert(sizeof(MtlViewport) == 6U * sizeof(double));

inline MtlRegion region2d(std::size_t width, std::size_t height) noexcept {
    return MtlRegion{{0U, 0U, 0U}, {width, height, 1U}};
}

// MTLPixelFormat / MTLTextureUsage 的稳定数值。用字面量而不是引入 Metal
// 头文件：这个垫片的全部意义就是不依赖那些头文件。
inline constexpr unsigned long long kPixelFormatRgba8Unorm = 70ULL;
inline constexpr unsigned long long kPixelFormatBgra8Unorm = 80ULL;
inline constexpr unsigned long long kPixelFormatBgra8UnormSrgb = 81ULL;
inline constexpr unsigned long long kPixelFormatRgba16Float = 115ULL;
inline constexpr unsigned long long kPixelFormatRg32Float = 105ULL;
inline constexpr unsigned long long kPixelFormatRgba32Float = 125ULL;
inline constexpr unsigned long long kTextureUsageReadWriteRender = 7ULL;

class ObjcRuntime {
public:
    // 解析 Objective-C 与 Metal 的 ABI 入口。metalHandle 来自 dlopen。
    Status resolve(void* metalHandle);

    void* objectClass(const char* name) const noexcept;
    void* selector(const char* name) const noexcept;
    void* createDevice() const noexcept;
    bool resolved() const noexcept { return messageSend_ != nullptr; }

    // 返回类型必须由调用方给出：objc_msgSend 没有类型信息，写错会得到
    // 一个按错误 ABI 解读的寄存器值，而不是编译错误。
    template <typename Return, typename... Args>
    Return send(void* object, const char* name, Args... args) const {
        using Function = Return (*)(void*, void*, Args...);
        const auto function = reinterpret_cast<Function>(messageSend_);
        return function(object, selector(name), args...);
    }

private:
    using GetClass = void* (*)(const char*);
    using RegisterSelector = void* (*)(const char*);
    using MessageSend = void (*)();
    using CreateDevice = void* (*)();

    GetClass getClass_ = nullptr;
    RegisterSelector registerSelector_ = nullptr;
    MessageSend messageSend_ = nullptr;
    CreateDevice createDevice_ = nullptr;
};

// 一段作用域的自动释放池。
class AutoreleasePool {
public:
    explicit AutoreleasePool(const ObjcRuntime& runtime);
    ~AutoreleasePool();

    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    const ObjcRuntime& runtime_;
    void* pool_ = nullptr;
};

// 一个显式持有的 Metal 对象。reset() 释放旧的再接管新的。
class RetainedMetalObject {
public:
    explicit RetainedMetalObject(const ObjcRuntime& runtime) noexcept
        : runtime_(runtime) {}
    ~RetainedMetalObject() { reset(); }

    RetainedMetalObject(const RetainedMetalObject&) = delete;
    RetainedMetalObject& operator=(const RetainedMetalObject&) = delete;

    void reset(void* object = nullptr) noexcept;
    void* get() const noexcept { return object_; }
    void* release() noexcept;

private:
    const ObjcRuntime& runtime_;
    void* object_ = nullptr;
};

// NSString → std::string。空对象返回空串。
std::string objectiveCString(const ObjcRuntime& runtime, void* stringObject);

// NSError 的可读描述。没有错误对象时给出明确的占位文本，而不是空串
// ——空串会让上层报出"失败了但没有原因"。
std::string errorDescription(const ObjcRuntime& runtime, void* error);

// dlopen/dlsym 失败的诊断，带上 dlerror 的原文。
Error dynamicLibraryError(const char* label);

}  // namespace pano::platforms::metal
