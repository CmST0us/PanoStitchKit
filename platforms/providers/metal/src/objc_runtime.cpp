#include "pano/platforms/metal/objc_runtime.hpp"

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace pano::platforms::metal {

#if defined(__APPLE__)

Status ObjcRuntime::resolve(void* metalHandle) {
    getClass_ = reinterpret_cast<GetClass>(dlsym(RTLD_DEFAULT,
                                                 "objc_getClass"));
    registerSelector_ = reinterpret_cast<RegisterSelector>(
        dlsym(RTLD_DEFAULT, "sel_registerName"));
    messageSend_ = reinterpret_cast<MessageSend>(dlsym(RTLD_DEFAULT,
                                                       "objc_msgSend"));
    createDevice_ = reinterpret_cast<CreateDevice>(
        dlsym(metalHandle, "MTLCreateSystemDefaultDevice"));
    if (getClass_ == nullptr || registerSelector_ == nullptr ||
        messageSend_ == nullptr || createDevice_ == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "当前进程无法解析 Objective-C / Metal 的运行期 ABI");
    }
    return success();
}

void* ObjcRuntime::objectClass(const char* name) const noexcept {
    return getClass_ != nullptr ? getClass_(name) : nullptr;
}

void* ObjcRuntime::selector(const char* name) const noexcept {
    return registerSelector_ != nullptr ? registerSelector_(name) : nullptr;
}

void* ObjcRuntime::createDevice() const noexcept {
    return createDevice_ != nullptr ? createDevice_() : nullptr;
}

Error dynamicLibraryError(const char* label) {
    const char* detail = dlerror();
    return makeError(
        domain::platform, ErrorCode::unsupported,
        std::string("无法加载 ") + label + "：" +
            (detail != nullptr ? detail : "未知的 dyld 错误"));
}

#else

// 非 Apple 平台上这个 provider 不会被构建进产品；保留可编译的桩，
// 让中立模块的构建不需要为它加条件分支。
Status ObjcRuntime::resolve(void*) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}
void* ObjcRuntime::objectClass(const char*) const noexcept { return nullptr; }
void* ObjcRuntime::selector(const char*) const noexcept { return nullptr; }
void* ObjcRuntime::createDevice() const noexcept { return nullptr; }

Error dynamicLibraryError(const char* label) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     std::string("无法加载 ") + label + "：本平台没有 Metal");
}

#endif

AutoreleasePool::AutoreleasePool(const ObjcRuntime& runtime)
    : runtime_(runtime) {
    void* poolClass = runtime_.objectClass("NSAutoreleasePool");
    if (poolClass != nullptr) {
        void* allocated = runtime_.send<void*>(poolClass, "alloc");
        pool_ = runtime_.send<void*>(allocated, "init");
    }
}

AutoreleasePool::~AutoreleasePool() {
    if (pool_ != nullptr) runtime_.send<void>(pool_, "release");
}

void RetainedMetalObject::reset(void* object) noexcept {
    if (object_ != nullptr) runtime_.send<void>(object_, "release");
    object_ = object;
}

void* RetainedMetalObject::release() noexcept {
    void* object = object_;
    object_ = nullptr;
    return object;
}

std::string objectiveCString(const ObjcRuntime& runtime, void* stringObject) {
    if (stringObject == nullptr) return {};
    const char* utf8 = runtime.send<const char*>(stringObject, "UTF8String");
    return utf8 != nullptr ? std::string(utf8) : std::string{};
}

std::string errorDescription(const ObjcRuntime& runtime, void* error) {
    if (error == nullptr) return "Metal 没有返回详细错误";
    void* description = runtime.send<void*>(error, "localizedDescription");
    const std::string text = objectiveCString(runtime, description);
    return text.empty() ? "Metal 没有返回可读的错误描述" : text;
}

}  // namespace pano::platforms::metal
