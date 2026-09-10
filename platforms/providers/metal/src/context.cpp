#include "pano/platforms/metal/context.hpp"

#include <map>
#include <mutex>

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace pano::platforms::metal {

struct MetalContext::State {
    mutable std::mutex mutex;
    ObjcRuntime runtime;
    void* foundationHandle = nullptr;
    void* metalHandle = nullptr;
    void* device = nullptr;
    void* commandQueue = nullptr;
    void* library = nullptr;
    std::string deviceName;
    std::map<std::string, void*> pipelines;
    ContextState state = ContextState::idle;

    void releaseUnlocked() noexcept {
        // 顺序是硬性的：Metal 对象必须在 dlclose 之前释放，否则它们的
        // release 会调进已经卸载的镜像。
        for (auto& entry : pipelines) {
            if (entry.second != nullptr) {
                runtime.send<void>(entry.second, "release");
            }
        }
        pipelines.clear();
        for (void** object : {&library, &commandQueue, &device}) {
            if (*object != nullptr) {
                runtime.send<void>(*object, "release");
                *object = nullptr;
            }
        }
        deviceName.clear();
#if defined(__APPLE__)
        if (metalHandle != nullptr) {
            dlclose(metalHandle);
            metalHandle = nullptr;
        }
        if (foundationHandle != nullptr) {
            dlclose(foundationHandle);
            foundationHandle = nullptr;
        }
#endif
        state = ContextState::idle;
    }
};

MetalContext::MetalContext() : state_(std::make_unique<State>()) {}
MetalContext::~MetalContext() { reset(); }
MetalContext::MetalContext(MetalContext&&) noexcept = default;
MetalContext& MetalContext::operator=(MetalContext&&) noexcept = default;

#if defined(__APPLE__)

Status MetalContext::initialize(const std::string& shaderSource) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->state == ContextState::ready) return success();
    state_->releaseUnlocked();

    state_->foundationHandle = dlopen(
        "/System/Library/Frameworks/Foundation.framework/Versions/C/"
        "Foundation",
        RTLD_NOW | RTLD_LOCAL);
    if (state_->foundationHandle == nullptr) {
        state_->state = ContextState::failed;
        return dynamicLibraryError("Foundation.framework");
    }
    state_->metalHandle = dlopen(
        "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
        RTLD_NOW | RTLD_LOCAL);
    if (state_->metalHandle == nullptr) {
        state_->state = ContextState::failed;
        return dynamicLibraryError("Metal.framework");
    }
    if (Status status = state_->runtime.resolve(state_->metalHandle);
        !status) {
        state_->state = ContextState::failed;
        return status;
    }

    // Metal 对象都在这个 lambda 里创建，让 autorelease pool 与局部对象在
    // 下面的错误清理之前析构——先 dlclose 会让它们的 release 失去 ABI。
    const Status setup = [this, &shaderSource]() -> Status {
        AutoreleasePool pool(state_->runtime);
        const ObjcRuntime& runtime = state_->runtime;

        state_->device = runtime.createDevice();
        if (state_->device == nullptr) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "系统没有可用的 Metal 设备");
        }
        state_->commandQueue = runtime.send<void*>(state_->device,
                                                   "newCommandQueue");
        if (state_->commandQueue == nullptr) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "Metal 设备无法创建 command queue");
        }
        state_->deviceName = objectiveCString(
            runtime, runtime.send<void*>(state_->device, "name"));

        if (shaderSource.empty()) return success();

        void* stringClass = runtime.objectClass("NSString");
        void* optionsClass = runtime.objectClass("MTLCompileOptions");
        if (stringClass == nullptr || optionsClass == nullptr) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "Metal 运行期缺少 NSString 或 MTLCompileOptions");
        }
        void* source = runtime.send<void*>(stringClass,
                                           "stringWithUTF8String:",
                                           shaderSource.c_str());
        void* allocated = runtime.send<void*>(optionsClass, "alloc");
        RetainedMetalObject options(runtime);
        options.reset(runtime.send<void*>(allocated, "init"));
        void* error = nullptr;
        state_->library = runtime.send<void*>(
            state_->device, "newLibraryWithSource:options:error:", source,
            options.get(), &error);
        if (state_->library == nullptr) {
            return makeError(domain::platform, ErrorCode::internalError,
                             "Metal 着色器编译失败：" +
                                 errorDescription(runtime, error));
        }
        return success();
    }();

    if (!setup) {
        state_->releaseUnlocked();
        state_->state = ContextState::failed;
        return setup;
    }
    state_->state = ContextState::ready;
    return success();
}

Result<void*> MetalContext::computePipeline(const std::string& functionName) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->state != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 上下文尚未就绪");
    }
    const auto cached = state_->pipelines.find(functionName);
    if (cached != state_->pipelines.end()) return cached->second;

    AutoreleasePool pool(state_->runtime);
    const ObjcRuntime& runtime = state_->runtime;
    void* stringClass = runtime.objectClass("NSString");
    void* name = runtime.send<void*>(stringClass, "stringWithUTF8String:",
                                     functionName.c_str());
    RetainedMetalObject function(runtime);
    function.reset(runtime.send<void*>(state_->library,
                                       "newFunctionWithName:", name));
    if (function.get() == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "着色器库里没有函数 " + functionName);
    }
    void* error = nullptr;
    void* pipeline = runtime.send<void*>(
        state_->device, "newComputePipelineStateWithFunction:error:",
        function.get(), &error);
    if (pipeline == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "创建计算管线失败：" +
                             errorDescription(runtime, error));
    }
    state_->pipelines.emplace(functionName, pipeline);
    return pipeline;
}

#else

Status MetalContext::initialize(const std::string&) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->state = ContextState::failed;
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<void*> MetalContext::computePipeline(const std::string&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

void MetalContext::reset() noexcept {
    if (state_ == nullptr) return;
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->releaseUnlocked();
}

ContextState MetalContext::state() const noexcept {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->state;
}

std::string MetalContext::deviceName() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->deviceName;
}

const ObjcRuntime& MetalContext::runtime() const noexcept {
    return state_->runtime;
}
void* MetalContext::device() const noexcept { return state_->device; }
void* MetalContext::commandQueue() const noexcept {
    return state_->commandQueue;
}
void* MetalContext::library() const noexcept { return state_->library; }

std::size_t MetalContext::cachedPipelineCount() const noexcept {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->pipelines.size();
}

}  // namespace pano::platforms::metal
