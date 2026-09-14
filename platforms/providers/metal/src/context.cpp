#include "pano/platforms/metal/context.hpp"

#include <map>
#include <mutex>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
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
    // 名字 → (库对象, AIR 字节的指纹)。指纹用来挡住"同名不同数据"。
    struct Library {
        void* object = nullptr;
        std::size_t fingerprint = 0;
    };
    std::map<std::string, Library> libraries;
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
        for (auto& entry : libraries) {
            if (entry.second.object != nullptr) {
                runtime.send<void>(entry.second.object, "release");
            }
        }
        libraries.clear();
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

Status MetalContext::initialize(const std::string& shaderSource, bool fastMath) {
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
    const Status setup = [this, &shaderSource, fastMath]() -> Status {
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
        if (!fastMath) runtime.send<void>(options.get(), "setFastMathEnabled:", false);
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

namespace {

std::size_t fingerprintOf(std::span<const std::byte> bytes) noexcept {
    std::size_t hash = 14695981039346656037ULL;
    for (const std::byte value : bytes) {
        hash = (hash ^ static_cast<unsigned char>(value)) * 1099511628211ULL;
    }
    return hash;
}

}  // namespace

Status MetalContext::addLibraryFromData(const std::string& name,
                                        std::span<const std::byte> air) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->state != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 上下文尚未就绪");
    }
    if (air.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "着色器库 " + name + " 的 AIR 数据为空");
    }
    const std::size_t fingerprint = fingerprintOf(air);
    if (const auto existing = state_->libraries.find(name);
        existing != state_->libraries.end()) {
        // 同名但数据不同：静默返回旧的那个会让调用方拿到完全不相干的函数。
        if (existing->second.fingerprint != fingerprint) {
            return makeError(domain::platform, ErrorCode::resourceMismatch,
                             "着色器库名字 " + name + " 已被另一份 AIR 占用");
        }
        return success();
    }

    AutoreleasePool pool(state_->runtime);
    const ObjcRuntime& runtime = state_->runtime;
    // dispatch_data_create 是 C 接口，不是 Objective-C——可以直接调用，
    // 不必再走一次 objc_msgSend。
    dispatch_data_t data = dispatch_data_create(air.data(), air.size(), nullptr,
                                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (data == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法为 AIR 数据创建 dispatch_data");
    }
    void* error = nullptr;
    void* library = runtime.send<void*>(state_->device,
                                        "newLibraryWithData:error:", data, &error);
    dispatch_release(data);
    if (library == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "无法从 AIR 数据创建着色器库 " + name + "：" +
                             errorDescription(runtime, error));
    }
    state_->libraries.emplace(name, State::Library{library, fingerprint});
    return success();
}

std::vector<std::string> MetalContext::libraryNames() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    std::vector<std::string> names;
    names.reserve(state_->libraries.size());
    for (const auto& entry : state_->libraries) names.push_back(entry.first);
    return names;
}

Result<void*> MetalContext::renderPipeline(const RenderPipelineRequest& request) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->state != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 上下文尚未就绪");
    }
    if (request.colorFormats.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "渲染管线 " + request.cacheName + " 没有 color attachment");
    }
    const auto cached = state_->pipelines.find(request.cacheName);
    if (cached != state_->pipelines.end()) return cached->second;

    void* library = state_->library;
    if (!request.libraryName.empty()) {
        const auto found = state_->libraries.find(request.libraryName);
        if (found == state_->libraries.end()) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "没有名为 " + request.libraryName + " 的着色器库");
        }
        library = found->second.object;
    }
    if (library == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "渲染管线 " + request.cacheName + " 没有可用的着色器库");
    }

    AutoreleasePool pool(state_->runtime);
    const ObjcRuntime& runtime = state_->runtime;
    void* stringClass = runtime.objectClass("NSString");
    void* descriptorClass = runtime.objectClass("MTLRenderPipelineDescriptor");
    if (stringClass == nullptr || descriptorClass == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Metal 运行期缺少 NSString 或 MTLRenderPipelineDescriptor");
    }
    const auto functionFor = [&](const std::string& name) {
        void* nameString = runtime.send<void*>(stringClass, "stringWithUTF8String:",
                                               name.c_str());
        return runtime.send<void*>(library, "newFunctionWithName:", nameString);
    };
    RetainedMetalObject vertex(runtime);
    RetainedMetalObject fragment(runtime);
    RetainedMetalObject descriptor(runtime);
    vertex.reset(functionFor(request.vertexFunction));
    fragment.reset(functionFor(request.fragmentFunction));
    descriptor.reset(runtime.send<void*>(
        runtime.send<void*>(descriptorClass, "alloc"), "init"));
    if (vertex.get() == nullptr || fragment.get() == nullptr ||
        descriptor.get() == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "着色器库里没有 " + request.vertexFunction + " 或 " +
                             request.fragmentFunction);
    }
    runtime.send<void>(descriptor.get(), "setVertexFunction:", vertex.get());
    runtime.send<void>(descriptor.get(), "setFragmentFunction:", fragment.get());
    void* attachments = runtime.send<void*>(descriptor.get(), "colorAttachments");
    for (std::size_t index = 0; index < request.colorFormats.size(); ++index) {
        void* attachment = runtime.send<void*>(
            attachments, "objectAtIndexedSubscript:", index);
        if (attachment == nullptr) {
            return makeError(domain::platform, ErrorCode::internalError,
                             "取不到 color attachment " + std::to_string(index));
        }
        runtime.send<void>(attachment, "setPixelFormat:",
                           request.colorFormats[index]);
    }
    void* error = nullptr;
    void* pipeline = runtime.send<void*>(
        state_->device, "newRenderPipelineStateWithDescriptor:error:",
        descriptor.get(), &error);
    if (pipeline == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "创建渲染管线 " + request.cacheName + " 失败：" +
                             errorDescription(runtime, error));
    }
    state_->pipelines.emplace(request.cacheName, pipeline);
    return pipeline;
}

Result<void*> MetalContext::computePipeline(const std::string& functionName) {
    return computePipeline(functionName, {});
}
Result<void*> MetalContext::computePipeline(const std::string& functionName, const std::string& libraryName) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->state != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "Metal 上下文尚未就绪");
    }
    void* library=state_->library;
    if(!libraryName.empty()) {
        auto found=state_->libraries.find(libraryName);
        if(found==state_->libraries.end())return makeError(domain::platform,ErrorCode::unsupported,"Unknown Metal library "+libraryName);
        library=found->second.object;
    }
    const std::string key=libraryName.empty()?functionName:libraryName+"::"+functionName;
    const auto cached = state_->pipelines.find(key);
    if (cached != state_->pipelines.end()) return cached->second;

    AutoreleasePool pool(state_->runtime);
    const ObjcRuntime& runtime = state_->runtime;
    void* stringClass = runtime.objectClass("NSString");
    void* name = runtime.send<void*>(stringClass, "stringWithUTF8String:",
                                     functionName.c_str());
    RetainedMetalObject function(runtime);
    function.reset(runtime.send<void*>(library,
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
    state_->pipelines.emplace(key, pipeline);
    return pipeline;
}

#else

Status MetalContext::initialize(const std::string&, bool) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->state = ContextState::failed;
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<void*> MetalContext::computePipeline(const std::string&, const std::string&) {
    return makeError(domain::platform,ErrorCode::unsupported,"Metal only available on Apple");
}
Result<void*> MetalContext::computePipeline(const std::string&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Status MetalContext::addLibraryFromData(const std::string&,
                                       std::span<const std::byte>) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

std::vector<std::string> MetalContext::libraryNames() const { return {}; }

Result<void*> MetalContext::renderPipeline(const RenderPipelineRequest&) {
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
