#include "pano/platforms/gles/context.hpp"

#include <algorithm>
#include <cctype>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pano::platforms::gles {
namespace {

// EGL_DEFAULT_DISPLAY 是 ((EGLNativeDisplayType)0)。
constexpr EglNativeDisplay kDefaultDisplay = nullptr;

std::string lowered(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::string glString(const GlApi& api, GlEnum name) {
    const GlUbyte* value = api.glGetString(name);
    return value != nullptr ? std::string(reinterpret_cast<const char*>(value))
                            : std::string();
}

}  // namespace

struct GlesContext::State {
    GlApi api;
    ContextState phase = ContextState::idle;
    EglDisplay display = nullptr;
    EglContext context = nullptr;
#if defined(__linux__)
    void* gbmLibrary = nullptr;
    void* gbmDevice = nullptr;
    void (*destroyGbm)(void*) = nullptr;
    int drmFd = -1;
#endif
    DeviceInfo info;
    // 名字 → (program, 源码指纹)。指纹用来挡住"同名不同源"。
    struct Program {
        GlUint object = 0;
        std::size_t fingerprint = 0;
    };
    std::unordered_map<std::string, Program> programs;

    ~State() { release(); }

    void release() noexcept {
        if (api.loaded() && display != nullptr) {
            // GL 对象必须在上下文还 current 的时候删；顺序反了就是泄漏。
            if (context != nullptr) {
                api.eglMakeCurrent(display, nullptr, nullptr, context);
                for (const auto& entry : programs) {
                    if (entry.second.object != 0) api.glDeleteProgram(entry.second.object);
                }
                api.eglMakeCurrent(display, nullptr, nullptr, nullptr);
                api.eglDestroyContext(display, context);
            }
            // display 是进程级共享的，这里只放掉自己这一份引用。eglTerminate
            // 会作用于同一 display 的**所有**使用者，所以不调用它。
#if defined(__linux__)
            // GBM displays instead belong to our unique native device. Destroy
            // EGL before releasing that device, its fd, and the GBM library.
            if (gbmDevice != nullptr) api.eglTerminate(display);
#endif
        }
#if defined(__linux__)
        if (gbmDevice != nullptr) destroyGbm(gbmDevice);
        if (drmFd >= 0) close(drmFd);
        if (gbmLibrary != nullptr) dlclose(gbmLibrary);
        gbmDevice = gbmLibrary = nullptr;
        destroyGbm = nullptr;
        drmFd = -1;
#endif
        programs.clear();
        context = nullptr;
        display = nullptr;
        info = {};
        api.unload();
        phase = ContextState::idle;
    }
};

GlesContext::GlesContext() : state_(std::make_unique<State>()) {}
GlesContext::~GlesContext() = default;
GlesContext::GlesContext(GlesContext&&) noexcept = default;
GlesContext& GlesContext::operator=(GlesContext&&) noexcept = default;

ContextState GlesContext::state() const noexcept { return state_->phase; }
const DeviceInfo& GlesContext::deviceInfo() const noexcept { return state_->info; }
const GlApi& GlesContext::api() const noexcept { return state_->api; }
EglDisplay GlesContext::display() const noexcept { return state_->display; }

void GlesContext::reset() noexcept { state_->release(); }

Status GlesContext::initialize() {
    if (state_->phase == ContextState::ready) return {};
    state_->release();

    if (Status loaded = state_->api.load(); !loaded) {
        state_->phase = ContextState::failed;
        return loaded;
    }
    GlApi& api = state_->api;

    // 依次尝试 surfaceless（Mesa）、EGL device（无 X 的 NVIDIA）与默认显示。
    // 每个候选都要 eglInitialize 成功才算数——拿到一个非空 display 却没能
    // 初始化，后面每一步都会以毫无线索的方式失败。
    auto tryDisplay = [&](EglDisplay candidate) {
        if (candidate == nullptr) return false;
        EglInt major = 0;
        EglInt minor = 0;
        if (api.eglInitialize(candidate, &major, &minor) != kEglTrue) return false;
        state_->display = candidate;
        return true;
    };

    using GetPlatformDisplay = EglDisplay (*)(EglEnum, void*, const EglInt*);
    auto getPlatformDisplay =
        reinterpret_cast<GetPlatformDisplay>(api.procAddress("eglGetPlatformDisplayEXT"));
    if (getPlatformDisplay != nullptr) {
        if (!tryDisplay(getPlatformDisplay(kEglPlatformSurfacelessMesa,
                                           kDefaultDisplay, nullptr))) {
            tryDisplay(getPlatformDisplay(kEglPlatformDeviceExt, kDefaultDisplay,
                                          nullptr));
        }
    }
    if (state_->display == nullptr) tryDisplay(api.eglGetDisplay(kDefaultDisplay));
#if defined(__linux__)
    // Proprietary Mali's headless entry is GBM, not Mesa surfaceless. Load it
    // optionally: portable builds and systems without GBM keep existing paths.
    if (state_->display == nullptr && getPlatformDisplay != nullptr) {
        void* library = dlopen("libgbm.so.1", RTLD_NOW | RTLD_LOCAL);
        auto create = library ? reinterpret_cast<void* (*)(int)>(
                                    dlsym(library, "gbm_create_device")) : nullptr;
        auto destroy = library ? reinterpret_cast<void (*)(void*)>(
                                     dlsym(library, "gbm_device_destroy")) : nullptr;
        if (create && destroy) {
            for (unsigned card = 0; card < 16; ++card) {
                const auto path = "/dev/dri/card" + std::to_string(card);
                const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
                if (fd < 0) continue;
                void* device = create(fd);
                constexpr EglEnum platformGbm = 0x31D7; // EGL_PLATFORM_GBM_KHR
                if (device && tryDisplay(getPlatformDisplay(platformGbm, device, nullptr))) {
                    state_->gbmLibrary = library;
                    state_->gbmDevice = device;
                    state_->destroyGbm = destroy;
                    state_->drmFd = fd;
                    break;
                }
                if (device) destroy(device);
                close(fd);
            }
        }
        if (!state_->gbmDevice && library) dlclose(library);
    }
#endif
    if (state_->display == nullptr) {
        state_->phase = ContextState::failed;
        state_->api.unload();
        return makeError(domain::platform, ErrorCode::unsupported,
                         "没有可用的 EGL display，无法建立无头 GLES 上下文");
    }

    if (api.eglBindAPI(kEglOpenGlEsApi) != kEglTrue) {
        state_->release();
        state_->phase = ContextState::failed;
        return makeError(domain::platform, ErrorCode::unsupported,
                         "当前 EGL 实现不支持 OpenGL ES API");
    }

    EglInt surfaceType = kEglPbufferBit;
#if defined(__linux__)
    // GBM drivers may advertise window-only configs; rendering still uses
    // offscreen FBOs and EGL_KHR_surfaceless_context, never a display window.
    if (state_->gbmDevice) surfaceType = 0x0004; // EGL_WINDOW_BIT
#endif
    const EglInt configAttributes[] = {
        kEglSurfaceType,    surfaceType,
        kEglRenderableType, kEglOpenGlEs3Bit,
        kEglNone,
    };
    EglConfig config = nullptr;
    EglInt configCount = 0;
    if (api.eglChooseConfig(state_->display, configAttributes, &config, 1,
                            &configCount) != kEglTrue ||
        configCount < 1) {
        state_->release();
        state_->phase = ContextState::failed;
        return makeError(domain::platform, ErrorCode::unsupported,
                         "没有可用的 OpenGL ES 3 EGLConfig");
    }

    // compute shader 需要 ES 3.1，不接受降级到 3.0。
    const EglInt contextAttributes[] = {
        kEglContextMajorVersion, 3,
        kEglContextMinorVersion, 1,
        kEglNone,
    };
    state_->context = api.eglCreateContext(state_->display, config, nullptr,
                                           contextAttributes);
    if (state_->context == nullptr) {
        state_->release();
        state_->phase = ContextState::failed;
        return makeError(
            domain::platform, ErrorCode::unsupported,
            "无法创建 OpenGL ES 3.1 上下文；GPU 计算需要 compute shader");
    }

    // phase 要先置 ready，makeCurrent 才肯做事。失败时再退回去。
    state_->phase = ContextState::ready;
    if (Status current = makeCurrent(); !current) {
        state_->release();
        state_->phase = ContextState::failed;
        return current;
    }

    DeviceInfo& info = state_->info;
    info.renderer = glString(api, kGlRenderer);
    info.vendor = glString(api, kGlVendor);
    info.apiVersion = glString(api, kGlVersion);
    GlInt value = 0;
    api.glGetIntegerv(kGlMaxTextureSize, &value);
    info.maxTextureSize = value > 0 ? static_cast<std::size_t>(value) : 0U;
    value = 0;
    api.glGetIntegerv(kGlMaxComputeWorkGroupInvocations, &value);
    info.maxComputeInvocations = value > 0 ? static_cast<std::size_t>(value) : 0U;
    const std::string name = lowered(info.renderer);
    info.softwareRasterizer = name.find("llvmpipe") != std::string::npos ||
                              name.find("softpipe") != std::string::npos ||
                              name.find("swiftshader") != std::string::npos ||
                              name.find("swrast") != std::string::npos;
    return {};
}

Status GlesContext::makeCurrent() {
    if (state_->phase != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 上下文尚未初始化");
    }
    if (state_->api.eglMakeCurrent(state_->display, nullptr, nullptr,
                                   state_->context) != kEglTrue) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "无法把 GLES 上下文切到当前线程");
    }
    return {};
}

namespace {

Result<GlUint> compileShader(const GlApi& api, GlEnum type, const char* source,
                             const std::string& label) {
    const GlUint shader = api.glCreateShader(type);
    if (shader == 0U) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建着色器 " + label);
    }
    api.glShaderSource(shader, 1, &source, nullptr);
    api.glCompileShader(shader);
    GlInt compiled = kGlFalse;
    api.glGetShaderiv(shader, kGlCompileStatus, &compiled);
    if (compiled != static_cast<GlInt>(kGlTrue)) {
        GlInt length = 0;
        api.glGetShaderiv(shader, kGlInfoLogLength, &length);
        std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
        api.glGetShaderInfoLog(shader, length, nullptr, log.data());
        api.glDeleteShader(shader);
        // 编译器的原话要带出去。丢掉它等于让调用方对着一行"编译失败"猜。
        return makeError(domain::platform, ErrorCode::ioError,
                         "着色器 " + label + " 编译失败: " + log.c_str());
    }
    return shader;
}

Result<GlUint> linkProgram(const GlApi& api, const std::vector<GlUint>& shaders,
                           const std::string& label) {
    const GlUint program = api.glCreateProgram();
    if (program == 0U) {
        for (const GlUint shader : shaders) api.glDeleteShader(shader);
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 program " + label);
    }
    for (const GlUint shader : shaders) api.glAttachShader(program, shader);
    api.glLinkProgram(program);
    // attach 之后就能删：program 持有引用，链接完成后 shader 对象不再需要。
    for (const GlUint shader : shaders) api.glDeleteShader(shader);
    GlInt linked = kGlFalse;
    api.glGetProgramiv(program, kGlLinkStatus, &linked);
    if (linked != static_cast<GlInt>(kGlTrue)) {
        GlInt length = 0;
        api.glGetProgramiv(program, kGlInfoLogLength, &length);
        std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
        api.glGetProgramInfoLog(program, length, nullptr, log.data());
        api.glDeleteProgram(program);
        return makeError(domain::platform, ErrorCode::ioError,
                         "program " + label + " 链接失败: " + log.c_str());
    }
    return program;
}

std::size_t fingerprintOf(std::initializer_list<const char*> sources) {
    std::size_t hash = 14695981039346656037ULL;
    for (const char* source : sources) {
        for (const char* c = source; c != nullptr && *c != '\0'; ++c) {
            hash = (hash ^ static_cast<unsigned char>(*c)) * 1099511628211ULL;
        }
        hash = (hash ^ 0xFFU) * 1099511628211ULL;
    }
    return hash;
}

}  // namespace

Result<GlUint> GlesContext::cachedProgram(const std::string& name) const {
    const auto found = state_->programs.find(name);
    if (found == state_->programs.end()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "没有名为 " + name + " 的 GLES program");
    }
    return found->second.object;
}

std::size_t GlesContext::cachedProgramCount() const noexcept {
    return state_->programs.size();
}

Result<GlUint> GlesContext::computeProgram(const std::string& name,
                                           const char* source) {
    if (state_->phase != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 上下文尚未初始化");
    }
    if (source == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "compute program " + name + " 的源码为空");
    }
    const std::size_t fingerprint = fingerprintOf({source});
    if (const auto found = state_->programs.find(name);
        found != state_->programs.end()) {
        // 同名但源码不同：多半是名字撞了，而不是有意替换。静默返回旧的那个
        // 会让调用方拿到一个完全不相干的 program。
        if (found->second.fingerprint != fingerprint) {
            return makeError(domain::platform, ErrorCode::resourceMismatch,
                             "program 名字 " + name + " 已被另一份源码占用");
        }
        return found->second.object;
    }
    auto shader = compileShader(state_->api, kGlComputeShader, source, name);
    if (!shader) return std::move(shader).error();
    auto program = linkProgram(state_->api, {shader.value()}, name);
    if (!program) return std::move(program).error();
    state_->programs.emplace(name, State::Program{program.value(), fingerprint});
    return program.value();
}

Result<GlUint> GlesContext::renderProgram(const std::string& name,
                                          const char* vertexSource,
                                          const char* fragmentSource) {
    if (state_->phase != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 上下文尚未初始化");
    }
    if (vertexSource == nullptr || fragmentSource == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "render program " + name + " 缺少顶点或片元源码");
    }
    const std::size_t fingerprint = fingerprintOf({vertexSource, fragmentSource});
    if (const auto found = state_->programs.find(name);
        found != state_->programs.end()) {
        if (found->second.fingerprint != fingerprint) {
            return makeError(domain::platform, ErrorCode::resourceMismatch,
                             "program 名字 " + name + " 已被另一份源码占用");
        }
        return found->second.object;
    }
    auto vertex = compileShader(state_->api, kGlVertexShader, vertexSource,
                                name + ".vertex");
    if (!vertex) return std::move(vertex).error();
    auto fragment = compileShader(state_->api, kGlFragmentShader, fragmentSource,
                                  name + ".fragment");
    if (!fragment) {
        state_->api.glDeleteShader(vertex.value());
        return std::move(fragment).error();
    }
    auto program =
        linkProgram(state_->api, {vertex.value(), fragment.value()}, name);
    if (!program) return std::move(program).error();
    state_->programs.emplace(name, State::Program{program.value(), fingerprint});
    return program.value();
}

}  // namespace pano::platforms::gles
