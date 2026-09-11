#include "pano/platforms/gles/fence.hpp"

#include <cerrno>
#include <mutex>
#include <utility>

#include "pano/platforms/gles/gl_api.hpp"

#if defined(__linux__) || defined(__APPLE__)
#include <poll.h>
#include <unistd.h>
#endif

namespace pano::platforms::gles {
namespace {

// EGL_KHR_fence_sync / EGL_ANDROID_native_fence_sync 的常量。
//
// **写出来而不是引 EGL 头**：这个 provider 的公开头不引 Khronos 头（那样它在
// macOS 上也能编译），扩展常量同理。
constexpr EglEnum kSyncNativeFenceAndroid = 0x3144;
constexpr EglInt kNoNativeFenceFdAndroid = -1;

using EglSyncCreate = void* (*)(EglDisplay, EglEnum, const EglInt*);
using EglSyncDestroy = EglBoolean (*)(EglDisplay, void*);
using EglSyncDupFd = EglInt (*)(EglDisplay, void*);

struct FenceEntryPoints {
    EglSyncCreate create = nullptr;
    EglSyncDestroy destroy = nullptr;
    EglSyncDupFd dup = nullptr;

    bool complete() const noexcept {
        return create != nullptr && destroy != nullptr && dup != nullptr;
    }
};

FenceEntryPoints resolve(const GlApi& api) {
    FenceEntryPoints points;
    points.create =
        reinterpret_cast<EglSyncCreate>(api.procAddress("eglCreateSyncKHR"));
    points.destroy =
        reinterpret_cast<EglSyncDestroy>(api.procAddress("eglDestroySyncKHR"));
    points.dup = reinterpret_cast<EglSyncDupFd>(
        api.procAddress("eglDupNativeFenceFDANDROID"));
    return points;
}

// 一个由 sync_file fd 承载的完成信号。
//
// fd 是**独占**的：`eglDupNativeFenceFDANDROID` 给的是一个复制品，它在原 EGLSync
// 被销毁之后、甚至在这个 GL 上下文被销毁之后仍然有效，也可以从任何线程 poll。
// 这正是它比"持有 EGLSync"好的地方——EGLSync 绑在上下文上。
class FenceCompletion final : public CompletionSource {
public:
    explicit FenceCompletion(int descriptor) noexcept : fd_(descriptor) {}

    ~FenceCompletion() override {
#if defined(__linux__) || defined(__APPLE__)
        {
            // 析构前把它等完。**不等就关 fd** 会让内核那一侧的等待者提前醒，
            // 而这一侧已经没人知道结果了。
            std::lock_guard<std::mutex> lock(mutex_);
            (void)pollLocked(-1);
        }
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    CompletionState state() const noexcept override {
        // **不阻塞。** 查询状态的人可能在决定"要不要等"，让查询本身阻塞会把
        // 那个决定变成一次等待。
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return CompletionState::pending;
        if (!pollLocked(0)) return CompletionState::pending;
        return failed_ ? CompletionState::failed : CompletionState::ready;
    }

    Status wait() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        (void)pollLocked(-1);
        if (!failed_) return success();
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "GPU 的原生 fence 报告失败");
    }

    const Error* error() const noexcept override {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock() || !done_ || !failed_) return nullptr;
        return &failure_;
    }

private:
    // 返回"是否已经进入终态"。timeout 为 0 时不阻塞，-1 时阻塞到底。
    bool pollLocked(int timeout) const {
#if defined(__linux__) || defined(__APPLE__)
        if (done_) return true;
        if (fd_ < 0) {
            done_ = true;
            failed_ = true;
            return true;
        }
        pollfd descriptor{fd_, POLLIN, 0};
        int result = 0;
        for (;;) {
            result = ::poll(&descriptor, 1, timeout);
            if (result >= 0) break;
            if (errno == EINTR) continue;
            // **系统调用失败不是"GPU 完成了"的证据。** 非阻塞查询就说"还没
            // 到"；阻塞路径上歇一下再试（内核 ENOMEM 是可以恢复的）。
            if (timeout == 0) return false;
            ::usleep(1000);
        }
        if (result == 0) return false;
        done_ = true;
        failed_ = (descriptor.revents & (POLLERR | POLLNVAL | POLLHUP)) != 0 ||
            (descriptor.revents & POLLIN) == 0;
        if (failed_) {
            failure_ = makeError(domain::platform, ErrorCode::deviceLost,
                                 "GPU 的原生 fence 报告失败");
        }
        return true;
#else
        (void)timeout;
        done_ = true;
        failed_ = true;
        return true;
#endif
    }

    int fd_ = -1;
    mutable std::mutex mutex_;
    mutable bool done_ = false;
    mutable bool failed_ = false;
    mutable Error failure_ =
        makeError(domain::platform, ErrorCode::deviceLost, "未初始化");
};

}  // namespace

bool fenceSupported(const GlApi& api, EglDisplay display) noexcept {
    if (!api.loaded() || display == nullptr) return false;
    return resolve(api).complete();
}

Result<Completion> publishFence(const GlApi& api, EglDisplay display) {
    if (!api.loaded()) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "GL 入口表还没加载");
    }
    const FenceEntryPoints points = resolve(api);
    if (!points.complete() || display == nullptr) {
        // 没有原生 fence 这条路。**退到 glFinish**：它是阻塞完成，所以之后的
        // "立即就绪"是真的，只是等待发生在 CPU 上。
        if (api.glFinish == nullptr) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "既没有原生 fence 也没有 glFinish");
        }
        api.glFinish();
        return immediateCompletion();
    }

    void* sync = points.create(display, kSyncNativeFenceAndroid, nullptr);
    if (sync == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "建不出原生 fence");
    }
    // **必须 flush 才能拿到 fd。** 扩展要求 fence 已经进了命令流；不 flush 时
    // `eglDupNativeFenceFDANDROID` 返回 -1，而那看起来像"这台机器不支持"。
    if (api.glFlush != nullptr) api.glFlush();
    const EglInt descriptor = points.dup(display, sync);
    // EGLSync 本身不再需要：fd 是独占的复制品，它比这个上下文活得更久。
    (void)points.destroy(display, sync);
    if (descriptor == kNoNativeFenceFdAndroid) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "取不到原生 fence 的文件描述符");
    }
    return Completion{std::make_shared<FenceCompletion>(descriptor)};
}

}  // namespace pano::platforms::gles
