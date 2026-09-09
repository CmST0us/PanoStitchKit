#pragma once
#include "panostitchkit/dma_buf_image.hpp"
#include <cerrno>
#include <mutex>
#include <poll.h>
#include <unistd.h>
#include <vector>

namespace panostitchkit::internal {
// No EGL objects/function pointers escape the owning context. The duplicated
// sync_file fd works from any thread, even after session reset/destruction.
class NativeDmaCompletion final : public DmaBufCompletion {
    int fd_ = -1;
    mutable std::mutex mutex_;
    mutable bool done_ = false;
    mutable bool failed_ = false;
    mutable std::vector<std::shared_ptr<void>> leases_;
    bool pollLocked(int timeout) const {
        if(done_)return true;
        pollfd descriptor{fd_,POLLIN,0};
        int result;
        for(;;){
            result=::poll(&descriptor,1,timeout);
            if(result>=0)break;
            if(errno==EINTR)continue;
            // A failed poll syscall is not evidence of GPU completion. Keep
            // leases and retry on the blocking path (e.g. kernel ENOMEM).
            if(timeout==0)return false;
            ::usleep(1000);
        }
        if(result==0)return false;
        done_=true;
        failed_=(descriptor.revents&(POLLERR|POLLNVAL|POLLHUP)) ||
            !(descriptor.revents&POLLIN);
        // A sync_file error means its jobs have completed unsuccessfully.
        // fd_ is exclusively owned here, so it cannot be concurrently closed.
        leases_.clear();
        return true;
    }
public:
    NativeDmaCompletion(int fd,std::vector<std::shared_ptr<void>> leases)
        :fd_(fd),leases_(std::move(leases)){}
    ~NativeDmaCompletion() override {
        {std::lock_guard<std::mutex> lock(mutex_);pollLocked(-1);}
        if(fd_>=0)::close(fd_);
    }
    Status wait() const override {
        std::lock_guard<std::mutex> lock(mutex_);pollLocked(-1);
        return failed_ ? Status::error(ErrorCode::io_error,"GPU native fence failed") : Status::success();
    }
    bool ready() const {
        std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
        return lock.owns_lock() && pollLocked(0);
    }
};
}
