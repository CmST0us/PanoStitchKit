#include "ml_fis_runtime_lease.hpp"

#include <mutex>
#include <string>

namespace panostitchkit::internal {
namespace {

struct MlFisRuntimeLeaseState {
    std::mutex mutex;
    bool occupied = false;
    std::string owner;
};

MlFisRuntimeLeaseState& sharedLeaseState() {
    // 租约可能被进程级静态 Host 持有，因此状态本身需要存活到静态析构之后。
    // 这里有意保留一个进程生命周期对象，避免静态析构顺序导致 release() 访问失效状态。
    static MlFisRuntimeLeaseState* state = new MlFisRuntimeLeaseState();
    return *state;
}

}  // namespace

DjiMlFisRuntimeLease::~DjiMlFisRuntimeLease() {
    release();
}

Status DjiMlFisRuntimeLease::acquire(const char* owner_label) {
    if (owner_label == nullptr || owner_label[0] == '\0') {
        return Status::error(
            ErrorCode::invalid_argument,
            "ml_fis 链接镜像级租约必须提供非空持有者名称");
    }
    if (owns_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "同一对象不能重复获取 ml_fis 链接镜像级租约");
    }

    MlFisRuntimeLeaseState& state = sharedLeaseState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.occupied) {
        return Status::error(
            ErrorCode::unsupported,
            std::string("ml_fis/VPF 在当前 PanoStitchKit 链接镜像中已由 ") +
                state.owner + " 持有，不能同时初始化 " + owner_label);
    }
    // 先完成可能抛出异常的字符串赋值，再发布占用状态，避免留下无法释放的脏租约。
    state.owner = owner_label;
    state.occupied = true;
    owns_ = true;
    return Status::success();
}

void DjiMlFisRuntimeLease::release() noexcept {
    if (!owns_) {
        return;
    }
    MlFisRuntimeLeaseState& state = sharedLeaseState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.occupied = false;
    state.owner.clear();
    owns_ = false;
}

}  // namespace panostitchkit::internal
