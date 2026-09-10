#pragma once

#include "panostitchkit/status.hpp"

namespace panostitchkit::internal {

// ml_fis/VPF 在 DJI Studio 1.1.45 中使用进程级单例状态。旧的 C ABI Host 与
// DualStitcher HighPrecision Host 必须共用这一把租约，不能各自只防同类实例。
// 本实现位于静态库，因此只能协调同一份 PanoStitchKit 链接镜像；若多个 dylib
// 分别静态链接本库，应用层还必须在这些镜像之间统一串行化初始化。
class DjiMlFisRuntimeLease {
public:
    DjiMlFisRuntimeLease() = default;
    ~DjiMlFisRuntimeLease();

    DjiMlFisRuntimeLease(const DjiMlFisRuntimeLease&) = delete;
    DjiMlFisRuntimeLease& operator=(const DjiMlFisRuntimeLease&) = delete;

    Status acquire(const char* owner_label);
    void release() noexcept;
    bool owns() const noexcept { return owns_; }

private:
    bool owns_ = false;
};

}  // namespace panostitchkit::internal
