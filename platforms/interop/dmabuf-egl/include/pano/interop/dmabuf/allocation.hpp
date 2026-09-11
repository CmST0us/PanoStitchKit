#pragma once

// DMA-BUF **分配**的身份，以及两个分配是否是同一块。
//
// 与 `image.hpp` 里的 `sameIdentity()` 分工：那个回答"这两个描述指的是同一次
// 借用吗"（比 lease 与描述字段）；这里回答"这两个 fd 指向同一块内核分配吗"
// （比 fstat 的结果）。
//
// 两者都需要，因为 fd 的**数值**会被回收：
//
//   · 只比 fd → 两块不同的缓冲会被认成同一块；
//   · 只比 lease → 同一块分配经由两次 dup 得到的两个 fd 会被认成两块。
//
// 缓存想跨帧留住一张导入好的纹理时，必须自己 `dup` 一份 fd 并按**分配身份**
// 匹配——按 lease 匹配会让缓存把分配器的缓冲一直钉住不放。

#include <sys/stat.h>

#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::interop::dmabuf {

// 一个被缓存持有的分配：自己 dup 出来的 fd，加上取得它时的身份。
//
// 析构会关闭 fd。它**不**持有原始的 lease——那正是重点：缓存留住的是分配，
// 不是分配器的缓冲对象。
class RetainedAllocation {
public:
    RetainedAllocation() = default;
    ~RetainedAllocation();
    RetainedAllocation(RetainedAllocation&&) noexcept;
    RetainedAllocation& operator=(RetainedAllocation&&) noexcept;
    RetainedAllocation(const RetainedAllocation&) = delete;
    RetainedAllocation& operator=(const RetainedAllocation&) = delete;

    // dup 一份 fd 并记下身份。
    //
    // dup 之后会**再取一次**身份并与传入的比对：fd 在这两步之间被换掉的话，
    // 缓存会记住一个与它实际持有的分配不符的身份，此后每一次匹配都是错的。
    static Result<RetainedAllocation> retain(int fd, const struct stat& expected);

    int fd() const noexcept { return fd_; }
    const struct stat& identity() const noexcept { return identity_; }
    bool valid() const noexcept { return fd_ >= 0; }

private:
    int fd_ = -1;
    struct stat identity_{};
};

// 取一个 fd 的分配身份。
Result<struct stat> allocationIdentity(int fd);

// 两个身份是否是同一块内核分配。
bool sameAllocation(const struct stat& a, const struct stat& b) noexcept;

// 两个描述的**布局**是否相同（不比 fd、不比 lease）。
//
// 单 fd 的图像要么是隐含的线性平面，要么是固定的稀疏 AFBC；YUV 的颜色与范围
// 提示由导入方固定为 BT.709 limited，所以不在比较范围内。
bool sameLayout(const Image& a, const Image& b) noexcept;

}  // namespace pano::interop::dmabuf
