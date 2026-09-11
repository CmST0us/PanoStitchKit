#include "pano/interop/dmabuf/allocation.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <utility>

namespace pano::interop::dmabuf {

RetainedAllocation::~RetainedAllocation() {
    if (fd_ >= 0) ::close(fd_);
}

RetainedAllocation::RetainedAllocation(RetainedAllocation&& other) noexcept
    : fd_(other.fd_), identity_(other.identity_) {
    other.fd_ = -1;
}

RetainedAllocation& RetainedAllocation::operator=(
    RetainedAllocation&& other) noexcept {
    if (this == &other) return *this;
    if (fd_ >= 0) ::close(fd_);
    fd_ = other.fd_;
    identity_ = other.identity_;
    other.fd_ = -1;
    return *this;
}

Result<struct stat> allocationIdentity(int fd) {
    struct stat identity{};
    // st_ino == 0 当作不可用：有些文件系统对非常规文件返回零 inode，而零 inode
    // 会让任意两块分配互相匹配。
    if (fd < 0 || ::fstat(fd, &identity) != 0 || identity.st_ino == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "取不到 DMA-BUF 的分配身份");
    }
    return identity;
}

bool sameAllocation(const struct stat& a, const struct stat& b) noexcept {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_mode == b.st_mode &&
           a.st_rdev == b.st_rdev && a.st_size == b.st_size;
}

bool sameLayout(const Image& a, const Image& b) noexcept {
    return a.width == b.width && a.height == b.height &&
           a.strideBytes == b.strideBytes && a.storageHeight == b.storageHeight &&
           a.sizeBytes == b.sizeBytes && a.format == b.format &&
           a.storageWidth == b.storageWidth && a.cropLeft == b.cropLeft &&
           a.cropTop == b.cropTop;
}

Result<RetainedAllocation> RetainedAllocation::retain(int fd,
                                                      const struct stat& expected) {
    RetainedAllocation retained;
    retained.fd_ = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (retained.fd_ < 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "复制 DMA-BUF 的分配 fd 失败");
    }
    auto identity = allocationIdentity(retained.fd_);
    if (!identity) return std::move(identity).error();
    // fd 在 dup 前后被换掉的话，记下的身份与实际持有的分配不符，此后每一次
    // 匹配都是错的——而且错得沉默。
    if (!sameAllocation(expected, identity.value())) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "保留 DMA-BUF 分配期间 fd 被换掉了");
    }
    retained.identity_ = identity.value();
    return retained;
}

}  // namespace pano::interop::dmabuf
