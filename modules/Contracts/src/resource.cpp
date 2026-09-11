#include "pano/contracts/resource.hpp"

#include <sstream>
#include <utility>

namespace pano {

const ResourceDescriptor ResourceLease::kInvalid{};

std::string ResourceDescriptor::describe() const {
    std::ostringstream out;
    out << domain.name() << ':' << allocation.value() << '#' << generation
        << " bytes=" << sizeInBytes << " access=" << pano::describe(access)
        << " layout=" << layout.describe();
    return out.str();
}

ResourceLease::State::State(ResourceDescriptor descriptor,
                            std::shared_ptr<ResourceOwner> owner,
                            Completion ready) noexcept
    : descriptor(std::move(descriptor)),
      owner(std::move(owner)),
      ready(std::move(ready)) {}

ResourceLease::State::~State() {
    // 拥有者已经因设备丢失被隔离时不回池：那块内存的状态未知，复用它
    // 只会把故障扩散到下一帧。
    if (owner && owner->alive()) owner->onLeaseReleased(descriptor);
}

ResourceLease::ResourceLease(ResourceDescriptor descriptor,
                             std::shared_ptr<ResourceOwner> owner,
                             Completion ready)
    : state_(std::make_shared<State>(std::move(descriptor), std::move(owner),
                                     std::move(ready))) {}

bool ResourceLease::valid() const noexcept {
    return state_ != nullptr && state_->descriptor.valid() &&
        state_->owner != nullptr && state_->owner->alive();
}

bool ResourceLease::matches(const ResourceDescriptor& expected) const noexcept {
    if (!state_) return false;
    const ResourceDescriptor& actual = state_->descriptor;
    // generation 是关键的一项：池复用后 allocation 与 domain 都相同，
    // 只有 generation 能区分"还是那份内容"和"已经是别人的了"。
    return actual.domain == expected.domain &&
        actual.allocation == expected.allocation &&
        actual.generation == expected.generation;
}

WritableLease::WritableLease(ResourceDescriptor descriptor,
                             std::shared_ptr<ResourceOwner> owner) noexcept
    : descriptor_(std::move(descriptor)), owner_(std::move(owner)) {}

WritableLease::WritableLease(WritableLease&& other) noexcept
    : descriptor_(std::move(other.descriptor_)),
      owner_(std::move(other.owner_)) {
    // shared_ptr 的移动会把源置空，但 ResourceDescriptor 是平凡结构，
    // 成员移动之后源里的值原样还在。析构判据因此只看 owner_——
    // 看 descriptor_ 会让被移出的那个对象再回收一次。
    other.owner_.reset();
    other.descriptor_ = ResourceDescriptor{};
}

WritableLease& WritableLease::operator=(WritableLease&& other) noexcept {
    if (this == &other) return *this;
    // 先把自己手里那块还回去。不还就等于用一次赋值漏掉一块内存。
    release();
    descriptor_ = std::move(other.descriptor_);
    owner_ = std::move(other.owner_);
    other.owner_.reset();
    other.descriptor_ = ResourceDescriptor{};
    return *this;
}

WritableLease::~WritableLease() { release(); }

void WritableLease::release() noexcept {
    // 与只读租约同一条规则：拥有者因设备丢失被隔离时不回池。
    if (owner_ && descriptor_.valid() && owner_->alive()) {
        owner_->onLeaseReleased(descriptor_);
    }
    owner_.reset();
    descriptor_ = ResourceDescriptor{};
}

Result<ResourceLease> WritableLease::publish(Completion ready) && {
    if (!valid()) {
        return makeError(domain::contracts, ErrorCode::notReady,
                         "无效的写租约不能发布");
    }
    ResourceDescriptor published = std::move(descriptor_);
    std::shared_ptr<ResourceOwner> owner = std::move(owner_);
    descriptor_ = ResourceDescriptor{};
    owner_.reset();
    // 发布后资源只读：写权限随本对象一起失效。
    published.access = published.access & ~Access::deviceWrite;
    return ResourceLease{std::move(published), std::move(owner),
                         std::move(ready)};
}

}  // namespace pano
