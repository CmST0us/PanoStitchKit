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
