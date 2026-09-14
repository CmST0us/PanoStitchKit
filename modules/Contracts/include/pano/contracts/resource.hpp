#pragma once

// 资源的身份不是指针，也不是宽高。
//
// 池会复用同一块 allocation：地址相同、尺寸相同，但内容属于另一帧。因此
// 身份必须包含 generation，缓存键必须包含资源域、allocation、generation、
// 拥有者和描述符身份。只按 fd、地址或宽高缓存，迟早会把上一帧的像素当成
// 这一帧的。

#include <cstdint>
#include <memory>
#include <string>

#include "pano/contracts/access.hpp"
#include "pano/contracts/completion.hpp"
#include "pano/contracts/native_layout.hpp"
#include "pano/contracts/resource_domain.hpp"
#include "pano/core/identifiers.hpp"
#include "pano/core/result.hpp"

namespace pano {

struct AllocationTag;
// 一次分配。池复用同一个 AllocationID，但每次复用推进 generation。
using AllocationID = Identifier<AllocationTag>;

// 同一 allocation 的复用世代。持有旧 generation 的句柄必须被判定为过期，
// 而不是读到别人的数据。
using Generation = std::uint64_t;

// 资源的完整描述。这里没有任何原生类型：没有 fd、没有指针、没有
// MTLTexture。原生布局封在 token 里，只有 adapter 能解释。
struct ResourceDescriptor {
    ResourceDomainID domain;
    AllocationID allocation;
    Generation generation = 0;
    // 字节大小。对纹理而言是分配大小，不足以推导 stride。
    std::uint64_t sizeInBytes = 0;
    Access access = Access::none;
    NativeLayoutToken layout;

    bool valid() const noexcept {
        return domain.valid() && allocation.valid() && generation != 0;
    }
    std::string describe() const;
};

// allocation 的拥有者。释放条件由它判定：没有借用者、读写任务真正完成、
// decoder/encoder 已经归还。CPU 引用计数归零不能代替这些条件。
class ResourceOwner {
public:
    virtual ~ResourceOwner() = default;

    // 最后一个租约销毁时调用。实现方在这里做池回收或真正释放。
    virtual void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept
        = 0;
    // 设备丢失后资源被隔离，不再回池。
    virtual bool alive() const noexcept = 0;
};

// 只读租约。可复制：多个消费者可以同时持有同一份已发布的资源。
// 持有租约只保证资源不会被回收，不保证像素已经可读——那要等 ready()。
class ResourceLease {
public:
    ResourceLease() noexcept = default;
    ResourceLease(ResourceDescriptor descriptor,
                  std::shared_ptr<ResourceOwner> owner, Completion ready);

    bool valid() const noexcept;
    const ResourceDescriptor& descriptor() const noexcept {
        return state_ ? state_->descriptor : kInvalid;
    }
    ResourceDomainID domain() const noexcept { return descriptor().domain; }
    Generation generation() const noexcept { return descriptor().generation; }
    Access access() const noexcept { return descriptor().access; }

    // 像素何时可读。消费者可以先持有句柄，依赖满足后才能读。
    const Completion& ready() const noexcept {
        static const Completion kImmediate{};
        return state_ ? state_->ready : kImmediate;
    }

    // 该租约描述的仍是当初那一代内容吗。池复用后旧租约必须为 false。
    bool matches(const ResourceDescriptor& expected) const noexcept;
    // Copies of one immutable publication share identity. Matching allocation
    // numbers from different owners or separately published views do not.
    bool samePublication(const ResourceLease& other) const noexcept {
        return state_ && state_ == other.state_;
    }

private:
    struct State {
        // 显式构造函数而不是聚合初始化：聚合初始化会先建一个临时 State，
        // 再把它拷进 shared_ptr，临时对象析构时就会提前触发回收回调。
        State(ResourceDescriptor descriptor,
              std::shared_ptr<ResourceOwner> owner, Completion ready) noexcept;
        State(const State&) = delete;
        State& operator=(const State&) = delete;
        ~State();

        ResourceDescriptor descriptor;
        std::shared_ptr<ResourceOwner> owner;
        Completion ready;
    };
    static const ResourceDescriptor kInvalid;
    std::shared_ptr<State> state_;
};

// 独占写租约。stage 申请它来写入，提交时把写权限交给在途任务，
// 之后发布只读租约。只可移动，保证同一时刻只有一个写者。
class WritableLease {
public:
    WritableLease() noexcept = default;
    WritableLease(ResourceDescriptor descriptor,
                  std::shared_ptr<ResourceOwner> owner) noexcept;

    WritableLease(const WritableLease&) = delete;
    WritableLease& operator=(const WritableLease&) = delete;
    WritableLease(WritableLease&& other) noexcept;
    WritableLease& operator=(WritableLease&& other) noexcept;

    // 没发布就析构 → 照样回池。
    //
    // 这四个函数曾经是 `= default`，于是一块申请了却没 publish 的内存**永久
    // 泄漏**：只读租约靠 `ResourceLease::State::~State()` 回池，而写租约压根
    // 没有析构逻辑。被丢弃的写租约不是边缘情况——submit 失败、参数校验不过、
    // 编译中止，失败路径比成功路径多得多。
    ~WritableLease();

    bool valid() const noexcept {
        return owner_ != nullptr && descriptor_.valid();
    }
    const ResourceDescriptor& descriptor() const noexcept {
        return descriptor_;
    }

    // 写入完成后发布为只读租约，并附上"何时可读"的 Completion。
    // 调用后本对象失效：写权限不能同时属于两个人。
    Result<ResourceLease> publish(Completion ready) &&;

private:
    // 回池并置空。移动、赋值、析构三处共用同一条路径。
    void release() noexcept;

    ResourceDescriptor descriptor_;
    std::shared_ptr<ResourceOwner> owner_;
};

}  // namespace pano
