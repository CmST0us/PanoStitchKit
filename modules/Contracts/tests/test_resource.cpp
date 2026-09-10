// 资源契约：generation 区分复用、租约到期才回池、设备丢失后隔离、
// 写权限独占且发布后消失。

#include <iostream>
#include <vector>

#include "pano/contracts/resource.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

// 记录回收次数的假 owner。真实的池实现要在这里判定"没有借用者、
// 读写任务真正完成、codec 已归还"，这里只验证调用时机。
class RecordingOwner : public ResourceOwner {
public:
    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept
        override {
        released.push_back(descriptor.generation);
    }
    bool alive() const noexcept override { return alive_; }
    void loseDevice() noexcept { alive_ = false; }

    std::vector<Generation> released;

private:
    bool alive_ = true;
};

const ResourceDomainID kDeviceDomain{"test.device"};

ResourceDescriptor makeDescriptor(Generation generation) {
    ResourceDescriptor descriptor;
    descriptor.domain = kDeviceDomain;
    descriptor.allocation = AllocationID{1};
    descriptor.generation = generation;
    descriptor.sizeInBytes = 4096;
    descriptor.access = Access::deviceRead | Access::deviceWrite;
    return descriptor;
}

void testDescriptorValidity() {
    CHECK(!ResourceDescriptor{}.valid());
    ResourceDescriptor missing_generation = makeDescriptor(0);
    // generation 0 表示"未指定"，不是"第 0 代"。
    CHECK(!missing_generation.valid());
    CHECK(makeDescriptor(1).valid());
}

void testLeaseReturnsToPoolOnLastRelease() {
    auto owner = std::make_shared<RecordingOwner>();
    {
        ResourceLease lease{makeDescriptor(1), owner, Completion{}};
        CHECK(lease.valid());
        // 复制租约不会提前回收：多个消费者可以同时持有已发布的资源。
        ResourceLease second = lease;
        CHECK(second.valid());
        CHECK(owner->released.empty());
    }
    CHECK(owner->released.size() == 1);
    CHECK(owner->released.front() == 1);
}

void testGenerationDetectsReuse() {
    auto owner = std::make_shared<RecordingOwner>();
    const ResourceDescriptor first = makeDescriptor(1);
    ResourceLease lease{first, owner, Completion{}};

    // 池复用了同一块 allocation：域、id、尺寸全都一样，只有 generation 变了。
    ResourceDescriptor reused = makeDescriptor(2);
    CHECK(lease.matches(first));
    CHECK(!lease.matches(reused));

    // 反过来，按 fd / 地址 / 宽高做的缓存键在这里会命中错误的内容——
    // 这正是 generation 存在的理由。
    CHECK(first.allocation == reused.allocation);
    CHECK(first.domain == reused.domain);
    CHECK(first.sizeInBytes == reused.sizeInBytes);
}

void testDeviceLossIsolatesResource() {
    auto owner = std::make_shared<RecordingOwner>();
    {
        ResourceLease lease{makeDescriptor(1), owner, Completion{}};
        CHECK(lease.valid());
        owner->loseDevice();
        // 设备丢失后租约立即失效，调用方不能再把它当成有效资源。
        CHECK(!lease.valid());
    }
    // 也不回池：那块内存的状态未知，复用只会扩散故障。
    CHECK(owner->released.empty());
}

void testWritableLeaseIsExclusive() {
    auto owner = std::make_shared<RecordingOwner>();
    WritableLease writable{makeDescriptor(1), owner};
    CHECK(writable.valid());
    CHECK(contains(writable.descriptor().access, Access::deviceWrite));

    auto published = std::move(writable).publish(Completion{});
    CHECK(published.hasValue());
    if (published) {
        // 发布后是只读的：写权限不能同时属于两个人。
        CHECK(!contains(published.value().access(), Access::deviceWrite));
        CHECK(contains(published.value().access(), Access::deviceRead));
    }
    // 原写租约已失效。
    CHECK(!writable.valid());
    auto again = std::move(writable).publish(Completion{});
    CHECK(!again);
    if (!again) CHECK(again.error().code() == ErrorCode::notReady);
}

void testDomainsAreOpenAndDistinct() {
    // 资源域是可扩展标识：新增一种硬件不需要改核心头文件。
    constexpr ResourceDomainID vendor{"vendor.npu"};
    CHECK(vendor.valid());
    CHECK(vendor != domains::host);
    CHECK(vendor != kDeviceDomain);
    CHECK(vendor == ResourceDomainID{"vendor.npu"});
    CHECK(!ResourceDomainID{}.valid());
}

}  // namespace

int main() {
    testDescriptorValidity();
    testLeaseReturnsToPoolOnLastRelease();
    testGenerationDetectsReuse();
    testDeviceLossIsolatesResource();
    testWritableLeaseIsExclusive();
    testDomainsAreOpenAndDistinct();

    if (failures != 0) {
        std::cerr << failures << " resource assertion(s) failed\n";
        return 1;
    }
    std::cout << "resource contracts passed\n";
    return 0;
}
