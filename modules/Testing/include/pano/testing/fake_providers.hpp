#pragma once

// 契约测试用的替身实现。
//
// 这些替身的价值不在于"能跑通"，而在于它们**故意不具备**某些能力：
// 不可映射的设备私有纹理、不可导出的资源、非线性 tiling、未知资源域、
// 延迟完成、拒绝共享的域对。只有在这些替身上仍然正确的上层代码，才谈得上
// 平台无关——在一个什么都支持的假 provider 上跑通说明不了任何问题。

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "pano/contracts/device_services.hpp"
#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/contracts/resource.hpp"

namespace pano::testing {

// 测试用的资源域。
inline constexpr ResourceDomainID kDevicePrivate{"fake.device-private"};
inline constexpr ResourceDomainID kDeviceShared{"fake.device-shared"};
inline constexpr ResourceDomainID kForeign{"fake.foreign"};

// 会复用 allocation 并推进 generation 的池。真实的池就是这样把上一帧的
// 内存交给下一帧的，因此陈旧租约必须能被识别出来。
class FakeResourcePool : public ResourceOwner,
                         public std::enable_shared_from_this<FakeResourcePool> {
public:
    static std::shared_ptr<FakeResourcePool> make(ResourceDomainID domain,
                                                  Access access);

    // 取一块可写资源。同一个 allocation 被复用时 generation 递增。
    Result<WritableLease> acquire(std::uint64_t sizeInBytes,
                                  NativeLayoutToken layout = {});

    void onLeaseReleased(const ResourceDescriptor& descriptor) noexcept override;
    bool alive() const noexcept override { return alive_; }

    // 模拟设备丢失：资源被隔离，不再回池。
    void loseDevice() noexcept { alive_ = false; }

    std::size_t recycledCount() const noexcept { return recycled_; }
    std::size_t liveCount() const noexcept { return outstanding_; }

private:
    FakeResourcePool(ResourceDomainID domain, Access access)
        : domain_(domain), access_(access) {}

    ResourceDomainID domain_;
    Access access_;
    std::uint64_t nextAllocation_ = 1;
    Generation nextGeneration_ = 1;
    std::size_t recycled_ = 0;
    std::size_t outstanding_ = 0;
    bool alive_ = true;
};

// 只支持所声明能力的资源访问实现。
//
// 关键行为：对不可映射的资源，mapRead 返回 unsupported，而**不是**内部
// 偷偷做一次 readback。业务算法因此无法通过 mapRead() 完成隐式的
// GPU → CPU 回退——需要 CPU 阶段就必须在计划里插入显式节点。
class FakeResourceAccess : public ResourceAccess {
public:
    Result<std::unique_ptr<MappedImageView>> mapRead(
        const ImageSurface& surface) override;
    // 这个替身不提供缓冲映射：它存在的目的是验证图像侧的传输计数。
    // **如实拒绝**，而不是返回一个指向栈上临时对象的视图。
    Result<std::unique_ptr<MappedBufferView>> mapReadBuffer(
        const BufferSurface& surface) override;
    // 写租约映射同理：它没有真实存储，如实拒绝。
    Result<std::unique_ptr<MappedImageView>> mapOutput(
        const WritableLease& lease,
        const ImageDescriptor& descriptor) override;
    Result<std::unique_ptr<MappedBufferView>> mapOutputBuffer(
        const WritableLease& lease,
        const BufferDescriptor& descriptor) override;
    Result<ResourceLease> copyToHost(const ImageSurface& source,
                                     const ImageDescriptor& descriptor,
                                     WritableLease destination) override;
    // 上行同样计数。缓冲侧这个替身没有存储，如实拒绝。
    Status uploadFromHost(const ImageSurface& source,
                          const WritableLease& destination,
                          const ImageDescriptor& descriptor) override;
    Status uploadBufferFromHost(const BufferSurface& source,
                                const WritableLease& destination,
                                const BufferDescriptor& descriptor) override;

    // 显式传输被调用了多少次、搬了多少字节。计划报告的传输量必须与它一致。
    std::size_t hostTransferCount() const noexcept { return transfers_; }
    std::uint64_t hostTransferBytes() const noexcept { return bytes_; }

private:
    std::size_t transfers_ = 0;
    std::uint64_t bytes_ = 0;
};

// 按显式登记的边协商。没登记就是没有合法路径——不因为"两边都是设备内存"
// 就假定可以直连。
class FakeInterop : public ResourceInterop {
public:
    // 登记一条原生共享边。布局也要匹配：tiled 资源不因为宽高相同就可导入。
    void allowNativeShare(ResourceDomainID source, ResourceDomainID target,
                          NativeLayoutToken layout = {});
    // 登记一条设备内复制边。
    void allowDeviceCopy(ResourceDomainID source, ResourceDomainID target);

    Result<InteropEdge> negotiate(const InteropRequest& request) override;

private:
    struct Edge {
        ResourceDomainID source;
        ResourceDomainID target;
        InteropKind kind;
        NativeLayoutToken layout;
        bool layoutMatters = false;
    };
    std::vector<Edge> edges_;
};

// 由测试显式推进的延迟完成。用于验证"持有句柄 ≠ 可以读像素"。
class DeferredWork {
public:
    Completion completion() const { return Completion{source_}; }
    void finish() { source_->signalReady(); }
    void failWith(Error error) { source_->signalFailed(std::move(error)); }
    void cancel() { source_->signalCancelled(); }

private:
    std::shared_ptr<CompletionSource> source_ =
        std::make_shared<CompletionSource>();
};

// 构造一个用于测试的图像描述。
ImageDescriptor makeTestImage(std::uint32_t width, std::uint32_t height);

}  // namespace pano::testing

namespace pano::testing {

// 有界队列的真实执行器。用工作线程而不是同步执行，因为要测的正是
// "N 失败时 N+1 还在途"和"取消唤醒所有等待者"这类时序性质——同步替身
// 里这些状态根本不存在。
class BoundedExecutor : public Executor {
public:
    explicit BoundedExecutor(std::size_t capacity);
    ~BoundedExecutor() override;

    Result<Completion> trySubmit(std::function<Status()> work) override;
    Status drain() override;
    void cancel() noexcept override;
    bool cancelled() const noexcept override {
        return cancelled_.load(std::memory_order_acquire);
    }
    std::size_t inFlight() const noexcept override;
    std::size_t capacity() const noexcept override { return capacity_; }

    // 阻塞直到有空位或被取消。取消时返回 cancelled，用于验证等待者确实
    // 被唤醒，而不是靠超时逃出去。
    Status awaitCredit();

private:
    struct Job {
        std::function<Status()> work;
        std::shared_ptr<CompletionSource> completion;
    };
    void run();

    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable queued_;
    std::condition_variable drained_;
    std::deque<Job> pending_;
    std::size_t active_ = 0;
    std::atomic<bool> cancelled_{false};
    bool stopping_ = false;
    std::thread worker_;
};

// 受预算约束的分配器。超预算时给出缺口，而不是先分配再等别处失败。
class BudgetedAllocator : public ResourceAllocator {
public:
    BudgetedAllocator(std::shared_ptr<FakeResourcePool> pool,
                      std::uint64_t budgetBytes);

    Result<WritableLease> allocate(std::uint64_t sizeInBytes, Access access,
                                   NativeLayoutToken layout = {}) override;
    // 这个替身没有真实存储，所以按描述分配只能退化成按字节分配——**并且
    // 如实说明这一点**：拿到的块没有行跨度，映射它会失败。
    Result<WritableLease> allocateImage(const ImageDescriptor& descriptor,
                                        Access access) override;
    std::uint64_t reservedBytes() const noexcept override { return reserved_; }
    std::uint64_t budgetBytes() const noexcept override { return budget_; }

private:
    std::shared_ptr<FakeResourcePool> pool_;
    std::uint64_t budget_;
    std::uint64_t reserved_ = 0;
};

class FakeDeviceServices : public DeviceResourceServices {
public:
    FakeDeviceServices(std::shared_ptr<FakeResourcePool> pool,
                       std::uint64_t budgetBytes, std::size_t queueCapacity);

    ResourceAllocator& allocator() noexcept override { return allocator_; }
    Executor& executor() noexcept override { return executor_; }
    bool deviceLost() const noexcept override { return !pool_->alive(); }

    void loseDevice() noexcept { pool_->loseDevice(); }

private:
    std::shared_ptr<FakeResourcePool> pool_;
    BudgetedAllocator allocator_;
    BoundedExecutor executor_;
};

}  // namespace pano::testing
