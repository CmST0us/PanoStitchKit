#include "pano/testing/fake_providers.hpp"

#include <algorithm>

namespace pano::testing {
namespace {

// 交错格式的每像素字节数。替身里只需要这几种。
std::uint64_t bytesPerPixelOf(const ImageDescriptor& descriptor) {
    const std::uint64_t channels =
        descriptor.channels == ChannelOrder::r          ? 1U
        : descriptor.channels == ChannelOrder::rg       ? 2U
        : descriptor.channels == ChannelOrder::rgb      ? 3U
                                                        : 4U;
    const std::uint64_t bits =
        descriptor.bitsPerSample == 0 ? 8U : descriptor.bitsPerSample;
    return channels * (bits / 8U);
}

}  // namespace

namespace {

// 一次有效映射产生的线性视图。只有 host 可映射的资源才拿得到它。
class HostMappedView : public MappedImageView {
public:
    HostMappedView(ImageDescriptor descriptor, std::vector<std::uint8_t> storage)
        : descriptor_(std::move(descriptor)), storage_(std::move(storage)) {}

    std::size_t planeCount() const noexcept override { return 1; }
    Result<Plane> plane(std::size_t index) const override {
        if (index != 0) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "该视图只有一个平面");
        }
        Plane plane;
        plane.data = const_cast<std::uint8_t*>(storage_.data());
        plane.rowStride = static_cast<std::size_t>(descriptor_.width) * 4;
        plane.width = descriptor_.width;
        plane.height = descriptor_.height;
        return plane;
    }
    const ImageDescriptor& descriptor() const noexcept override {
        return descriptor_;
    }

private:
    ImageDescriptor descriptor_;
    std::vector<std::uint8_t> storage_;
};

}  // namespace

std::shared_ptr<FakeResourcePool> FakeResourcePool::make(
    ResourceDomainID domain, Access access) {
    return std::shared_ptr<FakeResourcePool>(
        new FakeResourcePool{domain, access});
}

Result<WritableLease> FakeResourcePool::acquire(std::uint64_t sizeInBytes,
                                                NativeLayoutToken layout) {
    if (!alive_) {
        return makeError(domain::platform, ErrorCode::deviceLost,
                         "设备已丢失，资源池不再分配");
    }
    ResourceDescriptor descriptor;
    descriptor.domain = domain_;
    // 复用同一个 allocation：域、id、尺寸都不变，只有 generation 前进。
    descriptor.allocation = AllocationID{nextAllocation_};
    descriptor.generation = nextGeneration_++;
    descriptor.sizeInBytes = sizeInBytes;
    descriptor.access = access_;
    descriptor.layout = std::move(layout);
    ++outstanding_;
    return WritableLease{std::move(descriptor), shared_from_this()};
}

void FakeResourcePool::onLeaseReleased(const ResourceDescriptor&) noexcept {
    ++recycled_;
    if (outstanding_ != 0) --outstanding_;
}

Result<std::unique_ptr<MappedImageView>> FakeResourceAccess::mapRead(
    const ImageSurface& surface) {
    if (!surface.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "无效的 surface 不能映射");
    }
    // 设备私有纹理允许不可映射。这里如实拒绝，而不是内部做一次 readback
    // 把它伪装成"支持映射"——否则调用方永远无法知道自己付了传输成本。
    if (!contains(surface.lease().access(), Access::hostMappable)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "该资源不支持直接 host 映射；需要 CPU 阶段时请在"
                         "计划中插入显式的传输节点")
            .with("domain", std::string{surface.domain().name()})
            .with("access", describe(surface.lease().access()));
    }
    const std::size_t bytes =
        static_cast<std::size_t>(surface.descriptor().width) *
        surface.descriptor().height * 4;
    return std::unique_ptr<MappedImageView>{
        new HostMappedView{surface.descriptor(),
                           std::vector<std::uint8_t>(bytes, 0)}};
}

Result<std::unique_ptr<MappedBufferView>> FakeResourceAccess::mapReadBuffer(
    const BufferSurface&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个替身不提供缓冲映射");
}

Result<std::unique_ptr<MappedImageView>> FakeResourceAccess::mapOutput(
    const WritableLease&, const ImageDescriptor&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个替身不提供写租约映射");
}

Result<std::unique_ptr<MappedBufferView>> FakeResourceAccess::mapOutputBuffer(
    const WritableLease&, const BufferDescriptor&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个替身不提供写租约映射");
}

Result<ResourceLease> FakeResourceAccess::copyToHost(
    const ImageSurface& source, const ImageDescriptor& descriptor,
    WritableLease destination) {
    if (!source.valid() || !destination.valid() || !descriptor.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "传输的两端都必须有效");
    }
    if (!contains(source.lease().access(), Access::deviceCopySource)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "源资源不能作为复制源");
    }
    if (destination.descriptor().domain != domains::host) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "copyToHost 的目标必须位于 host 域");
    }
    ++transfers_;
    bytes_ += source.lease().descriptor().sizeInBytes;
    return std::move(destination).publish(immediateCompletion());
}

Status FakeResourceAccess::uploadFromHost(const ImageSurface& source,
                                          const WritableLease& destination,
                                          const ImageDescriptor& descriptor) {
    if (!source.valid() || !destination.valid() || !descriptor.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "传输的两端都必须有效");
    }
    if (source.domain() != domains::host) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "上传的源必须在 host 域");
    }
    if (!contains(destination.descriptor().access, Access::deviceWrite)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "上传的目标没有声明可写");
    }
    // 这个替身没有真实存储，所以它只记账——图像侧的传输计数正是它存在的理由。
    ++transfers_;
    bytes_ += destination.descriptor().sizeInBytes;
    return success();
}

Status FakeResourceAccess::uploadBufferFromHost(const BufferSurface&,
                                                const WritableLease&,
                                                const BufferDescriptor&) {
    // 缓冲侧这个替身没有存储，**如实拒绝**——与 `mapReadBuffer` 同一条理由。
    return makeError(domain::contracts, ErrorCode::unsupported,
                     "这个替身不提供缓冲上传");
}

void FakeInterop::allowNativeShare(ResourceDomainID source,
                                   ResourceDomainID target,
                                   NativeLayoutToken layout) {
    const bool layoutMatters = !layout.linear();
    edges_.push_back(
        Edge{source, target, InteropKind::nativeShare, std::move(layout),
             layoutMatters});
}

void FakeInterop::allowDeviceCopy(ResourceDomainID source,
                                  ResourceDomainID target) {
    edges_.push_back(Edge{source, target, InteropKind::deviceCopy, {}, false});
}

Result<InteropEdge> FakeInterop::negotiate(const InteropRequest& request) {
    if (!request.source.valid() || !request.target.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "协商需要有效的源域与目标域");
    }
    // 同一个域内部当然可以直连。
    if (request.source == request.target) {
        return InteropEdge{InteropKind::nativeShare, 0, request.layout, {}};
    }

    for (const Edge& edge : edges_) {
        if (edge.source != request.source || edge.target != request.target) {
            continue;
        }
        if (edge.layoutMatters && edge.layout != request.layout) {
            // 边存在，但这种原生布局导不进去。这正是"有 fd 不等于能导入"。
            continue;
        }
        InteropEdge result;
        result.kind = edge.kind;
        result.resultLayout = edge.kind == InteropKind::nativeShare
            ? request.layout
            : NativeLayoutToken{};
        result.estimatedBytes = edge.kind == InteropKind::nativeShare
            ? 0
            : static_cast<std::uint64_t>(request.image.width) *
                request.image.height * 4;
        return result;
    }

    // 没有原生共享也没有设备内复制。此时只有策略允许才走主机传输。
    if (request.allowHostTransfer) {
        InteropEdge result;
        result.kind = InteropKind::hostTransfer;
        result.estimatedBytes =
            static_cast<std::uint64_t>(request.image.width) *
            request.image.height * 4;
        return result;
    }
    InteropEdge refused;
    refused.kind = InteropKind::unsupported;
    refused.reason = "目标资源域无法导入源布局，且策略禁止主机传输";
    return refused;
}

ImageDescriptor makeTestImage(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    return descriptor;
}

}  // namespace pano::testing

namespace pano::testing {

BoundedExecutor::BoundedExecutor(std::size_t capacity) : capacity_(capacity) {
    worker_ = std::thread([this] { run(); });
}

BoundedExecutor::~BoundedExecutor() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    queued_.notify_all();
    if (worker_.joinable()) worker_.join();
}

Result<Completion> BoundedExecutor::trySubmit(std::function<Status()> work) {
    auto completion = std::make_shared<CompletionSource>();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_.load(std::memory_order_acquire)) {
            return makeError(domain::platform, ErrorCode::cancelled,
                             "执行器已取消，不再接收新任务");
        }
        if (pending_.size() + active_ >= capacity_) {
            // 背压：不是错误，调用方等 credit 后重试即可。
            return makeError(domain::platform, ErrorCode::wouldBlock,
                             "执行队列已满")
                .with("capacity", std::to_string(capacity_));
        }
        pending_.push_back(Job{std::move(work), completion});
    }
    queued_.notify_one();
    return Completion{completion};
}

void BoundedExecutor::run() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            queued_.wait(lock, [this] {
                return stopping_ || !pending_.empty();
            });
            if (stopping_ && pending_.empty()) return;
            job = std::move(pending_.front());
            pending_.pop_front();
            ++active_;
        }

        // 取消发生在任务出队之后：它仍然要走到终态，否则等待 Completion
        // 的人会永远挂着。
        if (cancelled_.load(std::memory_order_acquire)) {
            job.completion->signalCancelled();
        } else {
            const Status result = job.work();
            if (result) {
                job.completion->signalReady();
            } else {
                job.completion->signalFailed(Status{result}.error());
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --active_;
        }
        drained_.notify_all();
    }
}

Status BoundedExecutor::drain() {
    std::unique_lock<std::mutex> lock(mutex_);
    drained_.wait(lock, [this] { return pending_.empty() && active_ == 0; });
    return success();
}

void BoundedExecutor::cancel() noexcept {
    cancelled_.store(true, std::memory_order_release);
    // 唤醒所有等待者：等 credit 的、等 drain 的，都必须醒过来，
    // 而不是靠各自超时逃出去。
    queued_.notify_all();
    drained_.notify_all();
}

std::size_t BoundedExecutor::inFlight() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_.size() + active_;
}

Status BoundedExecutor::awaitCredit() {
    std::unique_lock<std::mutex> lock(mutex_);
    drained_.wait(lock, [this] {
        return cancelled_.load(std::memory_order_acquire) ||
            pending_.size() + active_ < capacity_;
    });
    if (cancelled_.load(std::memory_order_acquire)) {
        return makeError(domain::platform, ErrorCode::cancelled,
                         "等待 credit 期间执行器被取消");
    }
    return success();
}

BudgetedAllocator::BudgetedAllocator(std::shared_ptr<FakeResourcePool> pool,
                                     std::uint64_t budgetBytes)
    : pool_(std::move(pool)), budget_(budgetBytes) {}

Result<WritableLease> BudgetedAllocator::allocateImage(
    const ImageDescriptor& descriptor, Access access) {
    if (!descriptor.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "图像描述非法，不能分配");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(descriptor.width) *
        descriptor.height * bytesPerPixelOf(descriptor);
    return allocate(bytes, access);
}

Result<WritableLease> BudgetedAllocator::allocate(std::uint64_t sizeInBytes,
                                                  Access access,
                                                  NativeLayoutToken layout) {
    (void)access;
    if (budget_ != 0 && reserved_ + sizeInBytes > budget_) {
        return makeError(domain::platform, ErrorCode::insufficientMemory,
                         "超出设备内存预算")
            .with("requestedBytes", std::to_string(sizeInBytes))
            .with("reservedBytes", std::to_string(reserved_))
            .with("budgetBytes", std::to_string(budget_));
    }
    auto lease = pool_->acquire(sizeInBytes, std::move(layout));
    if (!lease) return lease;
    reserved_ += sizeInBytes;
    return lease;
}

FakeDeviceServices::FakeDeviceServices(std::shared_ptr<FakeResourcePool> pool,
                                       std::uint64_t budgetBytes,
                                       std::size_t queueCapacity)
    : pool_(std::move(pool)),
      allocator_(pool_, budgetBytes),
      executor_(queueCapacity) {}

}  // namespace pano::testing
