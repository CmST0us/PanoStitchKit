// 资源与互操作的一致性测试。
//
// 这些用例全部建立在"故意缺能力"的替身之上：不可映射的设备私有纹理、
// 拒绝共享的域对、非线性 tiling、延迟完成。上层代码在这些替身上仍然正确，
// 才谈得上平台无关。

#include <iostream>

#include "pano/testing/fake_providers.hpp"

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
using namespace pano::testing;

ImageSurface makeSurface(const std::shared_ptr<FakeResourcePool>& pool,
                         std::uint32_t width, std::uint32_t height,
                         Completion ready = Completion{},
                         NativeLayoutToken layout = {}) {
    const ImageDescriptor descriptor = makeTestImage(width, height);
    auto writable = pool->acquire(
        static_cast<std::uint64_t>(width) * height * 4, std::move(layout));
    if (!writable) return ImageSurface{};
    auto published = std::move(writable).value().publish(std::move(ready));
    if (!published) return ImageSurface{};
    return ImageSurface{descriptor, std::move(published).value()};
}

void testUnmappableResourceRefusesMapping() {
    // 设备私有纹理：可读可写，但不可 host 映射、不可导出。
    auto pool = FakeResourcePool::make(
        kDevicePrivate, Access::deviceRead | Access::deviceWrite);
    const ImageSurface surface = makeSurface(pool, 64, 64);
    CHECK(surface.valid());

    FakeResourceAccess access;
    auto mapped = access.mapRead(surface);
    // 必须明确拒绝。如果这里"顺手"做一次 readback，调用方就永远不会知道
    // 自己付了一次 GPU → CPU 传输的成本，零拷贝的说法也就无法验证。
    CHECK(!mapped);
    if (!mapped) {
        CHECK(mapped.error().code() == ErrorCode::unsupported);
    }
    // 拒绝映射不代表发生了传输。
    CHECK(access.hostTransferCount() == 0);
}

void testMappableResourceYieldsLinearView() {
    auto pool = FakeResourcePool::make(
        domains::host, Access::deviceRead | Access::hostMappable);
    const ImageSurface surface = makeSurface(pool, 8, 4);
    CHECK(surface.valid());

    FakeResourceAccess access;
    auto mapped = access.mapRead(surface);
    CHECK(mapped.hasValue());
    if (mapped) {
        auto plane = mapped.value()->plane(0);
        CHECK(plane.hasValue());
        if (plane) {
            CHECK(plane.value().data != nullptr);
            CHECK(plane.value().rowStride == 32);
            CHECK(plane.value().width == 8);
        }
        // 只有一个平面时越界访问必须报错。
        CHECK(!mapped.value()->plane(1));
    }
}

void testExplicitTransferIsMeasured() {
    auto source_pool = FakeResourcePool::make(
        kDevicePrivate, Access::deviceRead | Access::deviceCopySource);
    auto host_pool = FakeResourcePool::make(
        domains::host, Access::hostMappable | Access::deviceCopyTarget);
    const ImageSurface source = makeSurface(source_pool, 16, 16);
    auto host = host_pool->acquire(16 * 16 * 4, {});
    CHECK(host.hasValue());

    FakeResourceAccess access;
    auto copied = access.copyToHost(source, makeTestImage(16, 16),
                                    std::move(host).value());
    CHECK(copied.hasValue());
    // 传输是可计量的显式节点，不藏在某个 data() getter 里。
    CHECK(access.hostTransferCount() == 1);
    CHECK(access.hostTransferBytes() == 16 * 16 * 4);

    // 不能作为复制源的资源要如实拒绝。
    auto opaque_pool = FakeResourcePool::make(kDevicePrivate,
                                              Access::deviceRead);
    const ImageSurface opaque = makeSurface(opaque_pool, 16, 16);
    auto host2 = host_pool->acquire(16 * 16 * 4, {});
    CHECK(!access.copyToHost(opaque, makeTestImage(16, 16),
                             std::move(host2).value()));
    CHECK(access.hostTransferCount() == 1);
}

void testInteropRequiresARegisteredEdge() {
    FakeInterop interop;
    InteropRequest request;
    request.source = kDevicePrivate;
    request.target = kForeign;
    request.image = makeTestImage(64, 64);

    // 没有登记过的域对：没有合法路径。不因为"两边都是设备内存"就假定可连。
    auto refused = interop.negotiate(request);
    CHECK(refused.hasValue());
    if (refused) {
        CHECK(refused.value().kind == InteropKind::unsupported);
        CHECK(!refused.value().usable());
        CHECK(!refused.value().reason.empty());
    }

    // 策略允许时才退到主机传输，并且这条边要计入字节数。
    request.allowHostTransfer = true;
    auto transfer = interop.negotiate(request);
    CHECK(transfer.hasValue());
    if (transfer) {
        CHECK(transfer.value().kind == InteropKind::hostTransfer);
        CHECK(transfer.value().copies());
        CHECK(transfer.value().estimatedBytes == 64 * 64 * 4);
    }
}

void testNativeShareRespectsLayout() {
    const NativeLayoutToken tiled{"fake.gpu", 0x40};
    const NativeLayoutToken other{"fake.gpu", 0x41};
    FakeInterop interop;
    interop.allowNativeShare(kDeviceShared, kForeign, tiled);

    InteropRequest request;
    request.source = kDeviceShared;
    request.target = kForeign;
    request.image = makeTestImage(64, 64);
    request.layout = tiled;

    auto shared = interop.negotiate(request);
    CHECK(shared.hasValue());
    if (shared) {
        CHECK(shared.value().kind == InteropKind::nativeShare);
        // 原生共享不复制。
        CHECK(shared.value().estimatedBytes == 0);
        CHECK(!shared.value().copies());
    }

    // 同一对资源域、同样的宽高，只是原生 tiling 不同——就导不进去。
    // 这正是"宽高位深相同所以能直连"错在哪里。
    request.layout = other;
    auto mismatched = interop.negotiate(request);
    CHECK(mismatched.hasValue());
    if (mismatched) {
        CHECK(mismatched.value().kind == InteropKind::unsupported);
    }
}

void testSameDomainAlwaysConnects() {
    FakeInterop interop;
    InteropRequest request;
    request.source = kDevicePrivate;
    request.target = kDevicePrivate;
    request.image = makeTestImage(8, 8);
    auto edge = interop.negotiate(request);
    CHECK(edge.hasValue());
    if (edge) CHECK(edge.value().kind == InteropKind::nativeShare);
}

void testPoolReuseInvalidatesStaleLeases() {
    auto pool = FakeResourcePool::make(kDevicePrivate, Access::deviceRead);
    ResourceDescriptor first;
    {
        const ImageSurface surface = makeSurface(pool, 32, 32);
        CHECK(surface.valid());
        first = surface.lease().descriptor();
        CHECK(pool->liveCount() == 1);
    }
    // 租约销毁后资源回池。
    CHECK(pool->recycledCount() == 1);
    CHECK(pool->liveCount() == 0);

    const ImageSurface reused = makeSurface(pool, 32, 32);
    CHECK(reused.valid());
    const ResourceDescriptor second = reused.lease().descriptor();

    // 同一块 allocation、同样的域和尺寸——按 fd / 地址 / 宽高做的缓存键
    // 会在这里命中错误的内容。
    CHECK(first.allocation == second.allocation);
    CHECK(first.domain == second.domain);
    CHECK(first.sizeInBytes == second.sizeInBytes);
    // 只有 generation 能区分。
    CHECK(first.generation != second.generation);
    CHECK(!reused.lease().matches(first));
    CHECK(reused.lease().matches(second));
}

void testHandleMayPrecedeReadiness() {
    auto pool = FakeResourcePool::make(kDevicePrivate, Access::deviceRead);
    DeferredWork work;
    const ImageSurface surface = makeSurface(pool, 16, 16, work.completion());
    CHECK(surface.valid());

    // 消费者可以先持有句柄，但此时像素还不能读。
    CHECK(!surface.ready().ready());
    CHECK(surface.ready().state() == CompletionState::pending);

    work.finish();
    CHECK(surface.ready().ready());
    CHECK(surface.ready().wait().hasValue());
}

void testFailedWorkPropagatesReason() {
    auto pool = FakeResourcePool::make(kDevicePrivate, Access::deviceRead);
    DeferredWork work;
    const ImageSurface surface = makeSurface(pool, 16, 16, work.completion());
    work.failWith(makeError(domain::platform, ErrorCode::deviceLost,
                            "命令缓冲执行失败"));
    CHECK(!surface.ready().ready());
    const Status waited = surface.ready().wait();
    CHECK(!waited.hasValue());
    if (!waited) CHECK(waited.error().code() == ErrorCode::deviceLost);
}

void testDeviceLossIsolatesPool() {
    auto pool = FakeResourcePool::make(kDevicePrivate, Access::deviceRead);
    {
        const ImageSurface surface = makeSurface(pool, 16, 16);
        CHECK(surface.valid());
        pool->loseDevice();
        // 设备丢失后资源立即不可用。
        CHECK(!surface.valid());
    }
    // 也不回池：状态未知的内存不能交给下一帧。
    CHECK(pool->recycledCount() == 0);
    // 丢失之后不再分配。
    auto denied = pool->acquire(1024);
    CHECK(!denied);
    if (!denied) CHECK(denied.error().code() == ErrorCode::deviceLost);
}

}  // namespace

int main() {
    testUnmappableResourceRefusesMapping();
    testMappableResourceYieldsLinearView();
    testExplicitTransferIsMeasured();
    testInteropRequiresARegisteredEdge();
    testNativeShareRespectsLayout();
    testSameDomainAlwaysConnects();
    testPoolReuseInvalidatesStaleLeases();
    testHandleMayPrecedeReadiness();
    testFailedWorkPropagatesReason();
    testDeviceLossIsolatesPool();

    if (failures != 0) {
        std::cerr << failures << " conformance assertion(s) failed\n";
        return 1;
    }
    std::cout << "resource conformance passed\n";
    return 0;
}
