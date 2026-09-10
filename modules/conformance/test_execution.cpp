// 执行与并发的一致性测试。
//
// 这些性质在同步替身上根本不存在，因此这里用真实的工作线程：队列满的
// 背压、取消唤醒等待者、N 失败时 N+1 仍在途、drain 之后队列必然为空、
// 设备丢失后资源被隔离。

#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

#include "pano/platform/device_session.hpp"
#include "pano/runtime/session.hpp"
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

// 一个可由测试控制何时结束的任务。
struct Gate {
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        opened.wait(lock, [this] { return open; });
    }
    void release() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            open = true;
        }
        opened.notify_all();
    }
    std::mutex mutex;
    std::condition_variable opened;
    bool open = false;
};

void testQueueFullIsBackpressureNotFailure() {
    BoundedExecutor executor{2};
    Gate gate;
    // 占住唯一的工作线程。
    auto first = executor.trySubmit([&gate] {
        gate.wait();
        return success();
    });
    CHECK(first.hasValue());
    auto second = executor.trySubmit([] { return success(); });
    CHECK(second.hasValue());

    // 第三个超过容量：wouldBlock 是背压信号，调用方等 credit 后重试，
    // 而不是把任务无界地缓存在自己那边。
    auto third = executor.trySubmit([] { return success(); });
    CHECK(!third);
    if (!third) CHECK(third.error().code() == ErrorCode::wouldBlock);

    gate.release();
    CHECK(executor.drain().hasValue());
    // drain 返回后队列必然为空。
    CHECK(executor.inFlight() == 0);
    CHECK(first.value().ready());
    CHECK(second.value().ready());
}

void testCancelWakesAllWaiters() {
    BoundedExecutor executor{1};
    Gate gate;
    auto blocking = executor.trySubmit([&gate] {
        gate.wait();
        return success();
    });
    CHECK(blocking.hasValue());

    // 两个线程都在等 credit。取消必须把它们都唤醒，而不是让它们靠
    // 各自超时逃出去。
    std::atomic<int> woken{0};
    std::atomic<int> cancelled{0};
    std::thread a([&] {
        const Status result = executor.awaitCredit();
        ++woken;
        if (!result && result.error().code() == ErrorCode::cancelled) {
            ++cancelled;
        }
    });
    std::thread b([&] {
        const Status result = executor.awaitCredit();
        ++woken;
        if (!result && result.error().code() == ErrorCode::cancelled) {
            ++cancelled;
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(woken.load() == 0);

    executor.cancel();
    a.join();
    b.join();
    CHECK(woken.load() == 2);
    CHECK(cancelled.load() == 2);

    // 取消后不再接收新任务。
    auto rejected = executor.trySubmit([] { return success(); });
    CHECK(!rejected);
    if (!rejected) CHECK(rejected.error().code() == ErrorCode::cancelled);

    gate.release();
    CHECK(executor.drain().hasValue());
}

void testCancelledTaskStillReachesTerminalState() {
    BoundedExecutor executor{4};
    Gate gate;
    auto blocking = executor.trySubmit([&gate] {
        gate.wait();
        return success();
    });
    CHECK(blocking.hasValue());
    auto queued = executor.trySubmit([] { return success(); });
    CHECK(queued.hasValue());

    executor.cancel();
    gate.release();
    CHECK(executor.drain().hasValue());

    // 已排队的任务在取消后仍然走到终态——否则等它的人会永远挂着。
    // 取消不是成功。
    CHECK(queued.value().state() == CompletionState::cancelled);
    CHECK(!queued.value().ready());
    const Status waited = queued.value().wait();
    CHECK(!waited.hasValue());
    if (!waited) CHECK(waited.error().code() == ErrorCode::cancelled);
}

void testFailureOfNWhileNextIsInFlight() {
    // 这是状态提交契约的核心场景：第 N 帧失败时，第 N+1 帧的设备任务
    // 已经提交出去了。会话必须丢弃 N+1 的候选状态并停止推进，而不是
    // 让半帧成功污染下一帧。
    BoundedExecutor executor{4};
    SessionCoordinator session{ClipID{1}, Epoch{1}};

    const auto frameSet = [](std::uint64_t sequence) {
        std::vector<CameraObservation> observations;
        observations.push_back(CameraObservation{
            CameraID{1},
            MediaTime::makeUnchecked(static_cast<std::int64_t>(sequence), 90000,
                                     clocks::presentation),
            ImageSurface{}});
        return FrameSet{FrameID{ClipID{1}, Epoch{1}, sequence},
                        std::move(observations)};
    };

    CHECK(session.accept(frameSet(0)).hasValue());
    CHECK(session.accept(frameSet(1)).hasValue());
    CHECK(session.recordCandidate(FrameID{ClipID{1}, Epoch{1}, 1},
                                  StageStateCandidate{StageID{2}, 0x11, true})
              .hasValue());

    Gate gate;
    auto inFlight = executor.trySubmit([&gate] {
        gate.wait();
        return success();
    });
    CHECK(inFlight.hasValue());

    // 第 0 帧失败。
    CHECK(session.fail(FrameID{ClipID{1}, Epoch{1}, 0},
                       makeError(domain::platform, ErrorCode::deviceLost,
                                 "第 0 帧渲染失败"))
              .hasValue());
    CHECK(session.state() == SessionState::failing);

    // 第 1 帧的候选状态已被丢弃：它依赖被污染的历史。
    CHECK(!session.commit(FrameID{ClipID{1}, Epoch{1}, 1}).hasValue());
    // 也不再接收第 2 帧。
    CHECK(!session.accept(frameSet(2)).hasValue());

    // 失败通知不意味着硬件已经停止：仍需 drain 才能安全归还资源。
    CHECK(!inFlight.value().ready());
    gate.release();
    CHECK(executor.drain().hasValue());
    CHECK(inFlight.value().ready());

    CHECK(session.finishCancel().hasValue());
    CHECK(session.state() == SessionState::failed);
    // v1 不尝试自动重跑被污染的会话。
    CHECK(!session.accept(frameSet(0)).hasValue());
}

void testFailedTaskPropagatesThroughCompletion() {
    BoundedExecutor executor{2};
    auto failing = executor.trySubmit([] {
        return Status{makeError(domain::platform, ErrorCode::deviceLost,
                                "command buffer 失败")};
    });
    CHECK(failing.hasValue());
    if (!failing) return;
    const Status waited = failing.value().wait();
    CHECK(!waited.hasValue());
    if (!waited) CHECK(waited.error().code() == ErrorCode::deviceLost);
    CHECK(executor.drain().hasValue());
}

void testAllocatorRespectsBudget() {
    auto pool = FakeResourcePool::make(kDeviceShared, Access::deviceWrite);
    BudgetedAllocator allocator{pool, 4096};

    auto first = allocator.allocate(2048, Access::deviceWrite);
    CHECK(first.hasValue());
    CHECK(allocator.reservedBytes() == 2048);

    // 超预算时给出缺口，而不是先分配再等别处失败。
    auto over = allocator.allocate(4096, Access::deviceWrite);
    CHECK(!over);
    if (!over) {
        CHECK(over.error().code() == ErrorCode::insufficientMemory);
        CHECK(over.error().context().size() == 3);
    }
    CHECK(allocator.reservedBytes() == 2048);
}

void testDeviceSessionBindsCapabilities() {
    auto pool = FakeResourcePool::make(kDeviceShared, Access::deviceRead);
    auto services = std::make_shared<FakeDeviceServices>(pool, 0, 2);

    ProviderRegistry registry;
    auto interop = std::make_shared<FakeInterop>();
    CHECK(registry.add<ResourceInterop>("fake.interop", BackendDeviceID{10},
                                        interop)
              .hasValue());

    DeviceSession session{BackendDeviceID{10}, services, registry};
    CHECK(session.device() == BackendDeviceID{10});
    auto bound = session.bind<ResourceInterop>();
    CHECK(bound.hasValue());
    if (bound) CHECK(bound.value().get() == interop.get());

    // 没注册的能力绑不出来。
    CHECK(!session.bind<ResourceAccess>());

    // 设备丢失后不能再绑定：拿到句柄再去用它才是更难查的问题。
    services->loseDevice();
    CHECK(services->deviceLost());
    auto after_loss = session.bind<ResourceInterop>();
    CHECK(!after_loss);
    if (!after_loss) {
        CHECK(after_loss.error().code() == ErrorCode::deviceLost);
    }
}

void testDrainLeavesQueueEmpty() {
    BoundedExecutor executor{4};
    std::atomic<int> completed{0};
    for (int index = 0; index < 4; ++index) {
        auto submitted = executor.trySubmit([&completed] {
            ++completed;
            return success();
        });
        CHECK(submitted.hasValue());
    }
    CHECK(executor.drain().hasValue());
    // 尾部任务全部执行完毕，队列为空——这正是 EOF 之后可以安全收尾的依据。
    CHECK(completed.load() == 4);
    CHECK(executor.inFlight() == 0);
}

}  // namespace

int main() {
    testQueueFullIsBackpressureNotFailure();
    testCancelWakesAllWaiters();
    testCancelledTaskStillReachesTerminalState();
    testFailureOfNWhileNextIsInFlight();
    testFailedTaskPropagatesThroughCompletion();
    testAllocatorRespectsBudget();
    testDeviceSessionBindsCapabilities();
    testDrainLeavesQueueEmpty();

    if (failures != 0) {
        std::cerr << failures << " execution assertion(s) failed\n";
        return 1;
    }
    std::cout << "execution conformance passed\n";
    return 0;
}
