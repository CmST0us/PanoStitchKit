// Completion 契约：终态唯一、失败带原因、取消不等于完成、等待可跨线程。

#include <chrono>
#include <iostream>
#include <thread>

#include "pano/contracts/completion.hpp"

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

void testPendingUntilSignalled() {
    auto source = std::make_shared<CompletionSource>();
    Completion completion{source};
    CHECK(completion.state() == CompletionState::pending);
    CHECK(!completion.ready());
    source->signalReady();
    CHECK(completion.ready());
    CHECK(completion.wait().hasValue());
}

void testTerminalStateIsFinal() {
    auto source = std::make_shared<CompletionSource>();
    Completion completion{source};
    source->signalReady();
    // 一次提交只有一个结局：后续信号不能改写它。
    source->signalFailed(makeError(domain::contracts, ErrorCode::ioError, "晚到"));
    source->signalCancelled();
    CHECK(completion.state() == CompletionState::ready);
    CHECK(completion.error() == nullptr);
}

void testFailureCarriesReason() {
    auto source = std::make_shared<CompletionSource>();
    Completion completion{source};
    source->signalFailed(
        makeError(domain::platform, ErrorCode::deviceLost, "command buffer 失败"));
    CHECK(completion.state() == CompletionState::failed);
    CHECK(completion.error() != nullptr);
    if (completion.error()) {
        CHECK(completion.error()->code() == ErrorCode::deviceLost);
    }
    const Status waited = completion.wait();
    CHECK(!waited.hasValue());
    if (!waited) CHECK(waited.error().code() == ErrorCode::deviceLost);
}

void testCancellationIsDistinctFromFailure() {
    auto source = std::make_shared<CompletionSource>();
    Completion completion{source};
    source->signalCancelled();
    CHECK(completion.state() == CompletionState::cancelled);
    // 取消不是成功，也不是设备已经停止——调用方仍需 drain。
    CHECK(!completion.ready());
    const Status waited = completion.wait();
    CHECK(!waited.hasValue());
    if (!waited) CHECK(waited.error().code() == ErrorCode::cancelled);
}

void testWaitBlocksUntilAnotherThreadSignals() {
    auto source = std::make_shared<CompletionSource>();
    Completion completion{source};
    std::thread worker([source] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        source->signalReady();
    });
    // 等待必须真的阻塞到终态，而不是轮询后返回"还没好"。
    CHECK(completion.wait().hasValue());
    CHECK(completion.ready());
    worker.join();
}

void testDefaultCompletionIsImmediate() {
    // 纯 CPU 的同步结果不需要等待，但仍然经过同一个类型：调用方的代码
    // 不因后端是 CPU 还是 GPU 而分叉。
    Completion immediate = immediateCompletion();
    CHECK(immediate.ready());
    CHECK(immediate.wait().hasValue());
    CHECK(immediate.error() == nullptr);
}

}  // namespace

int main() {
    testPendingUntilSignalled();
    testTerminalStateIsFinal();
    testFailureCarriesReason();
    testCancellationIsDistinctFromFailure();
    testWaitBlocksUntilAnotherThreadSignals();
    testDefaultCompletionIsImmediate();

    if (failures != 0) {
        std::cerr << failures << " completion assertion(s) failed\n";
        return 1;
    }
    std::cout << "completion contracts passed\n";
    return 0;
}
