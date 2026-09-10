// 有界队列契约：close 与 cancel 语义不同、容量即背压、唤醒所有等待者。

#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

#include "pano/runtime/channel.hpp"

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

void testZeroCapacityIsRejected() {
    // 容量为零不是"无界"，是永远无法推进。
    CHECK(!BoundedChannel<int>::make(0));
    auto ok = BoundedChannel<int>::make(1);
    CHECK(ok.hasValue());
}

void testFifoOrder() {
    auto channel = BoundedChannel<int>::make(8);
    CHECK(channel.hasValue());
    if (!channel) return;
    for (int value = 0; value < 8; ++value) {
        CHECK(channel.value()->push(value));
    }
    for (int value = 0; value < 8; ++value) {
        auto item = channel.value()->pop();
        CHECK(item.has_value());
        if (item) CHECK(*item == value);
    }
}

void testCloseDrainsRemainingItems() {
    auto channel = BoundedChannel<int>::make(4);
    CHECK(channel.hasValue());
    if (!channel) return;
    CHECK(channel.value()->push(1));
    CHECK(channel.value()->push(2));
    channel.value()->close();

    // close 是 EOF：已排队的项必须走完，尾帧不能丢。
    auto first = channel.value()->pop();
    CHECK(first.has_value() && *first == 1);
    auto second = channel.value()->pop();
    CHECK(second.has_value() && *second == 2);
    // 取完之后才返回空。
    CHECK(!channel.value()->pop().has_value());
    // close 之后不再接收新项。
    CHECK(!channel.value()->push(3));
}

void testCancelDiscardsRemainingItems() {
    auto channel = BoundedChannel<int>::make(4);
    CHECK(channel.hasValue());
    if (!channel) return;
    CHECK(channel.value()->push(1));
    CHECK(channel.value()->push(2));
    channel.value()->cancel();

    // cancel 是放弃：已排队的项被丢弃，不再产出结果。
    CHECK(!channel.value()->pop().has_value());
    CHECK(channel.value()->size() == 0);
    CHECK(!channel.value()->push(3));
}

void testCapacityBlocksProducer() {
    auto channel = BoundedChannel<int>::make(2);
    CHECK(channel.hasValue());
    if (!channel) return;
    CHECK(channel.value()->push(1));
    CHECK(channel.value()->push(2));

    // 队列满时生产者阻塞在 push 上，而不是在自己那边无界缓存。
    std::atomic<bool> pushed{false};
    std::thread producer([&] {
        (void)channel.value()->push(3);
        pushed = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(!pushed.load());

    auto consumed = channel.value()->pop();
    CHECK(consumed.has_value());
    producer.join();
    CHECK(pushed.load());
}

void testCancelWakesBlockedProducerAndConsumer() {
    auto channel = BoundedChannel<int>::make(1);
    CHECK(channel.hasValue());
    if (!channel) return;
    CHECK(channel.value()->push(1));

    std::atomic<int> woken{0};
    std::thread producer([&] {
        // 队列已满，阻塞在 push。
        (void)channel.value()->push(2);
        ++woken;
    });

    auto empty = BoundedChannel<int>::make(1);
    CHECK(empty.hasValue());
    if (!empty) return;
    std::thread consumer([&] {
        // 队列为空，阻塞在 pop。
        (void)empty.value()->pop();
        ++woken;
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(woken.load() == 0);

    // 取消必须唤醒两侧，而不是让它们各自超时。
    channel.value()->cancel();
    empty.value()->cancel();
    producer.join();
    consumer.join();
    CHECK(woken.load() == 2);
}

void testMultiProducerMultiConsumer() {
    auto channel = BoundedChannel<int>::make(4);
    CHECK(channel.hasValue());
    if (!channel) return;
    constexpr int kPerProducer = 200;
    constexpr int kProducers = 3;

    std::vector<std::thread> producers;
    for (int index = 0; index < kProducers; ++index) {
        producers.emplace_back([&, index] {
            for (int value = 0; value < kPerProducer; ++value) {
                (void)channel.value()->push(index * kPerProducer + value);
            }
        });
    }
    std::atomic<int> consumed{0};
    std::vector<std::thread> consumers;
    for (int index = 0; index < 2; ++index) {
        consumers.emplace_back([&] {
            while (auto item = channel.value()->pop()) ++consumed;
        });
    }
    for (std::thread& producer : producers) producer.join();
    channel.value()->close();
    for (std::thread& consumer : consumers) consumer.join();
    // 一项都不能丢。
    CHECK(consumed.load() == kPerProducer * kProducers);
}

}  // namespace

int main() {
    testZeroCapacityIsRejected();
    testFifoOrder();
    testCloseDrainsRemainingItems();
    testCancelDiscardsRemainingItems();
    testCapacityBlocksProducer();
    testCancelWakesBlockedProducerAndConsumer();
    testMultiProducerMultiConsumer();

    if (failures != 0) {
        std::cerr << failures << " channel assertion(s) failed\n";
        return 1;
    }
    std::cout << "bounded channel contracts passed\n";
    return 0;
}
