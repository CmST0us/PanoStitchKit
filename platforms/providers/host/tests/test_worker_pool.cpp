// 常驻 worker 池的契约。
//
// 这个池替掉的是"每次调用现建 N-1 条线程、跑完 join"。替换只有在**语义完全
// 不变**的时候才是替换，所以这里钉的是那些语义：
//
//   * 每一行恰好被处理一次，区间连续且互不重叠——并行与串行逐位相同的前提；
//   * 调用方自己也参与，所以 N 路并行只要 N-1 条常驻线程；
//   * 嵌套调用**完全内联**，不是少分几块——否则机器被超订成 N×N；
//   * 回调抛出时异常在调用线程上重抛，而不是穿过 worker 线程（那是 terminate），
//     并且池在那之后仍然可用。
//
// 「真的并行了」这一条单独验：只断言"每行处理了一次"的话，一个完全串行的
// 实现也会通过，而那正是要替掉的东西的反面。

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pano/platforms/host/parallel_for.hpp"
#include "pano/platforms/host/worker_pool.hpp"

namespace {

using pano::platforms::host::HostWorkerPool;
using pano::platforms::host::kTargetChunksPerWorker;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// 每一行被处理了几次。并行写不同下标是安全的；用 atomic 只是为了让
// "同一行被处理两次"变成可观测的事实而不是数据竞争。
std::vector<int> visitCounts(HostWorkerPool& pool, std::size_t rows) {
    std::vector<std::atomic<int>> counters(rows);
    for (auto& counter : counters) counter.store(0);
    pool.run(rows, [&counters](std::size_t begin, std::size_t end) {
        for (std::size_t row = begin; row < end; ++row) {
            counters[row].fetch_add(1, std::memory_order_relaxed);
        }
    });
    std::vector<int> out(rows);
    for (std::size_t row = 0; row < rows; ++row) out[row] = counters[row].load();
    return out;
}

}  // namespace

int main() {
    std::printf("常驻 worker 池的契约\n");

    const std::size_t hardware = HostWorkerPool::defaultConcurrency();
    std::printf("  硬件并行度 %zu\n", hardware);

    // ---- 每一行恰好一次 ----
    {
        HostWorkerPool pool{4};
        constexpr std::size_t kRows = 1000;
        const std::vector<int> counts = visitCounts(pool, kRows);
        bool exactlyOnce = true;
        for (int count : counts) {
            if (count != 1) exactlyOnce = false;
        }
        check(exactlyOnce, "每一行恰好被处理一次");
        check(pool.runCount() == 1U, "派发计数加一");
        check(pool.inlineRunCount() == 0U, "这一次不是内联的");
    }

    // ---- 区间连续、互不重叠 ----
    //
    // 上面那条只看"每行一次"，一个把区间切碎成单行的实现照样通过。这条钉的是
    // 区间本身：[begin, end) 必须是真区间，而且拼起来正好覆盖全程。
    {
        HostWorkerPool pool{4};
        constexpr std::size_t kRows = 997;  // 素数：分块必然除不尽
        std::mutex mutex;
        std::vector<std::pair<std::size_t, std::size_t>> intervals;
        pool.run(kRows, [&](std::size_t begin, std::size_t end) {
            std::lock_guard<std::mutex> lock(mutex);
            intervals.emplace_back(begin, end);
        });
        std::sort(intervals.begin(), intervals.end());
        bool contiguous = !intervals.empty() && intervals.front().first == 0U &&
            intervals.back().second == kRows;
        for (std::size_t at = 1; at < intervals.size(); ++at) {
            if (intervals[at].first != intervals[at - 1].second) {
                contiguous = false;
            }
            if (intervals[at].first >= intervals[at].second) contiguous = false;
        }
        check(contiguous, "区间连续、非空、恰好覆盖全程");

        // ---- 块必须**远**小于等分的一份 ----
        //
        // 第一版这里写的是 `intervals.size() > 4`（worker 数）。静态等分给出
        // 4 份加一个余数 = 5 块，照样通过——变异测试当场指出那条断言拦不住
        // "改成一人一份"。真正的性质是单块的大小：动态分块下每个 worker 要抢
        // 大约 `kTargetChunksPerWorker` 块，所以单块约为等分的 1/8。
        std::size_t largest = 0;
        for (const auto& interval : intervals) {
            largest = std::max(largest, interval.second - interval.first);
        }
        const std::size_t expectedChunk = kRows / (4U * kTargetChunksPerWorker);
        std::printf("  %zu 块，最大一块 %zu 行（等分会是 %zu 行）\n",
                    intervals.size(), largest, kRows / 4U);
        check(largest <= expectedChunk,
              "最大一块不超过目标块大小（动态分块，不是静态等分）");
        check(intervals.size() >= 4U * kTargetChunksPerWorker - 1U,
              "块数约为 worker 数乘以每 worker 的目标块数");
    }

    // ---- 真的并行了 ----
    //
    // 只验"每行一次"的话，一个完全串行的实现也会通过，而那正是要替掉的东西
    // 的反面。这里数参与的线程号。
    if (hardware > 1U) {
        HostWorkerPool pool{4};
        std::mutex mutex;
        std::set<std::thread::id> threads;
        // 每块故意慢一点，让别的 worker 有机会抢到块。**不用 sleep**：
        // sleep 会让这条断言依赖调度延迟，而忙等只依赖它真的在另一条线程上跑。
        pool.run(4096, [&](std::size_t begin, std::size_t end) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                threads.insert(std::this_thread::get_id());
            }
            volatile std::size_t sink = 0;
            for (std::size_t row = begin; row < end; ++row) {
                for (int spin = 0; spin < 200; ++spin) sink = sink + row;
            }
        });
        std::printf("  参与的线程数 %zu\n", threads.size());
        check(threads.size() > 1U, "不止一条线程参与（真的并行了）");
        check(threads.count(std::this_thread::get_id()) == 1U,
              "调用线程自己也参与了，没有空等");
    }

    // ---- 嵌套调用完全内联 ----
    {
        HostWorkerPool pool{4};
        std::atomic<int> innerRanges{0};
        std::atomic<std::size_t> innerSpan{0};
        pool.run(1000, [&](std::size_t, std::size_t) {
            pool.run(64, [&](std::size_t innerBegin, std::size_t innerEnd) {
                innerRanges.fetch_add(1, std::memory_order_relaxed);
                innerSpan.store(innerEnd - innerBegin, std::memory_order_relaxed);
            });
        });
        // 嵌套的每一次都只应该看到**一整段**：不是少分几块，是完全不参与调度。
        check(innerSpan.load() == 64U, "嵌套调用拿到的是完整区间");
        check(pool.inlineRunCount() >= static_cast<std::size_t>(
                                           innerRanges.load()),
              "嵌套的那些都记成了内联");
    }

    // ---- 行数太少 / 只有一个 worker 时内联 ----
    {
        HostWorkerPool single{1};
        const std::vector<int> counts = visitCounts(single, 1000);
        bool exactlyOnce = true;
        for (int count : counts) {
            if (count != 1) exactlyOnce = false;
        }
        check(exactlyOnce, "单 worker 下每一行仍然恰好一次");
        check(single.inlineRunCount() == 1U, "单 worker 直接内联");

        HostWorkerPool pool{4};
        (void)visitCounts(pool, 4);
        check(pool.inlineRunCount() == 1U, "行数太少时内联");
    }

    // ---- 零行：回调一次都不调 ----
    {
        HostWorkerPool pool{4};
        int calls = 0;
        pool.run(0, [&calls](std::size_t, std::size_t) { ++calls; });
        check(calls == 0, "零行时回调一次都不调");
        check(pool.runCount() == 0U, "零行不算一次派发");
    }

    // ---- 回调抛出：在调用线程上重抛，之后池仍可用 ----
    {
        HostWorkerPool pool{4};
        bool caught = false;
        try {
            pool.run(1000, [](std::size_t begin, std::size_t) {
                if (begin == 0U) throw std::runtime_error("boom");
                // 其余块什么都不做：让"第一个异常被记下、其余尽快停手"这条
                // 路真的被走到。
            });
        } catch (const std::runtime_error& error) {
            caught = std::string{error.what()} == "boom";
        }
        check(caught, "回调的异常在调用线程上重抛，不穿过 worker 线程");

        // **抛完之后池还能用。** 取消标记、队列、remaining 全都要回到干净状态；
        // 漏掉任何一样都会让下一次派发挂住或少跑几块，而那不会报错。
        const std::vector<int> counts = visitCounts(pool, 1000);
        bool exactlyOnce = true;
        for (int count : counts) {
            if (count != 1) exactlyOnce = false;
        }
        check(exactlyOnce, "抛出之后池仍然可用，下一次每行仍恰好一次");
    }

    // ---- 连续多次派发 ----
    //
    // 常驻池的全部意义就在这里：同一组线程被反复使用。跑很多次而不是一次，
    // 才能暴露"上一次的 job 没出队"这类只在第二次之后显形的错。
    {
        HostWorkerPool pool{4};
        bool allGood = true;
        for (int round = 0; round < 200; ++round) {
            const std::vector<int> counts = visitCounts(pool, 64);
            for (int count : counts) {
                if (count != 1) allGood = false;
            }
        }
        check(allGood, "连续 200 次派发每次都正确");
        check(pool.runCount() == 200U, "派发计数对得上");
    }

    // ---- 空闲时析构 ----
    {
        { HostWorkerPool idle{4}; }
        check(true, "空闲的池能干净地析构（跑到这里就是没挂）");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
