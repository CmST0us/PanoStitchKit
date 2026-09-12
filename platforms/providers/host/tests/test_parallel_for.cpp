// `parallelForRows` 这个**入口**的语义，两个平台同一份断言。
//
// `test_worker_pool.cpp` 验的是 Linux 那条路的池对象。这个用例验的是入口本身，
// 于是 Apple 那条 `dispatch_apply` 的路也被同一批断言管着——而它此前**没有嵌套
// 内联那道闸**：一个已经在 worker 上跑的回调再要一次 N 路并行，会把机器超订成
// N×N。数值结果不会因此变（区间互不重叠），吞吐会，而且只在 Apple 上会。
//
// 这就是"同一段代码在两个平台上并行行为不同"最难发现的形态：两边都跑得出正确
// 结果，只有一边慢，而慢的原因藏在一个平台专属的分支里。

#include <atomic>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "pano/platforms/host/parallel_for.hpp"

namespace {

using namespace pano::platforms::host;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    std::printf("parallelForRows 的入口语义\n");

    constexpr std::size_t kRows = 4096;

    // ---- 每一行恰好被访问一次 ----
    //
    // 这是并行与串行逐位相同的前提：区间互不重叠、也不漏。
    {
        std::vector<std::atomic<int>> visits(kRows);
        parallelForRows(kRows, [&](std::size_t begin, std::size_t end) {
            for (std::size_t row = begin; row < end; ++row) {
                visits[row].fetch_add(1, std::memory_order_relaxed);
            }
        });
        bool exactlyOnce = true;
        for (const std::atomic<int>& count : visits) {
            if (count.load(std::memory_order_relaxed) != 1) exactlyOnce = false;
        }
        check(exactlyOnce, "每一行恰好一次");
    }

    // ---- 真的并行了 ----
    //
    // **非空对照。** 少了这条，下面"嵌套内联"那一段可以靠"什么都不并行"通过。
    //
    // 回调里要有**真活**：只加一把锁再插一个 id 的话，`dispatch_apply` 完全
    // 可能把所有迭代都跑在调用线程上（它被允许这么做），于是这一条会在 Apple
    // 上假失败——而失败的原因是夹具太轻，不是并行没生效。
    {
        std::mutex mutex;
        std::set<std::thread::id> threads;
        std::atomic<double> sink{0.0};
        parallelForRows(kRows, [&](std::size_t begin, std::size_t end) {
            double local = 0.0;
            for (std::size_t row = begin; row < end; ++row) {
                for (int step = 0; step < 400; ++step) {
                    local += static_cast<double>((row * 31U + step) % 97U);
                }
            }
            sink.fetch_add(local, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(mutex);
            threads.insert(std::this_thread::get_id());
        });
        std::printf("  参与的线程数 %zu\n", threads.size());
        check(sink.load() > 0.0, "回调真的算了东西");
        // 单核机器上这一条不成立，但那样的机器上并行本身也无从谈起。
        if (std::thread::hardware_concurrency() > 1U) {
            check(threads.size() > 1U, "不止一条线程参与（真的并行了）");
        }
    }

    // ---- 嵌套调用完全内联 ----
    {
        const std::size_t inlineBefore = parallelForRowsInlineRunCount();
        std::atomic<std::size_t> innerCalls{0};
        std::atomic<std::size_t> innerSpan{0};
        std::atomic<std::size_t> innerRanges{0};
        parallelForRows(kRows, [&](std::size_t, std::size_t) {
            innerCalls.fetch_add(1, std::memory_order_relaxed);
            parallelForRows(1024, [&](std::size_t innerBegin,
                                      std::size_t innerEnd) {
                innerRanges.fetch_add(1, std::memory_order_relaxed);
                innerSpan.store(innerEnd - innerBegin,
                                std::memory_order_relaxed);
            });
        });
        // 内层每一次都只看到**一整段**：不是少分几块，是完全不参与调度。
        check(innerSpan.load() == 1024U, "嵌套调用拿到的是完整区间");
        // 内层的区间数正好等于内层被调用的次数——每次一段。
        check(innerRanges.load() == innerCalls.load(),
              "嵌套的每一次只产生一个区间");
        // 内层的每一次都记成了内联。
        const std::size_t inlined =
            parallelForRowsInlineRunCount() - inlineBefore;
        std::printf("  外层块数 %zu，内联计数增量 %zu\n", innerCalls.load(),
                    inlined);
        check(inlined >= innerCalls.load(), "嵌套的那些都记成了内联");
        // 对照：外层**不是**内联。它比内层多出来的那一次就是外层本身，
        // 而外层不该被计入。
        check(inlined == innerCalls.load(),
              "只有内层被内联，外层没有");
    }

    // ---- 行数太少时内联 ----
    {
        const std::size_t inlineBefore = parallelForRowsInlineRunCount();
        std::size_t ranges = 0;
        parallelForRows(kMinimumParallelRows - 1U,
                        [&](std::size_t, std::size_t) { ++ranges; });
        check(ranges == 1U, "行数不够时只有一个区间");
        check(parallelForRowsInlineRunCount() - inlineBefore == 1U,
              "行数不够那一次记成了内联");
    }

    // ---- 零行不调用回调 ----
    {
        const std::size_t runsBefore = parallelForRowsRunCount();
        bool called = false;
        parallelForRows(0U, [&](std::size_t, std::size_t) { called = true; });
        check(!called, "零行不调用回调");
        // 它连一次 run 都不算：调用方问"跑了几次"时，一次空调用不该出现在里面。
        check(parallelForRowsRunCount() == runsBefore, "零行不计一次 run");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
