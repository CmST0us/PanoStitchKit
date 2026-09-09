#include "internal/row_worker_pool.hpp"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <system_error>

using panostitchkit::internal::RowWorkerPool;
static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
static void correctness() {
    RowWorkerPool pool(4);
    for (std::size_t rows : {0, 1, 7, 8, 9, 37, 257, 4096}) {
        std::vector<std::atomic<unsigned>> visits(rows);
        for (auto& value : visits) value.store(0);
        std::atomic<unsigned> calls{0};
        pool.run(rows, [&](std::size_t begin, std::size_t end) {
            require(begin <= end && end <= rows, "Invalid block geometry");
            ++calls;
            for (auto i = begin; i < end; ++i) ++visits[i];
        });
        require(calls != 0, "Even an empty range must invoke the callback");
        for (auto& value : visits) require(value == 1, "Row omitted or visited twice");
    }
    // Noncopyable callback state stays with the caller for the synchronous call.
    std::atomic<unsigned> observed{0};
    pool.run(199, [owned = std::make_unique<unsigned>(7), &observed](auto begin, auto end) {
        observed += *owned * unsigned(end-begin);
    });
    require(observed == 199 * 7, "Noncopyable callback lifetime failed");
    std::atomic<std::size_t> huge{0};
    pool.run(std::numeric_limits<std::size_t>::max(), [&](auto begin, auto end) { huge += end-begin; });
    require(huge == std::numeric_limits<std::size_t>::max(), "Chunk cursor overflowed");

    std::vector<std::atomic<unsigned>> nested(128 * 37);
    for (auto& value : nested) value.store(0);
    pool.run(128, [&](auto begin, auto end) {
        for (auto row = begin; row < end; ++row)
            pool.run(37, [&](auto first, auto last) {
                for (auto i = first; i < last; ++i) ++nested[row * 37 + i];
            });
    });
    for (auto& value : nested) require(value == 1, "Nested work omitted or visited twice");

    std::vector<std::thread> callers;
    std::atomic<unsigned> errors{0};
    for (unsigned caller = 0; caller < 8; ++caller) callers.emplace_back([&, caller] {
        try {
            for (unsigned iteration = 0; iteration < 60; ++iteration) {
                std::vector<std::atomic<unsigned>> visits(137);
                for (auto& value : visits) value.store(0);
                const bool expectedFailure = caller == 0 && iteration % 13 == 0;
                bool failed = false;
                try {
                    pool.run(visits.size(), [&](auto begin, auto end) {
                        if (expectedFailure && begin == 0) throw std::runtime_error("concurrent expected failure");
                        for (auto i = begin; i < end; ++i) ++visits[i];
                    });
                } catch (const std::runtime_error& e) {
                    failed = std::string(e.what()) == "concurrent expected failure";
                }
                require(failed == expectedFailure, "One job's exception affected another caller");
                if (expectedFailure) continue;
                for (auto& value : visits) require(value == 1, "Concurrent call lost or duplicated a row");
            }
        } catch (...) { ++errors; }
    });
    for (auto& caller : callers) caller.join();
    require(errors == 0, "Concurrent caller failed");

    std::atomic<int> active{0};
    bool caught = false;
    try {
        pool.run(512, [&](auto begin, auto) {
            struct Active {
                std::atomic<int>& count;
                explicit Active(std::atomic<int>& c) : count(c) { ++count; }
                ~Active() { --count; }
            } scope(active);
            if (begin == 0) throw std::runtime_error("expected worker failure");
            std::this_thread::yield();
        });
    } catch (const std::runtime_error& e) { caught = std::string(e.what()) == "expected worker failure"; }
    require(caught && active == 0, "Exception did not propagate after all callbacks stopped");
    caught = false;
    try {
        pool.run(32, [&](auto, auto) {
            pool.run(17, [](auto, auto) { throw std::runtime_error("expected nested failure"); });
        });
    } catch (const std::runtime_error& e) { caught = std::string(e.what()) == "expected nested failure"; }
    require(caught, "Nested exception did not propagate");
    std::atomic<unsigned> recovered{0};
    pool.run(211, [&](auto begin, auto end) { recovered += unsigned(end-begin); });
    require(recovered == 211, "Pool did not recover after exceptions");

    std::atomic<unsigned> live{0};
    unsigned launches = 0;
    caught = false;
    try {
        RowWorkerPool failing(5, [&](auto function) {
            if (++launches == 3) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
            return std::thread([&, function = std::move(function)] {
                ++live; function(); --live;
            });
        });
    } catch (const std::system_error&) { caught = true; }
    require(caught && launches == 3 && live == 0, "Partial worker creation did not join all started threads");
    RowWorkerPool single(1);
    unsigned sum = 0;
    single.run(99, [&](auto begin, auto end) { sum += unsigned(end-begin); });
    require(sum == 99, "Single worker fallback failed");
    std::cout << "correctness=passed rows=exactly_once nested=passed concurrent=passed"
                 " exceptions=passed recovery=passed partial_creation=passed\n";
}

template<class Function>
static void oldThreads(std::size_t rows, std::size_t count, Function&& function) {
    std::atomic<std::size_t> cursor{0};
    const auto chunk = std::max<std::size_t>(1, rows / (count * 8));
    std::vector<std::thread> workers;
    workers.reserve(count);
    for (std::size_t n=0;n<count;++n) workers.emplace_back([&] {
        for (;;) {
            const auto begin = cursor.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= rows) return;
            function(begin, std::min(rows, begin+chunk));
        }
    });
    for (auto& worker : workers) worker.join();
}
static void benchmark() {
    const auto concurrency = RowWorkerPool::defaultConcurrency();
    RowWorkerPool pool(concurrency);
    constexpr std::size_t iterations = 400, rows = 256, width = 32;
    std::vector<uint32_t> values(rows * width);
    auto fill = [&](auto begin, auto end) {
        for (auto row=begin;row<end;++row)
            for (std::size_t x=0;x<width;++x) values[row*width+x] = uint32_t((row*17+x*31)^0x357a);
    };
    for (int i=0;i<10;++i) pool.run(rows,fill);
    auto measure = [&](bool reusable) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i=0;i<iterations;++i) {
            if (reusable) pool.run(rows,fill);
            else oldThreads(rows,concurrency,fill);
        }
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/iterations;
    };
    const auto old = measure(false), current = measure(true);
    require(values[33] == uint32_t((17+31)^0x357a), "Benchmark output differs");
    std::cout << "workers=" << concurrency << " rows=" << rows << " iterations=" << iterations
              << " old_thread_us=" << old << " reusable_pool_us=" << current
              << " speedup=" << old/current << '\n';
}
int main(int argc,char** argv) try {
    correctness();
    if (argc == 2 && std::string(argv[1]) == "--benchmark") benchmark();
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
