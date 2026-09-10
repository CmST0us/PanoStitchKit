#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#if defined(__linux__)
#include <sched.h>
#include <time.h>
#endif
namespace panostitchkit::internal {
// Opt-in wall-clock profiling; no arithmetic or scheduling changes when disabled.
class StageProfile {
    using Clock = std::chrono::steady_clock;
    bool enabled_;
    Clock::time_point previous_;
#if defined(__linux__)
    bool thread_enabled_ = false;
    double previous_thread_ms_ = 0;
    int previous_cpu_ = -1;
    static bool threadTime(double& ms) noexcept {
        timespec value{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0)
            return false;
        ms = double(value.tv_sec) * 1000.0 + double(value.tv_nsec) * 1e-6;
        return true;
    }
#endif

  public:
    StageProfile()
        : enabled_([] {
              const char *v = std::getenv("PSK_PROFILE");
              return v && *v == '1';
          }()) {
        if (enabled_) {
            previous_ = Clock::now();
#if defined(__linux__)
            const char* detail = std::getenv("PSK_PROFILE_THREAD");
            thread_enabled_ = detail && *detail == '1' && threadTime(previous_thread_ms_);
            if (thread_enabled_)
                previous_cpu_ = sched_getcpu();
#endif
        }
    }
    void mark(const char *stage) {
        if (!enabled_)
            return;
        const auto now = Clock::now();
        const auto wall = std::chrono::duration<double, std::milli>(now - previous_).count();
#if defined(__linux__)
        double cpu_time = 0;
        if (thread_enabled_ && threadTime(cpu_time)) {
            const int cpu = sched_getcpu();
            // This thread only: worker-pool CPU time is not included. CPU IDs
            // are endpoint samples, not a scheduler trace of the whole interval.
            std::fprintf(stderr, "profile stage=%s ms=%.3f thread_ms=%.3f start_cpu=%d end_cpu=%d\n",
                         stage, wall, cpu_time - previous_thread_ms_, previous_cpu_, cpu);
            previous_thread_ms_ = cpu_time;
            previous_cpu_ = cpu;
            previous_ = now;
            return;
        }
        thread_enabled_ = false;
#endif
        std::fprintf(stderr, "profile stage=%s ms=%.3f\n", stage, wall);
        previous_ = now;
    }
};
} // namespace panostitchkit::internal
