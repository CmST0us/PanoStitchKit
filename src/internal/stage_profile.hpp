#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace panostitchkit::internal {
// Opt-in wall-clock profiling; no arithmetic or scheduling changes when disabled.
class StageProfile {
    using Clock = std::chrono::steady_clock;
    bool enabled_;
    Clock::time_point previous_;

  public:
    StageProfile()
        : enabled_([] {
              const char *v = std::getenv("PSK_PROFILE");
              return v && *v == '1';
          }()) {
        if (enabled_)
            previous_ = Clock::now();
    }
    void mark(const char *stage) {
        if (!enabled_)
            return;
        const auto now = Clock::now();
        std::fprintf(stderr, "profile stage=%s ms=%.3f\n", stage,
                     std::chrono::duration<double, std::milli>(now - previous_).count());
        previous_ = now;
    }
};
} // namespace panostitchkit::internal
