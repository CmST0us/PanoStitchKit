#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace pano {
// Opt-in diagnostic records. Nested scopes are inclusive and must not be summed.
// Set PANO_PROFILE=1 before starting the process; disabled scopes do not read clocks.
class ProfileScope {
public:
    explicit ProfileScope(std::string_view name) : name_(name) {
        if (enabled()) began_ = Clock::now();
    }
    ~ProfileScope() { finish(); }
    void finish() {
        if (!enabled() || done_) return;
        done_ = true;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - began_).count();
        std::fprintf(stderr, "PANO_PROFILE\t%.*s\t%.6f\n", static_cast<int>(name_.size()), name_.data(), ms);
    }
    static bool enabled() {
        static const bool value = [] { const char* p = std::getenv("PANO_PROFILE"); return p && std::string_view(p) == "1"; }();
        return value;
    }
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;
private:
    using Clock = std::chrono::steady_clock;
    std::string_view name_;
    Clock::time_point began_{};
    bool done_ = false;
};
} // namespace pano
