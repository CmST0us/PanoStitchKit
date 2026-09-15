#pragma once

#include "pano/core/time.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string_view>
#include <thread>

namespace pano {
// Opt-in process timeline. No clock reads, formatting or thread lookup when off.
// TSV: wall_us, thread, phase, name, pts_value, pts_scale, pts_clock, source, detail.
// wall_us uses steady_clock; PTS remains an exact rational with its clock domain.
// Source identifies a live instance/command only, not a stable cross-run ID.
class Timeline {
public:
    static bool enabled() noexcept {
        static const bool on = [] { const char* p = std::getenv("PANO_TIMELINE");
            return p && std::string_view(p) == "1"; }();
        return on;
    }
    static MediaTime& current() noexcept { static thread_local MediaTime pts; return pts; }
    static void event(std::string_view name, MediaTime pts = {}, std::uintptr_t source = 0,
                      std::int64_t detail = 0, char phase = 'I') noexcept {
        if (!enabled()) return;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        static thread_local const auto thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
        std::fprintf(stderr, "PANO_TRACE\t%lld\t%llu\t%c\t%.*s\t%lld\t%d\t%u\t%llu\t%lld\n",
            static_cast<long long>(us), static_cast<unsigned long long>(thread), phase,
            static_cast<int>(name.size()), name.data(), static_cast<long long>(pts.value()),
            pts.timescale(), pts.clock().value(), static_cast<unsigned long long>(source),
            static_cast<long long>(detail));
    }
};
class TimelineScope {
public:
    explicit TimelineScope(std::string_view name, MediaTime pts = Timeline::current(),
                           std::uintptr_t source = 0) noexcept
        : name_(name), pts_(pts), source_(source) {
        if (Timeline::enabled()) {
            previous_ = Timeline::current(); Timeline::current() = pts_;
            Timeline::event(name_, pts_, source_, 0, 'B');
        }
    }
    ~TimelineScope() { finish(); }
    void finish() noexcept {
        if (done_ || !Timeline::enabled()) return;
        Timeline::event(name_, pts_, source_, 0, 'E');
        Timeline::current() = previous_; done_ = true;
    }
    TimelineScope(const TimelineScope&) = delete;
    TimelineScope& operator=(const TimelineScope&) = delete;
private:
    std::string_view name_;
    MediaTime pts_, previous_;
    std::uintptr_t source_;
    bool done_ = false;
};
} // namespace pano
