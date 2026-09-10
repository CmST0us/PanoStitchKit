#pragma once
#include <cstdio>
#if defined(__linux__)
#include <array>
#include <fstream>
#include <sched.h>
#include <string>
#endif

namespace panostitchkit::internal {
// Optional latency preference, restricted to the caller's existing CPU mask.
// Missing topology, homogeneous CPUs or unavailable affinity leave it unchanged.
class HighCapacityCpuScope {
#if defined(__linux__)
    cpu_set_t previous_{};
    bool changed_ = false;
#endif
public:
    explicit HighCapacityCpuScope(bool enabled) {
#if defined(__linux__)
        if (!enabled || sched_getaffinity(0, sizeof(previous_), &previous_) != 0)
            return;
        // cpu_capacity describes topology, not the current frequency. Read it
        // once per encountered CPU on this stable worker, outside the hot loop.
        static thread_local auto capacities = [] {
            std::array<int, CPU_SETSIZE> values;
            values.fill(-1);
            return values;
        }();
        int maximum = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &previous_)) continue;
            auto& capacity = capacities[cpu];
            if (capacity < 0) {
                capacity = 0;
                std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity");
                file >> capacity;
            }
            if (capacity <= 0) return; // Do not guess when any allowed CPU is unknown.
            if (capacity > maximum) maximum = capacity;
        }
        cpu_set_t selected;
        CPU_ZERO(&selected);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &previous_) && capacities[cpu] == maximum)
                CPU_SET(cpu, &selected);
        if (CPU_COUNT(&selected) && CPU_COUNT(&selected) < CPU_COUNT(&previous_))
            changed_ = sched_setaffinity(0, sizeof(selected), &selected) == 0;
#else
        (void)enabled;
#endif
    }
    ~HighCapacityCpuScope() {
#if defined(__linux__)
        if (changed_ && sched_setaffinity(0, sizeof(previous_), &previous_) != 0)
            std::fputs("Cannot restore compensation worker CPU affinity\n", stderr);
#endif
    }
    HighCapacityCpuScope(const HighCapacityCpuScope&) = delete;
    HighCapacityCpuScope& operator=(const HighCapacityCpuScope&) = delete;
};
} // namespace panostitchkit::internal
