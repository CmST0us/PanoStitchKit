#include "internal/high_capacity_cpu_scope.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

#if defined(__linux__)
namespace {
void require(bool value) {
    if (!value) throw std::runtime_error("CPU affinity scope contract failed");
}
cpu_set_t current() {
    cpu_set_t mask;
    require(sched_getaffinity(0, sizeof(mask), &mask) == 0);
    return mask;
}
struct Restore {
    cpu_set_t mask;
    ~Restore() { sched_setaffinity(0, sizeof(mask), &mask); }
};
}
#endif

int main() try {
#if defined(__linux__)
    using panostitchkit::internal::HighCapacityCpuScope;
    cpu_set_t original;
    if (sched_getaffinity(0, sizeof(original), &original) != 0 ||
        sched_setaffinity(0, sizeof(original), &original) != 0)
        return 77;
    Restore restore{original};
    std::array<int, CPU_SETSIZE> capacities{};
    int maximum = 0, minimum = 0;
    bool known = true;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &original)) continue;
        std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity");
        file >> capacities[cpu];
        known &= capacities[cpu] > 0;
        maximum = std::max(maximum, capacities[cpu]);
        minimum = minimum ? std::min(minimum, capacities[cpu]) : capacities[cpu];
    }
    { HighCapacityCpuScope scope(false); auto mask = current(); require(CPU_EQUAL(&original, &mask)); }
    {
        HighCapacityCpuScope scope(true);
        auto mask = current();
        if (!known) require(CPU_EQUAL(&original, &mask));
        else for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            require(bool(CPU_ISSET(cpu, &mask)) ==
                    bool(CPU_ISSET(cpu, &original) && capacities[cpu] == maximum));
    }
    auto restored = current(); require(CPU_EQUAL(&original, &restored));
    try { HighCapacityCpuScope scope(true); throw 1; } catch (int) {}
    restored = current(); require(CPU_EQUAL(&original, &restored));
    // Even when faster CPUs exist, a scope may not escape a restricted mask.
    cpu_set_t restricted; CPU_ZERO(&restricted);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &original)) continue;
        if (!known || capacities[cpu] == minimum) CPU_SET(cpu, &restricted);
        if (!known) break;
    }
    require(sched_setaffinity(0, sizeof(restricted), &restricted) == 0);
    { HighCapacityCpuScope scope(true); auto mask = current(); require(CPU_EQUAL(&restricted, &mask)); }
    restored = current(); require(CPU_EQUAL(&restricted, &restored));
    std::cout << "CPU affinity: disabled, selection/fallback, restoration, restricted mask passed\n";
    return 0;
#else
    return 77;
#endif
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
}
