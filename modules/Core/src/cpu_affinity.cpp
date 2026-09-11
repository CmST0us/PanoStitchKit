#include "pano/core/cpu_affinity.hpp"

#include <cstdio>

#if defined(__linux__)
#include <sched.h>

#include <array>
#include <fstream>
#include <string>
#endif

namespace pano {
namespace {
#if defined(__linux__)
static_assert(sizeof(cpu_set_t) <= 128,
              "previous_ 的大小要容得下 cpu_set_t；CPU_SETSIZE 变大时这里要跟着改");

// 每个 CPU 的 cpu_capacity 只读一次。**拓扑不随频率变**，所以缓存是安全的；
// 放在线程局部里是为了不引入一把锁。
int capacityOf(int cpu) {
    static thread_local std::array<int, CPU_SETSIZE> cache = [] {
        std::array<int, CPU_SETSIZE> values{};
        values.fill(-1);
        return values;
    }();
    int& capacity = cache[static_cast<std::size_t>(cpu)];
    if (capacity < 0) {
        capacity = 0;
        std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                           "/cpu_capacity");
        file >> capacity;
    }
    return capacity;
}
#endif
}  // namespace

HighCapacityCpuScope::HighCapacityCpuScope(bool enabled) noexcept {
#if defined(__linux__)
    auto* previous = reinterpret_cast<cpu_set_t*>(previous_);
    if (!enabled || sched_getaffinity(0, sizeof(cpu_set_t), previous) != 0) {
        return;
    }
    int maximum = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, previous)) continue;
        const int capacity = capacityOf(cpu);
        // **任何一个允许的 CPU 容量未知，就整体不动。** 猜一个的后果是把工作
        // 钉在恰好读得到容量的那几个核上，而那与"选最大的"没有关系。
        if (capacity <= 0) return;
        if (capacity > maximum) maximum = capacity;
    }
    cpu_set_t selected;
    CPU_ZERO(&selected);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, previous) && capacityOf(cpu) == maximum) {
            CPU_SET(cpu, &selected);
        }
    }
    // 同构机器上 selected == previous，这时**不要**调用 setaffinity：
    // 那是一次没有意义的系统调用，而且会让 narrowed() 谎称收窄过。
    if (CPU_COUNT(&selected) > 0 &&
        CPU_COUNT(&selected) < CPU_COUNT(previous)) {
        narrowed_ = sched_setaffinity(0, sizeof(selected), &selected) == 0;
    }
#else
    (void)enabled;
#endif
}

HighCapacityCpuScope::~HighCapacityCpuScope() {
#if defined(__linux__)
    if (!narrowed_) return;
    const auto* previous = reinterpret_cast<const cpu_set_t*>(previous_);
    if (sched_setaffinity(0, sizeof(cpu_set_t), previous) != 0) {
        // 悄悄留下一个被收窄的掩码，会让这条线程之后所有的工作都挤在几个核上，
        // 而那看起来像是"机器慢"。
        std::fputs("无法恢复线程的 CPU 亲和掩码\n", stderr);
    }
#endif
}

}  // namespace pano
