// 大核偏好作用域的契约。
//
// 它是一个**偏好**，不是保证。所以这里钉的是"它什么时候什么都不做"，
// 以及"做过之后一定恢复"：
//
//   * 关掉时绝不动掩码；
//   * 同构机器、读不到拓扑、设置失败时也不动——`narrowed()` 如实说 false，
//     而不是把"开关是真"当成"收窄成功了"；
//   * 收窄过的一定恢复，而且嵌套时按栈顺序恢复。
//
// 非 Linux 上它恒为 no-op，所以这个用例在那里验的是"恒为 no-op"——那本身
// 就是契约的一部分：macOS 不提供线程到核的硬绑定，猜一个实现出来会让调用方
// 以为自己拿到了保证。

#include <cstdio>
#include <string>

#include "pano/core/cpu_affinity.hpp"

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

#if defined(__linux__)
// 当前允许的 CPU 数。恢复是否成功只能这么观察。
int allowedCpuCount() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return -1;
    return CPU_COUNT(&mask);
}
#endif

}  // namespace

int main() {
    std::printf("大核偏好作用域的契约\n");

#if defined(__linux__)
    const int before = allowedCpuCount();
    std::printf("  当前允许 %d 个 CPU\n", before);
    check(before > 0, "读得到当前的亲和掩码");

    // ---- 关掉时绝不动 ----
    {
        const pano::HighCapacityCpuScope scope{false};
        check(!scope.narrowed(), "关掉时没有收窄");
        check(allowedCpuCount() == before, "关掉时掩码没变");
    }
    check(allowedCpuCount() == before, "离开作用域后掩码仍然没变");

    // ---- 打开：要么收窄要么原样，两者都合法 ----
    {
        const pano::HighCapacityCpuScope scope{true};
        const int inside = allowedCpuCount();
        if (scope.narrowed()) {
            // 收窄了就必须真的更少。**这一条是 narrowed() 的意义**：
            // 一个恒返回 true 的实现会让上面每一条都通过。
            check(inside > 0 && inside < before,
                  "报告收窄时允许的 CPU 数确实变少了");
            std::printf("  收窄到 %d 个 CPU\n", inside);
        } else {
            // 没收窄就必须一个都没动。同构机器、读不到 cpu_capacity、
            // 或者 setaffinity 失败都会走到这里。
            check(inside == before, "没有报告收窄时掩码一个都没动");
            std::printf("  这台机器上没有收窄（同构或读不到拓扑）\n");
        }
    }
    check(allowedCpuCount() == before, "离开作用域后掩码恢复了");

    // ---- 嵌套：按栈顺序恢复 ----
    {
        const pano::HighCapacityCpuScope outer{true};
        const int afterOuter = allowedCpuCount();
        {
            const pano::HighCapacityCpuScope inner{true};
            // 内层看到的是**外层已经收窄过的**掩码。它只会在这之内再选，
            // 而外层已经只剩最大容量的那一组，所以内层通常无事可做。
            check(!inner.narrowed() || allowedCpuCount() < afterOuter,
                  "内层要么什么都不做，要么在外层之内再收窄");
        }
        check(allowedCpuCount() == afterOuter, "内层退出后回到外层的掩码");
    }
    check(allowedCpuCount() == before, "外层退出后回到最初的掩码");
#else
    // 非 Linux：恒为 no-op。
    {
        const pano::HighCapacityCpuScope enabled{true};
        check(!enabled.narrowed(),
              "这个平台上没有硬绑定这个旋钮，打开也不会收窄");
        const pano::HighCapacityCpuScope disabled{false};
        check(!disabled.narrowed(), "关掉时同样不收窄");
    }
    std::printf("  这个平台上它恒为 no-op（契约如此，不是未实现）\n");
#endif

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
