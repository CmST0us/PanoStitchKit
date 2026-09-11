#pragma once

// 把当前线程限制在**容量最大**的那一组 CPU 上。
//
// 大小核机器（RK3588 的 A76/A55、Apple 的 P/E）上，一条延迟敏感的串行工作被
// 调度到小核，会让整帧的时间由那条路决定。这个作用域是一个**偏好**：
//
//   * 只在调用方**已有的**亲和掩码之内选择——不去抢它没被允许用的核；
//   * 拓扑读不到、机器是同构的、或者设置失败，就**原样不动**；
//   * 析构时恢复，恢复失败要说出来（悄悄留下一个被收窄的掩码，会让后面所有
//     工作都挤在几个核上，而那看起来像是"机器慢"）。
//
// `cpu_capacity` 描述的是**拓扑**，不是当前频率。所以它每个 CPU 只读一次，
// 缓存在线程局部里，不在热路径上重复读 sysfs。
//
// 非 Linux 上它什么都不做——那不是"暂不支持"，是那些平台上没有这个旋钮：
// macOS 不提供线程到核的硬绑定，QoS 才是表达意图的方式（见 `parallel_for.hpp`）。

#include <cstddef>

namespace pano {

class HighCapacityCpuScope {
public:
    explicit HighCapacityCpuScope(bool enabled) noexcept;
    ~HighCapacityCpuScope();
    HighCapacityCpuScope(const HighCapacityCpuScope&) = delete;
    HighCapacityCpuScope& operator=(const HighCapacityCpuScope&) = delete;

    // 掩码是否真的被收窄了。**不是"enabled 是不是真"**：同构机器、读不到拓扑、
    // 或者设置失败时它都是 false，而那三种情况下这个作用域什么也没做。
    bool narrowed() const noexcept { return narrowed_; }

private:
    bool narrowed_ = false;
    // Linux 的 cpu_set_t。放在这里而不是 pimpl：这个类会被放在栈上、
    // 每帧构造若干次，一次堆分配不值得。
    alignas(std::max_align_t) unsigned char previous_[128] = {};
};

}  // namespace pano
