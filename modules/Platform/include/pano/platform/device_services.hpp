#pragma once

// 每台后端设备一份资源服务。
//
// ## 为什么不能只有一份
//
// `StageExecutor` 从 `services_->allocator()` 取每一个 stage 的输出面。只有一份
// 服务时，**所有** stage 的输出都来自同一个域——于是 Metal 或 GLES 的 stage 会
// 拿到一张主机内存的面。那不是"慢一点"：GPU provider 拿到别的域的租约只能拒绝，
// 于是新链上根本不存在能跑的 GPU 路径。这是"新架构接不到产品上"的具体原因之一，
// 而它一直没被发现，因为在此之前唯一有 `ResourceAllocator` 实现的域就是主机域。
//
// 计划里每个 stage 都带着 `BackendDeviceID`（编译期选定 provider 时定的），所以
// 按设备取服务不需要任何新的信息——只需要有地方放。

#include <memory>
#include <vector>

#include "pano/contracts/device_services.hpp"
#include "pano/platform/device.hpp"

namespace pano {

// 一台设备的服务，以及它的输出面按什么权限分配。
struct DeviceServicesEntry {
    BackendDeviceID device;
    std::shared_ptr<DeviceResourceServices> services;

    bool valid() const noexcept {
        return device.valid() && services != nullptr;
    }
};

class DeviceServicesSet {
public:
    DeviceServicesSet() = default;

    // 单设备的简写。**计划里的每个 stage 都必须在这台设备上**，否则
    // `forDevice` 会如实失败——它不会把别的设备的面从这里分出去。
    DeviceServicesSet(BackendDeviceID device,
                      std::shared_ptr<DeviceResourceServices> services) {
        (void)add(device, std::move(services));
    }

    Status add(BackendDeviceID device,
               std::shared_ptr<DeviceResourceServices> services);

    // 取某台设备的服务。没有它时是**可解释的失败**，不是回退到"第一台"——
    // 回退会让一个 GPU stage 悄悄拿到主机内存的输出面。
    Result<DeviceResourceServices*> forDevice(BackendDeviceID device) const;

    // 会话级的那一份：第一个登记的设备。会话状态机只用它问 `deviceLost()`，
    // 但那个判断必须看**所有**设备，见 `anyDeviceLost()`。
    DeviceResourceServices* primary() const noexcept;

    // 任何一台设备丢失都算丢失。只看主设备会让一块掉了的 GPU 变成"还在跑"，
    // 而那条链上的每一帧都会失败。
    bool anyDeviceLost() const noexcept;

    // 排空 / 取消**所有**设备的执行器。
    //
    // 只排主设备会让另一台设备上还在途的工作被当成已完成——那一帧的输出面会
    // 在写完之前被交出去。
    Status drainAll();
    void cancelAll() noexcept;

    std::size_t size() const noexcept { return entries_.size(); }
    bool empty() const noexcept { return entries_.empty(); }
    const std::vector<DeviceServicesEntry>& entries() const noexcept {
        return entries_;
    }

private:
    std::vector<DeviceServicesEntry> entries_;
};

}  // namespace pano
