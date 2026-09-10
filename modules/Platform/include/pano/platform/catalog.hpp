#pragma once

// 设备目录与能力图。平台层提供机制，运行时决定策略：这里回答"有什么、
// 能不能连"，不回答"该用哪个、画质降不降"。

#include <optional>
#include <string>
#include <vector>

#include "pano/contracts/capability.hpp"
#include "pano/contracts/interop.hpp"
#include "pano/platform/device.hpp"
#include "pano/platform/registry.hpp"

namespace pano {

class DeviceCatalog {
public:
    Status add(DeviceDescriptor device);

    const std::vector<DeviceDescriptor>& devices() const noexcept {
        return devices_;
    }
    Result<DeviceDescriptor> device(BackendDeviceID backend) const;

    // 两个 backend device 是否在同一块物理硬件上。注意这只说明"是同一块
    // 卡"，不说明它们共享内存——后者必须走 ResourceInterop 逐边协商。
    bool sameHardware(BackendDeviceID a, BackendDeviceID b) const noexcept;

    // 拥有该资源域的 backend device。
    std::vector<BackendDeviceID> devicesWithDomain(
        ResourceDomainID domain) const;

private:
    std::vector<DeviceDescriptor> devices_;
};

// 某项能力在某个设备上的一个候选。
struct CapabilityCandidate {
    std::string provider;
    CapabilityID capability;
    BackendDeviceID device;
};

// 已探测的能力图。它只陈述"谁在哪儿提供了什么"，筛选与排序留给 Runtime。
class CapabilityGraph {
public:
    CapabilityGraph(const DeviceCatalog& catalog,
                    const ProviderRegistry& registry);

    std::vector<CapabilityCandidate> candidates(
        CapabilityID capability) const;
    std::vector<CapabilityCandidate> candidates(CapabilityID capability,
                                                BackendDeviceID device) const;
    bool provides(CapabilityID capability) const;

    // 逐项检查所需能力。缺失时给出可执行的诊断：哪个 stage、缺什么、
    // 有哪些候选被排除以及为什么。
    struct Requirement {
        StageID stage;
        CapabilityID capability;
        std::string description;
        // 空表示不限定设备。
        std::optional<BackendDeviceID> device;
    };
    MissingCapabilityReport check(
        const std::vector<Requirement>& requirements) const;

private:
    const DeviceCatalog* catalog_;
    const ProviderRegistry* registry_;
};

}  // namespace pano
