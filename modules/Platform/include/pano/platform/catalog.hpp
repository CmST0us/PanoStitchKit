#pragma once

// 设备目录与能力图。平台层提供机制，运行时决定策略：这里回答"有什么、
// 能不能连"，不回答"该用哪个、画质降不降"。

#include <optional>
#include <string>
#include <vector>

#include "pano/contracts/capability.hpp"
#include "pano/contracts/interop.hpp"
#include "pano/platform/device.hpp"
#include "pano/contracts/media.hpp"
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

    // 这个候选愿意承担这次请求吗。
    //
    // **能力不等于能做这一步。** 一个 computeProviding 的 provider 只认它自己
    // 的 kernel，`supports()` 的注释明写了不认识的名字要如实拒绝。只按能力筛
    // 候选，就会挑到一个注册了能力但一个 kernel 都不认的实现——编译成功，执行
    // 失败，而诊断里写的还是它。
    //
    // 找不到这个名字的 provider 时返回错误而不是 false：那是注册表与能力图
    // 不一致，和"它拒绝了这次请求"是两回事。
    Result<bool> accepts(const CapabilityCandidate& candidate,
                         const ComputeRequest& request) const;
    Result<bool> accepts(const CapabilityCandidate& candidate,
                         const InferenceRequest& request) const;
    Result<bool> accepts(const CapabilityCandidate& candidate,
                         const ImageOperationRequest& request) const;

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
