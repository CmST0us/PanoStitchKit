#pragma once

// 设备身份有三层，混用它们会得出"都有 GPU 所以能共享内存"这种结论。
//
//   PhysicalDeviceID —— 物理硬件。
//   BackendDeviceID  —— 通过某套 API 看到的那个设备。同一块 GPU 的 CUDA
//                       设备与 VAAPI 设备是两个 backend device。
//   ResourceDomainID —— 内存可达性。同一 backend device 也可能有多个域。
//
// 同一 PhysicalDeviceID 不蕴含同一 ResourceDomainID：能否共享必须由两端
// adapter 逐边确认。

#include <cstdint>
#include <string>
#include <vector>

#include "pano/contracts/resource_domain.hpp"
#include "pano/core/identifiers.hpp"

namespace pano {

struct PhysicalDeviceTag;
struct BackendDeviceTag;
using PhysicalDeviceID = Identifier<PhysicalDeviceTag>;
using BackendDeviceID = Identifier<BackendDeviceTag>;

struct DeviceDescriptor {
    PhysicalDeviceID physical;
    BackendDeviceID backend;
    // 诊断用。不要按名字判断能力——那正是能力图存在的原因。
    std::string name;
    std::string driver;
    // 该 backend device 上可用的资源域。
    std::vector<ResourceDomainID> domains;

    bool valid() const noexcept {
        return physical.valid() && backend.valid();
    }
    bool hasDomain(ResourceDomainID domain) const noexcept;
    std::string describe() const;
};

}  // namespace pano
