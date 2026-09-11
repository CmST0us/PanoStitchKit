#pragma once

// Metal 后端的设备发现。与 GLES 那条同一形状：探测一次、立刻释放，
// 没有设备时返回空 optional 而不是错误。
//
//   PhysicalDeviceID  取设备名。Apple 的设备名在同一台机器上是唯一的。
//   BackendDeviceID   固定为 "metal"。
//   ResourceDomainID  只声明 host 域；IOSurface / 共享存储的可达性由 adapter
//                     逐边协商。

#include <optional>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platform/device.hpp"

namespace pano::platforms::metal {

struct DeviceProbe {
    std::string deviceName;

    DeviceDescriptor descriptor() const;
};

std::optional<DeviceProbe> probeDevice();

}  // namespace pano::platforms::metal
