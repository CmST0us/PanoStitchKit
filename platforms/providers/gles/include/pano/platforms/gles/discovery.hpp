#pragma once

// GLES 后端的设备发现。
//
// 探测只做一次设备查询就立刻释放：**不建立长期资源**。发现阶段建出一个上下文
// 并留着，会让"看看有什么"变成"占住一块 GPU"，而调用方此时还没决定用不用它。
//
// 没有可用设备**不是错误**：返回空的 optional。调用方据此决定走 CPU 实现或
// 另一个 provider——把"这台机器没有 GPU"报成错误，会让每一条正常的纯 CPU 链路
// 都先处理一次假错误。
//
// ## 与 `DeviceDescriptor` 的对应
//
// 平台层的设备身份分三层（见 `pano/platform/device.hpp`）。GLES 这条链路上：
//
//   PhysicalDeviceID  取 renderer 字符串——这是 GLES 能给出的全部硬件身份，
//                     不足以跨 API 认出同一块卡。因此**不要**用它去推断
//                     GLES 设备与 CUDA 设备是不是同一块硬件。
//   BackendDeviceID   固定为 "gles"：一个进程里只有一条 GLES 链路。
//   ResourceDomainID  只声明 host 域。DMA-BUF 的可达性必须由两端 adapter
//                     逐边协商，不能凭"都是 GPU"推断。

#include <optional>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platform/device.hpp"

namespace pano::platforms::gles {

// GLES 设备的可诊断属性。比 `DeviceDescriptor` 多出来的几项是**选择依据**，
// 不是身份。
struct DeviceProbe {
    std::string renderer;
    std::string vendor;
    std::string apiVersion;
    std::size_t maxTextureSize = 0;
    std::size_t maxComputeInvocations = 0;
    // llvmpipe / softpipe / swiftshader / swrast。为 true 时这条链路能跑出
    // 正确结果，但比 host provider 还慢——调用方据此拒绝把它当硬件加速用。
    bool softwareRasterizer = false;

    DeviceDescriptor descriptor() const;
};

// 没有可用 GLES 时返回空 optional，不是错误。
std::optional<DeviceProbe> probeDevice();

}  // namespace pano::platforms::gles
