#pragma once

// 绑定后的设备会话。
//
// 一个原生包可以实现多个窄协议并共享同一个 DeviceSession；不要求每种平台
// 都实现一个含几十个方法的 PlatformBackend，也不为每种能力重复创建设备
// 上下文。

#include <memory>

#include "pano/contracts/device_services.hpp"
#include "pano/platform/registry.hpp"

namespace pano {

class DeviceSession {
public:
    DeviceSession(BackendDeviceID device,
                  std::shared_ptr<DeviceResourceServices> services,
                  const ProviderRegistry& registry);

    BackendDeviceID device() const noexcept { return device_; }
    DeviceResourceServices& services() const noexcept { return *services_; }

    // 取用绑定在本设备上的某项能力。依赖在这里解析完，算法拿到的是
    // 具体实例而不是一个注册表。
    template <typename Protocol>
    Result<std::shared_ptr<Protocol>> bind() const {
        if (services_->deviceLost()) {
            return makeError(domain::platform, ErrorCode::deviceLost,
                             "设备已丢失，不能再绑定能力")
                .with("device", std::to_string(device_.value()));
        }
        return registry_->acquire<Protocol>(device_);
    }

private:
    BackendDeviceID device_;
    std::shared_ptr<DeviceResourceServices> services_;
    const ProviderRegistry* registry_;
};

}  // namespace pano
