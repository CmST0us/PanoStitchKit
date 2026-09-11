#include "pano/platforms/metal/discovery.hpp"

#include <string_view>

#include "pano/platforms/metal/context.hpp"

namespace pano::platforms::metal {

namespace {

// 把名字映射成一个稳定的 64 位身份。
//
// 说清它**不是**什么：这是一个身份**令牌**，不是硬件指纹。同一台机器上重复
// 运行会得到同一个值，所以可以跨会话比较；但两个不同 API 看到同一块卡时给出的
// 名字通常不同，因此**不能**用它去判断 GLES 设备与 CUDA 设备是不是同一块硬件。
// `DeviceCatalog::sameHardware()` 对这类组合会答"不同"——那是保守的正确答案。
//
// 0 被 Identifier 保留给"未指定"，所以碰到 0 时退到 1。
std::uint64_t identityToken(std::string_view name) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char c : name) {
        hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    }
    return hash == 0 ? 1U : hash;
}

}  // namespace


DeviceDescriptor DeviceProbe::descriptor() const {
    DeviceDescriptor descriptor;
    descriptor.physical = PhysicalDeviceID{identityToken(deviceName)};
    descriptor.backend = BackendDeviceID{identityToken("metal")};
    descriptor.name = deviceName;
    descriptor.driver = "Metal";
    descriptor.domains = {domains::host};
    return descriptor;
}

std::optional<DeviceProbe> probeDevice() {
    MetalContext context;
    // 空着色器源码：探测只要设备与队列，不编译任何东西。
    if (Status ready = context.initialize(""); !ready) return std::nullopt;
    if (context.deviceName().empty()) return std::nullopt;
    return DeviceProbe{context.deviceName()};
}

}  // namespace pano::platforms::metal
