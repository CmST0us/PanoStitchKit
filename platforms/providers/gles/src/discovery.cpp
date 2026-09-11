#include "pano/platforms/gles/discovery.hpp"

#include <string_view>

#include "pano/platforms/gles/context.hpp"

namespace pano::platforms::gles {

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
    // renderer 是 GLES 能给出的全部硬件身份。它不足以跨 API 认出同一块卡，
    // 所以 sameHardware() 对 GLES 设备与 CUDA 设备的判断只会是"不同"——
    // 那是保守的正确答案，不是缺陷。
    descriptor.physical = PhysicalDeviceID{identityToken(renderer)};
    descriptor.backend = BackendDeviceID{identityToken("gles")};
    descriptor.name = renderer;
    descriptor.driver = apiVersion;
    // 只声明 host 域。DMA-BUF 的可达性要由两端 adapter 逐边协商，凭"都是 GPU"
    // 推断出来的共享会在跨厂商时静默产生错图。
    descriptor.domains = {domains::host};
    return descriptor;
}

std::optional<DeviceProbe> probeDevice() {
    // 建一个上下文、读完信息就析构。探测不留资源。
    GlesContext context;
    if (Status ready = context.initialize(); !ready) return std::nullopt;
    const DeviceInfo& info = context.deviceInfo();
    DeviceProbe probe;
    probe.renderer = info.renderer;
    probe.vendor = info.vendor;
    probe.apiVersion = info.apiVersion;
    probe.maxTextureSize = info.maxTextureSize;
    probe.maxComputeInvocations = info.maxComputeInvocations;
    probe.softwareRasterizer = info.softwareRasterizer;
    return probe;
}

}  // namespace pano::platforms::gles
