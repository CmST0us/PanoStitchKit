#pragma once

// Composition Root 显式装配，不是全局服务定位器。
//
// Registry 是局部对象：应用创建它、往里注册自己选定的 provider、把它交给
// Context。两个 Registry 互不可见。运行前完成依赖解析，执行时不再按字符串
// 找服务——这条约束的意义是，一个算法实例拿到的是一组已绑定的最小句柄，
// 而不是整个宿主上下文。

#include <functional>
#include <memory>
#include <string>
#include <typeindex>
#include <unordered_map>
#include <vector>

#include "pano/contracts/capability.hpp"
#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/platform/device.hpp"

namespace pano {

// 协议类型到能力标识的映射。注册与取用两侧共用它，因此不可能把一个
// ImageProcessing 注册成 VideoDecoding 还通过检查。
template <typename Protocol>
struct ProtocolTraits;

template <>
struct ProtocolTraits<ImageProcessing> {
    static constexpr CapabilityID capability = capabilities::imageProcessing;
};
template <>
struct ProtocolTraits<ComputeProviding> {
    static constexpr CapabilityID capability = capabilities::computeProviding;
};
template <>
struct ProtocolTraits<InferenceProviding> {
    static constexpr CapabilityID capability = capabilities::inferenceProviding;
};
template <>
struct ProtocolTraits<VideoDecoderFactory> {
    // 注册的是**工厂**，不是解码器本身——解码器每条流一个，共享一个实例会把
    // 两条流的状态混在一起。见 `media.hpp` 里 `VideoDecoderFactory` 的抬头。
    static constexpr CapabilityID capability = capabilities::videoDecoding;
};
template <>
struct ProtocolTraits<VideoEncoderFactory> {
    // 同样注册**工厂**。编码器每一路一个，理由与解码侧逐字相同。
    static constexpr CapabilityID capability = capabilities::videoEncoding;
};
template <>
struct ProtocolTraits<ResourceInterop> {
    static constexpr CapabilityID capability = capabilities::resourceInterop;
};
template <>
struct ProtocolTraits<ResourceAccess> {
    static constexpr CapabilityID capability = capabilities::resourceAccess;
};

// 一次注册。工厂在 prepare 阶段被调用，不在帧处理过程中。
struct ProviderRegistration {
    // 形如 "panostitch.imageprocessing.host"。用于诊断与排除原因。
    std::string id;
    CapabilityID capability;
    BackendDeviceID device;
    std::shared_ptr<void> instance;

    bool valid() const noexcept {
        return !id.empty() && capability.valid() && instance != nullptr;
    }
};

class ProviderRegistry {
public:
    // 注册一个协议实例。capability 由类型决定，注册方无法声明成别的。
    template <typename Protocol>
    Status add(std::string id, BackendDeviceID device,
               std::shared_ptr<Protocol> instance) {
        return addErased(ProviderRegistration{
            std::move(id), ProtocolTraits<Protocol>::capability, device,
            std::move(instance)});
    }

    // 取用某设备上的某项能力。找不到时给出可解释的失败，而不是空指针。
    template <typename Protocol>
    Result<std::shared_ptr<Protocol>> acquire(BackendDeviceID device) const {
        auto found = find(ProtocolTraits<Protocol>::capability, device);
        if (!found) return std::move(found).error();
        return std::static_pointer_cast<Protocol>(found.value().instance);
    }

    // 按**注册名**取用。执行计划记的是名字——它是编译阶段在诸多候选里选定的
    // 那一个，而 `acquire(device)` 只按能力+设备找，同一设备上注册了两个同能力
    // provider 时它会返回先注册的那个。那样执行的就不是计划里写的实现，而且
    // **不会有任何报错**：诊断里写着 A，跑的是 B。
    template <typename Protocol>
    Result<std::shared_ptr<Protocol>> acquireNamed(
        const std::string& id) const {
        auto found = findNamed(ProtocolTraits<Protocol>::capability, id);
        if (!found) return std::move(found).error();
        return std::static_pointer_cast<Protocol>(found.value().instance);
    }

    // 该能力的全部候选，按注册顺序。计划编译据此逐个硬过滤。
    std::vector<ProviderRegistration> candidates(
        CapabilityID capability) const;

    std::size_t size() const noexcept { return registrations_.size(); }

private:
    Status addErased(ProviderRegistration registration);
    Result<ProviderRegistration> find(CapabilityID capability,
                                      BackendDeviceID device) const;
    Result<ProviderRegistration> findNamed(CapabilityID capability,
                                           const std::string& id) const;

    std::vector<ProviderRegistration> registrations_;
};

}  // namespace pano
