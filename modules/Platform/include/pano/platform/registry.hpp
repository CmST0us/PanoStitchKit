#pragma once

#include <span>

// Composition Root 显式装配，不是全局服务定位器。
//
// Registry 是局部对象：应用创建它、往里注册自己选定的 provider、把它交给
// Context。两个 Registry 互不可见。运行前完成依赖解析，执行时不再按字符串
// 找服务——这条约束的意义是，一个算法实例拿到的是一组已绑定的最小句柄，
// 而不是整个宿主上下文。

#include <cstdint>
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

// 一个 provider 实例能被几条流共用。
//
// ## 为什么必须分开
//
// 注册表发的是 `shared_ptr`，而**有些实现带跨帧状态**：AI 合成的时序历史与动态
// 接缝约束、传统链的 `PisTemporalState`、HighPrecision 的遮罩与三帧特征历史。
// 两条流共用一个这样的实例会把两段历史混在一起——**不报错**，只会让某几帧的接缝
// 跳一下。此前这件事只写在那几个头文件的注释里（"一个会话一个实例"），而没有
// 任何东西执行它，`PreparedComposition` 又能从同一份注册表造任意多个会话。
enum class ProviderLifetime : std::uint8_t {
    // 一个实例被所有会话共用。无状态的实现（kernel 派发、固定功能 2D）用它。
    shared,
    // 每个会话一个新实例。由 `instantiateForSession()` 现造。
    perSession,
};

// 一次注册。工厂在 prepare 阶段被调用，不在帧处理过程中。
struct ProviderRegistration {
    // 形如 "panostitch.imageprocessing.host"。用于诊断与排除原因。
    std::string id;
    CapabilityID capability;
    BackendDeviceID device;
    std::shared_ptr<void> instance;
    ProviderLifetime lifetime = ProviderLifetime::shared;
    // 仅 perSession：造一个新实例。计划编译用的是上面那个"样板"实例
    // （`supports()` 是无状态的判断），而每个会话拿到的是这个工厂现造的。
    std::function<std::shared_ptr<void>()> factory;

    bool valid() const noexcept {
        if (id.empty() || !capability.valid() || instance == nullptr) {
            return false;
        }
        // perSession 没有工厂就没法给下一个会话造实例——那会静默退化成共享。
        return lifetime == ProviderLifetime::shared || factory != nullptr;
    }
};

class ProviderRegistry {
public:
    // 注册一个**共享**实例。capability 由类型决定，注册方无法声明成别的。
    //
    // 实例自己说它要每会话一个时，这里**拒绝**——不是警告，是拒绝。注释里的
    // "一个会话一个实例"此前没有任何东西执行它；现在错法在注册那一刻就失败，
    // 而不是在第二条流的某几帧上表现成接缝跳动。
    template <typename Protocol>
    Status add(std::string id, BackendDeviceID device,
               std::shared_ptr<Protocol> instance) {
        if (instance != nullptr &&
            requiresPerSessionInstance(*instance)) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "这个实现有跨帧状态，必须用 addPerSession 注册")
                .with("provider", id);
        }
        return addErased(ProviderRegistration{
            std::move(id), ProtocolTraits<Protocol>::capability, device,
            std::move(instance), ProviderLifetime::shared, nullptr});
    }

    // 注册一个**每会话一个**的 provider。
    //
    // 工厂会被调用两次以上：一次现在（造计划编译要问 `supports()` 的样板），
    // 之后每个会话一次。所以它必须是可重复调用的，且每次给出**独立**的实例。
    template <typename Protocol, typename Factory>
    Status addPerSession(std::string id, BackendDeviceID device,
                         Factory factory) {
        std::function<std::shared_ptr<void>()> erased =
            [factory]() -> std::shared_ptr<void> {
            std::shared_ptr<Protocol> made = factory();
            return made;
        };
        std::shared_ptr<void> prototype = erased();
        if (prototype == nullptr) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "per-session 工厂造不出实例")
                .with("provider", id);
        }
        return addErased(ProviderRegistration{
            std::move(id), ProtocolTraits<Protocol>::capability, device,
            std::move(prototype), ProviderLifetime::perSession,
            std::move(erased)});
    }

    // 造一份**会话专用**的注册表：共享的照抄，每会话的现造一个新实例。
    //
    // 会话持有它，于是执行器按名字解析到的就是这个会话自己的那一个。两个会话
    // 因此拿不到同一个有状态的实例——而那是此前唯一拦着这件事的东西（一行注释）。
    Result<ProviderRegistry> instantiateForSession() const;

    // Isolate named producer providers; reject shared/missing/non-independent factories.
    Result<ProviderRegistry> isolate(std::span<const std::string> ids) const;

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
    // 实例自己说不说它要每会话一个。
    //
    // 用 `if constexpr` 探测而不是给所有协议基类加一个虚函数：只有**真的**可能
    // 带跨帧状态的那两个协议（kernel 派发与推理）声明了它，别的协议不必为一件
    // 与它们无关的事多一个虚槽。
    template <typename Protocol>
    static bool requiresPerSessionInstance(const Protocol& instance) {
        if constexpr (requires { instance.requiresPerSessionInstance(); }) {
            return instance.requiresPerSessionInstance();
        } else {
            return false;
        }
    }

    Status addErased(ProviderRegistration registration);
    Result<ProviderRegistration> find(CapabilityID capability,
                                      BackendDeviceID device) const;
    Result<ProviderRegistration> findNamed(CapabilityID capability,
                                           const std::string& id) const;

    std::vector<ProviderRegistration> registrations_;
};

}  // namespace pano
