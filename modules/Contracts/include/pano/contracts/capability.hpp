#pragma once

// 能力是可查询的事实，不是按厂商名字的猜测。
//
// 这里刻意不建立"整条流水线 backend"的枚举。编解码、图像处理、通用计算、
// 推理和资源互操作是不同的能力维度：一块 NVIDIA GPU 上 CUDA 提供计算、
// NVDEC/NVENC 提供专用编解码，它们不是同一个开关的两个取值。把它们并成
// 一个 backend 枚举，就等于宣布"选了 CUDA 就一定有硬件编码"。

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "pano/core/identifiers.hpp"
#include "pano/core/result.hpp"

namespace pano {

// 可扩展的能力标识。插件声明自己提供哪些能力的哪个版本。
class CapabilityID {
public:
    constexpr CapabilityID() noexcept = default;
    constexpr CapabilityID(std::string_view name, std::uint16_t version) noexcept
        : name_(name), version_(version) {}

    constexpr std::string_view name() const noexcept { return name_; }
    constexpr std::uint16_t version() const noexcept { return version_; }
    constexpr bool valid() const noexcept { return !name_.empty(); }

    friend constexpr bool operator==(CapabilityID a, CapabilityID b) noexcept {
        return a.name_ == b.name_ && a.version_ == b.version_;
    }
    friend constexpr bool operator!=(CapabilityID a, CapabilityID b) noexcept {
        return !(a == b);
    }

    std::string describe() const;

private:
    std::string_view name_;
    std::uint16_t version_ = 0;
};

namespace capabilities {
inline constexpr CapabilityID videoDecoding{"VideoDecoding", 1};
inline constexpr CapabilityID videoEncoding{"VideoEncoding", 1};
inline constexpr CapabilityID imageProcessing{"ImageProcessing", 1};
inline constexpr CapabilityID computeProviding{"ComputeProviding", 1};
inline constexpr CapabilityID inferenceProviding{"InferenceProviding", 1};
inline constexpr CapabilityID resourceInterop{"ResourceInterop", 1};
inline constexpr CapabilityID resourceAccess{"ResourceAccess", 1};
inline constexpr CapabilityID deviceResourceServices{"DeviceResourceServices",
                                                     1};
}  // namespace capabilities

// prepare 阶段找不到合法路径时返回的诊断。它必须回答三个问题：
// 缺的是哪个 stage 的什么能力、有哪些候选、每个候选为什么被排除。
// "不支持"三个字不构成可执行的诊断。
struct MissingCapability {
    // 需要这项能力的 stage。
    StageID stage;
    CapabilityID capability;
    // 对这项能力的具体要求，例如 "HEVC Main10 编码" 或 "完整高精度模型组"。
    std::string requirement;
};

struct ExcludedCandidate {
    std::string provider;
    // 为什么排除。来自做出判断的那一方，不是由上层推测。
    std::string reason;
};

struct MissingCapabilityReport {
    std::vector<MissingCapability> missing;
    std::vector<ExcludedCandidate> excluded;

    bool empty() const noexcept {
        return missing.empty() && excluded.empty();
    }
    std::string describe() const;
};

}  // namespace pano

template <>
struct std::hash<pano::CapabilityID> {
    std::size_t operator()(pano::CapabilityID id) const noexcept {
        return std::hash<std::string_view>{}(id.name()) ^
            (std::hash<std::uint16_t>{}(id.version()) << 1);
    }
};
