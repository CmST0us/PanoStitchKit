#pragma once

// 资源域回答的问题是："这块内存/纹理，谁能直接读它？"
//
// 这里刻意不用 `enum { CPU, DMA, Metal, CUDA }`。封闭枚举会让每接入一种新
// 硬件就要改核心头文件，更糟的是它诱导人写出 `if (domain == CUDA)` 这类
// 按名字而不是按能力做决定的代码。同一块 GPU 上的 CUDA 域与 VAAPI 域也不
// 能默认互通——"都有 GPU"不是同一内存空间的证明。

#include <cstdint>
#include <functional>
#include <string_view>

namespace pano {

// 可扩展的资源域标识。名字只用于诊断与相等判断，核心不解析它的内容。
class ResourceDomainID {
public:
    constexpr ResourceDomainID() noexcept = default;
    constexpr explicit ResourceDomainID(std::string_view name) noexcept
        : name_(name) {}

    constexpr std::string_view name() const noexcept { return name_; }
    constexpr bool valid() const noexcept { return !name_.empty(); }

    friend constexpr bool operator==(ResourceDomainID a,
                                     ResourceDomainID b) noexcept {
        return a.name_ == b.name_;
    }
    friend constexpr bool operator!=(ResourceDomainID a,
                                     ResourceDomainID b) noexcept {
        return !(a == b);
    }

private:
    std::string_view name_;
};

namespace domains {
// 可被 CPU 直接寻址的主机内存。这是唯一保证可映射的域。
inline constexpr ResourceDomainID host{"host"};
}  // namespace domains

}  // namespace pano

template <>
struct std::hash<pano::ResourceDomainID> {
    std::size_t operator()(pano::ResourceDomainID domain) const noexcept {
        return std::hash<std::string_view>{}(domain.name());
    }
};
