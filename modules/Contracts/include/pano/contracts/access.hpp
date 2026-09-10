#pragma once

// 访问能力是分别协商的。"支持 Buffer" 不能推导出"可以 CPU 映射"，
// 更不能推导出"可以导出给别的设备"。这四件事互相独立：
//
//   直接 host 映射 ≠ 设备内复制 ≠ host readback ≠ 跨域共享
//
// 把它们合成一个 bool 是这类系统里最贵的错误之一：它会让"零拷贝"这种
// 说法失去可验证性。

#include <cstdint>
#include <string>

namespace pano {

enum class Access : std::uint32_t {
    none = 0,
    // 设备可读 / 可写。
    deviceRead = 1u << 0,
    deviceWrite = 1u << 1,
    // 存在有效的直接 host 映射。设备私有纹理通常不具备。
    hostMappable = 1u << 2,
    // 可以作为设备内复制的源 / 目标。
    deviceCopySource = 1u << 3,
    deviceCopyTarget = 1u << 4,
    // 可以导出给其他资源域。能否真正导入由目标域的 adapter 判定。
    exportable = 1u << 5,
    // 可以作为渲染目标。纹理有，Buffer 通常没有。
    renderTarget = 1u << 6,
};

constexpr Access operator|(Access a, Access b) noexcept {
    return static_cast<Access>(static_cast<std::uint32_t>(a) |
                               static_cast<std::uint32_t>(b));
}
constexpr Access operator&(Access a, Access b) noexcept {
    return static_cast<Access>(static_cast<std::uint32_t>(a) &
                               static_cast<std::uint32_t>(b));
}
constexpr Access operator~(Access a) noexcept {
    return static_cast<Access>(~static_cast<std::uint32_t>(a));
}
constexpr Access& operator|=(Access& a, Access b) noexcept {
    a = a | b;
    return a;
}
constexpr bool contains(Access set, Access required) noexcept {
    return (set & required) == required;
}
constexpr bool any(Access set) noexcept {
    return static_cast<std::uint32_t>(set) != 0;
}

std::string describe(Access access);

}  // namespace pano
