#pragma once

// 把 MPP 的紧凑 10 bit 行解包成 P010。
//
// MPP 的 Main10 输出是**紧凑**排布：四个 10 bit 分量正好占五个字节，没有填充。
// P010 则是每分量一个 uint16_t、有效位在**高** 10 位、低 6 位为零。两者之间只
// 是位重排，没有任何数值运算——所以这一步必须逐位精确，容差在这里没有意义。
//
// 放在 rockchip-mpp provider 里而不是 Contracts：这是 MPP 那个具体打包格式的
// 解释，不是通用的 P010 布局契约（那个在 `pano/contracts/p010.hpp`）。
//
// ## 两条实现
//
// aarch64 上走 NEON，其余走标量。两条**必须**逐位相同——它们不是快慢两档，而是
// 同一个函数的两种写法，差一位就是解码出来的像素差一位。契约测试对两条都跑，
// 并且直接比较彼此，而不是各自比一个参考值。
//
// NEON 那条一次处理 16 个分量、消费 20 个源字节，但它的第二次加载从 `src+12`
// 起读 8 字节，即触及到 `src+19`——仍在这 20 字节之内，包括一行的最后一块。
// 调用方只需保证源跨度不小于 `ceil(width * 10 / 8)`。

#include <cstddef>
#include <cstdint>

namespace pano::platforms::rockchip {

// 标量实现。width 必须是偶数，源至少 ceil(width * 10 / 8) 字节。
void unpackMpp10BitRowScalar(const std::uint8_t* source, std::uint16_t* destination,
                             std::size_t width);

// 平台最优实现。结果与标量实现逐位相同。
void unpackMpp10BitRow(const std::uint8_t* source, std::uint16_t* destination,
                       std::size_t width);

// 这台机器上 unpackMpp10BitRow 是否走了向量化路径。只用于诊断与测试的覆盖
// 判断——测试要能说出"NEON 那条真的跑过了"，而不是在 x86 上跑了两遍标量还
// 报告一致。
bool vectorizedUnpackAvailable() noexcept;

}  // namespace pano::platforms::rockchip
