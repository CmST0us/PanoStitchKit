#pragma once

// 原生布局对核心是不透明的。
//
// tiling、DRM modifier、压缩布局、texture target 这些东西只有产生它们的
// adapter 能解释。运行时把 token 原样传进协商，据此判断两端能否直连；
// 它不解析 Linux 或 GPU 的字段，也不因为两个 token 的宽高相同就认为布局
// 兼容。只有拿到有效线性视图之后，地址和 stride 才有意义。

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace pano {

// adapter 拥有的布局描述。核心只做相等判断与传递。
class NativeLayoutToken {
public:
    // 线性布局：没有原生 tiling，任何拿到映射的一方都能按 stride 解释。
    NativeLayoutToken() noexcept = default;

    // producer 是产生该布局的 adapter 标识，payload 是它自己的编码。
    NativeLayoutToken(std::string_view producer, std::uint64_t payload)
        : producer_(producer), payload_(payload) {}

    bool linear() const noexcept { return producer_.empty(); }
    std::string_view producer() const noexcept { return producer_; }
    std::uint64_t payload() const noexcept { return payload_; }

    // 相同 producer 且相同 payload 才算同一布局。不同 producer 的 token
    // 一律视为不同，即使 payload 数值相等——它们的编码互不相干。
    friend bool operator==(const NativeLayoutToken& a,
                           const NativeLayoutToken& b) noexcept {
        return a.producer_ == b.producer_ && a.payload_ == b.payload_;
    }
    friend bool operator!=(const NativeLayoutToken& a,
                           const NativeLayoutToken& b) noexcept {
        return !(a == b);
    }

    std::string describe() const;

private:
    std::string producer_;
    std::uint64_t payload_ = 0;
};

}  // namespace pano
