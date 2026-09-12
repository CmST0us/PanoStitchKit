#pragma once

// 成像意图是不可变的值。
//
// 运行时可以在合法候选中优化，但不得偷偷改变 Composition 声明的功能、输出
// 与数值要求：Main10 不会因为编码器不支持就变成 8-bit，高精度不会因为缺
// 模型就退回普通配方。策略只选择实现，不放宽约束。

#include <optional>
#include <string>
#include <string_view>

#include "pano/contracts/image.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano {

// 配方标识与版本。数值复刻属于版本化配方，不是全局开关。
struct RecipeID {
    std::string name;
    std::uint32_t major = 0;
    std::uint32_t minor = 0;

    bool valid() const noexcept { return !name.empty(); }
    std::string describe() const;
    friend bool operator==(const RecipeID&, const RecipeID&) noexcept = default;
};

// 输出投影。
enum class Projection : std::uint8_t {
    equirectangular,
};

// 输出意图。尺寸与颜色是硬约束。
struct OutputIntent {
    Projection projection = Projection::equirectangular;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    ImageDescriptor format;

    bool valid() const noexcept;
};

// 数值承诺。三者是不同的承诺，不能用一个"高质量"枚举代替：
//   reference   —— 固定算法版本、模型与资源摘要，在已验证环境中逐位复现；
//   boundedError—— 在**给定指标**下的有界误差；
//   native      —— 平台原生计算，不承诺跨平台逐位一致。
//
// ## `boundedError` 必须带上界，否则它比 `native` 更糟
//
// 它一度只是枚举里的一个名字：选它什么也不承诺，而"有界误差"这个词让人以为有。
// 现在它必须带一个 `ErrorEnvelope`，`validate()` 会要求——与 `reference` 必须带
// profile 是同一条规矩。
//
// 阈值不是编出来的，来自实测（见 `docs/validation/behavior-baseline.md` 第 4 节）。
// **两个层次的数字不一样，这里要的是后者**：
//
//   单次调用   `compensation_alpha` 上量过：107,074 次 `powf` 里 259 次不同
//              （≈0.24%），**每一处恰好 1 ulp**，没有一处绕开 `pow`；
//   一步之后   `compensation_frame`（四个模块的复合）跨平台逐字比过 24,530,608 个
//              输出字：118,365 个不同（**0.483%**），ulp 距离 1/2/3/4 分别是
//              88,728 / 29,201 / 340 / 96，**最大 4 ulp**。
//
// 差别就是**复合会累积**：一串各差 1 ulp 的中间值组合起来可以差到 4 ulp。
// `Composition` 承诺的是整条链而不是某一次调用，所以默认上界取后者那条线：
// **单样本 4 ulp、不同样本比例 0.5%**。
//
// 用 1 ulp 会让一条本来合格的链被判不合格——那不是更严格，是记错了对象。
struct ErrorEnvelope {
    // 单个样本允许差几个最后一位。
    std::uint32_t maxUnitsInLastPlace = 4;
    // 允许有多大比例的样本出现差异。0.005 = 0.5%。
    //
    // **两个都要。** 只限 ulp 不限比例，一张处处差 1 ulp 的图也算合格；只限比例
    // 不限 ulp，少数几个样本可以差任意多——而那正是"算错了一块"的样子。
    double maxDifferingFraction = 0.005;

    bool valid() const noexcept {
        return maxUnitsInLastPlace != 0 && maxDifferingFraction > 0.0 &&
            maxDifferingFraction <= 1.0;
    }
};

struct NumericalPolicy {
    enum class Kind : std::uint8_t { reference, boundedError, native };

    Kind kind = Kind::native;
    // reference 时必填：它标识一组已验证的配置，而不是"尽量准"。
    std::string referenceProfile;
    // boundedError 时必填。见 `ErrorEnvelope` 的抬头。
    std::optional<ErrorEnvelope> envelope;

    bool valid() const noexcept {
        if (kind == Kind::reference) return !referenceProfile.empty();
        if (kind == Kind::boundedError) {
            return envelope.has_value() && envelope->valid();
        }
        // native 两样都不该带：带了说明调用方以为它有承诺。
        return referenceProfile.empty() && !envelope.has_value();
    }
};

// 完整的成像意图。不可变、可序列化，不含设备指针、模型实例或活动任务。
struct Composition {
    RecipeID recipe;
    OutputIntent output;
    NumericalPolicy numerics;
    ExecutionPolicy execution;

    Status validate() const;
};

}  // namespace pano
