#pragma once

// 成像意图是不可变的值。
//
// 运行时可以在合法候选中优化，但不得偷偷改变 Composition 声明的功能、输出
// 与数值要求：Main10 不会因为编码器不支持就变成 8-bit，高精度不会因为缺
// 模型就退回普通配方。策略只选择实现，不放宽约束。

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
//   boundedError—— 在给定指标下的有界误差；
//   native      —— 平台原生计算，不承诺跨平台逐位一致。
struct NumericalPolicy {
    enum class Kind : std::uint8_t { reference, boundedError, native };

    Kind kind = Kind::native;
    // reference 时必填：它标识一组已验证的配置，而不是"尽量准"。
    std::string referenceProfile;

    bool valid() const noexcept {
        return kind != Kind::reference || !referenceProfile.empty();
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
