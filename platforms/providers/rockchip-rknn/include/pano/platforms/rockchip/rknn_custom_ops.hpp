#pragma once

// 把 host 那份重采样注册成 RKNN 的自定义算子。
//
// ## 为什么需要这一层
//
// librknnrt 2.3.2 **没有 `GridSample` 的 CPU 实现**：只含一个 GridSample 的最小
// .rknn 在板子上 `rknn_init` 就失败。编译期的工具链对此是沉默的——它照常编出
// 产物，把那一步标成 CPU，而"标成 CPU"与"CPU 上有这个 kernel"是两件事。HighPrecision
// 的 NNFlow 里有十个这样的节点（相关性查找），所以在 RK3588 上它是整条链唯一的拦路石。
//
// 厂商给的路是自定义算子：编译期 `RKNN.reg_custom_op()` 声明一个**标准算子集里
// 没有的类型名**，运行期 `rknn_register_custom_ops()` 把 C 的实现挂上去。
//
// ## 数值只有一份
//
// 实现直接调 `platforms::host::gridSampleBilinearBatch`，不在这里重写一遍。那一份
// 对着 onnxruntime 的六组黄金数据逐值验过（三种填充 × 两种 alignCorners），而
// 重写的第二份即使错了也只会让流场变形，不会报错。
//
// ## 注册与 init 的顺序
//
// 厂商的头文件写得很明确：`rknn_register_custom_ops` 在 `rknn_init` **之后**调用。
// 这与标准算子缺 kernel 的情形不同——那种 init 就失败；自定义算子的类型名在产物里
// 被标记为"用户提供"，init 通得过，只是不注册就没法 run。

#include <cstddef>
#include <cstdint>

#include "pano/core/result.hpp"

namespace pano::platforms::rockchip {

// 自定义算子的类型名。对侧是 `scripts/models/export_highprecision_onnx.py` 的
// `CUSTOM_GRID_SAMPLE_TYPE`；**两处对不上时 run 会失败**，而失败信息里有这个名字。
inline constexpr const char* kGridSampleCustomOpType = "cstGridSample";

// 填充模式在算子属性里的整数编码，与 `platforms/host/grid_sample.hpp` 的
// `GridSamplePadding` 同序。为什么是整数而不是 ONNX 的 `padding_mode` 字符串：
// `rknn_custom_op_get_op_attr` 给出的是 `rknn_tensor_type` + 定长数组，那里没有
// 字符串这一种。
enum : std::int64_t {
    kGridSamplePaddingZeros = 0,
    kGridSamplePaddingBorder = 1,
    kGridSamplePaddingReflection = 2,
};

// 在一个**已经 init 过**的 context 上注册 `cstGridSample`。
//
// `contextHandle` 是 `rknn_context` 的整数值：厂商的头是这个 target 的 PRIVATE
// 依赖，写进公开头文件就等于让每个使用方都要能找到 RKNN 的 SDK。
//
// 没有 RKNN 运行时的平台上返回 unsupported——那是一个结果，不是链接期的失败。
Status registerGridSampleCustomOp(std::uint64_t contextHandle);

// 注册回调实际被调用过多少次。**测试需要它**：一个"跑通了"的模型无法区分
// "自定义算子算对了"与"这一步被换成了别的实现"，而这个计数能。进程内累计。
std::size_t gridSampleCustomOpInvocations() noexcept;

}  // namespace pano::platforms::rockchip
