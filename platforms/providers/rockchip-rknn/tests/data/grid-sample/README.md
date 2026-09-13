# `cstGridSample` 的板上夹具

六个最小 `.rknn`，每个只含**一个** `cstGridSample` 节点，覆盖三种填充模式 ×
两种 `align_corners`。由 `scripts/models/build_grid_sample_fixture.py` 生成，
`SHA256SUMS` 锁内容。消费者只有 `provider.rockchip.grid_sample_custom_op`。

| 文件 | 是什么 |
| --- | --- |
| `source.f32` | 输入张量 `[2,2,4,5]`，float32 |
| `grid.f32` | 坐标张量 `[2,3,3,2]`，float32，**含界外点** |
| `<变体>.rknn` | RKNN 2.3.2 / rk3588 / fp16 未量化 |
| `<变体>.reference.f32` | 同一张图的标准 `GridSample` 在 **onnxruntime** 上的结果 `[2,2,3,3]` |

## 为什么不拿 NNFlow 当回归用例

NNFlow 整张图 412 MB、十九个输入。它跑通只说明"没崩"——说不出坐标是不是 xy 序、
填充模式有没有被读到、`align_corners` 有没有接反。这六个变体的参照**两两互不相同**
（最大差 0.41–1.54），所以属性读错、xy 接反、fp16 解错，至少有一个会对不上。

## 为什么数都是 1/64 的倍数

产物是 fp16 的，输入进模型时会被舍。1/64 的倍数在 fp16 里精确，于是参照与实测
之间唯一的误差源是输出那一次舍入（|v|<1 时 ≤ 2⁻¹¹），判据因此可以收到 1e-3。

## 编译期的那句警告

生成脚本在一个进程里建六次，`reg_custom_op` 只有第一次生效，后五次打印
`The op_type = 'cstGridSample' is invalid, Ignore this call!`——那是"已经注册过"的
说法，不是失败。**Python 那侧的声明对产物并不关键**：图里每个张量的形状都是显式
写出来的，工具链据此把这个节点标成"用户提供"（`Meet RKNN unsupport Operator ...
it will be treated as a custom operator`），运行期靠 `rknn_register_custom_ops`
把实现挂上去。
