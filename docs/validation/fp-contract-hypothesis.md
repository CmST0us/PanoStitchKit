# 假设：Linux 七组数值差异源于编译器的 fma 收缩选择

状态：**假设，未验证**。机制已在本机演示，因果关系需要在 RK3588 上证伪。

## 起因

迁移 `src/exposure.cpp` 的数值核心时，新实现在 macOS 上与旧实现出现
16,235 处逐位差异。源码是逐字搬移的，唯一的区别是：新文件被加上了
`-ffp-contract=off`，而旧的 `src/exposure.cpp` 没有。

移除该选项后，两者立即**逐位相同**。

也就是说，`exposure.cpp` 的数值结果不只由源码决定，还取决于**编译器是否把
`a*b + c` 这类表达式收缩成 fma**。这是编译器的自由选择，Apple clang 与
GCC 13.3 未必一致。

## 与七组差异的相关性

当前只有五个文件显式关闭了收缩：

```
src/compensation_prepare_portable.cpp
src/edge_light_portable.cpp
src/compensation_correct_portable.cpp
src/seam_blend_portable.cpp
src/compensated_blend_portable.cpp
```

而 [行为基线](behavior-baseline.md) 记录的七组 Linux 差异，其被测实现是：

| 用例 | 实现文件 | 在 contract=off 列表内 |
| --- | --- | :---: |
| `compensation_alpha` | `src/compensation_alpha.cpp` | 否 |
| `compensation_curve` | `src/compensation_histogram.cpp` | 否 |
| `compensation_frame` | `src/compensation_frame.cpp` | 否 |
| `compensation_gains` | `src/compensation_gains.cpp` | 否 |
| `compensation_postprocess` | `src/compensation_postprocess.cpp` | 否 |
| `dynamic_seam_1211` | `src/seam.cpp` | 否 |
| `edge_compensation` | `src/edge_compensation.cpp` | 否 |

**七组全部落在未关闭收缩的文件上。** 已关闭收缩的五个文件没有出现在差异
名单里。

这不构成因果证明——相关不等于因果，而且 `-ffp-contract=off` 的现有五个文件
当初正是因为发现过问题才被加上的，存在选择偏差。但机制已经演示：同一份源码，
仅改变收缩设置，就产生了与观察到的现象同一类的逐位差异。

## 如何证伪

在 RK3588 上执行：

```sh
cmake --preset linux-rk3588 -DPANOSTITCHKIT_BUILD_TESTS=ON \
  -DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON \
  -DCMAKE_CXX_FLAGS="-ffp-contract=off"
cmake --build --preset linux-rk3588 --parallel 6
ctest --test-dir build/linux-rk3588 -L apple-reference --output-on-failure
```

三种可能的结果：

1. **七组全部通过** —— 假设成立，差异确实来自收缩选择。修复方式是把数值
   敏感的文件统一加上 `-ffp-contract=off`，而不是逐个调参数。
2. **部分通过** —— 收缩是原因之一，其余另有来源。通过的那几组可以从
   「尚未归因」中移出。
3. **全部仍然不同** —— 假设被证伪，收缩不是原因，应转向其他方向
   （libm 差异、`long double` 宽度、向量化重排等）。

无论哪种结果都比现在的「尚未归因」更有价值，因此这条值得优先跑一次。

## 对迁移的直接影响

迁移数值代码时，**必须连同它的编译选项一起迁移**。只搬源码会静默改变结果。
`plugins/recipes/studio1211/CMakeLists.txt` 因此逐文件设置：
`multiband_weights.cpp` 关闭收缩（对应旧的 `seam_blend_portable.cpp` 一类），
`exposure.cpp` 不关闭（对应旧的 `exposure.cpp`）。

这也说明为什么架构文档要求「浮点与模型策略属于指定算法 target 或源文件，
不设全仓库数值开关」——全局开关会同时改掉两类文件。
