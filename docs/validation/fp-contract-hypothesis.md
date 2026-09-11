# 已证伪：Linux 七组数值差异不是编译器 fma 收缩造成的

状态：**已在 RK3588 上证伪**（2026-09-11，commit `45e9ab8`）。
真正的来源已定位并定量：`powf` 在 Apple libm 与 glibc 之间的**末位舍入差异**。

## 起因（原假设）

迁移 `src/exposure.cpp` 的数值核心时，新实现在 macOS 上与旧实现出现 16,235 处
逐位差异。源码是逐字搬移的，唯一区别是新文件被加上了 `-ffp-contract=off`；
移除该选项后两者立即逐位相同。

由此推测：[行为基线](behavior-baseline.md) 记录的七组 Linux 差异，也可能源于
Apple clang 与 GCC 13.3 对 `a*b+c` 是否收缩成 fma 的选择不同。相关性看起来很强
——七组全部落在当时**未**显式关闭收缩的文件上。

## 实验

Radxa Rock 5B / RK3588 / Ubuntu 24.04.4 / GCC 13.3.0 / aarch64，同一棵工作树
构建两次，除 `-ffp-contract=off` 外配置完全相同：

```sh
cmake -S . -B build/rk-ref-baseline   -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPANOSTITCHKIT_PLATFORM=rk3588 -DPANOSTITCHKIT_USE_BUNDLED_ROCKCHIP=ON \
  -DPANOSTITCHKIT_BUILD_TESTS=ON -DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON
cmake -S . -B build/rk-ref-nocontract -G Ninja ... -DCMAKE_CXX_FLAGS="-ffp-contract=off"
```

标志确实落到了被测实现的编译行上（不只是测试 TU）：

```
rk-ref-baseline    src/compensation_alpha.cpp   FLAGS = -O3 -DNDEBUG -fPIC
rk-ref-nocontract  src/compensation_alpha.cpp   FLAGS = -ffp-contract=off -O3 -DNDEBUG -fPIC
```

## 结果：文档里预设的第 3 种可能

```
ctest -L apple-reference        baseline:   7/7 失败
                                nocontract: 7/7 失败
```

而且比"仍然失败"更强——**两组产出的浮点位完全相同**。把 72 条
`compensation_alpha` 曲线的哈希逐条对拍，`differ_from_golden=10` 在两组里一模
一样，没有任何一条因为关掉收缩而改变。

原因在源码里：`src/compensation_alpha.cpp` 早就用**显式 `std::fma`** 写完了所有
乘加，并带有 `#pragma clang fp contract(off)`。显式 `fma` 调用与收缩开关无关，
所以这个文件根本没有可供收缩的表达式。收缩假设在这里是空的。

## 真正的来源：`powf` 的末位差异

把算法复刻进探针（复刻件先在 macOS 上 72/72 重现金标哈希，确认可信），在三个
切点取哈希，两台机器对拍：

| 切点 | 72 条里两平台不同的条数 |
| --- | ---: |
| `std::pow` 循环之后 | **23** |
| `std::exp`（平滑系数 `alpha`） | 0 |
| 最终归一化结果 | 10 |
| `pow`/`exp` 都相同、最终却不同 | **0** |

最后一行是关键：**没有任何一条差异绕过 `pow` 产生**。`exp`、`fma` 链、反向平滑、
min/max 归一化在两个平台上逐位一致。23 条里有 13 条的差异被后续的平滑与归一化
吸收掉，剩下 10 条浮到最终结果。

再把 `powf` 的每一次求值按 ulp 对拍：

```
pow 样本总数 : 107074
  ulp 差   0 :  106815  (99.7581%)
  ulp 差   1 :     259  (0.2419%)
最大偏差 1 ulp
  base=0.225806445  exponent=2.09534049
  Apple libm  powf = 0.0442443267  (0x3d35398a)
  glibc       powf = 0.0442443229  (0x3d353989)
```

**每一处差异都恰好是 1 ulp，没有更大的。** C 标准不要求 `powf` 正确舍入，
两家 libm 各自的多项式逼近在 0.24% 的输入上落到相邻的两个可表示数上。

## 七组各自的收缩敏感度

上面的完整归因只做在 `compensation_alpha` 上。对其余六组，用一个更便宜但同样
确定的办法：把两组构建里**同一个实现 TU 的机器码**直接对比，并数 aarch64 的
融合乘加指令（`fmadd`/`fmsub`/`fnmadd`/`fnmsub`）。

| 实现文件 | fma 指令 baseline → nocontract | GCC 是否在收缩 | 超越函数 |
| --- | :---: | :---: | --- |
| `compensation_alpha.cpp` | 7 → 7 | 否 | `pow`, `exp` |
| `compensation_histogram.cpp` | 8 → 8 | 否 | `sqrt` |
| `compensation_frame.cpp` | 0 → 0 | 否 | **无** |
| `seam.cpp` | 8 → 8 | 否 | `sqrt` |
| `compensation_gains.cpp` | 33 → 29 | **是** | `pow` |
| `compensation_postprocess.cpp` | 73 → 59 | **是** | `exp`, `sqrt` |
| `edge_compensation.cpp` | 64 → 54 | **是** | `exp`, `pow`, `sqrt` |

四组里 fma 指令数不随开关变化——那些 fma 全是源码里显式的 `std::fma`，没有可收缩
的表达式，开关对它们是空操作。另外三组 GCC 确实在收缩。

对"确实在收缩"的那三组里取 `compensation_gains` 做数值对拍（1,280 组 fixture）：

```
baseline   (收缩开)  : 与 Apple 金标不同 171 / 1280
nocontract (收缩关)  : 与 Apple 金标不同 164 / 1280
关掉收缩后数值改变的条数: 51
```

**收缩是贡献者之一，但只解释了 171 里的 7 条。** 关掉它改变了 51 组结果，其中
7 组因此对上了 Apple，另外一些反而从"相同"变成"不同"——净效果 −7。剩下 164 条
差异与收缩无关。

## 结论与后续

1. 原假设——"七组差异**源于**收缩选择"——**证伪**。四组根本没有可收缩的表达式；
   另外三组即使关掉收缩，绝大多数差异依旧存在（`compensation_gains` 164/171）。
   不要再为这七组去调 `-ffp-contract`。
2. 主因归为 **libm 的 `powf`/`expf` 实现差异**，在 `compensation_alpha` 上已完整
   定量：幅度上界 **1 ulp**，出现率 0.24%，且没有任何差异绕过 `pow` 产生。
   `sqrt` 不在嫌疑之列——IEEE-754 要求它正确舍入，两家实现必然一致。
3. 这属于平台固有、不可通过编译选项消除的差异。消除它只能自带一份正确舍入的
   `powf`，那会改变 Apple 侧的现有金标——代价大于差异本身，不做。
4. 因此这条从"待归因的冻结差异"改为**已归因的平台差异**，验收标准是「幅度不超过
   1 ulp 且经由 `pow`/`exp` 产生」而不是「逐位相同」。[行为基线](behavior-baseline.md)
   第 4 节已相应改写。
5. **`compensation_frame.cpp` 仍未归因**：它既不收缩，也不调用任何超越函数，
   差异必然另有来源（输入来自上游 stage、整数舍入、或向量化重排）。它是七组里
   唯一还没有解释的一组，留在"尚未归因"里。

## 仍然成立的那条结论

证伪的是"收缩解释了这七组差异"，**不是**"收缩无关紧要"。恰恰相反，上表里三个
文件的 fma 指令数随开关变化，`compensation_gains` 有 51 组结果因此改变——
`exposure.cpp` 上 16,235 处差异的演示同样有效：同一份源码，仅改变收缩设置就会
改变结果。

因此迁移数值代码时，**必须连同它的编译选项一起迁移**，并且 `#pragma clang fp
contract(off)` 要跟着源文件走——CMake 的 `COMPILE_OPTIONS` 不会替它搬家。
`tools/dev/asset_inventory.py --check` 里的 `FP_CONTRACT_TARGETS` 表就是为此存在。

## 附：不是每条"这里必须用 double"的注释都承重

迁移 `cpst_cylinder` 的 model UV 时，旧实现带着一句注释：

> 两个整数分母先各自转 double 再相除，换成 float 除法会差最后一位。

搬过去之后反向验证，把它改成 float 除法——**一个用例都不失败**。查下去发现这句
话对**除法**是错的：

除法的双舍入是无害的。double 有 53 位有效，而 2×24+2 = 50 ≤ 53，因此对任意
float 操作数，`float(double(a)/double(b))` **恒等于** `float(a)/float(b)`。
穷举 1,250 万组（宽度 3..5000 的每一列，加上 8192/16384/65536/2²³/2²⁴−1 的边界）
零差异。

两条路径真正会分叉的地方在 2²⁴ 之外，而那时分叉的原因不是除法，是
`size_t → float` 的**转换本身**已经舍入了——例如

```
c=16777217 d=16777219
  float(double(c)/double(d)) = 0.9999998807907104
  float(c)/float(d)          = 0.9999997615814209
```

网格尺寸离 2²⁴ 差好几个数量级，所以这条在实际取值域内不可能触发。

两个新 provider 里都保留了 double 写法，理由改成了正确的那个：**迁移期的规则是
逐字搬运**，不是"它改变结果"。注释也一并改了，并写明反向验证在这里不失败是预期，
不是覆盖漏洞——否则下一个人会去补一条永远补不上的用例。

这条的一般教训：`-ffp-contract`、`std::fma`、舍入模式这些确实承重（本文前面那
16,235 处差异就是证据），但"必须用 double 中间量"要分运算看。加法与乘法的双舍入
**可以**改变结果，除法不能。判据是 Figueroa 的条件：宽格式的有效位数 ≥ 2p+2。
