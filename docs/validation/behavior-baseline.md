# 行为基线（P0）

> 基线提交：`6debe9c`（2026-09-10）。对应 [ROADMAP](../ROADMAP.md) P0 第 2 项与执行规则 R-A：
> **任何模块拆分之前，被移动代码的数值行为必须已被固定证据锁住。**
>
> 本文只记录**已经实测**的范围。未跑过的组合不出现在这里，也不因架构更换自动变成已验证。

## 1. 数值行为锁在哪里

重构期间保护数值行为的不是文档，而是三层可执行证据：

| 层 | 位置 | 数量 | 作用 |
| --- | --- | --- | --- |
| 纯数学 fixture → golden | `tests/fixtures/` | 139 个头文件，约 1.0 MB | 把单个 stage 的输入与期望输出固定为源码内常量，不依赖外部素材 |
| Apple 逐位参考用例 | CTest label `apple-reference` | 7 组 | 直接对照 Apple 原版捕获的哈希 |
| 端到端导出 | 旧实现（git 历史里的 ref）对新链的逐帧 PSNR | 中位 46.43 dB、最差 40.39 dB（455 帧） | 覆盖解码、配对、调度、编码、封装的完整链；旧实现退场之后判据从 SHA-256 换成中位加地板，见 [ROADMAP §7.7](../ROADMAP.md) |

`apple-reference` 的七组是：`compensation_alpha`、`compensation_curve`、
`compensation_frame`、`compensation_gains`、`compensation_postprocess`、
`dynamic_seam_1211`、`edge_compensation`。它们在 Apple 上默认运行；Linux 需显式
`-DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON` 并按 label 选择。

## 2. 本次记录（P0 完成时）

平台：macOS 26.5 / arm64 / Apple clang，preset `macos-dev`。

```
cmake --preset macos-dev
cmake --build --preset macos-dev --parallel 8
ctest --preset macos-dev
```

结果：**64 项全部通过**，其中 3 项按平台跳过
（`gpu_compute`、`gpu_p010`、`high_capacity_cpu_scope`）。
64 = 60 项 SDK 回归 + `cli.help` / `cli.resources` / `package.relocation`
+ 新增的 `research.dji_hosts` 契约测试。

产品闭包审计（preset `macos`，harness 默认 OFF）：

```
nm -u build/macos/lib/libpanostitchkit.a | grep -cE 'ML_ImageStitcher|EisInit'   # 0
strings build/macos/lib/libpanostitchkit.a | grep -cE 'PanoPreview|DualStitcher' # 0
tools/dev/check-boundaries.sh --all --build-dir build/macos                      # PASS
```

安装的公共头由 64 个减为 57 个；安装清单不含 `research/`。

## 2.1 跨平台复核（2026-09-11，重构后）

执行规则 R-C 要求「每次合并两个平台都绿」。此前没有第二台机器，这条无法执行；
现在有了 RK3588，补跑一次完整对照。

平台：Radxa Rock 5B / RK3588 / Ubuntu 24.04.4 / GCC 13.3.0 / aarch64，
GPU 为 Mali-G610（Panfrost）。

```sh
cmake --preset linux-rk3588-dev
cmake --build --preset linux-rk3588-dev --parallel 8     # 365/365
ctest --preset linux-rk3588-dev                          # 104/104
```

```
-- Backends: FFmpeg=ON, GLES=ON, MPP=ON, RGA=ON, RKNN=ON
100% tests passed, 0 tests failed out of 104
  migration = 34 项    modules = 27 项    providers = 3 项
  plugins   =  2 项    recipes =  2 项    containers = 1 项
  conformance = 2 项   bridge  =  1 项
```

这条结果的意义要说准：

* **成立**：重构后的 `modules/` `plugins/` `platforms/providers/host/` 在
  aarch64 Linux / GCC 13 上构建通过，全部 34 个逐位对照用例通过。也就是说
  「新实现 == 旧实现」这个等式在两个不同的编译器上都成立，迁移没有引入依赖
  编译器的偏差。
* **不成立的外推**：逐位对照比的是**同一台机器上的新旧两份实现**，它不证明
  Linux 的结果等于 macOS 的结果。跨平台的数值差异仍然是第 4 节那七组。
* macOS 侧同日为 126/126（preset `macos-dev`）。两侧数量不同是因为 Metal、
  VideoToolbox、CoreML 相关用例只在 Apple 上构建。

## 2.2 端到端输出未变（2026-09-11，重构后）

比第 2.1 节更强的一条：不是"两平台都绿"，而是**重构前后的全片导出逐字节相同**。

在 RK3588 上把重构起点 `b31bddd` 与当前 `bbeb153` 各构建一次，同一份 455 帧
OSV 素材、同一套默认参数（RKNN FP16、DMA-BUF NV15、seam 960、3840 宽）各导出
一次：

```
400ef781efc5b42ab92a2a9b12f0111c828db69964caf5f1208087078ebcc16f  baseline (b31bddd)
400ef781efc5b42ab92a2a9b12f0111c828db69964caf5f1208087078ebcc16f  head     (bbeb153)
```

同一棵树连跑两次也是同一个摘要，所以这不是偶然对上——输出本身是确定性的。

**这条覆盖了 ctest 覆盖不到的部分。** 逐位对照证明的是单个 stage 的新旧实现
相同；这条证明的是把它们接起来跑完整片之后，解复用、解码、P010 转换、RKNN
推理、拼接、编码、封装**整条链**的输出仍然一位未变。

复现：`tools/dev/export-parity-rk3588.sh`（默认与 `b31bddd` 对拍）。

范围就是范围，不能外推：

* 这一份素材、这一套默认参数、这一块硬件。其他素材、Main10、关闭 AI、其他
  输出宽度都**没有**跑过。
* 与 DJI 原版逐位相同**不在**此列——对拍的两端都是本项目的实现。

顺带记录的性能（是**记录**，不是新架构的性能承诺）：

| | 基线 `b31bddd` | 当前 `bbeb153` |
| --- | --- | --- |
| 455 帧耗时 | 15.882 s | 15.736 s |
| fps | 29.02 | 29.30 |
| realtime_factor | 0.573 | 0.578 |
| AAC 包 | 427 | 427 |
| pano_readbacks / seam_uploads / explicit_image_readbacks | 0 / 0 / 0 | 0 / 0 / 0 |

两次的差值在同机重复运行的波动范围内，不作为加速或减速的结论。

## 2.3 D-6 落地后的端到端摘要（2026-09-12）

D-6（RGA 的 YUV→RGB 实际按 BT.601）**已改正**：色彩空间字段挪到目的通道上。这是一次
有意的数值变更，所以这里记下它的**实测影响面**——而它比 ROADMAP 原先记的小得多。

原先写的是「它在 Linux 导出路径上作用于每一帧输入：修了会改变全部输出」。
**那句话是错的**，实测如下（同一份 455 帧素材，基线 `b31bddd` vs 改正后 `38dd668`）：

| 配置 | 基线摘要 | 改正后 | 变了吗 |
| --- | --- | --- | --- |
| 默认（`--dma-input nv15`） | `400ef781…c16f` | `400ef781…c16f` | **没变** |
| `--dma-input nv12` | `07baa40b…a896` | `07baa40b…a896` | **没变** |
| `--dma-input rgba` | `1ac6054b…af7f` | `e4282b65…cf50` | **变了** |

原因看 CLI 就清楚：

* 默认走 `--dma-input nv15`，那是 `directInput`——解码出来的帧**直接**导入 GLES，
  RGA 根本不参与输入（`input_rga_seconds=0.001`）；
* `--dma-input nv12` 的目的面也是 NV12，所以那次 RGA 调用是 NV15→NV12 的
  **YUV→YUV 重排**，条件 `destination.format==rgba8` 不成立，色彩空间字段一开始就
  没被设置过；
* 只有 `--dma-input rgba` 的目的面是 RGBA8，那才是真正的 YUV→RGB，也只有它变了。

所以 D-6 的影响面是"**一个非默认的输入模式**"，不是"每一帧输入"。原先那句评估把
`convertRgaDmaBuf` 的**所有**调用都算成了 YUV→RGB，而输出侧那次（RGB→YUV）与
nv12 那次都不是。

**默认配置的摘要因此仍然是 `400ef781…c16f`**——与 §2.2 记的那个一位不差，也就是说
今天这一整批改动（含 D-6）都没有动默认导出的输出。

复现：`tools/dev/export-parity-rk3588.sh b31bddd [--dma-input <模式>]`。
`--dma-input rgba` 那一次脚本会报"不一致"并以 1 退出——**那是它在尽职**，这次是有意
的变更，判断由读的人做，不由退出码做。

## 3. 已继承的端到端结论（未在本轮重跑）

这些是重构开始前已经取得的结果，作为迁移期的对照目标。它们的**范围就是范围**，
不能外推：

| 路径 | 结论 | 明确不包含 |
| --- | --- | --- |
| Linux RK3588 / 455 帧 OSV | 源码构建与移动后的安装包导出同一素材，两个 MP4 的 SHA-256 完全相同；3840×1920 HEVC 8-bit + 427 个 AAC 包 | 实时、Main10、整链零拷贝、与原版逐位相同 |
| Linux RK3588 常规测试 | 42 项通过（重构前）；**重构后 104 项全部通过**，见第 2.1 节 | 七组 `apple-reference` 在 Linux 上仍有既有差异，见第 4 节 |
| macOS 安装迁移 | Ninja / Make / Xcode Debug+Release 均构建通过；移动后的 Release 包成功导出 16 帧 7680×3840 HEVC Main10 | 全素材、全配置的长序列 |
| macOS OQ102 普通 NN | 单份 455 帧素材两路输入与最终 RGBA16Float 摘要全部相同 | 所有固件、模式、帧率及 OQ102 高精度 |
| macOS OQ101 普通 NN | 6,606 帧对照 | **仍有 3 帧跨次差异未归因** |
| macOS 高精度 | 共同完成 3,274 帧一致后停止 | 完整长序列 |

## 4. 冻结的已知差异

以下差异在重构期间保持**冻结记录**状态（ROADMAP D-5）：重构不得让它扩大，
也不得在结构变更中"顺手"修复，否则两者都无法验收。

1. **Linux 七组数值差异**：`compensation_alpha`、`compensation_curve`、
   `compensation_frame`、`compensation_gains`、`compensation_postprocess`、
   `dynamic_seam_1211`、`edge_compensation` 在 Ubuntu 24.04 / GCC 13.3 的
   RK3588 上与 Apple 参考值不同。整理前后差异一致，属于既有差异而非新引入。
   **2026-09-11 已归因**（除 `compensation_frame` 外）：来源是 libm `powf`/`expf`
   的末位舍入差异，不是编译器的 fma 收缩选择。在 `compensation_alpha` 上做过
   完整分段定量——107,074 次 `powf` 里 259 次不同，**每一处恰好 1 ulp**，且没有
   任何差异绕过 `pow` 产生。因此这条的验收标准改为「幅度不超过 1 ulp 且经由
   `pow`/`exp` 产生」，而不是「逐位相同」。详见
   [fp-contract 结论](fp-contract-hypothesis.md)。

   **2026-09-12：`compensation_frame` 也归因了。** 此前记的是「它既不收缩也不调用
   任何超越函数，仍未归因」——那句话对**文件**成立，对**计算**不成立：
   `src/compensation_frame.cpp` 只有 19 行、自己一次算术都没有，它是
   `adjustDjiCompensationGainFactors` → `calculateDjiCompensationGains` →
   `postprocessDjiCompensationGains` → `refreshDjiCompensationHistory` 的复合，
   而其中三个都调用 `powf`/`expf`。

   拿同一份夹具在两个平台上把输出的位模式逐字倒出来比过（各 24,530,608 个 32 位字，
   320 帧独立 + 80 个四帧序列）：

   | | |
   | --- | --- |
   | 不同的字 | 118,365 / 24,530,608（**0.483%**） |
   | ulp 距离 1 / 2 / 3 / 4 | 88,728 / 29,201 / 340 / 96 |
   | 最大 ulp | **4** |

   所以它是**同一个 libm 差异经由复合累积**的结果：单次调用差 1 ulp，四个模块串起来
   最多到 4 ulp。**而且没有被类别判断放大**——`classes` 是由比较得出的整数，一次
   1 ulp 的差异若在阈值附近翻转了某个类别，输出会差到远超几个 ulp；实测最大只有
   4 ulp，说明这种放大没有发生。

   哈希式的 golden 说不出这些：它只能回答"变了没有"，所以这一条才一直悬着。

   这条数字同时定下了 `NumericalPolicy::boundedError` 的默认上界（ROADMAP §7.1）：
   **一步之后是 4 ulp / 0.5%，不是单次调用的 1 ulp / 0.24%**——复合会累积，而
   `Composition` 承诺的是整条链。
2. **OQ101 三帧跨次差异**：普通 NN 6,606 帧对照中未归因。

   **2026-09-12：排掉了两个候选，仍未归因。** "跨次"指的是同一份输入两次运行结果
   不同——那不是 libm 的末位差异（那种跨平台、可复现），那是**非确定性**。
   3 / 6,606 ≈ 0.045%，正是"偶尔换了个划分"的量级。查了两处最可能的来源：

   * **Core ML 的 `computeUnits::all`**（产品在 `oq101_main10_stitcher.cpp:780` 用的
     就是它，也就是允许把算子分给 ANE / GPU / CPU，而这个划分**可以在两次运行之间
     变**）。实测**否证**：同一份输入在一个进程里连推 16 次逐位相同；把可执行文件
     启动 5 次，输出摘要都是 `0224af6586990a1f`。进程内与跨进程都稳定。
     这条守在 `sdk.migration_coreml_inference` 里——它在哪台机器上红，那台机器上
     `computeUnits::all` 就是不可复现的，那时这条归因立刻成立。
   * **浮点的非确定性累加**（原子浮点加、按完成顺序合并的分块归约）。全树搜过：
     产品代码里**没有** `atomic<float>` / `atomic<double>`，着色器里没有 `atomicAdd`。
     `parallelForRows` 分的是互不相交的行区间，写入不重叠，所以并行与串行逐位相同
     （那条性质本身有用例）。

   * **Metal 侧的归约**。全部 `.inc` 着色器里只有 `edge_compensation_metal.inc` 用
     原子加，而它加的是**整数**直方图桶（`atomic_fetch_add_explicit(localHist+…, 1)`
     与随后的整数合并）——整数加法可交换可结合，顺序无关，因此**确定**。那里的浮点
     累加（`ys[r] += color.x` 等）是每线程一列的局部量，写到 `infos[r*1920+x]`，
     线程之间没有浮点累加。也**排掉了**。

   **还缺什么**：这条结论来自 macOS 上的 OQ101 素材长跑，而手上**只有 OQ102 素材**
   （板子上那段 455 帧）。要归因它需要 OQ101 素材加两次长跑。三个最可能的来源都已
   排掉，所以下一次重跑该先确认的是**差异还在不在**——它有可能早就随某次修复消失了，
   而那同样需要那份素材才说得出。

3. **高精度长序列**：3,274 帧后停止，未覆盖完整素材。

   **2026-09-12 复核：这一条缺的是素材，不是工作。** 它是 macOS 上与原版对照的长跑，
   而对照的另一端是 DJI 的二进制（按 D-2 已经移出产品库、只在
   `research/harness` 里）。手上的固定素材是 OQ102 的 455 帧，跑不出 3,274 帧的
   序列。**可证伪条件**：拿到那份长素材并重跑一次即可继续；在那之前这一条不该被
   写成"已验证到 3,274 帧"以外的任何东西。
4. **GLES 后端无视遮罩的 `srgb_sampling`**（2026-09-11 迁移 PanoRect 时发现）。
   `srgb_sampling` 在 `src/gpu_compute_gles.cpp` 里**一次都没有出现**：该后端
   一律用 `GL_SRGB8_ALPHA8` 上传覆盖遮罩，采样时总会做 sRGB EOTF。而
   `src/metal_gpu.cpp` 遵守它（`.srgb` / `.linear` 两个槽、两种像素格式），
   `src/pano_rect.cpp` 的 CPU 光栅器也遵守它
   （`mask.srgb_sampling ? linear[code] : code / 255.0F`）。

   把这个标志置为 `false` 的恰恰是 **1.2.11 的两个遮罩加载器**
   （`loadDjiStudio101PanoRectMasks1211` / `loadDjiStudio102PanoRectMasks1211`），
   也就是本项目的主路径。因此 Linux 上的 1.2.11 遮罩一直被当作 sRGB 编码采样，
   而 Metal 与 CPU 两条路径按码值采样。三条路径里 GLES 是唯一的例外。

   这属于**既有差异**，不是重构引入的——新的 GLES provider 刻意复现了它
   （`platforms/providers/gles/src/kernels/pano_rect.cpp` 里的 `forceSrgb`），
   因此 §2.2 的端到端逐字节对拍仍然成立。按 D-5 不在结构变更里顺手修：修了
   Linux 的输出就会变，而 §2.2 正钉着那个输出。

   **2026-09-12 已改正，并量清了影响面。** 两条路一起改：legacy 按
   `srgb_sampling` 选内部格式（`GL_SRGB8_ALPHA8` / `GL_RGBA8`），新 provider 去掉
   那个刻意复现缺陷的 `forceSrgb`。

   影响面**取决于遮罩里有没有中间码值**，因为 0 与 255 在两种解码下都一样
   （0→0.0、255→1.0）。把资源里的四张遮罩逐字节数了一遍：

   | 遮罩 | 字节数 | 不同取值 | 中间码值（非 0 非 255） |
   | --- | --- | --- | --- |
   | `102_mask_00.mtk-r8` | 3,686,400 | **2** | **0** |
   | `102_mask_01.mtk-r8` | 3,686,400 | **2** | **0** |
   | `101_mask_fisheye_91_8_l` | 14,745,600 | 217 | 63,669（0.43%） |
   | `101_mask_fisheye_91_8_r` | 14,745,600 | 256 | 71,392（0.48%） |

   所以：

   * **oq102 的遮罩是严格二值的**，这个标志对它**在数学上不可能有影响**。
     `src/oq101_main10_stitcher.cpp` 按 `product_schema == "oq102"` 选 102 那对遮罩，
     而 §2.2 那份固定素材正是 oq102（Osmo 360 II）——所以改正之后端到端摘要仍然是
     `400ef781…c16f`，一位未变，实测确认。**这也解释了为什么端到端对拍从来没有
     发现这个差异**：它在那条路上是惰性的。
   * **oq101 的遮罩有约 0.45% 的中间码值**，那条路上这次改正会改变结果。手上的固定
     素材是 oq102，所以这一条**没有端到端证据**，只有上面这张表说明它会变。
     哪天有 oq101 素材进来，那次导出要重新确立自己的基线。

   `tests/test_migration_gles_pano_rect.cpp` 里那条"非 sRGB 遮罩"的用例仍然要求两侧
   逐位相同，但**相同的原因变了**：此前是两边都强制按 sRGB 采样，现在是两边都按标志
   选。它因此从"守着复现一个缺陷"变成"守着两条路的一致"。

## 4.1 逐位对照之外的一次源级核对（补偿与混合核）

`seam_blend_portable.cpp` / `compensated_blend_portable.cpp` /
`compensation_correct_portable.cpp` 迁移时，除了与旧实现逐位对照，还把新
实现与**着色器源码**逐行比对了一次（`src/pis_flow_ai_warp_metal.inc` 的
`pano_ai_compensate_separate` 与相邻的混合入口）。逐位对照只能证明"新旧
两份 CPU 代码一致"，不能证明"CPU 与 GPU 一致"——两者可以一起错。

核对结论：

| 项 | 混合核 | 逐路补偿核 | 与着色器一致 |
| --- | --- | --- | --- |
| 边缘作用高度 | `fma(w, 0.019f, h*0.5f)` | `h*0.5f + float(uint(w*0.019f))` | ✅ 两个着色器**确实**写法不同；混合那条依赖 Metal 把 `a*b+c` 收缩成 fma |
| 第二路边缘权重 | 显式判负 | uint32 回绕差值 | ✅ 着色器用 uint 作差；回绕后的巨大正数经 clamp 归零 |
| alpha 抑制阈值 | `0.99`，仅 device 1 | `0.990234375`，两种 device | ✅ |
| 过渡带余量比例 | `0.05f` | 不适用 | ✅ 混合入口用 `0.050000011920928955f`（高 3 ulp），两处**不是**同一个常量 |
| 被抑制样本的输出 | 保留另一路 | 整像素零（含 alpha） | ✅ 着色器写 `float4(0)`，不是 `discard`，因此 render pass 的 clear color 不参与 |

一处"看起来是缺陷、实际不是"的项：逐路补偿的 `device_type` 不改变结果。
着色器的判据是 `ca.a < 0.990234375f && (device_type == 1 || device_type == 2)`，
而调用方只接受 1 和 2，合取项恒为真。参数保留在新签名里以维持入参校验，
并由 `provider.host.blend` 的一条用例钉住——哪天有人"把它实现出来"，
那条用例会立刻响。

## 4.2 D-7 归因到四个 `Resize`（2026-09-12）

D-7 记的是「RK3588 上的 `ordinary-fp16.rknn` 输出与同一份权重的参考不相关」，此前的
结论是「复刻是对的，嫌疑全在 .rknn 的转换或它在 RK3588 上的执行」。这一轮把嫌疑范围
收到了**四个算子**，而且用的是**厂商自己的工具**作为独立第三方。

**一、重做一次转换，缺陷照旧。** 在板子上装 RKNN-Toolkit2 2.3.2 重跑
`export_ordinary_onnx.py` → `rknn_build_ordinary.py`：新模型与仓库里那份**字节不同**
（SHA-256 `91729409…` vs `2e8604ef…`，大小恰好相同 2,583,225 字节），行为**完全一样**
（NPU 峰值 1.1357、与 CPU 复刻相关 −0.2002，与此前记录的 1.14 / −0.2001 一致）。
所以这不是一次坏掉的转换，是这套工具链对这张图的稳定结果。

**二、导出的 ONNX 是好的。** 用 onnxruntime 在板子上跑同一份 ONNX：喂 [0,255] 量级的
两种不同纹理，输出相关 0.935 / 0.909、峰值 5.78 对 9.29 / 14.55；交换两路输入，输出
相关 0.853 / 0.906。**它对输入敏感，量级也在 CPU 复刻那个 ~19 的范围里。**

> 顺带记一条夹具教训：第一版探针按 [0,1] 量级喂，于是两种输入都相关 0.999，看起来
> "ONNX 也不敏感"。图内的归一化期望 [0,255]，喂 [0,1] 会让一切都像全黑。
> **"不敏感"先要排除夹具，再谈实现。**

**三、编译之后就不对了，而且这是厂商工具自己量的。** 用 RKNN-Toolkit2 的
`inference`（完全不经过本项目的 C++ 适配）跑**同一份输入**：

| | ONNX 峰值 | RKNN 峰值 | 两者相关 |
| --- | --- | --- | --- |
| 纹理 A out0 / out1 | 5.78 / 5.83 | 0.99 / 2.87 | 0.153 / −0.210 |
| 纹理 B out0 / out1 | 9.29 / 14.55 | 1.59 / 6.71 | 0.239 / −0.191 |
| 全黑 out0 / out1 | 5.89 / 6.02 | 1.07 / 3.05 | −0.266 / −0.214 |

这条同时**排除了三件事**：本项目的 RKNN 适配（厂商工具给出同样的偏差）、输入喂法与
布局（工具自己处理）、以及 Core ML → ONNX 的导出（见第二条）。

**四、缺陷在四个 `Resize` 上。** 编译日志里有**四条** `E RKNN: Unkown op target: 0`，
而算子表里恰好有四个 `Resize` 被指派到 **CPU**：

```
57  Resize  FLOAT16  CPU  (1,2,12,120),(1),(4) -> (1,2,24,240)
60  Resize  FLOAT16  CPU  (1,2,12,120),(1),(4) -> (1,2,24,240)
73  Resize  FLOAT16  CPU  (1,2,24,240),(1),(4) -> (1,2,48,480)
78  Resize  FLOAT16  CPU  (1,2,24,240),(1),(4) -> (1,2,48,480)
```

它们就是两条流头最后的 2× 上采样。ONNX 里的属性是
`mode=linear`、`coordinate_transformation_mode=align_corners`、`scales=[1,1,2,2]`、
**`roi` 输入为空**，opset 13。

**而编译仍然返回成功。** 四条 `E RKNN:` 之后 `build()` 给 0，`export_rknn()` 给 0，
脚本打印 `exported=…`。这就是 D-7 潜伏这么久的机制：**一次"成功"的编译产出了一个算
别的东西的模型**。

**五、转换工具现在自己验产物。** `rknn_build_ordinary.py` 末尾加了一步：拿同一份
非退化输入跑 ONNX 与编译结果，相关低于 0.99 就失败。实测它立刻拦下这张图
（相关 0.175 / −0.184）。没有设备或缺 onnxruntime 时它明说 `verify=skipped`，
不静默通过。

**接下来的两条修法，代价不同：**

* **换一种上采样表达**（例如 `half_pixel` / `asymmetric`，或用 `sizes` 代替
  `scales`）。便宜，但**那是另一个计算**——`align_corners` 是原模型的语义，换掉就不
  再是复刻。
* **把四个 `Resize` 切出模型，由我们自己上采样。** 它们是每条流头的最后一步，
  align_corners 语义由我们控制。代价是模型手术加接线，收益是 NPU 只跑它真正擅长的
  那部分。

**这条修法的代价此前记错了（2026-09-12 更正）。** 原文写的是"本项目三个后端都已经有
流场重采样（`resampleAiFlowMotion` / `ai_resample`）"，那句话会把人引到一个**错的**
复用上：

| 现有的 | 它其实是什么 | 采样位置 |
| --- | --- | --- |
| `resampleAiFlowMotion` | AI **输入**图的 5×5 Gaussian 重采样 | 与流场无关 |
| `ai_resample`（GLES/Metal） | AI **输入** RGBA8 的双线性缩放（定点复刻 Apple GPU） | half_pixel |
| `resizeFlow`（host） | 流场的双线性缩放 | **half_pixel**：`(i+0.5)·W_in/W_out − 0.5` |

三个都不是 align_corners。拿 `resizeFlow` 顶上去**就等于选了另一条修法**（"换一种
上采样表达"），而那条的代价正是"不再是复刻"——区别在于这样换是**悄悄换的**，没人会
在 diff 里看出语义变了。

所以这条修法的第一件事是一个**新**的算子。它现在有了：

* `platforms::host::resizeFlowAlignCorners`（`flow_resample.hpp`），采样位置
  `x_in = x_out·(W_in−1)/(W_out−1)`，`W_out == 1` 时取 0（ONNX 的规定；没有这条守卫
  会除零得 inf，再乘 0 得 NaN）。
* `provider.host.flow_align_corners` 钉住四件事：**两端精确落在源的两端**（这是
  align_corners 的定义性质）、线性场在每个输出位置精确重建、与 `resizeFlow` 过半位置
  不同、**两次 2× 不等于一次 4×**（非线性场上；线性场上相同，所以那条差别来自插值的
  复合而不是坐标映射写错）。模型里是**两次**，合成一次是另一个计算。
* 九个变异抓住七个。漏掉的两个都确认是不可观测的：`W_out<=1` 那条守卫改成返回
  `inSize-1` 不可观测（唯一的输出下标是 0，`0 × 任何有限值` 都是 0；**去掉**守卫则
  立刻 NaN，那一条被抓住），右邻下标的夹取只为内存安全（最后一个输出位置的 dx 恒为
  0，右邻不参与结果）。两条理由都写进了源码。

**而"模型手术"的代价也记错了（同日，第二次更正）。** 原文说那四个 Resize 是"每条流头
的最后一步"。直接在 MIL 图上查它们的消费者（`scripts/models` + `ordinary_mil.load`，
154 个节点）：

| Resize | 下标 | 形状 | 消费者 |
| --- | --- | --- | --- |
| `input1_1_cast_fp16` | 91 | (1,2,24,240) | `conv` #92 **与** `add` #104（`flow_2`） |
| `input4_1_cast_fp16` | 106 | (1,2,48,480) | `conv` #107 **与** `add` #119（`out0`） |
| `input7_1_cast_fp16` | 128 | (1,2,24,240) | `conv` #129 **与** `add` #141（`flow0_1`） |
| `input10_1_cast_fp16` | 143 | (1,2,48,480) | `conv` #144 **与** `add` #153（`out1`） |

**四个都在网络内部，每一个的输出都同时喂给一个卷积和一个残差加法。** 这是典型的
coarse-to-fine 光流金字塔：每一级把流场上采样，再用卷积算增量、加回去。所以"把四个
Resize 切出模型"不是截掉尾巴，而是把模型切成**五段**、在四个边界上各做一次我们自己的
上采样、每个边界还要把结果送到**两个**去处——每帧四次跨 NPU 边界。那条修法原本的收益
论述（"NPU 只跑它真正擅长的那部分"）随之失效。

**于是有一个此前没问过的前置问题：Resize-free 的前缀本身转得对吗？** 那四个算子已经
是 RKNN 自己放到 CPU 上跑的，而实测的现象是**整张图的输出几乎不随输入变化**——这比
"四个张量插值错了"严重得多。如果那四个 CPU Resize 返回的是零或垃圾，残差加法就不
贡献、精化卷积看到的是零，整图近乎输入无关**正好**是这个样子；但也可能问题更广。
这两者的下一步完全不同，所以要先分开。判据是 `export_ordinary_onnx.py` 的
`--stop-at NODE`：把图截断到某个节点、以它为唯一输出。

下面这一节就是那个问题的答案。

## 4.3 D-7 修掉了（2026-09-13）

### 一、判据先搬回主机，但主机看不到这个缺陷

上一节末尾写的"卡在板子的环境上"是**找错了地方**：板子上装不了 RKNN-Toolkit2（它是
x86 的），而转换根本不需要在板子上做。工具链装进一个 amd64 容器（`python:3.10-slim`
+ `libgl1 libglib2.0-0` + `rknn-toolkit2==2.3.2` + `onnxruntime==1.17.3`，最后**强制**
`onnx==1.14.1`——2.3.2 用 `onnx.mapping`，1.16 起没有了），主机于是能编、能对拍。

**而主机上的对拍会给坏模型放行。** 那份有缺陷的模型在 `init_runtime()`（主机模拟器）
上与 ONNX 参考相关 **0.99999**——模拟器上没有真 NPU，也就没有 NPU↔CPU 的交接。所以
主机只能回答"图与权重转得对不对"；"它在板子上算什么"必须在板子上问。
（附带一条工具事实：`load_rknn` 载入的模型不能在模拟器上推理，工具自己会这么说；要在
模拟器上跑就得保留 `load_onnx` + `build` 的那个对象。）

板子上的运行器是一个直接调 librknnrt 的 50 行程序：本项目的 RKNN provider 按**产品
几何**校验（两进 960×96、两出 480×48），截断图会被它如实拒掉。

### 二、截断二分，落到一个算子边界

同一份确定性输入，板子实测，与 onnxruntime 的参考比：

| 截到哪 | 图 | 相关 |
| --- | --- | --- |
| 第一个上采样**之前**（`--stop-at input0_2_cast_fp16`） | 91 节点 / 0 Resize | **0.999997** |
| 那个上采样**本身**（`input1_1_cast_fp16`，此时是模型最后一步） | 92 节点 / 1 Resize | **0.999998** |
| 再往后**一个**节点（`input0_6_cast_fp16`，第一个消费它的 NPU 卷积） | 93 节点 | **0.291602** |
| 残差加法之后（`flow_2_cast_fp16`） | 105 节点 | 0.317619 |
| 整图 | 154 节点 | 0.174829 / −0.184079 |

**转换是忠实的**：权重、布局、喂法、取法全部被这张表排除，CPU 上那个 Resize 自己也
算得对。坏的是它的输出**交给下一个 NPU 算子**这一步——五次编译换来一个算子边界。

> 顺带排除了一条本来很像的嫌疑：`rknn_inputs_set` 喂 NCHW 时**日志里报 −1**
> （`Meet unsupported src layout for normalize: NCHW, only support NHWC src layout!`）
> 却**返回 0**。模型声明的输入是 NHWC。按 NHWC 喂，前缀那条从 0.961 升到 0.999997。
> 本项目的 provider 读的是 `rknn_tensor_attr::fmt` 并按它打包，所以产品路径没踩上；
> 但"返回成功的调用在日志里报错"这件事值得记着。

### 三、三个算子的最小复现

| 最小图 | Resize 落在 | 板子结果 |
| --- | --- | --- |
| CPU 输入 → CPU `Resize(align_corners)` → NPU 卷积 | CPU | 0.99999975（**对**） |
| NPU 卷积 → CPU `Resize(align_corners)` → NPU 卷积 | CPU | **输出全零** |
| NPU 卷积 → NPU `Resize(half_pixel)` → NPU 卷积 | NPU | 0.99999981 |

两件事同时钉住了：**`align_corners` 是触发 CPU 放置的属性**（`half_pixel` 与
`asymmetric` 都落在 NPU 上，同一张图、同一个编译器），而失效的组合是
**NPU→CPU→NPU**，不是"CPU 算子"本身。上一节结尾那句猜测——"如果那四个 CPU Resize
返回零，现象正好一样"——它返回的正是零。

### 四、修法是第三条

上一节列的两条修法，一条改语义（"不再是复刻"），一条要把模型切成五段。实际走的是
第三条，两条的代价都不用付：**把 2× align_corners 上采样写成两次常量矩阵乘**。

可分离的线性重采样就是两个矩阵，每个输出只取两个输入：
`out = Ah · in · Aw`，`Ah` 是 (2H, H)、`Aw` 是 (W, 2W)，行 j 的两个权重取自
`j·(n−1)/(2n−1)`——**与 `Resize(align_corners)` 逐个相同**，不是近似（ONNX 上两种写法
差 2.4e-6）。ONNX 的 `MatMul` 会把二维操作数在 N/C 上广播，所以我们这侧连转置都不用
写；编译器自己把它变成转置加 1×1 卷积，**整张图留在 NPU 上**：

```
3    Transpose  FLOAT16  NPU  (1,2,12,120)              -> (1,12,2,120)
4    Conv       FLOAT16  NPU  (1,12,2,120),(24,12,1,1)  -> (1,24,2,120)
5    Transpose  FLOAT16  NPU  (1,24,2,120)              -> (1,120,2,24)
6    Conv       FLOAT16  NPU  (1,120,2,24),(240,120,1,1)-> (1,240,2,24)
7    Transpose  FLOAT16  NPU  (1,240,2,24)              -> (1,2,24,240)
```

代价：模型 2,583,225 → 3,350,585 字节（四组矩阵），四步上采样合计 ~0.3 ms，而原先四个
CPU Resize 是每个 225 µs。`export_ordinary_onnx.py` 因此拒绝非 align_corners 的
`upsample_bilinear`——那会是另一个滤波器，不能由这些矩阵顶替。

### 五、验收

| | 与 ONNX 参考相关（板子，同一份输入） | 峰值 |
| --- | --- | --- |
| 取回的那一份 `.rknn` | 0.174829 / −0.184079 | 0.95 / 2.88 对 4.94 / 4.79 |
| 重建的 `.rknn` | **0.999999 / 0.999999** | 4.95 / 4.80 对 4.94 / 4.79 |

真素材上（`sdk.migration_rknn_inference`，板子）：CPU 复刻峰值 19.4049、NPU 峰值
19.3906、**相关 1.0000**（此前是 −0.2001、峰值 1.14 对 19.4049）。那条用例的最后一段
因此从"断言缺陷仍在"改成正向验收，并且多断言一条**峰值同量级**——相关对整体缩放不
敏感，而旧行为正是把峰值压到十七分之一。

成片上（十帧、两侧 seam 960、输出 3840×1920）：

| 对比 | `mse_y` | `psnr_avg` |
| --- | --- | --- |
| 新链（重建模型）对旧实现（重建模型） | 1.25–1.77 | 46.7–48.1 dB |
| **同一个二进制，只换模型**：重建 vs 取回 | 2.50–3.38 | 44.3–45.6 dB |
| 新链（取回的模型）对旧实现（重建模型） | 2.88–3.63 | 43.9–44.9 dB |

第一行与修之前记录的 1.24–1.76 / 46.7–48.2 一致——**两侧共用同一个模型，所以对拍数字
不该变**，它没变。第二行是这次修法对画面的实际影响，比残差项大一个量级。
`tools/dev/export-parity-rk3588.sh` 因此把 `.rknn` 显式钉在两侧：不钉的话它比的是模型
而不是代码（钉住之后整片 455 帧仍然逐位相同）。

### 六、判据补在编译期

`rknn_build_ordinary.py` 现在截获**编译器自己的日志**（那些行是原生库写到 fd 2 的，
`contextlib.redirect_stderr` 看不见），出现 `Unkown op target` 就拒绝发布产物——实测
当场拦下旧图的四个算子，并且**什么都不写出**。相关性那条 `verify()` 仍然需要板子，
理由见本节第一条。

那条没被采用的修法留下了一个算子：`platforms::host::resizeFlowAlignCorners` 与
`provider.host.flow_align_corners`。它**不在产品路径上**了，留着是因为它钉住的性质正是
导出矩阵必须满足的那些（两端精确、线性场精确重建、两次 2× 不等于一次 4×）。

## 4.4 HighPrecision 三个模型包能不能上 NPU（2026-09-13）

问题是调用方提的：**先量清楚算子支持，再决定要不要做 RKNN 转换。** 下面每一行都是
在 RKNN-Toolkit2 2.3.2 上编一遍量出来的，判据是编译器自己那行 `Unkown op target`
（D-7 之后我们知道它不是警告：没有 NPU 目标的算子会被放到 CPU 上，而那一次，夹在两个
NPU 算子之间的那个 CPU `Resize` 在板子上交出来的是零）。**属性带着真实值问**——同一个
算子换一个属性就可能换一边，`align_corners` 就是那样。

> **2026-09-13 更正了这条判据的强度。** "落到 CPU 上就会归零"是**过宽**的：同样落在
> CPU 上的 `Reshape`（改批量维那种，NNFlow 里有一批）夹在两个 NPU 算子之间**算得对**
> ——板子上量到相关 1.000000、max diff 2.9e-4（fp16 噪声）。所以归零是 `Resize` 特有
> 的，而"落到 CPU 上"是**风险信号，不是结论**：每一处都要在板子上量。转换工具那条
> 判据因此改成"落在 CPU 上的算子数必须等于调用方声明的那个数"
> （`--expect-cpu-ops`，默认 0），而不是"必须为零"——后者会把 NNFlow 这种本来正确的
> 图也拒掉。

### 一、三个包的规模

| 包 | 非 const 算子 | 算子种类 | 权重 |
| --- | --- | --- | --- |
| NNBackbone | 47 | 8 | 8.4 MB |
| NNFlow | 899（多输出的 split 展开后 934） | 26 | 15.7 MB |
| PostProcesser · WithoutBlending（warp） | 166 | 25 | 1.1 MB |
| PostProcesser · OnlyBlending（blend） | 22 | 9 | 0.9 MB |

三套 PostProcesser 几何（384×3840 / 600×6000 / 768×7680）的算子表逐项相同，权重
文件也逐位相同（只有 `model.mil` 不同）。

### 二、编不上 NPU 的四种形式，与它们的等价写法

| 形式 | 结论 | 等价写法 |
| --- | --- | --- |
| `Resize(linear, align_corners)` | 没有 NPU 目标 | **两次常量矩阵乘**（D-7 的修法，已验证） |
| `Resize(nearest, 非整数比例)`（1.0667/1.0079） | 没有 NPU 目标 | 同上：最近邻也是稀疏线性映射，每行一个 1（夹心探针验过） |
| `ScatterElements`（扁平下标、axis=0 与 axis=3 都试了） | 没有 NPU 目标 | **有**（2026-09-13 更正，见下） |
| `ScatterND` | 工具自己的常量折叠就过不去 | — |

另外两条要记下来，因为它们**是探针的假阴性**：孤立成图的 `Unsqueeze` 与
`Reshape` 也报"没有 NPU 目标"，但夹在卷积之间就干净了——形状类算子本来要被融进相邻
的计算算子里，一张只有它自己的图里没有可融的对象。所以探针必须带上下文。真正有问题
的 reshape 只有"把通道折进高度"那一种（[1,4,96,768] → [1,2,192,768]），而两个模型
里没有这种形状。

### 三、剩下的全部编上了 NPU —— 但"编上了"不等于"跑得动"

> **2026-09-13 更正，而这一条是方法上的错。** 下面这张表是**编译器**的回答：我按
> `Unkown op target` 判"支持"，而没有把每一条拿到板子上跑一遍。`GridSample` 因此被
> 报成支持——它编得过、没有 marker，但板子上 `rknn_init` 直接失败：
>
> ```
> E RKNN: Unsupport CPU op: GridSample in this librknnrt.so, please try to
>         register custom op by calling rknn_register_custom_ops ...
> ```
>
> 也就是说编译器把它**静默放到了 CPU 上**（连 marker 都没有），而这个运行时里没有它的
> CPU 实现。只含一个 GridSample 的最小图在板子上同样失败，所以这不是别处的连带。
>
> **判据因此要两段**：编译期看有没有 marker，**再到板子上 `rknn_init` 加一次推理**。
> 只做第一段会得出"支持"这个错结论，而它会让人按错的前提立项。

`GridSample`（align_corners、归一化坐标）、`LayerNormalization`、GELU 的 Erf 分解、
`Softmax`（含 rank-5 上 axis=2）、batch 为 2 与 6 的卷积与 MatMul、rank-3↔rank-5 的
reshape、注意力的两个转置、非整数比例的**双线性**下采样（0.16667）、`Tile`、
`Split`、`ReduceSum`、`Slice`、`Gather`、`Pad(reflect)`、`MaxPool 7×7`、`AveragePool`、
`BatchNormalization`、`LeakyRelu`、`Clip`、`Not`+bool `Cast`、`Ceil`、`Div`。

> **2026-09-13 更正：那四个 scatter 的下标是常量，不是数据相关的。** 我从图里有
> `ceil`/`logical_not`/`reduce_sum` 就推断下标是算出来的，而**没有去查它们的来源**。
> 查完是这样：
>
> | scatter | 下标 | updates | 写的是哪一片 |
> | --- | --- | --- | --- |
> | 0 | **常量** int32[59904] | **常量** float32[59904] | 第 70–95 行（底部 26 行），三通道全宽 |
> | 1 | **常量** int32[64512] | **常量** float32[64512] | 第 0–27 行（顶部 28 行），三通道全宽 |
> | 2 / 3 | **常量** int32[1344]（两个共用） | 算出来的 | 最后 7 列（x = 761..767），两通道全高 |
>
> 四个都是**连续的带写入**：两个常量补丁在顶/底行带（天顶与天底，两眼重叠退化的地方），
> 两个在 360° 接缝那 7 列。都能静态表达成 `Slice` + `Concat`，而那是 NPU 走得惯的形状
> （`masked_blend_static` 那条探针已经量过它编得上）。
>
> **所以 PostProcesser 编不上 NPU 的理由收窄了**：scatter 不是拦路虎。

### 四、真正的唯一拦路虎是 GridSample，而它卡在运行时

两个模型都要它：NNFlow 十个、warp 六个。而 librknnrt 2.3.2 里**没有它的 CPU 实现**
（板子上 `rknn_init` 直接失败，只含一个 GridSample 的最小图同样失败）。其余每一样都有
路：scatter → Slice+Concat（上面那张表）、align_corners 双线性与非整数最近邻 → 常量
矩阵（D-7 那条修法）、rank-5 的单轴 slice → rank-3 视图（NNFlow 的崩溃就是这么绕过的）。

三条路，代价与依赖各不相同：

| 路 | 代价 | 依赖 |
| --- | --- | --- |
| 注册自定义算子（`rknn_register_custom_ops`） | 一份自己的 GridSample（**已经有了**：`platforms/host/grid_sample`） | **缺厂商的 `rknn_custom_op.h`**——库导出了那两个符号，但那个头不在仓库里；照 ABI 自己声明是静默的内存损坏 |
| 在十处（warp 再六处）切开模型 | NNFlow 变 11 个子模型，每帧跨界 **26.32 MB**（fp16，十个 resample 的输入加输出）；中间张量都很小（[1152,1,12,96] 与 [1152,9,9,2]） | 无外部依赖 |
| warp 与 blend 自己实现 | 188 个算子，参照已经有了（§4.5） | 无外部依赖，但**它不解决 NNFlow**——那十个 GridSample 还在 |

### 五、于是分工

**两个 CNN 交给 NPU，warp 与 blend 由本项目自己实现。** 后者本来也不是神经网络——
它是重采样加多带融合，与 ordinary 那条链里已经有的 kernel 同类。

### 五、导出与验收

`scripts/models/mil_graph.py`（通用 MIL 读取器）加
`scripts/models/export_highprecision_onnx.py`（MIL → ONNX，31 种算子，**没实现的当场
失败**）。

| | MIL 算子 | ONNX 节点 | 输入 | 输出 |
| --- | --- | --- | --- | --- |
| NNBackbone | 47 | 45 | 2 | 4 |
| NNFlow | 934 | 1055 | 19 | 2 |

**参照是系统的 Core ML**（这套权重的参考实现）：把产品缓存下来的、已解密的
`.mlmodelc` 交给一个 60 行的 Swift 运行器（`MLModelConfiguration.computeUnits =
.cpuOnly`），与 onnxruntime 跑同一份确定性输入对拍：

| | 与 Core ML 的相关 | 差的 rms / 信号 rms |
| --- | --- | --- |
| NNBackbone `features_s16` | 0.999950 | 1.01% |
| NNBackbone `features_s8` | 0.999903 | 1.39% |
| NNFlow `flow_00` / `flow_01` | 0.997548 / 0.998296 | ~2% |

**这 1–2% 不是导出错了，也不是"精度"这个词能打发掉的——两者都量过。** 把同一张
ONNX 转成 fp16 再跑，与 fp32 的差只有 0.06–1.07（对 Core ML 的差是 2.5–37），所以
输入与权重的舍入解释不了它；而误差按通道看是**相对**一致的（flow_00 通道 0 是峰值
的 11%、通道 1 是 9%），不是某一路坏掉的形状。剩下的解释是**卷积的累加精度**：
Core ML 在 fp16 里累加，onnxruntime 在 fp32 里累加。这与 ordinary 那条链上早就记下
的同一件事一致——那里 Core ML 对 CPU 复刻的峰值是 19.3438 对 19.4049（0.3%，77 个
卷积），这里是 178 个卷积。`ordinary_mil.py` 的抬头写的"FP32 卷积累加是一种候选的
数值政策，不是与 Core ML 逐位相同的声明"说的就是这件事。

**NNBackbone 的 RKNN 产物在板子上验收通过**：与 ONNX 参考相关 **1.000000 /
0.999996**（差的 rms 是信号的 0.098% / 0.288%），与 Core ML 相关 0.999950 /
0.999907——**NPU 与 ONNX 的一致程度高于 ONNX 与 Core ML**，也就是说编译这一步没有
引入新的偏差。perf 表里除输入输出算子之外没有 CPU 算子。

**NNFlow 现在编得出来，但在这块板子上跑不动。** 两件事分开说。

*编译那一关过了。* 原先 RKNN 2.3.2 在它自己的常量折叠里抛
`TypeError: argument of type 'NoneType' is not iterable`，定位收到 646–651 那六个节点
（两组 rank-5 的 `Slice`+`Reshape`）。改法是导出器把**单轴的 slice 写在 rank-3 的视图
上**：`[前面所有轴的积, 这一轴, 后面所有轴的积]`，切中间那一轴，再 reshape 成声明的
形状。元素顺序逐个不变（numpy 上验过两处真实形状），而 rank-5 的切片因此变成任何工具
链都走得惯的形状。改完整图编过（status=0），产物 412 MB——**那个尺寸本身是个问题**
（权重只有 15.7 MB），还没查。

*运行那一关没过。* 板子上 `rknn_init` 直接失败：这个 librknnrt 里**没有 `GridSample`
的 CPU 实现**，而 NNFlow 有十个（MIL 的 `resample`）。三条路各自的代价还没量：
注册自定义算子（`rknn_register_custom_ops`，我们的 provider 可以实现一个 GridSample）、
换更新的 librknnrt、或者在十个 GridSample 处把模型切开。

下面这段是崩溃定位期间的记录，留着因为方法可复用：RKNN 2.3.2 在它自己的常量折叠里抛
`TypeError: argument of type 'NoneType' is not iterable`
（`graph_optimizer.py:1130 fold_constant.check_inputs`），与 D-7 那种"编译成功但算
别的"不同——这一次是工具自己崩。按 D-7 的老办法截断二分（`onnx.utils.extract_model`
取前缀）：前 645 个节点编得过，前 651 个编不过，**范围收到 646–651 这六个节点**，
它们是两组 `Slice` + `Reshape`（rank-5 上取第 2 帧再压回 rank-4）。

手搭的最小图**重现不了那次崩溃**：`conv → reshape 到 rank-5 → slice 轴 1 →
reshape 回 rank-4 → conv` 四种写法（轴全写 / 只写真的在切的那一轴 × 有无
value_info）都编得过。所以触发点不是"rank-5 的 Slice"本身，还在窗口里的别处。

**不过这一轮量到了一件更要紧的事**（见上面那条更正）：那张最小图在板子上的 perf 表
里，落在 CPU 上的是**改批量维的 `Reshape`**（1 批变 3 批），`Slice` 反而在 NPU 上；
而它的输出与 numpy 参考**相关 1.000000**。NNFlow 里有一批这样的 reshape，此前按
"CPU 算子会归零"的判据它们看起来是致命的——**不是**。

## 4.6 GridSample 走通了，NNFlow 跑起来了但数值还不对（2026-09-13）

§4.4 里那三条路，调用方选了第一条：取厂商的 `rknn_custom_op.h`、注册自定义算子。

### 一、自定义算子这条路是通的（板子实测）

导出器把 `resample` 写成 `rknn.custom` 域里的 `cstGridSample`，运行期由
`platforms/providers/rockchip-rknn/src/grid_sample_custom_op.cpp` 挂上
`platforms::host::gridSampleBilinearBatch`。**数值没有第二份**。

判据是六个只含一个 `cstGridSample` 的最小 .rknn（三种填充 × 两种 alignCorners），参照
取自 onnxruntime 的标准 `GridSample`，六组两两差 0.41–1.54（所以属性被忽略不可能平凡
通过）。板子实测：

| 变体 | 最大绝对差 |
| --- | --- |
| zeros / half-pixel | 6.10e-5 |
| zeros / align_corners | 1.98e-4 |
| border / half-pixel | 2.44e-4 |
| border / align_corners | 1.98e-4 |
| reflection / half-pixel | 2.44e-4 |
| reflection / align_corners | 1.98e-4 |

都是 fp16 输出舍入的量级。另有一次**故意不注册**：那一次必须失败——不然"六组都对"
不能排除这一步其实被别的实现接走了。用例是 `provider.rockchip.grid_sample_custom_op`。

### 二、四件只有板子能答的事

厂商文档答不了，所以逐条量：

| 问题 | 量出来的答案 |
| --- | --- |
| `rknn_input::fmt` 填 `RKNN_TENSOR_NCHW` 让运行时转换 | **不行**。算子收到**全零**，而 `rknn_inputs_set` 与 `rknn_run` 都返回 0。图的输入在产物里是 NHWC（dims 已被 permute），必须自己排好再喂 |
| `rknn_register_custom_ops` 会不会先试调一次 `compute` | 不会（回调计数 +0），所以"被调用了恰好一次"数的是真正的派发 |
| 在不含该算子的模型上注册会不会被拒 | **接受**，于是 `RknnInference::create()` 可以无条件注册 |
| 算子属性能不能是字符串 | 不能。`rknn_custom_op_get_op_attr` 只给 `rknn_tensor_type` + 定长数组，所以填充模式编码成整数 0/1/2 |

工具链那一侧还有一条：**`reg_custom_op` 的 `compute` 必须返回列表**。返回裸 ndarray 时
工具链去取它的第一片，症状是一个形状上报 `Invalid rank for input: sampled Got: 3
Expected: 4`、另一个形状上是 graph_optimizer 里的 `IndexError`——两条都指不到真正的原因。

### 三、NNFlow 整张图跑起来了

412 MB 的产物在板子上：

```
rknn_init = 0（734 ms），RSS 937.7 MB
输入 19 个，输出 2 个（全 fp16，输入 NHWC/原生 NC1HWC2，输出 NCHW）
第 1 次 rknn_run = 0（898 ms），自定义算子被调 10 次，RSS 1030.9 MB
第 2 次 rknn_run = 0（851 ms），自定义算子被调 10 次
```

十次恰好对应图里十个 `cstGridSample` 节点。**这一步此前是失败的**（`rknn_init` 直接
拒绝）。

### 四、但输出还不对，而它被定位到了 s16 的注意力块

夹具走真实链路造：一对有视差的纹理图 → NNBackbone（onnxruntime）→ 特征三槽，
`is_first_frame=1`、迭代上下文与 p_flow 归零。参照是**同一个导出器**出的标准
`GridSample` 版在 onnxruntime 上的输出，光流峰值 2.67 / 2.82 px（合理量级）。

板子上实测：`flow_00` 相关 0.0966、`flow_01` 0.1533，峰值 8172 / 26176。

**第一版夹具是随机噪声，参照自己就给出 269 px 的光流。** 那不是这个模型的工作范围，
拿它对不上说明不了运行时有问题——所以换成了真实链路。这一条要记下来：**夹具不合理
时，"对不上"是关于夹具的结论，不是关于被测对象的。**

用带中间输出的编译做二分，按拓扑序找首次分叉。两轮之后落到一个具体的算子对上：

| 节点 | 张量 | 相关 | |
| --- | --- | --- | --- |
| 0 | `image_00_3` | **1.000000** | 输入喂法是对的 |
| 78 | `linear_11` | 0.999994 | |
| 83 | `x_9` | 0.999990 | |
| 87 | `reshape_1` `[576,3,192]` | 0.999990 | |
| 89 | `linear_12` `[576,3,192]` | **0.999992** | 批量 576 的 rank-3 MatMul+Add **是对的** |
| 90–91 | `input_33` `[576,3,192]` | **inf** | ← 首次分叉 |
| 163 | `var_696` | **1.000000** | s8 那一半一直精确 |
| 475 | `input_371` | 0.999999 | 另一条数据路一直是对的 |

节点 90–91 是一对**沿批量轴（axis 0）的 `Split` + `Concat`**：把 `[576,3,192]` 切成两个
`[288,3,192]`、**对调**再接回去（两条带互换，时序注意力要它）。前一个算子同形状、
同批量、算得对；这一对出来就是 inf。

编译期唯一的迹象是一串（`optimization_level` 0 与 3 都有，只是数量不同）：

```
E RKNN: REGTASK: The bit width of field value exceeds the limit,
        target: v2, offset: 0x4038, shift = 0, limit: 0x1fff, value: 0xb810
```

**一个 13 位的寄存器字段（上限 8191）被塞进 47120。** `build()` 照样返回 0——与 D-7
同一类：编译器抱怨了，然后报告成功。

### 五、用实验排除掉的三条

每一条都是先有假设、再建一次产物、再在板子上量：

| 假设 | 怎么排除的 |
| --- | --- |
| 那两个落在 CPU 上的秩 5 `Add`（`[2,3,192,6,48]`） | 改写到秩 4（onnxruntime 逐位相同，CPU 落点正好少这两个）。板子上分叉**一点没变** |
| fp16 溢出 | 把 1094 个中间张量全取出来扫幅值，**最大 492**，超过 65504 的有 0 个 |
| `exSDPAttention` 融合出错（RKNN 把注意力融成一个算子，8 个，序列长只有 3） | `optimization_level=0` 重编一次：REGTASK 照旧，板子上相关 −0.08，**没有变好** |

还有一条方法上的：**第一版夹具是随机噪声，参照自己就给出 269 px 的光流**。那不是这个
模型的工作范围，拿它对不上说明不了运行时有问题——所以夹具换成了真实链路（NNBackbone
在一对有视差的纹理图上的输出，`is_first_frame=1`）。**夹具不合理时，"对不上"是关于
夹具的结论，不是关于被测对象的。**

### 六、缩到一个五节点的最小复现，判据是批量

一路缩下来（每一步都在板子上量），落到这样一张图：

```
x (图的输入) → MatMul+Add → Gather(axis=0, 把前后两半对调) → MatMul+Add → y
```

| 批量 N（张量 `[N,3,192]` fp16） | 与 NumPy 期望的相关 |
| --- | --- |
| 6 | **1.000000** |
| 72 | **1.000000** |
| 144 | 0.561630 |
| 288 | 0.272120 |
| 576 | 0.117173 |

**同一个排列，只换批量。≤72 精确，≥144 开始错，而且越大越错。**
`build()` 返回 0，`rknn_run` 返回 0，没有任何诊断。

而位置也要紧。把那次排列挪到**图的输入**上（`Gather → MatMul+Add → MatMul+Add`，
数学上等价，因为按行的仿射与行置换可交换）：**相关 1.000000**。所以判据是两条：

> RK3588 / RKNN 2.3.2 上，对**由 NPU 算子产出**的 `[N,3,192]` fp16 张量沿轴 0 做
> 排列（`Gather`，或等价的 `Split`+`Concat`——编译器自己会把后者折成前者），
> N ≥ 144 时结果是错的；N ≤ 72 精确；输入换成图的输入时任意 N 都精确。

这一条和 D-7 是同一个形状（"同一个算子作为整图最后一步是对的，夹在 NPU 算子之间不是"），
只是算子从 `Resize` 换成了批量轴的排列。

`REGTASK` 那串错误**不是原因**：十节点的真实切片 REGTASK=0 而结果照样错（相关 0.088），
上面这张五节点图也是 REGTASK=0。它只是同一批大形状的另一个症状。**但它仍然值得有守卫**
（`register_task_overflow`）：编译器说了然后返回成功，这一类必须拦。

### 七、三种改写都试过，都被折回去了

| 改写 | onnxruntime | 板子 |
| --- | --- | --- |
| `[1,576,576]` 的 rank-3 视图上切/接 | 逐位相同 | **没变**（算子表里仍是 `Gather (576,192,1,3),(576)`） |
| `[2,288,3,192]` 上按 N=2 切/接 | 逐位相同 | **没变**（0.117173，与不改写逐位相同） |
| 拆成八段、每段批量 72，再接回 | 逐位相同 | 0.531809——比原来好，但仍错：最后那次 `Concat` 又产出一个 576 批量的张量 |

**用 reshape 包起来不算改写**：`reshape → 排列 → reshape` 本身就是同一个排列，编译器
有权把它折回去，而它确实折了。

孤立成图也不是可用的载体：只含批量 MatMul + Softmax 的极小图让工具链**直接 segfault**
（批量从 576 扫到 1 都一样）；73 节点的注意力子图编得出来，但只给出相关 0.837 的温和
偏差，看不到那个 inf——**上下文变了，缺陷的严重程度也变了**。32 节点与 10 节点的切片
REGTASK=0，而 10 节点那一片仍然算错。

### 八、切开之后 NNFlow 在板子上跑对了

既然不能在一张 .rknn 里绕开，就**把两类东西交给主机**（链里本来就有主机那一跳）：四处
批量轴的排列（一次 memcpy），以及那个对应场注意力（第十节说明为什么）。
`scripts/models/split_nnflow.py` 做切分，`verify_split.py` 先在 onnxruntime 上验切分本身，
`RknnTensorSession` / `RknnTensorChain`（19 进 2 出，按名字取张量）在板子上把七段串起来。

| | 相关（对 float32 参照） | 最大差 / 参照峰值 |
| --- | --- | --- |
| 整图编一个 .rknn | 0.0966 / 0.1533 | 6500× / 7800× |
| 五段（只把排列交给主机） | 0.9860 / 0.9725 | 0.24× / 0.68× |
| **七段（注意力也交给主机）** | **0.999895 / 0.999859** | 0.022× / 0.034× |
| 参考：Core ML 自己的 fp16 路对它的 fp32 路 | 0.9990 / 0.9987 | 0.064× / 0.083× |

**板子现在比产品自己那条 fp16 路更准。** 七段 5.5 / 60.2 / 65.5 / 68.5 / 60.2 / 65.5 /
66.6 MB（共 392 MB，最大一段 68.5 MB——`kMaxModelBytes` 那个 256 MB 的上限不再挡路）。
判据是 `provider.rockchip.nnflow_chain`，门槛 0.999 与峰值的 10%。

### 九、切分自己踩到的两个坑，都不是原图的问题

| 现象 | 原因 | 修法 |
| --- | --- | --- |
| 消费段把 `x_31_cast_fp16`（`[2,1,192,6,48]`）reshape 回 `[2,192,6,48]` 之后**前 64 个通道对、后面全错**（同位置 rank-4 的那条精确 1.000000） | **秩 ≥ 5 的张量不能当段边界**：运行时对它报的 dims 与 size 与我们喂的排布不是一回事，而两个调用都返回 0 | 切分器把产出它的节点复制进消费段，直到没有秩 > 4 的张量跨段。这些张量本来就是两个 rank-4 张量之间的 reshape 绕行 |
| 段编不过，崩在 `graph_optimizer.fold_constant.check_inputs`（`TypeError: argument of type 'NoneType' is not iterable`） | 导出器造的**临时张量没有登记 value_info**。整图能编是因为工具链自己推了；切开之后它们成了段的输入，而没有声明形状的输入推不出来 | 导出器的 `reshape()` 与另外四处现在都 `declare()` |

`extract_model` 还会丢掉自定义域的 opset import——切分于是把一张能编的图切成
`No opset import for domain 'rknn.custom'`。切分器把它补回去。

另外记一条**两次踩到的**：`tensor_shapes()` 这类"张量名 → 形状"的表**必须把 initializer
也收进来**。只收 value_info 时，凡是以"这个常量的最后一维是不是 2"为条件的判断都永远为假，
而输出是"图里没有这个模式"——看起来像结论，实际是漏了一半的表。

### 十、那一个量级追到了根上，并且修掉了

板子五段链是 0.9860 / 0.9725，而 Core ML 自己的 fp16 路是 0.9990 / 0.9987，所以那不是这个
模型 fp16 的底线。残差逐张量追下来落在**对应场注意力**那一块：

    flow[i] = Σ_j softmax(<X_i, Y_j>·scale)[j] · value[j] − grid[i]

`value` 与 `grid` 是坐标常量，所以 softmax 权重上的误差被坐标的臂长（±47）放大成光流误差。
**判定的测量**：把板子自己产出的 `var_716` / `var_719`（RMS 相对误差 0.12% / 0.15%）取下来，
在主机上按 float64 重算这一块：

| | flow_1 最大差 | RMS |
| --- | --- | --- |
| 板子（全程 fp16） | 0.4046 px | 0.0947 px |
| 主机 float64 + **板子自己的**输入 | **0.0144 px** | **0.0019 px** |
| 主机 float64 + 参照的输入 | 0.0000 px | 0.0000 px |

**所以主导项是这一块自己的 fp16 算术，不是它的输入。** 而那 0.4 px 正是用来采样相关体的
坐标，相关体沿采样方向变化很快，于是被放大成值上几倍均值，再经六次递归精化累积。

于是把这一块搬到主机上用 double 算（链本来就有主机那一跳）。整条链因此从 0.9860 / 0.9725
到 **0.999895 / 0.999859**。

### 十一、追到这里之前排除掉的五种改法

每一条都先有模型或模拟支持，再建一次产物、再在板子上量。**它们全都无效**，记下来是因为
每一条都是当时显而易见的读法：

| 改法 | 结果 |
| --- | --- |
| 秩 5 的 CPU 逐元素 `Add` 降到秩 4 | 板子上分叉一点没变 |
| fp16 溢出 | 1094 个中间张量全扫过，最大 492，超过 65504 的 0 个 |
| `exSDPAttention` 融合 | `optimization_level=0` 重编：相关 −0.08，没有变好 |
| 三种 reshape 包装的排列改写 | onnxruntime 上逐位相同，板子上**逐位不变**——编译器把 reshape 折回去了 |
| 精确改掉那处灾难性相消（`Σ w·(v−g)`，softmax 行和为 1 所以恒等） | float32 上只差 2e-4，板子上 0.9860→0.9860 |
| 注意力点积 K 维切 4 组 + 树形求和（模拟里 0.387→0.148 px） | 编译器没有融回去（`exMatMul` 从表里消失），板子上 0.9860→0.9866 |

后两条为什么无效，第十节给出了答案：误差既不在相消上、也不在累加的**长度**上，而在这一块
**整体**的 fp16 算术上——只有把它挪出 fp16 才有用。

还有两条路拿不到，也都验过不是假设：`float_dtype` 只接受 `float16` / `bfloat16` /
`tfloat32`，而 `tfloat32` 让工具链直接崩；`op_target` 只接受 `Softmax` 这类算子，MatMul
被融成 `exMatMul` 之后不在它的键空间里（`Invalid key of 'var_728_cast_fp16'`）。

## 5. 无法重建的资产

这些资产没有可复现的生成链，删除即永久丢失，迁移时必须整体保留：

| 资产 | 位置 | 说明 |
| --- | --- | --- |
| 提取的 DJI 算法资源 | `resources/dji-studio/1.2.11-build28782/` | 模型权重、remap 表、标定、遮罩；由 SHA256SUMS 锁定 |
| 转换后的推理模型 | `resources/models/` | `ordinary-fp16.rknn`、`ordinary-static-fused.mnn`，有 SHA256SUMS |
| 内嵌模型图 | `src/*_model_data.inc`、`src/high_precision_post_resources.inc` | 暂无可复现的生成器，按固定源资产审计，不直接删除 |
| golden 头文件 | `tests/fixtures/` | 部分捕获自 Apple 原版，无法在非 Apple 环境重建 |
| Rockchip 用户态运行库 | `third_party/rockchip/` | 有 `provenance.json` 与 SHA256SUMS |

## 6. 复现命令

```sh
# macOS 全量回归（含 harness 契约测试）
cmake --preset macos-dev -DPANOSTITCHKIT_BUILD_DJI_HOST_HARNESS=ON
cmake --build --preset macos-dev --parallel 8
ctest --preset macos-dev

# 只跑 Apple 逐位参考
ctest --test-dir build/macos-dev -L apple-reference --output-on-failure

# Linux RK3588 上执行同一组逐位对照
cmake --preset linux-rk3588 -DPANOSTITCHKIT_BUILD_TESTS=ON \
  -DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON
ctest --test-dir build/linux-rk3588 -L apple-reference --output-on-failure

# 产品边界
tools/dev/check-boundaries.sh --all
python3 tools/dev/asset_inventory.py --check
```
