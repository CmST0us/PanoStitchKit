# DJI Studio 1.1.45 PISFlowAiAB 对齐记录

## 结论

`product=53.0.0` 会进入 `DEVICE_TYPE=3` 的独立 `PISFlowAiAB` 分支。它不是普通 `PISFlowAi` 加旋转，也不能复用普通 AI 模型。当前 Host 采用纯 C++17，通过 `dlopen` 与 Objective-C runtime 调用 DJI 原始实现；没有重写或近似 MNN、SunGlare 和融合算法。

正式路径固定为：`initWithStitcherInfo:`、`stitchMethod=1`、物理 `BGRA8`、`use_dinfer=false`，随后同步调用 `aiStitchSeams:seam1:isCompensate:enableSunGlare:sgGammaTex:`。在 DEVICE_TYPE=3 分支中，产品依次完成双输入 180° 翻转、上下换序、`PISFlowAiAB::calcBidirection`、`NovelLinearBlendShrink`，最后将输出翻回；`isCompensate` 参数在该分支不读取。

## MNN 模型与张量

模型文件名由 DJI 的 `ModelHelper` 规则生成：

```text
((project << 48) | (model << 32) | (backend << 24) | device)
    XOR 0xabc123456789def0
```

`PISFlowAiAB + MNN` 对应 `abc323446689def0.bin`，普通 `PISFlowAi + MNN` 对应 `abc023446689def0.bin`，二者不可替换。AB 模型使用 `input0`、`input1`、`output0`、`output1`；产品 dInfer 对应路径明确校验 `[1, 3, 96, 960]`，MNN 路径从模型读取同组动态尺寸。完整 seam 会先缩放到 960×96 的推理域。

## 固定资源指纹

只接受 DJI Studio 1.1.45（build 26798）arm64 对应资源：

| 资源 | SHA-256 |
| --- | --- |
| `DualStitcher` | `9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17` |
| `default.metallib` | `77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e` |
| `libMNN.3.1.2.dylib` | `da33015df632cdfcb234bb261314301e42b09f87ce13e6f54a137e2f5df9810f` |
| `libdInfer.dylib` | `ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9` |
| `openmcv2` | `a083a0b1db932b40ed6393270e3c184b73f611232687c6cfdd8d65f441db57a9` |
| `ml_fis` | `308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278` |
| `abc323446689def0.bin` | `f1356b9695eb01b129186f5eb039701fd0d89e9ac6025b6805b28eefb3a082fa` |

产品日志打印的 AB 模型 MD5 为 `e482f0dc410f8862b0bf182e2f9a2d20`。Host 还校验传入的 `default.metallib` 必须就是当前 `DualStitcher.framework` 内实际使用的资源，避免拿另一份同指纹文件掩盖被加载 bundle 的异常。

## 数值 oracle

直接 Objective-C++ oracle 和纯 C++ Host 使用完全相同的全不透明 BGRA8 fixture。FNV-1a 64 位结果如下：

| seam | upper | lower | DJI 直接输出 / Host 输出 |
| --- | --- | --- | --- |
| 960×96 | `23dcd924c18638ad` | `4d32073ce4536452` | `8216304a224858f5` |
| 3840×384 | `0bda81ddba7cabf5` | `337faec2306cab6e` | `9473b8648ab1f1bf` 或 `7c9781f30249ee07` |

3840×384 的两个结果都在未经过 Host 的 Objective-C++ 产品直连 oracle 中复现。最小受控复测为三个独立进程、每个进程执行一次；在同一二进制、模型、输入和 `stitch_status=0x1050` 下依次得到 `9473...`、`7c97...`、`9473...`。这足以排除“第二哈希只由 Host 动态 ABI 封装引入”，但现有证据不能进一步确认 DJI 内部为何选择不同结果；只能确认日志中的后端均为 MNN、Metal、fp16、4 线程。回归工具严格接受这两个已观测产品结果，其他哈希仍失败。

成功初始化后的状态含 `0x10` 且不含 `0x20`；成功执行后的状态含 `0x40` 且不含 `0x80`。实测完成一帧为 `0x1050`（十进制 4176）。`isAllAllocated=NO` 还涵盖未参与 AB 同步路径的其他模块，不能用它否定已经成功的 MNN AB 后端。

`research_pis_flow_ai_ab_local` 还覆盖：紧密与补齐 row stride 输出一致、连续两帧计数、`resetTemporalState()` 恢复首帧输出、严格拒绝 RGBA8，以及 `enableSunGlare`/gamma 的四种组合。关闭 SG 时可传任意安全有效尺寸的 gamma，工具用带 padding 的 128×4 视图确认回读位模式完全不变。3840×384 合同测试输出：

```text
oracle_hash=PASS variant=<产品实测哈希之一>
contracts=PASS padded_stride=PASS reset=PASS gamma_combinations=PASS format=PASS
```

Host 在加载私有 runtime 前按 SharedContext 的原始 float 顺序派生
`coreH` 和 48 行 flow。它拒绝会让 `W*48` 溢出 32 位的尺寸、超过 16384 的
输入/core/flow 纹理、ratio 求和溢出（包括两个 `FLT_MAX`）、未验证的 active
crop，以及低于 `20×6` 或 160×48 flow 的几何。隔离进程探针确认 20×6 成功，
19×6 崩溃，20×5 会派生零高纹理并触发 Metal assert，所以这些不是任意设置的
“建议值”。严格 Studio dispatcher 还会逐项核对已初始化 Host 的两个 crop ratio
与 `sun_glare_low_level`，避免用配置 A 的有状态对象执行配置 B。

## SunGlare 边界

产品允许 `enableSunGlare` 与 gamma 的四种组合。它总会先把布尔值写给 `enableSG:`，随后只有 `true+非空` 才运行 `SunGlarePass`；`true+空` 与 `false+空` 都是正常的无 SG 调用，`false+非空` 不读取或修改 gamma，Host 会把其紧密副本原样返回。只有活跃的 `true+非空` 分支才有固定几何约束：外层 `PISFlowAiAB::prepareBuffers` 分配 789×394、`RGBA16Float` 的翻转纹理；SunGlare 返回后会把调用方 gamma 翻入该纹理再复制回去，因此此时必须是精确 789×394，而不是内部 `ai_cut` 使用的 789×78。活跃分支错误传入 789×312 会触发产品 `CopyTo` 尺寸断言，Host 会提前拒绝。

零初始化 gamma 的实测返回 gamma 哈希稳定为 `b10ebac098266efa`。同一合成 SG fixture 的最终 BGRA 输出曾在不同进程间出现不同哈希，而 gamma 保持一致；这属于 DJI 原始 Metal/SunGlare 路径的可观察行为，当前不能声称 SG 合成 fixture 跨进程逐字节确定。Host 原样调用产品实现，没有用近似算法掩盖该差异。

## 集成约束与限制

- 正式构建只需编译 `src/pis_flow_ai_ab.cpp`；它是纯 C++17，不要求启用 Objective-C++，也不需要静态添加 Foundation/Metal framework 链接参数。运行时通过系统 `dlopen`/`dlsym` 解析。
- 仅支持 macOS arm64，并要求进程能够访问 Metal GPU。沙箱禁止 GPU 时会明确返回 unsupported。
- 调用方必须显式提供所有绝对资源路径。未知版本或任一指纹不符都会拒绝运行，不会回退普通 AI、dInfer 或 CPU 近似实现。
- 输入必须是初始化尺寸的物理 BGRA8；允许大于紧密行宽的 row stride。输出为紧密 BGRA8。
- `enableSunGlare` 与 gamma 可独立为空/关闭；只有 `true+非空` 执行 SG 并要求 789×394。`false+非空` 用于按产品语义携带并原样回读 gamma。
- `PISFlowAiAB` 含 EMA 时序状态。一个视频流按帧顺序复用一个 Host；seek、换片段或重启流时调用 `resetTemporalState()`。本 Host 类型内部阻止重复初始化；不同类型 Host 的 DJI/MNN 全局状态并存尚无产品 oracle，调用方仍应一次只保留一个相关 Host。
- 目前证据覆盖确定性合成 seam 与 Host 契约，没有真实 DJI 媒体的整条解码、投影、拼接、编码端到端 golden。运行依赖 DJI 私有二进制 ABI 与资源，部署时还需自行确认授权和分发条件。
