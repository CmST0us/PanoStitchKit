# DJI Studio 1.1.45 HighPrecision 拼接研究记录

本文记录 DJI Studio 1.1.45（build 26798）中 `HighPrecision` 拼接路径的静态与动态证据，供正式实现对齐时复核。配套工具是
[`tools/research_high_precision_oracle.mm`](../tools/research_high_precision_oracle.mm)。工具只动态调用已安装产品，不属于 PanoStitchKit 正式构建。

本文严格区分：

- **已静态确认**：可从目标二进制的类型编码、调用点或符号直接恢复；
- **已动态确认**：已在指定产品二进制和机器上实际执行；
- **尚未证明**：现有证据不足，不能写成产品契约。

## 1. 目标指纹与实验环境

- 应用版本：DJI Studio 1.1.45，build 26798；
- 动态测试环境：macOS 26.5.2（25F84），arm64，Apple M4；
- `DJIStudio` SHA-256：`3e1de6610043d0d225fa6ed5819ff0d223159877909471d9e70719270912cb54`；
- `DualStitcher` SHA-256：`9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17`；
- `ml_fis` SHA-256：`308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278`。

`DualStitcher` 与 `ml_fis` 都是 `arm64 + x86_64` universal binary。下文的可用 HighPrecision 行为特指 arm64 slice；x86_64 slice 的特殊情况见第 8 节。

## 2. 结论摘要

1. DJI Studio 的 HighPrecision 调用条件是最终 `stitchMethod == 3`。`Stitcher` 随后构造 `PISFlowHp`，并按 **模型根目录、配置根目录、可写日志根目录** 的顺序传入三个 `NSString`。
2. 当前 arm64 HighPrecision 后端是随应用发布的 `ml_fis.framework`。它消费 `NNBackbone`、`NNFlow` 和与输出尺寸匹配的两组 Core ML 后处理模型；不能把 `DualStitcher` bundle 中旧的 `model_v1.0.1_96x960.bin` 当作此路径的模型。
3. 产品发布了并实际支持三组 seam：`3840×384`、`6000×600`、`7680×768`。
4. `PISFlowHp` 内部 CVPixelBuffer 和 Metal view 固定为 BGRA8。产品公开入口虽然会按 setup 接受 RGBA8 并通过前置格式检查，但随后会在内部 `ResizeTexture` 因 `70 != 80` 断言退出。这是 1.1.45 的负向产品行为，不应“修正”成 RGBA8 成功。
5. Host 阶段不是单一神经网络调用：先执行双向 flow/warp（StepA），可选执行 AI 亮度补偿，再执行带 mask 的 blend（StepB）。每一步都包含 Metal resize、CVPixelBuffer 行复制和同步等待。
6. `Stitcher.isAllAllocated` 不覆盖 `ml_fis` 初始化状态。模型尺寸不支持或资源缺失时，它仍可能返回 `YES`；继续调用会在空纹理上断言。

## 3. `StitcherSetupInfo` ABI 与 Studio 注入点

运行时类型编码为：

```text
^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}
```

结构大小是 128 字节。与 HighPrecision 直接相关的字段如下：

| 偏移 | 类型 | 已确认含义 |
| --- | --- | --- |
| `+0x00` | `id<MTLDevice>` | Metal device |
| `+0x08` | `id<MTLCommandQueue>` | Metal command queue |
| `+0x10` | `uint64_t` | Metal pixel format |
| `+0x18` | `int64_t` | stitch method |
| `+0x30` | `NSString *` | HighPrecision 模型根目录 |
| `+0x38` | `NSString *` | HighPrecision 配置根目录 |
| `+0x40` | `NSString *` | HighPrecision 可写日志根目录 |
| `+0x48` | `int32_t` | seam 高 |
| `+0x4c` | `int32_t` | seam 宽 |
| `+0x50` | `int32_t` | 单鱼眼边长 |
| `+0x54` | `int32_t` | 双鱼眼宽 |
| `+0x70` | `NSString *` | product 字符串 |
| `+0x7c` | `int32_t` | backend type |

`-[DualStitcher initWithPanoContext:]` 的赋值关系是：

- setup `+0x30` ← `PanoContext +0x420`（`ml_stitcher_model_path`）；
- setup `+0x38` ← `PanoContext +0x428`（`ml_stitcher_cfg_path`）；
- setup `+0x40` ← `PanoContext +0x418`（`ml_stitcher_log_path`）。

三者在调用点均用 `+[NSString stringWithUTF8String:]` 从 C 字符串转换。`-[Stitcher initWithStitcherInfoSep:]` 在 method 为 3 时调用 `PISFlowHp(context, setup+0x30, setup+0x38, setup+0x40)`。`PISFlowHp` 构造函数又将它们保存为：

- 模型路径：对象 `+0x90`；
- 配置路径：对象 `+0x88`；
- 日志路径：对象 `+0x98`。

随后以 24 字节 `ML_StitcherConfigParam` 传给 `ml_fis`。这解释了为什么 setup 的实参顺序是 model/config/log，而 `PISFlowHp` 内部配置结构的成员排列是 config/model/log。

### 3.1 调用条件、尺寸和像素格式

Studio 的 method 选择逻辑已静态确认：

- `PanoContext +0x458 == 3`，或 `PanoContext +0x414` 为真：method 设为 3；
- `PanoContext +0x458 == 5`：method 设为 2；
- HighPrecision 分支条件是 method 大于 2，因此当前命中的产品值是 3。

HighPrecision 分支中：

```text
seamWidth         = 2 × sourceSize
seamHeight        = 2 × round-away((float(sourceSize × seamRatio)) / 2)
singleFisheyeSize = sourceSize
doubleFisheyeSize = 2 × sourceSize
```

这里的尺寸 helper 按“乘 0.5、`frinta`、结果自加、`fcvtzs`”执行，表示
舍入到最近偶数尺寸，恰落在半偶数点时远离零，并非 IEEE ties-to-even。
`seamRatio` 位于 `PanoContext +0x430`，默认值是 `0.2f`。因此发布资源对应：

| sourceSize | seamWidth | seamHeight |
| ---: | ---: | ---: |
| 1920 | 3840 | 384 |
| 3000 | 6000 | 600 |
| 3840 | 7680 | 768 |

setup 默认像素格式是 `0x50`，即 `MTLPixelFormatBGRA8Unorm`。三组尺寸也都已由实际初始化与拼接成功验证，不只是从文件名推断。

## 4. 三条资源路径与精确资源依赖

在默认安装位置，arm64 产品实际使用：

```text
/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/Resources/model
/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/Resources/cfg
<Studio 调用方提供的可写日志根目录>
```

第三项不是签名 framework 内的只读资源。静态证据能确认 Studio 的 Finder 路径类别叶目录名为 `ml_stitcher_log`，但尚未恢复不同安装/沙盒状态下的完整绝对基址，因此本文不把某个绝对日志路径写成固定契约。oracle 默认使用 `${TMPDIR}/dji-high-precision-oracle-log`，产品可正常运行。

### 4.1 配置根目录

发布文件及 SHA-256：

| 文件 | SHA-256 | 动态减法探测 |
| --- | --- | --- |
| `fis_cfg.json.eng.enc` | `d4fd3284fad3210c1162836cf0964ef2f050ef02331baf249b436366921c93f5` | 缺失时初始化错误 2 |
| `vpf_cfg.json.eng.enc` | `74e95ba63c9b535e1563e2d34564b70e29bc433cd35545ac2d7398e73527de02` | 缺失时初始化错误 2 |
| `vpf_storage.json` | `f2a71b8d422a3a7f4a44421c56fa28019ae14da00d4351aaee32021b0bd91a26` | 缺失仍可初始化，但记录 storage 文件异常 |

静态调用链显示，`VpfInit` 把传入值当作目录根，分别设置 VPF 配置路径与日志根，并在配置根后追加 `/vpf_cfg.json`；加密加载器再解析 `.eng.enc`。`CfgInit` 追加 `/fis_cfg.json`，读取 `nn_height`、`nn_width`、`slice_ratio`、`momentum` 等参数。因此第二个 `NSString` 必须是目录，不能直接传某个 JSON 文件。

### 4.2 模型根目录

顶层模型目录包括：

```text
NNBackbone.mlmodelc
NNFlow.mlmodelc
PostProcesser+OnlyBlending_384x3840.mlmodelc
PostProcesser+WithoutBlending_384x3840.mlmodelc
PostProcesser+OnlyBlending_600x6000.mlmodelc
PostProcesser+WithoutBlending_600x6000.mlmodelc
PostProcesser+OnlyBlending_768x7680.mlmodelc
PostProcesser+WithoutBlending_768x7680.mlmodelc
```

模型包内部文件同样使用 `.eng.enc`。逐项移除资源的动态探测结果如下：

- `3840×384` 初始化必须同时存在 `NNBackbone`、`NNFlow`、匹配尺寸的 `OnlyBlending` 和 `WithoutBlending`；任意缺一项均报 `ML_ImageStitcherInit error: 2`；
- 只保留上述四项的最小模型根可以成功初始化并上报 `3840×384`；
- `6000×600` 和 `7680×768` 只需公共的 `NNBackbone`、`NNFlow` 加各自匹配的两组后处理器，也可成功初始化并上报正确尺寸。

因此这些目录是被产品实际消费的依赖，而不是仅凭资源名称作出的归因。

### 4.3 旧二进制模型不是当前 arm64 HighPrecision 资源

另有文件：

```text
DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/
  case_00/model_v1.0.1_96x960.bin
```

其 SHA-256 是 `cc7c3df305ac99cb68795b9e4fc8e7a191a68929b91a4a05a5be5f3d7c94e297`。但以下证据否定了“当前 arm64 HighPrecision 直接使用该 MNN 风格文件”的说法：

- 当前 `PISFlowHp` 把 model 参数作为目录交给 `ml_fis`；
- arm64 初始化读取上述 Core ML 目录；
- 以文件名暗示的 `960×96` 运行时，`ML_ImageStitcherInit` 返回错误 2；
- 主程序中另有 `getAIStitchModelPath` 返回 `ai_stitcher_model`，属于其他/较旧的路径，不能与 `PISFlowHp` 混同。

所以，如果正式实现只接了旧 `.bin` 而没有 `ml_fis` 的两阶段路径，HighPrecision AI 拼接就是缺失的；反过来，也不能把旧 `.bin` 接入当前 arm64 HighPrecision 后声称已经 1:1 对齐。

## 5. Host 阶段的精确调用序列

`-[Stitcher highPrecisionStitchSeams:seam1:isCompensate:useLSC:]` 的顺序为：

1. 断言两张输入纹理非空；
2. 断言宽、高都等于 setup seam 尺寸；
3. 断言两张输入的 pixel format 都等于 context format；
4. 断言 `_pis_flow_hp` 已创建；
5. 调用 `PISFlowHp::calcBidirection(input0, input1, warp0, warp1)`；
6. 若 `isCompensate == YES`，对两张 warped seam 调用 `ai_compensateWarpedSeams:seam1:useLSC:`；
7. 调用 `PISFlowHp::applyBlend(warp0, warp1, output)`；
8. 同步提交并等待 Metal command buffer；
9. 根据 `PISFlowHp` 状态更新错误位，返回共享输出纹理。

三参数重载把 `useLSC` 固定传为 `NO`。

### 5.1 固定 BGRA 中间缓冲

`PISFlowHp::prepareBuffers` 创建五个 CVPixelBuffer/Metal texture 对：

- 两个原始输入尺寸 buffer；
- 两个 warp 尺寸 buffer；
- 一个最终 stitched 尺寸 buffer。

CVPixelBuffer 类型固定为 `kCVPixelFormatType_32BGRA`（四字符码 `BGRA`），Metal view 固定为 `MTLPixelFormatBGRA8Unorm`（80）。`ResizeTexture` 使用 render pass 和全屏三角形，并断言源、目标 pixel format 完全相等。

### 5.2 StepA：双向 flow 与 warp

`calcBidirection` 的 Host 顺序已恢复为：

1. 检查两张输入尺寸相等且匹配 seam；
2. 用 `ResizeTexture` 把公开输入复制到内部 BGRA CVMetal 输入纹理；
3. `CommitWait`；
4. 逐行把两个 CVPixelBuffer 复制为紧密排列的 `width × height × 4` 字节向量；
5. 调用 `ML_ImageStitcherProcessStepA(handle, src0, src1, flag, warp0, warp1)`；
6. 成功后逐行把两个输出向量写回 warped CVPixelBuffer；
7. 用 `ResizeTexture` 把内部 warped Metal view 复制到调用者可见的 warp 纹理。

StepA 失败时释放并清空 handle，`PISFlowHp` 状态设为 3。

### 5.3 可选 AI 补偿

补偿发生在 StepA 已生成两张 warped seam 之后、StepB blend 之前。四参数入口把 `useLSC` 原样交给 `ai_compensateWarpedSeams`。在本文的确定性全不透明合成输入上，启用补偿得到的输出与未启用时逐字节相同；这只证明该特定样本，不代表补偿逻辑普遍为 no-op。

### 5.4 StepB：mask blend

`applyBlend` 的 Host 顺序为：

1. 用 `ResizeTexture` 把调用者可见的两张 warped 纹理复制回内部 warped CVMetal view；
2. `CommitWait`；
3. 逐行复制成两个紧密字节向量；
4. 调用 `ML_ImageStitcherProcessStepB(handle, warp0, warp1, flag, stitched)`；
5. 逐行把 stitched 向量写回输出 CVPixelBuffer；
6. 用 `ResizeTexture` 复制到公开输出纹理。

内部 flag 初始为 1，首次成功 StepB 后清零；帧计数随后递增。StepB 失败时状态设为 4，并释放、清空 handle。

`PISFlowHp` 状态值已经恢复为：初始化错误 1、GetInfo 错误 2、StepA 错误 3、StepB 错误 4、成功 0。

## 6. `ml_fis` 内部可观察算法规格

以下描述来自 arm64 `ml_fis` 的符号和调用流；它足够约束 Host 编排，但不等价于恢复加密模型权重。

### 6.1 `ML_ImageStitcherProcessStepA`

1. 验证四个图像指针；
2. 按产品 image 宽、高、类型把两个源指针包装为 `cv::Mat`，必要时转换类型；
3. 启动两个 worker，把两张全分辨率输入转换为 tensor；
4. 主线程对两图分别执行 `cv::pyrDown` 到一半，再 `cv::resize` 到 NN 配置尺寸，并执行普通及带通道/归一化参数的 `ConvertMatToTensor`；
5. 运行 `NNBackbone`，要求恰好四个输出 tensor；
6. 运行 `NNFlow`，要求恰好两个输出 tensor：`flow_00`、`flow_01`；
7. 等待全分辨率转换 worker；
8. 运行 warp 后处理器，要求四个输出：`warped_image_00`、`warped_image_01`、`warped_mask_00`、`warped_mask_01`；
9. mask 保存在实例内部，两个 warped image 转回输出字节缓冲。

### 6.2 `ML_ImageStitcherProcessStepB`

1. 验证三个图像指针；
2. 把两张 warped image 包装为 `cv::Mat` 并转换为 tensor；
3. 用 StepA 保存的 mask 运行 blending 后处理器；
4. 要求唯一输出 tensor 名为 `stitched`；
5. 把它转换回 BGRA 字节缓冲。

现有证据没有解密或恢复神经网络参数，也没有证明每个 tensor 的精确数值归一化常量。可移植替代实现若不使用产品模型，只能追求接口与阶段对齐，不能据此宣称逐像素 1:1。

## 7. 动态 oracle 与基准输出

### 7.1 编译和运行

```bash
xcrun clang++ -std=c++17 -fobjc-arc \
  tools/research_high_precision_oracle.mm \
  -framework Foundation -framework Metal \
  -o /private/tmp/research_high_precision_oracle

DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  /private/tmp/research_high_precision_oracle
```

oracle 构造两张确定性的高频、平移且带颜色偏置的 seam，调用真实 `highPrecisionStitchSeams:seam1:isCompensate:useLSC:`，再通过 Metal blit 读回输出。它报告 FNV-1a 64、各物理字节通道的 min/max/sum、非不透明像素数和固定采样点。

产品运行时上报：

```text
PRODUCT_MACOS_OQ101_FIS 00.01.01.01
Build Time 2025-08-26 18:28:19
VPF 01.01.00
```

### 7.2 3840×384 BGRA8 基准

同一输入在两个全新进程中输出完全一致：

```text
output=3840x384 pixelFormat=80 storageMode=1 fnv1a64=0x465559de6ef7ab1f
channel[0]: min=0 max=255 sum=187085283
channel[1]: min=0 max=255 sum=187101491
channel[2]: min=0 max=255 sum=187080744
channel[3]: min=255 max=255 sum=376012800
alpha_non_opaque=0
pixel(0,0)=[0,0,0,255]
pixel(960,192)=[63,108,64,255]
pixel(1920,192)=[33,134,142,255]
pixel(2880,192)=[188,239,191,255]
pixel(3839,383)=[46,44,90,255]
```

加 `--compensate` 后，在这一个样本上得到相同 hash 和统计。

### 7.3 其他发布尺寸

```text
6000x600: fnv1a64=0x0b23eb225da1bade
通道和=[456765555,456820936,456783586,918000000]

7680x768: fnv1a64=0x93007f89f8acfb52
通道和=[748364648,748353665,748325916,1504051200]
```

运行命令分别追加 `--width 6000 --height 600` 和 `--width 7680 --height 768`。

## 8. 必须保留的负向产品行为

### 8.1 RGBA8 会断言

```bash
DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
  /private/tmp/research_high_precision_oracle --rgba
```

产品先成功初始化，`Stitcher.isAllAllocated=YES`，随后输出：

```text
[ResizeTexture] Format mismatch: src=70, dst=80
Assertion failed: (srcTexture.pixelFormat == dstTexture.pixelFormat),
function ResizeTexture, file imgproc.h, line 280.
```

进程以 SIGABRT（exit 134）结束。70 是 `RGBA8Unorm`，80 是内部固定的 `BGRA8Unorm`。

### 8.2 不支持的 960×96 暴露 `isAllAllocated` 假阳性

`--width 960 --height 96` 会先记录 `ML_ImageStitcherInit error: 2`，但 `Stitcher.isAllAllocated` 仍返回 `YES`。若继续调用，内部目标纹理 format 为 0，`ResizeTexture` 记录 `src=80, dst=0` 后断言退出 134。

`--init-only` 用于资源减法探测，但其成功退出只表示 Objective-C 外层对象已创建；工具会明确提示 `isAllAllocated` 不覆盖 `ml_fis` 初始化状态。

### 8.3 x86_64 slice 不是可用的 HighPrecision 后端

x86_64 `ml_fis` 中 `ML_ImageStitcherInit`、GetInfo、StepA、StepB 导出函数是直接返回 0 且不写 handle/info 的 stub。Rosetta 下 oracle 随后看到 `image=0×0`、`warp=0×0`，在准备缓冲时崩溃（exit 139）。因此：

- 不能把 universal binary 的存在解释为 x86_64 HighPrecision 可用；
- 不能把该 slice 描述成已验证的 MNN 推理分支；
- 当前可复现的产品行为基准应固定为 arm64。

## 9. 对正式实现的可移植对齐规格

若目标是接口、资源和 Host 编排与 1.1.45 对齐，至少应满足：

1. 仅在 HighPrecision method 3 下创建专用后端；
2. setup 保留 model/config/log 三个目录参数及准确顺序；
3. 支持发布的三组尺寸映射，拒绝或明确处理未发布尺寸；
4. 产品兼容模式固定 BGRA8，并复刻输入尺寸/格式断言顺序；
5. StepA 前后保留 Metal resize、同步等待、CVPixelBuffer 行拷贝与紧密 BGRA byte buffer 语义；
6. StepA 输出两张 warped image，并把两张 mask 留给 StepB；
7. 可选补偿严格放在 StepA 与 StepB 之间；
8. StepB 输出单张 stitched image，首帧 flag 在成功后清零；
9. 初始化、GetInfo、StepA、StepB 分别保留 1/2/3/4 状态；
10. 若声称逐像素 1:1，必须使用指纹一致的 `ml_fis` 与加密模型，并用本文 oracle hash 回归；仅仿写 OpenCV/Metal Host 阶段不足以证明这一点。

## 10. 尚未证明的部分

- Studio 日志目录在所有运行形态下的完整绝对路径；已知的稳定契约只是“调用方提供的可写根目录”；
- 加密 Core ML 模型的权重、所有 tensor shape 和全部归一化常量；
- `isCompensate/useLSC` 在真实相机素材上的完整数值行为；
- 其他 DJI Studio 版本是否保持相同 ABI、资源密文和输出 hash。

因此，本记录只用于 DJI Studio 1.1.45、上述二进制指纹和 arm64 环境。版本或资源指纹变化后必须重新运行 oracle，不能沿用结论。
