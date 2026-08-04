# DJI Studio 1.1.45 Raw AI 四 seam 拼接审计

本文只锁定 DJI Studio 1.1.45（build 26798，Apple arm64）中
`stitchType=5` 的 RawStitcher。结论边界是“四张 seam 已经提取完成”之后；
双鱼眼原图到 seam 的投影、裁剪、姿态变换和相机增稳不在这个 selector 内，
当前仓库也没有可冒充该上游流程的实现。

## 结论

- app 的调用不是两张图，而是固定四张，顺序为
  `sRGB up`、`sRGB down`、`RAW up`、`RAW down`。
- 前两张必须是 `BGRA8Unorm`，后两张必须是 `RGBA16Uint`；两对 seam
  使用两组独立几何，不能假设尺寸相同。
- 返回值固定为 `raw_width × raw_height` 的 `RGBA16Uint`，不是 sRGB seam
  的尺寸。`960×192 + 7680×768` 的隔离 oracle 返回 `7680×768/113`。
- 正式逐帧默认值是 `ev_diff=0.0F`、`w_div=20`、`h_div=2`。
- `compensate=false` 走 `RawNovelLinearBlendShrink`；`true` 走 RAW 增益补偿
  后的 `MultiBandBlendSeamLowHighFrequOpt`。1.1.45 的补偿 helper 明确只接受
  RAW 宽度 `7680` 或 `15360`。
- `useLSC` 作为第二个栈上 BOOL 被 app 传入，但 Raw selector 不读取它。
  同实例 `false → true → false` 的输出散列完全相同，因此 Host 的
  `used_lsc` 恒为 `false`。
- Raw 活跃路径每帧调用 `calcBidirection`，没有调用二进制中虽存在的
  `prepareMotion`/`EMAFilter`。重复帧和补偿开关往返都回到相同散列；这个
  selector 没有跨帧时域增稳状态，不能把它描述成 DJI 的完整增稳实现。
- 原包存在确定的资源封装缺陷：app 传入随包
  `ai_stitcher_model/abc023446689def0.bin`，但 Raw 路径按固定 XOR 密钥
  `"101"` 解包；原包模型是新版加密封装，产品在构造阶段打印
  `Invalid model, please check path or model struct` 后直接终止进程。
  因此 stock 1.1.45 正式 type-5 控制流本身不能作为可执行的 1:1 参照。
  程序状态可以写入 5，但加密 QML 是否向普通用户展示该值尚无证据，不能把
  “控制流可达”进一步写成“UI 一定可选”。
- 正式 SDK 不接收、不生成、不白名单任何研究派生模型。Host 会先校验原包
  framework、依赖、metallib 归属及模型精确指纹，再明确返回 `unsupported`，
  避免产品构造器终止宿主进程。

## Objective-C ABI 与 setup

产品构造器为：

```text
-[Stitcher initWithRawStitcherInfo:]
@24@0:8^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}16
```

四 seam selector 为：

```text
-[Stitcher rawStitchSeams:seam1:seam2:seam3:
             ev_diff:w_div:h_div:isCompensate:useLSC:]
@68@0:8@16@24@32@40f48i52i56B60B64
```

app wrapper 名为
`rawStitchSeamUp:seam1:seam2:seam3:ev_diff:w_div:h_div:isCompensate:useLSC:`，
参数类型与 framework selector 相同，并逐项原样转发。调用点的四张纹理为：

| selector 参数 | app 纹理 | Metal 格式 |
| --- | --- | --- |
| `seam0` | `srgbUpSeamTexture` | `BGRA8Unorm`（80） |
| `seam1` | `srgbDownSeamTexture` | `BGRA8Unorm`（80） |
| `seam2` | `upSeamTexture` | `RGBA16Uint`（113） |
| `seam3` | `downSeamTexture` | `RGBA16Uint`（113） |

`_StitcherSetupInfo` 是 128 字节；Raw 路径使用的关键偏移如下：

| 偏移 | 字段 | 1.1.45 Raw 值 |
| --- | --- | --- |
| `0x00` | Metal device | 调用方 device |
| `0x08` | command queue | 调用方 queue |
| `0x10` | pixel format | `BGRA8Unorm`（80） |
| `0x18` | stitch method | `2` |
| `0x30` | resource directory | `ai_stitcher_model` 目录 |
| `0x48/0x4c` | sRGB seam 高/宽 | 第一对几何 |
| `0x58/0x5c` | RAW seam 高/宽 | 第二对几何 |
| `0x60/0x64` | crop top/bottom | `1.645F` / `1.645F` |
| `0x70` | product | `10.1.0` 或 `10.2.0` |
| `0x78` | use LSC 初始值 | `PanoContext+0x488` |
| `0x79` | SunGlare low level | `PanoContext+0x49d` |
| `0x7a` | use dInfer | `false` |
| `0x7b` | color-adjust low level | `PanoContext+0x49e` |
| `0x7c` | stitcher backend type | `MltConfig::StitcherBackendType()` |

本次已审计默认环境中，上述四个上下文字段最终也都是 0；这是当前配置的
精确结果，不是所有调用上下文恒为零的 ABI 规则。`53.0.0` 会进入产品明确的
`Only Support 101 Raw Ai` 失败分支；未知产品虽会落入 type 2，也没有正式支持
证据，Host 一律拒绝。

PanoContext 初始化处的 64 位字面量是低 32 位 `20`、高 32 位 `2`，相邻
`ev_diff` 字段清零；这锁定了默认 `20/2/0.0F`，不是从样例推测出来的值。

## 几何、输出与安全边界

app 分配两对 seam 时使用独立尺度：

- sRGB 对：宽度为对应 sRGB 基准宽的两倍，高度按 overlap 计算并取偶数；
- RAW 对：宽度为 RAW 基准宽的两倍，高度按 RAW overlap 计算并取偶数；
- 产品 Raw 构造器使用 setup 的 `0x58/0x5c` 分配内部
  `RGBA16Unorm` 和对外 `RGBA16Uint`，所以输出跟随 RAW 几何。

`calcLineMatch` 固定从 sRGB seam 中央截取 110 行，并把相同 y 区间应用到
RAW 输入。Host 因而预检：

- sRGB 高度至少 110；
- RAW 宽度不小于 sRGB 宽度；
- RAW 高度覆盖 `floor((srgb_height - 110) / 2) + 110`；
- 四张输入尺寸分别与 setup 的两组几何完全一致；
- BGRA8 与 RGBA16Uint 的行跨度可以有 padding，但必须容纳紧密行宽；
- 所有行地址、纹理尺寸和输出分配先做整数溢出检查；
- 路径必须是绝对路径。

产品 selector 自身只 assert 前两张 sRGB 纹理的格式和几何，后两张 RAW
纹理由 `PISFlowAiRaw` 继续消费。Host 对 RAW 格式与几何的主动预检是为了把
潜在 GPU 越界变成普通错误，并没有改变合法调用的 ABI。

## 状态位契约

不能用 `isAllAllocated == NO` 否定 Raw 初始化。隔离成功 oracle 的真实状态为：

| 阶段 | `getStitchStatus` | 含义 |
| --- | --- | --- |
| 构造后 | `0x1010` | `0x10` Raw MNN 初始化成功；`0x1000` 是无关聚合位 |
| 一帧后 | `0x1050` | 新增 `0x40` Raw MNN 执行成功 |

成功时 `isAllAllocated` 仍为 `NO`。正式判定应是初始化要求 `0x10` 且没有
`0x20`，执行要求 `0x40` 且没有 `0x80`；`0x1000` 非致命。

## 原包失败与隔离研究证据

原包模型：

```text
/Applications/DJI Studio.app/Contents/Frameworks/
  DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/
  case_00/ai_stitcher_model/abc023446689def0.bin
SHA-256 19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe
产品打印 MD5 79fb1928625574e2d1bbc216691f3465
文件头 magic `MNNGCMEN`
```

正式 type-5 初始化调用的是 `getAIStitchModelPath`，路径语义就是上面的
`case_00/ai_stitcher_model`；Host 也接受同一文件的 canonical 精确副本。
二进制虽另有 `getRawAiModelPath`/`raw_model`
字符串，但该控制流没有调用它；因此失败原因不是“漏装 raw_model”，补一个
同名目录或复制原包 `.bin` 也不会改变 Raw loader 与 `MNNGCMEN` 的协议冲突。
正式 setup 还固定
`use_dinfer=false`，不能用 dInfer 成功与否替换这条 1:1 路径。

复现命令（为便于阅读换行）：

```sh
/private/tmp/research_raw_stitcher_oracle \
  960 192 7680 768 10.1.0 0 0 0 \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/case_00/ai_stitcher_model' \
  repeat
```

构造器打印模型 MD5 后立即输出：

```text
Invalid model, please check path or model struct
```

它没有返回 `init_status`，所以这不是“状态位失败但仍能退化运行”，而是宿主
进程边界上的致命资源不兼容。

为了研究 selector 在模型明文相同条件下的 ABI 和数值行为，隔离实验曾在
`/private/tmp/dji-raw-model` 使用一次性重封装模型。其 SHA-256 是
`cada472cbeb7209a85e046c230e8ea14c845216de259e028289c9de3662c16f5`，
产品打印 MD5 `bbc89a0b14348979393ab9e936bfa9b7`。该文件不是 DJI 随包资源，
不在仓库中，也不是 SDK 依赖或可发布物；以下散列只证明 selector 行为，不能
证明 stock app 的 Raw 路径可用。

| oracle | 同实例调用序列 | FNV-1a 64 输出 |
| --- | --- | --- |
| 重复帧 | no-comp → no-comp | `c2597a77cc4b7f28` → 同值 |
| LSC 开关 | false → true → false | 三次均为 `c2597a77cc4b7f28` |
| 补偿开关 | false → true → false | `c2597a77cc4b7f28` → `a19a2080ccd9bbcd` → 原值 |

三组调用均为 `sRGB=960×192`、`RAW=7680×768`，每次输出
`7680×768`、格式 `113`、状态 `0x1050`，构造状态 `0x1010`，且
`isAllAllocated=NO`。

负向 oracle 把第一张纹理改为 `RGBA8Unorm`：

```sh
/private/tmp/research_raw_stitcher_oracle \
  960 192 7680 768 10.1.0 0 0 0 \
  /private/tmp/dji-raw-model bad-srgb-format
```

产品在 `SeamStitcher.mm:2822` 命中
`src_seam_00.pixelFormat == _context->mtl_pixel_format` assertion，锁定前两张
确实必须是物理 BGRA8。由于这是隔离研究的预期崩溃用例，正式 Host 必须在
进入 selector 前返回 `invalid_format`。

## 工具与编译检查

研究 oracle 位于 `tools/research_raw_stitcher_oracle.mm`，支持：

- `single`：单次调用；
- `repeat`：同实例、同帧重复调用；
- `toggle-lsc`：同实例 `false → true → false`；
- `toggle-comp`：同实例 `false → true → false`；
- `bad-srgb-format`：预期触发产品格式 assertion 的负向用例。

`src/raw_stitcher.cpp` 和 oracle 都以以下严格告警配置通过编译：

```sh
clang++ -std=c++17 -Wall -Wextra -Wpedantic -Werror \
  -Iinclude -c src/raw_stitcher.cpp -o /private/tmp/raw_stitcher.o

clang++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -fobjc-arc \
  -framework Foundation -framework Metal \
  tools/research_raw_stitcher_oracle.mm \
  -o /private/tmp/research_raw_stitcher_oracle
```

正式 Host 还锁定 DualStitcher、openmcv2、ml_fis、MNN、dInfer、
`default.metallib` 与原包模型的 SHA-256，并通过 canonical path 确认 metallib
和模型目录实际属于调用方提供的同一个 DualStitcher framework。
