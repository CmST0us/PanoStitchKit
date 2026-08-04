# DJI Studio 1.1.45 HighPrecision 补偿与 LSC 调用链

本文只记录能够从 DJI Studio 1.1.45（build 26798）arm64 二进制或产品
oracle 直接验证的行为。正式封装位于
`high_precision_compensation.hpp/.cpp`；它调用产品 runtime，不用 CPU 曝光增益
近似 `Compensator` / `EdgeCompensator`。

## 1. selector 的准确控制流

`-[Stitcher highPrecisionStitchSeams:seam1:isCompensate:useLSC:]` 的反汇编地址
是 `0x4f050`。输入尺寸和物理格式检查完成后，产品按以下顺序执行：

1. `PISFlowHp::calcBidirection(src0, src1, warp0, warp1)`；
2. 仅当 `isCompensate != 0` 时，调用
   `ai_compensateWarpedSeams(warp0, warp1, useLSC)`；
3. `PISFlowHp::applyBlend(warp0, warp1, stitched)`；
4. `StitcherSharedContext::CommitWait()`；
5. 读取 `PISFlowHp + 0x148` 的状态，并把成功/失败写入 Stitcher 状态位。

因此有三个必须保留的结论：

- 补偿严格位于 StepA 与 StepB 之间，输入是 StepA 已 warp 的两张 seam；
- `useLSC` 不进入 `ml_fis`，也不进入 StepA 或 StepB；
- `isCompensate=false` 时完全不调用补偿 selector，此时 `useLSC` 不被读取。

三参数重载
`highPrecisionStitchSeams:seam1:isCompensate:` 只负责把 `useLSC` 固定为
`NO` 后转调上述四参数入口。

更重要的是，DJIStudio 主程序中 `DualStitcher` 对应用层只暴露
`highPrecisionStitchSeamUp:down:isCompensate:`（arm64 IMP `0x101f00ea8`）。该
包装器取得 framework Stitcher 后，调用的正是上述三参数入口；它没有读取或
传递 `DualStitcher.useLsc`。所以：底层四参数 selector 的确实现了
HighPrecision LSC，但 **DJI Studio 1.1.45 当前应用分发不会启用它**。

## 2. AI 补偿内部编排

`-[Stitcher ai_compensateWarpedSeams:seam1:useLSC:]` 位于 `0x45e5c`。静态恢复
到的编排如下：

1. 使用 Stitcher `+0x128` 的 `Compensator` 调用
   `cropAndResizeToDsp(warp0, warp1, cropStart, cropHeight)`；
2. 构造一个提交 hook，捕获 `+0x138` 的 `EdgeCompensator`、`+0x128` 的
   `Compensator`、固定布尔值 `true` 和 selector 收到的 `useLSC`；
3. hook 执行时调用
   `EdgeCompensator::encodeStatPasses(compensatorTexture0,
   compensatorTexture1, true, useLSC)`；
4. 调用 `Compensator::calc(warp0, warp1, true)`；
5. 调用 `EdgeCompensator::finishCpuPhase()`；
6. 读取补偿 factors 结果。HighPrecision 外层不消费该返回对象，因为两个 warp
   纹理已被补偿 pass 原地处理，随后直接交给 StepB。

`cropStart` 是 `(context.seam.h - Stitcher+0x2dc) / 2`，`cropHeight` 是
`Stitcher+0x2dc`。这里记录的是已确认的字段关系；在没有更多产品输入样本前，
不把 `+0x2dc` 猜成未验证的业务名称。

普通 `compensateWarpedSeams` 会读取 `lowLevelColorAdjust`，并据此改变
`Compensator::calc` 和是否调用额外 edge 合成。HighPrecision 使用的是上述
`ai_compensateWarpedSeams`：它固定把 `true` 传给主补偿器，不读取
`lowLevelColorAdjust`。两条路径不能互换。

## 3. 初始化与状态位

method 3 的 `initWithStitcherInfoSep:` 会创建 `PISFlowHp`，同时按非零 method
分支创建 HighPrecision 使用的 `Compensator` 和 `EdgeCompensator`。完整 Host
必须保留 128 字节 `StitcherSetupInfo`，特别是：

- `+0x30/+0x38/+0x40`：模型、配置、日志根目录；
- `+0x48/+0x4c`：seam 高、宽；
- `+0x50/+0x54`：单鱼眼边长、双鱼眼宽；
- `+0x58/+0x5c`：产品调用方写入的高、宽辅助字段；
- `+0x70`：真实 product 字符串。

`isAllAllocated` 不能判断 `ml_fis` 是否初始化成功。构造器和运行入口实际写入
的 HighPrecision 位是：

| 位 | 含义 |
| ---: | --- |
| `0x100` | `PISFlowHp` 初始化成功 |
| `0x200` | `PISFlowHp` 初始化失败 |
| `0x400` | 本次 HighPrecision StepA/StepB 成功 |
| `0x800` | 本次 HighPrecision StepA/StepB 失败 |

正式 Host 用这些位拒绝空模型状态，未使用 `isAllAllocated` 的假阳性结果。

## 4. 数值证据与诚实边界

已有产品 oracle 的确定性高频样本在 `isCompensate=false` 与
`isCompensate=true,useLSC=false` 下都得到
`0x465559de6ef7ab1f`。这个样本只能证明补偿器在该输入上没有改变最终字节，
不能证明补偿恒为 no-op，也不能据此推断 `useLSC=true` 的通用数值行为。

本轮环境能完成全部资源 SHA-256 校验和严格编译，但沙箱返回空 Metal device，
无法新增真实 GPU 数值样本。为此保留了
`tools/research_high_precision_compensation_host.cpp`：在允许 Metal/Core ML 的
进程中分别以全新进程运行默认、`--compensate`、`--compensate --use-lsc`，并可
追加 `--biased` 使用明显亮度/颜色偏置输入。

当前能够声明与 build 26798 对齐的是：版本锁定资源、Objective-C ABI、产品
selector、StepA→补偿→StepB 顺序、开关传递、BGRA8/尺寸契约和状态位。这是
控制流与接口契约的对齐，不等同于所有输入的像素 1:1。没有真实相机素材及允许
GPU 的四组合回归前，不应声称已证明所有素材上的补偿数值效果。

## 5. dispatcher 集成建议

HighPrecision 分发可增加一个可选
`DjiHighPrecisionCompensationHost*`：

- `compensate=true` 时必须选择完整 Host；
- 为避免同一视频切换后端导致 `ml_fis` 首帧/时序状态分裂，也可以在完整 Host
  已提供时让 `compensate=false` 走同一个 Host；
- 严格 dispatcher 必须确认 Host 初始化时写入 setup 的产品字符串与本次
  `product_version` 完全一致，不能让另一种 `DEVICE_TYPE` 的 Host 接管；
- 复现 DJIStudio 应用分发时，无论上层 `use_lsc` 值为何，都应向完整 Host 传
  `false`；应用包装器本身固定走三参数入口。Host 的 `use_lsc=true` 仅用于
  底层四参数 selector 的明确研究/直接调用场景，不能描述成 Studio 默认行为；
- 外部 `exposure_gains` 不是产品 HighPrecision selector 参数，仍应拒绝，不能
  把它当作 `isCompensate` 的替代输入；
- 旧 `DjiHighPrecisionHost` 与完整 Host 都会触及 `ml_fis` 进程级状态；同一份
  PanoStitchKit 链接镜像内由共享租约阻止同时初始化，多 dylib 各自静态链接时
  仍需应用层跨镜像串行化。
