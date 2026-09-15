# 预取跨帧准备结果复用修复（2026-09-15）

实现：85e45d1，基于 f7158d7。修复 [ABBA 测量](ordinary-prefetch-ab-2026-09-15.md)
发现的隔离生产端缓存无法被消费端复用问题。默认预取仍关闭。

## 实现与生命周期

- Contracts 增加不含平台类型的 `ComputePreparation`：provider 可以交出本帧准备结果，
  并在消费端通过 `submitPrepared` 单次接收。没有准备状态的后端沿用默认实现与原 submit。
- Runtime 在隔离前缀边界按 provider 收集一次准备包，放在 `PreparedExecution` 中随帧移动；
  同一 provider 的后续 compute 阶段接收该包。帧身份不匹配、取消、准备失败或消费失败时，
  未消费的包随 continuation 释放。失败前缀留下的状态也会被收集后释放。
- Metal 准备包携带原输入租约、views、inspection、所属 Metal 图像后端和槽位保留令牌。
  compose 检查 kernel 和源租约/描述匹配，使用准备所属后端，以保留真实 Metal buffer 身份。
  不新增大图 CPU 拷贝，不通过另一个 no-copy buffer 别名代替原资源。
- 生产端最多保留两个后端槽位，第二槽按需创建；槽位保留到消费 GPU batch 完成。
  正常的单帧预取上限下，两槽分别服务当前帧和下一帧。两槽均忙时明确返回 notReady，
  不覆盖活跃资源，也不无限创建实例。
- 双槽共享的是无时序算法状态的图像处理后端；光流时序、动态接缝和补偿历史仍属于
  串行消费端。消费结束后恢复该 compute 实例的 native 引用。
- 准备 GPU 命令原本即同步完成后才返回，沿用该完成约束；下游延迟后处理 batch 继续保留
  warp owner、输入租约以及新增的槽位令牌，收尾和错误路径维持已有同步契约。

涉及 Contracts、Runtime 和 Metal 配方实现。中立接口没有 Metal 句柄、ARM intrinsic 或
供应商头；没有修改 shader、模型、浮点运算顺序、编码参数或图像质量策略。

## 验证

- macos-dev Release、modules、sdk-only 构建通过。后两种配置在 macOS 构建主机验证，
  不代表实体 Linux/RK3588 运行测试。
- 9 项相关测试通过：runtime.prefetch、Kit session、execution conformance、
  metal_compute、metal_ai_images、metal_compensation、compensation_driver、clip_transport、apple_video_bridge。
- Runtime 新用例使用不同生产/消费 registry，验证两个同时存在的帧准备包独立持有状态、
  正确接收首帧、取消剩余帧、拒绝错误帧，以及准备/消费失败后状态释放。
- 600 帧预取 smoke 和四轮 3000 帧导出通过。长测每轮全部 3000 个视频包去 SEI 后
  framemd5 与修复前 ABBA 基线一致，hvcC 一致，has_b_frames=0。没有声称容器/SEI 字节一致。
- 四轮长测稳态各 2900 帧，均 20,300 条 GPU duration，即 **每帧 7 次提交**。
  `ordinary native import` 和 `ordinary inspection batch` 均不再单独出现；修复前为每帧 9 次。
  时间线 begin/end 完整，编解码回调错误为 0，编码提交/回调平衡。
- no-vendor-headers、platform-stub-parity、no-dji-runtime、install-closure 检查通过。

## 性能

Apple M1 Max / macOS；原始 `3 8k50p Dlog-M iso max 800.OSV`，普通 NN，7680×3840、
50fps、Speed + RealTime、颜色补偿开启。PANO_TIMELINE=1，PANO_PROFILE 关闭。
Release / -O3 -DNDEBUG；计时不与构建、测试、转码或分析并行。
600 帧 smoke 稳态取第 50→550 帧；3000 帧长测取第 50→2950 帧。
总耗时包含进程启动、初始化和收尾。

| 运行 | 预取 | 素材长度 | 总耗时 | 稳态 |
| --- | --- | ---: | ---: | ---: |
| smoke | 开启 | 12s | 15.159s | 47.272fps |
| on1 | 开启 | 60s | 64.916s | 47.597fps |
| off | 关闭 | 60s | 74.013s | 41.157fps |
| on2 | 开启 | 60s | 72.009s | 42.342fps |
| off2 | 关闭 | 60s | 66.071s | 46.298fps |

原计划 on/off/on；off 在第 750–950 帧附近出现局部停顿，因此追加 off2。
保留所有运行，不剔除异常轮或只报告最佳结果。
修复前两轮预取为 40.080/39.816fps；修复后两轮为 47.597/42.342fps。
这些数据支持重复工作已消除、旧预取退化有所缓解，**不支持默认开启后稳定更快**。
不能拿异常的 off=41.157fps 当唯一对照宣称固定提升；全部长测仍未达到 60 秒内完成。

| 500 帧窗口稳态 | on1 | off | on2 | off2 |
| --- | ---: | ---: | ---: | ---: |
| 第 51–550 帧 | 50.744 | 46.392 | 42.981 | 46.989 |
| 第 1251–1750 帧 | 47.971 | 45.683 | 43.454 | 46.062 |
| 第 2451–2950 帧 | 47.705 | 45.134 | 40.957 | 46.320 |

单个窗口超过 50fps 不代表完整导出达到 1:1。
最大进程 RSS 约 375–394MiB；它不包含可据此完整归因的 GPU/统一内存占用，
不以 RSS 宣称所有设备内存峰值。资源个数上限由代码中的双槽和现有单帧发布上限保证。

## 剩余瓶颈

| 平均范围 | 修复后预取 on1/on2 | 关闭复测 off2 |
| --- | ---: | ---: |
| 生产端推理阶段 | 8.618 / 9.119ms | — |
| 消费端推理阶段 | 0.045 / 0.066ms（发布） | 4.097ms（完整阶段） |
| warp + 统计 commit/wait | 6.147 / 6.854ms | 3.167ms |
| 后处理 commit/wait | 6.312 / 6.690ms | 4.368ms |

同名推理阶段在预取下分成生产端计算和消费端发布，因此分线程统计，避免把两个事件
简单平均。预取下 frame.execute 仅包含后缀，不能与关闭时完整图范围作同工作量比较。
GPU 等待范围包含实际计算和调度等，不能全部当作可消除的同步浪费。

虽然重复提交消失，并发时推理和 GPU 阶段仍明显变慢。下一步应针对生产端 GPU 投递节奏
与消费端 GPU 工作的竞争做受控实验，而不是继续增加队列或将预取直接设为默认。
本轮没有采集硬件频率、温度、带宽或 GPU/ANE 调度轨迹，不能把波动具体归因为某项硬件资源。

临时 MP4 每轮验证后立即删除；原素材和模型保留。构建、测试和运行临时日志清理，
保留以下小型测量记录与压缩时间线。

[全部数值与验证](ordinary-prefetch-reuse-2026-09-15.json)；
[on1](ordinary-prefetch-reuse-2026-09-15.on1.trace.json.gz)、
[off](ordinary-prefetch-reuse-2026-09-15.off.trace.json.gz)、
[on2](ordinary-prefetch-reuse-2026-09-15.on2.trace.json.gz)、
[off2](ordinary-prefetch-reuse-2026-09-15.off2.trace.json.gz)。
