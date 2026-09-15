# macOS 普通 NN 性能恢复

2026-09-14，M1 Max，素材 `/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV`。
两路解码、7680×3840 Main10、50fps、60Mbps，颜色补偿和增稳开启；普通 Core ML
`abc023476389def0.mlmodelc`。计时与构建、测试分开，所有视频均只用于本轮验证。

## 初始对照

| 版本 | 前120帧墙钟 | 第10→110帧稳态 |
| --- | ---: | ---: |
| `a612b40799` 独立 Release 构建 | 7.270s | 28.625fps |
| 重构后 `fd303ac`，显式普通 Core ML | 71.903s | 1.759fps |
| 关闭诊断大流场，预处理和warp按行并行 | 29.210s | 4.491fps |

初测只反映同素材120帧，不将过去另一素材的42fps视为本次实测。旧版启动和编码
有显著波动，需要后续长片段复测。新版本明确指定绝对路径 `--coreml-model`；
当时相对模型路径会被加载器拒绝，未指定模型则可能选择host参考模型；
第三批已修复 CLI 选择和路径解析。

单独12帧 `PANO_PROFILE=1` 诊断，去前2帧的中位数：Core ML预测3.631ms、
普通prepare196.795ms、warp166.652ms、补偿融合31.525ms。范围包含等待，不能
把嵌套计时相加。计划显示普通prepare/motion/compose落在host，三条大图边每帧
合计141,557,760字节host transfer；这是逻辑搬运量。

## 第一批：去除未使用的诊断工作

`AiFlowOptions::materializeDiagnosticFlows` 默认保留兼容行为，生产compose显式关闭。
产品网格、方向流、阈值及时间处理保留。结果额外记录源图尺寸，接缝仍校验core几何，
无需为校验分配全尺寸alignment。降采样与warp按独立行并行，保持像素内计算顺序；
warp非法浮点通过原子标志汇总后拒绝，失败输出不发布。

4项相关配方回归通过；追加compact与完整诊断流的像素对拍通过。两版120帧成片
全部解码framemd5一致。新增 `ordinary.*` 诊断范围默认关闭。

## 第二批：恢复普通图像处理的 Metal 实现

普通模型不变，新增 AiImageProcessing 口承接prepare/motion/warp/补偿融合。
Metal实现使用有界缓存，提交完成后才交出像素；CPU保留为参考及无GPU回退。
`--cpu-ordinary-images` 用于同二进制对照。图上的AI stage仍位于host域，后端报告
另列内部Metal图像处理，不能因此声称已消除host传输。

prepare/warp的浮点插值匹配当前AppleClang参考的FMA结合顺序；byte回写为对应
路径的舍入规则。补偿融合独立于高精度correct：保留第一/第二眼不同的乘法结合、
有符号边缘offset及最终一次颜色量化，不能拿高精度correct后再blend代替。
阈值只读取alpha，因此无边缘清零时不转换整张RGBA副本；按列独立并行扫描。

同条件120帧：Metal prepare/motion/warp首轮20.302s，稳态6.458fps；加入补偿
融合和阈值优化后13.337s，稳态11.208fps，还未恢复旧版吞吐。
前述两种组合的120帧解码framemd5均与第一批及原始重构后输出一致。
随机输入、RGBA/BGRA、alpha边缘过滤、8K图像、非法流场测试通过；补偿融合覆盖
两种透明度策略、退化遮罩边界、padded行、8K输入与随机增益并逐字节对照CPU。

## 第三批：共享 warp 缓冲与单帧传输复用

warp 输出用带所有者的只读视图直接交给补偿统计，避免两张大图的输出复制。
视图释放前阻止下一次 warp 重用缓冲，所有者可跨线程释放；默认实现仍支持 CPU。
Runtime 只在同一帧内按源发布对象、图像描述、目标设备与域复用搬运，保留源和目标
租约，不以可复用的 allocation ID 判同一内容。执行结束或失败即释放，不跨帧缓存。

120 帧验证：9.840s，稳态15.733fps；全部解码 framemd5 与初始输出完全一致。
曾尝试 BGRA 全链直通，虽达到17.872fps，但整段对拍不一致，已撤回该部分。
普通 CLI 现在自动选用资源包里的 Core ML，并支持显式相对模型路径。

## 复测方法

同一份输入的前600帧（12秒），Release arm64；旧→新→新→旧串行导出，
不启用 `PANO_PROFILE`，不与构建、测试或画面对拍并行。稳态取第50至550帧的
500帧墙钟区间；总耗时包含进程启动、模型加载、编码收尾。保持8K50 Main10、
60Mbps、颜色补偿和EIS，未降低接缝分辨率、减少推理帧或替换模型。

当前版本复现（模型自动从资源树选择）：

```sh
build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/ordinary-600.mp4 \
  --resources "$PWD/resources/dji-studio/1.2.11-build28782" \
  --frames 600 --output 7680x3840 --progress-every 50
```

旧版在独立的 `a612b40799` worktree 中用 `macos` preset 构建 `pano-stitch`，
同输入、资源与帧数，并指定 `--bitrate 60000000`。日志确认 high_precision=0、
source 普通 Core ML、双路硬解及Main10硬编，且没有接缝大图CPU回读或上传。
新版仍有普通AI stage的host边界；不能把内部Metal实现当作GPU常驻流水线。

验证包括共享warp视图逐字节对照、视图存活期间禁止覆写、跨线程释放后可重用；
Runtime同帧两消费者只搬运一次、下一帧重新搬运、不同发布对象不能混淆。
相关资源/AI stage测试8项通过、2项Linux专用测试跳过；另有flow split、补偿测试通过。
本次120帧一致性是与重构后的初始输出比较，不代表与历史版本逐字节一致。

## 600帧交错复测结果

| 运行顺序 | 12秒素材总耗时 | 稳态fps | 总耗时/素材时长 |
| --- | ---: | ---: | ---: |
| legacy-600-a | 15.968s | 47.986 | 1.331× |
| final-600-a | 43.187s | 14.524 | 3.599× |
| final-600-b | 45.361s | 13.600 | 3.780× |
| legacy-600-b | 14.893s | 47.595 | 1.241× |

结论：历史普通 NN 在本机、本素材的稳态47.6–48.0fps可复现；加上启动，
12秒素材需14.9–16.0秒。当前新版稳态13.6–14.5fps、总耗时43.2–45.4秒。
本轮显著恢复了重构后性能，但**未恢复历史接近实时能力**。要达到1:1的50fps，
相对新版长片段稳态仍需约3.5倍吞吐提升。模型相同，旧版接缝大图GPU常驻，而
新版尚有host阶段、补偿统计与多次提交等待，是下一阶段应集中恢复的执行路径。

最终版本单独12帧profile（各scope去前2次取中位数）：模型预测3.687ms、
输入整理0.068ms、输出读取0.047ms；prepare stage 11.249ms，其中Metal prepare
2.254ms；compose stage 37.519ms，其中flow后处理5.500ms、warp4.790ms、
补偿分析11.030ms、补偿blend2.743ms。Cylinder stage 5.017ms、rotation/packing
4.397ms。这些是含等待的嵌套计时，不能直接相加或等同独占GPU时间。
当前优先项是GPU常驻prepare/compose接口、GPU阈值与补偿统计，然后合并提交；
即使消除模型预测的全部3.7ms，也不足以达到每帧20ms。

已验证最终视频600帧、HEVC Main10、7680×3840、yuv420p10le、50/1fps。
默认模型选择和显式相对模型路径均完成真实素材导出验证。架构边界5项全部通过。
临时视频、profile日志、历史构建worktree在结果归档后清理；输入素材与资源模型保留。

## 2026-09-15：普通接缝大图常驻 Metal

新增 `studio1211.metal.ai` 每会话 provider。PanoRect输出纹理直接在GPU上转换为
RGBA共享缓冲，prepare/motion/warp/补偿融合在Metal执行，融合输出直接写到柱面
所用纹理。仅光流小网格、掩码、列边界、补偿统计小图及参数由CPU处理。
时序光流和补偿算法沿用原实现，没有换模型、降低分辨率或跳帧。

把flow后处理拆为基于几何与预计算阈值的入口；CPU入口也走同一个核心函数。
GPU列扫描逐字节阈值对齐原实现，小掩码保留Carotene七位权重及两次字节舍入。
原始BGRA纹理读取时转成逻辑RGBA，保持补偿统计与原路径的通道顺序；避免上轮
BGRA全链直通产生的差异。融合与写回在同一个command buffer内完成。

模型接口仍为host，因此**不是整条链零传输**。执行计划显示的跨host边从
141,557,760降为1,105,920字节/帧（减少99.22%），剩余为模型输入和输出流场。
此数字仅是图上的边，provider内部的小图/列结果读取不包含在内。
常驻路径禁止大图shared buffer借用失败后回落到CPU复制，也禁止warp回落到
CPU参考实现；这些不支持的情况会报错。图像缓冲数量有界，视图持有期间不得
覆盖缓存；原始与warp视图分开保护，允许跨线程释放，每会话独立持有。

### 同素材同二进制600帧对照

保持7680×3840 Main10、50fps、60Mbps、颜色补偿、EIS，12秒片段。
`--host-ordinary-stages` 恢复上轮host阶段布局，仍使用Metal图像算子；默认常驻路径
使用相同模型和数值算法。进度第50→550帧计算稳态；总耗时含启动与编码收尾。
构建、测试和ffmpeg对拍均未与导出计时并行。

| 路径 | 总耗时 | 稳态 | 总耗时/12秒 |
| --- | ---: | ---: | ---: |
| host阶段，同二进制对照 | 45.360s | 14.709fps | 3.780× |
| GPU大图常驻，最终版 | 25.443s | 25.049fps | 2.120× |

前两次常驻路径复测为26.684s/24.463fps及25.079s/25.445fps。
最终对照总时间减少43.9%，稳态吞吐提升70.3%；**尚未达到50fps的1:1导出**。
历史a612b40799在上一轮同素材测得47.6–48.0fps，仍快于当前路径。

`/usr/bin/time -l` 最终对照：maximum resident set size由692,617,216降至
401,522,688字节；peak memory footprint由1,408,255,344降至1,329,562,824字节。
RSS不是GPU总内存占用，不能将前者当作整条管线的全部内存。

独立12帧profile（各scope去前2次取中位数，含等待、不可相加）：

| 范围 | 中位数 |
| --- | ---: |
| coreml.prediction | 4.010ms |
| ordinary.native.compose | 25.172ms |
| ordinary native import | 0.745ms |
| ordinary native bounds | 1.677ms |
| ordinary native mask | 0.682ms |
| ordinary Metal warp | 1.883ms |
| compensation prepare | 1.794ms |
| ordinary Metal compensated blend | 1.872ms |

剩余提升方向是小图补偿统计/求解、flow后处理与提交等待；本次完成的是大图
GPU常驻，不将它等同于所有CPU工作已经消除。

### 使用与验证

CLI普通颜色补偿模式默认启用；`--host-ordinary-stages` 用于回退对照。
SDK直接注册时设置 `Studio1211Assets::residentOrdinaryImages=true`，适用于标准
普通CPST图，需关闭垂直alpha边缘过滤并有页对齐共享Metal缓冲。无颜色补偿和CPU
诊断模式的CLI保留host路径。高精度路径不受此开关影响。

```sh
/usr/bin/time -l build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/ordinary-resident.mp4 \
  --resources "$PWD/resources/dji-studio/1.2.11-build28782" \
  --frames 600 --output 7680x3840 --progress-every 50
```

新增/扩展验证：GPU列边界的0/0.5/0.99/1阈值、Carotene掩码、纹理字节往返、
活跃视图防覆写与跨线程释放、拒绝大纹理CPU读取、错误输出几何不发布、几何入口
两帧时序对拍及无效阈值拒绝。相关6项回归与5项架构边界检查通过。
120帧真实素材解码framemd5与本轮host阶段参考全部一致；不代表与历史版逐字节一致。
临时成片及日志在结果归档后清理，保留输入OSV与资源模型。

## 2026-09-15：共享小图、批量提交、GPU 统计与普通 NN 预取

实现分为 `9327996`、`cc66195`、`f9aaa1f` 三批，均推送 GitHub / GitLab。
没有换模型、减分辨率、跳帧或改变补偿历史。当前四项进展：

- 将初始列边界与两路小掩码合成一次提交；warp 后覆盖范围扫描附在 warp 命令中。
- 模型输入、motion、流场使用显式启用的 shared MTLBuffer 纹理视图，Core ML
  直接映射同一份内存。motion 直接绑定模型 backing buffer，避免页大小不整除时
  落入小图复制。计划上的 host 传输边已消除；CPU 仍读取小网格及统计向量，
  **不代表所有数据都由 GPU 消费**。prepare/compose 仍各自转换源纹理一次。
- 直方图、颜色、边缘光度的逐像素扫描移到 Metal。保留每列原始 y 顺序、每次
  half 舍入、明确的 FMA 顺序，以及 CPU 上的向量求解和时序历史。
  native 每会话实例将裁剪/模糊后的 GPU 缓冲直接交给统计核，视图存活期间禁止
  scratch 覆写。可共享的 host/high-precision 实例仍返回独立拥有的准备图像。
  直方图比较掩码接口仍有小图复制，可继续优化。
- 普通 Core ML 支持 `prepare/submitPrepared`，使用现有有界解码流水线。
  完整预测在 producer 执行，consumer 发布所属帧的输出；包绑定输入租约和独立
  provider 身份，丢弃不会推进历史。模型及复用输入缓冲加锁，输出由各包独立拥有。
  `--inference-prefetch` 显式启用，**没有默认开启**：此素材稳态无净收益且内存更高。

### 600 帧对照

相同输入及 7680×3840 HEVC Main10 / 50 fps / 60 Mbps / 颜色补偿 / EIS。
片段 12 秒，总耗时包括进程启动、模型/管线初始化及编码收尾；稳态取第 50→550 帧。
构建、测试、ffmpeg 对拍均未与计时导出并行。原始时间点与统计保存在
[机器可读结果](ordinary-gpu-statistics-2026-09-15.json)。

| 路径 | 总耗时 | 稳态 | 总耗时 / 12 秒 |
| --- | ---: | ---: | ---: |
| 上轮大图常驻参考 | 25.443s | 25.049fps | 2.120× |
| 本轮同版，CPU 统计 | 27.140s | 24.440fps | 2.262× |
| 本轮 GPU 统计，默认 | 21.977s | 29.404fps | 1.831× |
| 本轮 GPU 统计 + NN 预取 | 22.194s | 29.383fps | 1.850× |

GPU 默认首次测量为 23.319s / 29.384fps；初始化波动会影响短片段总时间。
同版统计开关对照总耗时减少 **19.0%**，稳态提高 **20.3%**。
与上轮大图常驻参考相比，稳态提高 **17.4%**。距离 50 fps 仍有差距：当前稳态
约 34ms/帧，目标是 20ms/帧。NN 预取本次没有提高稳态吞吐，不能把重叠当作加速证据。

`/usr/bin/time -l` 同版 CPU 统计 / GPU 默认 / GPU+预取的 peak memory footprint
分别为 **1,322,108,056 / 1,943,274,816 / 2,279,343,448 字节**；maximum RSS
分别为 389,054,464 / 392,265,728 / 393,216,000 字节。GPU 统计增加了峰值内存足迹，
预取进一步增加约 336 MB；这些是进程峰值，包含初始化，不能当作稳态 GPU 内存。

### 分项与剩余工作

独立 12 帧 profile，每项去前两次取中位数，嵌套范围含等待、不可相加：

| 范围 | 中位数 |
| --- | ---: |
| ordinary.native.compose | 14.980ms |
| ordinary.native.flow | 4.082ms |
| ordinary.native.compensation_analysis（含准备、扫描、求解） | 4.224ms |
| coreml.prediction | 3.838ms |
| compensation prepare | 1.800ms |
| compensation edge statistics | 0.318ms |
| compensation histogram | 0.286ms |
| compensation color statistics | 0.248ms |
| compensation.edge_solve | 0.514ms |
| ordinary.native.seam | 0.243ms |
| ordinary Metal warp（含覆盖范围扫描） | 2.324ms |
| ordinary inspection batch | 1.242ms |
| Metal rotation + packing batch | 2.553ms |

下一步应针对约 4.1ms 的流场后处理，以及 8K 映射/格式转换之间的读写与等待做
独立实验。还可消除重复源纹理转换、比较掩码复制；本次没有宣称这些已经完成。
NN 预测仍约 3.8ms，直接去掉它不足以填平 34→20ms 的差距。

### 验证与开关

共享资源的代次、映射行跨度、就绪失败、映射保活与尺寸拒绝通过；批量边界/掩码、
warp+覆盖范围与原路径一致。GPU 三类统计在随机 RGBA/BGRA、alpha 252–255、
全透明/全不透明、宽度非整线程组及真实 DSP 网格上与 CPU 逐项精确一致。
准备视图的防覆写、跨线程释放、共享 provider 的独立图像，以及 Core ML 预取包
错帧/异种包拒绝、丢弃不推进计数、并发 prepare 与 publish 均有用例。
7 项相关回归（含真实普通模型）和 5 项架构边界检查通过。

120 帧真实素材 framemd5 与本轮起点 `80aaef4` 完全一致，最终 600 帧成片的前
120 帧也完全一致。ffprobe 确认最终成片 600 帧、7680×3840、HEVC Main10、
yuv420p10le、50/1 fps。此证据不代表与历史 `a612b40799` 逐字节一致。

默认命令沿用上一节。`--cpu-compensation-statistics` 仅将普通统计扫描切回 CPU，
保留 GPU 准备/合成，供同版性能对照；SDK 对应 `gpuCompensationStatistics=false`。
`--inference-prefetch` 显式开启有界普通 NN 预取，需解码流水线。
临时成片、原始 profile/构建日志在结果归档后删除；输入 OSV 和模型资源保留。

## 2026-09-15：流场查表、同帧源转换复用、补偿批处理，以及旋转融合实验

本轮主线实现：`21576e8`（前两项）、`1d96687`（补偿批处理）；
`1b28527` 添加仅 `PANO_PROFILE=1` 时输出的 GPU 命令实际时长。
均已推送 GitHub / GitLab。**局部计算明显减少，但完整导出稳态没有提高，仍未达到 1:1。**
原始时间点、配置、分项、测试及数值对照见
[机器可读结果](ordinary-flow-cache-batch-2026-09-15.json)。

1. 时序滤波保留原始 half 舍入和求和顺序，将 byte→half 差值改为一次初始化的
   256×256 查表。RGBA 连续行使用 memcpy。实现留在平台中立配方代码，不引入
   ARM 或 Apple 头。穷举 65,536 byte 对及 RGBA/BGRA/RGB/R 布局，与独立标量
   half 参考逐位比较通过。
2. 每个普通 Metal AI 实例保留最多一帧转换后的源纹理，以资源域、allocation、
   generation 和描述匹配输入租约；compose 消费后释放。真实 120 帧中 native
   import 从 240 次减为 120 次。预取使用独立 producer/consumer 实例，未匹配时
   继续原路径，避免跨帧或跨会话错误复用。
3. 将补偿裁剪/模糊、直方图和边缘扫描编码到一个 Metal command buffer。
   CPU 仅读取统计向量求解；颜色扫描直接使用 GPU comparison mask。
   prepared/collected 所有者共同约束 scratch 生命周期，仍有活跃视图时拒绝下一帧
   覆写；共享 host/high-precision 路径保持独立拥有的数据。
4. 实现并评估“缓存原网格插值坐标，旋转采样直接输出 P010”。**实验未合入主线**，
   保留在 `codex/rotation-p010-experiment` / `c446f05`，两个远端均已推送。
   [实验代码与说明](https://github.com/CmST0us/PanoStitchKit/blob/c446f05/docs/validation/rotation-p010-experiment.md)。
   小尺寸多角度及 8K 随机 half 输入的全部 P010 Y/CbCr 字均一致；但 8K、yaw=0.62
   的两轮暖态均值为原路径 2.890/2.894ms，融合路径 3.084/3.110ms，额外坐标图
   235,929,600 字节。零旋转约 0.03ms 的初步收益没有在非零旋转中保持，因此拒绝
   默认启用。没有拿带额外缓存的实验实现充当产品优化。

### 相同 Release 配置的同场 A/B

macOS/M1 Max；同一 OSV、普通 NN、颜色补偿/EIS、7680×3840、50 fps、60Mbps
HEVC Main10，600 帧 = 12 秒。`macos-dev` 为 **Release / -O3 -DNDEBUG**，保留
各数值源文件既有浮点选项。旧版 `fa90ef1` 在临时独立 worktree 以相同 Release
配置构建。计时期间没有并行构建、测试、ffmpeg 或另一路导出。
稳态取第 50→550 帧；总时间含启动、模型/管线初始化和收尾。

| 路径 | 总耗时 | 稳态 fps |
| --- | ---: | ---: |
| 本轮主线，首个带时间点记录 | 22.071s | 29.252 |
| 旧版 fa90ef1，首次启动 | 26.282s | 29.430 |
| 旧版 fa90ef1，复测 | 21.472s | 29.446 |
| 本轮主线，复测 | 21.715s | 29.380 |

复测吞吐差约 -0.22%，不能作为性能改善。首次启动的总耗时差也不能作为加速证据。
当前约 **34.04ms/帧**，目标仍是 20ms/帧；12 秒素材约 21.7 秒导出。
主线首次无时间点记录的 `/usr/bin/time` 总时间为 23.83 秒，同样有初始化波动。

### 局部耗时与完整吞吐的区别

独立 12 帧诊断，去前两次取中位数；以下为嵌套包含范围，**不能相加**。

| 范围 | 本轮起点 | 当前 |
| --- | ---: | ---: |
| ordinary.flow.temporal | 3.668ms | 0.645ms |
| ordinary.native.flow | 4.057ms | 1.050ms |
| ordinary.native.compensation_analysis | 4.098ms | 3.611ms |
| ordinary.native.compose（包含上述两项） | 14.917ms | 10.713ms |
| coreml.prediction | 3.614ms | 3.877ms |

GPU 实际执行时长与 CPU 提交/等待范围也不同。例如补偿批次为 1.017ms GPU /
1.983ms CPU 范围，rotation+packing 为 2.302ms GPU / 2.558ms CPU 范围。
两者之差还包括提交和驱动开销，不能全部归因于排队。
这些结果说明局部计算减少，但不足以认定完整链路的限制已解除。下一步应独立测
双路解码和 8K HEVC 编码的吞吐，并记录队列空闲、编码背压与提交等待，避免继续
仅按局部 kernel 时间推算端到端速度。此处尚未判定硬件编解码器就是最终瓶颈。

### 工程与回归

- `macos-dev`、`modules`、`sdk-only` 构建通过；后两项是在 macOS 上的配置构建，
  不代表已在实体 Linux/RK3588 上运行。
- `no-vendor-headers`、`platform-stub-parity`、`no-dji-runtime`、`install-closure`
  四项工程边界检查通过。Metal 对象和 GPU 时间 API 仍只在对应 provider/适配中。
- 10 项相关回归通过：首次 Core ML preparation 因缺模型环境变量跳过，指定
  现有真实普通模型后补跑通过。包含流场穷举、缓冲生命周期、补偿批次/颜色统计、
  Core ML 包身份和预取、Metal compute 及高精度融合兼容性。
- 120 帧源转换复用版、120 帧补偿批处理版，以及最终 600 帧成片的前 120 帧，
  解码 framemd5 均与本轮起点完全一致。另跑 120 帧 `--inference-prefetch`，
  framemd5 同样完全一致。ffprobe 确认最终 600 帧、7680×3840、
  HEVC Main10、yuv420p10le、50/1 fps。

临时视频、构建/诊断日志和旧版 worktree 在结果归档后清理，原始输入及模型保留。

## 2026-09-15：进一步定位编解码与等待

已完成纯编解码和整帧时间线诊断：双路纯解码约 **182 对帧/秒**；当前默认配置的
8K Main10 纯编码约 **29.4 fps**，真实 P010 输入复核相同；完整导出约 29.38 fps。
当前编码策略已限制 1:1 目标，下一步先评估编码器速度策略。详见
[编解码与时间线报告](ordinary-codec-timeline-2026-09-15.md)。
这不是对 M1 Max 所有编码策略的物理上限声明，也不保证仅改编码策略就能达到 50 fps。

## 2026-09-15：编码速度策略评估

新增显式 `--encoder-policy speed`，默认保持原策略。BT.709 纯编码由 29.38 提高到
53.13 fps，完整导出由 29.42 提高到 37–39 fps，仍未达到 1:1。四帧 P010 循环的
120 帧全分辨率画质对照：PSNR 42.07→41.64dB，SSIM 0.99310→0.99161，存在画质
代价。前次纯编码工具继承 HDR 标签的问题已修正并补充旧报告更正。
详见[编码策略、画质与完整导出评估](encoder-policy-2026-09-15.md)。
