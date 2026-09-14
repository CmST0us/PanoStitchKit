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
相对模型路径目前会被加载器拒绝，未指定模型则可能选择host参考模型。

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
