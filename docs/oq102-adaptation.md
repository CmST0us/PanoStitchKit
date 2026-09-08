# OQ102 / Osmo 360 II 源码适配

适配目标为 DJI Studio 1.2.11 build 28782 的 ordinary Main10 路径。
保留现有 `DjiOq101Main10Stitcher` API 和 example 文件名，按 metadata 的产品类型选择参数。
OQ102 只开放 source 后端，运行时使用 SDK 源码、仓库中的算法数据和系统 Metal/Core ML/VideoToolbox。

## 输入布局与产品参数

验证素材为两路 3840×3840 HEVC Main10、50 fps、455 帧（9.10 秒）。
OSV SHA-256：`7cff16b5d4c9ceb5af482fa9e5fadde29052dd1ab11507abdba6a979c6ac4607`。
素材声明 `dvtm_OQ102.proto`、product proto 2.1.6、library proto 02.01.30、`Osmo 360 II`。
素材本身及含设备标识的原始 metadata 不进入代码库；解析回归测试使用合成字段。

| 项目 | OQ101 | OQ102 |
| --- | --- | --- |
| 产品编号 | 10.1.0 | 10.2.0 |
| ClipMeta sampling/fps/ITD/LRO/resolution | 10–14 | 8–12 |
| StreamMeta pano dewarp | 6 | 5 |
| CameraMeta 字段 16 | 传感器温度 | 不能按温度解析 |
| 相机—IMU 四元数启用条件 | 两颗镜头标定温度 ≥ 1 | 两颗镜头 camera-IMU 开关均启用 |
| 温度补偿启用条件 | 两颗镜头标定温度 ≥ 1 | 两颗镜头温度补偿开关均启用 |
| renderer 输入顺序 | 交换两路 OSV 视频 | 保持 OSV 视频顺序 |
| PanoRect 实际 master/slave 遮罩 | 101 right / left | 102 plane 00 / 01 |

OQ102 实测 sensorFrameRate 为 49.99959945678711，IMU 为 1000 Hz，readout 为
22921774，原始 ITD 为 -168，LRO 为 4873。EisBase 在 3840 传感器高度下把有效 ITD
改写为 275；1920 高度对应 267。原始 ITD 仍保留供审计，当前拼接入口限定 3840 方形鱼眼。

该素材的主 metadata 轨有曝光数据，第二轨没有曝光数据，两轨均无温度数据。
缺失温度走原版的无效 timeline（查询返回 -1）及标定温度回退，不能填造 0°C。

## 原版对照边界

固定研究 bundle SHA-256：
`c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f`。
研究程序从 SDK 解出的字段构造原版 MetaCollector 输入；这独立检验后续原版计算，
不等价于独立检验原版 OSV protobuf 解析器。字段布局另外通过真实 wire 数据及合成测试核对。

EisBase 构造器 `0x10016a5a8..0x10016a5c8` 对应有效 ITD；
`0x10016a6e8..0x10016a724` 对应 OQ102 标定和温度开关；
`0x10016a90c..0x10016a92c` 是保留的 OQ101 特例。
原版 producer 为 10.2.0 选择 `102_mask_01.png` / `102_mask_00.png`，
实际 PanoRect 绑定再次交换。两张 1920×1920 R8 遮罩由系统 MetalKit 读取，
关闭 sRGB，导出源码所需红色通道；复现工具为 `tools/research_export_metal_mask.mm`。
压缩数据、原 PNG 和来源记录均纳入资源指纹清单。

已完成的分段对照：

- 方向锁定矩阵 16 个 float 值，以及前 32 帧 EIS 矩阵 288 个 float 值逐位一致。
- 前 32 帧 rolling mesh 共 3,686,400 个 float 值逐位一致。
- 两帧接缝投影与原版着色器逐字节一致；实际主机遮罩绑定另与原版中间图核对。
- 前两帧最终 7680×3840 RGBA16Float 共 235,929,600 个 half 值零差异。
- 全段 455 帧的两路解码输入、最终 RGBA16Float 输出共 1,365 条逐帧全字节 SHA-256 摘要全部相同；输出覆盖 53,673,984,000 个 half 值。
- 前两帧跨帧预取及编码 P010 路径共 88,473,600 个 uint16 值零差异，包含异序拒绝、reset 和输出租约检查。
- 6 个相关 CTest 回归项和 6 个 TUI 测试通过。
- 原 TUI 入口使用更新后的 `build/pano_stitch_dji_osv_main10`，默认编码质量策略完整导出 455 帧：9.10 秒视频总耗时 10.76 秒（M1 Max，含初始化及封装），输出为 7680×3840 HEVC Main10、50 fps；455 个视频包、9.10 秒，整段解码检查无错误。

`build/oq102-full-comparison.json` 保存整段对照结果，`build/oq102-tui-export.json` 保存导出耗时；研究日志和用户成片留在忽略的 `build/` 目录。

整段摘要对照可用以下命令复现（`--executable` 指向重新链接当前 SDK 的研究程序）：

```sh
python3 tools/research_stream_sequence_1211.py native nn build/test.OSV build/oq102-full-native \
  --frames 455 --executable build/oq102-native-host
python3 tools/research_stream_sequence_1211.py sdk nn build/test.OSV build/oq102-full-source \
  --frames 455 --executable build/oq102-sequence-replay
```

原版进程仅用于研究对照。源码摘要运行通过 sandbox 禁止读取 DJI Studio.app，
并检查进程已加载映像中不存在 DJI 私有实现。上述结论限定所测素材、输出配置和普通 AI 路径，
不据此声称所有 OQ102 拍摄模式、帧率、固件版本或 HighPrecision 模式都已完成逐位验证。
