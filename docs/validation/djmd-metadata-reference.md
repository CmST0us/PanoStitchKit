# djmd 元数据 track 的 proto 参考

来源：[AdrianEddy/telemetry-parser · `src/dji`](https://github.com/AdrianEddy/telemetry-parser/tree/master/src/dji)
（`dvtm_oq101.proto` 与 `dvtm_library.proto`，库版本 02.01.16）。

本项目的元数据解析是从二进制反推的。用独立来源的 proto 定义核对之后，
纠正了一处真实错误，也划清了几处当前实现的范围限制。

> **该仓库没有 `dvtm_oq102.proto`。** 只有 `dvtm_oq101`、`dvtm_wm169` 与
> `dvtm_eagle4_wa530`。OQ102 的 `ProductMeta` 结构尚未由独立来源核对；
> 当前实现按与 OQ101 共用 `dvtm_library` 处理，这是**假设**，不是已核对的事实。

## 纠正的错误：传感器读出方向

`SensorReadDirection.SenorReadDirectionType` 是**角点 + 主扫描轴**的 8 值组合：

| 值 | 名称 | 含义 |
| ---: | --- | --- |
| 0 | `TOP_LEFT` | 按行扫描，自顶部起 |
| 1 | `TOP_RIGHT` | 按行扫描，自顶部起 |
| 2 | `BOTTOM_RIGHT` | 按行扫描，自底部起 |
| 3 | `BOTTOM_LEFT` | 按行扫描，自底部起 |
| 4 | `LEFT_TOP` | 按列扫描，自左侧起 |
| 5 | `RIGHT_TOP` | 按列扫描，自右侧起 |
| 6 | `RIGHT_BOTTOM` | 按列扫描，自右侧起 |
| 7 | `LEFT_BOTTOM` | 按列扫描，自左侧起 |

相机 profile 原先把它当成二值的正反标志（0 → 从上到下，1 → 从下到上，
其余未知）。**值 1 是 `TOP_RIGHT`，仍然自顶部起**，按原实现会得到相反的
rolling 补偿方向；值 2、3 会被当作缺失而拒绝合法标定。已按上表修正，
八个取值各有用例。

另注：DNG 的 XMP `drone-dji:SensorDirection` 是**另一套编码**——旧实现按
正负号判断反向扫描（`sensor_direction < 0`）。两者不能共用同一个解码器。

## 确认无误：四元数分量顺序

wire 上的 `Quaternion` 是 `w, x, y, z`（字段 1–4）。旧 SDK 在解析 DNG 元数据
时已换成 `x, y, z, w`，因此迁移桥是逐字段直传，不再换序。换序两次等于没换，
症状是画面缓慢漂移而不是明显故障。

## 范围限制：标定组远不止两份

`PanoDewarpParams` 有 **24 组** `DewarpParams`：

- `native_refine_{slave,master}`（字段 1、2）—— 当前唯一使用的一组
- `native_{slave,master}`
- `lens_guards_{slave,master}` —— 镜头保护镜
- `water_proof_{above,under}_water_{slave,master}` —— 水上 / 水下
- `native_refine_far_{07,09,11,12_5,14,16}_{slave,master}` —— 按对焦距离细分

当前的 `RigInput` 只表达 `native_refine`，因此**镜头保护镜与水下配置尚不能
表达**。这是范围限制，不是默认值：需要它们时要扩展结构，而不是把
`native_refine` 当成通用近似。

## 确认无误：镜头模型是 f-theta 多项式

`DewarpParams` 给出 `fx/fy/cx/cy`、`k1`–`k9` 九个径向系数、`xi`（统一模型的
镜面参数）、`tangent_coeff`（切向）、`lens_model`、`cam_extri_q`、
`cam_imu_extri_q` 与 `cam_imu_cali_enable`，另有温度补偿参数。

这印证了此前对 `CameraIntrinsics` 的修正：等距鱼眼模型（≤4 径向系数）
装不下真实标定。

## 其他可用于交叉核对的字段

| 消息 | 字段 | 当前实现 |
| --- | --- | --- |
| `SensorFrameReadOutTime` | `readout_time` (uint64) | 已用 |
| `IMUSamplingRate` | `imu_sampling_rate` (uint32) | 已用，转成有理数间隔 |
| `SensorFrameRate` | `sensor_frame_rate` (float) | 已解析 |
| `SensorRes` | `sensor_width` / `sensor_height` | 已解析 |
| `ITDValue` / `LROValue` | int32 / uint32 | 已解析，EIS 使用 |
| `DeviceMultiAttitude` | `current/prev/next_frame`，各含 `timestamp`、`vsync`、`repeated Quaternion attitude`、`offset` | 已用于 rolling 姿态 |
| `ImuVsyncPos` | `vsync_pos` (uint32) | 已用 |
| `ClipMetaHeader` | `product_name` 在字段 10 | 已解析 |
