# Studio 算法数据

| 内容 | 说明 |
| --- | --- |
| `Stitcher-Mac.bundle/` | 普通拼接的模型、标定配置与遮罩（含 `00.1.0` / Avata 360 保护镜遮罩） |
| `ml_fis.framework/` | 高精度拼接的模型与配置 |
| `filter/FT_DeNoise/` | 视频空时域与 AI 神经网络降噪参数表及模型数据（`10.1.0` / `53.0.0` / `nnres`） |
| `filter/LUT/` | DJI Osmo 360 与 Avata 360 官方 `D-Log M → Rec.709` `.cube` 3D LUT |
| `SHA256SUMS` | 本目录全部运行文件的校验值 |

## 说明

- 模型与配置仅包含纯数据资源并由 SDK 自行解码，不收录任何 DJI 私有可执行文件或预编译 `metallib`。
- OQ101、OQ102 的 `PanoRect` 遮罩平面（`*.mtk-*.bin.gz`）是派生数据，源 PNG 与哈希记录在 `SHA256SUMS` 中。
- 未使用的音频高光分类器与已废弃的静态 `remap_{0,1}.bin` 不收录。
- Linux 转换模型单独存放在 `resources/models/`。
