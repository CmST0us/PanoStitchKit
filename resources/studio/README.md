# Studio 算法数据

数据来源为 macOS DJI Studio 1.2.41（构建 34717）。

| 内容 | 说明 |
| --- | --- |
| `Stitcher-Mac.bundle/` | 普通拼接的模型、标定配置与遮罩（含 `00.1.0` / Avata 360 保护镜遮罩） |
| `case_00/ai_stitcher_model/abc223496389def0.mlmodelc`、`abc223486389def0.mlmodelc` | Stitcher 包中的 Phase 3 双层光流和接缝色彩模型 |
| `nnhdr.framework/Resources/` | SDR → BT.2020 / ST.2084 PQ 的 Core ML、MNN 模型与配套数据 |
| `ml_fis.framework/` | 高精度拼接的模型与配置 |
| `filter/FT_DeNoise/` | 视频空时域与 AI 神经网络降噪参数表及模型数据（`10.1.0` / `53.0.0` / `nnres`） |
| `filter/LUT/` | DJI Osmo 360 与 Avata 360 官方 `D-Log M → Rec.709` `.cube` 3D LUT |
| `SHA256SUMS` | 本目录全部运行文件的校验值 |

## 说明

- SDK 运行智能增强时从本目录加载两个 Phase 3 模型。HDR 模型和配套数据已同步，SDR → PQ 渲染尚未接入导出。
- OQ101、OQ102 的 `PanoRect` 遮罩平面（`*.mtk-*.bin.gz`）是派生数据，源 PNG 与哈希记录在 `SHA256SUMS` 中。
- 未使用的音频高光分类器与已废弃的静态 `remap_{0,1}.bin` 不收录。
- Linux 转换模型单独存放在 `resources/models/`。
