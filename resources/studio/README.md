# Studio 算法数据

数据来源为 macOS DJI Studio 1.2.41（构建 34717）。

| 内容 | 说明 |
| --- | --- |
| `Stitcher-Mac.bundle/` | 普通拼接的模型、标定配置与遮罩（含 `00.1.0` / Avata 360 保护镜遮罩） |
| `case_00/ai_stitcher_model/abc223496389def0.mlmodelc`、`abc223486389def0.mlmodelc` | Stitcher 包中的 Phase 3 双层光流和接缝色彩模型 |
| `nnhdr.framework/Resources/` | SDR → BT.2020 / ST.2084 PQ 的 Core ML、MNN 模型与配套数据 |
| `ml_fis.framework/` | 高精度拼接的模型与配置 |
| `filter/FT_DeNoise/` | 视频空时域与 AI 神经网络降噪参数表及模型数据（`10.1.0` / `53.0.0` / `nnres`） |
| `filter/LUT/` | Studio 原版 D-Log M、两种机型 D-Log 与 Pocket 4P D-Log2 的 Rec.709 还原 LUT |
| `filter/ColorManagement/project_33.rgb16le` | 用 Studio 原版 10-bit HEVC 工程导出标定的 20 张 33³ 色彩变换，16-bit RGB |
| `SHA256SUMS` | 本目录全部运行文件的校验值 |

## 说明

- Apple Silicon 上的智能拼接使用两个 Phase 3 模型，智能 HDR 增强使用独立的 Core ML 模型。工作台与 CLI 均可导出 10-bit BT.2020/PQ。
- OQ101、OQ102 的 `PanoRect` 遮罩平面（`*.mtk-*.bin.gz`）是派生数据，源 PNG 与哈希记录在 `SHA256SUMS` 中。
- 未使用的音频高光分类器与已废弃的静态 `remap_{0,1}.bin` 不收录。
- Linux 转换模型单独存放在 `resources/models/`。
