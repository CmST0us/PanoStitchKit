# DJI Studio 1.2.11 build 28782 算法数据

| 内容 | 说明 |
| --- | --- |
| `Stitcher-Mac.bundle/` | 普通拼接的模型、标定配置与遮罩 |
| `ml_fis.framework/` | 高精度拼接的模型与配置 |
| `SHA256SUMS` | 本目录全部运行文件的校验值 |

## 说明

- 普通模型的编码资源由 SDK 自行解码，不分发任何 DJI 私有可执行文件。
- OQ101、OQ102 的 PanoRect 遮罩平面是派生数据，哈希记录在 `SHA256SUMS` 中。
- 未使用的音频高光分类器没有收录。没有任何拼接代码引用它。
- Linux 转换模型单独存放在 `resources/models/`。
