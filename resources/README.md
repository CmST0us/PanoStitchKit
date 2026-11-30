# 运行资源

| 路径 | 内容 | 使用平台 |
| --- | --- | --- |
| `studio/` | Studio 1.2.41 的普通、高精度与智能增强拼接模型，标定、双目遮罩、降噪、3D LUT 和独立 HDR 模型 | 全部 |
| `models/ordinary-fp16.rknn` | 普通 AI 光流的 RKNN FP16 模型 | RK3588 |
| `models/tracking/` | 全景主体目标检测（YOLO11n）与 Re-ID（MobileNetV3）Core ML 模型 | macOS |

## 更新与校验

当前清单固定到 macOS 构建 34717。可通过 `python3 scripts/update_studio_resources.py` 从本机安装的 `DJI Studio.app` 同步提取纯数据算法资源并重新生成 `SHA256SUMS`。每个目录均包含 `SHA256SUMS` 供完整性校验。

## 存储

- 资源是普通 Git 文件，`.gitattributes` 对这些路径关闭了 LFS 过滤。
- 已提交的资源不受 `git clean -xdf` 影响。
- 不要把资源的唯一副本放在 `build/` 或其他被忽略的目录中。
