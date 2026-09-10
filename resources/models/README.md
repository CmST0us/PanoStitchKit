# 普通 NN 模型

这两个文件是从现用 RK3588 部署取回的正式模型，字节内容未重新生成或量化。
SHA256SUMS 锁定模型内容。

| 文件 | 后端 | 来源 |
| --- | --- | --- |
| `ordinary-fp16.rknn` | RK3588 NPU / RKNN 2.3.2 | `abc023476389def0.mlmodelc` → ONNX → RKNN，非 INT8 |
| `ordinary-static-fused.mnn` | 可选 MNN CPU | 同一普通模型图，静态卷积和融合 |

原始模型位于
`../dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc`。
重建工具位于 `scripts/models/`；正常 clone、编译、安装和拼接不需要 Python 模型工具链。
实验 INT8 模型没有作为默认运行资源提供。
