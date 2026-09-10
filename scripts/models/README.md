# 模型维护工具

这些工具用于维护和重新生成运行模型，不参与正常 CMake 构建。
生成结果先写到 `build/`，验证后才能替换 `resources/models/` 的受版本控制文件及其 SHA256SUMS。

普通图读取器校验已纳入仓库的源模型指纹。ONNX 导出需要 NumPy 和 ONNX，
RKNN 编译使用独立 Linux Python 环境中的 RKNN-Toolkit2 2.3.2。
MNN 导出需要对应版本的 MNN Python 工具和 NumPy。

```sh
python3 scripts/models/export_ordinary_onnx.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  build/ordinary-fp16.onnx
python3 scripts/models/rknn_build_ordinary.py \
  build/ordinary-fp16.onnx build/ordinary-fp16.rknn
```

工具拒绝覆盖已有模型。输入归一化已经在图中，不能再次添加相同预处理。
MNN 的融合辅助源码与导出脚本一同保留；不同工具版本的模型不得仅凭文件名替换正式模型。
