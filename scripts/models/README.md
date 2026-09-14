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

### macOS 单模型耗时对照

`tools/dev/coreml_benchmark.swift` 接收已经解码、校验过的 `.mlmodelc` 和真实链路
捕获的输入目录（每个输入名一个密集 float32 `.f32` 文件）。不要用随机 NNFlow
特征判断速度之外的数值质量；三帧特征和上一帧流场必须来自同一次真实会话。

```sh
swiftc -O tools/dev/coreml_benchmark.swift -o /tmp/coreml-benchmark
/tmp/coreml-benchmark /absolute/model.mlmodelc /absolute/inputs \
  /absolute/new-measurement gpu 30 5
```

策略支持 `all`、`gpu`、`ane`、`cpu`，以及 macOS 15 起的 `all-fast`、`gpu-fast`
（Core ML fastPrediction specialization）。模型加载和预热不计入预测均值；输出
目录包含每次预测耗时、加载耗时和按逻辑索引展开的 float32 输出，避免把 padded 或
fp16 原生存储误当作密集 float32。拒绝覆盖已有目录。不同策略的输出需要单独做数值
对照，不能默认逐位一致。测量时停止其他构建、测试和导出；对照结束后清理中间输出。

### macOS correlation-resample experiment

With `coremltools` and `numpy` installed, run
`python tools/dev/coreml_resample_experiment.py /tmp/new-resample-results`.
The output directory must not already exist. It compares normalized bilinear
resampling with four bounded gathers at NNFlow's two correlation shapes, using
fixed synthetic inputs and explicit all/GPU policies. Results include wrapper
costs and are not a full-model speedup or temporal-quality guarantee. Models and
JSON stay inside the output directory; delete it after recording measurements.

For full-model research, `coreml_patch_large_resamples.py` copies a compiled NNFlow
and splices only its eight `[1152,1,9,9]` resamples. Supply `--source-sha256` for
`model.mil`; the source and replacement must use the same MIL opset (NNFlow uses
iOS17). Generate the replacement with
`program(1152, 12, 96, True, ct.target.iOS17)` from the experiment module, convert
with that deployment target and compile it. The compiled representation is
implementation-specific, so the splicer is a research tool, not a general model
converter. The product's opt-in variant embeds only our generated gather program,
with no learned weights, and validates the verified source shape/opset/count.
