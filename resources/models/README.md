# 普通 NN 模型

| 文件 | 后端 | 来源 |
| --- | --- | --- |
| `ordinary-fp16.rknn` | RK3588 NPU，RKNN 2.3.2 | 从 `abc023476389def0.mlmodelc` 经 ONNX 转换生成，FP16 |

源模型位于 `../dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc`。文件内容由 `SHA256SUMS` 锁定。

## 上采样写法

源模型中有四个 `Resize`（`mode=linear`，`coordinate_transformation_mode=align_corners`）。RKNN 2.3.2 没有对应的 NPU 实现，会把它们放到 CPU 上执行；这类 CPU `Resize` 夹在两个 NPU 算子之间时，输出为零，而且编译器不报错。

本模型在转换时把这四步上采样改写为两次常量矩阵乘，采样位置和权重与 align_corners 完全相同。编译器会把它转换为转置加 1×1 卷积，整张图都留在 NPU 上。

| 指标 | 结果 |
| --- | --- |
| NPU 输出与 ONNX 参考的相关系数 | 0.999999 |
| 真实素材上与 CPU 实现的相关系数 | 1.0000 |
