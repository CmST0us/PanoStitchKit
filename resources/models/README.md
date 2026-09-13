# 普通 NN 模型

`ordinary-static-fused.mnn` 是从现用 RK3588 部署取回的正式模型，字节内容未重新生成或量化。
`ordinary-fp16.rknn` **是本仓库重新生成的**，理由见下。SHA256SUMS 锁定模型内容。

| 文件 | 后端 | 来源 |
| --- | --- | --- |
| `ordinary-fp16.rknn` | RK3588 NPU / RKNN 2.3.2 | `abc023476389def0.mlmodelc` → ONNX → RKNN，非 INT8，**由 `scripts/models/` 重建** |
| `ordinary-static-fused.mnn` | 可选 MNN CPU | 同一普通模型图，静态卷积和融合 |

## 为什么 `.rknn` 是重建的（D-7）

取回的那一份在 RK3588 上**算的不是这张图**：与同一份权重的 CPU 复刻相关 −0.20，
流场峰值 1.14 对 19.34，而且换成全黑输入结果几乎不变。原因是模型里四个
`Resize`（`mode=linear`、`align_corners`）在 RKNN 2.3.2 里**没有 NPU 目标**，编译器
把它们放到 CPU 上、打印 `Unkown op target: 0`、然后**返回成功**；而 RK3588 上一个
夹在两个 NPU 算子之间的那个 CPU `Resize` 交给下一个算子的是**零**（三算子最小图上
量到：NPU 卷积 → CPU Resize → NPU 卷积 输出全零，同一个 Resize 作为模型最后一步却
精确）。**这不是「CPU 算子都会归零」**：同样落在 CPU 上的 `Reshape`（改批量维那种）
在同一个位置算得对（相关 1.000000，板子实测），所以归零是 `Resize` 特有的。
于是四次上采样全部归零，coarse-to-fine 金字塔的每一级都看不到流场。

重建把那四步写成两次常量矩阵乘（`export_ordinary_onnx.py::align_corners_matrix`）
——采样位置与权重与 align_corners 逐个相同，而编译器会把它变成转置加 1×1 卷积，
整张图留在 NPU 上。板子实测：重建后两路输出与 ONNX 参考相关 **0.999999**
（取回的那一份在同一份输入上是 0.17 / −0.18）。

重建命令（`scripts/models/` 的工具需要 x86 的 RKNN-Toolkit2 2.3.2 与 `onnx<1.16`）：

```
python3 scripts/models/export_ordinary_onnx.py <mlmodelc> ordinary-fp16.onnx
python3 scripts/models/rknn_build_ordinary.py ordinary-fp16.onnx ordinary-fp16.rknn --skip-verify
```

`--skip-verify` 只是因为对拍需要一块板子：转换工具自己已经在编译后拦住"有算子
落到 CPU 上"这件事，而**主机模拟器看不到这个缺陷**（坏模型在模拟器上与 ONNX 相关
0.99999）。板子上的判据是 `sdk.migration_rknn_inference`。

原始模型位于
`../dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc`。
重建工具位于 `scripts/models/`；正常 clone、编译、安装和拼接不需要 Python 模型工具链。
实验 INT8 模型没有作为默认运行资源提供。
