# warp 与 blend 的对拍摘要

两个文件都是**参照输出的摘要**：每个输出 1024 个固定下标的采样点
（`(i·104729) mod size`），float32，按下表的顺序拼接。同名的 `.txt` 是那一次的
均值与极值，给人看。

| 文件 | 图 | 输出顺序 |
| --- | --- | --- |
| `warp-digest.f32` | PostProcesser+WithoutBlending_384x3840 | `warped_image_00`、`warped_image_01`、`warped_mask_00`、`warped_mask_01` |
| `blend-digest.f32` | PostProcesser+OnlyBlending_384x3840 | `stitched` |

生成（要 macOS 与已提取的资源，因为它顺带把参照与系统 Core ML 比一遍）：

```
python3 scripts/models/verify_post_processing.py \
    resources/dji-studio/1.2.11-build28782 \
    --emit-digest plugins/recipes/studio1211-highprecision/tests/data
```

## 为什么摘要取自 NumPy 参照而不是 Core ML

参照（`scripts/models/mil_numpy.py`）是逐算子写出来的那一份，它与 Core ML 的一致性
由那条命令每次重新钉住。**直接钉 Core ML 的输出会把这台机器的 fp16 最后一位一起
钉进来**：Core ML 把归一化采样坐标舍到 fp16，等效 0.08 px，而那不是算法的一部分。

## 为什么 blend 的摘要不建立在 warp 的输出上

链上 blend 收到的是 warp 的输出，那条链路由脚本里的 `blend` 一节钉着。但摘要要能在
C++ 里**逐位**重造，而 warp 的输出带着各自实现的残差。所以 blend 的摘要用的是同一份
程序化夹具（`fixture` 认得 `warped_image_*` 与 `warped_mask_*` 这两组名字），并且那一
次也与 Core ML 比过（`blend/夹具`，差 0.0000000）。

## 消费者

`recipe.highprecision.warp`（`tests/test_warp_post_process.cpp`）。它自己按同一份
**只用整数运算**的公式造夹具——公式在两处各有一份实现，改一处就要重新生成摘要。
实测 C++ 与参照：warp 的图像 3.7e-7、遮罩 6.0e-6，blend 的成片 1.5e-8。
