# 1.2.11 普通 AI Sep 时序阶段源码替换

基准为 DJI Studio 1.2.11 build 28782 的 DualStitcher，原始
`default.metallib` SHA-256：
`5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087`。

`DjiAiFusedTemporalFilter` 使用系统 Metal 编译仓库中的
`src/pis_flow_ai_temporal_metal.inc`。正式接口不读取 DJI Studio、不加载私有
metallib，也不需要模型数据。本接口仅接受已缩放、滤波的左右运动图像与
融合后的位移场，不包含 NN 输入处理、seam、fusionMaxFlow、后续 5×5 MPS 等权卷积
或 edgeProcess，因此不能代表完整 NN 拼接替换已经完成。
`processBidirectional` 接受同一 motion 网格上的双向位移，先调用本地
`fuseDjiPisFlowAiFlows(..., 7)`，再进入同一时序状态机。

## 原始语义与舍入

原始 `prepareMotionAiShader` 使用 half RGB 读取当前/上一帧图像。
每通道先做 half 差值绝对值，按 `(G + R) + B` 顺序累加，再转 float
乘 `0.637499988079071f`。取左右眼较大值并限制至 1，两张 R32Float
motion 纹理写相同值，同时保存当前图像。BGRA8 通过纹理格式的通道映射处理。

`EMAMotionFilterFusedShader` 以位移 y 绝对值和 motion 计算 EMA 权重。
顶部 `y < height/4` 和底部 `y > (height*3)/4` 上限为 0.5，其他区域
为 0.8；两条边界行属于中部。权重下限为 0.1。

位级对照确定当前设备上的乘加顺序为：

```text
alpha = clamp(fma(-(motion * 4), abs(current.y), 1), 0.1, cap)
output = fma(previous, alpha, round_float((1 - alpha) * current))
```

源码显式使用这两个 FMA，并关闭隐式 contraction；使用普通乘加表达式会因
编译器选择另一项进行融合而出现 1 ULP 差异。只把公式写成代数等价形式不够。
输出同时更新历史位移和当前位移；RGBA 位移纹理的 z/w 写零。

首帧根据原始 `calcFlow` 控制流将历史图像、历史融合位移初始化为当前输入，
然后直接返回未做 EMA 的融合位移。`0x4ca74` 检查首帧状态，
`0x4ca7c..0x4caac` 复制并清除标记，`0x4cab0` 跳到 `0x4cac4`，
跳过 `0x4cab4..0x4cac0` 的 motion/EMA 调用。之前的首帧测试驱动强制执行了
内核，因此只证明内核数值一致；现在驱动和 SDK 都按实际宿主分支修正并重新生成基准。
`EMAFilterFused` 的新版本 arm64 地址为 `0x4b820`；其绑定顺序为
motion 左、motion 右、历史融合位移、当前融合位移。

## 验证与复现

在本机 Apple M4 / macOS arm64 上，3 种几何尺寸（37×49、480×48、17×7）、
RGBA8/BGRA8 两种格式、每组连续 4 帧，分别覆盖融合输入和双向输入，
共 **799,104 个时序输出 float，399,552 个融合 float，0 位差异**。
覆盖中部边界、非整线程组尺寸、静止/细微/较大运动和连续历史更新。
这证明的是已测阶段与输入；未声称跨设备、驱动版本或任意输入的完整证明。

研究 oracle 单独读取带指纹的原始 metallib：

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_ai_temporal_oracle.mm build/libpanostitchkit.a \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders -lz \
  -o build/research_ai_temporal_oracle
./build/research_ai_temporal_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  build/ai_temporal_golden.hpp
```

融合同时覆盖 ±7 裁剪边界、±8、正负零、微小位移和确定性随机双向位移。
研究工具在每个 float 完全相同后才输出黄金哈希，不会在失败时生成新基准。
已冻结数据为 `tests/ai_temporal_golden.hpp`。正式离线测试不运行研究 oracle，
验证黄金数据、reset 后重放、非法输入不会推进历史、输入及 stride 填充不变，
并在执行前后检查 dyld 未加载 DJI 私有库：

```sh
make -j4 CXX=/usr/bin/clang++ build/panostitchkit_ai_temporal_tests
./build/panostitchkit_ai_temporal_tests
```

非 Apple 平台提供明确的 unsupported 实现，尚未声称 CPU 或其他 GPU 后端
也实现了该阶段的位级一致性。

## 后置等权卷积与环绕边缘处理

`finishDjiAiFusedFlow` 实现时序输出后的两个步骤，不更新 EMA 历史。
原版 `initMps`（arm64 `0x494c0`）创建系统 `MPSImageConvolution`：
5×5、25 个权重的位模式均为 `0x3d23d70a`（0.04f）、edgeMode=1
（Clamp）。它不是 Gaussian。正式源码以同样参数调用系统 MPS，使用
RGBA32Float 纹理；这不依赖 DJI 的可执行代码或 metallib。

`edgeProcess`（`0x4c454`）将右侧 10 列和左侧 10 列合成 20 列临时带，
每行中央 10 列替换为按顺序累加的均值，再进行 5×5 reflect101 等权
平滑（先累加、再除以 25），最后按原版顺序写回两侧。已有本地
`processDjiPisFlowAiWrapEdges` 与新版本逐位一致。高度小于 3 会超出
原始一次反射的有效范围，新的组合接口在调用前拒绝；宽度至少为 10。

研究 oracle `tools/research_ai_edge_oracle.mm` 检查 DualStitcher 1.2.11
指纹和 edgeProcess 地址，使用按反汇编核对的只含必要字段的研究对象，调用
原始 `initMps` 和 `edgeProcess`；该对象及私有库只存在于研究进程。
独立比较边缘处理和完整后置处理，共 399,552 个 float，0 位差异。
冻结数据为 `tests/ai_edge_golden.hpp`，正式测试无需研究对象或原始库。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_ai_edge_oracle.mm \
  build/libpanostitchkit.a -framework Foundation -framework CoreVideo \
  -framework Metal -framework MetalPerformanceShaders -lz \
  '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_ai_edge_oracle
./build/research_ai_edge_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  build/ai_edge_golden.hpp
```

现可按 `processBidirectional` → `finishDjiAiFusedFlow` 组合模型位移之后的
融合、时序、后置滤波与边缘处理。输入预处理、模型输出缩放、seam、warp 与
补偿尚未接入完整独立流水线，HighPrecision 也仍在迁移中。
