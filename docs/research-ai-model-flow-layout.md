# 1.2.11 模型输出布局与位移缩放

正式接口 `decodeDjiPisFlowAiCoreMlOutput` 将 Core ML 的两路
`[1,2,48,480]` half 张量转为 `DjiPisFlowAiModelOutput`：每像素交错的
float `(x,y)`，尺寸保持 480×48。它只使用 C++ 整数位运算，不依赖
DJI Studio、Metal 或 Core ML 运行时。它不交换两路输出、不重新归一化位移，
也不先进行融合。

原始调用链为 `inferenceDInfer`（0x4b570）→ `chw2hwc`（0x499f0），
半精度分支采用 `chw2hwc_compute_half`。该内核读取同一像素在两个平面上的
half，提升到 float 后分别写 RG；BA 写零。源码保留正负零和 half 次正规数。
非有限模型输出会被拒绝，与本地 Core ML 模型接口的有效输出约束一致。

`tools/research_ai_layout_oracle.mm` 使用指纹锁定的 1.2.11 原始 metallib，
覆盖全部 **63,488 种有限 binary16 位模式**，对比 **92,160 个 float，
0 位差异**。离线黄金数据位于 `tests/ai_layout_golden.hpp`；测试还覆盖
全部 2,048 种非有限 half 位模式及错误张量长度。该测试可仅编译转换源码，
链接系统 C++ 库后运行。

## 缩放

`resizeDjiAiFlow` 使用本地 Metal 源码实现 `ResizeRescaleSeparateShader`。
目标宽高与横纵位移倍率分别传入；它不会擅自将倍率设为目标尺寸比值。
实际宿主的 `ResizeWithRescaleSeparateSep`（0x4cbc8）将倍率绑定到 buffer
0/1，将源、目标纹理绑定到 texture 0/1。完整宿主对是否需要缩放的判断，
仍需要在整链接入时保留。

坐标按 `(dst + 0.5) * src_size / dst_size - 0.5` 计算。若任一方向的
floor 坐标越界，原版读取夹紧后的单个源像素；只有基点处于源范围内时，
才按左上、右上、左下、右下顺序对四邻域加权。最后分别乘 x/y 位移倍率。
该边界行为不能替换为常见的 bilinear clamp sampler。

`tools/research_ai_resize_oracle.mm` 在本机 Apple M4 / macOS arm64 上，
以 480×48 源位移测试 37×49、480×48、17×7、960×96、601×60 五种
目标尺寸及四组确定性输入，共 **1,225,536 个 float，0 位差异**。
测试覆盖扩大、缩小、非整数比、非整线程组尺寸和边界分支；倍率采用测试中
明确传入的横纵尺寸比。这不证明完整宿主在所有产品上都选用该倍率。

黄金数据为 `tests/ai_resize_golden.hpp`，正式离线测试执行前后检查没有
加载 DJI 私有库。当前数值证据限于已测输入、设备和编译器；未声称所有 GPU
驱动都得到同样结果。

## 复现

```sh
make -j4 CXX=/usr/bin/clang++ build/libpanostitchkit.a
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_ai_layout_oracle.mm \
  build/libpanostitchkit.a -framework Foundation -framework Metal -lz \
  -o build/research_ai_layout_oracle
./build/research_ai_layout_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  build/ai_layout_golden.hpp
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_ai_resize_oracle.mm \
  build/libpanostitchkit.a -framework Foundation -framework Metal \
  -framework MetalPerformanceShaders -lz -o build/research_ai_resize_oracle
./build/research_ai_resize_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  build/ai_resize_golden.hpp
make -j4 CXX=/usr/bin/clang++ build/panostitchkit_ai_layout_tests \
  build/panostitchkit_ai_temporal_tests
./build/panostitchkit_ai_layout_tests
./build/panostitchkit_ai_temporal_tests
```

原始 metallib 只用于研究对照；两个研究工具均在全部输出逐位相同时才生成
黄金数据。SDK 中不存在读取该文件的路径。

现有接口可将模型预测依次接至布局转换、明确指定倍率的位移缩放、融合与
时序、后置滤波。预处理、seam、warp、补偿及完整高精度链路仍未完成独立
接入，不能把模型位移阶段的数值一致等同于完整全景输出已经 1:1。
