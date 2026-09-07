# 1.2.11 NN 图像预处理源码替换

`resampleDjiAiImages` 提供双路 linear-half 与 sigma=1.5 Gaussian render pass；
`prepareDjiAiImages` 将默认（FilterBgra 关闭）路径组合为固定 960×96 模型图像
和调用方指定网格的运动图像。输入、输出均保留 RGBA8/BGRA8 物理格式。
实现只编译仓库 Metal 源码，不读取原始 metallib，也不加载 DJI 私有库。

## 新版本控制流

- `prepareNnInBuffers`：0x4957c。0x4960c 在输入高度/96 <=4 时跳过级联。
  一旦进入，先将宽高整数减半，0x49638 在新高度/96 >=4 时继续。
  因此高度 384、385、768 分别有 0、1、2 层 half-linear 重采样。
- `antiAliasingDownsampleNnIn`：0x4a210。按级联数组逐层调用
  `DualResizeTextureSep`，末尾调用 `DualGaussianBlurTextureSep` 到模型尺寸。
- `nnDownsample`：0x4ad2c。模型图像另有一次辅助复制，供后续其他阶段使用；
  模型纹理本身不变。0x4ae20..0x4ae30 从模型图像 Gaussian 重采样到运动网格。
  本接口返回模型/运动图像，尚未提供辅助图像或 seam 状态。

级联选择依据上述宿主反汇编；研究对照中的 384/385/768 三组阶段数独立固定为
0/1/2，不从本地实现获取阶段数。这里并未声称运行了原始完整 `nnDownsample`
对象及所有副作用。

## 内核与数值语义

`DualResampleImageTexture` 使用 half 纹理采样，转 float 后写出；
`DualGaussianBlur_Sigma1_5_RenderShader` 使用 float 纹理采样。
两者均使用归一化、linear、clamp-to-edge sampler。

Gaussian 固定 5×5 权重来自原始 AIR，不动态求 exp，也不重新归一化：
RGB 按 y 外层、x 内层的顺序累加 25 个采样；alpha 只取中心采样，
不参与 Gaussian 模糊。偏移为 `(dx,dy)/source_size`。

本地 vertex shader 逐项返回 Mesh 的 position 与 textureCoordinate，
对应原始 `MeshVertexShader`。六个 32 字节顶点取自新版本 VA 0x12c2a0
（在原始 Mach-O segment 映射后核对），保留两个三角形的绘制顺序和 UV。
不使用 fullscreen triangle 或 compute sampler 代替原始 raster 路径。

## 对照与离线测试

`tools/research_ai_resample_oracle.mm` 锁定原始 metallib SHA-256
`5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087`，
实际加载原始 vertex/fragment 函数。测试包含：

- 两种处理、两种像素格式、四种缩放尺寸、两路图像的 32 张 render 输出；
- 384/385/768 高度边界、两种像素格式的 36 张模型/运动/接缝辅助输出；
- 两种格式、六个 flow 尺寸（480×48、960×96、601×60、113×15、17×7、120×36）的 24 张 alpha 掩码。

在本机 Apple M4 / macOS arm64 上共 **13,954,856 字节，0 差异**。
这是已测处理序列的图像字节一致性，未证明跨 GPU/驱动或完整 panorama 输出。
黄金数据为 `tests/ai_resample_golden.hpp`。正式测试不调用原始库，并在执行前后
检查未加载 DJI 私有库；另测格式/尺寸/枚举校验及输入 padding 不变。

```sh
make -j4 CXX=/usr/bin/clang++ build/libpanostitchkit.a
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_ai_resample_oracle.mm \
  build/libpanostitchkit.a \
  '/Applications/DJI Studio.app/Contents/Frameworks/openmcv2.framework/openmcv2' \
  '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -framework Foundation -framework Metal -lz \
  -o build/research_ai_resample_oracle
./build/research_ai_resample_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  build/ai_resample_golden.hpp
make -j4 CXX=/usr/bin/clang++ build/panostitchkit_ai_resample_tests
./build/panostitchkit_ai_resample_tests
```

默认图像准备现可连接 `predictImages`，随后连接模型输出解码、显式位移缩放、
融合与时序、后置边缘处理。可选 FilterBgra、seam、warp、补偿、完整宿主
路由及高精度链仍待独立接入；当前完整 SDK 入口的私有依赖尚未全部消除。

## 接缝辅助图像与 alpha 掩码

`DjiAiPreparedImages::seam` 新增两张 480×48 辅助图像。1.2.11 的
`nnDownsample` 在 `0x4add4` 调用 `DualResizeTextureSep`，从模型图像
线性采样生成辅助图像；`0x4ae30` 另行调用高斯生成 motion。
前者 alpha 才是 `computeSeam` 的输入。模型与运动图像的原有黄金值未改变。

`prepareDjiAiSeamMasks` 从辅助图像提取物理第 4 通道并保留 0..255 alpha，
再使用本地 `resizeDjiMcvLinearMask` 缩放到显式指定的 flow 尺寸，输出 gray8。
原版 `0x4bea8..0x4beec` 和 `0x4bf58..0x4bf98` 分别对两眼执行
`extractChannel(...,3)` 与 `INTER_LINEAR`。
该 API 不提前阈值化 alpha，也不把运动图像替代辅助图像。

新增 oracle 直接调用指纹固定的 1.2.11 openmcv2：
`0818142f4e161afb316638b638504a56dc4ee5606a3b6b2eb65d0f4801bf0ce2`。
掩码对照覆盖 629,576 字节，另新增辅助图像 1,105,920 字节。
累计 13,954,856 字节包含原来的 12,219,360 字节，不应重复相加。

对照发现先前通用掩码缩放遗漏了 Carotene 分支。新版 mcv `0x43ce88`
调用 `isResizeLinearOpenCVSupported`，单通道的源宽与目标宽至少 8、目标高
至少 8 时可进入此路径（精确两倍双轴缩小走原有分支）。
本地补入该路径：横坐标融合乘加后 ceil，7 位权重截断；纵坐标使用另一种
半像素运算顺序；先纵向、后横向，各遍以 `(sum+64)>>7` 舍入到 byte。
其余小尺寸仍保留通用 11 位路径。六个动态接缝成本图与接缝坐标重新对照仍一致。

当前支持 RGBA8/BGRA8；FP16 图像准备分支仍未接入。辅助图像、掩码和
接缝求解现均有本地实现，完整流水线尺寸选择、flow 选择、upscale 与 warp
仍需按宿主控制流连接和验证。
