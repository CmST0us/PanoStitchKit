# 普通 AI Sep 变形内核源码替换

`warpDjiAiImages` 位于 `pis_flow_ai_warp.hpp/.mm`，运行本地
`pis_flow_ai_warp_metal.inc`，不加载私有 metallib。
目标为 DJI Studio 1.2.11 build 28782 `FlowResizeWithRGBAWarpAiFragment`。

宿主 `PISFlowAi_Sep::upsampleFlowWithImgWarp` 主线程入口在
`0x4d610..0x4d6e4` 使用 pipeline +0x98；纹理 0 为完成边缘处理的光流，
纹理 1/2 为两路投影图像；buffer 0 为逐列 float 位移阈值（host +0x180），
buffer 1/2 为 context +0x78/+0x7c 的位移比例。此路径不使用
`FlowResizeCutWithRGBAWarpAiFragment`。阈值不是整数接缝行缓冲区。

本地翻译保留原始 AIR 操作：

- 按 normalized UV 线性采样 float 光流，再分别缩放 X/Y 分量。
- 从 fragment position.x 对应列读取阈值；上图负 Y 位移取 min，
  下图正 Y 位移取 max，两眼随 UV.y 以不同权重应用位移。
- 垂直坐标在 [0,height] 外时返回透明零；范围内归一化采样图像。
- 横坐标大于 width 时只加 `1-width` 一次；其他位置使用原版 sampler。
  没有自行改为通用取模环绕。
- 输出两路图像，保持 RGBA8/BGRA8 物理格式，未执行合成或颜色补偿。

`research_ai_warp_oracle.mm` 加载指纹固定的原版 metallib
`5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087`，
使用原版 MeshVertexShader 和 warp fragment。对照三种图像尺寸
（37×49、960×96、113×15）、两种格式、四组光流/阈值/比例，包含零流、
正负阈值、大位移、负水平比例与越界透明分支。
共 **48 张图像、6,122,752 字节，零差异**。

`panostitchkit_ai_warp_tests` 校验完整黄金哈希、输出布局、输入 padding 不变、
非法参数及动态加载列表中无 DJI 库。该证据限定于已测内核与 RGBA8/BGRA8；
高位深、阈值生成、实际几何比例选择、补偿和最终全景合成仍需独立接入。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_ai_warp_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation -framework Metal \
  -o build/research_ai_warp_oracle
./build/research_ai_warp_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  tests/ai_warp_golden.hpp
```

## 每帧阈值生成

`calculateDjiAiWarpThresholds` 以本地 Metal 翻译 `calFlowThreShader`。
主线程 warp 宿主在 `0x4d320..0x4d3b4` 先对相同两路投影图像运行此内核，
之后将阈值 buffer 交给 warp，故本地无阈值参数的 `warpDjiAiImages` 重载
已按相同顺序自动生成阈值，再输出与输入同尺寸的两张变形图。

内核从第二张图底部向上、第一张图顶部向下寻找 alpha <0.5 的第一处像素。
两端索引经过原版的 +1/-1 处理，用 45 行作为最小重叠；不足则阈值为零。
其余列保留 AIR 的 float 运算、epsilon 和两种方向限制的 min，避免用 CPU
除法或不同公式改变结果。RGBA8/BGRA8 下 127 判无效、128 判有效。

新增 24 组阈值黄金数据：257×46、113×96、960×768，两种格式，
全有效、全无效、变化重叠边界、alpha 127/128 边界。原版 compute 内核
与本地逐个比较 **10,640 个 float，零差异**；此前 6,122,752 个 warp 字节
对照同时重跑通过。离线测试另检查输入不变和阈值到变形重载可运行。

已有 CPU `calculateDjiPisFlowAiThresholds` 保留原接口；新的系统 Metal
接口具有上述新版位级对照，正式连接应使用 `calculateDjiAiWarpThresholds`。
仍未覆盖高位深输入、整个视频宿主几何路由、颜色补偿与最终全景合成。

## 带接缝的线性混合分支

`blendDjiAiSeamImages` 翻译 1.2.11 `SeamBlendShader`，对应
FlowBlender::NovelLinearBlendWithSeam（`0xe1eb8..0xe1f54`）。
两路已经变形的图像、两组有效边界和渲染接缝坐标均由调用方提供，
该接口不会生成颜色补偿数据，也不会替代带补偿的合成路径。

原版以重叠高度的 5% 内缩两端，再以 seam+55 确定最多 110 行的过渡窗口；
窗口转换整数并夹到图像范围，重合/反转时至少保留一行区间。
最终使用原始 mix 指令混合 RGB，并固定写 alpha=1，不按输入 alpha 加权。

新增 oracle 直接运行原版 SeamBlendShader，与本地 24 张输出图像全量比较：
**24,318,400 字节，零差异**。覆盖 257×46、113×96、960×768，两种格式，
全范围、重合边界、变化与反转边界、不同接缝位置。黄金数据写入现有
`ai_warp_golden.hpp`；离线测试校验完整哈希和不透明 alpha。

现有 OQ101 高层配置设置 low_level_color_adjust=true、product_version=10.1.0。
其带补偿路径仍必须恢复，不能通过切换到本接口宣称 OQ101 默认拼接已完成。
NNColor、AI 补偿参数求解、高位深和完整全景输出仍是未完成项。

## 带颜色补偿的接缝混合内核

`blendDjiAiCompensatedImages` 以项目 Metal 源码替换 1.2.11
`AiCompensateAndSeamBlendShader`。输入为两张 RGBA8/BGRA8 变形图、边界、
接缝和显式 `DjiAiCompensation`；SDK 不读取原版 metallib 或私有 Host。
六组参数分别为两路逐行 alpha、逐列 Y/Cr/Cb/gray 因子、逐列 Y/Cr/Cb
边缘增益。gray 槽保留布局，但该内核不使用它。参数估计尚未迁移完成。

颜色以 Y/Cr/Cb 转换、增益饱和、垂直 mix、边缘补偿、RGB 还原、接缝混合
顺序处理。设备类型 1 在采样 alpha <0.99 时清零颜色；类型 2 保留 RGB。
输出 alpha 固定为 255。采样使用原版归一化线性 clamp_to_edge，保留有效
高度截断和右图边缘权重开始行的处理。

AIR 和实机对照发现两个必须保留的细节：

- 本内核的内缩常量为 `0.050000011920928955f`，不能替换为普通的 `0.05f`。
- 原版 GPU 的左图增益乘积按 `gain * (100 * ycc)` 舍入，右图按
  `(gain * 100) * ycc` 舍入。源码用禁用自动 contraction 和明确 fma 保留
  两条路径的乘加顺序。统一左右运算顺序会产生像素差异。

扩展 `research_ai_warp_oracle.mm`，指纹验证后直接运行原版编译内核。
64 张输出覆盖 257×46、113×96、960×768、2048×16，两种格式、设备类型
1/2、零/单位/变化权重、负增益及饱和、透明度 251/252/253/254 边界。
与本地实现全量比较 **50,733,952 个输出字节，零差异**。旧 warp、阈值和
无补偿 blend 对照同时通过。全部输出哈希保存在 `ai_warp_golden.hpp`。
离线测试另覆盖输入与行填充不变、缺失参数、非有限增益、权重越界、
无效设备/接缝和零有效高度；检查运行进程未加载 DJI 私有库。

这是带补偿内核的源码替换，尚未恢复生成这些补偿参数的完整算法。
高层默认 OQ101 链仍不能脱离私有 Host 完成最终全景；NNColor、HighPrecision、
高位深、投影与增稳的完整合成，以及新版真实视频端到端对照仍待完成。
