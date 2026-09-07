# 动态接缝：DJI Studio 1.2.11 位级对照

基准为 1.2.11 build 28782 arm64 的 `FastHorizontalSeamFinder`。
正式实现位于 `src/seam.cpp`，仅使用 C++ 标准库；对照工具单独链接原版，
不进入 SDK 或测试依赖。原版 DualStitcher SHA256 为
`b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037`，
openmcv2 SHA256 为
`0818142f4e161afb316638b638504a56dc4ee5606a3b6b2eb65d0f4801bf0ce2`。
工具在调用研究 ABI 前校验这两个固定路径的指纹。

## 此次修正

- 垂直 Sobel 按原版可分离滤波顺序：水平 `(left + right) + 2 * center`，
  再以后一行减前一行。九抽头直接求和会产生不同舍入。
- mcv MatExpr 的归一化使用浮点倒数相乘。
- 中心成本和运动成本、列时序权重（原版 `0xe6770`）、时序成本累加
  显式使用 `std::fma`。其余中间乘法与加法保持分步舍入，禁止编译器自动融合。
- 未调整阈值或用容差放宽验收；保留原有坏流掩码、动态规划和历史帧控制流。

六次计算覆盖全零流、变化流与不规则掩码、显式 reset、相同连续帧、
禁用坏流惩罚、不同连续帧。输入 480×48，裁剪 [6,42)，小网格 120×36。
原版对照逐个比较全部 25,920 个 float 成本与 720 个整数接缝坐标：零差异。
仅在所有比较通过后写出黄金哈希，离线测试覆盖完整数组和输入不可变性。

该证据限定在上述固定尺寸、选项与输入序列，不证明任意用户选项或所有输入
均位级等同。新的编译器/架构也需要复验。特别是尚未完成 `computeSeam` 外层
尺寸路由及最终 warp 接入；辅助图像 alpha 提取/缩放已另行完成本地实现与对照，不能据此宣称完整 AI 链完成。
原版外层掩码来自 model 辅助半尺寸图像，而非 motion 图像，接入时须保留该区别。

## 复现

在项目根目录执行，原版仅为研究工具所需：

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_dynamic_seam_1211_oracle.cpp src/seam.cpp \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  '/Applications/DJI Studio.app/Contents/Frameworks/openmcv2.framework/openmcv2' \
  '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/dynamic-seam-1211-oracle
./build/dynamic-seam-1211-oracle tests/dynamic_seam_1211_golden.hpp
```

无私有库的独立验证，可直接只编译本阶段：

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tests/test_dynamic_seam_1211.cpp src/seam.cpp -o build/dynamic-seam-standalone
./build/dynamic-seam-standalone
otool -L build/dynamic-seam-standalone
```

CMake 和 Make 的测试目标均名为 `panostitchkit_dynamic_seam_1211_tests`。
旧版 `research_dynamic_seam_oracle.cpp` 保留历史用途，不将旧版结果重新标为新版。

## AI Sep 接缝渲染缓冲区

`upscaleDjiAiSeamToBuffer` 复现 1.2.11 `PISFlowAi_Sep::upscaleSeamToBuffer`
（`0x4c318`）。宿主在 context `+0x40/+0x44` 读取输出高/宽，从 `+0x6c8`
读取包含 crop 偏移的 120 个接缝坐标，向 `+0x6e0` 缓冲区写入输出整数行。
坐标的源网格固定为 120×48；不能将裁剪后的 36 行当作源高度。
缺少接缝或长度不是 120 时，全部输出 `height/2`。

有效接缝复用 `upscaleDjiSeamYPrecise`，明确两处融合乘加：水平插值为
`fma(1-t, first, rounded(t*second))`，纵向为
`fma(interpolated+0.5, height/48, -0.5)`，再用半数远离零舍入并夹到图像范围。
原版 `0x4c3f4..0x4c404` 证实该运算顺序。源码对非法尺寸或越界输入行返回错误。

新增 `tools/research_ai_seam_upscale_oracle.mm` 校验同一 DualStitcher SHA256
与函数地址后调用原版宿主方法。研究对象只提供已审计字段，缓冲区对象实现
`contents`，不重新实现原版坐标运算。八组接缝（缺失、119 个元素、上下边界、
中心、斜坡、交替跳变、确定性随机）与八种输出尺寸组合，包含 7680、8192 宽，
共 **155,928 个整数，零差异**。黄金数据与无私有库检查加入原有动态接缝测试。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_ai_seam_upscale_oracle.mm src/seam.cpp -framework Foundation \
  '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_ai_seam_upscale_oracle
./build/research_ai_seam_upscale_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/ai_seam_upscale_golden.hpp
```

这使小网格接缝到渲染行坐标的本地转换可用；完整 NN 宿主的尺寸选择、
flow 路由及 warp 仍需接入，尚未证明完整 panorama 等同。
