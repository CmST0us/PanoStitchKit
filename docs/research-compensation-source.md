# DJI Studio 1.2.11 补偿参数源码恢复

当前已恢复权重初始化、直方图预处理/归约、完整边界搜索、灰度和颜色统计，
以及增益参数调整、完整分块增益求解、无效分块插值、异常增益处理、时间平滑、分块空间平滑、列增益生成、列级平滑、完整六步后处理串联和历史刷新。DSP 图像准备、
DSP 图像准备、完整原版 calc 对照、边缘补偿和最终全景连接仍未完成。下文保留分阶段记录。

基准为 build 28782 的 DualStitcher，SHA-256：
`b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037`。
本页记录参数生成；已完成的应用内核见 `research-ai-warp-source.md`。
完整补偿器尚未完成，不能把参数曲线的局部验证当成完整全景验证。

## 已核对的默认调用路径

`Stitcher::ai_compensateWarpedSeams:seam1:useLSC:` 位于 `0x4ebf4`。
先 `cropAndResizeToDsp`，将 EdgeCompensator 的 `encodeStatPasses` 注册为
Compensator 的统计提交回调，执行 `Compensator::calc(...,true)`，再执行
`EdgeCompensator::finishCpuPhase`。返回参数交给带补偿的合成内核。

`Compensator::calc`（`0x3642c`）经过 DSP 图像缩放、直方图、边界、灰度、
颜色统计，提交 GPU 后执行 `adjustGainFactors`、`calcGains`、
`postProcessGains`、`refreshBuffers`，最后生成补偿后的统计图供后续处理。
这套控制流和图像增益求解仍须迁移，不能以统一白平衡或固定增益替代。

## 本地权重曲线生成

新增 `createDjiCompensationAlpha`，复原原版静态函数
`init_alpha_vector(float,float,float,int,float)`（`0x2fb88..0x2fe60`）。
正式源码为 `src/compensation_alpha.cpp`；公开参数和结果均为普通 C++ 类型。

输出长度为 `ceil(float(height)*extent_scale)`。曲线经过变化指数的幂函数、
正反向递归平滑、双向结果合并和 min/max 归一化。保留以下运算细节：

- 过渡长度使用完整输出长度减去截断后的 `(1-shape)*height`。
- 指数随未截断的行比例变化，负指数夹到零；幂函数的底数在过渡结束后为 1。
- 平滑系数使用原始 float 乘积和常量 `-1.8971199989318848f` 调用系统 expf；
  不重新计算常量的对数。
- 递归使用显式 float fma；双向合并先做 float 差，再以 double fma 合并，
  最后转回 float。简单 `(left+right)/2` 会改变舍入。
- 常量曲线归一化后全零，保留原版行为。

构造器（`0x2c880..0x2c89c`）给 initMask 的参数是
`0.15f, 2.7f, 0.02222222276031971f`。initMask 的另一条曲线
（`0x2f9a0..0x2f9c4`）使用 `0.8f, 2.7f, 0.02857142873108387f`，extent 为 1。
这些常量由已锁定新版 Mach-O 的数据段核对，未使用旧版默认值推断。

## 验证

`tools/research_compensation_alpha_oracle.cpp` 在 SHA-256 和导出锚点地址验证后，
直接调用原版静态函数；仅研究工具加载原版框架。72 条曲线覆盖 1 到 8192 行、
1/0.75/1.52/2.0001/1.00001 倍长度、两种产品参数以及递增、递减、零指数。
全量对照 **107,074 个 float，逐位零差异**，通过后才写入黄金哈希。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_alpha_oracle.cpp \
  build/cmake-eis-rotation/libpanostitchkit.a \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_alpha_oracle
./build/research_compensation_alpha_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/compensation_alpha_golden.hpp
```

`panostitchkit_compensation_alpha_tests` 离线检查所有黄金哈希、归一化范围、
输出长度和无效参数。单独编译该源码与测试，仅链接 libc++ 和 libSystem，
进程同时检查未加载 DJI、DualStitcher、openmcv2 或 dInfer。

后续需要恢复 initMask 对主区域/额外区域权重的切片与反转布局，连接统计、
逐帧增益、历史状态与边缘补偿。当前接口不声称已生成完整的 DjiAiCompensation。

## initMask 的渲染尺寸缓冲区布局

`createDjiCompensationAlphaLayout` 现已恢复 `initMask` 中 render-height 非零的
路径，生成六组普通 C++ float 向量：主区域左右权重、额外区域左右权重、
辅助左右权重。每一对的第二路是第一路的反转。主区域权重可直接赋给
`DjiAiCompensation::vertical_alpha`；横向因子和边缘增益仍需逐帧求解。

额外区域长度按原版 `ceil(fma(height, extent_scale, -height))` 计算。
完整曲线的前段切给额外区域，后续 height 项切给主区域；不能先反转完整
曲线再按相同下标切片。辅助曲线独立使用 0.8、2.7、1/35、extent=1。
本接口不覆盖 render-height 为零、使用预分配 DSP 缓冲区的另一条路径。

原版曲线分配长度与 initMask 切片长度存在不同舍入方式。例如 height=10、
extent=1.1f 时，两者不一致。源码明确返回 unsupported，避免越界或补造
数据；这类几何参数没有被当作有效黄金用例。常用产品比例和所测范围见下。

`research_compensation_layout_oracle.mm` 用明确的原版对象字段、系统 Metal
缓冲区及原生 map 布局直接运行 `initMask`（`0x2f754`）。比较其六个真实输出
buffer 的长度与全部位模式；原版对空额外区域可能返回 nil，按零长度处理。

36 组配置覆盖 1 到 8192 行，以及 1、1.52、2.0001、1.00001 倍扩展，
共 **219,918 个 float，逐位零差异**。黄金哈希保存在
`tests/compensation_layout_golden.hpp`，加入已有离线 alpha 测试。独立二进制
同样只需 libc++、libSystem。该验证不包含图像统计和完整增益求解。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_layout_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation -framework Metal \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_layout_oracle
./build/research_compensation_layout_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/compensation_layout_golden.hpp
```

## 直方图预处理与比较掩码

`collectDjiCompensationHistogram` 现已用本地 Metal 源码替换
`StatisticsHistPreShader`。该阶段是新版 `Compensator::statHistInfo`
（宿主 `0x3127c`，pipeline 成员 `+0x6670`）的首个 GPU pass。
正式实现只用系统 Metal 编译 `compensation_histogram_metal.inc`。

输入是两张已经准备好的 DSP 尺寸 RGBA8/BGRA8 图像及 masked/valid 阈值。
输出包括两路逐列有效高度、每列灰度和计数、左右各 24 档直方图、匹配像素
计数，以及 RGBA/BGRA 比较掩码。RGB 灰度使用原版 0.2126/0.7152/0.0722。
图像输入先由 texture2d<half> 读取，不能替换成直接 float 读取后再运算。

先用 alpha > half(0.99) 统计两路高度，依据计数确定统计区间；区间中以
alpha >= half(0.99) 判断有效性。阈值由重叠比例与两项传入阈值进行 half
运算得到。比较掩码还按 RGB 最大差、亮度比和相对色差筛选，其中 epsilon
保留原始 `0.00100040435791015625f`。区间外或单眼无效写全零；双眼有效
但比较不通过写黑色且 alpha=1，不能与全零混为一类。

`research_compensation_histogram_oracle.mm` 验证原版 metallib SHA-256 后直接
运行原始内核，与本地输出的每个字节/整数/float 位模式比较，通过后才写入
`compensation_histogram_golden.hpp`。36 组配置覆盖 257×46、113×96、960×768，
两种格式、全有效/无效、变化边界、251..255 alpha 边界和相同图像。
**36,477,600 个比较图字节和 877,800 个统计值，零差异**。

离线回归并入 `panostitchkit_ai_warp_tests`，同时检查输入与行填充未改变、
拒绝非有限阈值以及进程未加载 DJI 私有运行库。该 pass 不等同于完整统计
管线：DSP 缩放、直方图归约、边界/颜色统计和后续增益求解仍需恢复。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_histogram_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation -framework Metal \
  -o build/research_compensation_histogram_oracle
./build/research_compensation_histogram_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  tests/compensation_histogram_golden.hpp
```

## CPU 归约及 GPU→CPU 连接

`reduceDjiCompensationHistogram` 现已恢复 `statHistInfo` 中提交 GPU 之后的
CPU 部分（`0x31404..0x31588`），源码为 `compensation_histogram.cpp`。
每列灰度均值保持 `(sum*255)/(count+0.00001f)` 的 float 运算次序，并输出
左/右两条曲线及各自反转副本。两路直方图分别清零为 64×24 个 int，列块宽
为 `max(width/64,1)`；列映射到 `min(column/block_width,63)` 后逐档累加。
因此余列归入最后一块，不能替换为按比例均分的分块算法。

新增 `research_compensation_statistics_oracle.mm`，在锁定 DualStitcher 和
metallib 指纹及 `statHistInfo` 导出地址（`0x3127c`）后，构造明确字段的宿主
与系统 Metal 命令上下文，直接运行原版完整方法：原始 GPU 预处理、原始
CommitWait 和原始 CPU 归约。参考调用的 EdgeCompensator 回调为空；此验证
只覆盖直方图统计自身，不声称覆盖边缘补偿回调的输出或完整 Compensator。

本地路径按 `collectDjiCompensationHistogram` → `reduceDjiCompensationHistogram`
连接，与原版六组归约输出逐元素比较。54 组输入覆盖宽度
1/63/64/65/127/128/129/257/960、两种像素格式和有效性边界。
**43,056 个 gray float 和 165,888 个 histogram int，零差异**。
黄金哈希保存在 `compensation_statistics_golden.hpp`，离线测试同时验证
归约不修改中间输入，以及无效尺寸、负直方图计数和非有限统计值被拒绝。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_statistics_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation -framework Metal \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_statistics_oracle
./build/research_compensation_statistics_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  tests/compensation_statistics_golden.hpp
```

下一步仍需恢复边界、灰度/颜色统计的其余 pass，逐帧增益求解与历史处理；
已完成的统计连接尚未替换 OQ101 全景入口中的完整私有补偿器。

## 边界搜索前的双向曲线平滑

`filterDjiCompensationGrayCurves` 恢复新版 `Compensator::filterCurve`
（`0x2fe80..0x2ff58`）。`searchBoundary` 在开始搜索之前，对左右各一对
正向/反向曲线调用该函数，系数来自宿主 `+0x188`，本地接口显式接收系数。

每条曲线按列顺序原位递归：第一项以末项为前一项，其余使用已经更新的
前一项；更新为 `fma(alpha, previous-current, current)`。两路递归完成后，
正向曲线写入 `(forward[i]+reverse[width-1-i])*0.5f`；反向缓冲区保留递归
状态，不能再将其覆盖成最终正向曲线的反转。该行为与 alpha 初始化函数的
双向平滑不同，不能复用初始化函数的 double 合并运算。

`research_compensation_curve_oracle.mm` 经 DualStitcher 指纹及函数地址验证，
用提供 contents 的 Objective-C 缓冲区直接调用原版函数。48 组输入覆盖
1/2/3/64/65/257/960/8192 列、0/1/0.1/0.8/0.5/0.9999 系数及常量、交替和
非整数曲线。四个输出向量共 **229,056 个 float，逐位零差异**。

`panostitchkit_compensation_curve_tests` 验证完整黄金哈希、直方图不被修改，
以及无效参数在任何写入前被拒绝。源码和测试可独立编译，运行仅链接
libc++ 与 libSystem，无需 DJI 或 Metal。边界峰值排序与抑制、分块端点更新、
有效区域判断尚未迁移；本阶段不代表 searchBoundary 整体已完成。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_curve_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_curve_oracle
./build/research_compensation_curve_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/compensation_curve_golden.hpp
```

## 根据峰值调整统计分块

`adjustDjiCompensationBlocks` 已恢复 `updateIdxEndBuf`（`0x2ff74..0x30278`），
输入为图像宽度、基础块宽、既有中心坐标和已排序峰值。正式计算为普通 C++，
输出端点、中心、峰值分组和逐列分块索引，不读取私有对象。

先恢复等宽端点，最后一个端点为图像宽度。每个峰值映射到候选端点，距离
更近才替换，等距离保留先遇到的候选；再把非末端点限制到原版半块宽区间。
中心在端点顺序更新过程中计算，首块的前端点通过取模处理环接。最后一个
中心保留输入状态；没有峰值时所有中心保持输入状态。峰值分组的末组回绕
到首组标签，逐列分块索引则按最终端点填充。不能用重新均分替代这些步骤。

`research_compensation_blocks_oracle.mm` 指纹验证后直接调用原始方法，使用
明确的宿主字段和可读取内容的缓冲区。48 组配置覆盖 1 到 8192 列、奇偶块宽、
空峰值、单峰、首尾峰、密集峰、等距候选与重复峰；四类输出共
**66,450 个整数，零差异**。离线黄金数据并入 `panostitchkit_compensation_curve_tests`，
同时检查无效几何、未排序峰值及越界峰值。独立 C++ 测试通过。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_blocks_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_blocks_oracle
./build/research_compensation_blocks_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/compensation_blocks_golden.hpp
```

峰值提取及有效区域判断尚未恢复，因此本接口要求显式峰值，不能宣称整个
searchBoundary 或完整补偿链已经脱离私有 Host。

## 有效区域判断

`evaluateDjiCompensationAreas` 已恢复 `searchValidArea`（`0x30efc..0x31278`）。
输入为 DSP 高度、预处理得到的两路有效计数/匹配计数，以及调整后的分块
端点。输出对应原始 `+0x3b8/+0x3d0/+0x3e8` 三组标记和
`+0x400/+0x418` 的不匹配比例、覆盖率。

逐列重叠高度为 `clamp(left+right-height,0,height)`；块内统计重叠达 70%
的列比例及匹配损失。保留原版不同位置的 float/double epsilon 和阈值。
特别是原版 mismatch 与 coverage 累积器跨块保留前一块归一化后的值，
不能改成各块重新清零。邻居清理先将首末区域禁用，再顺序更新区域标记，
因此后一个区域会看到前一个区域的更新结果，不能并行套用一次原始掩码。

`research_compensation_areas_oracle.mm` 锁定原版指纹和导出地址后，直接调用
该函数，并逐元素比较三个整数向量及两个 float 向量。48 组配置覆盖
1 到 8192 列、不同 DSP 高度、满覆盖/零覆盖、部分匹配及变化的计数。
**8,064 个整数和 5,376 个 float（合计 13,440 个值），零差异**。
黄金数据写入 `compensation_areas_golden.hpp`，离线与独立 C++ 测试通过。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_areas_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_areas_oracle
./build/research_compensation_areas_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/compensation_areas_golden.hpp
```

峰值提取仍待恢复，searchBoundary 尚未完全连接；颜色统计、增益求解、
边缘补偿及最终全景链仍有未迁移部分。

## 完整边界搜索连接

`searchDjiCompensationBoundary` 现已连接 `searchBoundary`（`0x30bd4`）的完整
计算顺序：左右曲线平滑、左图差分峰值筛选、统计分块调整、有效区域判断。
输入为逐列计数、灰度曲线及已有中心状态；输出包含更新后的四条曲线、峰值、
全部分块结果和区域结果。输入不被修改，调用方可以在成功后提交新状态。

峰值候选是左图相邻列绝对差大于 `0.699999988079071f` 的位置，记录左列
索引。按强度降序排列，比较器没有位置 tie-breaker；选中候选后抑制左右
block_width 范围（含端点），最后按坐标排序选中峰值。当前 libc++ 排序与
原版的等强度候选顺序已由专门用例验证，未擅自改成稳定排序或坐标优先。

`research_compensation_boundary_oracle.mm` 直接运行原始完整 searchBoundary，
没有跳过平滑、分块或有效区域步骤。原版和本地比较所有曲线状态、峰值、
端点、中心、分组、逐列归属和区域统计的完整哈希。
80 组输入覆盖 1/24/25/63/64/65/129/257/960/8192 列，常量、交替、重复斜坡、
非整数曲线、0.7 阈值及其相邻浮点值、稀疏脉冲，以及多个平滑系数。
共 **424,399 个输入派生的中间结果与输出值，零差异**。

离线黄金数据保存在 `compensation_boundary_golden.hpp`，已并入曲线测试；
独立 C++ 测试同样通过。此验证覆盖完整边界搜索，尚不包括生成输入曲线的
DSP 图像准备、其余灰度/颜色统计、增益求解和完整全景入口。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_compensation_boundary_oracle.mm \
  build/cmake-eis-rotation/libpanostitchkit.a -framework Foundation \
  -Wl,-rpath,'/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_compensation_boundary_oracle
./build/research_compensation_boundary_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  tests/compensation_boundary_golden.hpp
```


## 完整灰度统计：statGrayInfo

`calculateDjiCompensationGrayStatistics` 在普通 C++ 中恢复新版
`Compensator::statGrayInfo`（`0x30298..0x30bd0`）。输入是已平滑的列灰度、
固定 64 × 24 直方图、当前分块与有效区域统计、调用前的分块均值和 spread 阈值。
阈值由调用方显式提供，未猜测构造器配置。

- 首尾块向外扩展 `block_width / 3`，按列宽环绕取样。每个块从调用前的均值
  开始累加，依次除以扩展长度、夹到 0..255、除以 255。
- 直方图按原顺序求和归一化；余弦相似度以显式 float FMA 累积，最后加
  double `1e-5` 再转回 float。保留三桶峰值搜索的更新阈值和外围加权散布。
- 保留相似度修正、有效标记恢复及 0..4 分类的原分支顺序；例如 double
  `0.9` 与 float `0.9f` 并不互换。分类 4 仅在自身及环绕两邻居均为 4 时保留。
- 返回均值、归一化直方图、相似度、峰质量、散布、最终分类以及 1,792 字节
  元数据布局。未使用的元数据槽初始化为零；原函数只写当前块对应的槽。

`tools/research_compensation_gray_oracle.mm` 校验新版 DualStitcher SHA-256 和
函数锚点后，直接调用原始 CPU 函数；缓冲区仅提供 `contents`，无需 GPU。
640 组配置覆盖宽度 1..8192、零/均匀/单峰/错位/随机直方图、非零历史均值、
阈值附近的区域统计、亮度比例、全部五种分类及分类 4 的连续与孤立分块。
**2,004,352 个输出值逐位一致**，分类 0..4 分别出现
12,066 / 10,498 / 5,457 / 2,352 / 1,435 次。

原始输出哈希保存在 `tests/compensation_gray_golden.hpp`；
`panostitchkit_compensation_curve_tests` 回归验证这些输出及非法输入、输入状态保护。
独立构建只编译 `src/compensation_histogram.cpp` 和测试，链接系统 libc++/libSystem，
运行时同时检查没有加载 DJI 私有库。此项是灰度统计验证，不是完整补偿器或全景验收。


## 颜色统计：statColorInfo

`collectDjiCompensationColorStatistics` 恢复新版 `statColorInfo` 的调度与
`StatisticsYCrCbInfoShader`。Metal 源码在 `src/compensation_color_metal.inc`，
与现有源码一起通过系统 Metal 编译；SDK 不读取 DJI metallib。
当前输入范围是同尺寸 RGBA8/BGRA8 双图、比较掩码、有效高度、灰度元数据和列到块映射。

- 每列仅扫描 `[height-right_valid, left_valid)`；双眼内部统计另外排除两端各 4 行。
- 图像以 float 纹理读取，alpha 与转换为 float 的 `half(0.99)` 比较。
  这与直方图预处理的 half 纹理读取不同。
- 比较掩码红通道大于 0.5 时接受像素；否则由峰质量、相似度、均值差、
  覆盖率和分类共同决定是否接受。分类 4 禁止这条补充接受路径。
- RGB → Y/Cr/Cb 使用原系数与运算顺序。每行把 float 色彩值与上一次 half
  累加值相加，再舍入到 half；最终扩展为 float 输出。计数以 float 累加后转 int。
- 每个输出包含四个宽度平面：左全部、左内部、右内部、右全部。输出顺序和
  原始缓冲区 0..3 的 counts / Y / Cr / Cb 一致。

`tools/research_compensation_color_oracle.mm` 同时锁定新版 DualStitcher 和
metallib 的 SHA-256，直接调用 `Compensator::statColorInfo`（`0x316bc`）。
原始函数负责绑定三张纹理、八个缓冲区和线程调度，输出与源码全量比较。
192 组输入覆盖高 1/7/8/9/96/384/2048/8192、RGBA/BGRA、无重叠、
单眼无效、alpha 251..255、掩码 127/128、所有分类以及各个接受阈值。
**534,528 个计数和浮点值逐位一致**。

另有 24 组由源码直方图 → 归约 → 边界搜索 → 灰度统计生成颜色统计输入，
与原始 `statColorInfo` 的 **164,096 个输出值逐位一致**。这里的原版对照覆盖
颜色统计端；上游各阶段已有各自原版对照，尚未声称完整 Compensator::calc 对照通过。
组合测试显式配置非空分块：65 列配置 64 块时，原版边界调整会产生相同相邻端点，
当前灰度接口仍拒绝空块。该退化尺寸链未标记为已支持。

黄金哈希在 `tests/compensation_color_golden.hpp`；现有 AI warp 测试包括上述
216 组输出、非法输入和输入不变检查，并检查进程未加载 DJI 私有库。
增益调整/求解、EdgeCompensator、DSP 图像准备、完整 HighPrecision/NN 全景与增稳
连接仍待恢复。


## 增益求解参数调整：adjustGainFactors

`adjustDjiCompensationGainFactors` 在 `src/compensation_gains.cpp` 中恢复新版
`Compensator::adjustGainFactors`（`0x31840..0x31b60`）。它产生 Y/Cr/Cb 三对
求解参数，供后续 `calcGains` 使用；这些数值不是最终图像增益。

默认参数来自构造器 `0x2c6a4..0x2c6d4` 加载的数据段：

| 通道 | baseline 两值 | peak 两值 | spread 两值 |
| --- | --- | --- | --- |
| Y | 0.1 / 120 | 12.5 / 80 | 0.01 / 150 |
| Cr | 0.1 / 120 | 1.2 / 100 | 0.1 / 130 |
| Cb | 0.1 / 120 | 1.5 / 100 | 0.1 / 130 |

peak_threshold = float 0.6、spread_threshold = float 0.35。接口允许调用者
显式传入产品配置，默认值只表示已核对的构造器初值。

- 分类从元数据的 0x600 平面复制，保留原始 0..4 值；不使用冗余 classes 向量。
- 分类 2、峰质量不足或散布过大时直接返回 baseline。阈值判断先作 float 差值，
  再转 double 与 `1e-5` 比较；有效重叠和无效重叠使用不同的散布判断。
- 插值权重包括 `(similarity-0.45f)/0.45f`、归一化峰质量以及
  `powf(clamped_spread/spread_threshold,0.8f)`。保留显式 float FMA 和最后乘法。
- 无有效重叠的插值路径另外给散布权重加 0.3 并夹限，最终参数乘 0.8；
  baseline 回退路径没有这个缩放。

`tools/research_compensation_gain_factors_oracle.mm` 锁定新版 SHA-256 和函数锚点，
直接调用原始 CPU 函数，并将默认配置的全部 20 个 float 与映射数据段
`0xf8b40..0xf8b8c` 逐字节核对。512 组配置覆盖 1..64 块、所有分类、
有效/无效重叠、自定义参数、阈值两侧相邻浮点数及插值夹限，
**83,776 个输出值逐位一致**。优化构建与地址/未定义行为检查构建生成的黄金文件相同。

`panostitchkit_compensation_gains_tests` 使用固化的原版黄金哈希验证输出、
元数据分类来源、输入不变和非法参数。独立构建仅链接系统 libc++/libSystem，
运行时检查没有加载 DJI 私有库。CMake 和 Make 均已登记新源码与测试。

同次核对确认原版构造器的统计布局默认是 **64 块、1920 列**（`0xf8aa0`）。
上一节的 65 列/64 块空块问题是显式自定义退化几何，仍未扩展灰度接口支持范围。
后续核心工作是 `calcGains`、增益后处理与整条补偿器连接。


## 完整分块增益求解：calcGains

`calculateDjiCompensationGains` 在 `src/compensation_gains.cpp` 中恢复新版
`Compensator::calcGains`（`0x31b64..0x32e48`）的完整控制流。输入为颜色统计、
灰度统计、分块范围、有效区域、六组求解参数及调用前的六组增益；输出包含
左 Y/Cr/Cb、右 Y/Cr/Cb 分块增益及更新后的分类。

- 对四个统计平面逐列归约，先乘 100 再除以计数。零计数对应零均值；
  后续需要归一化时再除以 100，保留两次舍入。
- 根据每块左右灰度的立方根和亮度范围计算 Y 增益上下限；分别解三组
  2 × 2 方程，保留原始 FMA、乘法和除法顺序。零行列式回退增益 1。
- 继续执行相似度加权修正、高峰值亮度修正、色度均值修正、亮度比例导致的
  增益收缩/重新分类、无效重叠与弱统计约束，以及最终色度禁用规则。
- 分类 0 直接输出六个 1；分类 4 跳过常规方程，需要调用前的增益值。
  原版 Y 上下限寄存器在块之间保留，分类 4 使用最近一次计算的范围；首块
  的初始范围为 0.94/1.05。源码显式保留这一块间状态。
- 高峰值权重分母为原二进制中的 **0.19999998807907104f**，不能替换为 0.2f。
  灰度比例、分类及各个阈值也按原版 float/double 比较方式处理。

默认弱统计约束分别为：无效区域 Y 0.75..1.2、色度 0.975..1.025；
弱有效统计 Y 0.97..1.025、色度 0.985..1.015。研究工具直接核对构造器加载的
数据段 `0xf8b98` 和 `0xf8a98`，接口也允许显式传入其他产品参数。

`tools/research_compensation_gain_solver_oracle.mm` 校验新版 SHA-256/函数锚点，
调用原始完整 `calcGains`，比较全部六组增益及分类。768 组配置覆盖 1..64 块、
分类 0..4、非单位历史增益、零计数、零行列式、部分平面为空、高亮近色、
弱统计及多个亮度比例。**125,664 个输出值逐位一致**。
黄金文件是 `tests/compensation_gain_solver_golden.hpp`，独立回归测试仅链接
系统 libc++/libSystem，包含输入状态保护和非法参数检查。

该函数完成分块增益求解，尚未包括后续 `postProcessGains`、列增益插值、
缓冲区刷新和整条 `Compensator::calc` 连接。完整无 DJI App 的 HighPrecision/NN
全景拼接与增稳仍待最终整链验证。


## 后处理前两步：无效分块插值与异常增益处理

新版 `postProcessGains`（`0x3589c`）的顺序为：
`interpolateInvalidGains` → `deleteOutliers` → `smoothTemporalYchannel` →
`smoothBlockYchannel` → `extendGains` → `smoothExtendedGains`。
本节恢复前两步，源码位于 `src/compensation_postprocess.cpp`。

`interpolateDjiCompensationInvalidGains` 对应完整 `interpolateInvalidGains`
（`0x34f88..0x35898`）：

- 沿分块环寻找分类 1 且 initial_flags 非零的左右可靠邻居；使用中心距离以及
  各眼直方图的相似度修正权重。相似度包括余弦值、三桶峰位置/质量修正、
  两次 double epsilon 加法以及 0.75 下限。
- 分类 0 替换 Y 增益，分类 2/3/4 按各自权重融合；色度增益和分类保持原值。
- 失配率大于 float 0.8 时更新块均值。原版右眼更新读取左眼邻居均值，并减去
  刚更新的当前左眼均值；源码保留这一行为。
- 最后按原顺序修复首尾 Y 增益。两块输入的第二次写入会读到第一次更新的值；
  单块输入因原函数会越界读取块 1/n-2，当前接口明确拒绝。

`removeDjiCompensationGainOutliers` 对应完整 `deleteOutliers`
（`0x3465c..0x34f08`）：

- 以处理前六组增益的快照计算环形邻域。有效重叠使用左右各 4 块，无效重叠各 6 块；
  因原索引只加一次块数，接口拒绝块数小于相应半径的输入。
- 按原顺序计算均值和方差，平方与累加不合并成 FMA。Y 使用左右标准差共同
  确定约束宽度；色度使用固定半宽，并进一步向增益 1 收缩。
- 仅处理分类非零且超出邻域约束、离 1 更远的增益。修改输出时不改变后续
  邻域快照，保留原版 0.9/0.98 融合强度及非十进制整值常量。

两个研究工具直接调用锁定新版的完整原函数：插值 512 组、**110,016 个值**；
异常处理 512 组、**101,696 个值**，均逐位一致。额外把两步按原顺序连续调用，
320 组、**104,832 个增益/分类/均值结果**与源码串联逐位一致。

黄金哈希分别保存在 `tests/compensation_gain_interpolation_golden.hpp` 和
`tests/compensation_gain_outliers_golden.hpp`。`panostitchkit_compensation_postprocess_tests`
覆盖两步独立与串联输出、输入不变、色度/分类保持及非法参数；独立编译只链接
系统 libc++/libSystem，测试检查未加载 DJI 私有库。

时间平滑、块平滑、列增益扩展/平滑及完整 `postProcessGains` 尚未恢复完成，
不能把前两步的串联对照视为整个补偿器或全景链路验收。

## 时间增益平滑

`smoothDjiCompensationTemporalGains` 对应新版 `smoothTemporalYchannel`
（`0x3390c..0x33f24`），实现位于 `src/compensation_postprocess.cpp`。
历史增益与历史直方图均由调用方显式传入，此步骤不更新历史状态。

- 首帧标志直接跳过该步骤，允许历史为空；原函数不在这里清除此标志。
- 历史匹配只扫描前一块和当前块，按左右眼相似度之和选择，平局保留先扫描的块。
  保留 24 桶余弦相似度、三桶峰值修正、float 累加和 double epsilon。
- 任一眼的最佳相似度低于 0.5 时，两眼 Y 与同位置历史增益各混合一半，色度保持不变。
- 匹配成功时，Y 的历史权重使用构造器默认 0.7，按重叠有效性设置 0.2/0.5 下限。
  色度默认系数为 0.4，历史权重上限 0.35。
- 用当前帧选中块及其相邻块的峰值质量比较 0.8；跨过阈值时 Y 权重至多 0.7、色度权重为零。
  混合使用显式 float fma，分类保持不变。

研究工具 `tools/research_compensation_gain_temporal_oracle.mm` 验证参考库 SHA-256 后
调用原函数。768 组输入、126,336 个输出值逐位一致，覆盖 1/2/3/7/16/32/63/64 块、
首帧、环绕、匹配并列、错位、单眼弱匹配、零直方图、峰值阈值和不同权重。
固定黄金值进入 `panostitchkit_compensation_postprocess_tests`；另外验证输入状态不可变、
无效参数拒绝、并列匹配选择和弱匹配的历史索引。
独立源码测试仅链接 libc++/libSystem，AddressSanitizer 与 UndefinedBehaviorSanitizer 通过。

`refreshBuffers` 的历史刷新属于另一个步骤，仍需恢复并验证；不能直接把当前直方图
覆盖到历史并视为原版多帧行为。空间平滑、列增益及完整拼接连接仍待完成。

## 历史刷新与多帧验证

`refreshDjiCompensationHistory` 对应新版 `refreshBuffers`（`0x2f550..0x2f750`），
位于 `src/compensation_postprocess.cpp`，状态由 `DjiCompensationHistory` 显式持有。

- 直接保存六路增益、分类和相似度。原版把当前分类写入 `+0x3e8`，不是布尔化。
- 首帧复制当前历史均值与归一化直方图；此函数也不改变首帧标志。
- 后续帧的每个历史直方图桶使用 `float(fma(double(old-current),0.75,double(current)))`。
  减法先以 float 完成，混合为 double fma。
- 历史均值使用 double 常量 0.8（由 `0xf8aa8` 核对）。均值更新在 24 桶循环内，
  每块连续执行 24 次，保留每次 float 舍入，不能替换为一次平滑或一个合并系数。
- 清零当前归一化直方图与整数直方图的前 `block_count*24` 个桶；整数直方图
  固定 64 块，未使用的后缀保持不变。当前均值、当前相似度和当前增益保持不变。
- 接口先完成参数验证再更新，非法状态不会产生部分写入。首帧允许空历史。

`tools/research_compensation_history_oracle.mm` 锁定同一新版指纹并调用原函数。
768 组独立刷新共 4,272,384 个状态与清零输出值逐位一致；另外 128 条六帧序列
按「时间平滑 → 历史刷新」传递状态，另 4,272,384 个值逐位一致。
对照同时检查未使用直方图后缀，黄金值由普通 C++ 测试离线复验。
源码独立链接测试、ASan/UBSan、补偿相关回归通过。

这里的连续帧验证只覆盖时间平滑与历史刷新这两个原函数。完整原版后处理仍在
时间平滑之后、刷新之前执行空间平滑和列增益生成；这些步骤及真实图像整链仍待恢复。

## 分块空间平滑

`smoothDjiCompensationSpatialGains` 对应新版 `smoothBlockYchannel`
（`0x33f74..0x345ac`），实现位于 `src/compensation_postprocess.cpp`。
返回六路分块增益及左右眼均值，输入快照保持不变。

- 左右眼分别使用原始均值求相邻亮度比：`min/(max+1e-4f)`。
  同峰组的基础系数为 0.75，否则 0.85，再乘亮度比生成并夹到 0.5..1 的系数。
- 原始均值仅用于权重，实际 Y 与均值在各自的方向缓存上递归更新。
  正向从末块开始，共 n+1 次；反向从块 1 开始，共 n+2 次，均按环形索引访问。
- 两个方向以 float 加法后乘 0.5 合并。首尾 Y 再以块 1 与 n-2 的 0.65/0.35
  权重修复；首尾均值与该插值结果再各混合一半。保留 n=2 的顺序写入效果。
- 首尾 Cr/Cb 增益设为 1，内部色度与分类不变。混合使用显式 float fma。
- 原版末尾访问块 1 与 n-2，因此接口拒绝少于两块的输入。

`tools/research_compensation_gain_spatial_oracle.mm` 锁定参考库指纹后调用完整原函数。
768 组输入、165,024 个增益/均值/分类输出逐位一致，覆盖 2/3/4/7/16/32/63/64 块、
峰组变化、黑场、恒定/渐变亮度、跳变、低亮度和单块亮峰。
离线黄金测试、ASan/UBSan、系统库独立链接和补偿回归通过。

分块空间平滑已经完成；列增益生成、列级平滑以及完整原版后处理的串联仍待完成。

## 列增益生成

`extendDjiCompensationGains` 对应新版 `extendGains`（`0x32e4c..0x33240`），
实现位于 `src/compensation_postprocess.cpp`。返回渲染分辨率及可选 DSP 分辨率的
四份 float4 列缓冲，顺序为左、右、左副本、右副本；每列为 Y/Cr/Cb 增益及灰度。
副本供后续双向列滤波使用。

- 渲染分块边界用 float 的 `render_width/dsp_width` 缩放后向零截断，末块强制结束于
  输出宽度。允许零长度块，保留原版小宽度、多分块时的跳过行为。
- 渲染列位置为 `fma(dsp_width/render_width,x+0.5,-0.5)`，夹到合法坐标后向下取整。
  后一个采样点环绕；灰度插值为 `fma(1-fraction,current,fraction*next)`，不能改写成
  先相减的插值公式。再除 255 并与分块均值混合。
- 渲染首两块和末两块的灰度权重为 0.1，其余为 0.75；DSP 只在首块和末块使用
  0.1，其余为 0.6。DSP 直接读取列灰度，不做缩放采样。
- 原始分块 Y/Cr/Cb 增益复制到对应列；同一眼两份输出在此步骤完全相同。

`tools/research_compensation_gain_columns_oracle.mm` 验证新版指纹后调用完整原函数。
512 组输入、48,108,864 个输出 float 逐位一致，覆盖 DSP 宽度 1..16384、
渲染降采样/升采样/等宽、1..64 分块、空分块、恒定/渐变/交替/随机灰度，以及 DSP 开关。
原版输出预填哨兵值，验证所有应写列均被实际写入。黄金回归、ASan/UBSan 和仅链接
系统库的独立测试通过。列级平滑及完整后处理串联仍待完成。

## 列级平滑与平面参数导出

`smoothDjiCompensationColumnGains` 对应新版 `smoothExtendedGains`
（`0x33244..0x33908`），位于 `src/compensation_postprocess.cpp`。
返回原四缓冲的更新状态及六路平面增益、两路平面灰度。

- 分别在前两份缓冲正向递归、后两份缓冲反向递归；按分块边界访问，逐列邻接环绕。
  同方向的邻接块重叠标志、分类和峰组都相同才使用同组权重，否则使用异组权重。
- 当前块和该方向邻块的覆盖率均至少为 0.01 才执行滤波；保留阈值的 float 表示。
- 权重来自原构造器 `0x2cb58..0x2cbc8`：令 `s=width*0.0078125f`，同组权重为
  `expf(-1.8971199989318848f/max(s,20))`，异组为
  `expf(-1.6094379425048828f/max(s,25))`。渲染和 DSP 分别按各自宽度计算。
  两个负常量由当前 Mach-O 的 `0xf8c7c/0xf8c80` 数据核对。
- 四个分量都以 float fma 递归。两方向相加乘 0.5 后写回前两份缓冲，反向缓冲保留
  反向结果；不会把平均结果重新复制回反向缓冲。
- 渲染输出另外拆成六路 Y/Cr/Cb 增益和两路灰度。原对象 `+0x4` 参数（接口 extent）
  大于 1 才导出实际平面增益，否则六路平面增益均为 1。交错缓冲不受这个导出条件影响。
  DSP 路径不导出这些平面数组。

`tools/research_compensation_gain_column_smoothing_oracle.mm` 锁定新版指纹后调用原函数。
512 组输入、64,419,840 个输出值逐位一致，覆盖不同宽度/分块/方向缓冲、覆盖率阈值、
一致与不同块标记、DSP 开关以及 extent=1 两侧。黄金回归、ASan/UBSan 和系统库独立链接通过。
这些验证针对单独原函数；完整六步 `postProcessGains` 串联仍需对照验证。

## 完整增益后处理串联

`postprocessDjiCompensationGains` 对应新版完整 `postProcessGains`
（`0x3589c..0x358dc`），依次执行无效块插值、异常增益处理、时间平滑、
分块空间平滑、列增益生成和列级平滑。返回更新后的分块增益、均值、全部列缓冲
以及平面导出参数，保持输入和历史状态不变。原版在此函数返回后另行刷新历史，
本接口也不把刷新混入这六步。

完整对照修正了两个单步骤测试没有暴露的接口限制：

- 无效块插值的右眼均值使用左眼邻居并读更新后的左均值，可能产生负的中间均值。
  后续空间平滑、列灰度和历史均值因此接受有限的有符号值；不能把它们当作
  原始图像像素或归一化直方图而拒绝负数。NaN/Infinity 仍拒绝。
- `refreshBuffers` 将分类写入 `+0x3e8`；插值只检查该标记是否非零，因此
  `initial_flags` 的有效域应包含 0..4，而非仅 0/1。未把分类值布尔化或改动原算法。

`tools/research_compensation_postprocess_oracle.mm` 锁定新版指纹，直接调用完整原函数，
而非在参考侧手动拼接六个函数。320 组输入、23,524,912 个输出值逐位一致，覆盖
7/16/32/63/64 块、首帧与历史帧、六路历史增益、各分类和历史分类标记、不同直方图、
DSP 开关、渲染缩放和两种平面导出路径。
负中间均值用独立断言保留覆盖；完整输出进入离线黄金回归。
系统库独立链接、ASan/UBSan、补偿相关回归通过。

该完整函数的验证尚不等于完整补偿器验证。DSP 准备、统计与求解的整体状态传递、
边缘补偿、HighPrecision 和真实全景拼接/增稳整链仍待完成。

## 求解、后处理与历史刷新 CPU 阶段

新增 `src/compensation_frame.cpp`，入口 `solveDjiCompensationFrame`，连接
`adjustGainFactors → calcGains → postProcessGains → refreshBuffers`。
这是原版 `calc` 提交颜色统计并等待 GPU 后执行的连续 CPU 阶段，使用新版构造器默认配置。
返回参数调整结果、完整后处理结果、历史状态及刷新后的统计缓冲。
所有输入保持不变；当前均值先接收后处理结果再执行历史刷新，避免刷新使用旧均值。
首帧也需要已初始化的前次增益，与原对象进入 calc 前已有增益数组的布局对应。

`tools/research_compensation_frame_oracle.mm` 锁定新版指纹，在同一个参考对象上按原顺序
调用四个原函数；捕获全部列/平面输出、分块增益、均值、参数调整结果、历史数组和
清零后的直方图。320 组独立输入及 80 条四帧序列，共 24,530,608 个输出值逐位一致。
序列将上一帧历史增益、历史直方图、历史均值和分类传入下一帧，覆盖 7/16/31/63/64 块、
首帧、无有效颜色计数、多种统计分类与渲染/DSP 输出组合。
时间平滑的峰质量校验同步放宽到与其他统计接口相同的有限 0..2 范围，避免拒绝
略高于 1 的浮点统计输入；计算逻辑及阈值未改变。

`panostitchkit_compensation_frame_tests` 离线检查所有黄金值、输入不可变、最终增益进入
历史状态以及错误参数。CMake、Makefile 已注册新源码和测试；独立测试仅链接
libc++/libSystem，ASan/UBSan 与五个补偿回归测试通过。

这些序列从已提供的灰度/颜色统计开始，不包含图像统计生成，因此不能视为完整 calc
或全景验证。DSP 图像准备、完整图像统计状态连接、边缘补偿、HighPrecision 以及真实
全景拼接与增稳整链仍待完成。

## 从准备好的 DSP 图像连接统计与求解

`analyzeDjiCompensationImages` 位于 `src/compensation_images.cpp`，接入
直方图采集/归约、边界搜索、灰度统计、颜色统计以及 `solveDjiCompensationFrame`。
输入为已准备好的 DSP 图像，配置与状态显式传入；不负责原始鱼眼投影、DSP 缩放或裁剪。
返回本帧输出和下一帧状态，失败不会部分更新输入状态。

状态中的 `current_means` 对应原对象 `+0x498/+0x4b0`，用于下一帧灰度统计的初始累加值；
`history.means` 对应 `+0x4c8/+0x4e0`，用于历史刷新。这两者不能合并。
分块中心由边界搜索结果传到下一帧；完成本次分析后首帧标志清除。
`searchValidArea` 会重建当前分类和初始标记，因此入口使用本帧边界搜索返回的 areas，
不把上一帧分类覆盖到本帧边界结果上。

检查新版 `initCalcVairables`（`0x2e3e0`）确认其六路当前增益与历史增益初始化为零，
当前/历史分类初值为 1，中心为 `i*block_width+block_width/2`；这部分依据为反汇编，
尚未对整个原构造器建立动态初始化对照。新接口不隐式猜测或加载私有初始化器。

灰度统计接收的前次当前均值可能有符号，校验已允许有限有符号值；新增负均值输入
到原 `statGrayInfo` 对照，640 组、2,004,352 个值仍逐位一致，全部分类覆盖保持不变。

`research_compensation_images_oracle.mm` 使用源码图像统计生成参考输入，再调用原版连续
CPU 阶段，与新图像入口比较。四条四帧序列、797,184 个 CPU 输出值逐位一致，覆盖
257/960 列、RGBA/BGRA、首帧及多帧状态。黄金离线测试不加载私有库；CPU/图像连接代码
和 Metal 包装经 ASan/UBSan 检查，七个补偿/图像回归通过。

**验证范围限制：** 该新对照不是完整原版图像统计对照。统计各步骤已有独立原函数或
原内核验证，但本次研究工具前半段使用源码统计，原版仅计算后半段 CPU 阶段。
仍需从原版 DSP 准备及完整 calc 取得整链对照，完成边缘补偿、HighPrecision、最终
全景拼接与增稳集成，才能证明整个 SDK 在不安装 DJI Studio 时 1:1 工作。

## 原版图像统计与补偿计算的连续对照

新增 `research_compensation_images_full_oracle.mm` 及研究辅助文件
`compensation_native_image_statistics.inc`。参考侧不再调用任何源码统计实现，
而是在同一个原版统计对象上执行 `statHistInfo → searchBoundary → statGrayInfo → statColorInfo`，
其中直方图和颜色统计调用原版 metallib。随后把原版统计交给原版参数调整、求解、
完整后处理与历史刷新。源码侧直接调用 `analyzeDjiCompensationImages`。
DualStitcher 与 metallib 均校验当前固定 SHA-256。

六条四帧序列覆盖 257/960/1920 列、RGBA/BGRA、64 块和连续状态；其中 1920 列、
64 块为已核对的新版默认 DSP 横向几何。1,867,264 个最终参数与历史/缓冲输出值
逐位一致，下一帧分块中心也直接比对。参考状态由原版结果推进，源码离线回归
独立推进自己的状态，避免每帧重置掩盖差异。

原图像黄金值已升级为此全原版统计来源；旧 `research_compensation_images_oracle.mm`
仅保留此前“源码统计 + 原版 CPU”研究路径。新的黄金测试不加载 DJI 私有库。
研究工具的内存检查、源码图像路径的 ASan/UBSan 和七个补偿/图像回归均通过。

另外修正上一阶段负均值用例的编号：灰度测试每种形状只运行 trial 0..63，
原先新增在 trial 79 的输入未执行。本次改为 trial 63，并加显式负值断言、重新取得
原函数黄金值；640 组、2,004,352 个输出仍逐位一致。该修正完善测试覆盖，未改计算算法。

上述验证仍从**准备好的 DSP 图像**开始，且不包括构造器、DSP 裁剪缩放、
`compensateStitchSeams` 输出图、EdgeCompensator 或原版完整 `calc` 调度。
完整高精度/NN 全景拼接、增稳及不安装 DJI Studio 的 SDK 验收仍未完成。

### 1.2.11 DSP crop and preparation

`prepareDjiCompensationImages` now restores `cropAndResizeToDsp` (VA 0x361cc):
projected seam images are sampled as half textures with normalized linear/clamp
coordinates, `(x + .5) / output_width` and
`(top + roi_height * (y + .5) / output_height) / input_height`.
The two dispatches share an encoder and use 16 × 16 threadgroups. The API returns
both the cropped textures and the images for statistics. It validates a nonempty,
in-bounds ROI and supports RGBA8/BGRA8 at this stage.

Constructor VA 0x2cc08 creates **system** MPSImageGaussianBlur with sigma 1.5 and
edge mode 1 (clamp). `calc` at 0x36478 checks/clears the prefilled flag, skips its
ordinary MPSImageBilinearScale, then runs that blur from +0x28/+0x30 to +0x10/+0x18.
The source preparation uses the same Apple API and parameters. This is not a
translation of Apple's system implementation and introduces no DJI library dependency.

`tools/research_compensation_prepare_oracle.mm` pins both 1.2.11 binary hashes,
invokes the **whole original crop method** on a minimal Metal context, checks its
prefilled flag, and runs the recovered system blur sequence. Across 48 pairs
(1–3840 source columns, 1–1920 destination columns, both formats, full and partial
ROIs including a single row), **68,411,264 bytes** of intermediate/final images
match exactly. The blur is recreated from the constructor/calc disassembly; this
oracle does not invoke the original full `calc` method. Golden hashes are generated
only after full byte comparisons. The normal image test consumes these hashes
without loading the App, DualStitcher, openmcv2 or dInfer, and checks invalid ROIs.

The preparation API can feed `analyzeDjiCompensationImages` through its `statistics`
images. Whole constructor/calc scheduling, EdgeCompensator, high-bit-depth inputs,
final panorama rendering and the complete HighPrecision/NN/stabilization entry
still require work. No whole-SDK 1:1 claim is made by these stage tests.

Validation: seven targeted compensation/AI warp regressions pass. The expanded
source image test also passes ASan/UBSan with `halt_on_error=1`. Its new one-pixel
fixture uses a direct image generator because the older threshold-mask generator
assumed height >= 2; golden outputs were regenerated after correcting that fixture.

### 1.2.11 EdgeCompensator column output

Added `extendDjiEdgeCompensationGains` in `src/edge_compensation.cpp`, separate
from the multiplicative ordinary compensation routines. It ports the native
`extendGains` (0xcc660) and `smoothExtendedGains` (0xcc7b8) in sequence. Inputs
are already solved/postprocessed edge **offsets**, in six-plane order left Y,
right Y, left Cr, right Cr, left Cb, right Cb. This does not yet solve those offsets.

Native layout recovered: block vectors +0x2b8/+0x2e8/+0x318/+0x348/+0x378/+0x3a8;
block ends +0x170, overlap validity +0x1e0, classes +0x1f8; n +0x10c, DSP width
+0x110, render width +0x11c. The expansion creates four float3 buffers at
+0x48/+0x50/+0x58/+0x60 (left/right forward, left/right reverse). Endpoint conversion
uses float(render_width)/float(dsp_width), truncated after multiplication. The last
stored block endpoint is ignored and replaced with render width; empty blocks work.

Constructor 0xc6e88..0xc6ed0 defines span = width * 0.013020833022892475f,
matching-neighbor weight = expf(-2.5902671813964844f / max(span,20)), and other
weight = expf(-2.995732307434082f / max(span,25)). Two neighboring blocks match
only when both overlap-validity and class match. Forward and reverse recursive
passes wrap at the image edge and apply `fma(weight, neighbor-current, current)`
to all three channels. The forward arrays become the arithmetic average of both
passes; reverse arrays retain their reverse-pass state. Unlike ordinary compensation,
there is no coverage skip and no peak-group comparison here.

Six planar exports at +0x18 through +0x40 contain the averaged offsets when host
float +0x0 is greater than 1, and positive zero otherwise. Interleaved arrays remain
computed even when the planar exports are suppressed; the source preserves that
native distinction. Callers must use the buffer layout appropriate to the renderer.

`tools/research_edge_compensation_columns_oracle.mm` pins the 1.2.11 DualStitcher
hash and invokes both whole original methods, comparing intermediate expansion,
all four filtered arrays and six planar outputs before generating golden hashes.
512 cases cover 1/2/7/16/31/63/64 blocks, 1–7680 output columns, up/down scaling,
empty blocks, independently varied overlap/classes, signed offsets, signed zero,
and the exact extent threshold. **28,281,600 floats match bit for bit**.
The standalone source test links only libc++ and libSystem; ASan/UBSan with
halt_on_error passes, as do eight targeted edge/compensation/warp regressions.

Upstream edge work remains: `CmpValidArea` 0xc8b18, `statLightInfo` 0xc8d48,
`searchBoundary`, `statGrayInfo`, `calcGains`, interpolation, outlier removal,
temporal and block smoothing, and history. `postProcessGains` 0xcc5c0 calls those
postprocessing steps before the two now-restored column methods. `finishCpuPhase`
0xcd0cc runs boundary/gray/gain/postprocess/history only if +0xa1 == 1, then clears
+0xfc (first frame) and +0xa1. Full edge and SDK end-to-end completion remain open.

### Edge block outliers and spatial smoothing

`removeDjiEdgeCompensationOutliers` ports `deleteOutliers` (0xcb010), applied
independently to Y/Cr/Cb eye pairs. The original always copies and processes **64**
blocks, regardless of the host block-count field; the public API requires exactly
64 entries. Each block with nonzero class uses immutable original neighbors,
left descending then right ascending, radius 4 when overlap is valid and 5 when
invalid. Mean/variance denominator is fma(radius,2,1e-4); standard deviation gets
+0.02. Bounds are mean ± deviation times 1 or .75; replacement strength is .7 or
.85 respectively. A bound is applied only if it moves the value closer to **1**.
The updated eye pair is zeroed when abs(fma(left+right,.5,-1)) <= .01 or its values
straddle 1. Class zero skips both clipping and this pair test. These comparisons
against 1 are present in the native offset algorithm and intentionally preserved.

`smoothDjiEdgeCompensationBlocks` ports `smoothBlockYchannel` (0xcc130), with
constructor strengths .8 for Y and .35 for chroma. It uses current 64 × 16-bin
histograms embedded at +0x3d8/+0x13d8 and groups at +0x228. Each eye's cosine
starts norm-square accumulators at 1e-5 and dot at zero, uses explicit float FMA,
and returns zero for norms below 1e-4. Minimum eye similarity is raised to .5 if
groups differ. Weight is computed using double `pow(similarity,1.2) * strength`,
then converted to float. Independent forward/reverse arrays each make one ring
pass, with float FMA updates; their sum times .5 is the final result.

Native reverse grouping has a non-symmetric detail: at forward loop index i,
reverse current = 63-i and next = (64-i)%64, but group[next] is compared with
**group[i]**, retained in register w20 from the forward calculation. It does not
compare against group[63-i]. The source preserves this, and asymmetric fixtures
verify it through original-function output.

`research_edge_compensation_blocks_oracle.mm` invokes the two original CPU methods
with pinned 1.2.11 binary hash. 256 outlier cases, 256 spatial cases and 256 cases
composing those two computations produce **294,912 bit-identical floats**.
Outlier fixtures change 33,239 values and zero 24,402 formerly nonzero values;
inputs include signed offsets, values near/across 1, impulses, signed zero,
zero/flat/disjoint/random histograms and asymmetric groups. The composed cases
intentionally omit the intervening native temporal step and do not claim to
represent full `postProcessGains`. The remaining interpolation, temporal/history,
statistics and gain solving still need source restoration.

Validation for the edge block additions: eight targeted regressions pass;
both source test and original-function research harness pass ASan/UBSan with
halt_on_error. Sanitized reference hashes equal optimized reference hashes.
The expanded standalone test still links only libc++ and libSystem.

### Edge history refresh

`refreshDjiEdgeCompensationHistory` now ports the whole `refreshBuffers` method
at 1.2.11 VA 0xc8958. It always processes 64 blocks and 16 bins per block.
The first frame copies the current normalized histograms (+0x3d8/+0x13d8) to
history (+0x23d8/+0x33d8). Subsequent frames compute
`float(fma(double(old-current), .75, double(current)))`, with **old-current
subtracted in float before conversion to double**. Current Y vectors at
+0x2b8/+0x2e8 are copied to +0x2d0/+0x300; current similarity +0xc0 and classes
+0x1f8 are copied to history +0xd8/+0x210. Chroma gains are not copied by this
native method and are not stored in the source history type.

After saving history, it clears both current normalized histograms, the first
1024 words of raw histogram buffers +0x278/+0x280, the current similarity vector,
the overlap-valid vector +0x1e0 and three width-long column buffers at
+0x1c8/+0x1d0/+0x1d8. It resets current classes to **1**, using the native constant
pattern at 0xf9d90. Raw histogram buffer suffixes are preserved. Current block
gains, ends, spatial groups, and the first-frame flag are unchanged. The source
validates inputs before any state change; first-frame history can be empty.

`research_edge_compensation_history_oracle.mm` pins the native binary hash and
invokes the whole original method on each frame. 384 independent calls plus 64
six-frame sequences yield **8,094,252 bit-identical output values**, including
history, cleared scratch buffers, preserved buffer suffixes and unrelated state.
The reference sequences carry native history forward; the offline source test
carries its own state and checks golden hashes for every frame. The test also
checks empty initial history and atomic failure on malformed inputs.

This restores history saving/resetting only. Temporal gain selection/blending,
invalid-block interpolation, upstream edge image statistics and gain solving,
full constructor/calc and panorama/HighPrecision/NN/stabilization integration
remain pending; the complete SDK objective is still not achieved.

Validation: all eight targeted edge/compensation/warp regressions pass. Source
and native research harness pass ASan/UBSan with halt_on_error; sanitized and
optimized native golden files are identical. The expanded standalone test links
only libc++ and libSystem and rejects loaded DJI/private runtimes.

### Edge temporal gain mixing

`smoothDjiEdgeCompensationTemporalGains` ports native `smoothTemporalYchannel`
(0xcbb54). First-frame +0xfc bypasses all temporal reads. Other frames process 64
blocks and consider candidates i-1 and i only. The best left/right similarities
start at .5 each, selected index i; a candidate replaces them only when its sum
is strictly greater. Current overlap and classes determine eligible candidates.
Similarity uses 16-bin FMA cosine (norm accumulator 1e-5, double +1e-5 after the
float division), augmented below .9 by three-bin peak similarity with a four-bin
distance scale. Peak ties retain the earlier peak when improvement is <= 1e-5.

If previous classes at i or the selected block are zero, all six current channels
are multiplied by .5. If either selected eye similarity is below .5, all six are
multiplied by .7. Otherwise only Y is blended, with weight
max(max(left_similarity,right_similarity)*strength, overlap ? .35 : .7).
Default constructor strength is .8. A crossing of current peak mass .8 between
the selected block and either neighbor caps weight at .7. The two current Y values
are blended against selected historical Y using float FMA, and immediately written
back to history **at current index i**. Later blocks in the same call observe that
updated history. Other history fields and chroma remain unchanged in this branch.

Native boundary-read limitation discovered: VA 0xcbc3c reads the overlap vector
at candidate raw index **-1** for block zero, before wrapping the histogram/class
index to 63. This is an out-of-bounds read in the original routine. The source
exposes `preceding_overlap` (default 0) rather than performing an unsafe read or
silently wrapping it. The oracle allocates a real padded vector and supplies both
0 and 1 guards. Tests confirm changing this guard changes outputs for covered
fixtures. The original constructor's actual allocation-predecessor value is not
established, so these tests prove equivalence **conditional on that guard value**;
whole-runtime fidelity must account for this before claiming end-to-end parity.

`research_edge_compensation_temporal_oracle.mm` pins the native binary and compares
384 independent temporal calls plus 64 six-frame temporal→refresh sequences.
The latter advance original native history and independently compare source state
on every frame. **8,094,252 values match bit for bit**, including all current gains,
modified history and unchanged/cleared auxiliary buffers. The offline test also
checks immutable inputs, empty-history first-frame bypass, validation, and exercised
guard-dependent behavior. These composed sequences do not include interpolation,
outliers or block spatial smoothing and are not full native postprocess tests.

Remaining edge work is invalid-block interpolation, image statistics, boundary and
gain solving, constructor/default state integration and complete postprocess/calc
reference comparison. HighPrecision, NN final rendering and simultaneous EIS must
still be connected and verified without DJI Studio before the SDK goal is complete.

Validation: all eight targeted regressions pass. Source and native-reference
harness pass ASan/UBSan with halt_on_error; sanitized and optimized reference
hashes agree. Source tests reject loaded DJI/private runtimes.

### Edge interpolation and complete postprocessing

`interpolateDjiEdgeCompensationGains` restores native `interpolateInvalidGains`
(0xcb388). Only class-zero blocks are updated. A fixed 64-step bidirectional
search stops each direction at a block with both nonzero current and previous
class; with no such block it returns to the current block. Ring distances use
centers (+0x188) and DSP width (+0x110). The interpolation weight is
(right_distance+1)/(left_distance+right_distance+2+1e-6f).
The four current-to-anchor histogram similarities use the native 16-bin cosine
and three-bin peak comparison, then floor each similarity at .5 for blending.
Y blends similarity-scaled anchor offsets using explicit float FMA.

Chroma interpolation is permitted only if max(left_distance+1,right_distance+1)
<= 5 and **both right-eye** raw similarities exceed .7. Otherwise both newly
interpolated Y values are halved and all chroma offsets become positive zero.
The source keeps the native ascending in-place block update order. 512 cases,
196,608 float values match the whole original interpolation method, including
all-invalid, one-anchor, previous-invalid, ring and close-anchor configurations.

`postprocessDjiEdgeCompensationGains` now connects interpolation → three-channel
outlier removal → temporal → Y/chroma spatial → expansion → column smoothing,
matching whole native `postProcessGains` at 0xcc5c0. It returns final blocks,
temporal-mutated history and columns without modifying inputs. Constructor
spatial strengths are .8/.35. History refresh is outside this wrapper, as in the
native phase sequence.

`research_edge_compensation_postprocess_oracle.mm` invokes that **whole original
postprocess method**, not individual stage references. 128 cases compare final
six block gain arrays, two historical Y arrays, all four interleaved filtered
column arrays and six planar output arrays: **4,785,280 bit-identical floats**.
Both first and later frame paths, 257/3840 render columns, and extent gating are
covered. The normal test consumes native golden hashes without loading DJI code.
The oracle still supplies a padded overlap[-1] guard as documented above; full
constructor behavior at this out-of-bounds read remains unproven. Expanded
pre-filter columns are verified by the earlier dedicated original-method oracle,
not extracted from the complete postprocess call.

Remaining work: edge image statistics, boundary/gray statistics, gain solving,
constructor/state integration, full calc and real frame sequences. Final panorama
rendering and complete HighPrecision/NN/stabilization remain unfinished.

Validation: expanded edge regression and source ASan/UBSan pass. Full native
postprocess oracle also passes ASan/UBSan; sanitized golden output equals the
optimized reference. The source test rejects loaded DJI/private runtimes.

### Edge valid-area and gray statistics

`classifyDjiEdgeCompensationAreas` restores whole native `searchValidArea`
(0xc98b8). Inputs are 64 block ends and three signed column buffers
+0x1c8/+0x1d0/+0x1d8. It counts columns where
(height-left)/height + (height-right)/height < threshold (+0x100, default .3).
A block is overlap-valid if its accepted fraction, computed in float then
converted to double, is > .1. Mismatch is the average of
1 - matches/(2*left-height), clamped to [0,1] for storage. Classification uses
the **unclamped** average: class zero above .4 for valid blocks or .2 otherwise.
Endpoints 0 and 63 are always class zero. It replaces overlap/classes arrays
and **resets previous classes at +0x210 to all ones**, rather than carrying the
history classes into subsequent temporal processing. This phase ordering must
be respected when connecting complete calc.

Zero denominators and empty blocks can produce infinity/NaN natively. Source
comparison/order preserves those results, including NaN mismatch and the native
classification decision; it does not invent finite fallback values. Fixtures
exercise these cases. This does not imply downstream degenerate full-calc behavior
has been validated.

`calculateDjiEdgeCompensationGrayStatistics` restores `statGrayInfo` (0xc9af8).
For each 16-bin block it sums signed integer counts converted to float in bin
order, normalizes when abs(total) > double .0001, and otherwise writes zero bins.
It computes left/right similarity using the recovered 16-bin cosine/peak routine,
minimum three-bin peak mass, and maximum eye spread. Spread excludes the peak's
three central bins, gives immediately adjacent bins weight .5, and weights other
bins by 1 + clamp((distance_from_peak_window-2)/15,0,1), with float FMA accumulation.
Outputs correspond to embedded histograms +0x3d8/+0x13d8, similarity +0xc0,
peak mass +0x2a0 and spread +0x288. Inputs remain unchanged.

Pinned native original-method oracles verify 512 area cases (**131,072 values**)
and 512 gray cases (**1,146,880 floats**) bit for bit. They cover 1–7680 columns,
empty blocks, missing/full masks, zero denominators, zero/flat/impulse/large-count
histograms and different eye peaks. Offline tests verify the reset flags and
consume native golden hashes without loading DJI code. Source regression and
ASan/UBSan pass.

The image-side Metal statistics kernels and block-boundary discovery still need
restoration, followed by edge gain solving and complete constructor/calc reference
checks. Full high-precision/NN panorama rendering with simultaneous stabilization
and no DJI Studio dependency remains the outstanding SDK objective.

Both native research harnesses also pass ASan/UBSan with halt_on_error. Sanitized
and optimized golden outputs are identical, including degenerate floating values.

### Edge block boundaries and complete boundary search

`updateDjiEdgeCompensationBoundary` restores `updateIdxEndBuf` (0xc9334).
It resets the first 63 ends to (i+1)*block_width and the last to DSP width, and
resets groups to zero. With no peaks, **all centers stay unchanged**. Otherwise
peaks are assigned via signed truncating division (peak-block_width/2)/block_width;
the closest peak to each original endpoint wins (first wins equal distances).
The first 63 ends are clamped between half-block limits, and their centers are
computed sequentially from the updated previous endpoint, modulo DSP width.
The last center is never written. Groups advance through sorted peaks, with the
last peak's group copied from group zero. 512 whole-original-method cases,
98,304 integer outputs match, including no-peak, dense/tied and odd-width cases.

`searchDjiEdgeCompensationBoundary` restores whole `searchBoundary` (0xc9594):
filter both eyes' forward/reversed curves with ring FMA recursion and bidirectional
averaging; take left-curve adjacent differences strictly above .7; sort descending
by strength only; greedily suppress inclusive ±block_width neighborhoods; sort
selected positions ascending; update block geometry; classify valid areas.
The caller supplies alpha from constructor field +0xb8. Original constructor
uses expf(-2.995732307434082f / max(float(DSP_width)*50/7680,5)); automatic
constructor initialization is still a separate outstanding integration step.

A pinned whole-original-method reference verifies 128 searches, comparing every
filtered float bit, peak/end/center/group integer and valid-area output word
before emitting offline golden hashes. This verifies the connected stages rather
than merely a sequence of independent source-derived inputs. Standalone endpoint
fixtures cover 64–7680 columns; full-search fixtures cover 64–7680 columns with
constant, tied, oscillating and irregular curves and alpha 0/1/.98/.35.

Remaining work is edge GPU image statistics and gain solving, constructor/state
integration (including the documented overlap[-1] issue), and full calc/real-frame
comparisons. Complete HighPrecision/NN panorama rendering with EIS and no DJI
Studio remains unfinished.

Validation: expanded edge regression and source ASan/UBSan pass. Whole native
search reference also passes ASan/UBSan with halt_on_error; sanitized golden
outputs match optimized reference. Offline source tests reject DJI/private runtimes.

### Edge valid-mask GPU statistics

`collectDjiEdgeCompensationMaskStatistics` restores native `CmpValidArea`
(0xc8b18). The source Metal mask reads half-valued textures, subtracts RGB in half,
takes half absolute differences, then converts to float for the maximum-channel
threshold comparison (default .08). Validity requires alpha strictly greater than
half .99 (AIR 0x3bec); match requires both valid and maximum RGB difference <= the
threshold. Output is RGBA8 **regardless of input RGBA/BGRA**: left valid, right
valid, matched, zero. Each channel is binary 0/255.

The native constructor configures MPSImageReduceColumnSum (+0x9438). The source
uses that same Apple system API to reduce the mask into an RGBA32Float width×1
texture, then a source `TextureFloatToBufferScatter` equivalent converts its RGB
to three unsigned integer buffers (public values fit signed int32). These buffers
feed the already restored CPU area classifier. This removes the two DJI shader
implementations while retaining their system MPS dependency.

The pinned reference invokes the **whole original CmpValidArea method**, using
original pipelines +0x9408/+0x9420 and system MPS, with its original dispatch
geometry. 60 image pairs (64/65/257/960/1920 columns, both RGBA/BGRA, varied alpha
boundaries, identical/different RGB and thresholds 0/1/.08) compare every mask byte
and column integer: **42,617,808 bytes and 117,576 integers match exactly**.
Golden files are generated only after full comparisons. The offline image test
uses compiled source shaders and rejects loaded DJI/private runtimes.

Native narrow-image limitation: original dispatch uses threadExecutionWidth for
X and max(1,maxTotalThreadsPerThreadgroup/imageWidth) for Y. On this device the
product exceeds the group limit for widths below 32; initial 1/17-column original
comparisons did not produce matching valid results. The source rejects width <32
rather than claiming parity for that invalid native configuration. Full-method
reference coverage starts at 64 columns; default native DSP width is 1920.

Remaining GPU work: EdgeStatLightInfoShader and full edge image preparation.
Remaining CPU work: calcGains, constructor/default-state integration and connected
image-to-gain/full calc tests. HighPrecision, NN final rendering and simultaneous
EIS without DJI Studio remain uncompleted SDK requirements.

Validation: expanded image regression passes; source GPU host path and native
reference harness pass ASan/UBSan with halt_on_error. Sanitized reference hashes
are identical to the optimized golden file.

## Edge brightness kernel (1.2.11, synchronization qualification)

`collectDjiEdgeCompensationLightStatistics` now implements the original
`EdgeStatLightInfoShader` in source Metal. It accepts a DSP image, RGBA mask,
left/right valid-column counts and eye index, and emits forward/reverse curves,
a 64×16 histogram and four native planes (Y/Cr/Cb/count), each 8×1920 floats.
Widths above 1920 are rejected because of the fixed native stride. Unwritten
plane suffixes are initialized to zero. Pixel alpha is tested against float .99;
mask red alone is sampled. The eight overlapping regions and trimmed overlap
sampling ranges follow the AIR, including half conversion and scalar half running
sums. A vector-array formulation changed half rounding and was discarded after
original-kernel comparison found a mismatch.

There is a material native concurrency defect: AIR initializes threadgroup
histogram atomics without a barrier before other SIMD groups start adding.
Repeated full `statLightInfo` calls (VA c8d48, original dispatch up to 256 threads)
exposed an intermittent histogram mismatch: fixture shape 3 / RGBA / trial 5 /
eye 1 / bin 194 produced 3 versus 0. The original-shaped source also failed an
offline golden comparison once. Initial matching full-method runs therefore do
**not** establish deterministic whole-method parity.

The source adds the missing initialization barrier. The reference tool defaults
to the **unchanged, fingerprint-pinned original kernel** dispatched with one SIMD
group (up to threadExecutionWidth), avoiding inter-SIMD initialization races.
`--native-dispatch` retains the whole original host-method path to investigate
that race; it is not the deterministic golden-generation mode. Golden assertions
compare every output bit before writing hashes: **144 cases, 9,149,328 32-bit
values match exactly**. Shapes cover widths 1/17/64/257/960/1920, heights up to
1024, both eyes/formats, zero/partial/full overlaps, alpha boundaries and a mask
whose red and green differ. This proves kernel arithmetic/layout parity under
synchronized execution; it deliberately does not claim replication of random
lost increments in the default original scheduling.

Offline fixtures compile the source shader with system Metal and reject loaded
DJI/private runtimes. The new source GPU host code and reference harness are
checked with ASan/UBSan (the prebuilt CPU static-library objects are not thereby
instrumented). Remaining edge work includes calcGains, image preparation and
constructor/state/full-calc integration. HighPrecision, NN final rendering and
simultaneous EIS without DJI Studio are still incomplete SDK requirements.

## Edge calcGains region reduction (1.2.11)

The CPU `reduceDjiEdgeCompensationLightStatistics` consumes the two native-layout
light-info buffers emitted by the source GPU stage. It restores calcGains' first
phase (c9f08..ca284), emitting six 64×8 means and two 64×8 validity planes. Column
sums are accumulated in increasing X order, separately for each eye, channel and
region. If either eye's region count is zero, all six means become 1. Otherwise
means are `(sum / (count + 1e-4f)) * 255`, including the separate float rounding.
Validity is strict `count > min(4 * blockColumnCount, threshold)` and class == 1;
threshold is block_width*height/16 with integer division for overlap-valid blocks,
and block_width*4 for the other blocks. Empty blocks are permitted and invalid.
The block width is the original host field +0x124, not inferred from endpoints.

Reference tool `research_edge_compensation_regions_oracle.mm` calls the **whole
original calcGains** (c9f08) and extracts only these intermediate arrays. It does
not patch, truncate or substitute the native method. Fixtures exercise full/zero
counts, values around strict count thresholds, variable endpoints, empty blocks,
overlap flags and classes. **512 cases / 2,097,152 output words match bitwise**.
This is evidence for reduction only, not for the remaining gain-selection code.
Public input validation rejects malformed fixed-stride buffers, nonfinite or
out-of-range light values, invalid dimensions and flags. Offline tests directly
compile edge_compensation.cpp without Apple frameworks or private libraries;
source and native harness ASan/UBSan runs are separate validation paths.

Decoder map for the remaining calcGains implementation:

- Input buffers: +0x93d8/+0x93e0, four 8×1920 float planes in Y/Cr/Cb/count order.
- Left block Y/Cr/Cb/valid: +0x43d8/+0x4bd8/+0x53d8/+0x5bd8; right counterparts
  are +0x2800 from those offsets. Each block occupies 32 bytes in each array.
- Means are read by the remaining solver; they are not overwritten there.
  Current classes +0x1f8 may be changed after a block's reduction/validity writes.
- ca284..ca408 chooses near-edge differences using region validity, overlap,
  peak mass +0x2a0 and host +0x108. ca408..ca68c searches extrapolated alternatives.
- ca68c..ca7b0 attempts to reconcile the two directional Y differences using
  eligible interior regions 2..5 and host +0xf8.
- ca7b0..cab18 handles similarity/mismatch special cases, gain rejection and
  first-frame-related host flag +0xa2. ca90c's special correction reads previous
  gain values, so solver input must retain existing gains instead of zeroing them.
- cab18..caf7c handles overlap-dependent acceptance and limits, including
  brightness-dependent Y limits, proportional chroma scaling and +/-10 clamps.
- caf80..cafdc divides all six planar gains by 255. This is part of calcGains,
  not region reduction; region means must remain on the 0..255 scale.
- The eight position constants at f9db4 are .05,.15,.20,.40,.60,.80,.85,.95.
  f9da8 = 2.0000009536743164f; f9dac = 3.0000009536743164f; f9db0 = .98f.

Remaining implementation: all gain selection after ca284, including carried gains
and class mutations, then the full image/statistics/gain/history path and SDK
HighPrecision/NN/EIS integration. No claim of complete calcGains parity is made.

## Complete edge calcGains source (1.2.11)

`solveDjiEdgeCompensationGains` now connects the preceding region reduction to
all remaining native calcGains branches. The result includes the six normalized
block offsets, mutated classes and the region statistics. It takes existing block
gains explicitly: the high-similarity, signed-difference path blends previous Y
gains with new values using .65 before its +/-15 clamp. Replacing carried gains
with zeros would change the original behavior.

Restored behavior includes near-edge region selection, alternative extrapolation
when peak mass is below .85, two-direction reconciliation using interior regions,
positive-gain acceptance, optional brightness boost, overlap-dependent confidence
weighting, brightness-dependent Y limits, proportional chroma scaling and +/-10
chroma clamps. All six gain planes are divided by 255 at the end. Float FMA,
double FMA in the brightness limit, position constants and separate rounding
steps follow the native instruction sequence.

Constructor evidence: +0xf8 initializes to 2 (interior matching threshold),
+0x108 to 10 (difference threshold), and +0xa2 to false. The latter is the second
boolean passed to native calc, separately from the temporal first-frame flag;
the public option is named `disable_brightness_boost` for its verified effect in
this function. The source supports the 0/1 classes produced by area discovery;
other class values are rejected rather than treated as a verified input domain.
NaN mismatch from empty-area statistics is accepted and, like the native ordered
comparison, cannot qualify for the high-similarity special path.

`research_edge_compensation_solver_oracle.mm` invokes the whole pinned native
calcGains at c9f08. **1,536 cases / 6,979,584 output words match bitwise**, covering
all six final gain vectors, class mutations and reduction output. Fixtures include
random and coherent directional differences, swapped eyes, absent regions,
varied thresholds, carried gains, both overlap states and boost flags. The initial
1,024-case coverage run confirmed execution of extrapolation, reconciliation,
34 high-similarity signed special cases, class invalidation and proportional gain
limiting. This is branch evidence, not a claim of exhaustive input coverage.
Offline tests additionally assert nonzero gain and class-mutation coverage.

The complete edge CPU test builds from test_edge_compensation.cpp and
edge_compensation.cpp alone, links no Apple/private frameworks, and passes
ASan/UBSan. A separate sanitized native reference harness produces the same golden
file as the optimized reference. CMake edge regressions pass. End-to-end edge
calc/history/postprocess integration, edge image preparation, constructor-state
integration and the SDK's HighPrecision/NN/EIS replacement remain unfinished.

## Connected CPU edge frame and carried state (1.2.11)

`analyzeDjiEdgeCompensationFrame` connects the native post-GPU sequence:
searchBoundary → statGrayInfo → calcGains → postProcessGains → refreshBuffers.
Its input contains curves, column counts, raw histograms and light-info planes.
Its immutable state contains prior centers, gains, history and the first-frame
flag. The result exposes stage diagnostics, filtered/planar render gains and the
next state. The implementation copies the previous-class reset from area search
into history before interpolation/temporal processing. It refreshes history only
after final spatial filtering and exports first_frame=false, as native calc does
at ccda4. Carried gains use the postprocessed frame values.

`research_edge_compensation_frame_oracle.mm` invokes all five original native
CPU methods in that order on one host state. Native and source maintain separate
four-frame state chains. **64 sequences / 256 frames / 13,527,098 output words
match bitwise**. Compared outputs include boundaries/curves/areas, gray statistics,
solver statistics and offsets, final filtered and planar columns, postprocess
history and refreshed next state. The reference also asserts raw histogram and
column clearing, overlap reset and class reset to 1 after refresh. Intermediate
column-expansion arrays are covered by the dedicated column test, not this chain.

The known native temporal overlap[-1] access remains a qualification: the oracle
supplies a padded predecessor 0 or 1 and restores the original vector before
cleanup. The source accepts that value explicitly through frame options. These
results do not establish the original constructor's out-of-bounds predecessor
value, and no whole-native-calc claim is made. They establish the connected CPU
chain for the supplied state and predecessor. GPU statistics are precomputed
synthetic inputs in this test; real-image GPU/CPU integration remains to be tested.

CMake edge regressions and standalone source ASan/UBSan pass. The sanitized
native chain produces the same golden header as the optimized oracle. Caller
state remains unchanged on success and validation failure. Remaining work includes
GPU/image integration, edge image preparation, constructor/default-state recovery,
rendering, and complete HighPrecision/NN/EIS operation without DJI Studio.

## Connected DSP image edge analysis (1.2.11)

`analyzeDjiEdgeCompensationImages` now connects source mask/column statistics,
source light statistics for both eyes and `analyzeDjiEdgeCompensationFrame`.
It takes the prepared DSP image pair and immutable carried state; frame-option
height must match the images. The output includes stage diagnostics, final
compensation columns and next-frame history. It uses only system Metal/MPS and
source CPU implementations. The non-Apple stub returns unsupported.

The image reference shares the original CPU-chain harness and uses the pinned
native CmpValidArea method plus the unchanged original EdgeStatLightInfoShader.
**8 sequences × 4 frames / 1,690,690 output words match bitwise**. Inputs cover
RGBA/BGRA, widths 64/257/960/1920, heights 31/129/384, differing upper/lower eye
validity ranges, per-row color differences and alpha-boundary holes. Native and
source independently carry their own previous-frame state. The offline source
test asserts unchanged caller images/history and rejects loaded DJI/private
runtimes; it needs no DJI installation to obtain expected output hashes.

Qualifications remain explicit: these are generated DSP image fixtures, not
raw camera projection or OSV end-to-end fixtures. Native light dispatch uses a
single SIMD group to avoid its proven initialization race. The temporal
out-of-bounds predecessor is explicitly supplied (both 0 and 1). The reference
invokes original stages rather than the native top-level calc constructor/path.
Upstream edge DSP preparation, exact constructor state, the predecessor ambiguity,
final compensation rendering and full HighPrecision/NN/EIS SDK independence still
require work. No claim of whole-SDK independence follows from these stage tests.

Image and CPU edge CMake regressions pass. The new GPU host code, edge CPU source
and native-call harness are compiled with ASan/UBSan in the dedicated checks;
other prebuilt CPU archive objects and the original native binary are not thereby
instrumented. Sanitized native image output matches the optimized golden header.
The reusable research helpers are edge_compensation_native_frame.inc and
edge_compensation_native_image_statistics.inc; neither is part of the SDK build.

## Separate two-target seam correction rendering (1.2.11)

`correctDjiAiSeamImages` implements the original fragment shader
`AiCompensateSeamsWithEdgeRenderShader`. It renders two corrected RGBA/BGRA images
before the later seam blend, using vertical alpha, ordinary horizontal factors
and interleaved edge Y/Cr/Cb offsets. Edge frame output `columns.filtered[0/1]`
has the layout of the two `DjiAiCompensation::edge_gains` inputs.

This stage differs from the fused compensation/blend compute kernel already in
the SDK. Effective height is `uint(h*.5f + float(uint(w*.019f)))` when w*.038<h,
otherwise h. The inner integer conversion matters for odd heights. Pixels below
float(half(.99)) = .990234375 are zeroed for both device types 1 and 2; accepted
pixels retain their sampled alpha. Both eyes multiply horizontal factors by 100
before applying them to Y/Cr/Cb, clamp to 0..100, scale by .01 and mix with the
original color. Edge offsets are added with the native row-dependent weights;
right-eye row offset uses unsigned arithmetic before conversion and clamping.
The output is the pair of corrected images, not the final panorama.

The source retains scalar HOR_FACTORS/EdgeGains field layouts, samples both eyes
before correction, and keeps the two branches inline in native order. Factoring
this into a shared helper changed output rounding by one RGBA8 level in a
reference fixture. Explicitly preserving the native expression/data layout
eliminated that mismatch without tolerance or pixel-specific adjustments.

`research_edge_compensation_render_oracle.mm` pins the original metallib SHA and
uses its MeshVertexShader and AiCompensateSeamsWithEdgeRenderShader. **96 image
pairs / 104,087,296 output bytes match exactly**. Fixtures cover both formats,
both device types, alpha boundaries, negative/large gain values, zero/nonzero
edge offsets, multiple aspect ratios and the 257×47 odd-height rounding case.
Golden hashes are written only after full byte comparisons. The source rejects
zero effective height and malformed gain buffers. Output geometry/stride and
caller-image immutability are checked offline.

AI warp and compensation image regressions pass. The source render host and
native shader harness pass ASan/UBSan, and the sanitized golden header equals the
optimized one. These are host-memory checks, not GPU sanitizer instrumentation.
Whole-host-method rendering, high-bit-depth formats, raw-camera preparation,
constructor integration and HighPrecision/NN/simultaneous EIS SDK independence
are still outstanding. The histogram race and temporal predecessor qualifications
from earlier edge analysis also remain when integrating the full pipeline.

Sanitizer follow-up: the broad warp regression exposed a pre-existing modulo by
zero in the shared threshold-image fixture for height 1. The fixture now clamps
its pattern period to at least one. Its original GPU/CPU statistics reference was
rerun: 43,056 gray floats and 165,888 histogram integers still match, and the
regenerated header is byte-identical to the existing golden file. The complete
source warp regression then passed ASan/UBSan with halt_on_error enabled.

## Edge initialization: deterministic random texture (1.2.11)

`EdgeCompensator::initRndTexture` at `0xc8f84` creates a render-sized R32Float
texture and invokes `intiRndShader`. It does not prepare or resize the incoming
DSP images. The shader seeds Loki with `(x, y, x * (y / 10))`, performs three
32-bit wrapping integer rounds, then converts the final unsigned integer to
float and multiplies by `2^-32`. The float conversion can round to 1; this is
preserved rather than clamping to an exclusive upper bound.

`djiEdgeCompensationRandomTexel` now implements that operation in portable C++.
The research oracle pins the 1.2.11 metallib SHA, executes the original kernel
into R32Float, and compares every float bit before writing golden hashes.
Nine shapes, including 8192-wide and 16384-wide textures and dimensions crossing
the integer `y / 10` boundary, produce **6,591,570 bit-identical texels**. The
ordinary CPU edge test reconstructs and checks these textures without loading
any private runtime. This is a source implementation of texture contents; the
SDK constructor and its downstream texture binding remain to be integrated.

The rebuilt CPU edge regression passes. The random texture oracle and C++
implementation also pass ASan/UBSan with halt-on-error, with a byte-identical
golden header. Sanitizers cover host execution, not the original GPU kernel.

## Edge constructor analysis defaults and first frame (1.2.11)

`initializeDjiEdgeCompensation(render_width, render_height)` now supplies the
source CPU frame state and analysis options. The original constructor at
`0xc6bb0`, including `initCalcVairables` and `refreshBuffers`, fixes DSP width at
1920, block width at 30, and centers at `15 + 30*i`. DSP height is
`ceilf(float(render_height) * 1920 / float(render_width))`; extent retains the
three separate float operations `(width * .038f / height) * 1.5f`. The curve
filter weight is `expf(-2.995732307434082f / 12.5f)`. Mask difference threshold
is .08, area threshold .3, temporal strength .8, solver thresholds 10 and 2.
All six block offset planes start at zero; previous classes start at one and
the first-frame flag remains true. Dimensions outside the source Metal texture
limit, including a scaled DSP height above 16384, are rejected.

The constructor's inline current histograms are not initialized before its
first refresh. A zero-filled allocation and a `0x3f`-filled allocation prove
that their respective 32-bit words are copied into historical histograms.
The source initializes this history to zero. Native first-frame temporal
filtering returns immediately, and the first completed refresh replaces that
history. This is a defined initialization for otherwise unspecified memory;
it is not a claim of reproducing arbitrary allocator contents. Also, the
constructor sets its initial last block end to render width; searchBoundary
replaces that with DSP width before frame analysis. The source frame API keeps
centers and computes ends during search, so it does not export this transient
constructor end value.

`research_edge_compensation_initialization_oracle.mm` pins both DualStitcher
and metallib fingerprints. It executes the whole original constructor and
original destructor with real Metal device/library/queue resources, then
compares the extracted analysis configuration and state. It feeds the extracted
native state into the original five CPU frame methods and the source state
into the source chain. **72 constructor cases (12 shapes × 3 third-argument values ×
2 allocation fills), 200,016 initialization words and 6,519,384 first-frame
words match** after normalizing only the explicitly unspecified initial
histogram and its pre-refresh diagnostic copy. Every computed gain, search
result, statistics output, render-column output and next-frame state is compared
without normalization or tolerance. Offline tests store hashes for each shape's
initial configuration and first frame.

This factory provides the analysis state/options; it does not yet allocate and
retain the complete GPU host, build its output map, prepare raw input images,
or integrate HighPrecision/NN/EIS at the SDK main entry. Temporal predecessor
and native histogram-dispatch race qualifications remain unchanged.

The rebuilt edge regression and the complete standalone CPU edge regression
pass. The constructor oracle and the complete CPU regression also pass
ASan/UBSan with halt-on-error; the sanitized oracle reproduces the exact golden
header. The source-only CPU process checks that no DJI Studio, DualStitcher,
openmcv2 or dInfer image is loaded. This checks this CPU path, not overall SDK
independence. Native framework internals and GPU execution are not sanitizer
instrumented by this harness.

## AI compensation preparation and paired analysis (1.2.11)

The call site `-[Stitcher ai_compensateWarpedSeams:seam1:useLSC:]` performs a
center crop with unsigned `(input_height - roi_height) / 2` at `0x4eca4`, then
sets a statistics-commit hook before ordinary `Compensator::calc`. The hook at
`0x4ef00` passes ordinary host textures `+0x10/+0x18` to edge `encodeStatPasses`.
These are the blurred DSP images. The hook is submitted before ordinary
`compensateStitchSeams` rewrites those images; both analyses therefore consume
the same uncorrected prepared images in the AI path. The non-AI synchronous
`compensateWarpedSeams` path instead invokes edge calc after ordinary calc;
that distinct ordering must not be substituted for AI analysis.

`analyzeDjiAiCompensationSeams` connects center cropping, resizing, sigma-1.5
MPS blur, ordinary analysis and edge analysis. Its source analyses use immutable
images, so both see the shared original statistics textures even though host
execution is serial. The API returns ordinary and edge results together and
never mutates either caller history. Callers advance `ordinary.state` and
`edge.next` only after success. Geometry, ROI, paired first-frame flags and the
AI `include_dsp` mode are checked; a late edge validation failure also leaves
the ordinary caller state unchanged. Constructor-derived host geometry and
ordinary initial state remain explicit pending full host integration.

`research_ai_compensation_analysis_oracle.mm` runs the original crop host
method, system MPS blur, original ordinary GPU/CPU analysis, original edge mask
method, single-SIMD original light kernel and original edge CPU sequence.
Both reference histories advance independently of source histories over six
four-frame sequences. **2,024,050 32-bit values match exactly**, including the
ordinary solved frame/history and centers, all previously captured edge frame
outputs and edge next state. Fixtures cover RGBA8/BGRA8, 64/257/1920 DSP widths,
257/960/2048 render widths, cropped odd source heights, evolving alpha masks,
LSC solver flag values and both explicit temporal predecessor values. The
native ordinary boundary diagnostics are not newly compared in this combined
harness; dedicated boundary tests remain their evidence. Golden files are
written only after complete word comparisons.

Image and edge regressions pass. The original-reference harness with the new
source composition, edge CPU implementation and Metal host source instrumented
passes ASan/UBSan and reproduces the optimized golden header. Other linked
ordinary CPU objects, the original binaries and GPU kernels are not instrumented
by that oracle build. The previously identified native multi-SIMD histogram
race and temporal out-of-bounds predecessor still qualify this comparison.

This is the AI preparation/analysis path, not final seam correction or rendering,
raw fisheye projection, HighPrecision integration, or proof of whole-SDK operation
without DJI Studio. The shader/kernel stages use source implementations at SDK
runtime; native binaries are used only by this research oracle.

The full source compensation-image regression also passes ASan/UBSan with
halt-on-error, including the new paired sequences and a failure in the second
analysis after the first succeeds. Its process-level dyld check finds no DJI
private runtime loaded. This remains a check of this image-analysis executable,
not the incomplete SDK main entry.

## Ordinary constructor defaults and first image frame (1.2.11)

`initializeDjiCompensation` now returns ordinary analysis state/configuration
and DSP dimensions from the original constructor at `0x2c644`. DSP width is
1920, block width 30, centers `15 + 30*i`, and height uses the native float
multiply/divide followed by upward integer rounding. The masked/valid histogram
thresholds are **.18/.22**, and the curve weight is
`expf(-2.995732307434082f / 12.5f)`. Current means, previous means, six previous
gain planes and previous similarity start at zero; previous classes are one.
The first-frame flag remains true. The constructor initializes `include_dsp`
to false; the AI caller sets it true at calc time.

The third constructor integer is an **extent-height override**, not a device
identifier. A zero value selects render height; otherwise that integer is the
denominator in `(float(render_width) * .038f / denominator) * 4.f`. DSP height
still derives from render height, independently of the override. This differs
from EdgeCompensator's third integer and its 1.5 multiplier.

Native current histogram arrays are uninitialized before constructor refresh,
which copies them into historical histogram arrays. The source supplies zero
history, matching zero-filled allocation while avoiding allocator-dependent
state. The reference compares both zero and `0x3f` allocation fills and proves
that the first computed image frame replaces this history with the same result.
Only the initial histogram is normalized for the initialization comparison;
**no first-frame outputs are normalized**.

A whole-constructor probe with 257x47 render geometry (extent below one) crashed
inside `initPublicBuffers` at its unchecked `bzero` following a failed cap-buffer
allocation. LLDB traced the call through `0x2dcec`: the buffer size is derived
from `ceilf((extent-1)*render_height)` and cast to an allocation length. The new
source initializer requires extent greater than one and returns invalid_argument
for this unsupported host geometry. Existing explicitly configured stage APIs
retain their already verified extent<=1 behavior; they do not construct these
native cap buffers.

`research_compensation_initialization_oracle.mm` pins the 1.2.11 framework and
metallib. It calls the full original constructor/destructor with real Metal
resources, extracts state/configuration, and uses that state in the original
GPU statistics and CPU analysis chain. **24 constructor cases (six geometries,
two extent-height choices, two allocation fills), 94,296 initialization words,
and 7,342,272 first-frame words match exactly**. Each constructor is followed
by a render-only RGBA8 analysis and an include-DSP BGRA8 analysis, covering both
calc modes. The source and reference initial states are independent. Offline
regression checks initial-state and first-frame native hashes and rejects
invalid dimensions/extent.

This API supplies CPU analysis initialization. It does not yet create all
ordinary GPU resources, populate the output map, select the Stitcher caller's
ROI/extent-height geometry, or connect the final SDK entry. Ordinary/edge
constructor and analysis verification remains narrower than a complete
HighPrecision/NN/EIS run without DJI Studio.

The image and edge CMake regressions pass. The constructor oracle with the
changed source initialization/composition, source Metal host and edge CPU code
instrumented passes ASan/UBSan with halt-on-error, and regenerates a byte-identical
golden header. Other ordinary CPU objects, native framework internals and GPU
kernels are not instrumented by this build. No whole-SDK independence claim is
made from this reference test, which intentionally loads the pinned framework.

## Stateful AI compensation analyzer and caller geometry (1.2.11)

`DjiAiCompensationAnalyzer` now selects the AI caller geometry and owns both
compensation histories. Initialize with the width/height of the full warped
projected overlap strip, then call `process(left, right, use_lsc)` for each
frame. `resetTemporalState` reproduces a new clip without discarding geometry;
`reset` discards the configuration. Validation or analysis failures preserve
both histories and the frame count. Invalid reinitialization also preserves
the existing clip. The optional temporal predecessor remains explicit because
the original edge temporal code reads before its overlap vector.

The original `initWithStitcherInfoSep` code at `0x4f148..0x4f16c` computes ROI
height by multiplying unsigned overlap height by `0.3802083432674408f`, truncating
to an integer, and rounding down to an even number. Its construction calls at
`0x50fb4..0x51030` pass `(overlap_width, roi_height, overlap_height)` to both
compensators. Thus the ordinary extent denominator uses the original overlap
height, while its DSP geometry uses ROI height. Edge extent uses ROI height;
the third argument only affects its initial endpoint ratio in the observed
constructor and is overwritten at calc time.

Correction to earlier interpretation: the third EdgeCompensator constructor
integer is **not established as a device identifier**. The AI caller explicitly
passes original overlap height. Earlier constructor probes' 0/1/2 values were
third-argument variants, not proof of three device types. Their extracted CPU
analysis configuration remains valid because those fields do not depend on
that argument. The new reference uses the caller's actual original-height
argument. Runtime renderer device_type arguments are separate and unchanged.

The analyzer uses the ordinary constructor's include-DSP mode for AI analysis
and propagates per-frame use_lsc to the edge solver flag. It keeps geometry
selection, initialization and paired advancement in one SDK entry without
loading private frameworks. Rendering, NNColor/LSC image correction, raw
projection and the main NN/HighPrecision/EIS SDK entry remain separate work.

`research_ai_compensation_analyzer_oracle.mm` pins the 1.2.11 binaries, executes
the ROI arithmetic as the exact ARM instruction sequence with the scale read
from the pinned binary, invokes both original constructors with the actual
caller arguments, and feeds independently advanced native histories through
the original preparation/statistics/CPU analysis stages. **Twelve four-frame
sequences, 10,701,593 32-bit values match exactly**. Coverage includes RGBA8 and
BGRA8, six overlap sizes through 8192x1024, even/odd input heights, per-frame LSC
flag changes, and explicit predecessor 0/1. The ROI stage is an instruction
sequence probe, not invocation of the entire Objective-C Stitcher initializer.
As before, edge light reference dispatch uses one SIMD group to avoid the
original initialization race; the comparison does not remove that qualification.

Offline regressions also reject wrong-size frames and invalid reinitializations
between valid frames, prove neither advances history, verify reset reproduces
native first-frame hashes, and verify full reset rejects processing until
initialized again. Existing explicit configuration/analysis APIs remain usable.

The rebuilt image/edge regressions pass. The native-reference analyzer harness
and the full source image regression pass ASan/UBSan with halt-on-error, with
the new analyzer/composition, edge CPU implementation and source Metal host
instrumented. The sanitized oracle reproduces the optimized golden header.
Other linked ordinary CPU objects and native/GPU internals are not instrumented
by these builds. The source image test checks that no DJI private runtime is
loaded; that check still does not cover the SDK's incomplete main entry.

## Render parameter binding and analyzed-image correction (1.2.11)

`DjiAiCompensationAnalyzer::processForRender` now exports a complete
`DjiAiCompensation` alongside its analysis. `processAndCorrect` applies the
source two-output AI compensation renderer to the original full-height warped
images. Both operate on candidate histories and commit only after the entire
requested operation succeeds. The returned images precede seam blending.

Original `ai_compensateWithEdge` bindings at `0x4e774..0x4e800` select ordinary
buffers `+0x66c8/+0x66d0` for vertical alpha, `+0x6738/+0x6740` for interleaved
horizontal factors, and edge buffers `+0x48/+0x50` for interleaved filtered edge
gains. The source uses those corresponding interleaved outputs, not the planar
exports that may contain unit gains or zeros when extent<=1. The native
renderer consumes these buffers independently of the separate public gain map.

The nonzero ordinary extent-height override also affects `initMask`: at
`0x2f794` it regenerates alpha using that original full height and reallocates
the vertical buffers. The source therefore calls the existing verified alpha
layout with **full overlap height** and the ordinary extent computed from that
height. It does not use ROI height for these rendering buffers. The research
constructor probe now captures the actual native vertical buffer contents
before destruction; no source alpha routine generates the expected values.

`research_ai_compensation_corrected_oracle.mm` extends the independently
advanced original analyzer sequence with those constructor alpha buffers,
original CPU output buffer contents and original MeshVertexShader /
AiCompensateSeamsWithEdgeRenderShader. Across twelve four-frame sequences:

- 10,701,593 analysis words match;
- 2,614,928 render parameter words match;
- **1,050,822,720 corrected image bytes match exactly**.

Both formats, renderer device types 1/2, per-frame LSC flag changes and image
sizes through 8192x1024 are covered. Original-reference golden hashes are emitted
only after full word and byte comparisons. This is a composition of original
stages and shaders, not a call to the whole Objective-C render host method.
The single-SIMD edge histogram and explicit temporal predecessor qualifications
remain in force.

The source regression exercises both parameter-only and image-correction APIs,
reset reproducibility, output geometry and invalid device rejection. It also
uses 125x12 geometry, where ordinary analysis is valid but native alpha-vector
allocation and cap-length rounding disagree. Parameter export returns the
existing unsupported status instead of reproducing an out-of-bounds access;
subsequent analysis matches a fresh control instance, proving failure did not
advance either history. It tests this late failure through both new APIs.

Final seam blending, raw fisheye/EIS projection and the main HighPrecision/NN/
EIS SDK entry are still not connected by these APIs. NNColor and application
level LSC image correction are distinct from the per-frame edge solver flag
used here. Whole-SDK operation without an installed DJI Studio remains unproven.

Final image and AI-warp regressions pass. The original-reference corrected-image
harness and the full source image regression pass ASan/UBSan with halt-on-error;
the oracle regenerates the identical golden header. The changed composition,
edge CPU, alpha generation and source Metal host are instrumented; other linked
ordinary CPU objects and native/GPU internals are not. A final default-state
fix value-initializes ordinary options before analyzer copies; the focused
uninitialized/reset render check also passes ASan/UBSan after that fix. The
source image regression's dyld check finds no private DJI runtime in that
process, without asserting independence of the unfinished SDK main entry.

## Analyzed fused seam blend (1.2.11)

`DjiAiCompensationAnalyzer::processAndBlend` now connects `processForRender`
with the source `blendDjiAiCompensatedImages` kernel. It accepts full-height
warped overlaps, explicit mask boundaries, render seam and renderer device
kind. Both compensator histories commit only after the fused output succeeds.
The separate two-image correction shader is not used by this path: its alpha
and floating-point evaluation rules differ from the fused native shader.

The original host binding at 0x59d20..0x59e80 supplies textures 0/1 from
Stitcher +0x188/+0x190 and output texture 2 from +0x150. Ordinary compensator
+0x66c8/+0x66d0 supply vertical buffers 0/1; +0x6738/+0x6740 supply interleaved
factors 2/3. Edge compensator +0x48/+0x50 supply filtered interleaved gains
4/5. Buffer 6 is context +0x194 (renderer device kind); buffers 7/8 are
Stitcher +0x210/+0x218 boundaries; buffer 9 is the AI host +0x680 render seam.

`research_ai_compensation_blended_oracle.mm` pins the original 1.2.11 binary
and metallib, independently advances the original ordinary/edge state,
captures original constructor alpha buffers and invokes original
`AiCompensateAndSeamBlendShader`. Across 12 four-frame sequences, RGBA/BGRA8,
both renderer kinds, alternating solver LSC flags, explicit predecessor 0/1,
and sizes through 8192x1024, all 10,701,593 analysis words, 2,614,928 parameter
words and 525,411,360 output bytes match exactly. The seam/boundary inputs
are varied fixtures; they are not outputs of an integrated original NN host.
The existing single-SIMD histogram and explicit predecessor qualifications
apply. This is stage composition, not whole-SDK equivalence.

Source regression stores the original three hashes per frame, checks geometry
and frame count, rejects invalid device kinds, and deliberately fails at blend
validation after successful candidate analysis. Subsequent frames still match
native histories and pixels. Main SDK integration, HighPrecision, raw fisheye
projection/EIS, NNColor and panorama assembly remain outstanding.

The final CMake image/AI-warp regressions pass (17.34 s / 2.57 s). The complete
source image regression also passes ASan/UBSan with halt-on-error: composition,
edge CPU, alpha and source Metal host are instrumented; other linked CPU
objects and GPU kernels are not. Its runtime dyld check and `otool -L` show no
DJI private library dependency in the regression executable. The original
oracle intentionally loads those libraries for reference comparison.

## Ordinary AI Cylinder exports (1.2.11)

`DjiAiCompensationRenderFrame::cylinder_cpst` now provides the existing Cylinder
payload type from source analysis. It maps the ordinary smoothed planar gains
and gray vectors, and the full-height alpha layout's two outer cap buffers.
This is distinct from the interleaved buffers used in overlap rendering.
The payload travels through the existing corrected/blended/NN/projected result
structures without invoking a private runtime. Full Cylinder/main-SDK connection
is still pending.

Native `ai_compensateWarpedSeams` at 0x4ed94..0x4ed9c loads the ordinary extent
into s0 and stores d0 at Stitcher +0x148. That store also clears +0x14c, because
loading s0 clears the upper half of d0. Consequently `getCpstFactorsResult`
reports edge_ext_alpha_h=0 and omits all edge keys on this ordinary AI route,
even though the edge compensator participates in overlap blending. Its
non-AI counterpart explicitly stores both extents; those paths must not be
conflated when wiring the final fish-eye Cylinder renderer.

The getter at 0x58794 computes ordinary height as
max(ceil((extent-1)*float(full_overlap_height)),0), with separate subtract and
multiply. initMask's cap allocation uses fused arithmetic when the full-height
override is present. The source retains the distinct getter calculation and
rejects a cap/getter length discrepancy instead of reading past an allocation.
Actual constructor buffers +0x66e8 and +0x6708 are alpha00 and alpha01; the
+0x66d8/+0x66e0 pair is the separate secondary curve, not these exported caps.

`research_ai_cylinder_cpst_oracle.mm` independently advances original analysis,
reads original constructor cap buffers, and calls the pinned original dictionary
getter with original-analysis planar buffers. Across 12 four-frame sequences,
1,485,152 payload words match, alongside 10,701,593 analysis words, 2,614,928
overlap parameter words and 525,411,360 blended bytes. The getter probe includes
an edge map entry and confirms it is omitted when the native AI extent state is
zero. Map key/buffer association uses the restored native planar layout, rather
than invoking the entire Stitcher host and its map-copy method.

The first getter probe shallow-copied std::map objects, leaving tree sentinel
pointers aimed at the original address and crashing reference traversal. It was
fixed by constructing maps in place at the native host offsets and destroying
them after the call. This is research harness memory management, not a source
algorithm change. Original-reference hashes are written only on full success.
Existing edge histogram scheduling and explicit predecessor qualifications
continue to apply. HighPrecision, raw projection/EIS and whole-SDK independence
remain incomplete requirements.

Final source compensation-image regression passes in 16.93 s, including all
48 native Cylinder payload hashes. The real-model estimator/projected entry
regression also passes with the added payload. Full source image regression
passes ASan/UBSan with halt-on-error; composition, edge CPU, alpha and source
Metal host are instrumented, other linked CPU objects and native/GPU internals
are not. Its dyld check finds no DJI private runtime. `git diff --check` passes.
