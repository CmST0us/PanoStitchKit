> 维护说明：1.1.45 资源已从仓库移除。以下旧版命令仅适用于另行提供的外部快照，构建默认不配置旧版路径。

# 私有运行时源码替换与 1:1 验收

## 目标与当前状态

当前 OSV 视频验收：1.2.11 普通 NN/高精度 NN 加增稳，真实 8K 输入连续
16 帧，在原版视频 extractor 配置下与公开 SDK 逐位一致；GPU 输出亦一致，
两种模式可在拒绝读取 Studio 目录的环境中导出有效 8K50 Main10 视频。
这里的 16UI 标志属于独立 DNG producer，不能混作 OSV 视频要求。
完整证据与此前生产配置归属修正见 `research-high-precision-source-1211.md`
末尾。覆盖仍限于当前素材与配置，整体 1:1 迁移尚未宣告完成。

2026-09-06 确认的项目要求：将 DJI Studio 对应算法
实现到 PanoStitchKit 源码中，正式 SDK 不执行 DJI 的 framework、dylib、
派生 Mach-O bundle 或私有 metallib。复制二进制进仓库、切换私有 MNN
后端、删除 dlopen 后返回 unsupported，均不算完成算法替换。

当前验收版本已按用户要求更新为 **1.2.11（build 28782）**。历史 1.1.45
Host 和 oracle 保留各自指纹，不放宽版本检查。新数据快照位于
`resources/dji-studio/1.2.11-build28782`，不含私有可执行文件或 metallib。

OQ101 默认增稳已对新 PanoPreview 再次验证，6,606 帧及变体共 146,912 个
double 仍逐位相同；新旧离线黄金数据仅版本注释不同。普通 NN 的模型执行已
通过本地资源解包与系统 Core ML 实现，新版 dInfer 对照 460,800 个 half
全部一致。`predictImages` 已连接本地图像打包与模型推理，打包阶段另有
2,211,840 个 float 与原版逐位一致；输入仍要求已缩放至 960×96。
详见 `research-coreml-source-replacement.md`。普通 AI Sep 的 motion +
fused EMA 也已翻译为本地 Metal 源码，799,104 个时序输出 float、399,552 个融合 float 位级一致，详见
`research-ai-temporal-source.md`。系统 MPS 等权卷积与本地环绕边缘处理另有
399,552 个 float 与原版逐位一致。首帧分支已按新版 calcFlow 修正为复制历史后
跳过 EMA，并重新生成连续帧基准。模型输出布局已覆盖全部有限 half 位模式，
位移缩放有 1,225,536 个 float 与原始内核逐位一致，详见
`research-ai-model-flow-layout.md`。默认图像预处理已完成本地 render 和级联组合，
13,954,856 字节与原版内核序列一致，详见 `research-ai-image-preparation.md`。
动态接缝内部求解现有 25,920 个成本 float、720 个接缝坐标与新版逐位一致，
接缝渲染缓冲区放大另有 155,928 个整数与原版宿主一致，
详见 `research-dynamic-seam-1211.md`；辅助图像及 alpha 提取/缩放已提供本地实现，外层尺寸路由尚未接入。
普通 NN 默认链的预处理、时序滤波、warp、补偿和 Cylinder 已接入源码入口。
OQ101 Main10 SDK 和 OSV CLI 默认使用 source，显式指定 1.2.11 资源快照后
不加载 DJI 私有运行时。真实 8K50 OSV 前 6 帧已导出并通过独立解码检查，
详见 `research-ai-flow-pipeline.md`。HighPrecision 的模型、时序、Warp/Blend 和补偿参数现已接入源码链，
详见 `research-high-precision-source-1211.md`；可选分支及整条原版
像素对照仍待完成。

原版只作为研究对照，用于提取控制流、运行独立 oracle 和记录黄金数值。
正式实现和离线回归不能以原版可用为前提。系统 Metal、系统数学库等平台
能力不属于 DJI 私有实现；是否达到原版数值行为仍须逐阶段证明。

**迁移尚未完成。** `DjiOq101Main10Stitcher` 的默认全局增稳现已调用本地
`DjiOq101EisStabilizer`，不再初始化 EIS Runtime Host；显式旧版 AI Host
后端仍有私有依赖，source HighPrecision 使用系统 Core ML 与本地资源。普通资源解析已允许不携带 PanoPreview bundle。

## 本轮已翻译的 EIS 阶段

源码：`include/panostitchkit/eis_rotation.hpp`、`src/eis_rotation.cpp`。

| 原版 arm64 函数 | 地址 | 本地实现 |
| --- | --- | --- |
| rotationMul | 0x100178110 | multiplyDjiEisRotations |
| rotationInv | 0x1001782ac | invertDjiEisRotation |
| quaternionToRotation | 0x100178524 | djiEisQuaternionToRotation3d |
| EisBase::getMatrixForDirection | 0x10016f39c | buildDjiEisDefaultDirection |
| EisBase::getFineTonedRotation | 0x10016fe58 | fineTuneDjiEisRotation |
| EisBase::getMatrixForEisAndHorizontal，采样之后的 VideoMode=0 矩阵链 | 0x10016ff68 | composeDjiEisAndHorizontalRotation |

本模块不导入 runtime Host，不读取资源，不执行 dlopen。

实现保留以下不可随意改写的数值语义：

- double 行主序；四元数矩阵不先转成 float，也不补做归一化。
- 乘法先计算第 1 项，再 FMA 第 0 项，最后 FMA 第 2 项。
- 求逆使用原版伴随矩阵与行列式的求值顺序，不替换成转置。
- ARM64 `fnmadd(a,b,c)` 用 `fma(-a,b,-c)` 表达，不能写成
  `-fma(a,b,c)`；第一轮对照发现后者会改变单位矩阵逆的一个零符号，现已修正。
- 默认 D 取传入姿态组的最后一项，并使用 float 投影长度选轴。
  `53.0.0` 的第二轴为 +Y 且强制选择；其他产品的第二轴为 -Y。
  普通全景上层必须持续提供 frame0 的融合姿态组，不能改为当前帧或
  DirectionLock 的 SQUAD 状态机。
- 默认 D 的旋转向量转四元数保留 `1e-9` 阈值；不以简化 yaw 公式替代。
- E 的矩阵链保留所有中间乘法与求逆，不以代数等价关系约分。

设原生校准状态字段为 R90、R120、R760、R7a8、q810、q850；Q 为已经采样的
四元数转换后的矩阵。这里只记录数学关系，实际执行仍按上述舍入顺序：

```text
B = R7a8 * (R90 * (R120 * R760))
F = B * ((R(q850) * (Q * R(q810))) * inverse(B))
E = (R(q810) * inverse(B)) * inverse(F)
```

参数字段暂以原始偏移命名。默认单位值不代表真实相机的标定；EisInit 对这些
字段现由 `makeDjiOq101EisFineTuning` 从 OSV 标定计算，正式运行无需读取原对象。

## 验证证据

oracle：`tools/research_eis_rotation_oracle.cpp`，不进入默认构建。
原版 bundle SHA-256：
`c9eca0d225137107c8524b90352f6ad742f46d4a546f434d5ff0c630929b0b6e`。

在本机 macOS arm64 / Apple Clang 上，对原版直接调用 512 组输入。
每组比较 multiply、inverse、quaternion、fine-tuning、E、普通 D、53.0.0 D
七项，每项 9 个 double；**32,256 / 32,256 个值位型一致，含零符号**。
输入包括不同长度的非恒定姿态组、单位与非单位四元数、轴退化/等长、负零、
`1e-9` 分支两侧及非正交可逆矩阵。

旋转 oracle 单独覆盖采样后矩阵链；另由
`tools/research_oq101_stabilizer_oracle.cpp` 对完整原版初始化和逐帧 getter 验证：
真实 OQ101 素材 6,606 帧的采样四元数、D、E，以及 32 组标定变化和 32 组
采样变化，共 **146,912 个 double 位型一致**。初始化变体覆盖外参、非单位
四元数、校准启用标志与双镜头温度阈值；采样变体覆盖 500/1000/2000/3000 Hz、
8 种 vsync phase、曝光与前组不足/缺省。前 8 帧及采样变体的原版结果固化于
`tests/oq101_eis_golden.hpp`，离线测试还覆盖顺序、reset 和非法输入。

`eis_stabilizer.cpp` 实现 OQ101 / VideoResource=0 / VideoMode=0 / calcMode=0、
默认 direction_lock=false 的状态对象。采样保留 959/1920 的固定中心、float
行时间、整数 period/8、前组补齐和原版 SLERP 的 FMA 顺序。初始化使用原版
3.141592653 弧度常量，`10.1.0` 仅在双镜头 calibration_temperature 均 >=1 时
使用 camera_imu_extrinsic；该产品不按通用校准布尔标志决定此分支。
显式 DirectionLock 和其他产品模式尚未通过这个新入口完成验收。

独立增稳测试实际加载镜像仅包含系统库，没有 DJI 私有镜像：

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude tests/test_eis_stabilizer.cpp \
  build/libpanostitchkit.a -lz -o build/panostitchkit_eis_stabilizer_standalone
./build/panostitchkit_eis_stabilizer_standalone
otool -L build/panostitchkit_eis_stabilizer_standalone
```

前 32 组原版结果固化于 `tests/eis_rotation_golden.inc`，离线回归逐位比较
2,016 个 double，另检查奇异矩阵、NaN/Inf、溢出与空方向锚错误。
这些黄金值来自原版输出，不由被测函数生成。不同平台 libm 的三角函数结果
尚未验证，不把本机位级结果推广成所有平台保证。

完全不链接 SDK 其他模块、也不读取 DJI 资源的复现方式：

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tests/test_eis_rotation.cpp src/eis_rotation.cpp \
  -o build/panostitchkit_eis_rotation_standalone
./build/panostitchkit_eis_rotation_standalone
otool -L build/panostitchkit_eis_rotation_standalone
```

重新采集黄金值前必须确认上面的 bundle 指纹；探针 stdout 为 C++ 黄金数组，
stderr 为差异统计。只有退出码为 0 且输出完整时才更新已提交的 fixture。

```sh
xcrun clang++ -O2 -std=c++17 -ffp-contract=off -Iinclude \
  tools/research_eis_rotation_oracle.cpp src/eis_rotation.cpp \
  -o build/research_eis_rotation_oracle
./build/research_eis_rotation_oracle \
  /absolute/path/to/external-dji-1145/runtime/PanoPreview.full.bundle \
  > build/eis_rotation_golden.inc
```

完整 OQ101 对照工具需链接已构建的本库，原版日志独立保存；黄金头文件只在全部
比较成功之后写出：

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_oq101_stabilizer_oracle.cpp build/libpanostitchkit.a -lz \
  -o build/research_oq101_stabilizer_oracle
./build/research_oq101_stabilizer_oracle \
  /absolute/path/to/external-dji-1145/runtime/PanoPreview.full.bundle \
  /absolute/path/to/input.OSV build/oq101_eis_golden.hpp \
  > build/oq101_stabilizer_oracle.log
```

## 尚待替换的正式依赖

| 范围 | 现有入口 / 依赖 | 后续必要工作 |
| --- | --- | --- |
| EIS 其他模式与显式方向锁定 | dji_eis_runtime.cpp / PanoPreview.full.bundle | 默认 OQ101 已替换；继续验证其他模式，最终将研究 Host 移出正式构建 |
| ordinary AI Sep | 默认源码主链；旧 pis_flow_ai_sep.cpp Host 显式保留 | 源码默认分支已接通；继续整条原版像素对照及可选分支验收，最终移出旧 Host |
| CPST 参数生成 | 源码 AI 补偿与 Cylinder payload | 普通 NN 参数及导出布局已有原版对照；继续实际主链整体校验及其他模式 |
| dynamic Sep | pis_flow_ab_sep.cpp | 翻译并行共享上下文、流与融合状态，不继续执行私有 selector |
| traditional 完整补偿 | traditional_compensation.cpp | 翻译 LSC、Compensator、NNColor 的生产顺序与时域状态 |
| DEVICE_TYPE 3 AI | pis_flow_ai_ab.cpp | 独立 AB 模型、预后处理、状态及控制流复刻 |
| HighPrecision | high_precision.cpp、high_precision_compensation.cpp | 八个新版模型已完成源码资源解包对照和系统加载；继续 StepA、补偿、StepB、模型预测与时序状态，见 research-high-precision-source-1211.md |
| Raw | raw_stitcher.cpp | 复刻已证实的原版可达行为与失败边界；不能以修改模型后的成功代替原版行为 |
| 完整入口与分派 | oq101_main10_stitcher.cpp、stitcher.cpp | 将验证通过的本地算法接回主链，最终从 SDK 构建移出私有 Host |

## 完成条件

1. 同样的输入像素、元数据、模型权重、配置和初始状态，逐阶段对照原版。
   确定性阶段按位比较；现有“误差小于 9e-5”等近似证据不能当作位级验收。
2. 覆盖首帧、连续帧、reset/重新初始化、裁剪边界、模式选择和错误路径。
   原版本身存在不稳定输出的模式须先记录其条件，不能擅自改用宽松容差。
3. 在没有 DJI 应用、framework、dylib、私有 metallib 和派生 bundle 的环境中，
   同一正式 SDK 入口成功处理真实素材；检查实际加载镜像及文件访问。
4. 将私有 Host 移出正式构建，只保留显式启用的独立研究 oracle。
5. 以同源解码像素比较完整拼接/增稳结果，再单独验证编解码及色彩管理；
   不能用编码后的视觉相似替代算法 1:1。

## 1.2.11 增稳复验

原始 PanoPreview SHA-256：
`b652c6d991e9f3416deea1a34822e80c61ddc8b72496ed6b8da01b49557599b3`。
研究派生 arm64 bundle SHA-256：
`c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f`。
生成工具 `tools/prepare_eis_oracle_bundle.py` 只改变 Mach-O filetype 并重新进行
ad-hoc 签名，text/data 不变；输出留在 build 研究目录，正式 SDK 不读取它。
`research_oq101_stabilizer_oracle` 识别新旧两个精确指纹并在黄金输出中记录实际
版本。新版本全片与变体比较仍为 `frames=6606 compared_double_values=146912
bit_mismatches=0`，本地增稳源码无需修改即可沿用。

普通 AI 的模型后处理模块已通过 `DjiAiFlowPostprocessor` 按新版顺序连接；
组合后处理现有 2,420,160 个最终光流 float 与原版序列逐位一致，尚不包含视频模型输入及 warp，详见 `research-ai-flow-pipeline.md`。

图像到光流已由 `DjiAiFlowEstimator` 连通，模型使用项目数据与系统 Core ML。
两种格式/网格及片段生命周期测试通过；原始鱼眼投影和最终全景输出仍未接入。

普通 NN warp 内核现已本地实现并通过 6,122,752 字节原版对照，
详见 `research-ai-warp-source.md`；完整输出链及高位深尚未完成。

普通 NN warp 的每帧 alpha 阈值已本地实现并连接，10,640 个 float 与新版
原始内核逐位一致；这不等同于完整全景链完成。

`DjiAiFlowEstimator::processAndWarp` 已连接图像估计、阈值与双图变形，
实际模型集成测试通过；输出仍为两张对齐图像，补偿及最终合成尚未完成。

`SeamBlendShader` 无补偿分支新增 24,318,400 字节位级对照；
带补偿输出、NNColor 和 HighPrecision 仍未完成。

新版带颜色补偿的接缝混合内核已由 `blendDjiAiCompensatedImages` 本地实现，
64 张图像、50,733,952 个输出字节与 1.2.11 原版逐字节一致。该接口显式接收
补偿参数；参数生成、NNColor、HighPrecision 和完整无私有 Host 全景链仍未完成。

补偿器的垂直权重曲线生成已本地恢复：72 条曲线、107,074 个 float 与新版
原始函数逐位一致，独立测试仅链接系统库。权重缓冲区布局、图像统计和完整
增益求解尚待迁移；详见[补偿参数源码恢复](research-compensation-source.md)。

渲染尺寸分支的补偿权重布局已由 `createDjiCompensationAlphaLayout` 恢复，
36 组原版 initMask 的六个输出缓冲区、219,918 个 float 逐位一致。
图像统计、逐帧增益、DSP 分支和完整全景链仍待恢复。

补偿直方图预处理已由 `collectDjiCompensationHistogram` 本地恢复，36 组输入的
36,477,600 个比较掩码字节及 877,800 个统计值与新版原始内核完全一致。
完整统计、增益求解、高精度及无私有 Host 全景链仍未完成。

补偿统计的 GPU 预处理与 CPU 归约已连接，并与新版原始 `statHistInfo` 对照：
54 组输入的 43,056 个灰度 float、165,888 个直方图 int 完全一致。
边缘补偿回调、其余统计、增益求解和完整全景链仍待恢复。

补偿边界搜索之前的双向灰度平滑已本地恢复，48 组输入、229,056 个 float
与新版原始函数逐位一致；峰值筛选、有效区域判断及完整全景链仍待恢复。

峰值驱动的补偿分块调整已本地恢复：48 组配置、66,450 个整数与新版
`updateIdxEndBuf` 完全一致。峰值提取、有效区域判断和完整全景链仍待恢复。

有效区域判断已由 `evaluateDjiCompensationAreas` 本地恢复，48 组配置、
13,440 个标记及统计值与新版 `searchValidArea` 完全一致。
峰值提取、增益求解与完整全景链仍待恢复。

完整补偿边界搜索已由 `searchDjiCompensationBoundary` 连接，80 组原始
`searchBoundary` 对照、424,399 个中间结果及输出值一致；离线和独立测试通过。
其余灰度/颜色统计、增益求解与完整全景链仍待恢复。

完整灰度统计已由 `calculateDjiCompensationGrayStatistics` 本地恢复，640 组原始
`statGrayInfo` 对照、2,004,352 个输出值逐位一致，覆盖历史均值和全部五种分类。
颜色统计、增益求解、HighPrecision 与完整无私有 Host 全景链仍待恢复。

颜色统计已由 `collectDjiCompensationColorStatistics` 本地恢复：192 组独立输入
和 24 组图像派生统计输入，共 698,624 个输出值与新版 `statColorInfo` 逐位一致。
增益求解、边缘补偿、HighPrecision 与完整无私有 Host 全景链仍待恢复。

增益求解前的参数调整已由 `adjustDjiCompensationGainFactors` 本地恢复，
512 组配置、83,776 个输出值与新版原函数逐位一致，默认配置也已核对数据段。
实际增益求解、后处理、HighPrecision 和完整无私有 Host 全景链仍待恢复。

完整分块增益求解已由 `calculateDjiCompensationGains` 本地恢复：768 组输入，
125,664 个增益和分类值与新版完整 `calcGains` 逐位一致，保留历史增益和块间范围状态。
增益后处理、边缘补偿及完整无私有 Host 全景与增稳连接仍待完成。

增益后处理的无效分块插值与异常增益处理已本地恢复。两个原函数独立对照
211,712 个值，按原顺序串联对照另 104,832 个值，均逐位一致。
后续时间/空间平滑、列增益生成及完整全景与增稳连接仍待完成。

时间增益平滑已由 `smoothDjiCompensationTemporalGains` 本地恢复：768 组输入、
126,336 个输出值与新版原函数逐位一致，保留历史匹配、弱匹配回退与峰值边界行为。
历史刷新、空间平滑、列增益生成及完整全景与增稳连接仍待完成。

补偿历史刷新已由 `refreshDjiCompensationHistory` 本地恢复，保留每块均值连续
24 次更新、直方图历史混合及清零范围。768 组独立输入与 128 条六帧的时间平滑/刷新序列，
共 8,544,768 个输出值与新版原函数逐位一致。空间平滑、列增益生成及完整全景连接仍待完成。

分块空间平滑已由 `smoothDjiCompensationSpatialGains` 本地恢复：768 组输入、
165,024 个输出值与新版原函数逐位一致，保留非对称双向遍历和首尾增益/均值修复。
列增益生成、列级平滑及完整全景拼接与增稳连接仍待完成。

列增益生成已由 `extendDjiCompensationGains` 本地恢复：512 组输入、48,108,864 个
输出值与新版原函数逐位一致，包含渲染和 DSP 两条路径及不同边界权重。
列级平滑、完整补偿串联及全景拼接与增稳连接仍待完成。

列级平滑已由 `smoothDjiCompensationColumnGains` 本地恢复：512 组输入、64,419,840 个
输出值与新版原函数逐位一致，包含双向缓冲状态、DSP 路径和平面参数导出条件。
完整后处理串联、边缘补偿及全景拼接与增稳连接仍待完成。

完整六步增益后处理已由 `postprocessDjiCompensationGains` 本地连接：直接对照新版
完整 `postProcessGains`，320 组输入、23,524,912 个输出值逐位一致。
串联验证修正了负中间均值与 0..4 历史分类标记的接口校验。统计/求解/历史刷新整链、
边缘补偿及完整全景拼接与增稳连接仍待完成。

补偿器的参数调整、求解、完整后处理和历史刷新已由 `solveDjiCompensationFrame` 连接。
320 组独立输入及 80 条四帧序列，共 24,530,608 个输出值与新版连续 CPU 阶段逐位一致。
完整图像统计连接、边缘补偿及全景拼接与增稳整链仍待完成。

已增加 `analyzeDjiCompensationImages`，连接准备好的 DSP 图像统计、求解与历史更新。
四条四帧序列的 797,184 个图像派生统计 CPU 输出与原版一致，源码测试未加载私有库。
此对照前半段使用源码统计，尚不能证明完整原版 calc 整链一致；DSP 准备、完整原版
图像路径对照、边缘补偿及全景拼接与增稳仍待完成。

图像统计参考已升级为全原版 GPU/CPU 路径：六条四帧序列、1,867,264 个准备好的
DSP 图像到补偿参数/历史输出值逐位一致，包含默认 1920 列、64 块几何。
DSP 裁剪缩放、边缘补偿、最终全景图像与增稳整链仍待完成。

DSP preparation update (1.2.11 build 28782): `prepareDjiCompensationImages` now
contains source Metal crop/resize and the recovered system MPS Gaussian blur
(sigma 1.5, clamp). 48 original crop-method comparisons plus system blur cover
68,411,264 exact image bytes; offline golden tests do not load DJI libraries.
This adds the preparation stage before `analyzeDjiCompensationImages`; the full
native constructor/calc, Edge compensation and panorama/stabilization integration
remain unfinished.

Edge output update: native 1.2.11 EdgeCompensator block-to-column expansion and
bidirectional smoothing are now source C++ (`edge_compensation.cpp`), including
signed-offset planar exports and extent gating. 512 original-method sequences,
28,281,600 bit-exact float comparisons, independent system-only linkage and
ASan/UBSan pass. Upstream edge statistics/solver/history and final panorama,
HighPrecision/NN/stabilization integration remain unfinished.

Edge CPU update: source now includes fixed-64-block outlier handling and
histogram-dependent block spatial smoothing. 768 native comparisons cover 294,912
bit-exact floats, including original pair-zeroing and asymmetric reverse-group
selection. This extends the completed edge column stage; interpolation, temporal
history, upstream statistics/solver and full SDK integration are still pending.

Edge history update: source `refreshDjiEdgeCompensationHistory` now matches native
1.2.11 history saving and per-frame reset. 384 independent calls and 64 six-frame
sequences compare 8,094,252 values bit for bit. Temporal blending itself, edge
interpolation/statistics/solver and full SDK integration remain pending.

Edge temporal update: source temporal selection/mixing and its six-frame connection
to history refresh match 8,094,252 native values. The original reads overlap[-1] at
its first candidate; the source exposes an explicit safe guard and the reference
covers guards 0 and 1. Actual constructor allocation predecessor is still unknown,
so these stage results are conditional on the supplied guard, not whole-SDK parity.

Edge postprocess update: invalid-block interpolation is restored (512 cases,
196,608 exact floats). A source wrapper now connects the entire edge postprocess
sequence and matches whole native postProcessGains on 128 cases/4,785,280 floats.
This remains conditional on the explicit predecessor guard for the original
out-of-bounds read. Edge image statistics/solver and full SDK integration remain.

Edge statistics update: source now restores searchValidArea (512 cases, 131,072
exact values) and statGrayInfo (512 cases, 1,146,880 exact floats). Area discovery
resets previous classes to 1 and can produce native NaN mismatch for degenerate
inputs; both behaviors are preserved. Upstream image kernels, boundary discovery,
gain solving and full SDK integration still remain.

Edge boundaries update: source endpoint/group adjustment matches 512 original
calls (98,304 integers); complete filtered-curve boundary search matches 128
whole native searchBoundary calls including area classification. Image-statistics
kernels, edge gain solving and constructor/full SDK integration remain pending.

Edge GPU update: source now restores CmpValidArea's half-precision comparison mask,
system MPS column reduction and source float-to-integer scatter. 60 whole native
method calls match 42,617,808 mask bytes and 117,576 count values. Widths below 32
are rejected because the original dispatch exceeds its threadgroup limit there.
Light statistics, edge gain solving and full SDK integration are still pending.

Edge light update: source now implements EdgeStatLightInfoShader's curves,
histograms and eight-region Y/Cr/Cb/count planes. 144 cases / 9,149,328 values
match the unchanged original kernel using a single SIMD group. The original
multi-SIMD dispatch has an initialization race that can lose histogram counts;
the source adds a barrier, and full original-dispatch parity is not claimed.
See research-compensation-source.md for the reproducer and precise qualification.
Edge gain solving and complete SDK integration remain pending.

Edge region-reduction update: calcGains' initial column-to-block aggregation now
has a source implementation. 512 whole-native-method calls provide 2,097,152
bit-exact intermediate means/validity values. Gain selection after this phase,
class mutation, carried-gain behavior and full SDK integration are still pending.

Complete edge solver update: the remaining calcGains branches are now source,
including previous-gain reads, class mutations, brightness limits and chroma
scaling. 1,536 complete original calls match 6,979,584 final/intermediate words.
The public solver consumes the restored GPU light-info layout. Connecting all
edge image preparation, solver, history and rendering stages into the SDK is
still required; HighPrecision/NN/simultaneous EIS are not yet independently proven.

Connected CPU edge frame update: boundary search, gray statistics, gain solving,
postprocessing and history refresh are now one source API with immutable input
state. 64 independent four-frame native/source chains match 13,527,098 words.
The native temporal predecessor is still explicitly supplied; GPU statistics are
synthetic inputs here. Real-image integration and full SDK independence remain
unproven requirements.

DSP image edge integration update: source GPU mask/light statistics now feed the
source CPU frame chain through analyzeDjiEdgeCompensationImages. Eight four-frame
native/source image sequences match 1,690,690 words. Fixtures are prepared DSP
images; single-SIMD reference scheduling and the explicit temporal predecessor
remain qualifications. Raw-camera preparation, constructor state, final rendering
and whole-SDK HighPrecision/NN/EIS independence remain unfinished.

Separate correction render update: source now restores
AiCompensateSeamsWithEdgeRenderShader as a two-target render pass before blending.
96 pairs / 104,087,296 bytes match the original pinned fragment and vertex shaders.
This is a shader-stage result in RGBA/BGRA8; complete host integration, higher bit
depths, raw-camera preparation and full HighPrecision/NN/EIS independence remain.


## 可重定位 SDK 安装包验收

CMake 新增 install/export 和 PanoStitchKitConfig：静态库、公开头文件、
1.2.11 数据和已构建的 OSV CLI 可安装到独立前缀，外部项目通过
find_package(PanoStitchKit CONFIG REQUIRED) 导入。系统 Framework 在
安装导出中按名称链接，Zlib/FFmpeg 在消费机重新查找；不把构建机的
Xcode SDK 路径写死进导入目标。PanoStitchKit_RESOURCE_ROOT 基于当前
安装位置计算，正式 source 入口仍显式接收运行时资源路径。

默认 CMake/Make verify-dji-resources 改为校验 1.2.11，旧版研究校验
保留为 verify-dji-resources-1145。PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT
可覆盖构建/安装数据根；PANOSTITCHKIT_INSTALL_RESOURCES=OFF 可省略数据
安装，但使用者仍必须提供正确的数据。README 已补完整安装与导入说明。

验证记录：build/install_package_configure_1211.log、
build/install_package_final_build_1211.log、build/install_package_1211.log，
以及 CMake/Make 的 verify_resources_default_1211.log /
make_verify_resources_default_1211.log 均成功。安装后将整个前缀从 build
移动到仓库外临时目录，在独立 CMake 工程仅通过安装包目标编译回放程序。
build/installed_consumer_configure_1211.log 确认资源变量解析到移动后位置；
build/installed_consumer_build_1211.log 构建成功。位置记录于
build/installed_consumer_paths_1211.json；安装副本 SHA256SUMS 全部通过
build/installed_resources_verify_1211.log。

外部程序在同时禁止读取 /Applications/DJI Studio.app 和整个项目仓库的
sandbox 中，使用安装包资源及仓库外输入/参考硬链接运行普通 NN 两帧。
build/installed_consumer_runtime_1211.log 退出 0：235929600 个 half word
与当前完整原版视频参考全部一致，每帧 private_libraries=0。
这证明该安装包不依赖源码树或 Studio 才能执行已验证的普通 NN+EIS 路线。
高精度同一安装包验证已启动，须等待运行结果后补录。


高精度独立安装包运行现亦退出 0：
build/installed_consumer_hp_runtime_1211.log 比较两帧 235929600 个 half word，
全部逐位一致，private_libraries=0。该运行与普通 NN 使用相同的仓库外
安装包、独立构建程序和 Studio/源码仓库双重访问拒绝策略。由此，两种
NN 模式加增稳的独立安装包路线均已实际验证；整段时序对照仍在继续。


输出视口/接缝解耦修复后已重新安装 SDK、重新链接仓库外消费程序。
build/installed_consumer_4k_geometry_1211.log 在同时拒绝读取 Studio 与
源码仓库的条件下退出 0，4K 普通 NN 两帧 58982400 个 half word 全部
与完整原版参考一致。安装记录 build/install_seam_viewport_fix_1211.log，
外部构建记录 build/installed_consumer_geometry_build_1211.log。
