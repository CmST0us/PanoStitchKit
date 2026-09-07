# HighPrecision 1.2.11 源码替换：模型资源与执行接口

目标为 DJI Studio 1.2.11 build 28782。旧版 HighPrecision Host 的版本锁不变，
本文不把旧 Host 成功视为新版源码替换完成。

## 资源解包对照

研究工具 `tools/research_high_precision_models_1211.mm` 对新版全部 8 个
HighPrecision 模型包逐文件调用版本锁定的 dInfer 原版解包函数，并与
`decodeDjiDInferModelResource` 比较。40 个文件、33,646,611 个解包字节
全部一致。使用的 dInfer SHA-256 为
`41803ee482109bd3c11f4aabc31ce939607a9edf66cc50387331885d455381d3`。
模型来源为仓库 `resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model`。

这证明已有减法解包器也适用于这些 HighPrecision 模型数据，而不需要执行
ml_fis。不能据此推断全部配置文件或其他版本的编码契约。

原版对照进程还将源码解包结果写入临时模型目录，经系统 Core ML
`MLComputeUnitsAll` 成功加载全部 8 个模型。每个资源的原始/解包 SHA-256、
字节数、实际 Core ML 输入输出形状和类型保存在
`tests/high_precision_models_1211_golden.json`。临时目录由 RAII 清理。
第二个不加载 dInfer 的独立进程也成功加载全部 8 个模型，前后 dyld 审计
均无 DJI 私有库。其 40 个文件哈希和全部 Core ML 输入输出描述与原版
对照进程报告完全一致。报告明确记录 native_decode_compared=false、
models_loaded=true。这些加载检查没有调用模型预测，不证明推理数值一致。

## 已恢复的模型接口

所有模型公开接口均为 Float32 multi-array；模型内部存储精度由模型自身决定。

- NNBackbone 输入 image_00、image_01，均为 `[1,3,96,768]`。
  输出 features_s16_00/01 `[2,192,6,48]` 和
  features_s8_00/01 `[2,192,12,96]`。
- NNFlow 有 19 个输入：两张图像、两个方向各三个历史时刻的 s16/s8 特征、
  两个历史 flow `[1,2,96,768]`、iter_context_s16 `[1,64,6,48]`、
  iter_context_s8 `[1,64,12,96]`、is_first_frame `[1]`。
  输出 flow_00/01 `[1,2,96,768]`。
- WithoutBlending 接受两张高分辨率图像、两个低分辨率 flow 和两个
  `[1,3,96,768]` mask，输出两张 warped image 和两个 warped mask。
- OnlyBlending 接受上述四个 warp 输出，返回 stitched `[1,3,H,W]`。
  后两类各有 H×W 为 384×3840、600×6000、768×7680 的模型。

新版 ml_fis SHA-256 为
`1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b`。
其 arm64 静态证据与接口对应：InferFramework::Init 位于 0x1ee94，
NnBackboneProcess 位于 0x203f0，NnFlowProcess 位于 0x20500；StepA/StepB
分别位于 0x21564/0x22694。Backbone getter 的四个特征名称与 Core ML
实际输出描述一致。完整反汇编保存在本地 build/ml-fis-1211-arm64.txt。

## 复现

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_models_1211.mm src/dji_model_resource.cpp \
  -framework Foundation -framework CoreML -o build/high_precision_models_1211_audit

# 原版资源逐字节对照及系统模型加载：
build/high_precision_models_1211_audit \
  resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model \
  build/high-precision-models-native-1211.json \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib'

# 不加载 DJI 私有库的独立进程；前后均审计 dyld 镜像：
build/high_precision_models_1211_audit \
  resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model \
  build/high-precision-models-source-1211.json
```

末尾添加 `--decode-only` 可独立运行资源对照，不等待 Core ML 模型加载。
该模式明确记录 `models_loaded=false`，不可用其结果证明模型加载成功。

## 模型资源阶段的历史待办

以下记录资源解包阶段的状态；后文记录各项实现和验证进展，不代表当前入口状态。

CV_8UC4 的归一化/反归一化已在下文对照。仍需恢复实际输入缩放、
三帧特征缓存、历史 flow 与
迭代上下文更新，逐阶段对照模型预测，连接 StepA、补偿、StepB，最后接入
Main10/EIS 并验证全景像素。当前 HighPrecision 正式入口仍为旧私有 Host。

## 源码图像到 tensor 转换

新增 `packDjiHighPrecisionTensor`，实现新版
`ImageStitcher::ConvertMatToTensor`（arm64 VA 0x21804）的 CV_8UC4 分支。
输入为带 stride 的 BGRA8/RGBA8，输出连续 `[1,3,H,W]` float RGB，
或者 alpha 归一化后的三个相同平面。该函数不做 resize，不改写输入或历史。
RGBA 仅表示此底层函数的通道开关，不能据此扩大整个 HighPrecision Host
的格式接受范围。其他像素类型分支尚未翻译。

原版先 cv::split 为连续通道，然后调用 cv::Mat::convertTo。颜色 scale 的
原始 double 位型是 0x3f80101010101010（2/255），偏移 -1；alpha scale
为 0x3f70101010101010（1/255），偏移 0。OpenCV 的 cvtScale8u32f
（VA 0xab894）先将 scale 收窄为 float。输出和输入地址不同，至少 8 个
元素时进入 FMLA SIMD；末尾不足 8 个时回退起点到 N-8，重新覆盖最后
8 个元素，因此整个连续平面都使用 FMA。不足 8 个元素才使用分开的
FMUL/FADD。源码保留该分界，小平面用明确的中间 float 舍入。

初版统一 FMA 在 1×1 失败，统一分离乘加又在 7×3 失败；随后按上述
原版控制流修正。不得将实现简化为统一归一化表达式。

`research_high_precision_tensor_oracle.mm` 以版本锁定的新版 ml_fis
直接调用原版转换函数，使用原版 cv::Mat 构造/析构和外部带 padding 输入。
研究对象仅提供函数实际读取的 is_bgr、三通道数、CV_8UC4 类型字段，不
构造完整模型管线；因此结论限于转换阶段。每种尺寸覆盖两种通道开关和
颜色/alpha 两种模式，尺寸包括 1～9 个像素、跨行小平面、256 字节值域、
257×3、768×96、3840×384。共 18,593,700 个 float 与原版逐位一致。

原版哈希固化于 `tests/high_precision_tensor_golden.hpp`。离线回归还检查
输入/padding 不变、空视图、过短 stride、非四通道格式、尺寸溢出及 macOS
进程无 DJI 私有库。CMake 测试通过；直接对本转换与测试编译的 ASan/UBSan
运行也通过，halt-on-error 已开启。模型推理、resize 和完整 StepA/StepB
不在本次 sanitizer 或数值对照范围内。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_tensor_oracle.mm src/high_precision_tensor.cpp \
  -framework Foundation '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/high_precision_tensor_oracle
build/high_precision_tensor_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  build/hp_tensor_golden.hpp
ctest --test-dir build/cmake-eis-rotation \
  -R '^panostitchkit_high_precision_tensor_tests$' --output-on-failure
```

## 源码 tensor 到图像转换

新增 `unpackDjiHighPrecisionTensor`，对应新版
ImageStitcher::ConvertTensorToBuffer（VA 0x224c8）的 CV_8UC4 输出。
实际 vtable 位于 0x3f9a48；BGRA/RGBA 分派到
MacOs::NchwToBgraU8（0x22ee0）和 NchwToRgbaU8（0x22fb4）。
输入为 RGB 三个连续 float 平面，输出为紧密 BGRA/RGBA，alpha 固定 255。

每个颜色值先执行 float FMUL(value,127.5)，再执行独立 FADD(127.5)，
随后 FRINTZ、FCVTZU、两次非饱和 XTN。源码显式保留中间 float 舍入。
因此先按 ARM 无符号 32 位转换规则处理值，再取低 8 位，不能用饱和
8 位转换替代。NaN 和负值转为零；正溢出/正无穷先转 UINT32_MAX，再取
低字节 255；普通超过 255 的整数按低字节截取。源码避免对非有限值或
超出 uint32 范围的 float 直接作 C++ 整数转换，以免引入未定义行为。

原版每次读写 8 个像素，循环不处理剩余不足 8 个的情况。源码 API 要求
像素总数为 8 的倍数并拒绝零尺寸、形状不匹配、非法格式和尺寸溢出，
不会复刻越界读写。这涵盖当前三种正式 HighPrecision seam 尺寸。

`research_high_precision_output_oracle.mm` 直接运行原版完整分派函数，
使用真实 MacOs vtable 和对齐的输入 tensor，不执行模型初始化。
7 种尺寸 × 2 种通道顺序 × 3 种数据分布，共 43,457,664 个输出字节
全部一致。数据包括归一化及越界值、量化边界和相邻 float、伪随机完整
float 位模式，以及显式 NaN、正负无穷、负零、正负最大有限值。
这里没有验收原版未对齐输入时的额外 scratch-copy 分支。

输出基准保存在 `tests/high_precision_output_golden.hpp`，与输入基准一起
由 `panostitchkit_high_precision_tensor_tests` 验证。回归检查输入 tensor
不变（包括 NaN 位型）、图像布局、无效尺寸/格式/元素数及无私有库加载。
CMake 回归与转换源码/测试的 ASan+UBSan 均通过；原版函数及整个模型
流水线不属于 sanitizer 的覆盖范围。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_output_oracle.mm src/high_precision_tensor.cpp \
  -framework Foundation '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/high_precision_output_oracle
build/high_precision_output_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  build/hp_output_golden.hpp
```

## 预处理的第一层 Gaussian pyramid

新版 ImageStitcher::PreProcess（VA 0x21b78）的顺序已从调用点确认：

1. 对两张输入分别 cv::pyrDown，显式目标为输入宽高各自整数除以 2，
   borderType=4（REFLECT_101）。结果保存在对象 +0x2f8、+0x358 的 Mat。
2. 分别 cv::resize 到对象 +0xc4 的网络尺寸，插值标志 3（INTER_AREA）。
3. 对缩放结果先生成两张颜色 tensor，再生成两个三通道 alpha mask。

新增 `downsampleDjiHighPrecisionPyramid` 实现第一步，处理四个字节通道。
使用 `[1,4,6,4,1]` 横纵权重，对完整二维整数和统一执行 `(sum+128)>>8`。
中间不收窄为字节；边界使用不重复边缘的反射，保留奇数输入的 floor 尺寸。
显式拒绝任一输入维度小于 2（目标会为零）、非四通道格式或无效视图。

`research_high_precision_pyramid_oracle.mm` 直接调用锁定新版 ml_fis 的
cv::pyrDown（VA 0x1e02c0），输入/输出 Mat 均由其原版构造及析构，
不依赖系统另装 OpenCV。使用与实际 PreProcess 一致的尺寸和 border 参数。
12 种尺寸、两种通道顺序共 21,964,208 个输出字节与源码全部一致，含
2×2 最小值、窄边、奇数尺寸、带 padding 输入，以及三种正式尺寸
3840×384、6000×600、7680×768。基准保存在
`tests/high_precision_pyramid_golden.hpp`。

CMake 的 HighPrecision 回归已覆盖输入/输出转换和 pyramid，全部通过。
对上述源码与测试直接编译的 ASan/UBSan（halt-on-error）也通过；源码
回归进程未加载 DJI 私有库。第二步 INTER_AREA、两级组合与实际模型
推理尚未由此对照证明，不能将本阶段当作完整 PreProcess 已完成。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_pyramid_oracle.mm src/high_precision_prepare.cpp \
  src/high_precision_tensor.cpp \
  -framework Foundation '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/high_precision_pyramid_oracle
build/high_precision_pyramid_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  build/hp_pyramid_golden.hpp
```

## INTER_AREA 与完整 CV_8UC4 PreProcess

`resizeDjiHighPrecisionArea` 已恢复第二级缩放，支持四字节通道下采样。
整数比例走整数累加及 float 比例转换；2×2 的专用路径使用 `(sum+2)>>2`。
非整数比例按新版 computeResizeAreaTab（VA 0x1f1e70）建立重叠系数：
比例经 `1/(dst/src)` 计算，位置/区间使用 double，端点保留 1e-3 阈值，
权重收窄为 float。横向及纵向累加均保留独立乘法和加法，最后按最近偶数
舍入并限制到字节范围。未实现 INTER_AREA 的放大分支；正式三组尺寸均为下采样。

直接 cv::resize（VA 0x1f2524）原版对照涵盖 10 组几何 × 两种通道顺序
× 三种样本（变化梯度、伪随机字节、棋盘），共 5,339,808 个字节一致。
包括三种正式 pyramid 输出到 768×96 的比例，以及小尺寸、整数/非整数比例。
结果存于 `tests/high_precision_area_golden.hpp`。

新增 `prepareDjiHighPrecisionImage`，依次执行 pyramid、768×96 area
缩放、RGB tensor 和三平面 alpha mask 生成。返回缩放图像及两个 tensor，
无需私有库或模型对象；不更新历史状态。

`research_high_precision_prepare_oracle.mm` 直接调用新版完整
ImageStitcher::PreProcess，使用原版构造的输入及两个持久 pyramid Mat，
配置真实 768×96 网络尺寸、三个颜色通道和 CV_8UC4。原函数在内部完成
两张图的缩放与四个 tensor 输出；源码分别处理两张图进行比较。三种正式
输入尺寸、两种通道顺序、三类样本，共 15,925,248 个 float 位型全部一致。
完整组合基准为 `tests/high_precision_prepare_golden.hpp`。这比串接独立
阶段的自洽比较更强，但依然只覆盖预处理，不涵盖模型推理和时序状态。

CMake 的 HighPrecision 回归已包含 area 独立基准、完整组合基准及无效
输入检查；已通过。运行时审计未发现 DJI 私有库。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_prepare_oracle.mm \
  src/high_precision_prepare.cpp src/high_precision_tensor.cpp \
  -framework Foundation '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/high_precision_prepare_oracle
build/high_precision_prepare_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  build/hp_prepare_golden.hpp
```

将上面工具文件和可执行文件中的 `prepare` 替换为 `area`，即可复现独立
INTER_AREA 对照。源码编译需要同时包含 prepare.cpp 与 tensor.cpp。

转换、预处理源码和整个 HighPrecision 离线测试直接编译的 ASan/UBSan
也通过（halt-on-error）。覆盖 area 与组合的新增路径；不包含原版动态库、
模型预测或 GPU 执行。

## NNFlow 输入的跨帧状态

新增 `prepareDjiHighPrecisionFlowInputs`，恢复新版 ExecInfer
（VA 0x21dd8）在 Backbone 与 NNFlow 调用之间的状态准备。接口为纯函数：
接收当前四组 Backbone 特征，以及上一成功帧的输入状态和 flow 结果，
返回本帧 NNFlow 所需的历史部分；两张当前图像 tensor 独立传给模型。
调用方应在模型成功后提交返回值。它不是完整的模型执行器。

原版确认的顺序如下：

- 当前图像先复制到 NNFlow 的 image_00/01 输入。
- 首帧将当前四组特征分别复制到三个历史槽，清零两个 previous flow，
  is_first_frame=1。
- 后续帧按槽 1→0、槽 2→1 的顺序复制，再写当前特征到槽 2；
  previous flow 来自上一轮模型输出，is_first_frame=0。
- 两个 iteration context 每帧调用 NNFlow 之前都清零，不跨帧积累。
- NNFlow 返回后，原版再把两个输出复制到 previous flow。

窗口固定为新版配置的 3。四种单槽元素数分别为 110592、110592、442368、
442368；每个 flow 147456，iteration context 分别为 18432、73728。
源码验证消费的特征/flow 形状及历史参数配对，不修改调用方状态。

`research_high_precision_temporal_oracle.mm` 调用原版完整 ExecInfer，
但以可控回调代替两个推理对象的 invoke 和输出 getter。Backbone 与 flow
由确定性的完整 float 位模式提供，包含非有限值，以确认此阶段只搬运位型。
回调在原版即将执行 NNFlow 的边界逐字节比较全部历史输入，另检查原版
当前图像复制、flow 输出指针和调用后的 previous flow 提交。历史槽、
memcpy 顺序、清零和首帧分支均由原版函数执行，不由研究工具重写。
这隔离证明状态搬运规则，**不证明替代回调中的神经网络计算**。

六次调用包含正常连续帧及第 5 次重新进入首帧。共 22,228,998 个状态
float 位型全部一致，基准存于 `tests/high_precision_temporal_golden.hpp`。
离线测试还拒绝缺失的历史参数、损坏的当前/历史特征形状和 flow 形状，
并验证失败不改写已有状态、测试进程不加载 DJI 私有库。CMake 回归及
本源码/测试的 ASan/UBSan（halt-on-error）均通过。未对原版代码启用 sanitizer。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_temporal_oracle.mm src/high_precision_temporal.cpp \
  -framework Foundation '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/high_precision_temporal_oracle
build/high_precision_temporal_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  build/hp_temporal_golden.hpp
ctest --test-dir build/cmake-eis-rotation \
  -R '^panostitchkit_high_precision_temporal_tests$' --output-on-failure
```

当前已具备源码预处理、模型资源加载证据、时序输入准备和输出转换；
仍需接通实际 Backbone/NNFlow/后处理模型预测，与原版推理数值对照，
恢复 StepA/补偿/StepB 编排，并接入全景与 EIS 主链。

## Backbone 实际模型推理源码入口

新增 `DjiHighPrecisionBackboneModel`，正式源码仅调用系统 Core ML，逐项
验签 NNBackbone 的五个加密数据文件，经源码解包写入独立临时模型目录。
模型 reset/析构时清理临时目录。初始化要求绝对路径及明确的 compute
policy，无应用目录搜索和私有库 fallback。输入、输出名称/类型/尺寸在
加载时校验；预测时按实际 MLMultiArray stride 复制四个 Float32 特征。
非 macOS 构建提供明确的系统 Core ML 不可用结果，不代换另一模型。

输入是已归一化的两个 `[1,3,96,768]` RGB tensor。白色的原版 FMA
归一化结果可能略高于 1，所以允许上界
`fma(255.f,float(2.0/255.0),-1.f)`；不能用严格 `<=1` 拒绝合法预处理结果。
非有限值、过大/过小值和错误元素数仍被拒绝。模型实例供调用方串行使用，
此接口不执行 NNFlow，也不维护历史。

`research_high_precision_backbone_oracle.mm` 使用锁定的新版 dInfer
`dInferCoreMLExecutor::LoadModel/Invoke`，与源码模型分别预测同样输入。
本次明确指定 native ip=2、源码 MLComputeUnitsAll。读取原版 outputFeature
的实际数组，按其 stride 展平逐字节比较 float：三组输入（零值、完整
归一化字节变化、双图完整源码 PreProcess 输出）的四个特征共
3,317,760 个 float 位型全部一致。这里确实执行了两个真实 Backbone 模型，
不同于之前时序研究中替代的推理回调。

基准保存于 `tests/high_precision_backbone_golden.hpp`。独立源码测试进程
不加载 dInfer/ml_fis 或其他 DJI 私有库，复现全部基准；还检查输入不变、
非法 tensor、非法 compute policy、相对路径、重置和重新初始化，以及
数据指纹损坏在加载模型前被拒绝。CMake 回归通过。直接对新模型宿主、
解包、预处理、tensor 转换和测试编译的 ASan/UBSan（halt-on-error）也通过；
系统 Core ML 内部及其设备计算不属于 sanitizer 覆盖范围。

证据限于本机 macOS arm64、Core ML All 策略和上述输入。尚未证明原版
HighPrecision 的所有设备选择/回退路径，NNFlow、Warp/Blend 模型及整条
视频像素对照也未完成。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_backbone_oracle.mm \
  src/high_precision_coreml.mm src/dji_model_resource.cpp \
  src/high_precision_prepare.cpp src/high_precision_tensor.cpp \
  -framework Foundation -framework CoreML -o build/high_precision_backbone_oracle
build/high_precision_backbone_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  "$PWD/resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model/NNBackbone.mlmodelc" \
  build/hp_backbone_golden.hpp
ctest --test-dir build/cmake-eis-rotation \
  -R '^panostitchkit_high_precision_backbone_tests$' --output-on-failure
```

## NNFlow 源码模型接口

新增 `DjiHighPrecisionFlowModel`，独立验签并解包 NNFlow 的五个模型文件，
以显式 Core ML compute policy 加载。模型入口接收两张归一化 RGB tensor
和显式 `DjiHighPrecisionFlowInputs`；包装完整 19 个输入，输出两个
`[1,2,96,768]` Float32 flow。此接口不隐式更新历史，调用方在推理成功后
提交下一帧状态。名称、类型、形状在加载时校验，输入有限性/形状及首帧
标志在预测前校验，输出按实际 stride 展平并拒绝非有限结果。

研究工具 `research_high_precision_flow_oracle.mm` 以真实 Backbone 特征
和已恢复的状态准备生成输入，同时送入原版 dInfer 与源码 NNFlow。
设计覆盖四帧：首帧、两次连续更新和重置后的首帧；前两模型使用明确的
MLComputeUnitsAll。它分别验证模型输出，不能替代完整 ml_fis StepA 对照。

实际原版模型对照现已完成：四帧的两个输出共 1,179,648 个 Float32
位型全部一致，包括首帧、两次历史更新和第 4 帧重新进入首帧。每帧输入
由真实源码 Backbone 特征、已验证的历史准备和前一帧原版 NNFlow 输出
构造，再同时送给两个真实 NNFlow 执行器。第 3 帧图像来自完整源码
PreProcess。输出按原版 MLMultiArray 实际 stride 读取后逐字节比较。
基准存于 `tests/high_precision_flow_golden.hpp`。

本机原版与源码 NNFlow 的 Core ML All 初始化各约两分钟，等待期间未
替换计算策略或重启进程。该耗时属于本次观察，不作为性能保证。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_flow_oracle.mm \
  src/high_precision_coreml.mm src/high_precision_flow_coreml.mm \
  src/dji_model_resource.cpp src/high_precision_prepare.cpp \
  src/high_precision_tensor.cpp src/high_precision_temporal.cpp \
  -framework Foundation -framework CoreML -o build/high_precision_flow_oracle
build/high_precision_flow_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  "$PWD/resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model/NNFlow.mlmodelc" \
  build/hp_flow_golden.hpp
ctest --test-dir build/cmake-eis-rotation \
  -R '^panostitchkit_high_precision_flow_model_tests$' --output-on-failure
```

独立源码 CMake 回归已通过（本次 123.55 秒，主要为模型初始化）。进程
前后及逐帧 dyld 审计均未加载 DJI 私有库；四帧复现全部原版基准，预测
前后图像与完整历史输入保持不变。测试还覆盖错误特征/flow/context
形状、非法首帧标志、非有限特征、越界归一化图像、reset、相对路径、
非法策略和用 Backbone 包冒充 NNFlow 时的指纹拒绝。非 macOS stub 已
通过单独编译检查。本阶段未运行带真实 NNFlow 预测的 sanitizer，不能
沿用此前 Backbone 或纯时序函数的 sanitizer 结论。

下一步的原版边界：StepA 在 Warp 后把两张图转为 BGRA 输出，warped
mask 另行复制保留为 float；StepB 接收补偿后的字节图再转回 tensor，
并使用保留的 mask 做 Blend。因此不能省略模型间的字节量化过程。
Warp/Blend 模型预测的后续结果见下节；StepA/补偿/StepB 编排和完整
HighPrecision+EIS 仍未接通或验收。


## Warp / Blend 三种正式尺寸的源码执行器

`DjiHighPrecisionPostModels` 使用系统 Core ML 和仓库内经过指纹验证的
1.2.11 模型数据执行 WithoutBlending / OnlyBlending。新增
`src/high_precision_post_coreml.mm` 及 30 个加密资源文件的固定 SHA256；
构建已包含 macOS 实现与其他平台的明确 unsupported stub。调用者提供
绝对模型目录和显式计算策略，初始化失败会清理临时解码资源并清空实例。

验证范围是 3840×384、6000×600、7680×768 三种 seam 尺寸，各两组输入：
零 flow / 全一 mask，以及正负位移 / 分级 mask。图像为原版字节归一化
范围的 RGB pattern。原版 dInfer 和源码均使用 **CPUAndGPU（ip=1）**，
逐位比较 Warp 的两幅图像、两个 mask，以及 Blend 输出，累计
**200,164,608 个 float32 值，零差异**。原版 dInfer 解码结果也与源码
解码结果逐文件比较一致。

该比较直接调用原版模型执行器，未替换预测函数。Warp 后先使用此前
已单独对照原版验证过的 tensor→BGRA→tensor 转换，再送入 Blend；
mask 保持 float。此处未插入补偿，也未执行完整原版 StepA / StepB，
不能把模型对照结果当作完整 HighPrecision 输出证明。CPUAndGPU 是
本次显式测试策略，尚不能据此断言主程序所有设备选择分支都已还原。

研究工具为 `tools/research_high_precision_post_oracle.mm`，不进入 SDK；
原版结果固化在 `tests/high_precision_post_golden.hpp`。独立源码回归
`panostitchkit_high_precision_post_models_tests` 逐组校验全部输出哈希，
预测前后检查输入不变，并通过 dyld 检查未加载 DJI Studio、ml_fis、
dInfer 等私有库。该独立回归已通过（6.36 秒），非 macOS stub 单独编译
检查通过。另覆盖未初始化、形状错误、非有限数、非法计算策略、
不支持尺寸、相对路径、资源缺失与 reset。该阶段未运行真实预测的
sanitizer，不能沿用其他阶段的 sanitizer 结论。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_post_oracle.mm \
  src/high_precision_post_coreml.mm src/dji_model_resource.cpp \
  src/high_precision_tensor.cpp -framework Foundation -framework CoreML \
  -o build/high_precision_post_oracle
build/high_precision_post_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  "$PWD/resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model" \
  build/hp_post_golden.hpp
ctest --test-dir build/cmake-eis-rotation \
  -R '^panostitchkit_high_precision_post_models_tests$' --output-on-failure
```

下一步是把已验证的预处理、Backbone、时序、NNFlow、Warp 和 Blend
组成保持原版字节边界的完整 HighPrecision 执行路径，再对照实际
StepA / StepB 并接入补偿和 EIS。模型权重仍是所需的版本化数据资源；
本实现不调用模型包中的 DJI 私有可执行代码。


## 完整图像阶段源码编排与两帧原版对照

新增 `DjiHighPrecisionPipeline`，组合 PreProcess、Backbone、时序输入、
NNFlow、Warp、字节转换与 Blend。`stepA` 返回两张 BGRA8 图供外部补偿；
`stepB` 接收字节图并使用保留的 float mask，成功后提交历史。`stitch`
提供不插入补偿的组合调用。`resetHistory` 保留模型并丢弃历史和待处理帧。
输入验证或预测失败不提前提交历史；存在待处理 StepA 时拒绝下一 StepA。
这些生命周期规则是 SDK 的显式契约，不能据此声称复刻了原版错误路径。

该类要求显式绝对资源目录，已加入 CMake、Makefile 和聚合公开头文件；
它没有调用旧版私有 Host，也没有投影、补偿或 EIS 的隐式替代实现。
`test_high_precision_pipeline.cpp` 检查实际连续两帧推理、拆分调用与
组合调用重放一致、错误调用不推进状态、reset 清理待处理帧和输入不变。
初版状态和重放回归已通过（127.21 秒），运行进程未加载 DJI 私有库。
该初版结果本身不是原版输出证明，也未运行真实完整管线的 sanitizer。

研究工具 `research_high_precision_pipeline_oracle.mm` 直接调用新版
原始 ml_fis 的 Init/GetInfo/StepA/StepB/DeInit，使用独立临时资源副本，
固定核验 ml_fis 与 dInfer 的二进制指纹，目标是取得默认配置下连续两帧
完整字节输出。研究工具不进入 SDK。原版完整调用已成功，GetInfo 返回
3840×384 BGRA8、stride 15360。两帧的 StepA 双图和 StepB 图像哈希已
固化在 `tests/high_precision_pipeline_golden.hpp`；已将这些原版输出
加入独立源码回归，对照已通过（124.61 秒）。六幅原版字节图共
35,389,440 字节，其完整 FNV-1a 哈希均由独立源码进程复现；拆分接口
和 reset 后组合接口的逐字节重放也一致。原版直接调用使用未修改的
默认配置，未替换模型函数。这里的原版/源码跨进程比较是完整输出
哈希比较，而非同时驻留的 memcmp。

证据仅覆盖 3840×384 的两帧图像链路和未插入补偿的路径，不涵盖
6000/7680 完整链路、长序列、完整原生视频输出、补偿及 EIS。正式 HighPrecision 分发的源码接入见下节；完整补偿和 EIS 组合仍需
继续实现和验证。

```sh
ctest --test-dir build/cmake-eis-rotation \
  -R '^panostitchkit_high_precision_pipeline_tests$' --output-on-failure
```


## 正式 seam 分发的源码选项

`DjiStudioStitchOptions::high_precision_pipeline` 现在允许调用方把已经
初始化的 `DjiHighPrecisionPipeline` 交给
`stitchExtractedDjiSeamsWithDjiStudioDispatch`。HighPrecision 优先于普通
stitch type 的顺序保持不变；输出置 `used_high_precision=true`。
源码实例与两种旧 Host 必须唯一选择，分发不会自动加载旧 Host。

源码分发目前接通 `compensate=false` 的原版图像链路。
`compensate=true` 在推理开始前明确返回 unsupported；外部 exposure
增益仍按原有 HighPrecision 契约拒绝。不能把这个接口当作完整补偿
或 HighPrecision+EIS 的验收。实例由调用方持有并按帧串行使用。

```cpp
panostitchkit::DjiHighPrecisionPipeline pipeline;
panostitchkit::DjiHighPrecisionPipelineOptions model;
model.model_root = absolute_model_directory; // 1.2.11 snapshot .../Resources/model
model.width = 3840;
model.height = 384;
auto status = pipeline.initialize(model);
if (!status) { /* propagate status */ }

panostitchkit::DjiStudioStitchOptions options;
options.high_precision = true;
options.compensate = false;
options.high_precision_pipeline = &pipeline;
auto result = panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
    upper_bgra_view, lower_bgra_view, options);
```

回归已改为通过正式分发重放原版两帧基准，并检查补偿未实现与多后端
歧义时不推进模型状态。该回归已通过（124.32 秒），两帧的原版
输出哈希均匹配，dyld 审计未加载 DJI 私有库。现有主测试
`panostitchkit_tests` 也通过（9.27 秒）。


## 新版 HighPrecision 补偿边界：全尺寸 Warp 图与统计小图

核对当前 1.2.11 DualStitcher（SHA256
`b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037`）
反汇编发现，不能直接把普通 AI 的 `processAndCorrect` 插到 HighPrecision
StepA / StepB 之间：

- `highPrecisionStitchSeams:seam1:isCompensate:useLSC:outTex:`
  0x5b2a4；0x5b3c4 调用 calcBidirection，0x5b40c 条件调用
  ai_compensateWarpedSeams，0x5b464 直接调用 applyBlend。
- helper 0x4ebf4 在 0x4ecc4 调用 cropAndResizeToDsp，0x4ed74 把
  use_edge 固定为 1，0x4ed78 调用 Compensator::calc。0x4eda4 完成
  EdgeCompensator 的 CPU 阶段，0x4edac 返回 CPST 字典。
- calc 0x3642c 的 0x36538..0x36574 分支在 use_edge=1 时，把
  **自身 +0x10/+0x18 的 DSP 纹理**交给 compensateStitchSeams；只有
 另一分支使用传入的全尺寸纹理。这与“helper 完全不执行校正”不同：
  它确实校正内部统计小图，但不能据此认为 full-size Warp 已被校正。
- hook 0x4ef00 从普通补偿器 +0x10/+0x18 取 DSP 纹理，传给
  EdgeCompensator::encodeStatPasses。PISFlowHp::applyBlend 0x19d08
  复制传入全尺寸纹理，0x19e40 进入 ML_ImageStitcherProcessStepB。

新增研究工具 `tools/research_high_precision_compensation_boundary.mm`，
固定验证上述二进制与原版 default.metallib 指纹，实际运行原版普通
补偿器构造、cropAndResizeToDsp、calc(use_edge=true)、CommitWait 和
析构。3840×384、6000×600、7680×768 各连续两帧，共
**175,564,800 字节输入保持原样，逐字节比较通过**。工具在独立进程中
使用原版 GPU 计算，没有用源码函数代替 calc。

这个 probe 没有安装 helper 的 EdgeCompensator callback，也没有执行
整个 Stitcher selector；它证明的是普通 calc 在此分支的全尺寸输入
不变，不能单独证明完整补偿功能、CPST 导出或完整产品输出。结合
静态调用链，下一步应核验 helper 的完整状态与输出参数如何被外层
全景渲染消费，而不是擅自额外校正 StepB 输入。正式源码入口当前仍对
compensate=true 返回 unsupported，尚未把这个局部证据当作实现完成。

```sh
clang++ -std=c++17 -O2 -Iinclude \
  tools/research_high_precision_compensation_boundary.mm \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders \
  '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/hp_compensation_boundary
build/hp_compensation_boundary \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib'
```


## 完整原版补偿 helper 与源码 CPST 对照

`tools/research_high_precision_compensation_helper.mm` 扩展上一 probe：
实际构造原版普通补偿器和边缘补偿器，通过专用研究 receiver 直接执行
0x4ebf4 的完整 `ai_compensateWarpedSeams:seam1:useLSC:` IMP，包含它
安装的原版 EdgeCompensator 统计 callback、普通 calc、边缘 CPU 阶段
和 0x58794 字典 getter。receiver 的 lowLevelColorAdjust 为 NO；原版
构造器使用显式 context DEVICE_TYPE=2、BGRA8、edge ctor type=0，
补偿 ROI 使用原版指令计算。未调用产品 Stitcher 初始化 selector，
所以这不能证明各产品实际构造分支均采用该配置。

三个正式尺寸各两帧，完整 helper 仍不改写 full-size Warp 输入，
**175,564,800 字节逐字节不变**。返回字典包含 12 项，普通扩展高度
分别 200、312、400；edge_ext_alpha_h 为零，未导出 edge_y_00。
10 个原版 float 缓冲区（六个颜色增益、两个 alpha、两个 mean_gray）
与 `DjiAiCompensationAnalyzer::processForRender` 逐位比较，累计
**283,968 个 float32 值，零差异**。本次比较未对边缘内部状态作等价
断言，也未修补原版 GPU shader；边缘直方图的已知调度问题仍按此前
证据范围处理。

原版结果固定在 `tests/high_precision_compensation_golden.hpp`。
独立 `panostitchkit_high_precision_compensation_parameters_tests` 使用
同样两帧和三尺寸，验证完整 CPST 哈希、扩展高度、输入不变与跨帧
计数，并检查进程未加载 DJI 私有库。独立回归已通过（0.95 秒）。
本轮未运行完整 helper 或源码 analyzer 的 sanitizer。

这是把补偿参数接入 HighPrecision 外层全景渲染的直接依据；不能用
此结果代替后续消费这些参数的 Cylinder/EIS 组合验证。正式源码分发
尚未解除 compensate=true 的 unsupported，下一步仍需确认产品构造
配置和外层 CPST 消费路径，再提交完整帧结果。


## 源码图像与补偿参数的联合帧接口

`DjiHighPrecisionPipeline::stitchWithCompensationParameters` 现已组合
StepA、`DjiAiCompensationAnalyzer::processForRender` 和 StepB。返回
`DjiHighPrecisionAnalyzedFrame`，同时包含图像和完整分析/渲染参数，
其中 `compensation.cylinder_cpst` 交给后续全景渲染。依照上述原版
helper 证据，分析后仍把原样的 Warp BGRA 图交给 StepB，不插入普通
AI 的 full-size processAndCorrect。

分析器由调用方显式初始化并持有，要求同一 seam 几何；调用方管理
其与 NN 管线的 clip/reset 周期。分析使用候选副本，只有 StepB 成功
才提交分析历史。分析或 StepB 失败时丢弃待处理帧，保留上一成功帧的
NN 历史和调用方分析历史。此事务行为是 SDK 的明确错误处理契约，
不宣称还原了原版失败后的进程状态。

新增实际连续两帧联合接口回归：要求输出仍匹配原版 ml_fis StepB
哈希，CPST 有效且宽度正确，两种历史一同提交；错误尺寸分析器失败
后，两边历史保持不变，随后可正确处理首帧。此次回归已通过
（124.82 秒），逐帧 dyld 审计未加载 DJI 私有库。
这验证组合接口的状态与图像边界，并非这些 Warp 输入的完整原版
helper CPST 数值对照；完整 helper 参数的已有直接证据仍是前节的
三尺寸、两帧 fixture。

产品初始化的静态核对还确认非 Sep `initWithStitcherInfo:` 在
0x51ff4..0x52014 使用相同的 ROI 浮点乘法、截断和偶数化，再写入
Stitcher+0x2dc。完整产品构造选择及 CPST 外层消费仍待完成，正式
分发的 compensate=true 尚未开放，避免丢弃参数却返回已补偿图像。


## Main10 HighPrecision / CPST / EIS 源码集成

`DjiOq101Main10StitcherOptions::high_precision=true` 现在选择源码
HighPrecision 图像及参数接口，限制 source 后端与正式输出宽度
3840/6000/7680；默认仍为 ordinary AI。固定配置回报此选项，seam
按 HighPrecision 的 0.2 ratio 计算，flow 固定 768×96。初始化载入
版本化 high_precision_model_root，无需任何 DJI 私有库。

该分支进入与 ordinary 源码后端共用的 PanoRect → seam → CPST
Cylinder → 全局 EIS 管线。HighPrecision 输出的 CPST 交给最终渲染，
不会留在被忽略的中间返回值。每帧 flow 诊断来自实际 NNFlow 输出的
min/max；不填零冒充有效流。reset 同时释放 HighPrecision 和分析器。
CPU/GPU/P010 共用 source seam 分支，GPU 仍有已披露的中间 BGRA
读回/上传，不能称为全链路零拷贝。

此时只完成集成代码，整幅原版全景对照仍是待完成验收；尤其完整产品
初始化、HighPrecision CPST 外层路由的原版等价性不能从代码复用推导。
新增 options 注释明确标注完整全景 parity 尚在验证中。研究入口
`research_oq101_source_pipeline` 可追加 `3840 high_precision`，使用
真实 OQ101 元数据与合成 raw-half 图像跑两帧。本次集成已通过：
输出 3840×1920，两帧所有 half 像素均有限，CPST factor_width=3840，
ext_alpha_h=200，第二帧 global_delta=0.00116127。输出哈希分别为
`9063b572975d43fe`、`b30aea3fface6ca4`。这些是当前源码集成观测值，
不是原版全景黄金值。进程逐帧 dyld 检查未加载 DJI 私有库，应用路径
为空；输入元数据来自实际 8k50p OSV，像素是合成的双鱼眼 raw-half。

Main10 配置回归也通过（0.22 秒），覆盖默认 ordinary 不变及
HighPrecision 拒绝旧私有 backend。本轮没有测试实际 OSV 像素的
HighPrecision 导出、GPU/P010 入口、6000/7680 输出或完整原版全景
parity，亦未执行此组合的 sanitizer。


## 真实 OSV 的 HighPrecision 导出入口

`pano_stitch_dji_osv_main10` 新增 `--high-precision`，传递给 Main10
Stitcher 的 high_precision 选项；只允许 source backend。默认 ordinary
行为不变。输出诊断显式报告 high_precision，CLI 回归覆盖该参数及
拒绝与 studio 后端组合，测试已通过（0.24 秒）。

本轮实际素材前六帧导出已完成，命令如下：

```sh
build/cmake-eis-rotation/pano_stitch_dji_osv_main10 \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' \
  build/source-high-precision-real-osv-8k50-six-frames.mp4 \
  --frames 6 --high-precision \
  --resources "$PWD/resources/dji-studio/1.2.11-build28782"
```

这条命令使用实际双鱼眼 P010 解码图像、源码 HighPrecision 和补偿分析、
CPST Cylinder、EIS，以及 VideoToolbox Main10 编码。它仍是视频-only
导出，不含音频。验证成功也不能直接视为整幅全景与原版像素一致。


本次真实 HighPrecision 导出验证结果：

- 6 帧、7680×3840、HEVC Main10、yuv420p10le、50/1 fps，时长
  0.12 秒；ffprobe 检查 time_base=1/50000，PTS 为
  0、1000、2000、3000、4000、5000。
- ffmpeg 完整解码输出文件成功，无解码错误。
- 程序输出 high_precision=1、ai_backend=source；成功前 dyld 审计
  未发现 DJI Studio、ml_fis、dInfer、DualStitcher、MNN 或 openmcv2。
  指定的应用路径为不存在的路径，仅使用仓库中版本化数据资源。
- P010 GPU 解码 12 次、编码 6 次、融合全局旋转/P010 输出 6 次；
  rolling_changed=5、global_changed=5。全景的原始 half 上传与最终
  half 读回均为零，**中间 seam 每帧仍读回两张 BGRA，上传一张 seam**。
- 本次总耗时约 127.65 秒（含模型初始化），六帧 stitch 累计约
  3.239 秒，峰值 RSS 约 1.51 GB；仅为当前机器上的一次观测。

文件 `build/source-high-precision-real-osv-8k50-six-frames.mp4` 是实际
OSV 像素的源码 HighPrecision+CPST+EIS 输出，不是合成输入。它证明
这条真实解码/处理/编码链路能够无需私有运行时执行；仍不能证明完整
片段稳定性或与原版整幅全景逐像素相同。完整原版高精度渲染与外层
初始化的对照仍待完成，目标保持未完成。


## 原版真实产品初始化与 HighPrecision selector

新增 `tools/research_high_precision_product_oracle.mm`，固定验证新版
DualStitcher、dInfer 和 ml_fis 的二进制指纹，直接调用真正的
`Stitcher::initWithStitcherInfo:`，随后执行
`highPrecisionStitchSeams:seam1:isCompensate:useLSC:outTex:`。
本 probe 没有替换 helper、构造器、模型或渲染函数，模型/config/log
使用独立临时副本。明确 setup：product=10.1.0、非 Sep、method=3、
BGRA8、seam=3840×384、crop ratios=1、allow_list=0、backend=0。
这是显式产品配置；尚未证明 DJI Studio 应用的所有调用场景都传递
同一组 setup 字段。

原版日志确认 commit=bbefdbf6、build=2026-08-18T20:17:49，
device_type=1、motion_type=2。这里使用原版日志字段名，不把这些值
混同为 SDK 的 DjiStudioDeviceType 枚举。构造完成 getStitchStatus=
0x100，Stitcher+0x2dc 的 ROI=146，与源码同尺寸补偿 ROI 一致。

真实产品 selector 开启 compensate=true、useLSC=false 连续两帧
成功，图像哈希分别为 `c4813004880b9c35` 和 `5d8af3ce9149169e`，
**与此前源码及原版 ml_fis StepB 基准完全相同**。两帧都返回 12 项
CPST，ext_alpha_h=200、edge_ext_alpha_h=0。这比之前的专用 helper
receiver 多覆盖了真实产品构造、PISFlowHp 纹理桥接及完整 selector。

产品图像基准固化到 `tests/high_precision_product_golden.hpp`，联合
接口回归改为引用该基准，并用 static_assert 明确检查它与已通过的
两帧 ml_fis 基准相同。此更新已编译；没有因等值常量更名重复运行
耗时的模型回归。产品 oracle 的实际双帧执行已完成。

仍未对本次真实产品的完整 CPST 数值逐项对照，也未覆盖其他产品
setup、其它尺寸或长序列。更未执行原版 PanoRect/Cylinder/EIS 的
整幅全景链路，因此整体 1:1 目标仍未达到。


## 真实产品构造后的 CPST 数值

产品 oracle 现已读取真正 Stitcher+0x188/+0x190 的 Warp 纹理，通过
Metal blit 取得字节图，并将同一对图交给源码分析器。原版 selector
仍完整执行，无 helper 或模型替换。返回 CPST 的六个颜色增益、两个
alpha 和两个 mean_gray 缓冲区与源码逐位比较：两帧累计
**62,240 个 float32 值完全一致**，扩展高度和边缘扩展高度也一致。
这覆盖了真实 10.1.0 非 Sep 产品构造的数值结果，补足了专用 receiver
构造配置的局限。测试范围仍是前节明确列出的 setup 和 3840×384。

CPST 原版哈希现加入 `high_precision_product_golden.hpp` 的
`cpst_hashes` 数组。独立 HighPrecision 管线回归从原始 fixture 图像
自行执行 PreProcess、Backbone、NNFlow、Warp、补偿分析及 StepB，
同时对照产品图像和 CPST。此次完整源码重放已通过（125.06 秒），
逐帧 dyld 审计未加载 DJI 私有库。该回归没有运行 sanitizer。

这证明产品 seam 与 CPST 的对应数值，尚不能替代原版全景网格、
Cylinder 和最终增稳的整幅输出对照。


## 新版半精度 Cylinder 的直接全尺寸 shader 对照

新增 `research_cylinder_1211_contract.mm`，校验当前 pano.metallib
SHA256 `910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f`，
通过真实 Metal pipeline reflection 读取参数契约。原版普通 half
Cylinder 的 texture 0/1/2 为 half，texture 3 为 gamma，4 起为补偿
纹理数组；buffer 0 是 8 字节 EffectControl，buffer 1 是 float
stitch_width，2 是 int colorAdjust，3/4 是 float 扩展比例，6 是 int
enable_gamma。该 shader 的 track_order 不活跃，而 Shader2 的
track_order 活跃且第二眼纹理不活跃；不能混用两个变体。反射工具
使用兼容旧 API 的 MTLArgument，当前 SDK 给出弃用警告但执行成功。

`research_cylinder_half_1211_oracle.mm` 独立构造原版 vertex/fragment
pipeline，运行 rectEisCpuCylinderVertexShader 与
rectEisCpuCylinderSamplingShader，再与源码 MetalGpuSession 对照。
测试五组尺寸 8×16、128×256、512×1024、3840×1920、7680×3840；
双眼为不同的非均匀 half 图案，CPST 增益按 8 列周期重复以保持有限且
非平凡，中央 seam 为 BGRA8。4K/8K 使用与 HighPrecision 对应的
0.2 seam ratio，小尺寸为 0.25。累计 **149,684,736 个 half word
逐位一致，零差异**。先前的小尺寸均匀图版本另有通过记录，但本数字
仅计算最终非均匀双眼版本的一次运行。

该 oracle 使用 identity 2×2 mesh，普通扩展为 4 像素、边缘扩展为
2 像素；它不是实际 HighPrecision 帧的 CPST 数据，也没有加载真实
滚动网格或执行全局旋转。原版 shader 和源码 shader 都运行在同一
Apple GPU；不把当前精度结论外推到其他 GPU。此研究工具需要原版
metallib，生产 SDK 仍使用自己的 Metal 源码。

这轮直接 shader 对照覆盖全尺寸数值，但没有把整个原版应用的
PanoRect/Cylinder/EIS 调用链跑通，整体 1:1 目标依然未完成。

## 新版 Cylinder 的真实滚动网格对照与舍入修正

`tools/research_cylinder_rolling_1211_oracle.mm` 使用实际 OSV 的标定与前两帧
IMU 元数据生成 240×120 滚动网格，将相同网格交给原版和源码的 Metal
renderer。原始双眼纹理为 3840×3840 非均匀合成 half 图案，输出分别为
3840×1920、7680×3840，seam ratio 为 0.2，CPST 普通/边缘扩展仍为
4/2 像素。原版库使用上述 1.2.11 SHA256 校验。

初次对照 294,912,000 个 half word 中有 1,043 个差异，集中在补偿区。
新版 AIR 明确从单独插值的 modelPosition.x 计算 `(x + 1) * 0.5`，
源码此前直接使用 model UV.x；密集网格使两者的浮点舍入不同。补上
model position varying 后仅剩 2 个 word 差异。进一步按原版 AIR 保留
`mix` intrinsic，替换手写 `fma(alpha, corrected - original, original)`，
四组对照全部通过：**294,912,000 个 half word 逐位一致，零差异**。
相关 Metal GPU 与 Cylinder CPST 两个测试通过。

这证明同一滚动网格、同一输入纹理和补偿参数下的上述 shader 输出；
网格由源码生成并同时喂给两端，不能据此证明原版网格生成算法。输入
像素与 CPST 参数是合成数据，不是完整原版 HighPrecision 输出，亦未
包含最终全局旋转。完整原版全景调用链和长视频的 1:1 验证仍待完成。
生产实现只修改自有 Metal 源码；原版 metallib 仅由研究 oracle 加载。

## 原版高精度 seam / CPST 进入滚动 Cylinder

`research_high_precision_product_oracle.mm` 增加可选 capture-directory 参数，
保存真实 1.2.11 non-Sep Stitcher 高精度 selector 返回的 BGRA seam、
两项扩展高度和十个原版 MTLBuffer 的原始字节。仍先校验三个私有二进制
版本，执行真实构造及高精度拼接，不替换模型或 callback。本次两帧
图像及二十个 CPST 缓冲区哈希与已存 `high_precision_product_golden.hpp`
一致，62,240 个 CPST float 与源码 analyzer 的逐位对照也再次通过。

滚动 Cylinder oracle 增加可选原版 capture 目录，逐项验证尺寸和上述
已存哈希，再将原版 seam 与 CPST 同时输入原版 shader 和源码 renderer。
采用真实元数据生成的前两帧 240×120 网格，3840×3840 合成双眼原图，
3840×1920 输出、3840×384 原版高精度 seam，普通扩展 200 像素、
边缘扩展 0（原版未返回 edge 缓冲区）。两帧累计 **58,982,400 个
half word 逐位一致，零差异**。此前合成 CPST 的四组 4K/8K 对照也
重新通过，294,912,000 个 half word 零差异。

运行命令（从仓库根目录，工具按前述 system frameworks 与静态 SDK 编译）：

```sh
build/hp_product_capture_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/Resources' \
  build/hp_product_capture_golden.hpp build/hp_product_capture
build/cylinder_rolling_1211_oracle \
  '/Applications/DJI Studio.app/Contents/Resources/Media/pano.metallib' \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' \
  build/hp_product_capture
```

原版高精度 seam 的输入是既有合成 BGRA fixture，Cylinder 原始双眼
也是合成图案；两者并非同一真实视频帧的完整输入链。此次覆盖的是
原版高精度输出数据到 Cylinder 的数值一致性，不能宣称已经验证
原版 App 完整 8K 视频拼接与最终全局增稳。捕获及私有库加载仅在研究
工具内，生产 SDK 的源码路径没有新增私有实现依赖。

## 最终全局旋转：发现并保留的全尺寸差异

新增 `research_global_half_1211_oracle.mm`，校验同一新版 pano.metallib
SHA256，独立使用原版 rectEisCylinderRotateVertexShader /
rectEisCylinderRotateSamplingShader 与 RGBA16Float 输出。输入为非均匀
合成 half 图案，原版使用 2×2 全屏网格，源码使用现有 global compute。
非单位矩阵采用此前 OSV frame 0 探针的固定 float 矩阵；这不是完整
原版 host 网格布局或该帧全局矩阵生成的证明。

512×256 初始有 41 个 half word 差异。新版 AIR 的 pi 常量实际为
3.141592502593994f，源码此前使用通常的 float pi；矩阵使用列向量
乘加，且 native sphereRotate 的坐标到角度边界不允许源码编译器把
前面的坐标除法与角度乘法重新组合。源码恢复该常量、列运算和坐标
舍入边界后，512×256 非单位矩阵的 524,288 个 half word 零差异。
3840×1920 单位矩阵的 29,491,200 个 half word 也零差异。

但 **3840×1920 非单位矩阵仍有 38,668 个 half word 差异**，不能声称
全局旋转已实现全尺寸逐位一致。`research_global_uv_1211_probe.mm`
使用原版 vertex 配合诊断 fragment 输出插值 UV（不冒充原版 fragment），
确认 4K 光栅 UV 与 compute 的解析像素坐标不同。例如像素 (0,0)
原版 v 为 0x1.ffdddcp-1，解析式为 0x1.ffdddep-1；(2012,0) 原版 u
为 0x1.0c5554p-1，解析式为 0x1.0c5556p-1。需要进一步核对原版 host
的实际全局网格布局并恢复光栅路径，不能以放宽误差阈值代替。

相关 Metal GPU 回归测试通过，但它主要覆盖小尺寸和源码不同调用
路径间的一致性，不能覆盖或消除上述原版全尺寸差异。此前完整视频
导出成功也不证明这一环节与原版逐位一致。整体目标继续保持未完成。

同一非单位矩阵在 7680×3840 输出继续验证：117,964,800 个 half word
中有 296,901 个差异（`build/global_half_1211_8k.log`），进一步确认
该差异不能由小尺寸通过结果外推为完成。

## 新版全局旋转网格的主程序证据

继续检查 1.2.11 主程序 DJIStudio（SHA256
`110c08c42b221c91a5c77b43868916790e67a340440dc72a30c0337c14854c0e`）。
arm64 导出 initCylinderRotate 位于 0x10235c6f8，唯一直接 BL 调用位于
0x102340f90。调用前从 PanoContext 副本 +0x230/+0x234 读取网格宽高；
其与 CPU Cylinder 构造分支使用相同字段，并非固定 2×2。实际
MLTEisCylinderNode 构造函数也明确创建 `rect.eisCylinderRotate` pass。

构造器 0x10235c7a4..0x10235c7f0 使用 double 计算
u=x/(W-1)、v=y/(H-1)，顶点为 float(2*(u-.5))、float(2*(v-.5))、0、1，
UV 为 float(u)、float(v)。行间插入前一行末尾索引和下一行起点索引，
每条带按当前行、下一行交替排列。它与此前 CPU Cylinder 顶行 +1 的
布局不同。原版 CreateLegacyPanoContext 在 0x10225a68c 向
MetaCollector::getInnateMeta 传入 240；这条证据支持检查 240×120
innate 网格，但仍需补齐该返回对象到上述 context 字段的完整映射，
不能把候选尺寸称为已动态捕获的原版最终网格。

`research_global_half_1211_oracle.mm` 现按恢复的构造公式生成可变网格，
使用 MTLBuffer 支持密集顶点；可选第五个参数为网格宽度，2 表示此前
2×2，默认 240 表示本次候选 240×120。4K 非单位矩阵下，240×120
候选网格原版 shader 与现有源码 compute 有 **271,646 个 half word
差异 / 29,491,200 个比较值**，证实小网格的通过情况不足以完成验收。
下一步应恢复源码 global raster pass，并核对实际 host 网格参数，
不以模拟解析坐标或放宽容差替代。SDK 本轮未更换渲染路径。

## 源码全局光栅 shader 原型及 fragment 隔离

新增 `src/global_rotation_shader.inc` 的独立 MSL 顶点与 fragment 原型，
按新版 AIR 恢复 half 采样、精确常量、输出比例调整和球面旋转。文件
显式标注 experimental，尚未接入生产 SDK，不能用此原型宣称已修复
正式 global compute 路径。

`research_global_raster_1211_oracle.mm` 在同一 GPU 分别运行原版
vertex/fragment 与源码 vertex/fragment，使用恢复的 240×120 候选网格、
固定 OSV frame 0 非单位矩阵和非均匀合成 half 输入。当前结果：

- 3840×1920：29,491,200 个 half word 中有 **11,138** 个差异；
- 7680×3840：117,964,800 个 half word 中有 **93,690** 个差异。

`research_global_raster_cross_1211_oracle.mm` 保留原版 vertex，仅替换
源码 fragment。4K 的差异仍为 **11,138**，与全源码 shader 一样；
本次剩余差异已隔离到 fragment 数值求值，而不是源码 vertex 的
位置/UV 生成。该交叉工具显式依赖原版，仅供研究使用。

诊断期间检查了 helper 内联边界、矩阵乘加及角度乘减是否融合；这些
试验均未达到零差异，最终保留了按 AIR 表达的矩阵乘法与坐标舍入边界，
不把较小误差数当作通过标准。下一步仍需继续恢复 fragment 的精确
浮点求值方式，达到原版逐位一致后才接入正式 SDK；完整原版 host
网格参数映射也仍需补齐。

## 全局 fragment 剩余差异隔离到比例调整分支

`research_global_raster_1211_oracle.mm` 增加显式诊断参数 `--no-aspect`
（位于网格宽度之后），将原版及源码 buffer 1 的 output_size 同时置零，
进入原版已有的“不调整比例”分支；实际纹理及 framebuffer 尺寸保持
4K/8K。这不是修改原版 shader，也不是实际导出的默认配置。

在同一 240×120 网格、非均匀 half 输入与固定 OSV frame 0 非单位矩阵下：

- 3840×1920：29,491,200 个 half word 全部一致；
- 7680×3840：117,964,800 个 half word 全部一致。

合计 **147,456,000 个 half word 零差异**。日志为
`build/global_raster_noaspect_1211.log` 与
`build/global_raster_noaspect_1211_8k.log`。结果将这组测试的剩余问题
进一步隔离到 output_size 比例调整分支，不能用于宣称正常开启该分支
的最终增稳已经逐位一致。

实验检查了比例系数先除再乘、分子独立舍入、precise::divide、fast::divide
及 helper/分支边界。开启比例调整的 4K 对照仍未归零；未保留这些仅减少
误差的替代表达式，源码原型恢复原先按 AIR 表达的计算。正式 SDK 未
切换实现，当前开启比例调整的 4K/8K 已记录差异仍是待解决验收项。

## 原版 host 确认正常输出开启比例调整

新增只读版本锁定工具 `research_global_host_1211_contract.py`，校验新版
DJIStudio 主程序 SHA256、提取 arm64 slice、解析 selector 引用并检查
尺寸上传调用点的指令字。结果写入 `build/global_host_1211_contract.json`。

原版 `PanoRectPass` 的
`rotateEisCylinderTextureTo:inCylinderTexture:rotateMatrix:eisAndHorizontalMatrix:`
位于 0x10234ab64。目的纹理 x2 保存到 x19，源纹理 x3 保存到 x20；
0x10234af5c..0x10234af7c 读取目的纹理 width/height、转为两个 float，
0x10234af80..0x10234afa0 同样读取源纹理尺寸。随后在
0x10234afb8..0x10234afc8 上传目的尺寸的八字节到 fragment buffer 1，
0x10234afcc..0x10234afdc 上传源尺寸到 buffer 2。width、height、
setFragmentBytes:length:atIndex: 的 ObjC stub selector 已解析确认。

`MLTEisCylinderNode::process` 在 0x10223ae28 调用该 selector；此前
0x10223ad44/0x10223ad54 两个 setter 实际为 setIntraFrameStabilize:
和 setInterFrameStabilize:，不是输出宽高 setter。

因此有效目标纹理的正常路径会向 buffer 1 传入正宽高，开启 shader
比例调整。不能通过在 SDK 中传零来采用已通过的 no-aspect 分支并
宣称 1:1 完成。本次静态链路核对排除了该假设，但没有执行原版完整
host 输出；比例调整的精确数值差异仍需解决。去掉源码舍入屏障的
诊断也仍为 4K 11,138 个差异，最终保持已有原型表达式和严格验收。

## 显式 AIR 源码恢复正常比例调整下的精确输出

进一步诊断表明，单独输出比例调整 UV 的仪器化 AIR 与源码 MSL 在
4K 下逐位相等；这不证明未修改原版的中间寄存器值，但说明不能仅凭
最终图像误差将原因归结为单次除法。运算与后续 sphereRotate 一起
编译时的结构同样影响结果。Metal 2.1 编译及倒数上下相邻浮点值的
诊断均未修复原 MSL，未保留经验数值偏移。

本轮将 vertex / fragment 运算恢复为项目内可审阅的文本 AIR 源码：
`src/metal/global_rotation_vertex.air.ll` 与
`src/metal/global_rotation_fragment.air.ll`。保留具体运算次序、helper
调用边界、AIR 2.1 契约与 stage 参数布局，入口已改为
psk_global_rotation_vertex / psk_global_rotation_fragment。源码没有嵌入
原版 metallib 字节；`tools/build_global_rotation_air.py` 仅读取这两个
项目源文件，调用系统 xcrun air-as / metallib 构建自有 shader 产物，
不读取 DJI Studio。

`research_global_air_1211_oracle.mm` 独立运行版本锁定的原版 shader 与
项目 AIR 源码构建结果。两端使用相同的恢复网格（240×120 候选尺寸）、
非均匀合成 half 输入，**正常正尺寸 buffer 1，比例调整开启**。
3840×1920、6000×3000、7680×3840 各测试单位矩阵和固定 OSV frame 0
非单位矩阵，合计 **438,912,000 个 half word 逐位一致，零差异**。
日志为 `build/global_air_1211_full.log`，六个原版输出 FNV64 哈希已保存
在研究工具的独立重放分支中。

同一工具以 PSK_GLOBAL_SOURCE_REPLAY 编译时，只加载项目构建的
`build/psk_global_rotation.metallib`，逐项核对上述原版基准哈希并审计
dyld。六组独立重放全部通过，private_libraries=0；日志为
`build/global_air_source_replay.log`。这是独立源码 shader 的数值与
运行依赖证明，**还不是正式 SDK 已经切换该路径**。

```sh
python3 tools/build_global_rotation_air.py build/psk_global_rotation.metallib
clang++ -std=c++17 -O2 -DPSK_GLOBAL_SOURCE_REPLAY -Iinclude \
  tools/research_global_air_1211_oracle.mm -framework Foundation -framework Metal \
  -o build/global_air_source_replay
build/global_air_source_replay build/psk_global_rotation.metallib --osv-frame0 7680
```

接下来需把源码 AIR 的构建与嵌入接入 CMake/Make，将 SDK global compute
替换为该光栅管线并验证独立、融合、P010 等调用路径。原 MSL 原型保留为
失败研究记录；正式 SDK 当前仍使用原 global compute。完整 host 网格
参数映射、完整原版全景像素对照与长视频验收仍未完成。


## 正式 SDK 接入源码 AIR（2026-09-07）

上述“尚未接入 SDK”是上一阶段状态。本轮 CMake 与 Make 均接入
`build_global_rotation_air.py --header`，从项目的两个文本 AIR 源文件
构建 shader，`global_rotation_library.mm` 直接从内嵌数据创建 Metal library。
正式运行时不打开任何外部 metallib，也不读取 Studio App。

`MetalGpuSession` 的独立 CPU 边界、GPU 驻留和 Cylinder→Global 路径
均通过同一 AIR render pipeline。新增 GPU frame 重载复用纹理租约池。
`MetalP010Session` 删除旧的解析式 Global compute shader，改为调用
此 GPU 驻留重载，再执行现有 safe-math P010 量化。现在是两个 GPU pass，
有一张复用的旋转后 RGBA16Float 纹理；不再宣称单 pass 或无中间纹理。
阶段之间无 CPU 像素读回和上传。

正式 SDK 对照工具 `research_global_half_1211_oracle.mm` 实际调用
MetalGpuSession API，原版一侧独立加载 SHA 锁定的 1.2.11 pano.metallib。
4K、6K、8K 各单位阵/固定非单位阵六组 **438,912,000 half word 零差异**，
见 `build/global_sdk_1211_full.log`。网格两侧仍固定 240×120；此结论
证明给定网格下的 shader/API 数值行为，不证明完整 host 参数映射。

4×2 对抗测试改为比较该新版原版光栅的全部 32 个 half word。
旧 CPU 近似值及 2×2 网格值不能作为 240×120 光栅舍入的基准；新基准
由研究工具 `--osv-frame0 4 240 --adversarial` 直接捕获，未放宽容差。
Metal GPU 和 P010 回归通过，包括非单位旋转、量化临界值及融合与
分步 P010 逐码值比较。完整 host 网格映射、整条原版视频像素对照和
长视频验收仍未完成，不能据此声称整个算法链已 1:1 完成。


### 新版有效元数据宿主网格映射与真实视频验收

继续追踪主程序实际导入的 `MltTonalEnhance`，而非用旧 PanoPreview
假设替代。原版 framework SHA-256 为
`92d691cdaeac59fb6137cabfab00d2f9fbee1bf59df769819695aa35a2cba9d7`。
其 `MetaCollector::getInnateMeta(int)` 在有效元数据分支把参数写入
返回结构 +0x230，把有符号除以 2 的结果写入 +0x234。新版主程序
0x10225a68c 传入 240；返回结构经临时变量、赋值函数写入
PanoContext+0x140。因此宽高在 PanoContext+0x370/+0x374（此前
“context+0x230”应理解为内部 metadata 的偏移，不是外层绝对偏移）。

`setupVertexWithPanoContext` 将该 metadata 复制到 sp+0xb0，再从
sp+0x2e0/+0x2e4 加载宽高，0x102340f90 直接调用 initCylinderRotate。
两次结构复制均保留 +0x230 的整段数据。研究脚本
`research_global_host_1211_contract.py` 加入主程序及 framework 指纹和
此路径的关键指令断言；`build/global_host_1211_contract.json` 审计通过。
这补齐了**有效 innate 元数据分支**的 240×120 静态参数来源，未宣称
所有模式、无元数据分支或完整动态宿主行为均已验证。

```sh
python3 tools/research_global_host_1211_contract.py \
  '/Applications/DJI Studio.app/Contents/MacOS/DJIStudio' \
  '/Applications/DJI Studio.app/Contents/Frameworks/MltTonalEnhance.framework/Versions/A/MltTonalEnhance'
```

接入 AIR 后重新运行真实 8K50 OSV 前六帧 HighPrecision+NN+EIS：
`build/source-high-precision-air-global-8k50-six-frames.mp4`。源码后端
运行成功且 dyld 私有库审计通过；12 次 P010 GPU decode、6 次 GPU encode、
6 次 Global→P010，RGBA16Float 原始上传/最终读回及 P010 CPU 传输均为 0。
rolling_changed=5、global_changed=5。独立 ffprobe 确认
7680×3840、50/1 fps、HEVC Main10、yuv420p10le、6 帧，ffmpeg 全部解码通过。
日志 `build/high_precision_air_global_export.log`，耗时 128775 ms。
这仍是六帧视频轨验收，未包含音频，也未完成完整原版全景逐像素对照。

CMake 三项回归（metal_gpu、metal_p010、oq101_main10_stitcher）全部通过；
Make 两项 Metal 测试构建及执行均通过。测试、源码差分检查通过。

## 禁止读取 Studio 目录的真实视频验收（2026-09-07）

为直接验证安装依赖，使用系统 sandbox-exec 限制进程读取
`/Applications/DJI Studio.app`。负对照尝试读取该应用 Info.plist，返回
`Operation not permitted`；未移动、删除或修改用户的应用。
在完全相同的 profile 下，SDK CLI 用项目中的 1.2.11 数据快照运行
真实 OSV 前六帧 HighPrecision+NN+EIS，成功导出
`build/source-hp-eis-app-denied-8k50.mp4`。日志
`build/source_hp_eis_app_denied.log`，运行时私有库审计也通过。

ffprobe 确认 7680×3840、HEVC Main10、yuv420p10le、50 fps、6 帧；
ffmpeg 完整解码后的逐帧 MD5 与上一轮允许访问 App 目录的输出完全一致，
见 `build/source_hp_eis_app_denied.framemd5` 与
`build/source_hp_eis_app_allowed.framemd5`。两者 encoded_bytes 均为 3724232。
此项证明该六帧正式源码路径不需要读取 Studio App；不是完整原版像素
一致性证明，也不覆盖未执行的可选模式。

```sh
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny file-read* (subpath "/Applications/DJI Studio.app"))' \
  build/cmake-eis-rotation/pano_stitch_dji_osv_main10 \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' \
  build/source-hp-eis-app-denied-8k50.mp4 --frames 6 --high-precision \
  --backend source --resources "$PWD/resources/dji-studio/1.2.11-build28782"
```

新增 `tools/verify_sdk_without_studio.py` 封装负对照、受限运行、输出契约、
ffprobe 和 ffmpeg 解码，可用于后续独立验收；本次上述命令为手工执行，
工具本身只运行了 CLI 参数检查。

## 真实解码条带的原版高精度对照与独立重放

用同一真实 OSV 的两个视频流前两帧提取 BGRA 中央条带：
`crop=3840:384:0:1728,format=bgra`。四个紧密排列输入共 23,592,960 字节，
文件及 SHA-256 在 `build/hp_real_input/manifest.json`。这是解码得到的
真实纹理输入，**不是 PanoRect 投影后的接缝**；不能据此宣称全景链完成。

扩展 `research_high_precision_product_oracle.mm` 支持显式输入目录。
工具预检每个文件尺寸，并按紧密 BGRA 行跨度上传。第一次尝试错误地
以旧合成 fixture 的带填充行大小检查真实文件，未进入帧算法即失败；
修正后重新从原版初始化、完整处理两帧，不复用失败的测试结果。
新工具仍锁定原版 DualStitcher、dInfer、ml_fis 三个 SHA；产品 method=3、
10.1.0、compensate=YES、useLSC=NO，初始化状态 0x100、ROI=146。

原版两帧输出 FNV64 为 `6d44fd764ef444a9`、`20dae44143300ac5`；
补偿 ext=200、edge_ext=0。图像与十组 CPST 缓冲区存储于
`build/hp_real_product_capture`，SHA-256 清单为其中的 manifest.json。
原版基准哈希持久化于 `tests/high_precision_real_product_golden.hpp`。
原版实际 Warp 输出的源码补偿分析已有 62,240 float word 全等。

随后执行独立工具 `research_high_precision_capture_replay.cpp`，仅链接
SDK 与系统框架，使用项目中的模型快照，从同一四个输入重新运行完整
DjiHighPrecisionPipeline::stitchWithCompensationParameters。此进程通过
sandbox-exec 禁止读取 Studio App，并在初始化前及每帧后审计 dyld。
两帧最终图像 **11,796,480 字节逐字节一致**，十组补偿参数累计
**62,240 float word 逐位一致**，private_libraries=0；日志
`build/hp_real_capture_replay.log`。这把高精度图像阶段的对照从合成图案
扩展到真实解码纹理，也覆盖连续帧状态；没有改变误差阈值或算法策略。

```sh
build/hp_product_real_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  '/Applications/DJI Studio.app/Contents/Frameworks/libdInfer.dylib' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/ml_fis' \
  '/Applications/DJI Studio.app/Contents/Frameworks/ml_fis.framework/Resources' \
  build/hp_real_product_golden.hpp build/hp_real_product_capture build/hp_real_input
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny file-read* (subpath "/Applications/DJI Studio.app"))' \
  build/hp_real_capture_replay \
  "$PWD/resources/dji-studio/1.2.11-build28782/ml_fis.framework/Resources/model" \
  build/hp_real_input build/hp_real_product_capture
```

后续仍需真实 PanoRect 输入、原版完整投影与 EIS 串联后的最终像素对照，
以及长视频验收。目标保持为不安装 Studio 的完整 1:1 全景拼接，未完成。

## 真实 P010→PanoRect 的新版差分与舍入修复

新增 `tools/research_pano_rect_real_1211_oracle.mm`：FFmpeg 提取 OSV 两流
前两帧 P010，使用 SDK 已有 BT.709 limited 转换得到共享 half 输入，
实际视频元数据生成 240×120 rolling mesh，两端使用同一 mesh/mask。
原版一侧直接加载 SHA 锁定的 1.2.11 pano.metallib，独立绑定
rectEisCpuSeamVertexShader / rectEisCpuMaskSamplingShader；SDK 一侧调用
正式 MetalGpuSession::renderDjiPanoRectBgra8Rows。

OSV stream 0 是 camera01/slave，stream 1 是 camera00/master。原版
MRT 0=master/lower、MRT 1=slave/upper；工具按 SDK 的 upper/lower 逻辑
顺序对照，不能把 attachment 索引直接当 SDK pair 索引。

对照暴露 SDK 省略了原版 padding 坐标往返的问题。原版仍执行
`(uv - 0.5) / (1 - 2 * pad / height) + 0.5`，即使 pad=0，舍入也可能
改变 normalized sampling。首次 4K 对照在规范化 MRT 顺序后仍有
2,509 字节不同；恢复源码 fragment 中该坐标链并绑定零 padding
运行参数后归零。未加误差容限，也未改原版输出。

按正式相机顺序重新执行：3840×1920、6000×3000、7680×3840，全景中央
各宽度/10 的接缝行、双眼各两帧，合计 **175,564,800 字节逐字节一致**。
对应日志 `build/pano_rect_real_1211.log`、
`build/pano_rect_real_6000_1211.log`、`build/pano_rect_real_7680_1211.log`。
原版 4K 投影输入保存于 `build/real_projected_oq101_input`，含 SHA-256
与相机映射 manifest。6K/8K 对应独立目录，未覆盖 4K 串联测试输入。

CMake 构建以及 metal_gpu、metal_p010、oq101_main10_stitcher 三项回归
通过。此对照证明共享网格下的真实投影像素，不证明原版 mesh 生成；
SDK CPU 近似投影路径也不在本次证明范围内。

### 投影输入→高精度图像阶段的连续帧串联对照

以 `real_projected_oq101_input` 中已逐字节验证的原版 PanoRect 两眼输入，
运行原版 highPrecisionStitchSeams 的连续两帧。原版 capture 保存在
`build/hp_projected_oq101_capture`，包括输入来源及输出 SHA-256 manifest；
基准哈希保存于 `tests/high_precision_projected_product_golden.hpp`。
此前相机映射检查尚未完成时启动的实例已明确终止，未用于此项结论。

独立 SDK 工具在禁止读取 Studio App 的进程中重放同一投影输入，
**11,796,480 字节最终 HP 图像、62,240 float word 补偿参数全部一致**，
private_libraries=0。日志 `build/hp_projected_oq101_replay.log`。
投影与高精度链的证据可组合到此图像阶段；下游 Cylinder/Global 的完整
真实图像对照和原版 mesh 生成仍需继续完成。

新增 `test_metal_gpu.cpp` 回归用固定 UV=-1e-9 检查零 padding 坐标往返。
原版式运算把它舍入到 0；旧代码直接拒绝负 UV。新测试链接修复前
Make 静态库时明确失败（`pano_roundtrip_regression_before.log`），
链接修复后 CMake 库时通过，确保测试能捕获此次真实数值缺陷。

修复后的完整 SDK 再次通过 `verify_sdk_without_studio.py` 实际验收：
App 访问负对照被拒绝，源码 HighPrecision+NN+EIS 导出 6 帧
7680×3840 / 50 fps / HEVC Main10 / yuv420p10le，ffmpeg 全部解码通过。
结果 `build/source_hp_eis_pano_roundtrip_verification.json`，视频
`build/source-hp-eis-pano-roundtrip-8k50.mp4`。零原始 half 上传、零最终
half 读回，12 次 GPU P010 decode、6 次 encode、6 次 Global→P010，
rolling_changed=5、global_changed=5。新 PanoRect 数值修复会改变视频内容，
故不要求与修复前源码视频相等。Make 的两项 Metal 构建与测试也通过。

## 真实投影 HP 输出→Cylinder→Global 连续阶段对照

扩展 `research_cylinder_rolling_1211_oracle.mm` 的真实输入模式：读取前述
P010 原图（流 0=slave、流 1=master），以及已固定哈希的原版投影后 HP
图像与 CPST。原版半精度 Cylinder shader 与正式 SDK 各运行两帧
3840×1920，全图 **58,982,400 half word 逐位一致**；日志
`build/cylinder_real_hp_1211.log`，原版图像 `build/cylinder_real_hp_capture`。

扩展 Global 对照工具的 `--real-frame` 模式，读取上述原版 Cylinder
图像，并按帧依次调用 OQ101 源码 stabilizer 获取实际 Global 矩阵。
原版半精度 Global shader 与正式 SDK 各运行两帧，再有
**58,982,400 half word 零差异**，日志 `build/global_real_hp_1211.log`。
原版最终图像保存到 `build/real_hp_final_capture`，两阶段均包含 SHA-256
manifest。原版 shader 指纹仍严格锁定，未以源码输出生成原版基准。

本轮把已对齐的 PanoRect、HP 图像/补偿、Cylinder、Global 阶段组合到
真实解码输入，但 rolling mesh 与全局矩阵仍由源码生成并共享。
因此这是原版图像阶段串联对照，不能替代独立原版 host 的网格/参数
生成验证。下一项为完整公开 SDK 的同输入重放。

完整公开 SDK 重放已完成：新增工具
`research_main10_real_reference_replay.cpp` 从同一真实 P010 文件调用
DjiOq101Main10Stitcher::processFrame，HighPrecision=true、source 后端、
3840×1920 两帧，涵盖投影、NN/时序、补偿及两层 EIS 图像处理。
在禁止读取 Studio 目录的进程内，最终 **58,982,400 half word 与组合原版
阶段基准逐位一致**，private_libraries=0；日志
`build/main10_real_reference_replay.log`。这验证公开 SDK 各阶段连接，
而非仅分别调用低层函数。依然没有把共享源码 mesh/matrix 视作
独立原版宿主证明；完整原版网格/参数生成与长视频仍待验收。

```sh
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny file-read* (subpath "/Applications/DJI Studio.app"))' \
  build/main10_real_reference_replay \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' \
  resources/dji-studio/1.2.11-build28782 build/real_p010 build/real_hp_final_capture
```

## 独立原生 rolling mesh 对照：发现未闭合差异

新增 `research_rolling_mesh_1211_oracle.mm`，调用新版 PanoPreview 中导出的
EisGetCpuMeshForPanoAndRollingShutterCalibrationCameraSlave/Master。
研究用派生 bundle 的 SHA-256 严格锁定为
`c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f`。
它仅用于独立 oracle，正式 SDK 不加载该文件。SensorTemperature ABI
按新版 Objective-C encoding 恢复为 bool+padding+float（8 字节）。
初始化核对 native grid=240x120、sensor denominators=3839/3839、
components=2、slice source height=1920、offset=240、slice count=2400。

真实视频两帧请求 level=0（三轮）的首次比较 **失败**：
230,400 float words 中有 227,081 个位型不同。分相机活动行统计也有
显著差异，不能仅归因于未使用的网格行。日志
`build/rolling_mesh_1211.log`，原版 UV capture
`build/native_rolling_mesh_1211`。原版三轮流程先写全网格静态结果，再仅
更新活动行；当前源码静态构造器仅写活动行、其余为零，完整缓冲区边界
行为也需继续检查，不能直接删除原版数据来使比较通过。

请求 level=2 的静态 cache 对照，把问题进一步缩小：每帧 slave 105、
master 46 个 float 不同，均在活动行；两帧累计 302/230,400 不同，日志
`build/static_mesh_1211.log`。这说明 rolling 的大量差异不能单纯以静态
投影误差解释，需要核查切片姿态采样、旋转表布局与调用参数。

原版 slave post quaternions 非单位，master 为单位。研究工具支持
`PSK_ORACLE_NATIVE_POST_ROTATIONS=1` 仅作为参数隔离实验；实测并未减少
差异（`build/rolling_mesh_post_probe.log`），所以不能把默认单位参数
认定为根因，也未据此修改 SDK。该模式不算独立源码参数生成证明。

以上结果明确推翻“共享源码网格的图像全等已经足以证明完整原版链”的
任何扩大解读。之前图像阶段的同输入结果仍成立，但最终 1:1 目标尚未
达成。本轮没有变更 SDK 算法，也没有放宽比较容差。

### 1.2.11 rolling 切片矩阵链修正（2026-09-07）

继续使用 SHA256 `c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f`
的研究 PanoPreview bundle。`research_rolling_mesh_1211_oracle.mm` 新增直接调用
`EisBase::getSliceRotations`（VA `0x100170f90`），保存 `.attitudes` 和
`.rotations`，分别检查采样和矩阵转换，避免把最终 UV 差异都归因于投影。

查明 `quaternionMul`（VA `0x10017aafc`）采用反向 Hamilton 参数顺序，
其 x/y/z 的叉积符号与此前通用 helper 不同。切片链最后一次调用还把
post1 放在第一个参数。标准 Hamilton 记法的实际链是
`post0 * (inverse(reference) * sample) * post1`，每次乘法单独归一化。
`src/eis.cpp` 的正式切片路径已翻译该乘法、求逆的精确 FMA 顺序；通用
Hamilton API 与明确标注为实验性的 external-reference 路径保持其语义。

`tests/rolling_slice_1211_golden.hpp` 保存原版两帧、两眼的
0/1199/2399 切片输入与输出，192 个 float words 全部逐位通过。
CMake 主测试、EIS rotation/stabilizer/global-render/cpu-cylinder 共 5 项通过，
日志 `build/rolling_rotation_tests.log`。原先单轴实验路径与正式路径的逐位
相等断言已改为数学近似检查；正式路径另有上述独立原版逐位 golden，
没有放宽原版一致性判据。

同时修正研究工具的输入：共享 ABI helper 在 multi_previous 缺失时用
current 填充，阻止了原版读取前一帧的 fallback。新工具保留缺失组为空。
因此此前 frame 1 的完整网格统计包含 oracle 输入构造问题，不应直接作为
纯算法差异统计。修正后姿态采样剩余差异为 frame 0 的 2 项、frame 1 的
17 项，均需继续核对原版普通 panorama 分支不追加 next 姿态的行为。

使用原版 post quaternions 的**诊断模式**（不是独立 SDK 参数证明）：
`build/rolling_slices_fixed_1211.log`，两帧两眼有效 UV 区域分别差
123/37/98/45 words，全部网格 80943/230400 words 不同。
默认源码参数的独立结果在 `build/rolling_slices_default_1211.log`，仍有
154220/230400 words 不同；slave 的相机外参共轭尚未从源码初始化接入。
另有完整静态基底与非活动行，以及少量投影浮点差异仍未闭环。
**本次只闭合了给定原版采样与外参后的切片矩阵转换，不是完整 rolling、
完整视频或所有算法 1:1 的完成声明。** 此前共享旧源码 rolling 网格的图像
阶段证明仍只适用于当时的输入，不能代替修正后网格的端到端复验。

### 1.2.11 rolling 端到端 CPU 网格闭环（2026-09-07）

后续已闭合上述已知差异：

- `VideoSliceTiming` 新增 `include_next_attitudes`；普通 panorama rolling
  在当前组末尾截断，3/4 模式保留下一组。一般采样 API 的默认行为保留。
- `makeDjiOq101PanoRollingOptions` 从标定独立生成两眼 post0/post1，包含
  原版 rotationToQuaternion、坐标轴旋转、反向 Hamilton 乘法和求逆；四组
  double 位型与原版初始化完全一致。正式 Main10 Stitcher 初始化并保存
  这些参数，逐帧调用不再传空 options。
- CPU 相机外参遵循原版 `/180` 后乘 `3.141592653`，使用 EIS double
  three-axis 旋转。此前系统 pi 的差异正是剩余少量 UV 差异的来源。
- 动态 rolling 以全行静态网格为初值；level 2 仍只填活动行。低级 refine
  继续保留调用者给出的初始非活动行，不混淆两种 API 的契约。

独立 native oracle 使用源码初始化参数，没有启用 native-post 诊断覆盖：

| 模式 | 连续帧数 | 完整 UV float words | 差异 |
| --- | ---: | ---: | ---: |
| 默认三轮 | 64 | 7,372,800 | 0 |
| 单轮 level 1 | 8 | 921,600 | 0 |
| 静态缓存 level 2 | 8 | 921,600 | 0 |

日志分别为 `build/rolling_mesh_fixed_1211_64.log`、
`build/rolling_mesh_level1_1211.log`、`build/rolling_mesh_level2_1211.log`。
64 帧采样与两眼 4,915,200 个矩阵 float words 也全为零差异。
捕获目录 `build/native_rolling_mesh_fixed_1211_64` 的 manifest 记录原版版本、
输入、模式和各捕获文件 SHA256。

新增 `tools/research_rolling_mesh_1211_replay.cpp`，仅链接源码 SDK，读取
独立 native 捕获作逐字节比较。在 App 路径禁止读取的 sandbox 中，64 帧
7,372,800 words 通过；dyld 日志无 Studio/private libraries，负对照读取
Info.plist 确实被拒绝。证据：`build/rolling_mesh_source_only_1211_64.log`
和 `build/rolling_app_denied_control.log`。

8 项测试全部通过：主测试、EIS rotation/stabilizer/global-render/
cpu-cylinder、Metal GPU、P010、Main10 Stitcher；见
`build/rolling_mesh_fix_tests.log`。主测试新增从真实标定得到四组原版外参
的逐位断言，保留上一节原版切片矩阵 golden。

更新网格后的真实 PanoRect 在 3840/6000/7680 宽度、两帧两眼共
175,564,800 bytes 与原版逐位一致。日志
`build/pano_rect_rolling_fixed_1211.log`、`build/pano_rect_rolling_fixed_6000.log`、
`build/pano_rect_rolling_fixed_7680.log`。新的 4K HP 输入在
`build/real_projected_rolling_fixed_input`，与历史旧网格输入分开存放。

重新构建正式 SDK/CLI 后，无 App 访问的 6 帧 HighPrecision + source NN +
EIS 组合运行成功：7680x3840、50 fps、HEVC Main10、完整解码成功；
rolling_changed=5、global_changed=5，P010 CPU 上传/回读均为零。
结果 `build/source-hp-eis-rolling-fixed-8k50.mp4`，验证报告
`build/source_hp_eis_rolling_fixed_verification.json`。
这证明更新后的组合运行，不是整段视频原版像素一致性证明；更新后 HP/
Cylinder/Global 最终参考仍需重新捕获和源码重放，不能沿用旧网格结果。

上述新网格的原版 HP 捕获已完成：`build/hp_rolling_fixed_capture`，golden
`tests/high_precision_rolling_fixed_product_golden.hpp`，输入来自新 PanoRect。
独立源码 HP 重放在禁止 App 访问下通过：11,796,480 个图像字节及 62,240
个补偿参数 float words 全部一致，private_libraries=0，日志
`build/hp_rolling_fixed_replay.log`。

新原版 HP 输出进入 Cylinder 和 Global 后，两帧每个阶段的 58,982,400
个 half words 均逐位一致，日志 `build/cylinder_rolling_fixed_1211.log` 和
`build/global_rolling_fixed_0.log` / `build/global_rolling_fixed_1.log`。
各捕获目录 manifest 链接上游输入并保存文件 SHA256。

额外重跑 `research_oq101_stabilizer_oracle.cpp`，扩展其初始化对照以覆盖
新 rolling 外参：32 组初始化/采样变体及整段 6,606 帧，共 147,440 个
独立原版 double 位型比较通过。日志 `build/oq101_rolling_fixed_eis_oracle.log`。
该工具与本次 rolling 网格 oracle 分别覆盖全局 D/E 与逐行去滚动，
不会再仅以共享源码矩阵来暗示原版矩阵已被验证。

最终公共 SDK 重放也已完成：`build/main10_rolling_fixed_reference_replay.log`，
禁止 App 访问，使用完整 DjiOq101Main10Stitcher 处理真实 P010 输入，两帧
3840x1920 最终全景共 58,982,400 个 half words 与新版各阶段组合参考
全部逐位一致，private_libraries=0。此参考的 rolling 网格及 D/E 已分别
经过上述独立原版验证；仍需区分“各原版阶段组合参考”与直接运行完整
Studio 宿主输出的对照。当前 8K 证明范围是 6 帧组合运行及独立图像阶段，
还不是同等范围的最终 8K 全像素比较。总目标保持未完成。

### 8K 真实输入阶段对照扩展（2026-09-07）

研究 HP oracle 不再写死 3840x384，按真实接缝文件大小识别
3840x384、6000x600、7680x768，并在模型初始化前验证全部输入边界。
原版 8K Setup 确认接受 seam=linear=7680x768；原版补偿 ROI=292、
alpha 扩展高度=400（4K 为 146、200）。研究 Cylinder 工具此前固定 200
的校验被替换为合法尺寸校验并读取独立捕获的实际扩展高度；未修改 SDK
补偿算法。HP capture replay 同样从输入识别尺寸并在昂贵初始化前预检。

新版原版 8K HP 图像哈希为 frame 0 `aaab724a77d64b94`、frame 1
`422243aa5c7d9761`，golden 在
`tests/high_precision_rolling_fixed_8k_product_golden.hpp`。
独立源码 HP 重放在禁止 App 访问下，47,185,920 个图像字节及 124,480
个补偿 float words 全部一致，private_libraries=0；日志
`build/hp_rolling_fixed_8k_replay.log`，原版日志
`build/hp_rolling_fixed_8k_oracle.log`。

原版输出接入 7680x3840 Cylinder、Global 后，各阶段两帧共 235,929,600
个 half words 与源码逐位一致。日志 `build/cylinder_rolling_fixed_8k_1211.log`、
`build/global_rolling_fixed_8k_0.log`、`build/global_rolling_fixed_8k_1.log`。
各捕获目录的 manifest 链接上游并记录 SHA256。完整公共 SDK 重放工具
新增显式 panorama-width 参数，保留默认 4K。

完整宿主入口调查新增只读研究工具
`tools/research_pano_host_1211_introspection.mm`：锁定原版 bundle 指纹，
读取运行时类型而不初始化渲染器。`build/pano_host_1211_abi.txt` 确认
PanoRendererImpl 的完整 texture 输入/输出入口，PanoPipeline 和 PanoRectPass
实例布局，以及携带前/当前/后 IMU 指针和曝光的 EisFrameMeta。
PanoContext 是 C++ 对象，入口类型仅暴露 void*；仍需完整恢复其初始化和
InnateMeta/VideoInfo 填充，不能把当前阶段组合参考当作已运行完整宿主。

8K 公共 SDK 最终重放完成：
`build/main10_rolling_fixed_8k_reference_replay.log` 在禁止读取 Studio App 的
sandbox 中，通过完整 DjiOq101Main10Stitcher 处理真实 P010，两帧
7680x3840 最终输出共 **235,929,600 个 half words** 与原版阶段组合参考
全部逐位一致，private_libraries=0。HighPrecision、source NN 和 EIS
同时启用。此项补齐此前只做到 8K 组合运行、尚缺最终像素对照的缺口；
完整 Studio 宿主的初始化与实际调度调用链仍未直接执行验证，目标不标完成。

### 1.2.11 原版 MetaCollector 初始化桥接（尚未完整通过）

新增研究探针 `tools/research_pano_host_1211_metadata.mm`，仅加载 SHA256
锁定的派生 PanoPreview bundle，不进入 SDK 构建或运行路径。通过原版
构造器和 setter 输入源码解析的标定、时序和姿态，调用原版 parseMetadata
与 getInnateMeta；显式接受 video-resource/dbpm/dbpa 研究参数。

已确认 raw presence mask 的 bit 0 是 setCalibrationSize，而非姿态数据。
传入两镜头真实标定尺寸后 mask 从 0x7fe 变为 0x7ff。setProductName
必须接收 OSV 的原始 product_name；直接传映射后的 10.1.0 会再次映射为
not-set。原始名称经原版 getVideoInfo 正确映射为 10.1.0。

样本中 dbpm atom 位于字节 2852346281（12 字节 atom），值 21；未找到
 dbpa 标识。探针当前显式使用 video-resource=0、dbpm=21、dbpa=-1，
其中资源路由尚待完整原版调用链确认，不作为自动提取已完成的证据。
补入真实曝光和 vsync 后，原版仍返回 parse=false，错误为
`增稳metadata数据量异常 _assembleFrameMetaOfIMU_raw`。因此尚需恢复
VideoMetadataInformationExtractor::FrameMetaOfIMU 的实际 ABI 和数据。

尽管 parse 未通过，原版 getter 已输出 IMU rate=1000、raw ITD=-168、
LRO=4226、sensor/calibration=3840x3840、内部尺寸1920x1920、grid=240x120。
这些仅是初始化字段证据，不能把非零 InnateMeta 当成完整元数据校验通过。
日志：`build/pano_host_1211_metadata.log`，探针退出码1如实保留。

### MetaCollector 逐帧 ABI 与上下文元数据传递通过

继续恢复 extractor 原始 FrameMetaOfIMU：每组 DeviceAttitude 为 0x28 字节，
包含 uint64 timestamp、vector<vector<float>>（每个 quaternion 为 w/x/y/z
四个 float）及 float offset；三组后为 vsync，FrameMeta 大小0x80，
pair<uint64, FrameMeta> 步长0x88。依据为原版 extractor 0x1002fac80
明确构造四个 float，以及 collector 0x10021883c 读取 packed float
并转换为 EIS x/y/z/w double。不能根据尺寸相同的 vector ABI 把内部
元素误当作 double；探针已修正这一点。

填入真实 current/previous/next 多姿态组（缺失组保持空），原版
parseMetadata 返回1，raw_mask=0x7ff。通过原版逐帧 getter 核对全部
6,606 帧：531,800 个 quaternion double words 逐位一致；三组的时间戳、
offset、数量及每帧 vsync、曝光分子/分母、frame timestamp 全部一致。
这证明桥接输入经原版转换后与对应 SDK 解析字段一致；并不等同于独立
原版 OSV 提取器的端到端输入验证。

VideoInfo ABI 大小0x48，原版 getter 输出 product=10.1.0、mode=0。
已调用原版 PanoContext C2/D2 和 InnateMeta copy assignment，完成
上下文元数据传递并检查全部0x48字节 timing/grid 尾部一致及对象边界
canary 未变。输出 `native_context_metadata_copy=exact renderer_setup=not_run`。
尚未调用完整 renderer setup/render。

当前日志 `build/pano_host_1211_metadata.log` 退出码0，取代上一段失败
运行的同名日志。原版仍报告缺少传感器温度，但 parse 返回成功；温度
字段和宿主资源参数的真实提取/路由仍需补证，不能忽略该覆盖缺口。

### OQ101/OQB101 逐帧传感器温度解析

源码 `VideoImuFrame` 新增可选 sensor_temperature，已知 OQ101/OQB101
schema 从 FrameMeta.camera(field 2).sensor_temperature(field 16) 的
field 1 fixed32 读取 float，保留缺失消息与显式0的区别。字段号依据
1.2.11 OQB101 serializer 0x100304e20 的 wire tag 0x82 0x01；内部
SensorTemperature parser 0x1002b5048 接受 tag 0x0d。未知产品不猜字段号。

真实样本全部6,606帧存在温度值。研究桥接调用原版温度 setter（swap
语义，非 const 引用），并逐位核对原版 getSensorTemperatureAtIndex。
parseMetadata 返回1且诊断字符串为空；此前缺温度的诊断已消除。
本样本 master/slave temperature_compensation_enabled 均为false。

此项只补齐真实字段和 collector 输入验证。启用温度补偿的素材还需
验证两条镜头温度轨道到公共 SDK 动态网格的路由；不得将当前单条 IMU
帧列表的温度任意复制到另一镜头作为等价实现。完整原版 renderer
仍未直接运行。新增解析测试覆盖温度缺失、空消息0、非零42.25。

### 原版 EisFrameMeta 宿主取帧边界验证

研究桥接新增实际72字节 EisFrameMeta 返回 ABI，通过原版
getEisFrameMetaAtIndex 对6,606帧逐项核对 index、current/front/back
指针、曝光及 timestamp。首帧 front 与末帧 back 指向非空的空姿态
占位对象，未错误复用当前帧；输入-1和帧数时分别钳制到首/末帧。
全部通过，日志 `native_eis_frame_wrappers=6606 boundary_clamping=exact`。

原版 collector getter 没有填入 sensorTemperatureSlave/Master 指针，
这两项始终为空。两镜头温度走独立接口：宿主0x100156f20/24分别传入
两个8字节 {bool valid,float value}；PanoRendererImpl 0x100256e50
转发到 context+0x3e8 的 EisWrapper；后者0x100212934分别复制到
+0x464/+0x46c。这解释了只恢复 EisFrameMeta 并不能自动完成温度路由。

另外，PanoRendererImpl setupPipeline 的成功返回值本身不足以证明
渲染器已接通：0x1002532a8路径可在 renderPipeline 仍为空时到达返回0。
后续宿主探针必须同时检查实际 pipeline 类和非空渲染资源，并运行
texture 输入/输出验证。禁止仅按 init 非nil或setup=0报告完整宿主通过。

### 温度解析后的完整回归与旧版私有 Host 测试拆分

完整45项 CTest 已结束（324.33秒）：43通过、1跳过（GPU compute）、
1失败。失败是 test_pis_flow_ai_sep_metal 中旧版1.1.45私有Host调用
拒绝当前1.2.11指纹，并非温度解析回归。原始失败日志保留在
`build/sensor_temperature_tests.log`，不把该次运行记录为全绿。

同一测试文件的源码桥接契约仍默认执行；旧版私有Host生命周期测试
改由 --private-host-1145 显式调用。CMake选项
PANOSTITCHKIT_TEST_PRIVATE_HOST_1145（默认OFF）注册独立research标签
测试。重新构建后默认桥接测试通过，并在禁止读取Studio App的sandbox
中通过：`build/metal_bridge_without_studio.log`。显式旧版Host调用仍
返回1并拒绝1.2.11，日志 `build/private_host_1145_version_rejection.log`，
未放宽指纹校验。其余43项未改测试代码，不重复运行完整NN初始化。

双镜头温度来源进一步确定：主轨由 MetaCollector 提供；第二轨经
MetaAsyncTask::GetResultTrackSecond（0x100156d3c）取得
SimplifiedMetaCollector，依据相同索引或时间查询温度（0x100156d54..
0x100156d84），再由独立 Track0/Track1 setter 转发。后续源码路由
必须保留第二元数据轨的温度，当前只保留带姿态的imu_frames还不够。

### 保留不带 IMU 的第二轨温度

DjiVideoMetadata 新增 sensor_temperature_frames，逐条保留温度及原始
frame sequence/timestamp、stream_id、metadata_track、metadata_sample。
该收集步骤在 IMU attitudeScore 过滤之前执行，因此不再丢弃没有姿态的
第二轨温度；不会把这些帧混入用于增稳索引的 imu_frames。

独立工具 tools/research_temperature_tracks_1211.cpp 在禁止读取 Studio
App 的sandbox运行，并检查dyld未加载私有运行库。真实8K50样本输出：
metadata track 3和4各6,606条，共13,212条，温度范围都为39..47；
两条轨的stream_id均为0，所以stream_id不足以决定镜头对应关系。
6,606条IMU温度与按轨道/样本/帧身份找到的温度记录逐位一致。
日志 build/temperature_tracks_1211.log，退出码0。

新增无IMU的camera-only protobuf测试，验证温度及帧、轨道身份保留。
CMake全目标构建通过；metadata主测试、OSV调度、Main10 SDK三个相关
测试全部通过（build/temperature_tracks_tests.log，10.72秒）。

此项补齐数据保留，不宣称已完成两镜头到动态温度网格的路由。后续应
依据视频/metadata轨道关联而非两条轨都为0的stream_id确定镜头，并按
原版索引/时间规则查询。完整原版渲染宿主仍未直接执行。

### 温度 Track0/Track1 到 EIS 镜头的映射约束

检查真实OSV tkhd/hdlr/tref：视频轨索引0/1（track id 1/2），
元数据轨索引3/4/5/6（track id 4/5/6/7）；各轨均无tref。
结果 build/osv_track_associations_1211.json。不可用不存在的容器关联
推断元数据镜头映射，也不可依赖此前两轨均为0的stream_id。

原版EisWrapper setter 0x100212934把Track0复制到+0x464，Track1
复制到+0x46c。camera00/master网格入口0x1002114ec读取+0x46c；
camera01/slave网格入口0x100211558读取+0x464。故该包装层映射明确为
Track0 -> slave，Track1 -> master。

新增 tools/research_temperature_routing_1211.py，对派生bundle先锁定
SHA256，再重新运行有界反汇编检查setter和两个dispatch。执行通过，
输出 build/temperature_routing_1211.json。这是包装层路由证据，不等同
于已经验证OSV轨选择或完成源码动态网格温度接线。下一步应沿producer
对frame_metadata_track_0及MetaAsyncTask第二轨的选择恢复实际关联。

### 原版主次元数据流的选择（1.2.11 build 28782）

MetaAsyncWorker::scanStreams（0x100221c18）顺序遍历 AVStream 数组。
0x100221c6c..0x100221c84 检查 codec_type == 2 且已选数量 <= 1，
将符合条件的流加入 +0x220 的向量。因此选择前两条 DATA 流，选择条件
没有检查 djmd FourCC，也不使用 protobuf stream_id 或容器 tref。
ensureFrameData0 在 0x100222110 以 ordinal=0 调用 getProductMetaByFrame；
ensureFrameData1 在 0x1002267d4 传 ordinal=1。后者在 0x100223d64
用这个 ordinal 索引所选流向量。

research_temperature_routing_1211.py 已加入这些原版指令的检查，并可
接收 OSV 路径，列出系统 FFmpeg 识别出的前两条 DATA 流。对当前真实
样本执行通过：索引 3 和 4，均为 djmd；后面的 dbgi 流不入选。
报告仍写入 build/temperature_routing_1211.json。此项包含锁定二进制的
静态检查和系统 FFmpeg 的流清单，没有执行原版 demuxer。

结合此前包装层证据，当前样本的候选路径为索引 3 → Track0 → slave，
索引 4 → Track1 → master。尚须验证按索引/时间取值和温度滤波状态的
执行顺序，才能将其作为完整动态温度补偿的等价性结论。此次没有改动
生产渲染路径，也未扩大已有逐位一致测试所覆盖的范围。

### 温度索引、时间查询和第二轨配对的原版运行验证

research_pano_host_1211_metadata.mm 已重新编译并运行锁定版本的原版
MetaCollector。对真实样本全部 6,606 帧验证时间偏移等于相对首帧
timestamp 的整数毫秒（除以 1000）；完成 26,423 次最近帧查询，包括
6,602 个等距中点。中点选择后一帧，时间范围外选择端点。温度索引
查询则对 -1 和 size 返回 -1.0f，不能套用 EIS 帧包装器的索引钳制。

同一工具增加 SimplifiedMetaCollector 的真实 libc++ 对象布局（四个
vector、两个 bool 和 string，静态断言大小及偏移），调用原版解析及
查询函数。合成曝光时间为 1000000/1020000/1040000，温度时间戳刻意
设为无关且乱序的 99/7/500，温度值为 11/22/33。原版输出毫秒时间线
0/20/40，温度仍按序号为 11/22/33；10 和 30 毫秒分别选择 22 和 33。
删除第三条温度后，parseMetadata 仍返回 true，但 temperatureValid
为 false、值向量为空、错误信息非空、索引查询返回 -1.0f。

证据日志 build/pano_host_1211_metadata_time.log，退出码 0；此前
531,800 个四元数 double 字和全部帧包装器检查亦通过。该验证使用原版
研究依赖，不能作为 SDK 无私有库运行证据。第二轨案例为合成输入，
不是原版 OSV demuxer 的端到端测试。

此结果改变接线要求：第二轨需要保留独立的曝光时间线和记录数量，
不能将 sensor_temperature_frames 的时间戳直接作为原版时间查询轴，
也不能用按时间戳匹配的方式替代原版按序号配对。

### 源码保留第二轨曝光时间线

DjiVideoMetadata 新增 exposure_frames，保存有 frame header 和曝光
message 的帧身份及曝光数组，在 IMU 筛选之前收集。VideoImuFrame
保留 frame_header_present/exposure_time_present，使空曝光 message
仍形成一条曝光记录，缺失 message 则不形成记录。这与原版 extractor
0x1002f7a98..0x1002f7adc 的指针存在性检查及空数组处理一致。

新增 camera-only、空曝光、缺失曝光测试。CMake 全目标构建和 Make
构建通过；metadata、OSV scheduler、Main10 SDK 三项相关测试通过，
日志 build/exposure_tracks_tests.log（13.51 秒）。

更新后的 research_temperature_tracks_1211 在拒绝读取 Studio App 的
sandbox 中运行：真实样本轨道 3、4 各 6,606 条曝光，总计 13,212 条；
各轨首尾 timestamp 为 19034164033 / 19166267908。全部 6,606 条
IMU 曝光与新集合按帧身份查询的曝光数组一致；原有温度一致性检查
亦通过，私有动态库数量为零。日志 build/exposure_tracks_without_studio.log。

此项补齐动态温度时间查询所需输入。后续需把真实第二轨数据送入原版
SimplifiedMetaCollector 对照，再接入生产查询与温度状态更新。

### 源码温度时间线与真实双轨原版查询对照

新增 VideoTemperatureTimeline::fromMetadata，显式指定 metadata_track；
曝光记录构成相对首条曝光 timestamp 的整数毫秒时间线，温度按轨内
序号配对。非空且数量相等才有效；索引越界返回 -1，时间查询选最近帧，
中点选择后一帧。乱序曝光返回 invalid_format，不尝试排序改变序号。

research_pano_host_1211_metadata 将实际轨道 3 和 4 的独立曝光及温度
送入原版 SimplifiedMetaCollector，与 SDK 时间线比较所有帧索引、
时间点、中点及中点前后和越界查询。每轨 33,031 次，总计 66,062 次
float 逐位一致，退出码 0，日志 build/temperature_timeline_native.log。
此项直接对照的是 secondary collector；没有宣称完成整个宿主渲染。

源码独立工具在拒绝读取 Studio App 的 sandbox 中，每轨再验证 13,212
次索引/时间查询，私有库为零（build/temperature_timeline_without_studio.log）。
补充单元测试覆盖非关联温度时间戳、中点、int64 时间端点、数量不符
与乱序曝光；metadata、OSV scheduler、Main10 SDK 三项测试通过。
动态网格温度状态的生产接线仍待完成。

### 温度启用后的跨帧 rolling 网格对照

原版 smoothTemperature（0x10017010c）读取 EisBase+0x750 的上次
方向锁定帧索引，构造器在 0x10016a344 初始化为 0。普通方向矩阵
getMatrixForDirection 不更新该字段；写入位于 DirectionLock 路径。
研究工具逐帧断言未调用方向锁定时该字段保持 0。

research_rolling_mesh_1211_oracle 增加 PSK_ORACLE_TEMPERATURE=1
合成标定模式：两镜头标定温度 25°C，开启补偿，master/slave 的 k
分别为 0.0001/0.0002，输入温度分别为 40+frame%7 / 35+frame%11。
源码调用 updateDjiEisCpuTemperatures，再将有效温度用于 rolling 网格；
原版直接接收相同 SensorTemperature。32 帧双镜头共 3,686,400 个 UV
float 字逐位一致；切片旋转检查亦为零差异。该范围包含 frame 0 与
29/30 的平滑边界。日志 build/rolling_temperature_positive_1211.log，
捕获 build/rolling_temperature_positive_1211_capture，退出码 0。

第一次合成试验沿用了实际样本 -1000°C 的标定温度，只改补偿开关和
k，结果全部网格不一致（build/rolling_temperature_1211.log）。追踪
初始化发现 product=10.1.0 专有分支 0x10016a90c..0x10016a92c：
任一镜头标定温度低于 1 时，将 +0xd98/+0xd99 两个开关清零。后续
生产接线须保留此初始化条件，不能仅用两个 intrinsic 的布尔开关。
正温度案例验证原版 +0xd99 为 1 后才得到上述全等结果。

补充正温度、两个原始补偿开关均为 false 的对照（环境变量
PSK_ORACLE_TEMPERATURE_FLAGS_OFF=1）：原版 +0xd99 仍为 1，2 帧
230,400 个 UV float 字与启用温度滤波的源码逐位一致，退出码 0，
日志 build/rolling_temperature_flags_off.log。因此 OQ101 的专有规则
由两个标定温度门槛决定，不能额外与通用 intrinsic 开关做逻辑与。

这些是合成温度标定和真实 IMU 的算法对照，不能替代真实开启温度
补偿素材或完整原版宿主的端到端验证。本次没有修改生产渲染接线。

### 温度查询和滤波接入 SDK 动态网格

解析结果新增 metadata_track_indices，按选中轨道顺序保留容器索引，
不依赖各轨是否存在曝光/温度/IMU 数据。生产 OQ101 stitcher 初始化
前两轨的 VideoTemperatureTimeline，Track0 用于 slave、Track1 用于
master；按当前帧索引查询有效性和值，在生成 rolling 网格前更新温度
滤波状态并设置两个相机的有效温度。普通全景方向锁定关闭，last-index
保持原版初值 0。reset 同时清空时间线、滤波状态及启用标记。

OQ101 使用收窄到 float 的两个标定温度均 >=1 的启用条件。现有解析器
仍只支持选中非空 djmd/xtmd 样本轨，不宣称覆盖任意 DATA 流排序布局。
CMake/Make 构建通过，三个相关测试通过（build/temperature_sdk_tests.log）。

接线后的 public SDK 在拒绝读取 Studio App 的 sandbox 完成两帧 8K
HighPrecision+source NN+EIS 回放：235,929,600 个 half 字与既有组合
原版阶段参考逐位一致，私有动态库为零，退出码 0，日志
build/temperature_sdk_8k_replay.log。此实际样本标定温度为 -1000，
因此验证的是禁用补偿时的生产回归；开启补偿的证据仍来自上述合成
标定 rolling 网格对照，尚未生成开启补偿的完整 SDK 像素参考。

### 开启温度补偿的 8K 投影像素参考

研究专用 research_temperature_fixture_1211.hpp 将标定温度设为 25，
k 与输入温度序列匹配此前原版 rolling 温度试验；仅由研究程序显式
启用，不改变 SDK 的实际输入。PanoRect oracle 通过
PSK_TEMPERATURE_NATIVE_MESH 指定原版 UV 捕获，对重新生成的源码
温度网格逐位检查，并将原版捕获送入原版 PanoRect shader。

两帧双镜头 7680×768 投影共 94,371,840 字节逐位一致，退出码 0。
日志 build/temperature_projected_8k.log，输出与输入 UV 的 SHA256
记录于 build/temperature_projected_8k/manifest.json。初次调用因资源
路径为相对路径被拒绝，改用绝对路径后完成，未放宽检查。

高精度 NN 原版/源码对照已启动，输入为上述投影，目标输出
build/hp_temperature_8k_capture 与 build/hp_temperature_8k_golden.hpp；
在其终态结果被确认前不能将该阶段计为通过。公开 SDK 回放工具也已
支持显式 PSK_ORACLE_TEMPERATURE 合成输入，并编译通过，尚未对
温度补偿完整最终像素参考运行。

### 温度补偿 8K 高精度 NN 与后续渲染阶段

上述高精度进程已退出 0。两帧 source/native full HP 接缝图
47,185,920 字节、CPST 124,480 个 float 字逐位一致；日志
build/hp_temperature_8k.log，捕获 build/hp_temperature_8k_capture，
golden build/hp_temperature_8k_golden.hpp。

Cylinder oracle 增加编译时 PSK_TEMPERATURE_GOLDEN，保留接缝及
CPST 的哈希检查；必须指定温度 golden 才允许合成温度运行。两帧
7680×3840 Cylinder 共 235,929,600 个 half 字零差异
（build/cylinder_temperature_8k.log）。随后全局旋转 shader 每帧
117,964,800 个 half 字零差异（build/temperature_global_0.log、
build/temperature_global_1.log）。最终参考和各阶段输入输出校验链为
build/temperature_8k_final_capture/manifest.json。

该参考组合原版各阶段，未运行完整原版宿主；全局旋转矩阵来自源码
stabilizer，不能据此独立证明正标定温度下原版宿主的矩阵选择。

公开 SDK 对该温度参考的两帧 8K HighPrecision+source NN+EIS 联合回放
已在拒绝读取 Studio App 的 sandbox 完成，退出码 0：235,929,600
个 half 字逐位一致，私有动态库为零。日志
build/temperature_enabled_sdk_8k.log。此项验证生产温度路由及滤波
接线与组合参考一致，完整宿主及真实开启温度补偿素材的验证仍缺失。

### 完整宿主管线选择的生产路径证据

process_pano_image_internal_extractor 在 0x100154de0..0x100154e3c
读取 sidedata.spherical、input_cylinder_image、output_type；当
use_extractor==1 时用 panorama.extractor_output_type 覆盖输出类型。
前两项按位或为 0、有效输出类型为 1、getInnateMetaValid 为真时，
0x10015589c..0x1001558bc 选择 type=4，0x1001565c0 写入 context+0x138。
renderer setup 在 0x100253214/0x100253254 处理 type=4。

扩展原版 ObjC runtime inventory，确认 FisheyeToCylinderEisPipeline
实例大小 976；setupWithPanoContext 的 image offset 为 0x230768。
该 setup 初始化 Stitcher、EIS mask seam pass、Cylinder pass、
Cylinder rotate pass。自身 ivar offset：stitcher=912，seamRectPass=920，
srgbSeamRectPass=928，eisCylinderPass=952，eisCylinderRotatePass=960。
日志 build/pano_host_1211_pipeline_abi.txt；有界 setup 反汇编保存在
build/pano_cylinder_setup_1211.txt。

新增 research_pano_pipeline_selection_1211.py，锁定 bundle SHA 后检查
生产选择、context 存取及 setup 各阶段调用，退出码 0，报告
build/pano_pipeline_selection_1211.json。此项确定后续应构造的实际
管线和条件，尚未构造完整 renderer 或取得其输出纹理。

### 上下文构造器不提供完整生产默认值

research_pano_host_1211_metadata 在调用原版 PanoContextC2 前，仅对
已确定类型的 21 个 scalar 字段填入 0xa5 标记，不触碰指针、string
或 vector；构造后逐字节检查是否仍为标记。运行退出 0，日志
build/pano_context_initialization_1211.log；已有 metadata 查询检查亦通过。

19 个字段保持未写入：0x64/68（网格尺寸）、0x138（管线类型）、
0x3f8/3fc、0x458（拼接方法）、0x430/440/444/448/470（接缝参数）、
0x90/98/718（double 尺寸参数）、0x3d1/414/488/49d/710（开关）。
仅本次检查的 0x49e 和 0x6f9 被构造器写入。日志中 context.default
数值行是标记试验的原始快照，不代表默认值；以 constructor_wrote
为准。未写字段在本工具继续执行前恢复为零，不用于渲染。

这说明清零内存再调用构造器不能获得原版生产配置，必须从上层
producer 恢复赋值。DualStitcher initWithPanoContext 从 context+0x458
选择方法，从 +0x98 和接缝比例构造尺寸，并读取 +0x418/420/428 的
路径配置；PanoUtil::getMeshPathFromSerialNum 返回固定
Stitcher-Mac.bundle，网格路径以 context+0xf0 为根拼接。下一步须
恢复这些生产字段后才能将宿主初始化成功作为有效证据。

### 生产尺寸与接缝字段恢复及布局纠正

生产写入指令确认 +0x90 是 32 位标志，表示独立双输入，不是 double；
+0x98/+0xa0 是单眼宽高 double，+0xb8/+0xc0 是输出宽高 double，
+0xa8/+0xb0 为视口原点 0。之前快照将 +0x90 当作 double 的解释
应废弃；研究工具已纠正标记宽度、加入 +0xa0，并改用 snapshot 命名。
启用 panorama_auto_proxy 且 multispec.origin_texture_width/height
有效时用原始尺寸，否则从输入纹理尺寸及独立输入标志计算。

0x1001566bc 将常量池 0x10036bc70 的四个 int 写入 context+0x64：
3840/1920/3840/3840。它们不是 InnateMeta 的 240×120 EIS 网格。
接缝字段 +0x430=0.2f、+0x448=0.1f、+0x440/+0x444=1.0f；
+0x458 来自 panorama.stitcher.type。路径来自 ml_stitcher_model_path
（+0x420）、ml_stitcher_log_path（+0x418）、ml_stitcher_cfg_path（+0x428）。

新增研究专用 research_pano_context_geometry_1211.hpp，把上述已恢复
字段写入原版构造的 context，显式输入单眼 3840×3840、输出7680×3840、
独立纹理和方法3。编译运行退出0，日志 build/pano_context_geometry_1211.log，
原有元数据对照和上下文保护区检查均通过。选择审计脚本同时校验相关
存储指令和 Mach-O 常量池。该 helper 只覆盖 geometry 子集，资源和
其余 producer 开关仍须补齐，尚未执行 renderer setup。

### 原版 DualStitcher 高精度包装器实际初始化

研究桥接增加 PSK_NATIVE_DUAL_SETUP，显式配置 Metal device/queue、
项目内模型与 cfg 目录、日志路径及产品字符串。第一次运行退出 1：
context+0x458=3 实际选择内层普通 AI 方法 1，状态 0x10；非空包装器
与非空 inner 都不能证明初始化成功。日志保留在
build/native_dual_host_setup_1211.log。

0x10025e470..0x10025e498 确认两套方法编号：context type=5 选择
内层 raw 方法 2；否则 context+0x414（producer 的 ml_stitcher）非零
选择高精度方法 3；否则 context type=3 选择普通 AI 方法 1，其余为 0。
producer 在 0x100155720..730 读取 ml_stitcher，在 0x10015670c..718
写入 +0x414。+0x468 的产品 NSString 来自元数据，本样本为 10.1.0。
选择审计脚本已增加内层方法映射的指令校验。

补齐 +0x414=1 与产品后，原版初始化实际退出 0：method=3，
seam=7680×768，status=0x100，inner 非空；原版另报告 all_allocated=1。
日志 build/native_dual_hp_host_setup_1211.log。此项使用私有库作研究
对照，SDK 生产路径没有因此增加私有依赖。它证明高精度包装器的
初始化配置已接通，不证明完整 PanoRenderer 已渲染或输出逐位一致。

### 原版三个渲染 pass 实际初始化

PanoRectPass::setupPipeline 在 0x10023f284 读取 context+0xe8 的
NSString 路径，再调用 newLibraryWithURL:error:；它是 shader 库文件
路径，与 +0xf0 的资源目录不同。研究桥接增加独立模式
PSK_NATIVE_PASSES_SETUP，校验原版 pano.metallib SHA-256 后分别调用
initEisCpuMaskWithPanoContext、initEisCpuCylinderWithPanoContext 和
initEisCylinderRotateWithPanoContext。

build/native_passes_host_setup_1211.log 退出 0：三个 pass 均取得非空
pipelineState 与 pipelineStateProxy，顶点缓冲各 460800 字节，原版报告
28800 顶点与 57356 索引。此次没有执行 draw，没有完整 renderer、
没有逐帧更新 EIS，也不能据此声称整帧等价。此独立探针避免为 shader
初始化检查重复加载 NN 模型；原版完整管线后续仍须联合验证。

### 完整 PanoRenderer 初始化接通与双眼顺序来源

PSK_NATIVE_RENDERER_SETUP 与 PSK_NATIVE_RENDERER_SHADER 研究模式
实际调用 PanoRendererImpl::initWithPanoContext。设置 metadata/innate
有效标记后，由原版 renderer 创建 EisWrapper 和实际管线，不替换
其内部初始化方法。build/native_renderer_host_setup_1211.log 退出 0：
管线类为 FisheyeToCylinderEisPipeline，EIS 对象非空，三个 pass 的
主/代理 GPU state 与顶点缓冲有效，双接缝纹理和柱面纹理非空；
内部高精度方法 3、接缝 7680×768、状态 0x100。联合路径中原版设置
device_type=1，区别于前一轮单独包装器初始化的 0。

此运行只初始化，未提交任何帧或执行 draw；EIS 对象非空也不单独
证明时序增稳正确。完整帧输出与 SDK 的对照尚未完成。

渲染入口 0x100254c14..cb0 会依据 context+0x460 选择双眼交换。
当第二输入存在、metadataValid=1 时，type=4 在该值为 0 时交换，
其余类型在值为 1 时交换。producer 0x1001553e4..43c 比较产品与
ProductName::kProductName_10_1_0，结果在 0x1001566b0 写入 +0x460。
因此它不是任意的用户开关；本样本应为 1。研究桥接已补入产品比较，
并加入静态审计。上面的初始化运行早于这项赋值修正，未执行渲染，
不能拿它作为相机顺序正确的动态证据。

### 全局增稳融合帧 ABI 与 producer 调用顺序

新增研究 NativeGlobalFrame（0x60 字节），对应
MetaCollector::_getFrameMetaAtIndex（0x10021adf0）返回值以及
PanoRendererImpl::getEisMatrixWithFrameMeta（0x100256f90）的复制布局：
index +0、vector<Quaternion> +8、两个温度结构 +0x20/+0x28、
四个 64 位标量 +0x30..48、int +0x50、double +0x58。部分辅助标量
语义尚待恢复，研究类型明确保留 auxiliary 命名。此结构与 72 字节的
滚动快门 EisFrameMeta 指针包装不同，不应混用。

实际调用全部 6606 帧的原版 getter，与传给 collector 的融合姿态
输入对照：531720 个 double 分量逐位相等，所有索引、姿态数量及
两项曝光值一致。build/native_global_frame_metadata_1211.log 退出 0，
已有滚动 IMU、温度、上下文检查同时通过。此验证恢复 getter 的输入
数据桥接，不是全局增稳算法输出的等价证据。

producer 先在 0x100156c84 设置当前 EisFrameMeta，随后修改绝对索引、
设置前后物理四元数区间、去滚动级别及当前帧索引。方向选择在
0x100156e30..70：direction_lock 非零走锁定接口，liveview 非零走单位
矩阵，否则调用 getFrameMeta(0)，再传给 getEisMatrixWithFrameMeta。
这里的 0 是时间查询参数，不能替换成当前帧索引；当前 IMU 已由独立
接口设置。有效元数据时，帧内/帧间增稳开关分别来自
panorama.stabilize.intra_frame 与 panorama.stabilize.inter_frame；
无效时两者清零。上述调用点已加入版本审计并执行通过。完整 renderer
的实际帧提交、方向参考及输出仍须联合验证。

### 原版方向参考经完整元数据结构的动态对照

新增研究模式 PSK_NATIVE_GLOBAL_FRAME_SETUP。使用前述原版
MetaCollector::getFrameMeta(0) 返回的拥有 vector 的 0x60 字节结构，
按实际 Objective-C 按值 ABI 调用 EisWrapper::getMatrixWithFrameMeta。
EisWrapper 由真实 InnateMeta/VideoInfo 和 Metal device/queue 初始化，
没有替换其内部方向算法。原版在 +0x480 写入的 4×4 float 矩阵，与
SDK DjiOq101EisStabilizer::matrices(md,0) 的方向矩阵按原版列主序
排列并 float 舍入后，16 个 float 位模式全部一致（包括负零）。

build/native_direction_anchor_source_1211.log 退出 0，
build/native_direction_anchor_1211.f32 为 64 字节原版矩阵捕获；
时间偏移 0 选中 index=0、20 个姿态四元数。该证据补上从原版
MetaCollector 返回结构、Objective-C 包装器到方向矩阵的实际链路。
它只覆盖当前样本的初始方向参考，未提交完整 renderer 的当前帧、
未验证时序 mesh 更新或最终纹理，不应扩展为整帧一致性结论。

### 当前帧经过原版 EisWrapper 的柱面增稳矩阵

在方向参考探针中加入真实 MetaCollector::getEisFrameMetaAtIndex 的
72 字节包装，逐帧调用 EisWrapper::setEisFrameMeta，再调用原版
getMatrixForCylinderEisAndHorizontal，使用 GLKit 的真实 GLKMatrix3
返回类型以保持 ABI。首轮 build/native_current_frame_source_1211.log
退出 1；完整差值日志 build/native_current_frame_difference_1211.log
显示 9 个元素恰好对应转置位置，三个对角元素逐位相等。

原因是研究比较将 GLKMatrix3.m 的列主序与 SDK studio_view.row_major
直接按相同下标比较。改按 (j%3)*3+j/3 映射数学位置后，连续 32 帧
的 288 个 float 全部逐位相等，日志
build/native_current_frame_layout_1211.log 退出 0；初始方向 16 个 float
对照亦通过。SDK 生产算法没有为通过此检查作修改。这个证据验证
真实当前帧元数据经原版包装器生成柱面增稳矩阵，仍不证明完整
renderer 的 mesh 调度、纹理采样及最终输出已等价。

### 原版包装器双眼网格与缺失镜头模型字段

在上述连续当前帧探针中加入原版 camera00/01 rolling mesh 指针接口，
固定 deRollingLevel=0，与此前 source-verified 的
build/native_rolling_mesh_fixed_1211_64 捕获逐位比较。初次运行
build/native_wrapper_mesh_source_1211.log 退出 1，第 0 帧 slave 不同。
研究桥接此前没有设置 MetaCollector 的 lens model，InnateMeta+0x240
因此为 0；早前对照使用 camLensType=8。

反汇编确认 MetaCollector::setLensModel(int) 0x100215504 写入 +0x598，
getInnateMeta 的 0x10021aa6c..70 复制到 +0x240；原版提取调用点
0x100225a44..50 将提取结构中的 float 转为 int 后调用 setter。
新增显式诊断开关 PSK_NATIVE_LENS_MODEL，设为 8 后重跑：
build/native_wrapper_mesh_lens8_source_1211.log 退出 0，32 帧双眼
3686400 个 UV float 与既有 source-verified 捕获逐位一致，同时
288 个当前矩阵 float 和 16 个初始方向 float 的源码比较通过。

这定位了本次网格差异为研究桥接缺失镜头模型配置，但尚未独立恢复
提取结构中该 float 在真实 OSV 上的来源。诊断开关不是生产默认值，
不能把手动指定 8 当作已验证的原版自动选择。下一步须补全元数据
提取来源并继续实际 renderer 的 mesh 调度与整帧输出。

### 镜头模型字段来源恢复

getDewarpParamsFromProto 在 0x1002f898c..94 将 protobuf 对象 +0x104
的 float 复制到提取结构 +0x80。DewarpParams::_InternalParse 在
0x1002ca0b8..c8 检查 tag 0xc5 并存入 +0x104，即 wire 字段 24、
fixed32 float。提取方在 0x100225198 将 master 输出放在 sp+0x340，
从 sp+0x3c0 读取模型并传入 setLensModel，故使用 master 字段。

SDK 元数据增加 calibration_lens_model，保留该原始 float；缺省遵循
proto3 为 0，非有限值拒绝。研究桥接自动将其传给原版 collector。
真实 OSV 无诊断覆盖运行 build/native_wrapper_auto_lens_1211.log
退出 0：自动取得 8，32 帧双眼网格 3686400 float、当前矩阵 288 float
和初始方向矩阵 16 float 的已有比较全部通过。解析 fixture 用不同的
master/slave 模型验证 master 选择。CMake/Make 构建及 Main10 测试通过；
解析测试日志 build/lens_model_parser_tests.log。此改变补齐元数据来源，
完整 renderer 最终纹理对照仍未完成。

### 原版 PanoPipeline 实际同步取网格

研究探针增加 PSK_NATIVE_PIPELINE_MESH，在真实 context+0x3e8 设置
已初始化的 EisWrapper，并构造原版 PanoPipeline。逐帧设置当前元数据，
实际调用 fetchRollingShutterCalibrationMeshForCamera；比较其内部
rollingShutterMeshPair（+0x2a0 master、+0x2b0 slave）的结果。

原版 fetch 在没有 worker 时自行创建并启动 RollingShutterAsyncWorker。
此探针没有 MetaAsyncTask；AddTask 在 0x10021341c..20 检查空任务后
返回空，fetch 在 0x10023a7d0..838 分配输出并直接调用 EisWrapper 的
同步网格接口。没有替换原版方法或注入预计算 UV。运行
build/native_pipeline_mesh_1211.log 退出 0：连续 32 帧双眼 3686400 个
float 与此前 source-verified 参考逐位一致，288 个当前矩阵 float 和
16 个方向矩阵 float 比较亦通过。

该证据覆盖原版存在的同步 fallback 路径，不覆盖带 MetaAsyncTask 的
异步预加载、完整 FisheyeToCylinderEisPipeline draw 或最终输出纹理。
SDK 生产路径未因本研究引入私有依赖。

### 首次完整 renderer 帧提交

PSK_NATIVE_RENDER_FRAME0 研究模式将真实双眼 P010 第 0 帧转为
RGBA16Float 输入，设置当前元数据、方向参考、帧内/帧间增稳，实际
调用 PanoRendererImpl::renderToTexture:inTexture0:inTexture1:。输出
7680×3840；build/native_renderer_frame0_1211.log 退出 0，捕获
build/native_renderer_frame0.rgba16f 含 117964800 个 half word，
115350275 个非零，非有限值为 0。与此前分阶段组合参考第 0 帧比较，
86719072 个 half word 不同，故不是等价通过。

日志暴露 context+0x118/+0x120 的遮罩路径契约：updateMask 会自行
拼接 resources/Stitcher-Mac.bundle/case_00，传绝对路径导致重复前缀
并使两个 mask 加载失败。研究桥接已改为 masks/default/mask_00.png
和 mask_01.png，相对路径修正后的输出使用独立文件保存。首次运行
确实执行 draw，但其无 mask 输出不能充当最终参考。默认 mask 是否
等于此样本生产选择、其余配置以及整帧差异仍须检查。

### 相对遮罩路径后的完整帧结果

build/native_renderer_frame0_relative_masks_1211.log 退出 0，遮罩已成功
加载，输出 build/native_renderer_frame0_relative_masks.rgba16f 有
117964800 个 half word，其中 117964786 非零，非有限值为 0。
default/mask_00.png 与 101_mask_fisheye_91_8_l.png SHA-256 相同
（1e4b72d7b566021a9816f7be0c09cf443ce5f8b6911dfea03e0955f9c7fe4601），
右眼对应文件亦相同
（260866a2942877da1cfda47148a83846fa8cf66c3d35b25f5b790ef1a8062c63）。

与已有分阶段组合参考的 R/G/B/A 不同 half 数依次为
28302947/28210083/28436435/0；与首次遮罩失败输出有 39184585 个
half 不同。修正路径有效，但整帧一致性仍失败。研究工具已增加
upSeamTexture、downSeamTexture、cylinderTextureBuffer 的独立捕获和
尺寸/格式日志，用于定位首个产生差异的阶段。

### 完整 renderer 中间阶段与生产标志核对

build/native_renderer_frame0_stages_1211.log 捕获成功，逐阶段比较脚本
tools/research_host_stage_compare_1211.py 现在分别统计四个通道，仍然在
任意通道不一致或尺寸不同时返回失败。第 0 帧两张 7680×768 BGRA8
接缝纹理的 B/G/R 全部与分阶段参考逐字节一致；Alpha 分别有 256138
和 255730 个字节不同。该结果不等于接缝阶段完全一致，遮罩与后续
动态 Alpha 写入仍需区分。

原版 cylinderTextureBuffer 实际为 3840×2160 RGBA16Float，而分阶段
参考为 7680×3840。完整反汇编确认它并非未使用的备用缓冲：
0x1002323d8 获取它作为 0x100232468 的 renderEisCpuCylinderTo 目标，
0x100232644 再获取它交给最终旋转阶段。原版 setup 在
0x100230908..948 仅当 context+0x6f9 和 +0x710 都等于 1 时分配
双倍眼宽×眼宽、格式 0x71 的纹理，否则固定为 3840×2160、context
指定的格式。当前浮点输入探针与生产输出格式契约尚未完全对齐，
不能把这一尺寸差异直接归因于 SDK 算法。

生产调用方 0x100159418..41c 固定设置 +0x710=1；随后
0x100159424..440 读取 out_tex_format，并将是否等于 0x8d76 写入
+0x6f9。研究探针此前遗漏 +0x710，现按证据补齐；该标志同时控制
0x10023254c 后的当前帧矩阵选择。没有为追求参考尺寸而强制 +0x6f9。
未修正标志的捕获与分阶段最终参考仍有 84949465 个 half word 不同，
记录于 build/native_host_stage_comparison_1211.json，不作为等价通过。

补齐 +0x710 后重新编译并完成实际 draw，日志
build/native_renderer_frame0_producer710_1211.log 退出 0。四张捕获纹理
与此前逐文件 SHA-256 相同；逐通道比较仍失败，故该标志遗漏并非此
第 0 帧差异的原因。新增生产标志及柱面分配分支的版本固定静态校验
已通过（build/pano_pipeline_selection_1211.json）。

另发现 PNG fallback 经 MTLTextureCache::textureForPath 调用
defaultLoaderOptions，0x10018e9c4..9e0 明确设置
MTKTextureLoaderOptionSRGB=false；现有分阶段探针则显式构造
BGRA8Unorm_sRGB 遮罩纹理。这是 Alpha 差异的待验证候选，尚未修改
SDK 遮罩采样契约，也未据此声称已恢复生产 NodeGraph 遮罩分支。

### 遮罩格式候选的实际排除实验

分阶段 PanoRect 探针增加两种诊断输入：PSK_NATIVE_LINEAR_MASK
将既有红通道数据放入 BGRA8Unorm；PSK_NATIVE_PNG_MASK 则直接用
MTKTextureLoader、SRGB=false 加载同一 default/mask_00/01.png。
后者实际返回格式 80。两种模式均完成两帧 draw，其与既有 SDK sRGB
路径共 94371840 字节中有 327701 个不同，故按探针契约返回 1。
日志分别为 build/pano_rect_linear_mask_1211.log 和
build/pano_rect_png_mask_1211.log；不是通过记录。

更关键的是，直接 PNG 模式与完整 renderer 的第 0 帧 post-draw
up/down 捕获比较，RGB 仍全部相同，Alpha 分别仍有 253096/262489
个不同（build/native_host_png_mask_comparison_1211.json）。因此
仅改变 sRGB 格式或使用原始 PNG 不能恢复完整 renderer 的接缝捕获。
下一步需区分接缝投影刚完成的输入和 stitching 后复用的纹理内容，
而不能依据此前格式推断直接修改 SDK 的默认遮罩采样。

### 高精度入口前后实际纹理观察

PSK_NATIVE_OBSERVE_HP 在研究进程中临时替换 DualStitcher 的
highPrecisionStitchSeamUp:down:isCompensate:error: IMP，保留原方法，
原样转发全部参数，并在作用域结束时恢复 IMP。只增加队列 fence 和
纹理读取，不更改输入像素、返回值或算法。运行时方法编码为
@44@0:8@16@24B32^v36。捕获前后双眼输入及返回的 seam；工具
tools/research_host_hp_observation_compare_1211.py 输出诊断统计，
不将有差异的比较当成通过。

build/native_renderer_frame0_hp_observed_1211.log 退出 0，确认实际调用
高精度入口恰好一次，isCompensate=0。调用前、调用后以及最终阶段
捕获的两张输入纹理全字节相同，因此 Alpha 差异在进入高精度调用
之前已经存在，不是该方法原地改写输入所致。与直接 PNG 投影参考的
Alpha 差异仍为 253096/262489；RGB 相同。

高精度返回 seam 与旧组合参考的 B/G/R 差异为
558269/555739/558535，A 相同。观察后的最终 8K 输出与未观察的
producer710 捕获 SHA-256 相同，未发现观察改变此次输出。
完整统计位于 build/native_hp_boundary_comparison_1211.json。
下一步回查原版 mask pass 参数和输入纹理，以及补偿开关的生产来源；
不能根据已证伪的“拼接后写入 Alpha”假设修改 SDK。

### 新版接缝遮罩绑定恢复与源码验证

原版 0x100231848..8bc 将 outward(mask01) 传入 mask texture 0 参数，
inward(mask00) 传入 mask texture 1；PanoRectPass 在
0x100243af8..b14 分别绑定到 fragment texture 2/3。旧分阶段探针
使用相反顺序。0x100243abc..ad4 还将 context+0x460 作为 fragment
buffer 1 上传。诊断恢复线性 PNG、交换 mask 绑定及该产品标志后，
两眼第 0 帧与完整 HP 入口捕获共 47185920 字节全部相同，见
build/native_host_mask_contract_comparison_1211.json。单独移除产品标志
仍全字节相同，表明该标志对本次 shader 输出无影响。

SDK 的 DjiPanoRectSrgbMask 增加 srgb_sampling（默认 true 保留既有
契约）；CPU 路径支持直接 UNORM 码值采样，Metal 路径选择格式 80，
并将线性与 sRGB 纹理缓存分开，避免同码值切换格式时跳过上传。
研究工具的 PSK_SOURCE_HOST_MASK_CONTRACT 对 SDK 显式使用交换后的
线性遮罩。两帧、双眼、94371840 字节与新版 PNG 原版 shader 输出
全部一致：build/source_host_mask_contract_1211.log 退出 0。
CMake 全构建及 panostitchkit_tests 通过（linear_mask_source_* 日志）。

此处恢复并验证接缝投影的源码能力；Main10 高层默认遮罩选择尚未
切换，完整 HP/柱面/全局链路仍需使用正确契约重新验证，不能沿用
旧组合参考来声称新整帧等价。CPU 新线性分支尚无逐位原版证明。

### Main10 source 后端接入新版默认遮罩

新增 loadDjiStudio101PanoRectMasks1211，要求显式资源根，从数据快照
读取默认 mask 红通道，再按新版绑定顺序和 UNORM 采样契约返回。
Main10 的 source 后端现在调用该加载器；显式旧版 mnn/studio 后端
保持原加载路径。没有增加应用目录搜索或私有二进制依赖。

分阶段源码探针已改用同一个公开加载器，真实两帧 94371840 字节仍与
原版完全一致（build/source_host_mask_loader_1211.log）。全构建及
主测试、Main10 测试通过（build/host_mask_loader_tests_1211.log）。
旧 rolling_fixed_8k_final_capture 是旧遮罩契约的组合参考，不能再
作为本次高层输出的通过基准；回放保留其差异统计并另存 SDK 新输出，
以便继续与完整原版核对。

新高层 SDK 在 sandbox-exec 禁止读取 /Applications/DJI Studio.app 下
完成两帧 8K HP+EIS 输出，逐帧 loaded-image 审计 private_libraries=0。
build/sdk_host_masks_8k_replay.log 因旧参考有 18201869 个 half word
不同而退出 1；不是等价通过。新输出位于 build/sdk_host_masks_8k_capture。
第 0 帧与完整原版 renderer 比较的 R/G/B/A 差异分别为
28250208/28163656/28389968/0（build/sdk_host_masks_full_renderer_comparison_1211.json）。
这证明当前链路能脱离 Studio 执行，但最终 1:1 仍失败；待核对补偿
配置、柱面中间尺寸和最终矩阵/渲染配置。

### 完整 renderer 的 HP 调用边界源码复验

tools/research_high_precision_host_boundary_replay.cpp 直接读取此前
完整 renderer HP 入口捕获的双眼 BGRA，调用源码 pipeline.stitch，
与原版该次返回纹理比较；未使用源码生成的输入或替代原版参考。
在禁止读取 Studio 应用的 sandbox 中，build/high_precision_host_boundary_replay_1211.log
退出 0：23592960 字节 BGRA 各通道差异均为 0，private_libraries=0。
覆盖实际第 0 帧 HP 图像阶段、不含外层 CPST 或最终柱面/旋转。

补偿关闭值来自研究探针遗漏参数，而不能推断为生产默认。
0x10000ac80..8c 将 panorama.stitcher.color_adjust 默认设为 1，
0x1001572b8..2d0 读取并传给 renderer；另有 sun-glare 分支清零，
不能混淆。研究探针已补 setStitcherColorAdjust:1，静态版本检查与
编译通过，后续使用独立捕获文件重新运行，保留旧补偿关闭的证据。

补齐默认补偿后 build/native_renderer_frame0_color_adjust_1211.log
退出 0，观察到真实 HP 调用 compensate=1。其 HP 返回图像仍与上述
源码边界结果 23592960 字节完全一致，因此补偿开关没有改变本次
HP seam 图像；它影响外层补偿数据和渲染。柱面纹理仍为
3840×2160 RGBA16Float。最终整帧与当前 SDK 的 R/G/B/A 差异为
27945821/27842851/28094050/0，见 build/color_adjust_sdk_comparison_1211.json。
整帧等价仍失败；接缝投影及 HP 图像已有直接边界证据，下一阶段需
核对 CPST 传递和柱面渲染的真实参数与尺寸。

### 完整 renderer 的 CPST 与源码直接对照

PSK_NATIVE_CAPTURE_CPST 在原版完成 render 后读取实际 DualStitcher
getCpstBuffers，保存 y/cr/cb 双眼、Alpha 双眼、mean_gray 双眼和两个
extent 参数。build/native_renderer_frame0_cpst_1211.log 退出 0；
捕获没有重新分析或改写原版输入。源码边界回放改为
stitchWithCompensationParameters，用同一已验证的原版 HP 入口输入，
并保存对应源码补偿数据。

源码在禁止读取 Studio 应用的 sandbox 中完成，
build/high_precision_host_cpst_replay_1211.log 退出 0，接缝图像
23592960 字节仍完全一致，private_libraries=0。
tools/research_host_cpst_compare_1211.py 对原始 32 位字进行比较：
8×7680 + 2×400 = 62240 个 float 以及两个 int extent 全部逐位一致，
build/native_host_cpst_comparison_1211.json 返回通过。

这排除了此第 0 帧重组前 CPST 数值差异；尚未证明 PanoPipeline 的
combineBuffers 重组、柱面采样参数、3840×2160 中间渲染与最终旋转。
完整整帧目标仍未达到。

### 独立柱面尺寸与最终旋转的完整原版边界验证

新工具 tools/research_cylinder_host_boundary_replay.cpp 使用真实 P010、
源码生成的第 0 帧 rolling mesh、原版捕获且已证明源码等价的 HP seam
与 CPST，直接渲染到原版实际的 3840×2160 中间尺寸。
此前 SDK 强制 seam_width==output_width，首次回放因此失败。
已修正 Metal 校验：输出尺寸独立，CPST factor_width 仍必须匹配 seam。
数据打包本来按 factor_width，未修改系数、shader 或精度规则。

build/cylinder_host_boundary_geometry_1211.log 退出 0：33177600 个
half word 与完整原版 stage2 全部一致。全构建、Metal GPU 与 Main10
测试通过（build/cylinder_target_geometry_tests_1211.log）。

进一步由源码 stabilizer 生成矩阵，再调用源码全局旋转输出 7680×3840。
build/cylinder_global_host_boundary_1211.log 在禁止读取 Studio 的
sandbox 中退出 0：柱面 33177600 half 及最终 117964800 half 均逐位
一致。seam 文件从上一轮 color_adjust 捕获复制到 cpst 捕获前缀下，
不是本轮重跑 HP；此输入在此前已完成原版/源码逐字节证明。

此证据把本样本第 0 帧差异定位到高层中间纹理几何。尚未把该尺寸
策略接入 Main10 各高层入口，也未验证连续原版完整帧；因此仍不能
声明 SDK 整体 1:1 已完成。后续需区分浮点研究路径和 16UI 输出分支。

### 高层 source 浮点链路的中间尺寸接入

Main10 configuration 新增 cylinder_width/cylinder_height。1.2.11 source
浮点链路使用原版 3840×2160 中间纹理，最终 output_width/output_height
及接缝投影几何保持独立。CPU、GPU 输出和 GPU→P010 编码入口均使用
该中间尺寸；旧版显式 Host 后端沿用既有策略。CPU 浮点 Cylinder 也
移除 seam 宽度必须等于输出宽度的限制，继续验证 CPST 与 seam 宽度。

全构建及主测试、Metal GPU、Main10 测试通过，记录于
build/main10_cylinder_geometry_tests_1211.log。此处 P010 入口仍是
RGBA16Float 中间纹理转换为 P010，不代表已验证原版 16UI 分支。

高层端到端第 0 帧已通过：build/sdk_full_host_geometry_replay_1211.log
退出 0，117964800 half word 差异为 0，private_libraries=0。
运行由 sandbox-exec 拒绝 Studio 应用目录读取，公开 SDK 自行执行
P010 输入转换后的投影、NN 高精度拼接、补偿和 EIS 渲染；参考指向
完整原版 native_renderer_frame0_cpst.rgba16f，不是组合 shader 参考。
PSK_REFERENCE_FRAME_COUNT=1 明确限定当前覆盖，未伪造第 1 帧参考。
新 SDK 输出保存在 build/sdk_full_host_geometry_1211/0-final.rgba16f。
这证明本样本首帧浮点链路的完整高层等价；连续帧、其他样本及输出
分支仍待验证，目标保持未完成。

### 连续两帧完整 renderer 对照

PSK_NATIVE_RENDER_FRAME_COUNT=2 在同一 renderer、DualStitcher 和
EisWrapper 实例中连续提交第 0/1 帧，分别更新元数据、帧索引并读取
对应 P010 帧；方向参考仍按原版使用 time=0。每帧保留 HP 前后、
CPST、柱面和最终输出，第一帧 SHA-256 与此前完整参考相同。
build/native_renderer_two_frames_1211.log 退出 0。两帧参考及哈希清单位于
build/full_host_two_frame_reference_1211。

SDK 同样在一个公开实例中连续执行两帧，sandbox 拒绝 Studio 目录
读取，逐帧审计 private_libraries=0。回放工具仍对旧组合参考统计
差异，因此 build/sdk_two_frames_geometry_1211.log 的退出 1 不是
本次新参考比较结果。保存的 SDK 输出经独立
tools/research_full_host_sequence_compare_1211.py 与完整原版两帧比较：
235929600 half word 全部逐位一致，两个帧的 RGBA 差异均为 0，
build/full_host_two_frame_comparison_1211.json 返回通过。
此证明覆盖该素材的两帧状态传递；更长序列、不同素材和输出分支
仍需继续核对，不能将两帧证明扩展成全范围完成。

### 连续 16 帧完整高层对照

FFmpeg 提取同一素材前 16 帧 P010 到 build/real_p010_16，两流各
707788800 字节，前两帧与此前输入逐字节一致。原版与 SDK 在各自
单一实例中连续运行 16 帧。研究工具支持显式帧数、P010 根目录，
以及只保存最终纹理；SDK capture-only 模式明确输出 parity=not_checked，
不把成功执行伪装成等价通过。

build/native_renderer_16_frames_1211.log 与
build/sdk_16_frames_geometry_1211.log 均退出 0。SDK 在拒绝 Studio
目录读取的 sandbox 中运行，各帧 private_libraries=0。独立比较器
完成全部 16 帧严格尺寸校验和逐 16 位字比较，
build/full_host_16_frame_comparison_1211.json 退出 0：1887436800 个
half word 全部相同，所有帧 RGBA 差异均为 0。此证据扩展了该素材
浮点高精度 NN+EIS 的时序覆盖，仍不覆盖其他素材、普通 AI 路径和
原版 16UI 输出分支。


## 普通 NN 完整高层连续 16 帧对照

本轮把相同的完整宿主验证扩展到普通 NN。研究工具通过显式
`PSK_ORDINARY_AI=1` 关闭 context +0x414 的高精度选择；原版实际报告
method=1、seam=7680×768、status=0x10。普通 NN 的成功/失败位为
0x10/0x20，高精度为 0x100/0x200，研究工具分别验证，不跳过初始化检查。
源码 SDK 同时设置 high_precision=false，其他输入、增稳和颜色补偿保持一致。

前两帧独立对照 235929600 个 half word 全部相同。随后双方各自在一个
实例中连续运行同一 OSV 前 16 帧，原版最终输出来自完整
FisheyeToCylinderEisPipeline；SDK 在拒绝读取 Studio 应用目录的 sandbox
运行，并逐帧检查 private_libraries=0。

- 原版日志：build/native_renderer_ordinary_16_frames_1211.log，退出 0。
- SDK 日志：build/sdk_ordinary_16_frames_1211.log，退出 0；capture-only
  本身仅证明执行成功，明确记录 parity=not_checked。
- 独立比较：build/full_host_ordinary_16_frame_comparison_1211.json，退出 0。
  16 帧共 1887436800 个 half word，RGBA 各通道差异全部为 0。

`research_pano_host_1211_metadata.mm` 与
`research_main10_real_reference_replay.cpp` 不设置 PSK_ORDINARY_AI 时仍默认
验证高精度。此扩展无需修改生产算法，验证了此前源码普通 NN 的完整接入。
仍只覆盖当前素材的前 16 帧、RGBA16Float 输出和当前增稳配置；不据此宣称
其他素材、长序列或原版 16UI 分支已经完成 1:1 验证。


## 真实 P010 输入的 GPU 与编码入口对照

新增 tools/research_main10_gpu_host_replay.cpp，读取相同的两路真实 P010，
按 CVPixelBuffer 的实际行跨度填入 encoder pool IOSurface，再经公开
MetalP010Session 转为 GPU 纹理。整个 SDK 进程在拒绝读取 Studio 目录的
sandbox 中运行，初始化前及每帧后检查已加载库。工具支持 hp/nn 和 gpu/p010
两种输出路线，逐帧尺寸预检，连续单实例处理，任何差异退出 1。

GPU 路线直接比较完整原版 renderer 的 RGBA16Float 输出，普通 NN 与高精度
均连续 16 帧、1887436800 个 half word 全部逐位相同：

- build/gpu_host_nn_16_1211.log，退出 0。
- build/gpu_host_hp_16_1211.log，退出 0。

P010 路线调用 processGpuFrameToEncoderP010；参考是完整原版 RGBA16Float
经源码 MetalP010Session 独立转换的结果。它验证融合旋转/编码入口保持
原版浮点链的结果，不把源码转换的参考冒充原版 16UI 输出。普通 NN
连续 16 帧、707788800 个 Y/UV 码字全部相同，记录在
build/p010_host_nn_16_1211.log，退出 0。

独立运行验证器 tools/verify_sdk_without_studio.py 增加 --mode hp|nn，
默认仍为 hp，并检查 7680×3840、yuv420p10le、HEVC Main10 及实际帧数。
当前构建的 CLI 已在拒绝 Studio 访问的环境中导出普通 NN 16 帧真实 OSV，
ffprobe 和完整 ffmpeg 解码通过。build/source_nn_current_geometry_16_1211.json
记录 8K50 Main10 16 帧；对应日志中 rolling_changed=15、global_changed=15，
原始/最终 RGBA CPU 传输和 P010 CPU 传输均为 0。此导出检查证明可运行及
输出有效，不证明 HEVC 压缩码流与 Studio 相同。


高精度 P010 路线亦已完成相同的连续 16 帧对照：
build/p010_host_hp_16_1211.log 退出 0，707788800 个 Y/UV 码字差异为 0。
四次 GPU/P010 运行均逐帧 private_libraries=0。复现时对新工具传入：

```text
build/main10_gpu_host_replay <OSV> <1.2.11资源根> <P010目录> <原版最终捕获前缀> 16 <hp|nn> <gpu|p010>
```

hp 的原版捕获前缀为 build/native_renderer_16_frames_1211.rgba16f；
nn 为 build/native_renderer_ordinary_16_frames_1211.rgba16f。两者共用
build/real_p010_16 输入。研究工具有意在测试端读回比较，不能把测试读回
数量作为正式 GPU 路线的传输计数；正式 CLI 的传输计数另行记录。


高精度当前 CLI 的实际导出也完成：
build/source_hp_current_geometry_16_1211.json 及同名 .log 记录
8K50 HEVC Main10、16 帧，验证器退出 0，独立 ffmpeg 完整解码通过。
日志 high_precision=1、ai_backend=source，rolling_changed=15、
global_changed=15；原始/最终 RGBA CPU 传输与 P010 CPU 传输均为 0。
初始化加导出总计约 232.742 秒，其中 stitch_ms=7708.987；模型初始化
耗时不能从逐帧 stitch 时间中隐藏。与普通 NN 一样，该检查实际拒绝
Studio 目录读取，且 CLI 在完成时审核已加载私有库。

本轮完成了真实输入的 GPU 浮点原版对照、融合 P010 路线一致性及两种模式
实际导出。原版 16UI 生产输出分支、其他素材/配置和更长序列的完整覆盖
仍未证明；整体 1:1 目标保持未完成。


## 视频与 DNG 生产配置的证据归属修正

本轮追踪 16UI 分支时发现此前将 0x100159418..440 泛称为视频生产标志的
表述不准确。nm 确认该地址属于
process_pano_dng_image_internal（入口 0x1001586ac）；OSV extractor 的
process_pano_image_internal_extractor 位于 0x100154d18..0x1001586ac。
视频函数在 0x1001563a8..3c0 分配并 bzero 0x740 字节后调用 PanoContext
构造器；otool -Iv 确认 0x10032c7b0 绑定 _bzero。视频 producer 不设置
+0x710，而 DNG producer 设置其为 1，并按 out_tex_format 设置 +0x6f9。

格式 0x71/113 经当前 Metal SDK 头文件确认是 RGBA16Uint（RGBA16Unorm
实际为 110）。DNG 分支还使用 +0x718/+0x720 的辅助 sRGB 图像尺寸：
0x100159104..120 从 DNG 上层对象取尺寸；initSrgbUpDownSeamTexture
在 0x100230adc..b20 据此分配辅助接缝。OSV-only 探针没有这些辅助输入，
将其强行切换为 16UI 会在该辅助纹理分配发生零尺寸断言。系统崩溃报告
pano_host_1211_metadata-2026-09-07-120322.ips 明确指出该调用栈；
PanoUtil 的柱面分配本身为正确 7680×3840。失败日志为
build/native_renderer_integer_nn_observed_1211.log，退出 134，不作为对照结果。

已撤除该不完整整数实验，PSK_NATIVE_INTEGER_OUTPUT 现在明确报错说明
缺少 DNG 辅助输入，避免伪造生产转换。视频探针默认 +0x710=0、+0x6f9=0；
PSK_NATIVE_DNG_MATRIX 仅用于显式复现历史混合标志实验，不代表完整 DNG。
版本固定静态审核新增 DNG 符号归属与 bzero 绑定检查，报告仍为
build/pano_pipeline_selection_1211.json。调试器未成功启动运行的诊断任务
已停止；其等待不作为算法证据。

修正配置后，普通 NN 完整原版视频 renderer 连续 16 帧退出 0，捕获
build/native_video_extractor_nn_16_1211.rgba16f[.frameN]。对比已有源码输出，
build/video_extractor_nn_16_comparison_1211.json 退出 0：1887436800 个
half word 全部相同。此前配置的像素对照保留为历史实验，新视频配置
对照优先用于当前证据。该变化尚未要求修改生产 SDK 算法。


高精度修正后的视频配置也完成 16 帧原版捕获：
build/native_video_extractor_hp_16_1211.log 退出 0，
build/video_extractor_hp_16_comparison_1211.json 退出 0，
1887436800 个 half word 全部相同。普通 NN 与高精度原版输出均与各自
此前 SDK 输出逐位一致，因此已有 CPU/GPU/P010 的传递对照仍成立。
这消除了本素材前 16 帧因 DNG 标志混入而产生的配置证据疑点；
不据此扩大到完整 DNG 路径或未验证素材/配置。


## 整段素材的顺序输入与摘要验证工具

ffprobe 确认当前 OSV 两路视频各有 6606 帧。为避免保留约 1.56 TB
单模式 8K 原版输出，本轮新增 research_sequence_digest.hpp、
research_stream_sequence_1211.py 和 research_sequence_digest_compare_1211.py。
原版及 SDK 探针顺序读取双输入；每帧记录两路完整 P010 输入与最终输出
SHA-256、字节数及索引。流输入模式在最后验证 EOF，短帧和额外帧均失败。
SDK 摘要模式仍每帧审核私有库；运行器保持 Studio 目录访问拒绝策略。

运行器为两眼分别启动 FFmpeg 解码进程，以命名管道施加背压，不落地
完整 P010 序列。消费进程与两个解码器均退出 0，且摘要索引完整有序后，
才写 completion.json（parity=not_checked）。比较器要求两侧完成记录、
相同模式/素材/帧数、完整输入输出行及规定尺寸，再逐摘要比较。
进程失败时运行器终止自己的其余进程并清理命名管道。

普通 NN 16 帧试运行的 native/sdk 三个进程各自均退出 0，48 条摘要
完全一致，记录 build/stream_nn_16_digest_comparison_1211.json。
另将原版顺序输入摘要与 build/real_p010_16 的两路原始字节，以及
build/native_video_extractor_nn_16_1211.rgba16f[.frameN] 完整捕获交叉核对，
全部相同。这验证摘要工具与此前完整像素对照使用同一数据。

已启动普通 NN 整段 6606 帧单实例运行，输出目录为
build/stream_native_nn_full_1211 和 build/stream_sdk_nn_full_1211。
此处仅记录启动，须等 completion.json 和严格摘要比较通过，才可
声称整段时序验证完成。高精度整段运行尚未开始。


## 输出视口与 NN 接缝几何解耦

原版视频在 3840×3840 双眼输入、4K（3840×1920）或 6K（6000×3000）
最终输出时，DualStitcher 仍初始化为 seam=7680×768。源码高层此前按
最终 output_width 计算接缝，导致 4K 两帧分别有 14769664 / 14725053 个
half word 不一致。native_video_nn_4k_1211.log 记录原版尺寸与执行。

修复 source 初始化：seam half_size 跟随输入眼宽，接缝首行基于接缝投影
全景高度；CPU/Metal/GPU 接缝提取使用 seam_width × (seam_width/2)，
柱面 stitch_width 比例也用该投影高度。最终视口和固定 3840×2160
中间柱面独立；旧版显式 Host 后端保留原有尺寸规则。源码头文件明确
seam_width 与 output_width 的关系，研究诊断不再把 CPST 列数等同于
最终输出宽。只改接缝尺寸而遗漏柱面比例会继续失败，最终代码两处一起修正。

普通 NN 完整原版对照（两帧，source 进程拒绝读取 Studio）：

- build/sdk_nn_4k_final_geometry_1211.log：58982400 个 half word 差异 0。
- build/sdk_nn_6k_final_geometry_1211.log：144000000 个 half word 差异 0。

完整构建成功，build/seam_viewport_geometry_tests_1211.log 中主测试、
Metal GPU、OQ101 Main10 三项均通过。8K 几何原本即等于输入双倍宽，
本次修改数值不变；原先 6606 帧进程继续运行，未因新尺寸验证而重启。
高精度 4K、4K P010 和当前代码 8K 回归验证另行完成后补录。


补充验证完成：高精度 4K 两帧 58982400 个 half word 与完整原版输出
全部相同，build/hp_4k_final_geometry_comparison_1211.json；原版与 SDK
运行日志均退出 0。普通 NN 4K 的融合 GPU→P010 两帧 22118400 个码字
与原版浮点输出经独立源码转换一致，build/sdk_nn_4k_p010_geometry_1211.log
退出 0。当前代码 8K 两帧回归 235929600 个 half word 与已有原版等价
参考一致，build/sdk_nn_8k_seam_geometry_regression_1211.log 退出 0。
因此此修复扩大了已验证尺寸，并保持已有 8K 行为。高精度 6K 的直接
完整参考尚未采集，不由普通 NN 6K 结果冒充该分支直接验证。


### 高精度 6K 直接对照补齐

原版和 SDK 使用当前独立接缝几何运行 6000×3000 输出，各两帧。
build/native_video_hp_6k_1211.log 与 build/sdk_hp_6k_final_geometry_1211.log
均退出 0，完整输出由 build/hp_6k_final_geometry_comparison_1211.json
逐 16 位比较，共 144000000 个 half word 差异为 0。SDK 拒绝 Studio
目录读取，每帧 private_libraries=0。此记录补齐此前待验证的高精度
6K 分支，不替代整段序列或其他素材覆盖。

摘要比较器已将 assert 改为显式异常验证，在 Python -O 下仍检查
完成记录、生产者类型、输入/输出索引、尺寸和摘要。既有 16 帧正例通过
build/stream_nn_16_digest_optimized_validation_1211.json；将 SDK 记录误作
native 的负例在优化模式正确拒绝，见
build/sequence_digest_negative_control_1211.log。


### 高精度整段运行启动

新增运行器 --executable 参数，可显式使用当前构建的原版/SDK 探针。
高精度整段 6606 帧运行已启动，目录 build/stream_native_hp_full_1211 与
build/stream_sdk_hp_full_1211，分别使用 pano_host_resolution_1211 与
main10_resolution_replay_1211；运行器清除诊断环境覆盖，最终输出为 8K。
SDK 使用当前已修复输出/接缝几何的库。普通 NN 的既有整段进程继续运行，
不因新运行而重启。四个目录内 run-provenance.json 记录实际探针二进制
SHA-256 与资源清单 SHA-256，明确未断言完成。

两模式只有各自两个 completion.json 全部生成，且严格摘要比较通过后，
才可判定该模式整段通过。这里仅记录启动状态，不将部分帧一致当作完成。

## 普通 NN 整段首次差异：帧 4027–4029

连续 6606 帧运行在普通 NN 的零基帧 4027、4028、4029 发现完整输出 SHA-256 不同，两路输入摘要全部相同；后续已比较输出恢复一致。原始运行保持不变，不能将其计为通过。证据：`build/nn_full_sequence_first_mismatch_1211.json`。

研究探针新增 `PSK_CAPTURE_FROM` / `PSK_CAPTURE_THROUGH`，runner 提供 `--capture-range FIRST LAST`。该选项只筛选落盘输出，不跳过任何前序帧处理；原版同时保留指定帧的接缝、柱面和 CPST。两个探针已独立编译，2 帧验证仅保存第 1 帧，保存内容与摘要吻合，原版/SDK 全部 6 条输入输出摘要一致：`build/capture_range_smoke_comparison_1211.json`。下一步处理完整前缀并捕获 4026–4030，先核对其是否复现原始运行摘要，再分析像素差异。

## 原版跨次重放也出现输出差异，先验证参考重复性

新的捕获探针重放到零基帧 772、775 时，输出 SHA 与首次原版完整运行不同，输入摘要一致。证据保存在 `build/native_nn_replay_first_mismatch_1211.json`。这尚不能证明私有算法本身不确定，因为两次探针可执行文件不同。

已校验首次探针 `build/pano_host_1211_metadata` 的 SHA 与原始运行记录严格一致（`73130011a598f4a84700dc7856017838864a353b44b9f76245ff551c5f424a29`），启动同一可执行文件的 1000 帧重复对照：`build/native_nn_same_executable_repeat_1000_1211`，执行会话 60882。当前只是运行中，尚无重复性结论；现有三帧 SDK 差异仍未解释或修复。

### 同一原版探针 1000 帧重复对照完成

`build/native_nn_same_executable_repeat_1000_1211` 的渲染器与两路解码器均退出 0；3000 条输入/输出记录顺序、数量完整，与首次原版完整运行的前缀逐条相等，包括零基帧 772、775。执行文件 SHA 再次验证一致。报告：`build/native_nn_same_executable_repeat_comparison_1211.json`。这只证明本次 1000 帧重复一致，不能推广为所有运行确定，也不能据此前捕获探针的两帧差异宣称原版算法自身不确定。4027–4029 的 SDK 差异仍待捕获分析。

## 普通 NN 6606 帧完整比较结束：严格比较未通过

原版和 SDK 两侧各自的渲染器与两路解码器均退出 0，各 19818 条输入/输出摘要完整有序。`research_sequence_digest_compare_1211.py` 检查完整结束记录及每条摘要后退出 1：只有零基帧 4027、4028、4029 的输出不同，其余输出及所有输入一致。报告：`build/full_nn_sequence_comparison_1211.json`。不接受该差异为容差通过，原因尚未确定。SDK 捕获协调会话 21196 已接续启动 4031 帧前缀重放（`build/nn_mismatch_capture_sdk_1211`），原版捕获重放仍在运行。

### 捕获重放的后续差异与同步检查

原版捕获重放在零基帧 3223–3250 又出现输出摘要差异，输入一致，之后恢复一致；连同此前 772、775，记录在 `build/native_nn_replay_mismatches_1211.json`。当前仍未复现并解释 SDK 4027–4029 的差异，不能以参考重复性疑点将失败改判通过。

对固定 bundle 的局部反汇编确认：接缝投影在 0x100243b74 提交、0x100243b7c 等待完成；NN 柱面在 0x1002473d4 提交、0x1002473dc 等待完成；全局旋转在 0x10024a988 提交、0x10024a990 等待完成。探针自身读回前另有队列 fence。因此目前没有证据支持仅增加最终等待即可解释或修复差异，也未修改算法。证据为 `build/native_nn_{rect,cylinder,rotate_global}_sync_audit_1211.txt`。

## 目标五帧捕获完成：原版重放的三帧与首次 SDK 完全相同

原版捕获重放 4031 帧完成，三个进程均退出 0，12093 条记录完整。五个目标文件均为 235929600 字节，文件 SHA 与该次 manifest 一致。4026、4030 与首次原版及 SDK 都相同；4027、4028、4029 与首次 SDK 完全相同，却与首次原版不同。证据：`build/native_nn_target_captures_provenance_1211.json`，文件为 `build/nn_mismatch_capture_native_1211/capture.rgba16f.frame4026` 至 `.frame4030`，并保留相应 stage/CPST 文件。不能将首次比较的三帧差异直接认定为 SDK 算法错误，也不能据此忽略参考采集的跨次变化。

为排除不同探针构建的影响，再次核验原始可执行文件 SHA 后，启动同一原始探针的 4031 帧前缀重放：`build/native_nn_same_executable_repeat_4031_1211`，会话 32405。SDK 捕获重放和两路高精度完整运行继续保留。此时尚无整个目标完成结论。
