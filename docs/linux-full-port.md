# Linux 完整算法移植

## 当前状态：完整导出已跑通，优先性能（2026-09-10）

按用户更新后的优先级，先运行完整流程、达到导出速度，再继续精度对齐。
Rock 5B 已通过 MPP + RGA + GLES + RKNN FP16 的完整普通 AI、补偿、rolling
mesh 与 D/E 增稳导出。完整 OQ102 样片输出为 3840×1920、50 fps、455 帧、
9.1 秒，FFmpeg 整片解码通过。串行版耗时 82.736 秒；三缓冲与 MNN
NC4HW4 布局优化后完整导出 64.845 秒。最新 MPP NV15 直接 EGL 导入、
RKNN、GPU 级联和统计优化后为 30.736 秒；GPU 常驻接缝与几何预取后
完整导出 27.644 秒；跨帧推理、DMA LRU、CPU 光流后处理和 GPU 三角表后
完整导出 20.663 秒；PanoRect 到 Cylinder 的 GPU 图像常驻后，
完整导出 18.718 秒；DMA allocation 复用及融合统计后
该阶段完整导出 **18.030 秒**。后续 AFBC、GPU 模型输入、投影与调度优化后，
455 帧、9.1 秒样片的仅视频完整导出平均 **9.401 秒**，仍未达到实时。
最新参数与逐轮测量见 [性能续做记录](rock5b-performance-handoff.md)。

DMA-BUF 链路避免原始鱼眼和最终全景的 CPU 像素拷贝，完整 PanoRect、warp
和接缝图像也留在 GPU；NN 小图、张量、统计及参数仍有 GPU/CPU/NPU 交换。
当前是 HEVC Main 8-bit，Linux 入口默认复制兼容的原始 AAC-LC 音轨，不代表 Main10 或 1:1
精度验收。已启用三阶段固定缓冲池；早期同参数版本的前 50 帧与串行版
逐帧相同，但新增原生 GPU 和 NN 运算不沿用该逐字节一致性结论。
入口、参数和最新测量见 [Rock 5B 部署记录](rock5b-deployment.md)。

### AAC 音轨直接保留

`HevcMp4Muxer::create(config, audio_streams)` 可注册至多 8 路 AAC-LC mono/stereo
音轨，`writeAudioPacket` 接受 `OsvDemuxer` 的原始包。只接受标准 2-byte
AudioSpecificConfig、1024-sample frames 和 SKIP_SAMPLES side data；不调用
FFmpeg 编解码器。原 `create(config)` 及配置对象布局不变，继续生成仅视频 MP4。

音频可以先于首个 HEVC 同步帧到达，此时缓存最多 4096 包 / 8 MiB；创建视频
header 后交错写入。时间戳精确换算为 `1/sample_rate`，不取整，保留负 DTS
和 AAC priming。所有音视频写入由调用方串行调用；Linux 入口仅在写 muxer
时加锁，不把 MPP 编码等待放入锁内。输出仍通过临时文件原子提交，失败清理
不会覆盖已有文件，也不生成第二份中间视频。

Linux CLI/TUI 默认启用；`--no-audio` 可恢复仅视频。`--frames N` 按视频终点
选择完整 AAC 包，末尾允许小于一包的超出，不进行有损重编码来裁切包内部。
板上 9.1 秒 OQ102 素材有 427 个 AAC 包，音频为 48 kHz、双声道、9.109333 秒。
全片、前 50 帧、前 1 帧、串行 DMA 和 MNN 导出均经过原包/时间戳/PCM 对比；
全片还完成视频解码。音频验证工具：

```sh
python3 tools/verify_audio_passthrough.py input.OSV output.mp4
```

该验证会比较压缩包、side data 和解码后的 signed 32-bit PCM；原始音频流式
哈希，不写 PCM 转储。视频包摘要可用于比较加音轨前后的视频编码内容，
不以整个 MP4 文件 hash 替代音视频分别验证。

早期 Linux DMA 版本将 warp→alpha 边界→补偿统计准备→补偿混合留在 GPU，
只读回两张统计小图、列边界和最终混合接缝；最新版本也移除了最终接缝读回。
`pano_test_gles_resident_overlap` 在 96/98/128 高度（含奇数裁剪起点）的连续帧中
验证边界、完整补偿结果、失败不推进历史和重置重放。原有 GPU 与 resampling
回归通过；GPU 混合相对同参数 CPU 实现最多相差一个 8-bit 码值。

同次优化包括直接请求 RKNN FP16 输出、时域滤波 UNORM 查表和受 FPCR 检查的
ARM half，以及最多一帧的 metadata-only 几何预取。预取与同步模式的实际 50 帧
导出经解码 framemd5 比较相同。`PSK_GEOMETRY_PREFETCH=0` 和
`PSK_GLES_RESIDENT_OVERLAP=0` 可分别关闭预取与常驻接缝做诊断对照。
这两项仅影响 Linux DMA 性能路线；参考接口继续保留。

最新 DMA 跨帧版本保留 current＋next 纹理输入 lease，NPU/时域估计与
当前帧 GPU 渲染重叠，`--no-ai-lookahead` 可关闭。错误/reset/析构等待
未消费任务，下一次输入必须匹配已宣布帧的索引、描述符和 shared ownership。
主 GLES 上下文不跨线程迁移；小尺寸 finish 默认使用已有 CPU 实现。
最终完整文件与 27.644 秒版本逐字节一致，已通过真实缓冲生命周期回归。

PanoRect→prepare→warp 和 seam→Cylinder 已使用同会话 GPU 图像句柄。
三组 Pano pair 和两个 seam 槽通过 lease 保留 current/next，池满不会覆盖活帧，
reset 使旧 generation 失效，句柄析构只释放 lease。准备只读回 NN 所需小图；
warp 前 alpha<0.5 在 GPU 按列扫描，warp 后仍用 0.99 边界判定。
Pano/warp 保留行方向信息，blend 直接生成 Cylinder 需要的 top-first seam。
补偿仍每帧计算并提交，不降低帧率或更新频率。455 帧的 Pano readback、
seam upload 和显式图像 readback 实测累计均为零，完整输出与前一版 SHA-256
相同。`PSK_GLES_RESIDENT_IMAGES=0` 可恢复前一版中间图路径。

DMA import 缓存持有 dup fd 及内核 allocation 身份，帧级 MPP lease 单独保留
到 GPU 完成，避免缓存阻止 decoder 重用缓冲。每角色 24 个缓存槽、最多 8 个
pending lease，公共 lookahead 的帧 owner 校验保持；`PSK_DMA_ALLOCATION_CACHE=0`
可恢复旧导入缓存。融合 edge collector 保留
逐列累积顺序，去掉中间 mask 和重复调度；实际 50 帧新旧文件相同。

GPU overlap 还提供分离的准备/混合接口，CPU 补偿分析时可以在调用线程
准备下一帧；独立 warp lease 保活图像，失败先 join，blend 成功才提交历史。
对应实验 `PSK_COMPENSATION_LOOKAHEAD=1` 默认关闭：本轮完整样片
19.576 秒，默认调度 17.963 秒，输出 hash 相同；推迟下一帧 NN 启动抵消了
补偿重叠收益。板端像素、回调失败/reset 和真实 MPP 生命周期测试通过。


以下是历史移植与精度研究记录，其中阶段性“未接入/阻塞”描述以本节更新为准。

目标为 DJI Studio 1.2.11 build 28782 ordinary AI / Main10 链，保留原版算法与浮点边界，
不加载 DJI 私有运行库。基础标定导出不构成完整链验收。

## 已迁移阶段（2026-09-09）

`src/pis_flow_ai_portable.cpp` 提供 Linux 公共 API：

- `resizeDjiAiFlow`：双通道光流缩放，保留越界分支、像素中心、FMA、分量尺度和行步长。
- `packDjiAiCoreMlInput`：960×96 RGBA8/BGRA8 输入转 CHW float，保留 alpha >127 门限、
  UNORM8 读取后的舍入和 255 倍缩放。名称兼容原 API；此阶段不使用 Core ML。

macOS 仍使用既有 Metal 实现；内部 portable 入口用于两平台相同测试。
测试复用现有 1.2.11 的 20 组缩放和 4 组打包原版哈希，未更新任何黄金值。
同时检查输入/padding 不变、无效尺寸、非有限输入、截断存储以及 Linux 公共 API 路由。
额外 64 组不同尺寸（包括单像素输出）、负位移尺度的本机 Metal 对照逐位通过；
这些系统 Metal 哈希也保存为独立基准，Rock 5B 上全部通过。板上基础 SDK 回归通过。
这些结果仅覆盖上述阶段，不代表完整模型推理或所有浮点输入已经验收。

## Metal 倒数兼容

普通 C++ `/` 不能直接替换 Metal fast arithmetic。M1 Max 的整数倒数 `1/41`
输出 `0x1.8f9c1ap-6`，而 CPU 正确舍入输出 `0x1.8f9c18p-6`。
只调整 FMA 而忽略此差异，会通过既有缩放尺寸，却在额外尺寸中失败。

`src/internal/metal_integer_reciprocals.inc` 保存 1..16384 尺寸的完整算术查表，
来自系统 Metal 2.2、Apple M1 Max。它不是素材相关输出缓存，也不是 DJI 二进制。
正式 Linux 代码仅通过整数索引读取 IEEE-754 位型，不需要 GPU 或外部库生成数据。
该表适用于本项目当前对照设备的运算行为；其他 Apple GPU 的一致性需要另行核验。

可复现工具仅使用系统 Metal：

```sh
c++ -std=c++17 -framework Foundation -framework Metal \
  tools/research_metal_integer_reciprocals.mm -o build/research_metal_integer_reciprocals
build/research_metal_integer_reciprocals build/reciprocals.inc
cmp src/internal/metal_integer_reciprocals.inc build/reciprocals.inc
```

当前文件 SHA-256：`2fb79445d651f0720a160a5ac062334bd2dcb014178785ebda04b5f2ba130547`。
本机重新生成后逐字节一致。不得在不同设备上不经对照直接覆盖兼容表。

## 验证入口

```sh
cmake --build build/linux --target panostitchkit_ai_portable_tests -j6
ctest --test-dir build/linux -R '^panostitchkit_ai_portable_tests$' --output-on-failure
# macOS 上额外运行系统 Metal 动态对照
build/sdk/panostitchkit_ai_portable_tests --metal-reference
# 可选第三参数输出额外尺寸的系统 Metal 基准，写入临时文件后比较
build/sdk/panostitchkit_ai_portable_tests --metal-reference build/geometry.inc
cmp tests/ai_portable_geometry_golden.hpp build/geometry.inc
```

## 尚未完成

- MPS 5×5 等权卷积：单累加器的普通乘加/FMA、横向/纵向遍历均不能逐位匹配；
  候选没有接入正式 API。需要还原系统 MPS 内部累加结构，不能以近似 box filter 替代。
- 位移阈值：Metal 非整数倒数和表达式收缩仍有差异；不能用整数尺寸兼容表直接替代。
- AI 图执行、图像缩放/高斯预处理、时域滤波、warp、补偿以及完整 GLES 数据链仍需迁移。
- EIS 存在已记录的跨平台 `sin` 位型差异，严格黄金测试尚未通过。
- MPP Main10 双路解码与调度已通过实机验证；MPP 编码及端到端速度目标尚未实现。

相关实机部署与基础成片见 [Rock 5B 部署记录](rock5b-deployment.md)。

SDK MPP 双路解码调度、紧凑 10-bit → P010 和实机 EOS 验证进度见 [MPP 接入记录](linux-mpp.md)。

## GLES P010 输入与 PanoRect 衔接

`GpuComputeSession::convertP010Bt709Limited` 使用整数 Y/UV 纹理与计算着色器，
共享既有 BT.709 limited 参数块、嵌套 FMA、合法码值范围与 half 舍入契约。
`renderPanoRectP010Bt709LimitedRows` 将转换后的两眼 RGBA16F 纹理直接交给 PanoRect，
只读回请求的重叠区域；不需要先回读完整 RGBA16F 再上传。
当前输入仍为 CPU P010，包含 MPP 紧凑格式展开和纹理上传，并非 DMA-BUF 零拷贝。

Rock 5B / Mali-G610 / Mesa 25.2.8 的 `panostitchkit_gpu_p010_tests --require-gles`
通过 8 组不同尺寸、行 padding、左右眼不同内容与掩码的验证：颜色转换 half bits 与 CPU
逐位一致，GPU 常驻 PanoRect 与 CPU 转换后上传到同一 GPU PanoRect 的输出逐字节一致。
这验证的是新输入路径；现有 GPU 回归测得 cylinder 与 CPU 最大差值 0.000488281，
PanoRect 最大差值 1 个码值，仍需解决原算法数值一致性，不能据此宣称完整 1:1。

实机集成入口：

```sh
cmake --build build/linux --target pano_osv_mpp_decode panostitchkit_gpu_p010_tests -j6
build/linux/panostitchkit_gpu_p010_tests --require-gles
build/linux/pano_osv_mpp_decode ~/test.OSV --gpu-p010-first-pair
```

该选项要求素材显式声明 BT.709 video range，并拒绝软件 OpenGL 渲染器。
检查真实首对 3840×3840 P010 帧的全部 RGBA16F half bits，再检查两眼直接进入 GPU PanoRect
与 CPU 转换输入的等价性。PanoRect 使用诊断网格和 960×96 行区域，**不是素材标定或完整成片**。
随后读取全片并验证 455 对帧和双路 EOS。其他色彩空间需要独立实现与验收。

本次集成日志：板上 `build/mpp-opengl-resident.log`，结果
`mpp_to_resident_panorect=exact diagnostic_mesh=1 rows=96`、
`pairs=455 pending=0 eos=both seconds=28.8383`。耗时包含首对帧的 CPU/GPU 比较，
其余帧只做 MPP 解码与 P010 展开，不代表全片 GPU 拼接性能。

## Ordinary NN 图移植研究入口

`tools/nn/ordinary_mil.py` 已能独立读取并执行当前锁定的 1.2.11 图与权重，
不加载 Core ML 或 DJI 私有库。当前 NumPy 候选在三个既有输入样例的六个输出哈希上
全部不匹配，因此未接入正式 SDK。复现入口、失败比较及后续对齐范围见
[NN 研究说明](../tools/nn/README.md)。已新增 MNN CPU 卷积研究后端，并在 Rock 5B 跑通所有 77 个卷积；
六个输出哈希与本机 MNN 一致，但仍不匹配原版。完整 MNN 图与正式 SDK 接入尚未完成。

同图重建的 Core ML 研究模型现已逐位匹配六个原版输出；增加三个早期特征输出后仍匹配。
已定位到卷积前归一化的 half 中点舍入差异，并在既有三组输入（覆盖 0..255 整数码值）
上对齐该特征。完整模型与原版仍不一致，不能以此替代最终验收。详见 NN 研究说明。

第一层卷积已隔离前置误差进行完整特征比较：按 `2^-16` 对乘积和偏置舍入的研究候选
将三组第一层输出的不一致数从 182,866 降到 8,921，但仍未逐位匹配，未接入生产路径。
该新实验的板上中间张量参考传输被自动审批拒绝，等待具体载荷授权；本机结果已保存。

后续本机实验已进一步对齐第一层：保留原归一化前缀的子图匹配完整模型后，
通过单点输入定位到乘数 half 存储指数之和的下溢判定。固定 `2^-16` 乘积/偏置舍入
加指数判定，现对三组完整激活前特征（2,211,840 个值）及 442,368 个单点贡献逐位一致。
这尚未推广到其余层或接入生产 SDK；对应板上参考载荷仍未获传输授权。

已将该第一层算法加入 SDK 内部 C++ 内核 `ordinaryFirstConvFixed16`，使用整数乘积量化、
整数累加及显式 half 中点舍入。完整三组激活前输出逐位一致；1,079,296 组乘积和
定点/half 边界检查通过。尚未替换完整模型 API，其他层不能直接沿用第一层参数。

前缀移植已扩展到第二、第三卷积的内部 C++ 入口。第二层的负值参考暴露了一个
非正规数指数边界：有效指数应为 -14，而不是存储字段零直接减去偏置得到 -15。
修正后前三层共 6,635,520 个激活前 half 值逐位匹配，第一层和百万乘积回归亦通过。
完整 NN 仍未接通；以上新增参考数据仍仅在本机使用。

完整图研究执行器现可通过 `tools/nn/fixed16_bridge.cpp` 调用通用 C++ 定点卷积，
已执行全部 77 个卷积（支持 1/3/5 核、dense/depthwise）。其他算子仍由 NumPy 执行。
三个样本最终仍有 196,939 / 276,480 个 half 值不匹配，最大绝对误差 0.02734375；
本机约 1.97–2.01 秒/输入对，不能作为板上性能或完整拼接速度。

新检查点确认早期 5×5 depthwise、第一次残差相加均匹配；两路第一处上采样的输入
在三个样本中也逐位匹配，而对应输出首次出现已观测到的差异。参考模型新增这些
输出后，六个最终哈希仍与原版一致。`probe_upsample_arithmetic.py` 使用原版输入
隔离四处插值，比较坐标、权重、分步运算和 half 舍入的 336 个候选；均未完全匹配。
这将下一步定位到插值算术，但不证明其他未检查分支均已对齐。实验和参考只在本机。

后续隔离系数、中间值和输出舍入，找到四处插值共 345,600 个值全部匹配的定点规则：
系数 half 偶数舍入，乘积按卷积的 `2^-16` 和有效指数下溢规则量化，水平/垂直
两步累加结果 half 中点远离零舍入。接入完整研究执行器后，前三组输入的六个原版
最终哈希全部匹配，276,480 个 half 值零差异。记录
`build/ordinary-cpp-fixed16-upsampling.json`；本机耗时 1.88–2.02 秒/输入对。
目前卷积为 C++，插值和其他算子仍为 Python/NumPy，尚未接入完整生产 SDK，
其他输入、Rock 5B 执行和 GPU 性能仍需验证。这不是全链路完成或实时导出验收。

上采样已进一步移为 SDK 内部 `ordinaryUpsampleFixed16` C++ 内核，显式生成偶数舍入
系数、整数乘积/累加和 half 中点远离零输出。研究桥接切换为
`--upsampling cpp-fixed16` 后，六个最终原版哈希仍全部匹配；图调度和其他逐元素
算子仍在 Python。新增 157,744 个跨语言随机值检查覆盖有符号 normal/subnormal、
单行/单列及最大宽度；通过不等于任意输入已与原版对齐。

剩余 cast/add/sub/mul/ReLU/channel-concat 也已加入内部 C++ 算子，使用显式
float32→half 中点远离零舍入。研究执行器新增 `--elementwise cpp`，与 C++ 卷积、
上采样同时启用后，六个原版最终哈希仍全部匹配，记录
`build/ordinary-all-cpp-operators.json`。模型解析、依赖调度、张量生命周期管理仍由
Python 负责，尚未形成独立 C++ 模型对象或替换 Linux Core ML stub。

现已新增独立内部 `OrdinaryModel`：直接校验原始加密 MIL/weight 的 SHA-256，解码
资源并执行编译进 SDK 的锁定图描述。权重 blob 从原文件读取，MIL 字面常量保留在
描述中；逐节点张量在最后一次使用后释放。运行时不需要 Python、Core ML、MNN
或 DJI 私有库。工具 `pano_verify_ordinary_cpp` 的前三组输入、六个原版最终哈希均匹配，
本机约 1.57–1.59 秒/输入对。图描述再生成一致性、篡改图资源拒绝、SHA-256 已知
向量和算子回归通过。该对象尚为内部入口，Linux 产品管线仍需明确接入，板上执行
和其他原版输入样例尚未验收，完整 GPU/MPP 导出仍未完成。

Linux 的公共 `DjiPisFlowAiCoreMlModel` 已由 portable 实现替换原 unsupported stub，
`DjiAiFlowEstimator` 原有调用可进入 C++ 推理。为保持参考语义，仅接受 `all`；其他
Core ML 计算策略明确返回 unsupported，失败重新初始化会清除旧模型。
五组既有样例（含 RGBA/BGRA portable packing）的十个原版哈希在本机和 Rock 5B
均一致。Rock 5B 单独推理前三组约 7.46–7.52 秒/输入对，未达到实时；此实现为正确性
基线，仍需优化。源码已部署至 `/home/flange/PanoStitchKit`，使用板上已有模型数据，
未上传此前被拒绝的中间参考张量。预处理、时序融合、warp/blend 仍有 Metal stub，
因此模型入口可用不代表完整普通 AI 拼接链已经可用。

已在 GLES 后端增加内部 `aiResample` 候选及 `pano_ai_resample_probe`，实际在 Mali-G610
执行线性 half 采样与固定 5×5 Gaussian，保留 RGBA/BGRA 物理通道及中心 alpha。
32 个已有原版输出哈希中 16 个匹配：960×96→480×48 和 1920×384→960×96 的
两种操作、两种格式、双眼均一致；37×49→960×96 与 61×7→113×15 的 16 个哈希
不一致。下一步需隔离坐标和硬件采样精度，不能将差异直接归因于某一种舍入。
该候选尚未接入正式 `resampleDjiAiImages`，不自动替代原版算法。板上日志
`/home/flange/PanoStitchKit/build/ai-resample-gles.log`，探针失败返回 1。

预处理逐像素诊断：`pano_ai_resample_probe --native --output <新目录>` 在本机生成
参考图，32 个原版哈希全部验证通过；板上 GLES 输出取回本机比较，参考图未发送。
`tools/compare_ai_resample.py` 先独立验证全部原版参考哈希，再统计候选误差。
当前 GLES 共 59,316 / 6,689,760 个通道值不同，最大绝对差为 1 个 8-bit 码值，
非整数比例线性图约 2.5% 值不同。日志 `build/ai-resample-pixel-comparison.json`。

`tools/probe_ai_linear_sampling.py` 从合成输入检查插值小数权重精度的九个假设，
只用于本机诊断。8-bit 权重候选最接近，但八张线性样例仍有 11,843 个通道值
不一致，没有全匹配策略，未用于 SDK。该结果提示检查采样定点细节，尚不能证明
原版硬件内部算术规则；与 GLES 实测也不是同一实现。

后续采样规则已对齐本组参考：对原始字节使用 8-bit 小数权重，插值结果量化到
字节的 1/16（中点向上），然后正确舍入为 UNORM float；线性路径另保留 half 转换。
UNORM8 输出的中点判定使用乘法余数，避免 float32 乘 255 抹掉中点两侧信息。
余数修正和 FMA 结果必须标记 GLSL `precise`，否则 Mali 编译器重排会改变结果。
最终 Mali-G610 上 32 个原版线性/Gaussian 输出哈希全部匹配，记录
`build/ai-resample-fixed4-precise.log`。完整 preparation cascade 和正式 API 尚未接入，
不能把单次采样通过扩大为完整预处理或任意尺寸验收。

完整 Linux 预处理 API 已接入 `pis_flow_ai_resample_gles.cpp`，替换原 unsupported stub。
每线程复用 GLES 上下文、程序和纹理；设备失败明确返回错误，无 CPU 近似回退。
`prepareDjiAiImages` 保留每级 UNORM8 读回/上传边界，当前仍有中间 CPU 搬运。
Rock 5B 上 `panostitchkit_ai_resample_tests` 已通过 32 个单次渲染、36 个完整级联
输出和 24 个 alpha mask 原版哈希，以及 384/385/768 高度级联边界、非法输入与
无私有库检查。以上证明已有样例的预处理链对齐，不是时序融合、warp 或完整导出完成。

运动检测与 fused EMA 已新增 `pis_flow_ai_temporal_portable.cpp`，作为非 Apple 的
`DjiAiFusedTemporalFilter` 实现。显式保留 UNORM→half、RGB 差值及求和的 half 舍入，
用 `std::fma` 保持 EMA 收缩顺序；首帧原样种入历史，只有成功完成才提交新状态。
本机与 Rock 5B 的 48 个原版单向/双向帧哈希均一致，reset 重放共 96 次检查通过，
非有限输入不会推进历史。此部分目前为 CPU C++，不是 GLES 性能优化完成。
`finishDjiAiFusedFlow` 的 5×5 平滑/边缘后处理仍返回 unsupported，因此完整后处理链
尚不能完成；后续继续移植该阶段与 warp。

5×5 后处理已新增本机诊断 `pano_ai_box_probe`。它先检查 12 个原版边缘处理哈希，
再比较平滑与边缘组合；原边缘实现全部匹配。通过现有系统 MPS 参考入口生成的
12 个最终输出也逐一验证原版哈希，保存在本机 `build/ai-box-native-reference`，未上传。
72 种顺序/分组/FMA/分离卷积与权重精度候选均未完全匹配；float32 权重候选最大
绝对误差约 10^-6，half 权重误差明显更大。不能用这些近似替代正式 API。
复现：`build/sdk/pano_ai_box_probe --reference build/ai-box-native-reference`；
退出 1 表示没有全匹配候选，逐值计数见 `build/ai-box-separable-comparison.log`。
后续需进一步隔离 MPS 累加顺序；`finishDjiAiFusedFlow` 继续明确返回 unsupported。

进一步的 `pano_ai_box_probe --search-order build/ai-box-native-reference` 从四个
已校验帧中选取 256 个内部像素（避开前后十列的边缘改写），检查 5! 行顺序 ×
5! 列顺序 × 四种累加方式，共 57,600 个候选。无候选匹配全部抽样值，最长连续
匹配前缀仅为五个值，日志 `build/ai-box-order-search.log`。这只排除了该明确的候选
集合，不能排除其他分组/归约树或证明 MPS 使用某种特定实现。下一步检查更细的
分组求和和中间精度；未将任何近似结果接入正式后处理。

### 2026-09-09：5×5 平滑及边缘后处理已接入 portable API

上述 unsupported 状态及候选失败记录已由本次结果取代。进一步的 8,467,200 个
加法树候选仍无完全匹配；随后通过 `pano_capture_ai_box` 捕获实际系统 MPS 执行，
捕获时原版最终哈希 `145cee44ec83e3e5` 验证通过。执行记录显示横向
`k5x1RGBA1X1Yf`、纵向 `k1x5RGBA1X12Yf` 两个内核。解压 capture store 的
串联 zlib 流得到两组五元素权重：float bits `0x3e4ccccd` 和 `0x3e4ccccc`。

按横向 0x1.99999ap-3、纵向 0x1.999998p-3、逐项 FMA、float32 中间结果、
clamp 边界实现后，probe policy 72 对全部 12 个原版最终输出逐位一致，
`mismatched_values=0 max_abs=0`；其他七个不对称权重候选仍失败。
日志：`build/ai-box-asymmetric-comparison.log`。捕获和参考数据仅保存在本机。

`src/pis_flow_ai_temporal_portable.cpp` 的 `finishDjiAiFusedFlow` 已实现上述
两遍 CPU 滤波并调用现有精确边缘处理，保留输入尺寸和有限值校验。
Mac 与 Rock 5B 均编译并运行 `panostitchkit_ai_temporal_portable_tests`：
`finish_checks=12`、`temporal_failures=0 checks=96`。新增检查还验证输入不被改写
及 NaN 被拒绝。板端只部署实现和测试源代码，使用板端已有原版哈希常量。

这证明已有 12 组后处理基准一致，不代表任意输入全面验收或 GLES 性能完成。
本段仍为 CPU 实现；GLES 后处理、warp/融合、完整编码及实时导出目标继续推进。

### 2026-09-09：5×5 两遍滤波已切换 GLES

新增内部 `GpuComputeBackendImpl::aiBoxFilter`，Mali GLES 实现使用两个 compute
 dispatch、RGBA32F 中间纹理、位模式权重和 `precise` FMA 累加，保持 clamp 边界。
输入上传及最终读回按相同方向处理；中间结果留在 GPU。
启用 GLES 的构建通过 `PANOSTITCHKIT_HAS_GLES_GPU` 将正式
`finishDjiAiFusedFlow` 接入此实现，按线程复用后端；GPU 错误向上传递并清理后端，
不静默退回 CPU。未启用 GLES 的构建保留已验证的 CPU 两遍实现。
边缘处理仍在最终读回之后由 CPU 完成，尚非完整 GPU 常驻后处理链。

Rock 5B 先直接验证 GLES box + 原有 edge 的 12 组原版哈希全部一致，再部署正式
接口并全库重编译。CTest 的 `panostitchkit_ai_temporal_portable_tests` 和新增
`panostitchkit_ai_box_gles_tests` 均通过（总计 0.41 秒；这是测试耗时，不是视频
导出基准）。每次测试包含原有 96 次时间滤波检查及 12 组正式后处理哈希检查，
后一个测试另有 12 组直接 GLES 后端组合检查。Mac CPU 回归同样通过。

### 2026-09-09：边缘处理也已在 GLES 执行

内部接口更名为 `aiFinishFlow`，现在串联横向滤波、纵向滤波、20 列边缘展开及
中心均值、reflect101 平滑并写回四个 compute dispatch。所有中间结果保留在 GPU，
正式 `finishDjiAiFusedFlow` 不再在 CPU 执行边缘处理；现有 FlowField API 仍需要
最初上传和最终读回，尚未与下一阶段建立 GPU 常驻接口。

边缘均值 /10 和平滑 /25 的直接 GLSL 除法未通过原版哈希，使用 FMA 余数补偿
修正倒数估计后，全部 12 组原版最终哈希一致。`precise` 保持逐项累加顺序。
17 像素宽基准验证左右边缘重叠时左侧写回优先的原有行为。
新增五组宽度 10/11/19/20/21、带行填充输入的独立 CPU 对照检查（包括高度 3），
并验证非有限输入被拒绝。它们验证边界索引和数值一致性，不替代原版哈希验收。
Rock 5B 两个 CTest 项均通过，总耗时 0.47 秒；完整实时拼接仍未完成。

### 2026-09-09：warp 阈值移植的原版对照已隔离

下一处缺口为 `calculateDjiAiWarpThresholds`。直接复用现有
`calculateDjiPisFlowAiThresholds` 只匹配 24 组原版哈希中的 14 组，不能直接替换。
新增 `pano_ai_threshold_native_probe`（Apple）和 `pano_ai_threshold_candidate_probe`，
共同使用现有 thresholdHashes，`--values` 可输出逐列 float hex 便于本机比较。
本机系统 Metal 参考入口 24/24 哈希通过，结果保存于
`build/ai-threshold-native-values.log`，未传输到板端。

候选代码仅位于 `tools/ai_threshold_candidate.cpp`，不链接进 SDK。
`PSK_THRESHOLD_POLICY=48 build/sdk/pano_ai_threshold_candidate_probe` 匹配 20/24 组；
剩余四组为高度 768、trial 2/3、RGBA/BGRA，每组 93 个列值不同。倒数乘法、
最终 FMA 和分母重排候选仍未完全匹配。参考与候选均保留全哈希检查，候选不匹配
时退出 1。正式 Linux 阈值接口继续 unsupported，未将近似实现部署。
后续应捕获实际阈值内核的算术执行，避免据近似公式宣称 1:1。

### 2026-09-09：剩余阈值误差定位到 Metal fast reciprocal

新增 `pano_capture_ai_threshold`，捕获 960×768、trial 2 的实际参考调用，最终哈希
`29efc3c49300b42b` 通过。捕获位于本机 `build/ai-threshold-native.gputrace`。
store0 内串联 zlib 流包含运行时源码；从捕获源码离线编译的 AIR 仍显示 fast fdiv，
并不能单独证明 GPU 最终倒数实现。工具链通过实际 Metal.xctoolchain 路径及
`-fmodules-cache-path=build/metal-module-cache` 可用，xcrun metal 启动器不可用。

新增 `pano_research_ai_threshold_steps`，以合成 top/bottom 执行同样阈值算术并输出
中间结果。工具在写出数据前强制核对 960 个最终 float 的原版哈希；全部一致，
证明该次插桩没有改变最终结果。本机记录 `build/ai-threshold-steps-verified.log`。
对照发现 131 个第一分母倒数、121 个第二分母倒数与 CPU 正确舍入倒数不同。
例如 x=7，第一分母 0.4895833134651184：Metal 快速倒数 2.042553424835205，
CPU 正确舍入 2.042553186416626。该差异解释仅更改 FMA/除法排列无法全部对齐。

下一步需实现并验证 Metal fast reciprocal 的算术兼容实现，再接入阈值和 warp。
这些捕获及中间数据均只保存在本机；正式 Linux 阈值接口继续 unsupported。

### 2026-09-09：Metal 快速倒数兼容模块及 Linux 阈值接口已验证

`pano_research_metal_reciprocal` 在本机测量 [1,2) 的全部 8,388,608 个 float32
尾数，并另测 514,048 个符号/指数样本（exponent 2..252，每组 1024 个尾数）。
与正确舍入倒数相比，差值为 -1 ULP：19,587 个，0 ULP：6,768,883 个，
+1 ULP：1,600,138 个；缩放样本无不一致。原始测量只保存在本机 build 下。

`tools/generate_metal_reciprocal.py` 使用整数除法及 ties-even 计算正确舍入基准，
把修正量压为每尾数 2 bit，再使用 zlib 压缩为 105,292 字节。生成的
`src/internal/metal_reciprocal_corrections.inc` 是纯数学测量常量，含输入 SHA256，
不含模型权重。`metalFastReciprocal` 用整数运算生成基准、应用修正并缩放指数，
首次使用解压 2 MiB，运行时不读取外部文件，不依赖 Metal 或 DJI 私有实现。
当前 helper 明确支持 normal 输入 exponent 2..252 及有符号零；其他域返回 NaN。
不宣称已穷举所有指数或复制硅实现的内部电路算法。

`pano_verify_metal_reciprocal` 对上述 8,902,656 个实际测量结果逐位比较全部通过。
用该模块及显式分母 FMA 接入 `src/pis_flow_ai_threshold_portable.cpp` 后，
`calculateDjiAiWarpThresholds` 在 Mac 和 Rock 5B 均通过全部 24 组原版阈值哈希，
并保留输入检查、行填充处理和不修改输入的约定。此前的 unsupported 状态已解除。
CTest 新增 `panostitchkit_ai_threshold_portable_tests`。板端仅部署源码和纯数学
常量，没有传输任何受限模型中间数据。该阶段仍是 CPU 扫描；warp 和后续链未完成。

### 2026-09-09：GLES warp 内部诊断路径已建立，尚未达到原版精度

新增内部 `GpuComputeBackendImpl::aiWarp`，包括双眼位移/阈值、透明边界、流纹理
采样、已验证的 UNORM8 定点采样及读回；只由 `pano_ai_warp_probe` 调用，正式
`warpDjiAiImages` 仍 unsupported。不得将当前诊断结果作为完整移植交付。
默认硬件流插值和 `--manual-flow` 显式 float32 插值两种方式均可复现。

本机 `pano_ai_warp_probe --native --output build/ai-warp-native-outputs` 先验证全部
48 个原版哈希再输出。板端计算结果下载到本机比较，未向板端传输原版图像。
`tools/compare_ai_warp.py` 在逐像素比较前重新核对全部原版哈希和文件尺寸。
默认方式匹配 12/48（全部零光流案例），41,464 个字节不同，最大差 220；
显式插值同为 12/48，但 115,572 个字节不同，最大差 221。因此不能认为简单
float32 插值替代硬件采样即可对齐。960×96 默认输出差异较小，多为 1 个色阶，
非整数缩放和大位移误差更大。下一步隔离实际 Metal 流采样与 raster UV 精度。
本机比较日志：`build/ai-warp-gles-comparison.log`、`build/ai-warp-float-comparison.log`。

### 2026-09-09：warp UV 与流采样已取得保持最终哈希的中间观测

新增 Apple 工具 `pano_research_ai_warp_samples`，对现有原版 warp fragment 增加
第三个 RGBA32F 附件记录 UV 和已缩放流。每帧先核对双眼最终原版图像哈希，
再写出 trace；12 次渲染的 24 个图像哈希全部通过。本机结果位于
`build/ai-warp-native-samples`，未传输到板端。

UV 并非普通 float32 的 (pixel+0.5)/size：观察到三个尺寸的六个轴中，五个轴
可由“记录的首像素斜率 × 像素中心，结果向零舍入”解释；960 宽的横轴仍不符。
斜率本身的生成尚未完整确定，不能将五个轴的拟合当成通用 raster 算法。
UV 各方向只随对应轴变化，当前 trace 未发现另一坐标或三角形分区造成的变化。

新增 `pano_probe_ai_warp_flow_sampling`，用记录中的实际 UV 隔离光流插值，
检查三尺寸 × 三非零 trial，共 574,008 个 float 分量。32 个候选中，8-bit
fraction（nearest-up）权重、double 表达精确四项求和、一次 nearest-ties-away
舍入的 mode 25 最接近：566,442 个逐位一致，最大误差 3.8147e-6；仍有 7,566
个不同。未量化 fraction 的最大误差约 0.638；分离两次 float 舍入也未完全匹配。
该证据支持 q8 权重及一次舍入方向，但仍不构成完整采样实现。
日志 `build/ai-warp-flow-sampling.log`。正式 warp 继续 unsupported，诊断探针保留。

### 2026-09-09：warp 采样残差集中于极小值参与的数值相消

`pano_research_ai_warp_samples` 现在还用第四个附件记录缩放前采样值。
新一轮 12 次渲染的 24 个最终图像哈希仍全部一致；记录位于本机
`build/ai-warp-native-raw-samples`。缩放前值通过 CPU float32 乘以相同系数后，
与记录中的缩放后值全部逐位一致，排除了这批案例的缩放乘法差异。

mode 25 的 7,566 个未匹配值中，7,565 个来自 960×96，1 个来自 37×49；
7,562 个涉及非零且绝对值小于 1e-7 的输入，另有负零变正零。示例中 8/-8
相消后，原版得到 5.002220859751105e-9，而精确求和候选得到约 5e-9。
`pano_probe_ai_warp_flow_sampling <trace-dir> <csv> <mode>` 可记录未缩放残差。

128 个候选中，mode 82（共用最大输入指数，41 位精度，输入向远离零方向对齐，
求和后 nearest-ties-away）匹配 573,987/574,008，余 21 个，其中 4 个是负零。
mode 115（精确四项求和后按最大输入指数的 42 位精度向远离零方向量化，再
nearest-ties-away 并规范零符号）匹配 573,992/574,008，仍余 16 个。
这两个候选只解释了多数既有案例，不证明实际硬件的通用算术，不接入正式 SDK。
下一步需要用独立的相消/指数差探针区分输入对齐和累加器保留低位的行为。
本机日志：`build/ai-warp-flow-alignment-away.log`、`build/ai-warp-flow-accumulator.log`；
残差 CSV 也仅存本机，未上传。

### 2026-09-09：独立指数差探针支持“加权乘积对齐后求和”

新增本机 `pano_research_metal_sampler_cancellation`：使用独立 RGBA32F 纹理，
扫描大数指数 -8/0/8、小数指数差 0..70、五种尾数、四种符号排列，共 4,260 组。
像素坐标和归一化坐标两个采样器分别输出，另外三个恒定通道检查是否采样到
正确区域。全部控制通过，两个采样器无差异。另加入两个先前残差的数值组合，
在独立纹理中复现同样输出；总计 4,262 组，数据仅保存在本机。
观察到这些相消布局中指数差 40 时小量仍有影响，差 41 时影响消失。

`tools/analyze_sampler_cancellation.py` 对三个候选独立比较：输入向外对齐的
41 位模型匹配 2,125/4,262；求和后向外量化 42 位模型匹配 3,122/4,262；
各加权乘积按最大输入指数的 42 位定点精度向零截断、求和后 nearest-ties-away
并规范零符号的模型匹配 4,262/4,262，最大误差为零。

该模型在原视频采样记录中是 mode 147：573,994/574,008，尚余 14 个分量。
原先 37×49 的残差和零符号差异已被解释，剩余均在 960×96 的混合数值案例。
这提供独立证据支持乘积阶段的对齐，但仍不能据此宣称通用硬件算法或正式
warp 已完成。后续应覆盖非对称大数、更多插值权重，定位剩余 14 个差异。
本机数据 `build/metal-sampler-cancellation-crosscheck.csv`；诊断日志
`build/ai-warp-flow-products.log`、`build/ai-warp-product-residuals.csv`。均未上传。

### 2026-09-09：14 个残差可在独立纹理中复现，普通中间舍入未解决

`pano_research_metal_sampler_cancellation` 新增可选本机残差 CSV 参数。
对 14 个输入组合各扫描 5×5 个插值权重，与既有 4,262 组一起共 4,612 组。
全部恒定控制通道通过；像素坐标和归一化坐标采样无差异。原来 14 个残差在
独立纹理中全部复现，其余新增权重结果符合当前乘积对齐模型。

`tools/analyze_sampler_cancellation.py build/metal-sampler-residual-grid.csv`：
输入向外对齐 41 位模型匹配 2,461/4,612，求和后向外量化 42 位模型匹配
3,458/4,612，逐个乘积向零截断 42 位模型匹配 4,598/4,612。
因此上一轮 4,262/4,262 只能证明那个样本集合，不能泛化成完整过滤器实现。

原视频探针新增 mode 160..191，检查定点累加后先转换为 25..40 位规范浮点、
再转 float32 的最近偶数/远离零中点舍入。无候选完全匹配；最高
573,995/574,008，不能作为通过验收。下一步用这 14 个混合数值案例做临界小量
扫描，测量实际舍入边界，避免仅按总体匹配数量挑选实现。
本机日志 `build/ai-warp-flow-conversion.log`；独立数据
`build/metal-sampler-residual-grid.csv`。正式 warp 未启用，未传输中间记录。

### 2026-09-09：14 组残差具有相同的实测小量跳变区间

独立探针保留 14 组输入及其原权重，对极小非零输入增加 0..2e-8 的 257 点扫描、
2^-45..2^-16 的指数扫描，以及 1e-8 附近的 257 点细扫描。最终总计 12,228 个
样本；恒定通道全部通过，像素/归一化坐标两种采样无差异。

14 组不同输出大小及正负号案例，细扫描均在相同步骤 39 首次变化：
最后不变输入为 1.0011596884851315e-8，第一个变化输入为
1.0011901530049272e-8。这是实测上下界，不是精确临界点。各案例小量的权重均为
0.1875，区间覆盖加权值 129×2^-36，为定位固定精度对齐提供约束；不能据此直接
添加 epsilon、条件修补或认定通用指数选择规则。

新增 `tools/summarize_sampler_boundaries.py` 自动报告跳变上下界，数据
`build/metal-sampler-boundary-fine.csv`、汇总
`build/metal-sampler-boundary-summary.log` 均仅存本机。下一步应检查共享指数的
选择范围及舍入逻辑，用其他通道/邻近 texel 不变量测试区分可能原因。
完整 warp 仍未通过原版精度验收，正式接口未启用。

### 2026-09-09：邻近像素与其他通道隔离实验通过

独立采样探针新增 `isolated`、`neighbors`、`channels` 模式，保持全部
12,228 组四 texel 输入及插值权重不变。分别将每组放在 4×4 单元的中心
（周围红通道为零）、将周围红通道改为 2^40、将其他颜色通道改为
2^40/2^41/2^40。三组恒定通道检查均通过，像素坐标与归一化坐标结果一致。

`tools/compare_sampler_isolation.py` 检查输入与顺序一致后按 float32 位模式
比较（包括有符号零）：三组均与原始密集纹理的 12,228 个输出完全一致。
本机数据为 `build/metal-sampler-{isolated,neighbors,channels}.csv`，基准为
`build/metal-sampler-boundary-fine.csv`。全部数据仅留本机。

这排除了本次纹理布局及量级范围内相邻 texel、其他 RGBA 通道影响结果的
假设，不能证明所有硬件过滤行为。下一步继续检查四个参与采样的乘积内部
对齐、截断及累加规则；14 个原视频残差和 raster UV 差异仍未解决。

### 2026-09-09：乘积指数候选消除视频残差，但独立相消测试否定其通用性

CPU 采样探针新增 mode 192..255：以四个加权乘积的最大绝对值，或正负
乘积各自小计的最大绝对值，确定共享指数，再扫描 23..54 位逐项向零截断。
39 位候选（mode 208/240）均匹配原视频全部 574,008 个缩放后 float32 分量。
mode 208 的未缩放原始采样残差 CSV 也为空（仅表头），原来的 14 个残差消失。
两种候选同时匹配全部 12,228 个细边界合成样本。

为避免按现有样本过拟合，独立 Metal 探针新增 `--wide`：固定 xorshift
种子生成 32,768 个案例，覆盖不同符号、尾数、指数、q8 权重及正负相消组合，
与原有 4,262 个基础样本合计 37,030 个。恒定通道检查和像素/归一化坐标
控制均通过。最大乘积指数候选仅匹配 36,015/37,030，正负小计候选匹配
36,014/37,030。因此不能把视频采样全通过解释为通用算法已经复刻。

最大乘积候选在 8,192 个无相消构造的随机案例全部通过；三个相消构造分组
各有 515、497、3 个差异，下一步应定位内部相消累加精度。候选仍仅用于诊断，
正式 warp 保持未启用，raster UV 另有未解决差异。新增源代码可复现实验：
`pano_research_metal_sampler_cancellation NEW.csv --wide`，再运行
`tools/analyze_sampler_cancellation.py NEW.csv`。本机记录为
`build/ai-warp-flow-product-exponents.log`、
`build/ai-warp-max-product-residuals.csv` 和 `build/metal-sampler-wide.csv`，未上传。

### 2026-09-09：乘法归一化前的指数规则通过扩大验证

新的 mode 256 使用操作数指数，避免把尾数相乘进位计入对齐指数。对于每个
非零输入 v 和 q8 双线性权重 w（两个轴的权重先精确相乘），令 `frexp`
返回的指数为 ev、ew，取 `E = max(ev + ew - 1)`。各乘积按
`trunc(v*w*2^(39-E))` 对齐，整数求和后乘 `2^(E-39)`，最终转 float32
使用最近值、中点远离零，零规范为正零。零乘积不参与最大指数选择。
这与先计算乘积再取指数不同：后者可能多计入一个尾数进位，造成相消残差。

验证结果：原视频 574,008 个缩放后 float32 分量全部相同，原始未缩放
残差 CSV 为空；12,228 个边界样本、37,030 个独立宽范围样本全部逐位相同。
新增 `--wide-large` 使用另一随机种子、输入指数 -90..70，并保留相消构造
（部分构造额外乘 2^20），共 266,406 个样本也全部逐位相同。GPU 恒定通道
及像素/归一化坐标控制全部通过。数据为本机
`build/metal-sampler-wide-large.csv`、`build/ai-warp-flow-operand-exponents.log`、
`build/ai-warp-operand-exponent-residuals.csv`，未上传。

另外 `tools/probe_sampler_separable.py` 检查两轴顺序、输入/乘积指数及
24..44 位两级截断，3,528 个候选均未完全匹配旧的 37,030 样本，最好仍有
1,086 个差异。这为优先实现上述四项共同对齐提供了独立比较依据。

当前规则仍是 CPU 诊断模型；下一步用 GLES 可用的整数操作实现并验证。
尚未覆盖非正规数/溢出输入，不能将本轮通过扩展到所有 float32 值。
raster UV 及完整 warp 输出验收仍待完成，正式 warp 接口尚未启用。

### 2026-09-09：整数采样参考实现通过独立记录与原视频验证

新增内部头文件 `src/internal/metal_float_sampler.hpp`，直接解码 float32
符号、指数和尾数，以 q8 两轴整数权重构造 q16 乘积，通过 uint64 乘法、
移位截断及 int64 累加实现上述规则。最终直接构造 float32 位模式并执行
最近值/中点远离零舍入，不依赖宿主浮点乘法和类型转换的舍入。
输入的非有限数、非正规数、非法 q8 权重以及超出已验证正常输出范围的
非零结果返回失败；零输出规范为正零。当前仅由诊断工具调用。

`pano_verify_metal_float_sampler` 检查 CSV 结构、q8 权重和坐标控制后，比较
每个输出的位模式。12,228 + 37,030 + 266,406 = 315,664 个记录均无差异、
无拒绝（集合含重复基础控制样本，不是独立样本数量之和）。同一工具的
UndefinedBehaviorSanitizer 构建也通过这三组数据，无移位或整数运算诊断。
视频探针 mode 257 调用该整数实现，574,008 个缩放后分量全部匹配，未缩放
采样残差 CSV 为空。记录为 `build/ai-warp-flow-integer.log` 和
`build/ai-warp-integer-residuals.csv`，均只存本机。

此实现提供下一步 GLES 双 uint32 算术的对照，不代表 GLES 已执行该算法。
正式 warp、UV 插值及完整拼接链的验收状态不变。

### 2026-09-09：GLES 双 uint32 采样在 Mali 上通过并接入 warp 诊断

新增 `src/internal/metal_float_sampler_glsl.inc`，用低/高 uint32 对实现乘法、
带进位加法、借位减法和有边界保护的移位。分别累加正负项后相减，最后直接
构造 float32 位模式，不要求 GLES 64 位整数扩展。
`tools/verify_gles_float_sampler.cpp` 在板上自行生成纯数学输入，与已通过
原版测量记录的 C++ 整数参考逐位比较。Rock 5B Mali-G610/Panfrost 上
262,144 个样本全部匹配。只上传源代码，未上传任何测量 CSV、图像或模型张量。
Linux 具备 EGL/GLES 开发头文件与库时，CMake 提供
`pano_verify_gles_float_sampler` 目标；运行需要可用的 GLES 3.1 上下文。

`GpuComputeBackendImpl::aiWarp` 的 `manual_flow` 诊断路径现使用该 GLSL
实现替代旧的普通浮点双线性插值。正式公共 warp 仍未启用；默认硬件采样
诊断路径保持原状。板上 `pano_ai_warp_probe --manual-flow` 输出已下载到本机，
在检查全部原版参考哈希后逐字节比较：22/48 张完整相同，15,426 个差异字节，
最大差异 220；此前硬件采样为 12/48、41,464 个差异字节。
因此仍不能认定完整 warp 已对齐；后续继续定位 raster UV 和坐标计算。
本机结果为 `build/ai-warp-integer-outputs`、`build/ai-warp-integer-comparison.log`。

重新构建受影响库后，板上阈值、时序、GLES box、重采样四项回归全部通过，
随后重新执行整数 GPU 对照仍为 262,144/262,144。没有改用近似实现作为
完整算法验收，也没有改变完整拼接和 MPP 编码链的未完成状态。

### 2026-09-09：独立 UV 探针排除透视除法并扩展尺寸覆盖

新增 `pano_research_metal_raster_uv`，对原版相同全屏四边形分别输出默认
透视 UV、`center_no_perspective` UV、恒定 1 插值和片元位置。13 组尺寸
包括原有三组、宽高交换、128 方形、255×257、480×48、960 附近尺寸以及
1920×192。恒定值和位置控制全部通过；所有尺寸两种插值逐位相同。
原有三组尺寸的独立 UV 也与经过原版图像哈希检查的采样记录逐位相同。
因此这批 UV 差异不来自透视除法，增加 varying 没有改变对照 UV。

将宽高交换时，原 960 轴的差异转移到另一轴；255、257、480、959、961、
1920 等轴长也不符合单一系数乘像素中心再向零舍入。可见不是 960 特例。
`tools/analyze_metal_raster_uv.py` 用每个观测值允许的系数区间求交验证这一点。
进一步用实测首像素得到的系数比较 32 像素块原点先截断再累加的假设，
960 轴差异从直接乘法的 287/960 降到 64/960，但仍不是完整规则。
系数仍来自测量，不能用于生产或按尺寸硬编码；下一步继续定位光栅插值
分块/累加与系数生成。数据 `build/metal-raster-uv` 和分析日志
`build/metal-raster-uv-analysis.log` 均只留本机。正式 warp 状态不变。

### 2026-09-09：将 UV 残差定位到 32 像素块原点

新增 `tools/analyze_raster_blocks.py`，先验证每个 UV 分量与另一坐标轴无关，
再用每个观测 float32 允许的向零舍入区间，求出每块可行的 float32 原点。
块内步进系数取实测首像素 UV 的两倍。13 组尺寸的全部 26 个轴、8,316 个
轴坐标都可以写成 `RTZ32(origin[block] + (localPixel+0.5)*coefficient)`，
没有不可行的原点区间，重建逐位差异为零。原点和系数均来自观测，属于
分解实验而非可部署算法，不会生成或部署按尺寸查表。

960 轴此前剩余的 64 个差异，恰好是第 21、23 两个完整块，各块原点比
`RTZ32(blockStart*coefficient)` 高 1 ULP；1920 轴亦有同样两块并增加
35、39、42、46 块。961 轴的若干块则低 1 ULP。该规律说明不能用统一加
epsilon 修复；下一步重点是块原点的生成精度及其与局部系数的关系。
对块原点的 26/27 位中间最近舍入候选可将 960 轴剩余差异降到 32 个，
仍未完全匹配，因此未接入生产。记录 `build/metal-raster-block-analysis.log`
仅存本机，完整 warp 验收保持未完成。

### 2026-09-09：固定宽度改变高度，证实 UV 系数依赖二维三角形设置

独立 Metal UV 探针新增 `--aspect`，固定宽度 15、37、255、960、961，
分别测试高度 1、15、37、95、96、97、255、960，共 40 次渲染。恒定值、
片元位置控制及透视/非透视一致性全部通过。每幅图的横向 UV 仍与所在行
无关，但相同宽度在不同高度下会发生变化：960×1 与 960×96 的首像素
推得系数分别为 0.001041666604578495、0.0010416667209938169，整条横轴
有 403 个逐位差异。255×1 与 255×15 的局部系数相同，仍有 32 个坐标
不同，说明块原点也会独立受影响。

新脚本 `tools/compare_raster_aspects.py` 自动核对这一关系。这排除了仅
依赖轴长的 `1/width` 或按宽度的统一原点公式，下一步应验证三角形面积
相关的倒数和设置阶段运算。40 组数据的 80 个轴继续全部满足实测 32 像素
块原点加局部步进的分解，没有重建差异；仍不将实测原点作为可部署查表。
数据 `build/metal-raster-aspect`、分析与比较日志
`build/metal-raster-aspect-{analysis,blocks,comparison}.log` 仅存本机。
完整 warp 与整条 Linux 拼接目标尚未验收。

### 2026-09-09：联合系数/原点约束排除单次面积倒数乘法模型

新增 `tools/probe_raster_area_intervals.py`，把实测两个局部系数及全部块原点
都转换为乘法输入允许的区间，检查是否存在同一个面积倒数 r，使系数由
`round(otherSide*r)`、原点由 `round(blockStart*otherSide*r)` 生成。
区间端点使用精确有理数运算，避免浮点除法制造虚假的空交集；中点边界单独
报告，不作为舍入已验证的证据。这里的 r 不限定为真实倒数或 float32，
因此空交集排除的是整个直接乘法模型，而不仅某个倒数实现。

共检查已有 13+40=53 份记录（包含重复尺寸）。系数/原点各选 RTZ 或 RNE
的四个组合，没有一个覆盖全部记录。即使两者均为 RNE，也只有 37 份得到
非空交集，其余 16 份严格为空；其中仅 17 份的交集中存在 float32 候选。
非空只表示未被这些必要条件排除，不证明候选算法或倒数正确。下一步需要
检查设置阶段的中间精度和运算顺序，而不是直接替换单轴或面积倒数函数。
记录 `build/raster-area-intervals.log` 仅存本机，正式 warp 未改变。

### 2026-09-09：等面积对照与中间舍入约束扩展

Metal UV 探针新增 `--equal-area`，测量面积分别为 92,160、1,695、1,813、
65,535 的 22 组宽高因子组合，包括 960×96/480×192/320×288，以及
113×15/339×5/565×3/1695×1 等。恒定值、位置、透视/非透视控制均通过；
全部 36,650 个轴坐标仍满足实测 32 像素块原点分解，没有重建差异。
这批数据可在面积保持不变时约束边长乘法和设置运算，不能单凭等面积就
假定局部系数或原点必然是同一个倒数的一次乘法结果。

面积区间探针新增 `--intermediate`：在 RTZ/RNE 之外，检查先按 25..32 位
有效精度执行最近舍入，再向零转 float32 的模型。使用精确有理数反推每个
观测值允许的乘法输入范围，系数与原点各选 10 种规则，共 100 种组合。
加入新数据后共有 75 份记录（含重复尺寸），没有组合全部通过必要区间条件。
最高为双方先最近舍入到 25 位再向零转 float32：55 份区间非空，20 份严格
为空；非空的 55 份中仅 18 份包含 float32 倒数候选。仍不能把非空条件
当作算法通过验证，下一步继续检查倒数内部精度及乘法/累加顺序。

新记录 `build/metal-raster-equal-area`、
`build/metal-raster-equal-area-{analysis,blocks}.log`、
`build/raster-area-intermediate.log` 仅存本机。未修改正式 warp 行为，完整
Linux 拼接、完整增稳与 MPP 编码导出目标仍未完成。

### 2026-09-09：拓扑与属性变换隔离设置阶段误差

独立 Metal 光栅探针增加 `--reverse`、`--cyclic`、
`--alternate-diagonal`。前两种操作在默认 13 个尺寸的 3,462,560 个
float 分量上与原拓扑逐位相同；另一条对角线拆分产生 289,530 个分量差异
（透视和非透视 UV 重复计数），全部发生在横向 UV。恒定值与片元位置
控制全部一致。`tools/compare_raster_topologies.py` 用整数像素中心边界
测试确认，差异全部位于替换后的右上三角形内部，没有越界差异。
这支持继续调查三角形设置，但并未证明某种顶点锚点或重心坐标公式。

随后增加 `--flip-u`（顶点属性 1-u）与 `--offset-u`（顶点属性 u+1），
几何保持不变。`tools/compare_raster_attributes.py` 检查全部 865,640 个
横向样本：反向属性与先插值再计算 1-u 的 RNE/RTZ 候选分别有
651,684/529,135 个差异；平移属性与先插值再加 1 的 RNE/RTZ 候选分别有
343,226/196,383 个差异。反向属性与原始结果水平镜像也有 500,529 个差异。
两组测量的横向属性均不依赖所在行，未修改的纵向属性、恒定值、片元位置
及透视/非透视一致性检查全部通过。因此插值不能简单视为与这些属性变换
可交换的单一最终舍入，需要还原属性参与的设置及中间运算。

新增数据和日志在 `build/metal-raster-{reverse,cyclic,alternate,flip-u,offset-u}`
及对应分析日志，仅存本机。正式 warp 未启用不准确候选，完整 Linux
拼接与增稳目标仍未完成。

### 2026-09-09：属性缩放约束与联合系数区间

独立光栅探针增加 `--half-u`、`--double-u`、`--negative-u`、
`--triple-u`，保持原三角形几何，仅缩放顶点横向属性。每种模式检查
865,640 个横向样本，位置/恒定值、未修改纵向属性、透视/非透视控制均
通过。0.5、2、-1 倍的结果与原输出相应缩放完全逐位一致，3 倍则与
输出后乘法的 RNE/RTZ 候选分别存在 341,439/393,853 个差异。
三倍模式的全部 8,316 个轴坐标仍满足实测 32 像素块原点加局部系数的
分解，无不可行原点。这里依然是诊断分解，未把测量值写成运行时查表。

`tools/probe_raster_area_intervals.py` 增加 `--scaled-u`、`--u-scale`
和 `--coefficients-only`，允许同一几何的原始横纵系数与缩放横向系数
共同约束面积倒数。在原始与三倍属性的 13 组几何上，仅检查系数时，
RNE 规则全部存在非空有理区间，其中 6 组区间含 float32 候选；RTZ
规则 12 组非空，1 组仅边界相交。区间边界未作为准确舍入已验证的证据。
这与加入块原点后直接乘法模型失败的结果相容，后续需要分别约束设置
系数及块原点的运算精度，不能把系数可行性当成整个光栅模型成立。

数据 `build/metal-raster-{half,double,negative,triple}-u` 和对应分析日志、
`build/raster-scaled-coefficients.log` 仅存本机。正式 warp 和完整移植的
验收状态没有改变。

### 2026-09-09：重心基函数对照排除 float32 输出后组合

独立 Metal 探针新增 `--barycentric`，逐三角形输出三个顶点的单位属性
基函数，以及恒定三角形编号。前两个基函数保持默认透视插值，第三个使用
原来的非透视通道；所有顶点 w=1，既有测试已验证这两种插值输出一致。
顶点输入的原有 32 字节步长不变，将末尾填充字段用作独立辅助属性。
修改后的默认模式回归：3,462,560 个 float 分量与先前基准逐位一致，
位置和恒定值控制也完全一致。

`tools/compare_raster_barycentric.py` 核对 13 组尺寸、865,640 个像素，
用整数边界测试验证每个非边界像素所属三角形，直接读取三角形编号处理
共享边。原始第一三角形横向 UV、第二三角形纵向 UV 都只依赖第一个
顶点，该单基函数与原始 UV 的逐位差异为零。需要两个顶点贡献的另一个
坐标，用已输出的 float32 基函数相加再 RNE/RTZ 分别有 311,119/411,336
个差异；用 1 减剩余基函数再 RNE/RTZ 分别有 484,608/361,767 个差异。
三个输出基函数的精确和再舍入到 float32，也有 501,610 个像素不等于 1。

这排除了先分别舍入重心基函数到 float32、再组合生成 UV 的候选，不能
据此否定硬件设置阶段中更高精度的线性组合。下一步仍应直接还原属性平面
系数和块原点，避免以已舍入基函数代替内部量。测量和日志
`build/metal-raster-barycentric*`、`build/metal-raster-aux-regression*`
仅存本机。正式 warp 未改变，完整移植仍未验收。

### 2026-09-09：普通 NN 固定点乘加的 GLES 算术移植

新增 `src/internal/nn_fixed16_glsl.inc`，以两个 uint32 保存有符号 64 位
补码累加值，实现普通 NN 的 finite binary16 乘积、指数门限、16 位小数
量化，以及最近舍入且中点远离零的 half 输出。没有依赖 GLES 的原生
64 位整数扩展，也没有用浮点累加近似固定点。输入必须是有限 half，
总和必须落在 int64 范围；这些仍是调用端需要保证的约束。

新目标 `pano_verify_gles_nn_fixed16` 在 Rock 5B 的 Mali-G610/Panfrost
上编译并通过：262,144 组、每组 16 项的固定点乘加，包括指数门限、
subnormal、正负抵消与有限 half 全指数范围；另有 137,217 个直接舍入
用例，覆盖小整数、各有效指数的 half 中点及左右邻值、两种符号和溢出
边界。对照 CPU 的既有固定点参考，累加低/高字和输出 half 共
1,198,083 个整数逐位比较，差异为零。

仅上传数学内核、在板上生成随机输入的测试源码和 CMake 配置；没有传输
模型中间张量或原版捕获数据。这一步验证的是算术组件，尚未接入完整
GLES 卷积和 154 算子图，也未测得 NN 加速收益。完整 warp、补偿与增稳
的验收缺口仍存在。

### 2026-09-09：GLES 固定点卷积首次板端逐位通过

新增 `src/internal/nn_conv_fixed16_glsl.inc`，使用既有 GLES 固定点算术，
实现 batch-one NCHW 普通卷积和深度卷积。输入、权重、偏置、输出均为
两个 half 位模式装入一个 uint 的 SSBO；每个线程独占一个输出 uint，
计算相邻两个输出，避免奇数 half 边界的写冲突。末尾不足两个值时高半字
清零。动态几何包括卷积核、步长、补零和分组，调用端须预先验证合法性。

`pano_verify_gles_nn_conv` 在 Rock 5B 上通过 18 组纯随机卷积，涵盖
1/3/5 核、1/2 步长、普通/深度卷积、无补零与对称补零、单像素输入、
奇数输出尾部，以及模型规模的四个尺寸。所有 1,292,632 个输出 uint
（含奇数尾部填充值）与 `ordinaryConvFixed16` CPU 结果逐位一致。

最后一次运行的粗略单次耗时（CPU / GLES dispatch，ms）：

| 输入与卷积 | CPU | GLES dispatch |
| --- | ---: | ---: |
| 960×96×6 →32，3×3 stride 2 | 96.62 | 31.91 |
| 480×48×32 →32，1×1 | 90.21 | 21.75 |
| 480×48×32 →32，3×3 | 538.93 | 158.11 |
| 240×24×64，5×5 depthwise | 22.93 | 8.29 |

GLES 计时只包含 dispatch、同步和等待，不含上传、分配及读回；CPU 计时
包含现有 CPU 接口的校验和分配。尚非公平端到端性能基准，也不能推算
完整普通 NN 的加速倍率。下一步需要管理常驻权重和中间 SSBO，并接入
完整算子图。当前正式普通 NN 仍使用 CPU，完整 GLES warp、补偿及增稳
缺口未关闭。源码部署未包含任何模型中间张量或原版捕获数据。日志已取回
`build/nn-gles-conv-validation.log`。

### 2026-09-09：卷积—ReLU—卷积中间 SSBO 常驻验证

新增逐元素 shader `src/internal/nn_elementwise_glsl.inc`，采用与 CPU
相同的 float32 到 half 最近舍入、中点远离零规则。输入布局支持 packed
half 和 float32，输出为 packed half。本轮仅验证其中的 ReLU 路径；
cast、add、subtract、multiply、concatenate 分支虽然已写出，尚未获得
板端逐位验收，不能据此宣称逐元素算子全部完成。

新测试 `pano_verify_gles_nn_chain` 将首次卷积输出 SSBO 直接交给 ReLU，
再将 ReLU 输出 SSBO 交给第二次 1×1 卷积。权重与偏置在调度前上传，
算子间使用 shader-storage barrier，不做 CPU 读回或重新上传中间结果；
最终一次读回对照 CPU 两次卷积和 ReLU 的结果。Rock 5B 上 18 组几何
全部通过，共 1,292,632 个输出 uint 逐位一致，含奇数尾部填充值。

四个较大输入的三算子总 dispatch+等待约 53.23、43.29、179.40、
28.70 ms；排除了分配、上传、读回，不构成端到端基准。日志中的 CPU
时间明确只计首次卷积，不能与三算子 GPU 时间直接计算加速比。常驻链路
目前是测试程序，尚未接入正式 OrdinaryModel 调度，也尚未实现完整图
的张量生命周期和常驻权重管理。仍需补齐其他逐元素路径及上采样后再做
完整图对照。源码部署无私有捕获数据，日志
`build/nn-gles-chain-validation.log` 已取回本机。

### 2026-09-09：GLES 逐元素六种操作逐位验证

新增 `pano_verify_gles_nn_elementwise`，对既有逐元素 shader 的 cast、
add、subtract、multiply、ReLU、concatenate 全部分支进行板端测试。
cast/ReLU 穷举全部 63,488 个有限 half 位模式，分别用 packed half 和
float32 输入；另检查正负 half 相邻有限值中点及相邻 float32 值共
190,458 个 cast 样本，包含 subnormal 与 signed zero。最大有限值到
无穷大的溢出中点未纳入这一 cast 集合，接口溢出处理仍须调用端验证。

加减乘测试 1、17、4,097 长度，左右 packed half/float32 四种布局，
等长和右侧标量广播；拼接使用 13 个右侧元素，覆盖奇数左侧边界和输出
尾部填充。算术输入由有限 half 随机生成，因此不声称已验证任意 float32
二元运算域。Rock 5B 上 89 组测试全部通过，共 279,929 个 packed 输出
uint 与 CPU `ordinaryElementwiseHalf` 逐位一致。

此前逐元素 shader 未验收的分支已有上述覆盖证据，但完整 OrdinaryModel
的 GPU 调度尚未接入，上采样和正式张量生命周期管理仍未完成。纯数学
测试源码已部署，日志取回 `build/nn-gles-elementwise-validation.log`。

### 2026-09-09：GLES 两阶段上采样逐位通过

新增 `nn_upsample_fixed16_glsl.inc`，按横向、纵向两个 dispatch 执行
align-corners 2× 插值，每个阶段都使用固定点乘加并舍入到 half。
横向输出 SSBO 常驻 GPU，作为纵向输入；仅在最终输出读回 CPU。
坐标及 near/far half 权重由共享的 `ordinaryInterpolationAxis` 数学
函数生成，复用现有 CPU 实现，避免 GLES 浮点坐标计算引入额外差异。
新增内部函数对 [1,8192] 之外的尺寸返回空数组，CPU 插值行为保持原样。

`pano_verify_gles_nn_upsample` 在 Rock 5B 上通过 10 组尺寸，包含单像素、
单轴长度为 1、奇数宽高、互换宽高、120×12×96、240×24×2、480×48×2，
共 406,394 个 packed 输出 uint 与 CPU 参考逐位一致。数据为板端生成
的有符号有限 half，覆盖 subnormal 和多个指数；未上传模型张量或捕获
数据。日志已取回 `build/nn-gles-upsample-validation.log`。

普通 NN 的各算子类别现在都有独立 GLES 板端对照证据，但完整 154 算子
图、权重常驻管理和最终双路输出哈希尚未验证，正式 OrdinaryModel 仍为
CPU。完整 warp、补偿、增稳和端到端性能目标也仍未完成。

### 2026-09-09：完整 154 算子 GLES 图首次合成输入对齐

将 CPU 的图结构声明抽到共享内部头 `ordinary_graph.hpp`，仍引用同一份
锁定的 `ordinary_graph.inc`。内部模型提供只读常量访问，GPU 测试复用
已有模型指纹校验与解密流程，没有第二套权重解析。CPU 路径未切换；本机
固定点及普通 portable 两项回归均通过。

`pano_verify_gles_nn_graph` 已执行完整 154 算子图。权重和几何轴参数在
预测前上传一次、跨两次预测复用；中间张量按静态引用次数在最后一次使用
后删除；算子间仅 SSBO barrier，上采样两阶段也不读回，最后才读回两路
输出。Rock 5B 使用已在板上的模型，输入在板端生成：第一组全 0/全 255，
第二组固定种子的 [0,255] 随机 1/256 步长像素。两组共 92,160 个输出
uint 与 CPU 全图逐位一致，没有差异。

| 输入 | CPU 全图 ms | GLES 输入上传至输出读回 ms |
| --- | ---: | ---: |
| 常量对 | 7218.10 | 2015.95 |
| 随机对 | 7802.21 | 2044.04 |

GPU 区间包含输入上传、中间分配、全部 dispatch、最终等待和读回比较，
不含一次性的 shader 编译、模型加载及权重上传；仍是单次粗测，不是稳定
性能基准。结果证明当前合成输入的全图衔接正确，不能替代原版五组参考
输入/输出的 GPU 对照，也远未满足视频实时导出要求。

当前实现仍是研究验证程序。正式 SDK 的 GLES NN 后端、失败清理、上下文
与张量资源封装、异常中间值处理尚需接入和验证，不能将本节视为正式
OrdinaryModel 已默认使用 GPU。完整 warp、补偿及增稳仍未验收。仅部署
源码，未传输捕获张量；日志已取回 `build/nn-gles-graph-validation.log`。

### 2026-09-09：完整图静态缓冲复用验证

新增内部 `ordinary_buffer_plan.hpp`，根据锁定图的最后使用次数分配
可复用 SSBO 槽位。输出分配发生在释放本节点输入之前，因此不会把同一
次 dispatch 的输出与输入重叠；两路最终输出保持存活到读回。输入为
float32、其余张量为 packed half 的字节数分别计算。两阶段上采样使用
独立固定临时区。

新测试从每个张量的产生和最后读取位置独立构建生命周期区间，逐对检查
共享槽位的区间不重叠，并检查容量、常量隔离和上采样临时区。Mac 与
Rock 5B 均通过：9 个槽位，46,080 字节上采样临时区，合计 16,081,920
字节（约 15.34 MiB，不含模型权重和几何轴），1,759 对复用张量无冲突。

完整图研究程序改为预测前一次分配、跨预测复用这些缓冲区，预测期间仅
上传输入，不再为每个节点创建/删除缓冲区。两组合成输入的 92,160 个
输出 uint 仍与 CPU 逐位一致。GPU 输入至读回约 2017.46/2025.73 ms，
与之前约 2 秒同一量级，没有证据证明这一改动带来显著速度提升。日志
`build/nn-gles-arena-validation.log` 已取回。

本轮完善了可用于正式后端的资源规划，但尚未完成 SDK 后端封装、异常
处理及原版参考输入的 GPU 验收。正式拼接默认路径未切换，完整目标继续。

### 2026-09-09：GPU 图中间非有限 half 检测

检查正式 SDK 集成约束时确认：现有 GLES 后端通过 dlopen 加载 EGL/GLES，
验证程序的直接链接方式不能照搬到 SDK。另外 CPU 各算子会拒绝非有限
half 输出，原 GPU 图只对照最终结果，缺少对应错误检查。

新增 `nn_validate_half_glsl.inc`，每个节点输出及上采样横向中间输出后
在 GPU 检查 half 指数，原子记录最早异常节点 ID，最终只读回一个错误
字；不增加中间张量 CPU 读回。遇到错误时验证程序拒绝输出并报告节点。
当前仍会执行已排入队列的后续算子，并非逐节点 CPU 同步停止。

Rock 5B 的 5 项故障注入/恢复检查通过，包括 NaN、正负无穷、奇数长度
无效高半字被忽略，以及 subnormal/负零不误报。启用每节点检查后，两组
合成输入的 92,160 个最终输出 uint 仍与 CPU 逐位一致，GPU 输入至读回
约 2045.16/2063.23 ms。日志 `build/nn-gles-validated-graph.log` 已取回。
这一错误检查组件将用于正式后端；SDK 动态加载和资源封装仍待完成，
尚未切换正式 NN 路径，完整移植尚未验收。

### 2026-09-09：NN GLES 会话运行时加载与上下文恢复

新增内部 `ordinary_gles_session.hpp`，通过 dlopen/dlsym 加载 NN 所需
EGL/GLES 入口，创建独立无头 ES 3.1 上下文，并在析构时恢复调用方原有
EGL 上下文、读写 surface 和 API。禁止同一会话重复初始化，当前约定是
同一线程创建、使用和销毁。调用方已有当前上下文的 display 不由嵌套
会话 terminate；其他并发上下文/display 共享场景尚需正式后端统一管理。

完整图验证程序已切换为该会话，不再硬链接 EGL/GLES 库。Rock 5B 的
`ldd` 显示只有标准 C/C++/数学运行库，没有 libEGL/libGLESv2；运行时仍
正确选择 Mali-G610，无需设置 EGL_PLATFORM。正常嵌套退出和抛出异常
两种路径都恢复原上下文，重复初始化拒绝检查通过；5 项中间 half 检查
与两组完整图对照也通过，92,160 个输出 uint 差异为零，GPU 约
2042.44/2058.75 ms。

日志已取回 `build/nn-gles-session-validation.log`。这是 SDK 集成所需
的会话封装，尚未把整图执行器移入正式 OrdinaryModel，也未完成多线程、
多个 SDK 后端共存及模型级错误恢复验收。现有正式 CPU 路径未改变。

### 2026-09-09：完整执行器封装为内部 GLES 模型类

新增 `ordinary_gles_graph.hpp` 的 `OrdinaryGlesGraph`，把完整调度移入
可复用内部类，提供 create/predict，封装 shader、常驻权重、缓冲规划、
上采样轴、中间值检查和最终输出读回。资源 ID 由对象记录，部分初始化
失败或正常析构时释放程序和缓冲，再由会话释放上下文。预测错误使用
Result 返回；非法输入不污染对象，执行期异常将对象标记为失败并要求
重建，不作 CPU fallback。

当前契约是同一线程创建、使用和销毁，predict 检查创建线程；这不是
可跨线程的公开 SDK 后端。会话新增显式激活，避免调用前当前上下文被
改变时错误访问其他上下文中的资源。多个独立后端并发共享 display 的
生命周期仍未完成统一管理。

新 `pano_verify_gles_nn_model` 在 Rock 5B 通过：两组合成输入共 184,320
个输出 half 位模式与 CPU 全图一致，预测耗时约 2048.30/2065.00 ms。
缺失模型、错误输入长度、NaN、越界像素及错误线程调用均被拒绝，随后
有效预测仍正确；销毁模型后调用方 EGL 上下文恢复。日志
`build/nn-gles-model-validation.log` 已取回。

此类已具备独立完整推理功能，但公开 OrdinaryModel/DjiPisFlowAiCoreMlModel
的后端选择尚未接入，原版五组参考样例的 GLES 哈希也尚未验收；正式默认
路径仍为 CPU。完整拼接、warp、补偿、增稳和实时性能目标仍未完成。

### 2026-09-09：GLES 普通 NN 十个原版参考哈希通过

新增 `pano_verify_gles_nn_golden`，直接调用封装后的 OrdinaryGlesGraph，
复用现有五组数学输入与锁定的 DJI Studio 1.2.11 build28782、
MLComputeUnitsAll 原版输出哈希。前三组为固定整数公式 NCHW 输入，
后两组为 RGBA/BGRA 程序化图像经既有 portable packing 生成；输入均
在板端生成，未上传捕获图像或中间张量。

Rock 5B 十个双路输出哈希全部匹配：

| 组 | out0 | out1 |
| --- | --- | --- |
| 0 | dbd2612ed8d0a9d6 | 11f35b796d03fceb |
| 1 | b8344fe75b8325ef | 48cb0443a468a844 |
| 2 | 2d08817db9f7c57f | 5e2b0ac0db561f8c |
| RGBA | 907fcd8af44da76b | 3fb8c7bb8660fc5d |
| BGRA | 6dd9d6416d6bbb20 | 03c236dbe1a9fe0d |

前三组含预测及哈希检查耗时分别 2.04914、2.04897、2.05755 秒。此结果
关闭了普通 NN 的现有五组原版参考样例 GLES 输出对齐缺口；不扩展为任意
输入、其他模型/计算策略或整条拼接已实现 1:1 的证明。公开 SDK 路由仍
未接入，完整 warp、补偿、增稳与实时导出仍未完成。验收日志已取回
`build/nn-gles-golden-validation.log`。

### 2026-09-09：公开 SDK 显式 GLES 普通 NN 入口

`DjiPisFlowAiCoreMlModel` 新增 `initializeOpenGlEs(directory)`，Linux
GLES-enabled 构建使用已验证的 OrdinaryGlesGraph；原 initialize 的 CPU
默认行为保持不变。GLES 入口对应锁定的 all-policy 算术，不自动回退。
无 GLES 的构建返回 unsupported，空目录返回 invalid_argument；初始化
前先 reset，失败后不保留旧模型。predict、ready、reset 复用公开接口，
执行失败的 GLES 图不再报告 ready。

当前使用约束已写入公开头：创建、预测、reset、销毁在同一线程，调用方
原 EGL 上下文须保持到模型释放，不支持并发销毁其他 EGL 后端。这一约束
仍需后续 display 生命周期统一管理来消除，不能因此声称完整拼接链已
可以任意组合运行。

板端 `pano_verify_gles_nn_golden` 已改为仅从公开模型接口初始化/预测，
五组原版样例、十个输出哈希全部通过，前三组约 2.04960/2.04714/2.04977
秒。reset、空输入、空目录与 readiness 检查通过。本机 portable 回归
（含 GLES 不可用路径）通过，Apple 原实现的新 unsupported 入口也编译
成功。日志 `build/nn-gles-public-validation.log` 已取回。

调用形式：

```cpp
panostitchkit::DjiPisFlowAiCoreMlModel model;
auto status = model.initializeOpenGlEs(model_directory);
if (!status) { /* report status */ }
// first/second are NCHW [1,3,96,960] float pixels in [0,255].
auto output = model.predict(first, second);
```

普通 NN 的公开 GLES 入口已可用，但拼接 estimator/pipeline 尚未传递该
后端选择，完整 warp、补偿、增稳与实时导出目标仍未完成。

### 2026-09-09：SDK 渲染与 NN 共享 EGL display 生命周期

新增 `egl_display_lease.hpp`，用独立于 API 表类型的共享计数和互斥锁
管理 SDK 的 display 引用。现有 GlesComputeBackend 与 NN 会话都通过
同一 retain/release 路径；最后一个 SDK 使用者离开才 terminate SDK
初始化的 display。NN 对外部当前 display 的借用不负责 terminate。
NN 析构尝试恢复的旧上下文若已不存在，会先解除自身当前绑定再销毁。

新 `pano_verify_gles_nn_coexist` 在板端覆盖“渲染先创建”和“NN 先创建”：
每种顺序先做 P010 转换及 NN 原版哈希对照，再销毁渲染后端验证 NN 仍
正确，重建渲染后端并销毁 NN，验证 P010 转换仍逐位正确。两组均通过，
所有 reset 完成后的共享引用表为空。日志已取回
`build/nn-gles-coexist-validation.log`。

公开接口约束更新为支持 SDK 两类上下文在同一线程按任一串行顺序销毁；
仍未声称支持并发使用/销毁或任意第三方 EGL 生命周期。此修复关闭了
串行拼接/NN 后端共存的 display 终止问题，流水线后端选择传递与完整
warp、补偿、增稳及实时导出仍待完成。

### 2026-09-09：estimator/overlap 的 NN 后端选择与组合对照

新增 `DjiAiInferenceBackend`，为 DjiAiFlowEstimator 和
DjiAiOverlapStitcher 提供带显式后端参数的 initialize 重载。旧签名仍
转发到 platform_default，保留默认行为；opengl_es 调用公开 GLES 模型
入口，只接受 all-policy 算术，错误枚举和不支持策略会拒绝。Overlap
重载将选择继续传给 estimator，不因此放开尚未移植的 warp/补偿。

板端 `pano_verify_gles_nn_estimator` 在 480×48 光流、960×96 输入网格
验证 prepare→NN→decode→seam→temporal→finish 的组合路径。两个连续帧
中，GLES NN 路径与 CPU NN 路径的光流 float 位、代价图 float 位、接缝
坐标及渲染接缝全部一致；时间帧计数一致，非法输入不推进状态，reset
后重放首帧仍逐位一致。原始输入由已有 BGRA 数学公式生成。日志
`build/nn-gles-estimator-validation.log` 已取回，本机旧签名调用编译通过。

这验证的是 NN 后端替换后的组合等价性，不是新增整链原版 oracle 证据。
完整 processAndWarp/补偿仍未通过 Linux 验收；Main10 主导出器尚未接入
这一选择，其工作线程与 GLES 创建线程约束还需对齐，不能直接自动切换。

### 2026-09-09：公开 GLES NN 专用工作线程

公开模型内部新增稳定 SerialWorker，让 GLES 图的创建、预测和释放都在
同一工作线程执行。SerialWorker 新增可选退出回调，按队列顺序完成全部
任务后在工作线程释放图，再 join。Impl 的成员顺序保证 worker 退出回调
执行时图成员仍有效；释放不需要在析构时临时创建新的队列任务。

公开 API 约束更新：调用可以在不同线程之间迁移，但同一模型的所有操作
（包括 ready/reset/析构）必须串行，尚不支持同时调用。函数同步等待
工作结果，输入引用不会在调用返回后被后台继续使用。低层内部图仍保持
同线程约束；公开调用不再占用或改变调用方当前 EGL 上下文。

Mac/板端 SerialWorker 测试验证结果、任务异常传递、退出回调顺序及线程
归属。板端专用模型测试在不同调用线程初始化、两次预测、reset、再次
初始化和析构；四个原版哈希匹配，调用方上下文保持。跨内部线程的 NN/
渲染共存测试再次覆盖两种创建及销毁顺序，继续通过且引用表无残留。
日志 `build/nn-gles-worker-validation.log`、`build/nn-gles-worker-coexist.log`
已取回。这关闭了公开 NN 的调用线程迁移限制，主导出配置传递及完整
warp/补偿/增稳和实时性能仍待完成。

### 2026-09-09：Main10 主链传递普通 NN 后端配置

`DjiOq101Main10StitcherOptions` 和已解析 Configuration 新增
`ordinary_inference_backend`，默认 platform_default；枚举移到模型公共
头，避免主链依赖整个 pipeline 声明。该选项经配置解析传给 source
ordinary overlap 初始化，最终到达已验证的 GLES NN 公共入口。

配置校验拒绝非法枚举，以及 GLES 与私有 mnn/studio 或 high_precision
的冲突组合，不静默忽略选项。Mac 和 Rock 5B 的主链状态测试通过，包含
新默认值、冲突组合及有效 GLES 选择进入后续资源校验的检查。旧接口和
默认渲染后端没有改变。调用方可设置：

```cpp
options.ordinary_inference_backend = panostitchkit::DjiAiInferenceBackend::opengl_es;
```

该字段只选择 NN 执行方式，不能把仍不完整的 Linux warp/补偿/EIS 或
Metal-only GPU 帧入口变成可用。当前未完成整段 Main10 GLES 导出验证，
不能把配置传递和状态测试作为端到端成功证据。

### 2026-09-09：UV 原点多解审计及分层累加候选

复核块原点反推发现：255×257 纵轴的 start=32、64 两块各允许两个
相邻 float32 原点（该尺寸在默认和等面积数据中重复）。此前区间探针
只使用最低可行原点，可能把诊断取值选择误当成硬件约束。现已修改
`probe_raster_area_intervals.py`，保留全部可行原点对应的输入区间；
`analyze_raster_blocks.py` 同时报告非零块的多解，不再隐含原点唯一。

修正后重跑 75 份记录：面积倒数直接乘法及中间精度模型仍没有全覆盖，
最佳 25 位 RNE→RTZ 双规则仍为 55 份非空、20 份严格为空。原先“不能
解释全部尺寸”的结论未变，但以后应以完整原点可行区间为准。

新增 `probe_raster_origin_recurrence.py`，使用实测系数但不拟合原点表，
检查直接乘法、顺序累加、按最低/最高有效位拆分、二倍递推五类候选，
结合 24..32/53 位精度、RNE/RTZ 内部与最终舍入，共 200 个模型。
75 份记录的 121 个有非零块的轴包含 2,117 个原点约束，没有模型全部
通过；最佳为最高有效位拆分、25 位 RNE、最终 RTZ，匹配 1,601 个原点、
61 个完整轴。这只排除这些使用实测 float32 系数的明确候选，不能排除
硬件拥有更高精度未观测系数或其他设置过程。

诊断日志 `build/raster-area-origin-range*.log`、
`build/raster-origin-recurrence.log`、`build/metal-raster-uv-blocks-audited.log`
仅存本机。正式 warp 未改用不准确近似，完整移植目标未完成。

### 2026-09-09：独立高精度轴系数模型仍存在冲突

新增 `probe_raster_hidden_slope.py`，解除两个轴必须共享面积倒数的限制，
为每个轴独立寻找任意有理系数 s，要求局部实测 float32 系数由 round(s)
产生，各块原点由 round(32*k*s) 产生。保留所有实测可行原点，用精确
有理数求交，严格区间内部的 24..40 位系数候选另计，中点边界不当作
已验证值。

75 份记录中有 121 个轴包含非零块。RNE/RNE 是基本规则中的最佳组合：
104 个轴区间非空，3 个仅边界相交，14 个严格为空；包括 1920×192 横轴、
961×97 横轴，以及若干固定宽度改变高度的组合。允许系数/原点分别先
25..32 位 RNE 再 float32 RTZ，连同原 RNE/RTZ 共 100 组规则，也没有
全部非空的模型，最高仍是 104 个轴。

这比共享面积倒数测试更宽松，说明仅把原点的乘法系数提升精度不足以
解释全部观察；不能据此排除其他中间乘加、分层几何设置或非直接乘法
过程。数据与日志 `build/raster-hidden-slope*.log` 仅存本机，正式 warp
仍保持未支持，不用通过部分样例的候选替代完整实现。

### 2026-09-09：视口平移定位屏幕坐标的 32 像素分块

独立 Metal UV 探针新增 `--viewport-offset1`、`--viewport-offset32`。
视口宽高、顶点和属性不变，仅将视口原点同时沿 x/y 平移；渲染目标扩大，
只读回视口区域。`compare_raster_viewports.py` 检查片元位置恰好增加
offset，恒定值与透视/非透视一致性仍通过，UV 保持各自单轴依赖。

13 个尺寸共 3,462,560 个 float 分量：平移 32 像素与原始 UV 全部逐位
一致；平移 1 像素有 909,590 个差异。使用原始局部系数不重新拟合，按
视口局部 x/y 每 32 像素分块时，只有 38/269 块存在可行 float32 原点；
改为按实际屏幕坐标 `(local+1)//32` 分块，则 278/278 块全部可行。
32 像素平移下两种相位都为 269/269 块可行。

这为 32 像素局部步进边界跟随屏幕坐标提供直接对照证据，但仍未给出
块原点的无测量依赖公式。下一步可用不同视口偏移获得非 32 倍数位置的
原点约束，继续还原设置阶段。新数据 `build/metal-raster-viewport{1,32}`
及对应分析日志仅存本机。未修改正式 warp 或降低逐位验收要求。

### 2026-09-09：多偏移视口验证及非整块原点约束

独立光栅探针增加 `--viewport-offset=N`（0..64），新增测量偏移
3、7、16、31、33 的 13 尺寸集合。与零偏移相比，UV float 分量差异
分别为 739,952、1,033,062、848,548、779,028、909,590。
位置/恒定值、透视/非透视及单轴依赖控制全部通过。使用原始局部系数，
按实际屏幕坐标分块，五组分别有 282/282、282/282、286/286、291/291、
278/278 个块存在可行 float32 原点；按视口相对坐标分块则大部分不可行。

偏移 1 与偏移 33 的全部 3,462,560 个 UV float 分量逐位一致，加上此前
0 与 32 一致，为 32 像素相位周期提供第二组独立对照。仍不能把周期性
直接当作完整原点计算公式。

比较工具新增可选 `--origins-csv`，为各偏移记录相对视口的块起点、
实测局部系数和完整可行 float32 原点区间，包括首个负起点块及尾部短块。
文件使用独占创建，避免覆盖测量。偏移 1/3/7/16/31/32/33 的区间已存
`build/metal-raster-viewport*-origins.csv`，共 1,966 个块，供后续数学
约束分析；仅存本机，绝不作为正式 SDK 查表。正式 warp 仍未完成。

### 2026-09-09：修正原点区间导出并检验系统 Metal 除法

更正上一节的数据文件声明：旧版比较脚本没有向 `origin_rows` 追加行，
原 `*-origins.csv` 实际只有表头。原始二进制测量与可行块计数不受影响，
但此前“区间已存”的表述不成立。现已补齐逐块导出，并在写文件前检查
记录数与实际相位统计一致且非空。重新从原始测量生成
`build/metal-raster-viewport*-origins-v2.csv`：七组分别为
278、286、282、291、269、278、282 行（按文件名字典序），总计 1,966，
全部区间可行。旧文件保留用于追溯，不再作为分析输入。

新增独立系统 Metal 纯数学探针 `pano_research_metal_division` 与
`compare_raster_division.py`。从尺寸和整数块起点构造 7,864 对输入，
分别计算 `start/axisSize`、`(start*otherSize)/(width*height)` 及对应
局部斜率；测试普通除法、fast::divide、precise::divide 和一次显式 FMA
残差修正，并分别开关 fastMath，共 16 个公式/编译组合。比较脚本检查
输入逐值来源及输出长度/有限性，再对完整可行原点区间做包含性判断。

Apple M1 Max 实测所有组合的匹配计数相同：原点 1,573/1,966，局部系数
1,890/1,966，同时满足二者 1,515/1,966。因此这些具体的直接轴除法、
面积除法与修正方案不足以解释光栅块原点；计数相同不证明编译器产生
不同指令，也不排除其他内部硬件除法或几何设置算法。

输入、输出及日志 `build/raster-division-{pairs,results}.f32le`、
`build/raster-division-analysis.log` 仅保存在本机。没有上传捕获数据、
引入 SDK 查表或启用近似 warp；Linux 完整拼接仍未达到逐位验收。

### 2026-09-09：强制倒数中间舍入及乘法方向验证

除法探针增加三个“先求倒数，再乘分子”候选：普通、fast、precise
倒数分别写入 device float 缓冲区，在后续独立 compute encoder 中读取
并乘分子，避免编译器把表达式重新折叠成除法。每对输入现在输出 14 个
候选（包含 fastMath 开关），比较脚本用 `--legacy` 保持原 8 候选文件
可复核。CMake 探针重新构建成功，旧数据复核通过。

7,864 对数学输入的 GPU 实测中，三个倒数函数及 fastMath 开关的计数
相同：轴倒数乘法匹配原点 1,354/1,966、系数 1,890/1,966、同时匹配
1,331/1,966；面积倒数乘法分别为 1,731、1,883、1,701。中间舍入确实
改变结果，但尚无完整匹配。

另用 float64 承载这些 float32 操作数的精确乘积，先验证两个编译模式
的全部 15,728 个 precise 倒数乘法结果与 CPU RNE 逐位一致，再检查
RNE、RTZ、向下、向上四种最终乘法舍入。面积倒数方案原点匹配数分别为
1,731、1,113、1,132、963；轴倒数方案为 1,354、1,585、1,558、617。
没有一种同时解释全部原点和系数。这里只排除列出的分阶段 float32
倒数乘法及方向，不能将部分匹配归纳为完整硬件设置公式。

新结果 `build/raster-division-stored-results.f32le` 和分析日志
`build/raster-division-stored-analysis.log` 仅存本机。正式 warp 未启用
近似坐标计算，完整 Linux 拼接目标继续保持未完成。

### 2026-09-09：端点锚定与任意仿射原点约束

新增 `probe_raster_affine_origins.py`，使用精确有理数舍入包络检查
`O=round(x*s)`、`O=round(1+(x-size)*s)`，以及更宽松的
`O=round(b+x*s)`，其中 s、b 允许任意精度，局部系数要求由同一 s 舍入
得到。通过两两不等式消去 b，不进行数值优化或有限候选搜索；负原点
使用正确方向的 RTZ 区间，闭包边界仅视作必要条件，不当作完整验证。

七个视口偏移共享每个几何轴的 s/b 时，共 26 个轴：RNE/RNE 下起点锚定
有 8 个严格空集，终点锚定 18 个，任意偏置仍有 8 个。局部系数与原点
分别允许 RNE/RTZ 的 12 个规则/锚点组合，没有全部非空的方案。

进一步用 `--per-viewport` 允许每个偏移分别使用独立 s/b，解除跨视口
共享假设。182 个轴中，最宽松的 RNE/RNE 任意偏置模型仍有 27 个严格
空集、3 个边界、152 个非空。其余三组舍入规则的任意偏置模型分别有
46、53、35 个严格空集。因此冲突不只是跨视口共享参数造成的。

用已知非零偏置、负/正起点的精确仿射数学数据作独立控制：RNE/RNE
任意偏置模型保持非空；把其中一个内部原点扰动 0.125 后成为严格空集。
脚本语法检查通过。测量分析日志保存在本机
`build/raster-affine-origins{,-per-viewport}.log`。结论仅排除上述最后
一次 RNE/RTZ 舍入的仿射设置模型，不排除分层或多阶段中间舍入。未修改
正式 warp，完整移植仍未完成。

### 2026-09-09：EIS 半角正弦源码兼容，实机推进到下一失败样例

重新在 Rock 5B 运行既有 `panostitchkit_eis_rotation_tests`，确认此前
case 6 / stage 5 / cell 0 失败仍存在。100 位十进制精度计算该半角的
正弦，正确舍入值为 `0x1.d34c73ab3ad14p-1`，与 Linux 一致；macOS 系统
函数为 `0x1.d34c73ab3ad15p-1`。故单纯提高数学精度不能满足现有原版
位型契约。

检查本机纯数学程序加载的系统 libm，定位范围规约、分段多项式及显式
FMA 顺序。新增 `src/internal/eis_half_angle_math.hpp` 源码实现，限制
`|x| <= 2`（覆盖 atan2 方向角的半角），域外返回 NaN，保留正负零，
要求默认最近舍入环境。只替换 `headingFromAxis` 的半角正弦；未替换
其他 EIS 三角函数或改变黄金值。不依赖 Apple/DJI 动态运行库。

新增 `panostitchkit_eis_half_angle_math_tests`：1,069,122 个纯数学样本，
含百万随机角、分段/端点相邻浮点数、正负极小正规与非正规数，以及域外
拒绝。在本机关闭编译器内建替换，全部逐位匹配实际系统 sin；冻结数学
结果哈希为 `c28790b364e037e8`。Rock 5B GCC 原生编译同一源码得到完全
相同哈希。SDK 算法不读取该哈希，也不使用样本查表。

本机 EIS rotation 的全部 2,016 个 double 黄金值通过，新增数学测试
通过。板上原 case 6 已消除，严格 EIS 测试现在首个失败为
**case 11 / stage 5 / cell 0**，尚未定位此处的后续差异。因此只确认
半角正弦移植取得进展，不能声称完整 EIS 已通过。板上已部署该源码和
重新构建的 SDK；未上传本机捕获数据。后续仍需定位 case 11，并继续
完成 warp/补偿及端到端验收。

### 2026-09-09：方向 atan2 移植，Rock 5B EIS rotation 黄金测试通过

新增纯源码诊断 `tools/research_eis_heading_math.cpp`，复用实际方向设置
运算，对 32 个数学输入及两种产品方向分支输出轴、atan2、norm、半角
和四元数。两平台 64 组结果中，除此前已解决的 case 6 系统 sin 外，
仅 case 11 普通分支的 atan2 不同：macOS
`-0x1.73bb4e474127dp-1`，Linux `-0x1.73bb4e474127ep-1`；轴输入一致。
半角正弦实现不会掩盖上游方向角的这处 1 ULP 差异。

新增 `src/internal/eis_heading_atan2.hpp`，还原当前 macOS arm64 系统
atan2 的象限设置、高低位常数、指数缩放、1/2→1/4→1/8 逐级约减、
除法残差修正和多项式组合顺序。保持显式 FMA 与独立舍入，覆盖有限轴
输入和正负零；非有限轴返回 NaN，无私有库或平台 atan2 回退。
仅替换 `headingFromAxis` 的方向角入口，其他 EIS atan2 调用未更改。

`panostitchkit_eis_heading_atan2_tests` 覆盖 2,010,304 对纯数学输入：
百万常规坐标、百万任意有限 IEEE-754 位型、正负零/极值组合，以及
象限、指数缩放和约减边界相邻值。macOS 实际系统 atan2 全部逐位匹配，
数学结果哈希 `1f446fa4b4c4b20d`；Rock 5B GCC 原生编译得到相同哈希。
该哈希仅用于测试，SDK 计算不使用样本表。非有限输入拒绝检查也通过。

本机与 Rock 5B 重新构建后，既有 EIS rotation 黄金测试全部通过，
包括 32×7×9=2,016 个 double 值及零符号；stabilizer 回归均通过。
本机半角正弦与 atan2 的 CTest 数学测试通过。没有修改任何既有 EIS
黄金值。板上已部署实现源码和更新的 SDK，未上传本机捕获数据。

此结果验证方向矩阵相关阶段，不代表完整图像重映射、所有 EIS 采样与
全局增稳着色器均已逐位验收。完整 GLES warp、补偿和端到端性能仍未
完成。中间比较日志仅存本机 `build/eis-heading-math-{macos,linux}.log`。

### 2026-09-09：全局图像旋转跨平台严格基线，发现接缝坐标差异

构建此前板上尚未生成的既有 `eis_global_render_tests` 与
`eis_cpu_cylinder_tests`，两者在 Rock 5B 通过。这些小图 CPU oracle
及已有 GPU 容差测试不足以证明全局旋转逐位一致。

新增 `pano_probe_global_rotation`：两种纯数学 RGBA16F 纹理（平滑梯度、
含负值/HDR 的确定性花纹），四个固定旋转矩阵，五种输出尺寸
1×1、16×8、31×17、64×32、113×15。输入统一为 127×65，覆盖缩放与
非标准宽高比。Apple 使用正式独立 `MetalGpuSession`，Linux 显式
选择 `GpuComputeSession::opengl_es`，各自另输出本平台 CPU 参考。
同时更正 public enum 注释：automatic 不提供 Metal 后端。

40 组共 140,768 个 half 分量，`compare_global_rotation_outputs.py`
逐位比较并检查输出集合、长度、有限性：

| 比较 | 完全相同组数 | 不同分量数 | 最大绝对差 |
| --- | ---: | ---: | ---: |
| macOS CPU / Metal | 3/40 | 38,364 | 2.3359375 |
| Linux CPU / macOS CPU | 38/40 | 8 | 0.001953125 |
| GLES / Metal | 2/40 | 46,253 | 2.3505859375 |
| GLES / Linux CPU | 13/40 | 22,325 | 0.0234375 |

这直接表明仅向当前 CPU 输出靠齐不足以满足原 Metal 链的逐位目标。
identity 梯度输入中，113×15 的所有 >0.1 差异集中在第 56 列（15 个
像素），31×17 的大差异集中在第 15 列（15 个像素）：Metal 采到右侧
0.984375，GLES 采到左侧 0。该观察支持优先定位经度接缝分支/坐标输入，
不能仅归因为采样器 half 收窄，也尚不能断定唯一根因。64×32 花纹样本
没有 >0.1 差异，但仍有较小采样/坐标误差。

源码已部署并在板上运行。仅取回板上自生成的数学输出，不上传本机
Metal 捕获结果。数据分别保存在本机 `build/global-rotation-metal-audit`
和 `build/global-rotation-gles-audit`，汇总日志为
`build/global-rotation-cross-platform-analysis.log`。探针明确标注
`diagnostic_only=1`，成功退出只证明执行/写入成功，不代表算法通过。
未改正式着色器或放宽测试要求；完整全局画面增稳仍需对齐。

### 2026-09-09：全局旋转阶段 UV 诊断与 AIR 常量修正

新增 `build_global_rotation_coordinate_probe.py`，从项目自有 AIR 源码
构建诊断版本，只替换最终纹理采样输出为输入光栅 UV 与指定阶段数据。
支持最终 source UV、longitude/sin、normalized y/x、atan2/shifted。
`research_global_rotation_coordinates.mm` 使用正式相同的四顶点 UV、
索引与矩阵 ABI，在系统 Metal 渲染五个尺寸的 identity 数学样本。
不加载 DJI 二进制；诊断改变 shader 输出，不能单独当作正式着色器的
逐位证明，故保留前述正式成像对照。

中心像素测量：1×1 的 raster_u 精确为 0.5，最终 source_u 为 1；
31×17、113×15 的中心列 raster_u 为 0x1.fffffep-2，最终 source_u
也为 1（31×17 上下超出标准球面区的两行除外）。1×1 的经度为
0x1.921fb4p+1，sin 为正；另两尺寸经度为 0x1.921fb6p+1，sin 为零。
这说明仅把问题归于理想像素中心公式不够：1×1 本身没有 raster_u 差异。

检查 AIR 发现 GLES 原 π 常量为 0x40490fdb，原 AIR 为 0x40490fda。
已在 GLES 正式源码中明确使用 AIR 的 π、2π、3π、1/π、1/(2π) 位型，
并将最终 UV 除法改回原 AIR 的显式倒数乘法。这修正的是源码数学契约，
不是按样例调整接缝或使用输出查表。

同一 40 组输入板上复测：GLES/Metal 差异分量由 46,253 变为 46,273，
完全相同仍为 2/40，最大差异仍为 2.3505859375；中心列仍采到纹理左端。
因此常量修正尚未改善整体一致性，更不能宣称接缝已修复。现有 GLES
公共接口回归 `panostitchkit_gpu_compute_tests` 通过。后续需直接记录
Mali 的三角函数、归一化与 atan 分支中间值，区分驱动近似与坐标差异。

新的着色器源码已部署，只有源码上传；板上结果已取回本机
`build/global-rotation-gles-constants`，日志
`build/global-rotation-constants-analysis.log`。Metal 阶段数据保存在
`build/global-rotation-{coordinate,longitude,vector,angle}-audit`，未上传。
完整全局增稳和拼接目标仍未通过。

### 2026-09-09：Mali 全局旋转分叉定位到三角函数符号

新增 `research_gles_global_coordinates.cpp`，从当前 SDK GLSL 中提取
全局旋转 kernel，保留矩阵/坐标/三角函数计算，将最终纹理采样替换为
SSBO 中间值输出。identity 的五个几何由板上纯数学生成，使用真实
Mali-G610/Panfrost。记录 u/v、longitude/sin、theta、方向向量、长度、
归一化向量、atan、shifted/wrapped/source UV。检查所有写入有限，
编译与读取错误直接失败。诊断改变 shader 输出，仍需正式成像回归证明。

1×1 中心的输入 u=0.5、longitude=0x1.921fb4p+1，两平台一致；但：

| 阶段 | Metal 诊断 | Mali 诊断 |
| --- | --- | --- |
| sin(longitude) | +0x1.921fb6p-23 | -0x1.4p-19 |
| normalized y | +0x1.921fb8p-23 | -0x1.4p-19 |
| atan | +0x1.921fb4p+1 | -0x1.921fa2p+1 |
| source_u | 1.0 | 0x1.6eb168p-22 |

Mali 的正弦近似误差改变了符号，随后 atan 选择相反象限，足以解释
正式梯度图一端采 0.984375、另一端采 0 的差异。这不排除其他像素的
光栅 UV、归一化、atan/acos 或采样误差；也不是一般 GL 实现的结论，
只描述此板、此驱动和当前诊断程序。

新增系统 Metal 三角函数数学探针，检查可能的归约
`fast::sin(x)` vs `sinpi(float32(x*0x1.45f306p-2))`，以及对应 cos。
1,053,696 个样本覆盖随机 [-8,8) 和零/半π/π/2π 附近浮点数。
正弦有 1,040,630 个位型差异，余弦有 1,041,316 个，故不能用这两个
内建函数替换宣称复刻成功。没有将该候选接入 SDK，没有接缝硬编码。

Mali 中间值由板上生成后下载，保存在本机
`build/gles-global-coordinate-audit` 及同名日志；Metal 数学数据保存在
`build/metal-trigonometry-audit.f32le`，未上传。新增探针提供 CMake
入口，正式拼接的三角函数兼容仍需继续实现。

### 2026-09-09：读取系统数学探针的 G13 原生三角函数指令

`research_metal_trigonometry.mm` 新增可选 native archive 输出，通过
系统 MTLBinaryArchive 为项目自己的纯数学 kernel 编译归档。重复执行
的全部 1,053,696×6 个 float 与原始文件逐字节一致。

系统 metal-objdump 能输出 AIR，但不能打印该 G13 native 指令。使用
工具链 `air-lipo` 提取 `applegpu_g13s`，从嵌套 Mach-O 的 `__compute`
再提取 `__text`。使用公开研究工具
[dougallj/applegpu](https://github.com/dougallj/applegpu) 的反汇编器
（build 目录 checkout：`4c5bae61086b8067231120c98b4756d7696d399c`，
BSD 3-Clause），仅读取本机自编译探针；未把该工具或其代码引入 SDK。
项目自己的观测指令位于本机
`build/metal-trigonometry-agx-disassembly.log`。

当前探针的 fast sin/cos 共同执行：

1. `cycles = float32(x * 0x1.45f306p-3)`，即位型 0x3e22f983 的 1/(2π)。
2. sin 使用 cycles；cos 在独立 float32 加法中加 0.25。此探针没有
   将该偏置收缩为 FMA，不能从通用恒等式自行改变舍入顺序。
3. `phase = float32(4 * float32(value-floor(value)))`。
4. `a = sin_pt_1(phase)`，`b = sin_pt_2(a)`，输出 `float32(a*b)`。

这是实际探针 native 指令的结果，不仅是外部架构文档推测。专用指令
内部数学仍未还原，不能拿通用 sin/pi 多项式替代后宣称一致。

新增 `analyze_metal_trigonometry_phase.py`，按观测顺序及 FTZ 计算
归约值，将 sin/cos 的 2,107,392 条记录共同排序。同相位相邻对共
145,836，输出位型冲突为 0；这支持“共享相位核”的必要条件，不证明
两条 SFU 指令的具体实现。float32 边界舍入可产生 phase=4，后续不能
直接假定输出严格小于 4。独立正负输入控制排除零/极小输出后，2,041
对中仍有 370 对正弦不满足逐位奇对称，因此不能先 abs 再统一补符号。

原始/重复数据、native archive、提取的机器码及相位分析日志均只留在
本机 build，未上传。正式 GLES 三角函数尚未替换，完整拼接继续未完成。

### 2026-09-09：分离 SFU 两条指令，第一阶段源码实机验证通过

数学探针增加 `--archive-in`，通过 MTLBinaryArchive 加载指定的本机
自编译归档，并指定 `MTLPipelineOptionFailOnBinaryArchiveMiss`，禁止
缓存未命中时静默重编译。未修改归档的加载输出与原始测量逐字节一致。

在项目自己的 probe native 归档中，定位 __text+0xa6 的最后一次
`fmul32 r2,r2,r9`，保持指令长度为 6 字节，分别替换为
`fmul32 r2,r2,1.0` 和 `fmul32 r2,r9,1.0`（每个归档实际只改 3 字节），
得到 sin_pt_1 和 sin_pt_2 的独立输出。只修改 build 内的自编译数学
probe，不修改系统库或 DJI 程序。两个版本的其他五列输出完全不变；
把两条输出按 float32 相乘，1,053,696 个结果全部还原原 fast sin 位型。

第一条指令已确认是三段折返：phase∈[0,1] 返回 phase，(1,3] 返回
2-phase，(3,4] 返回 phase-4。结合前述归约和 FTZ，所有测量逐位一致。
新增 `src/internal/metal_sin_reduction.hpp`，显式保留独立舍入，角度
验证域限定 |angle|<=8，第一阶段限定 phase∈[0,4]，域外返回 NaN。
它不是完整 sin/cos 实现，正式 GLES 路径尚未调用。

`panostitchkit_metal_sin_first_stage_tests` 以同一纯数学输入验证，本机
直接比捕获值：1,053,696 个全部逐位一致；冻结数学结果哈希
`1cd0aefb736b6c77`。源码部署到 Rock 5B 后，GCC 本地生成输入得到相同
哈希并通过验证，没有上传捕获数据。新增 CMake 测试入口通过本机验证。

第二条指令输出落在 [1,π/2]，正负第一阶段值具有相同绝对值时输出
一致（现有 116,626 对相邻同绝对值记录无冲突）。但接近零的非零输入
仍可返回两个相邻 float 位型，尚不能简化为常量或直接套数学 sinc。
第二阶段继续还原；完整正弦、GLES 全局旋转与拼接仍未完成。

独立测量保存在本机 `build/metal-trigonometry-{pt1,pt2}.f32le`，
对应自编译归档与加载控制文件也仅留在 build。

### 2026-09-09：直接 SFU2 等间隔探针确认低位非单调

系统数学探针增加 `--archive-in ... --inputs ...`，可读取本机生成的
有限 float32 数学输入，仍要求 native archive 命中，禁止静默重新编译。
此次只改项目自编译 probe 的两处等长指令：__text+0x74 从
`sin_pt_1 r2,r2` 改为 `sin_pt_2 r2,r1`（r1 是未归约的输入），
__text+0xa6 从最终乘法改为 `fmul32 r2,r2,1.0`，直接读取第二条指令。
其余寄存器与输出布局不变；不修改系统/DJI 二进制。

输入为精确 `i*2^-20`、i=0..1,048,576，共 1,048,577 个数，覆盖 [0,1]。
新增 `analyze_metal_sin_second_stage.py` 验证完整输入位型、输出有限性/
范围、此前两条隔离测量的控制列，以及与旧输入交集的结果。共有
303,646 条旧观测精确落在新网格上，第二阶段输出全部逐位一致。

新网格有 467 次相邻输出上升，每次仅 1 ULP；首次出现在输入
0x1.5ep-13，最后出现在 0x1.e148p-7，全部位于 [0,1/64) 内。这里仅
报告观察到的范围，不能据此宣称硬件分段大小就是 1/64。旧随机输入
去重后 937,070 个输入也有 318 次上升。理想 sinc 在此区间单调下降，
正确舍入也保持单调，因此不能把高精度 sinc 当作该硬件指令复刻。

探索性全局偶多项式拟合（仅本机诊断，未写入 SDK）从平方变量的三次
提高到四次时最大残差由约 2.96e-6 降到 1.56e-7，再提高次数没有消除
残差；这不足以确定真实系数或求值顺序。需继续检查分段和多次中间舍入。
没有将拟合结果或测量表接入正式算法。

测量文件 `build/metal-sin-pt2-grid.f32le`、本机数学输入和自编译归档、
分析日志 `build/metal-sin-pt2-grid-analysis.log` 仅存本机，未上传。
工具重新构建和 Python 语法检查通过。第二阶段仍未实现，完整 GLES
正弦、全局旋转与拼接目标继续未完成。

### 2026-09-09：整数差分反例排除仅末尾舍入的分段多项式

新增 `tools/analyze_metal_sin_polynomial_bounds.py`，直接对上述百万点
数学网格执行整数差分，不拟合系数。所有 SFU2 输出都位于 [1,2)，
ULP 相同；d 次多项式在等间隔输入上的 d+1 阶差分为零。如果只在
最终输出进行一次最近舍入，测量输出的该阶差分绝对值最多为 2^d ULP。
因此超过界限给出可复算的反例，未超过界限则不证明模型成立。

检查以零为起点、等宽的 8/16/32/64/128/256 段，每段内部检查多个
步长的一至四次模型；24 种组合都有超过界限的反例。脚本输出具体
输入索引、输出位型及整数差分，结果在本机
`build/metal-sin-polynomial-bounds.jsonl`。每段为半开区间，检查不跨段。

一组简短反例为输入 `i*2^-20`，i 依次为
887232、887488、887744、888000、888256、888512；这些点在上述每种
分段中均属于同一段。后二至五点的三阶差分为 -5 ULP（界限 4），
后五点的四阶差分为 10 ULP（界限 8），六点的五阶差分为 19 ULP
（界限 16）。使用既有直接 SFU2 自编译 native archive 单独运行这
六个输入，六列输出均与原网格逐位相同。独立复测文件为本机
`build/metal-sin-pt2-polynomial-witness{,-input}.f32le`，未上传。

结论仅排除这些边界、原始输入变量下且只有最终最近舍入的多项式。
不排除中间舍入、不同/更细分段或输入变换。下一步应检查这些求值
机制；不能用最小二乘残差很小来代替位级验收。本次没有将测量表或
拟合模型接入 SDK，正式 GLES 正弦和完整拼接仍未对齐。

### 2026-09-09：SFU2 正输入 Q23 截断等价性配对测量

新增 `tools/analyze_metal_sin_input_precision.py`，可确定性生成连续
float 输入及量化配对输入，并验证直接 SFU2 探针的输入列和输出范围。
所有输入为本项目生成的数学数据，沿用自编译直接 SFU2 archive。

首先测量八个中心附近各 65,537 个连续正 float，共 524,296 个输入；
中心涵盖首次非单调附近、2^-8、2^-6、0.25、0.5、0.75、此前差分
反例和 0.99。对输入尾数最低 1 位做截断后，相同输入的 262,144 对
相邻观测没有输出冲突；截断 2 位已有 50,240 对冲突。检查固定小数
位数发现 Q23 floor 下的 388,152 对同量化输入无冲突，Q22 floor 有
54,656 对冲突，Q23 最近偶数舍入有 58,536 对冲突。更细 floor 量化
也无冲突，但不能据此确定硬件使用更细精度。

随后用固定 LCG 种子混合生成数值均匀输入和覆盖正 float 指数范围
（含非常小的值）的位型输入，将每个 x 与
`floor(double(x)*2^23)*2^-23` 配对，单独执行直接 SFU2 探针。
共 524,288 对、1,048,576 次调用；391,249 对输入位型确实改变，
第二阶段输出全部逐位相同。输入均限制在 [0,1]，本次没有测负输入。

复现命令（输出须不存在）：

```sh
build/nn-port-venv/bin/python tools/analyze_metal_sin_input_precision.py generate-pairs build/metal-sin-q23-pairs-input.f32le
build/sdk/pano_research_metal_trigonometry build/metal-sin-q23-pairs.f32le --archive-in build/metal-sin-pt2-direct.metallib --inputs build/metal-sin-q23-pairs-input.f32le
build/nn-port-venv/bin/python tools/analyze_metal_sin_input_precision.py analyze-pairs build/metal-sin-q23-pairs-input.f32le build/metal-sin-q23-pairs.f32le
```

这支持在已测正输入上先做 Q23 floor 量化的等价模型，不证明硬件
内部格式，也不等于第二阶段算法完成。此前 Q20 网格本来就精确落在
Q23 上，因此本发现不能解释或消除已验证的多项式差分反例；仍需
还原量化后的运算及其中间舍入。连续测量、配对测量和分析输出保存在
本机 `build/metal-sin-adjacent*`、`build/metal-sin-input-precision.jsonl`、
`build/metal-sin-q23-pairs*`，没有上传或作为 SDK 查表实现。

### 2026-09-09：负输入等价性与 Q23 密集步进规律

量化配对工具新增 `--signed`，在此前配对后追加相反数，生成
2,097,152 个输入。直接 SFU2 实测：1,048,576 组量化配对全部逐位
一致（其中 782,498 对输入实际改变）；前后两半相反数输入的输出
也全部逐位一致。该观测支持已测域内 `floor(abs(x)*2^23)` 作为
第二阶段输入索引。负输入的量化方向对应绝对值 floor 后恢复符号，
不是直接对负数 floor。数据和 JSON 在本机 `build/metal-sin-q23-signed*`。

另外生成 `i*2^-23`、i=0..262144，完整测量 [0,1/32] 的 262,145
个格点；范围名称不代表已确认硬件分段。新增
`tools/analyze_metal_sin_q23_steps.py` 校验输入、输出及旧 Q20 网格
交集，32,769 个交集记录的六列全部逐位一致。测得 1,238 次上升、
6,530 次下降，每次绝对变化均为 1 ULP；全部上升都发生在新索引
n 为 4 的倍数处，首次 n=832、末次 n=127872。下降的 n mod 4
分布为 [2514,1334,1397,1285]。

对非四点边界的下降事件做频谱探索，得到候选频率
0x1.4ab8p-4 = 10583/131072。以整数计算重新验证：4,016 次非边界
下降中，4,015 次恰好伴随 `floor(10583*n/131072)` 增加 1；唯一
例外是 n=2。进一步假设以 1/4 ULP 为中间整数单位，输出为
`floor((R[n/4]-floor(10583*n/131072))/4)`，对每四点反推未知整数
R 的允许区间；除第 0 组外，其他 65,535 组区间均非空。

这只是候选线性项与四点不变余项的必要条件；R 尚未还原，第 0 组
也确实违反模型，不能称作完整公式。探索性二次/三次拟合仍不能
精确确定 R，未写入 SDK。下一步需解释余项的平方、截断和零附近
的例外，而不是跳过反例或写捕获值查表。新的密集测量在本机
`build/metal-sin-q23-first-segment{,-input}.f32le`（文件名沿用探针
范围的临时命名），分析在 `build/metal-sin-q23-steps-analysis.jsonl`。
所有数学数据仅留本机；正式 GLES 正弦、全局旋转与完整拼接仍未完成。

### 2026-09-09：余项平方候选的精确区间反例

继续分析四点余项时，原始正索引 floor 线性候选使中心附近强制余项
左右分别为 21523 和 21524（这里先从输出位型减去 0x3fc90000，
再使用四倍 ULP 单位）。改以 n=131072 为中心，使用带符号向零截断
的候选线性项
`10583 - trunc((131072-n)*10583/131072)` 可消除这类中心偏差。
这仍是待验证的模型变体，不是已确认的硬件公式。

探索平方项时，候选二次系数接近 5291/2^30，但尚未确定。
新增 `tools/analyze_metal_sin_square_remainder.py`，针对这个明确的
候选系数，检查两种线性计算、三种平方输入表示（有符号、绝对值、
负值反码绝对值）和八种低位乘积省略范围，共 48 个模型。每个模型
允许任意实常数 A，形式为 `R=floor(A-5291*q/2^30)`。把每个四点组
允许的 R 区间转换成 A 的整数分子上下界，避免浮点拟合判断。

48 个模型的交集均为空，因此这些特定模型无论如何选 A 都不成立。
检查已经放宽约束、排除了第 0 组；反例仍存在，不能归因于近零例外。
间隙最小的候选采用中心截断、反码绝对值和省略低 7 位乘积，A 的
下界分子为 23111501413120、上界（不含）分子为 23111108059136，
共同分母 1073741824；冲突来自第 2080 与第 13815 四点组。

结果在本机 `build/metal-sin-square-remainder-analysis.jsonl`，脚本
保存每个候选的具体约束见证。该结论不排除其他系数或乘法规则，
也不把频谱和拟合得到的候选常数当作已还原常数。正式 SDK 未接入
这些候选；平方项中间量化与完整 SFU2 仍需继续还原。

### 2026-09-09：中心反码对称余项的区间约束

重新检查输出整数单位为 1、1/2、1/4、1/8、1/16 ULP 的变体。
这些变体会改变拟合平方项的中心位置；不能单凭线性事件周期便断言
单位一定为 1/4 ULP。对先前固定候选系数/表示的检查仍以 1/4 ULP
模型最接近，但没有因此把它升级为已确认公式。

本轮更强的约束来自不使用二次系数的镜像检查。令四点组索引为 g，
中心相对值 d=g-32768；采用候选中心线性向零截断后，按照负侧
`-d-1`、正侧 `d` 配对。即给定 z，比较组 `32767-z` 与 `32768+z`
允许的整数余项区间。32,768 对中只有 z=32767 的交集为空，该对
包含此前已知的异常第 0 组。其余 32,767 对全部有交集，其中
4,679 对的交集仅有一个整数值。这不依赖候选二次系数 5291/2^30。

额外假设余项随 z 单调不增（平方贡献单调不减），用从右向左的
lower 最大值与从左向右的 upper 最小值传播区间约束。上述 32,767
对仍没有空交集，17,611 个余项可被唯一确定。此结果以单调性为
前提；测量与该假设相容，不证明硬件必然单调，也没有输出捕获值表
供 SDK 使用。

`analyze_metal_sin_square_remainder.py` 已加入独立的镜像与条件单调
审计输出，仍保留原来 48 个固定平方候选的整数反例。结果重算写入
本机 `build/metal-sin-square-remainder-analysis.jsonl`。下一步可用
这些收紧的区间检查平方乘法中的位截断；完整 SFU2 尚未还原。

### 2026-09-09：部分积截断与 radix-4 候选检查

查阅公开论文 [High-Speed Function Approximation Using a Minimax
Quadratic Interpolator](https://perso.ens-lyon.fr/jean-michel.muller/QuadraticIEEETC0305.pdf)
的 3.5 节：其设计使用截断平方、冗余表示、带符号 radix-4 部分积
与合并累加。这里只将其作为候选计算顺序的参考；论文不是 Apple
硬件说明，不能据此判断 M1 使用相同算法。

新增 `tools/analyze_metal_sin_partial_products.py`，沿用当前中心线性
与反码镜像区间、固定候选二次系数 5291/2^30，检查以下具体模型：
有序或折叠平方位列截断（46 种）、系数位也参与部分积列后截断
（68 种）、radix-4 有符号行分别 floor/向零/最近且中点向正无穷
舍入（69 种）。每类生成器先验证未截断部分积之和与精确整数
平方或系数乘平方相等，防止把位矩阵生成错误当作硬件差异。

共 183 种候选均无法满足任意实常数项的区间交集。最接近的候选
是折叠平方、丢弃低于第 13 位的部分积列；常数项下界分子为
23111392395264，上界（不含）分子为 23111089119232，共同分母
1073741824，见证绝对值索引为 195 与 14203。不是近零第 0 组
造成的反例；检查仍明确放宽并排除了该异常镜像组。

结果在本机 `build/metal-sin-partial-products-analysis.jsonl`。本轮
仅排除列出的运算顺序与当前候选系数组合；其他系数、位矩阵排列
和合并进位规则仍未排除。没有把论文设计、拟合系数或测量表接入
SDK。工具实际运行、Python 语法检查和 diff 检查通过；完整 SFU2
及 Linux GLES 拼接仍未对齐。

### 2026-09-09：释放二次系数后的有理数不可行证明

此前部分积审计使用固定候选系数，不能判断失败是否仅因系数取错。
新增 `tools/analyze_metal_sin_free_coefficient.py`，针对平方运算本身
不含系数位的 115 个模型，允许 `R=floor(A-C*q)` 中 A、C 都取任意
实数（也不预先限制 C 为正）。仍沿用当前中心线性/反码镜像假设；
没有把它们作为已确认硬件规律。另 68 个把 5291 的位编码进部分积
矩阵的模型被明确跳过，因为改变 C 会改变矩阵，不能只自由缩放。

求解器使用任意精度整数和有理数。每个观测区间要求
`lower[i]+C*q[i] <= A < upper[i]+1+C*q[i]`；选择发生冲突的两个
约束即可给 C 增加一个严格上界或下界。上下界冲突时返回原始约束
索引和精确分数；找到可行值时逐个精确检查所有约束；达到迭代
上限只返回 unknown，不当作不可行。另有独立证书验证器，直接从
原始区间重算矛盾或验证可行点，不重复求解过程。

115 个模型全部在最多 3 轮内产生不可行证书，独立复核 115/115
通过。因此在所用线性/镜像前提下，仅调整二次系数和常数项不能
修复这些平方运算模型。以此前最接近的折叠平方、截断低 13 位为例，
证书同时要求 `C > 497/100831232` 和 `C < 5291/1073528832`，
前者已大于后者。下界见证绝对值索引为 195 与 14203，上界见证
索引为 32766 与 226，均不涉及被放宽排除的异常第 0 组。

新增 `tools/test_metal_sin_free_coefficient.py` 的 8 个数学回归覆盖
负系数、严格端点、相反斜率约束、超出 int64 的整数、非零宽区间、
迭代上限、被篡改证书及极端初始值，全部通过。完整实测审计已
重新运行，结果在本机 `build/metal-sin-free-coefficient-analysis.jsonl`。
这些工具不读取或生成 SDK 系数表；下一步应调整运算结构或重新
检查线性/镜像前提，不能继续仅微调已被全实数证明排除的系数。

### 2026-09-09：舍入前提检查与 MPP 解包加速部署

针对当前四分之一 ULP 的整数余项前提，检查最终最近偶数/最近奇数
舍入的离散区间。两者都在排除第 0 组后产生 992 对空镜像交集；
原 floor 区间没有这些冲突。该结果只适用于当前整数累加和镜像
模型，不能排除带更细小数位常数的最近舍入，更不能说明硬件最终
舍入方式已还原。完整 SFU2 继续未完成。

同时推进已确认的 MPP 性能路径：新增位精确 AArch64 NEON 解包，
在 Rock 5B 上数学测试通过，内核中位耗时提升 2.75×；同一 455 对
帧 OSV 完整解码从 28.4843 秒降为 26.7572 秒，首三帧双目哈希和
PTS 一致，双路 EOS 正常。已部署到基础拼接桥接，单帧 MPP→GLES
验证通过；性能与验收边界详见 [Linux MPP 记录](linux-mpp.md)。

### 2026-09-09：MPP P010 帧存储复用部署

基于内存分配基准确认的开销，新增每解码器最多缓存两帧的 P010
存储池，缓存仅接收最后一个 shared_ptr 释放后的帧，支持跨线程
归还及解码器销毁后继续持有。每次发布前仍完整覆盖两个平面。
本机 ASan/UBSan、ThreadSanitizer 与 CTest、Rock 5B CTest 均通过。

板端 455 对帧完整解码从仅 NEON 的 26.7572 秒降至两次观测的
11.5591 秒和 8.29504 秒；两次首三帧双目哈希/PTS 均一致、双路
EOS 正常。基础桥接已重建，12 帧 MPP→GLES 通过，首帧与旧输出
逐字节相同。这是解码阶段进展，SFU2/UV 与完整 AI/EIS 对齐仍未
完成；详情和测试范围见 [Linux MPP 记录](linux-mpp.md)。

### 2026-09-09：GLES 整数卷积的相邻输出共享计算

`nn_conv_fixed16_glsl.inc` 新增偶数输出行宽的成对卷积路径，相邻
两个输出共享 oc/y、权重读取与内核索引，分别使用两个 fixed16
整数累加器。每个输出仍按原 c/ky/kx 顺序累加，沿用原乘法量化、
64 位加法和 binary16 输出转换。两个输入位置分别检查 padding
范围，stride=2 时第二位置相隔两列；奇数宽度或不足一对的输出
继续使用原单输出函数。不改变图拓扑、权重、验证 kernel 或同步。

扩展 `verify_gles_nn_conv.cpp`，加入偶数宽度的小几何及两列一行
大 padding 用例。Rock 5B/Mali-G610 上 31 个用例、1,294,841 个
打包输出字全部与整数 CPU 参考相同，覆盖 1/3/5 核、stride 1/2、
dense/depthwise、奇偶宽度、边界与实际大层形状。

完整 ordinary 图同两组数学输入更新前分别为 2042.36 ms、2059.59 ms，
更新后为 1700.98 ms、1717.65 ms，约缩短 16.7%；184,320 个输出
half 值全部与 CPU 参考逐位一致，输入错误恢复、线程约束与上下文
恢复检查通过。之后通过公共 SDK 入口复核 5 组数学/打包输入的
10 个原生参考哈希全部一致，前三组推理分别约 1.700/1.700/1.699 秒。

两帧 `DjiAiFlowEstimator` 的光流位型、接缝代价、接缝行与渲染接缝
均与 CPU 参考一致，时序重置重放通过。板端 SDK 静态库和相关
验证程序已重新编译，仅同步项目源码。日志在板端
`build/nn-pair-{before,conv,after,golden,estimator}.log`。

这些结果验证本次内核优化的回归范围，不代表全素材/full AI-EIS
输出验收。约 1.70 秒/次仍远离实时视频需求；SFU2/UV、完整渲染
与补偿的剩余对齐工作仍未完成。

### 2026-09-09：binary32 乘积候选的回归排查（未启用）

`nnFixed16Product` 的诊断候选先保留原 exponent-sum 门限，再使用
binary32 精确承载两个有限 half 尾数的乘积，最后恢复原 fixed16
量化与符号。`OrdinaryGlesGraph::create` 的内部诊断参数可选择该
候选；公共 SDK 默认仍使用已验证的整数乘积路径。

Rock 5B 穷举 1,007,681,536 个有限非负 half 输入对，正乘积逐个
与 CPU 64 位参考比较，另检查三个符号组合的补码关系，全部通过。
31 个卷积几何的 1,294,841 个打包字、完整图的 10 个原生参考
哈希也通过，候选 NN 耗时约 1.51–1.55 秒。但一次公共估计器
回归出现第二帧光流差异，故已回退，不能把该耗时当作已验收优化。

为定位差异，`pano_verify_gles_nn_model MODEL --binary32` 增加三组
输入各三次推理，第三组使用估计器实际预处理后的数学图像。
829,440 个 half 输出逐位相同；第三组重复预处理的 model/motion/
seam 图像逐字节相同，连续三帧后处理的光流位型、接缝代价、
接缝行与渲染接缝也全部相同。板端日志：
`build/nn-binary32-postprocess-repeat.log`。这缩小了排查范围，
尚未解释之前公共接口的第二帧差异，候选保持关闭。

诊断工具另增加 `--worker`，使用正式模型接口相同的 SerialWorker
创建、推理和释放 GLES 图；估计器验证器现在打印首个光流差异的
索引及两侧位型，以免只有笼统失败信息。所有板端输入均为数学
生成，仅部署项目源码，没有上传私有捕获的张量或图像。

后续实机复核：整数生产路径连续三轮公共估计器测试全部通过
（每轮两帧及 reset replay）。候选 `--binary32 --worker` 完成
829,440 个 half 值比较和三帧后处理比较，全部通过；单次推理
1513–1545 ms。日志 `build/nn-binary32-worker-repeat.log`。
工作线程推理前后主线程 EGL context 不变，图在工作线程释放后
也保持主线程销毁前的 context；主线程预处理/后处理可能自行
切换 context，因此这里不应与整项测试开始时的 context 比较。
以上均未复现旧回归，尚不能据此关闭该问题或启用候选。

### 2026-09-09：完整候选估计器的阶段追踪与变化序列

新增独立目标 `pano_verify_gles_nn_estimator_binary32`，直接编译
公共估计器和 portable 模型实现，仅此目标定义候选算术及阶段
追踪宏；生产 `panostitchkit` 库继续默认整数路径。它不是绕过
公共接口的手工拼装模型测试。追踪输出只含字节数和 FNV-1a 哈希，
覆盖双目 model/motion/seam 预处理、NN half、解码光流、最终光流
及接缝代价。最终光流和接缝仍由验证器直接比较，并非只比哈希。

Rock 5B 原始两帧及 reset replay 通过，日志
`build/nn-estimator-binary32-trace.log`。扩展 `--sequence` 为六帧：
前两帧复现静态输入条件，中间三帧加入不同的双目空间变化，最后
一帧重复上一帧；重置后恢复最初图像重放。候选六帧最终光流位型、
接缝代价、接缝行、渲染接缝均与 CPU 相同，帧计数与错误输入不
推进历史检查通过。72 对阶段哈希逐项相同，重置的全部阶段记录
也与初帧相同。日志 `build/nn-estimator-binary32-sequence.log`。

旧的第二帧失败仍未复现；这些证据扩大了候选验证范围，尚未确定
旧差异根因，故未把候选切换为生产默认，也不据此宣称完整拼接
达到实时或 1:1 验收。

### 2026-09-09：Linux 补偿直方图公共接口移植

新增 `compensation_histogram_portable.cpp`，按列实现 1.2.11
StatisticsHistPreShader 的有效像素计数、重叠区限制、half 阈值与
颜色差比较、24-bin 双目亮度直方图、匹配掩码及 float32 灰度累计。
显式使用 binary16 舍入和有序 FMA，支持 RGBA/BGRA、带 padding
输入，列之间并行。Linux `collectDjiCompensationHistogram` 已从
unsupported 接到该源码实现；本阶段在 CPU 执行，尚非 GLES
实现，不代表其余 warp/补偿准备/颜色统计/完整渲染已完成。

本机 `pano_verify_compensation_histogram_portable` 通过 36 组原生
统计哈希和 54 组原生统计归约序列（共 90 组），同时检查无效阈值、
空输入及输入/padding 不变；ASan/UBSan 同样 90/90 通过。

自动审批拒绝上传包含原生参考哈希和测试夹具的首个测试归档，
该包没有上传。随后只部署算法源码与新写的、自包含数学输入生成
程序 `probe_compensation_histogram_portable.cpp`，不含原生参考
哈希或捕获夹具。板端生成 24 组输入，覆盖 1..960 宽、1..193 高、
两种通道顺序、全有效/边界 alpha/连续重叠、不同阈值。板端结果
下载后在本机与重建 Metal 实现逐字节比较：5,970,416 字节全部
相同。原生参考输出留在本机。文件：
`build/compensation-math-24-{board,metal}.bin`。

CMake 将含原生参考的验证器限于本机 Apple 构建，数学输入探针
跨平台。板端公共 API 探针写 `build/compensation-math-24-sdk.bin`，
用于复核接线结果与板端先前源码输出一致。没有使用私有运行库。

### 2026-09-09：Linux 补偿颜色统计公共接口移植

新增 `compensation_color_portable.cpp`，实现 StatisticsYCrCbInfoShader
的列级输入约束、重叠区与灰度分类门控、mask/alpha 判定、四组
计数（左全部、左内部、右内部、右全部）、Y/Cr/Cb 转换与逐像素
binary16 累加。保持 UNORM8→float32 读取、有序显式 FMA 和每步
half 舍入，不改为普通 float32 总和。列间 CPU 并行，Linux 公共
`collectDjiCompensationColorStatistics` 已替换 unsupported。

本机验证器 `pano_verify_compensation_color_portable` 通过 192 组
原生颜色统计哈希（含最高 8192 行和 alpha/分类阈值边界）及 24
组图像派生统计连接用例，总计 216 组；输入图像、mask、metadata
不变检查及无效 block/height/class/NaN 检查通过。单独编译新算法
和验证器的 ASan/UBSan 版本也 216/216 通过。

跨平台探针扩展为直方图→颜色统计连接，使用新数学输入生成程序，
无原生参考哈希或私有捕获。板端自生成 24 组输入；结果取回后与
本机重建 Metal 连接结果比较，6,426,096 字节全部相同，其中包含
此前的直方图输出及新增四组颜色统计。文件为
`build/compensation-color-math-24-{board,metal}.bin`。随后公共 API
探针输出 `build/compensation-color-math-24-sdk.bin`，与板端先前
独立源码结果逐字节比较。仅部署算法/构建/数学生成程序源码，
原生参考数据继续留在本机。

本次完成的是 CPU 统计阶段，尚未宣称 GLES 颜色统计实现或完整
补偿、warp、EIS/导出链完成。补偿图像准备与渲染仍需移植。

### 2026-09-09：补偿准备的 MPS GaussianBlur 差异定位

`prepareDjiCompensationImages` 使用计算着色器 crop/resize 后接系统
MPSImageGaussianBlur(sigma=1.5, clamp)。现有 `resampleDjiAiImages`
的 gaussian_sigma_1_5 对应另一个 5×5 片段着色器，不能因 sigma
相同就直接复用来替代 MPS。

新增本机数学测量工具 `research_mps_gaussian.mm`，不读取 DJI 资源，
使用 RGBA32Float 的中心脉冲、水平/垂直条纹和常量四通道输入。
33×33、33×1、1×33 三种形状的结果显示各方向在 -5..5 共 11
个位置非零，常量中心保持 1.0。水平与垂直条纹响应在 ±2 位置
相差一个 float32 ULP。这是系统实现行为观测，不是最终可移植
系数定义，也不代表已解释 RGBA8 中间格式的量化。

`analyze_mps_gaussian_separability.py` 在本机核对中心 11×11 脉冲
响应：用测得的水平/垂直响应作外积有 30/121 个 float 位型不同；
两个轴都用垂直响应也有 16/121 不同。在每个观测 tap 的 ±8 ULP
范围内枚举候选、逐格核对后，没有找到对称水平 tap 向量和任意
逐行垂直 tap 能完全解释响应的简单 float32 外积。这里只排除了
这个局部候选模型，不能推广成 MPS 不可分离；采样、融合及中间
舍入仍可能导致观测差异。

三份 `build/mps-gaussian-{impulse,horizontal,vertical}.f32le`
测量均留在本机。未把测量数组嵌入 SDK 或上传到板端；补偿准备
公共接口仍保持 unsupported，待 crop 和实际滤波算术共同对齐。

### 2026-09-09：MPS F11 内核参数及合并采样已定位

数学探针增加可选 `PSK_MPS_CAPTURE`，用系统 MTLCaptureManager 捕获
自己的 MPS 命令。捕获前后 RGBA32Float 输出逐字节相同。实际执行
为 `F11H` 和 `F11V`；本次 capture 的系统 metallib 与已有本机 box
capture 中的 metallib 逐字节相同，故可使用其本机 AIR 反汇编定位
这两个函数。未修改系统库、未使用 DJI 私有运行库、未上传捕获。

`analyze_mps_gaussian_capture.py` 从本机 store0 解压检查两份 128-byte
参数块，确认同一组六个对称权重：
`0x1.0b683p-2, 0x1.afbc4ep-3, 0x1.c631c4p-4, 0x1.37462ap-5,
0x1.1620dep-7, 0x1.47849ep-10`。这些是本机系统实现参数的诊断
记录，尚未作为 SDK 系数部署。

AIR 显示每方向七次采样：中心、±5、±(1+w2/(w1+w2))、
±(3+w4/(w3+w4))。相邻对的权重分别合并后相乘；两侧采样先相加。
两组小数位置量化到 Q8 后为 88/256、47/256，正好重现此前观测
的水平条纹有效 tap 位型，解释了它们为什么不同于传入的原始
权重。此前简单外积候选失败不应被解释为不存在可分离算法。

新增本机 `verify_mps_gaussian_float.cpp`，以现有 float 纹理整数
采样器实现七点合并采样候选。33×33 四通道（4,356 个 float）
仍有差异：固定中心→近对→远对→端点顺序的 64 组两轴 FMA 开关
候选最少 156 个不同；进一步枚举两轴各 24 种四项累加顺序，
各取全部 FMA 或全部分离乘加，共 2,304 个组合，最好仍有 90 个
不同。它是未验收诊断，不能接入正式准备接口。下一步需核对
实际编译后的累加及采样行为，再验证 RGBA8 中间格式。

捕获 `build/mps-gaussian-native.gputrace`、分析日志
`build/mps-gaussian-capture-analysis.log` 与数学输出全部留在本机。

### 2026-09-09：MPS 剩余脉冲差异根因——实际遍次为纵向优先

补全两轴 24 种累加顺序 × 8 种 FMA 开关，共 36,864 个组合后，
错误的横向→纵向候选仍最少 90 个 float 不同。不能据此继续假定
问题就是 FMA。新增本机 `research_mps_gaussian_passes.mm`，使用
自编数学探针 capture 中的系统库直接运行 F11 函数，保存每遍
输出。简化纹理布局及捕获的 33×35 布局，在横向优先时均未匹配。
该工具只用于本机诊断，绝不作为 SDK 后端或部署。

为确认实际遍次，数学探针增加可选 `PSK_MPS_INTERMEDIATE`，只在
自身进程中临时跟踪 MTLHeap 的纹理创建、保留 33×35 中间纹理，
MPS 完成后恢复方法实现，通过 blit 读回。跟踪前后最终输出逐字节
不变。中间图显示 x 条纹未滤波、y 条纹已滤波，直接证明先执行
F11V，再执行 F11H。此前从管线创建记录推断执行顺序不成立。

按纵向→横向及捕获坐标变换直接运行系统函数后，中间结果与 MPS
实际中间纹理逐字节相同，最终结果也与原 MPS 数学输出相同。
`verify_mps_gaussian_float ... --vertical-first` 的源码候选同时
达到 4,356/4,356 个 float 位型一致（中心、近对、远对、端点，
分离乘加候选即通过）。这验证了本次脉冲/条纹/常量输入，不是
任意 float 图像或完整补偿准备已经验收。

`PSK_MPS_UNORM8=1` 进一步确认实际 RGBA8 输入的 MPS 中间纹理是
MTLPixelFormatRGBA16Float（115），33×35，8 bytes/pixel；因此
图像路径需要第一遍后的 half 存储量化，不能直接使用全 float32
中间结果。相关输出 `build/mps-gaussian-u8-intermediate.raw`、
`build/mps-gaussian-u8-output.rgba` 留在本机。后续应在该格式路径
上验证一般数学图像和完整 crop/blur 原生参考，再接入公共 API。

直接函数对照文件为 `build/mps-gaussian-correct-order-first-vertical.f32le`
和 `build/mps-gaussian-correct-order-final-horizontal.f32le`。实际 MPS
中间文件早期误命名为 `build/mps-gaussian-actual-horizontal.f32le`，
内容已证实是第一遍纵向结果。所有捕获/测量均未上传到 Rock 5B。

### 2026-09-09：RGBA8 MPS sigma=1.5 滤波源码与板端验证

RGBA8 数学脉冲的最终字节最初看似匹配，但第一遍中间 half 仍有
238 个不同，因此未据最终脉冲图提前验收。对照真实中间纹理后，
定位到 RGBA16Float 写入采用向零舍入；第一遍 UNORM8 线性采样
仍是字节单位四位小数、midpoint 向上。引入正确存储舍入后，
脉冲中间和最终值都一致。

加入自生成随机 RGBA8 输入后，中间 half 一致，但第二遍若使用
完整 float32 采样有 53 个最终字节不同，使用 half ties-to-even
仍有 4 个不同。第二遍 half 纹理采样改为 midpoint away-from-zero
后归零。捕获再次确认仍为 F11V/F11H 和同组六个 float 权重，
不是换用了另一个滤波核。中间和输出测量均保存在本机。

新增可复用内部函数 `blurMpsGaussian15Portable`，位于
`src/mps_gaussian_portable.cpp`：纵向优先、带一行上下 halo 的
half 中间纹理、七次合并线性采样、half 采样 midpoint 规则与
UNORM8 最终舍入。扩大尺寸时，分离乘加候选在 32 组测试中还有
10 组字节差异；显式 FMA 累加后全部通过。CMake 已将源码加入
SDK；此阶段 CPU 并行运行，不调用系统 MPS 或私有运行库。

`pano_verify_mps_gaussian_images` 在本机验证 8 种形状 × RGBA/BGRA
× 2 组随机输入，共 32 组、6,621,824 字节与系统 MPS 全部相同，
覆盖 1×1、单行/单列、17×19、33×33、257×129、1920×129、512×257
以及有 padding 的输入。输入/padding 不变检查通过。新源码和
验证器的 ASan/UBSan 构建同样通过全部 32 组。

Rock 5B 只接收算法、构建配置与独立数学输入程序源码。板端重建
SDK 后，自行运行同一 32 组数学用例；输出取回本机，
`build/mps-gaussian-math32-board.rgba` 与本机
`build/mps-gaussian-math32-metal.rgba` 经 cmp 逐字节相同。
SSH 控制连接过期后已重新建立；未上传捕获、原生参考或测试夹具。

此项完成的是准备链中滤波组件的移植与上述验证范围。还需对齐
crop/resize，并通过完整 `prepareDjiCompensationImages` 参考；
公共准备接口仍未启用，完整 GLES warp/补偿/导出目标尚未完成。

### 2026-09-09：Linux 完整补偿图像准备接口已接通

新增 `compensation_prepare_portable.cpp`，按原坐标表达式进行纵向
ROI 裁剪与双线性缩放，再调用已验证的 sigma=1.5 滤波组件。
显式计算 Q8 采样位置、UNORM8 四位小数采样值、half 及最终
UNORM8 舍入，保留 RGBA/BGRA 与输入 padding。几何错误在分配和
采样前拒绝，包括空输入、零 ROI、越界 top/ROI、零/过大输出。

初版普通除法在 48 组完整原生准备参考中通过 46 组，剩余差异
位于 3840×257 →1920×129、top=64、roi=193 的最后一行。
普通除法与 Metal 快速倒数在 Q8 midpoint 附近分到不同位置。
复用项目已有、已验证的 `metalFastReciprocal`，保持纵向分子
显式 FMA、其他坐标步骤独立后，48/48 原生完整结果哈希通过。
CMake 对该源文件关闭隐式 FP contraction，仅指定 std::fma 融合。
没有新增倒数测量表或外部运行时依赖。

独立数学探针另外覆盖 6 种形状 × RGBA/BGRA × 3 个裁剪模式，
共 36 组随机图像。源尺寸从 1×1 到 3840×257，含单行 ROI、
上下采样及非整数比例。本机 cropped 和 statistics 两阶段与
Metal/MPS 全部相同，共 35,749,056 字节；新裁剪与滤波源码的
ASan/UBSan 构建也通过 48 组原生参考、输入约束及输入不变检查。

Linux `prepareDjiCompensationImages` 已从 unsupported 接到这条
CPU 源码链，板端 SDK 与 `pano_probe_compensation_prepare_portable`
已重建。仅上传算法/构建/数学输入源码；板端复用已有倒数模块，
自行生成 36 组输入并调用公共 API。取回的
`build/compensation-prepare-math36-board.bin` 与本机
`build/compensation-prepare-math36-metal.bin` 经 cmp 全字节一致。
原生参考、捕获和夹具没有上传。

本次完成补偿准备组件及上述范围的验证，尚未完成边缘补偿、
最终 warp/混合渲染或全素材 AI/EIS 导出；该准备实现当前是 CPU，
不是 GLES 加速实现，也不代表实时性能目标已达到。

### 2026-09-09：边缘掩码与列统计 portable 公共接口

`src/edge_mask_portable.cpp` 实现 half UNORM8 读取、half RGB 差值、
Alpha 与差值阈值判定及每列左/右/匹配计数。列归约的输入是 0/1，
支持高度内 binary32 能精确表示所有计数，因此 CPU 整数归约与
MPS 列归约等价。Linux `collectDjiEdgeCompensationMaskStatistics`
已接入该实现，保留原 API 的尺寸、格式和阈值约束。

本机 `pano_verify_edge_mask_portable` 通过 60 组原生 1.2.11 完整
掩码/列统计哈希、无效输入及输入/行填充不变检查；直接编译新源的
ASan/UBSan 同样通过。独立数学探针覆盖 6 种尺寸、2 种格式、
4 种图像/阈值模式，共 48 组，含 32×16384 最大高度。
本机与 Metal/MPS 的 49,108,352 字节完全一致。

仅部署算法、构建文件和数学输入生成器源码到 Rock 5B，板端重建
SDK，通过公共 API 生成输出。下载的
`build/edge-mask-math48-board.bin` 与本机
`build/edge-mask-math48-metal.bin` 经 cmp 全字节一致。
原生夹具、哈希、捕获数据未上传。此组件当前为 CPU；边缘亮度
统计、图像到边缘增益的完整链及最终 GLES warp/渲染尚未完成。

### 2026-09-09：边缘亮度统计与图像分析 CPU 接口

`src/edge_light_portable.cpp` 实现半精度纹理读取、八区域 Y/Cr/Cb
半精度逐像素累加、固定 1920 列平面、亮度曲线及 64×16 直方图。
每列独占临时直方图，结束后整数归约，遵循现有 Metal 实现已加入
同步的行为；原版无同步的多 SIMD 初始化竞争不作为确定性结果。
Linux 公共 `collectDjiEdgeCompensationLightStatistics` 和
`analyzeDjiEdgeCompensationImages` 已接入源码，后者串联掩码、
双眼亮度统计与已有边缘增益/时序处理。

初版普通除法仅通过 56/144 组参考，其余差异全部在曲线。
曲线分母改用现有 `metalFastReciprocal` 后 144/144 通过。
额外数学输入又暴露 overlap=111 的区域边界差异；invSpan、edge
以及 missing 改为原 Metal 的倒数/FMA 顺序后，额外 48 组也通过。
没有新增倒数表。CMake 对该源关闭隐式 contraction，融合操作由
`std::fma` 明确指定。

验证：144 组原版亮度完整哈希；8 序列×4 帧的图像到边缘增益
原版哈希；新统计与掩码源码 ASan/UBSan，同样全部通过，含非法
输入及统计输入/填充不变检查。数学探针覆盖 1×1 到 32×16384、
RGBA/BGRA、多种重叠和 mask 值。Rock 5B SDK 已重建，公共统计
API 的 48 组板端自生成输出共 12,197,056 字节，下载后与本机
`build/edge-light-math48-recip-metal.bin` 经 cmp 完全一致。
只上传算法/构建/数学生成器源码，参考/夹具留本机。32 帧完整链
原版对照目前在本机执行，板端这次直接验证的是统计公共接口。

这打通了边缘统计到增益的 CPU 路径，但最终图像校正、GLES warp/
混合渲染和完整素材 AI/EIS 导出仍未完成，实时性能目标未验收。

### 2026-09-09：最终独立校正的 portable 诊断实现

新增 `src/compensation_correct_portable.cpp` 与本机诊断目标
`pano_probe_compensation_correct_portable`。当前仅链接诊断目标，
未接入 SDK 公共接口、未部署板端。实现参数校验、双眼 YCrCb
增益/边缘混合、Alpha 剔除及 UNORM8 输出；像素采样暂按同尺寸
中心直接读取，完整 raster UV 采样等价性仍须证明。

24 组独立数学图像（32×17、257×129、960×197、1920×384；
RGBA/BGRA；无增益、边缘增益和组合增益）与本机 Metal 比较，
18 组完全一致，6 组共 18 字节差异，已观察差异均相差 1。
无增益场景全部一致。详细日志 `build/correct-math24-detail.log`
记录眼别、坐标、通道和字节值。

两个候选已排除：将 mix 从 fma(b-a,t,a) 改成
fma(b,t,a*(1-t)) 增加至 27 字节差异；输入归一化改成乘
float32(1/255) 增加至 102 字节差异。源码恢复 18 字节差异的
版本，未放宽比较条件。下一步需获取数学输入在系统 Metal 下的
浮点中间量，定位采样/算术/最终量化差异，之后再接入 Linux。
这不是完整校正验收，更不代表最终 GLES 渲染或实时导出完成。

### 2026-09-09：校正浮点差异定位完成（24 组数学图像）

增加本机 `tools/compensation_correct_float_reference.mm`：使用项目
shader 在系统 Metal 上输出 RGBA32Float，另可输出原始采样值、
mixed 和 weight。无私有运行时，无参考数据上传。

中间量证明此前 18 字节差异在量化前就存在。24 组中同尺寸中心
采样全部与 float(byte)/255 相同；不是此测试范围内的采样偏差。
Metal mix 实际匹配 fma(adjusted,t,fma(-original,t,original))，
该顺序使全部混合中间量一致。右眼 weight 匹配
clamp(fma(-uint(effective-height+row),fast_recip(effective),1))，
而不是先乘再相减；这使全部权重一致。源码保留 uint 下溢语义。
修正后 24/24 最终图像零字节差异，中间采样/混合/权重也零差异。
日志：`build/correct-weight-fma24.log`。探针将中间量差异也作为失败。

仍仅用于诊断目标，未接入公共 SDK 或部署。尚需原版完整校正
参考与更广边界/尺寸验证，然后进行 Linux/板端部署；此次结果
不能外推为最终 GLES warp/混合或全素材导出已完成。

### 2026-09-09：独立校正公共 CPU 接口部署

`correctDjiAiSeamImages` 的 Linux 实现现已调用
`correctCompensationPortable`，源码加入 SDK，并对该源关闭隐式
浮点融合，保留明确的 FMA。Apple 公共接口仍采用 Metal。
本机 `pano_verify_compensation_correct_portable` 使用分析器生成
参数，验证 12 段序列×4 帧的原版参数和校正图像哈希，48/48
通过（最大 8192×1024，RGBA/BGRA，两个 device 类型）。输入
像素未改变。分析参数此轮在 Apple 公共分析路径生成，因此这项
验证不能单独证明 Linux 全分析器时序链已经通过同样测试。

数学边界探针增加 53×1、1×2、17×31、53×2、1024×39/40、
8192×129、16384×65、33×16384，共 54 组格式/增益组合。
采样、混合、权重与最终字节全部一致。独立输出探针
`pano_probe_compensation_correct_images` 增加非法输入/参数/设备
检查，保留输入填充检查；新校正源码直接编译的 ASan/UBSan
通过 54 组，其完整输出也与 Metal 逐字节一致。

部署包只包含算法、接口、构建和独立数学生成器源码；板端复用
已有倒数实现，未传输原生参考或哈希。Rock 5B 重建 SDK 后通过
公共接口生成 54 组结果，下载的 `build/correct-math54-board.bin`
与本机 `build/correct-math54-metal.bin` 经 cmp 全部
131,711,232 字节一致。当前实现为 CPU。最终 GLES warp、混合
渲染、完整 AI/EIS 素材导出和实时性能仍未验收。

### 2026-09-09：接缝混合 CPU 公共接口

`src/seam_blend_portable.cpp` 实现 `blendDjiAiSeamImages` 的 Linux
后端：列边界计算、110 行混合带、倒数/FMA 权重、两次 FMA 颜色
混合及 UNORM8 量化。保留右边界允许等于 height 的输入契约，
支持空/反向重叠并按原版 top/bottom 规则退化，输出 alpha=255。
CMake 对此源关闭隐式 contraction。当前实现使用 CPU。

24 组原版接缝混合图像哈希全部通过，输入保持不变。独立数学
探针验证 6 种尺寸×2 格式×4 组边界，共 48 组，含 1×1、
最大宽/高、右边界等于 height、随机正向/反向重叠与随机 alpha。
全部与本机 Metal 一致；直接编译新源的 ASan/UBSan 通过相同
测试及非法 seam/空输入检查，完整输出也经 cmp 一致。

仅上传算法/构建/独立数学生成器源码。Rock 5B SDK 已重建，
公共接口产生的 `build/seam-math48-board.bin` 下载后与本机
`build/seam-math48-metal.bin` 全部 76,052,064 字节一致。
原版参考和夹具仍留本机。带补偿混合不能由已量化的独立校正
输出再普通混合来代替；该融合接口仍需单独移植验证。最终 GLES
warp、融合渲染、完整 AI/EIS 素材导出和实时性能仍未完成。

### 2026-09-09：融合补偿混合 CPU 公共接口

`src/compensated_blend_portable.cpp` 已接入 Linux 公共
`blendDjiAiCompensatedImages`。它在浮点域完成双眼颜色校正后
混合，只在最终输出量化，不复用独立校正的 RGBA8 结果。
保留左右眼不同的增益乘法顺序、融合路径的有效高度计算、
右眼负 offset 时零权重、device=1 时透明像素剔除、device=2
仍处理颜色，以及 0.050000011920928955 的接缝边距常数。
源码显式控制 FMA，并关闭隐式 contraction。

本机验证 64 组原版补偿混合图像哈希，以及 12 序列×4 帧分析器
生成参数后的原版完整输出哈希，全部通过；输入像素不变。
后者参数生成仍走 Apple 分析路径，不能单独证明 Linux 全分析器
时序参考已经通过。独立数学探针验证 48 组尺寸/格式/设备/边界
组合，包含单行、最大宽高、随机 alpha 和反向重叠，全部与系统
Metal 逐字节一致。新源码直接编译的 ASan/UBSan 同样通过这些
测试及非法 seam/空输入检查，输出与 Metal 经 cmp 一致。

Rock 5B 已重建 SDK，公共接口输出下载为
`build/compblend-math48-board.bin`，与本机
`build/compblend-math48-metal.bin` 的 76,053,728 字节全部相同。
只上传算法、构建、数学生成器源码，未上传原版参考或夹具。
当前仍是 CPU 实现。此处原 warp 模块的 Linux unsupported
图像入口剩余 `warpDjiAiImages`；这不代表全项目只剩该项。
最终 GLES warp/渲染、完整 AI/EIS 视频导出及实时性能仍未完成。

### 2026-09-09：warp 最终采样坐标的 FMA 顺序修正

新增本机 `research_ai_warp_coordinates.mm`，保持原两张 RGBA8
图像输出，另记录 raster UV/缩放后 flow 及双眼最终源 UV。
每个诊断渲染都验证原版图像哈希，24 次检查通过后才写出记录。
数据在 `build/warp-source-coordinates`，未上传板端。

`verify_warp_source_coordinates.cpp` 以这些相同 raster/flow 输入
隔离后续坐标算术。原 GLES 顺序在 1,530,688 分量中差 164,897。
Metal 实际匹配 x=fma(width,u,displacement)，右眼 y 也匹配
fma(height,v,vertical_displacement)，不是对 displacement 项融合。
三处融合顺序修正后全部 1,530,688 分量逐位相同。无效采样分支
以 -1000 标记参与比较，未跳过。该验证不证明 raster UV 已复刻。

GLES 源码三处已修正并部署重建，仅上传源码及构建文件。板端
已有 manual-flow warp 诊断执行完成（退出 1 表示仍有图像差异），
输出下载至 `build/warp-fma-images`。本机再次验证全部原版哈希后
比较：22/48 图像相同，差异字节从此前 15,426 降至 14,436，
最大绝对差仍 220。日志 `build/warp-fma-comparison.log`。
这是坐标算术的确定修正，光栅 UV/完整 warp 对齐仍未完成，
公共 warp 未启用，完整 GLES 拼接和实时导出目标继续保留。

### 2026-09-09：剩余 warp 图像差异隔离到光栅 UV（现有 48 图像）

新增本机 `verify_warp_source_sampling.cpp`，先验证每张输入参考的
原版哈希，再以坐标记录重放图像采样。原版 source UV + 独立
乘减位置计算 + Q8 权重/Q4 字节采样 + UNORM8 量化，48/48 图像
完全一致。位置改为 FMA 则只有 38/48 一致，共 46 字节差异。
现有 GLES `sampleFixed` 已采用正确的非融合位置步骤，无需改动。

探针 `--raster` 仅读取原版光栅 UV：从项目输入 flow 用已移植
整数采样器重新计算光流、缩放、源坐标和全部输出像素，不复用
记录中的 flow 或 source UV。48/48 图像零差异，说明此测试范围
内完整后续算术/采样规则已正确，不需增加实测纹理输出表。

`--ideal` 把同一 UV 换为 GLES 的 (pixel+0.5)*fast_recip(size)，
得到 22/48 匹配、14,436 字节差异。额外逐字节与最新板端
`build/warp-fma-images` 比较，board_replay_differences=0。
因此不仅差异计数相同，所有板端像素都由当前 UV 公式及已验证
采样源码重现。对这 48 张图像，剩余差异可完整归于光栅 UV。
日志分别为 `build/warp-source-sampling.log`、
`build/warp-raster-replay.log`、`build/warp-board-replay.log`。
诊断全部本机执行，未上传原版 UV、输入或参考哈希，也未在 SDK
嵌入这些记录。下一步需从几何计算光栅 UV，仍不能将记录重放
视为可部署 warp，更不能证明完整视频/全局旋转已完成。

### 2026-09-09：齐次坐标缩放隔离透视处理

`research_metal_raster_uv.mm` 新增 --w2/--w3/--w10，只将全部
顶点 clip position 四分量同时乘以同一数，屏幕几何和 UV 属性
保持不变。13 个尺寸、865,640 个像素的片元位置、恒定属性和
非透视 UV 全部与基准逐位相同。透视 UV 在 w2 模式也完全相同；
w3/w10 分别有 1,168,475 / 739,746 个分量不同。
`compare_raster_homogeneous.py` 检查数据集合、长度、有限性和
位置控制。因此不能只用屏幕位置变化解释这些透视属性差异，
也不能把 w1 时透视/非透视一致性外推为任意齐次缩放都一致。

继续增加 --w3-u3/--w10-u10，同时预缩放横向顶点属性，测试
“属性除以 w 先抵消，然后插值结果再乘 w”的简单模型。
与基准横向 UV 乘 3/10 后 RNE 的结果相比，分别有 813,787 /
120,006 个像素不同；未改变的非透视 v、恒定值、片元位置控制
均一致。因此该简单分阶段 float32 抵消模型也不成立。
`compare_raster_prescaled_attributes.py` 可复现实验比较。

数据在 `build/metal-raster-homogeneous{2,3,10}` 和
`build/metal-raster-w{3,10}-u{3,10}`，全部来自本机独立几何输入，
未上传/部署数据。此次约束了透视处理和几何设置阶段的分工，
尚未导出原始 w1 的属性平面系数或块原点生成算法；未改变正式
GLES 行为，warp 与完整实时视频导出目标仍未完成。

### 2026-09-09：分数视口偏移约束块原点

独立几何探针新增 --viewport-quarter/--viewport-half/
--viewport-three-quarters，屏幕视口分别平移 .25/.5/.75 像素。
13 个尺寸的恒定值、覆盖范围、片元位置及透视/非透视一致性控制
通过。.75 模式正确排除未覆盖的首行/首列。

`analyze_raster_fractional_viewport.py` 使用既有基准局部系数，
检查每个 32 像素块是否存在 float32 原点，使 RTZ(origin+
(pixel_in_block+phase)*coefficient) 解释全部轴输出。
phase=.5（固定屏幕像素中心）时，三个偏移模式全部存在可行
原点；.25/.5 各验证 8,316 轴样本，.75 验证 8,290 轴样本。
把 phase 改成 .5-viewport_offset 时则出现大量不可行块。
零输出单独检查精确抵消，避免 float64 相减吞掉其 subnormal
上界而误判首块无解。该实测分解尚不是从几何生成原点的算法。

进一步检查新原点是否仅等于 round(old_origin-offset*coefficient)：
枚举旧原点区间内所有 float32 候选（仅非零块，避免首块近零
区间过宽），每模式 243 块，RNE 分别仅匹配 188/198/185 块，
RTZ 分别仅匹配 89/82/123 块。故仅将已舍入旧原点做一次平移
也不能解释全部数据。下一步需要从设置阶段的未舍入量生成原点。

数据及日志位于 `build/metal-raster-{quarter,half,three-quarters}`
与 `build/raster-*-phase-half.log`，全部只留本机。未在正式后端
使用诊断拟合原点，未修改 GLES 输出。完整 warp/实时导出仍未完成。

### 2026-09-09：分数视口的联合高精度仿射原点约束

新增 `probe_raster_fractional_affine.py`，检查更宽松模型
O[k,d]=round(B[k]-d*s)：每块的未舍入 B[k] 任意，但 s 跨块、
跨视口偏移共享。利用 0/.25/.5/.75 四份记录允许的全部 float32
原点区间，按 RNE/RTZ 反推舍入前区间，以精确有理数消去 B[k]，
对 s 求交。只检查非零块，首块和没有非零块的两条短轴不参与。
这里非空只是必要条件，不宣称已经得到算法。

24 条轴中，22 条区间非空；1920×192、961×97 横轴严格矛盾。
允许 s 在 (0,1) 任意取值，或要求它按 RNE/RTZ 舍入为已测局部
系数，结果都不能消除这两个矛盾。原点 RNE/RTZ 均如此。
两条轴上下界差均为精确 1/201326592，日志记录具体有理端点，
不是浮点区间计算噪声或仅边界相交。

--per-tile 允许每块单独取 s 后，243 块中 242 非空、1 块仅边界
相交（未当作通过）。要求 s 舍入到测得系数时，RNE 仍有 5 块
无解，RTZ 有 4 块无解，集中于 1920×192 的块 53/55 和 961×97
的块 1/14/22。这使下一步可针对设置阶段额外中间舍入，而非继续
假设一个共享隐藏斜率即可解释所有原点。

日志 `build/raster-fractional-affine{,-per-tile}.log`，参考数据仍
仅本机。没有改动正式后端或引入实测原点查表。光栅 UV、完整
warp 与实时视频导出仍未完成。

### 2026-09-09：八分之一像素实验排除块内单次舍入模型

光栅探针新增 --viewport-eighth=1/3/5/7，13 尺寸四组记录的
覆盖、位置、恒定值和透视/非透视控制通过。固定屏幕像素中心
phase=.5 和已有局部系数仍可解释全部块：前两组各 8,316 轴样本，
后两组各 8,290，均无不可行原点。这不代表已知原点生成规则。

联合 0..7/8 的八组偏移后，共享高精度斜率仿射模型在 24 轴中
18 非空、1 仅边界、5 严格为空，新增失败包括 480×48、960×96
横轴和 96×960 纵轴。允许每块独立斜率后，243 块有 235 非空、
8 仅边界相交。对这 8 块进一步以精确有理数求出唯一 slope/B，
并直接验证 RNE 中点奇偶或 RTZ：RNE 有 7 块仍不满足原始允许
输出，RTZ 全部 8 块不满足。故不能将边界相交当作通过；至少
这些块无法由 B-d*s 再单次 float32 舍入解释，不能仅调查跨块递推。
RNE 唯一通过的边界块是 255×257 纵轴块 2。其余集中在
1920/960/480 宽的块 10、961×97 横轴块 7/11/14、96×960 纵轴块 10。

脚本 `probe_raster_fractional_affine.py --eighths ... --per-tile`
记录精确 singleton 参数和输出失败数；日志
`build/raster-eighth-affine{,-tiles}.log`，新数据
`build/metal-raster-eighth{1,3,5,7}` 全部仅本机。正式 GLES 输出
未改变。下一步需解释块内原点设置的中间运算/舍入；光栅 UV、
完整 warp 与实时导出仍未完成。

### 2026-09-09：最终原点的双重舍入不足以解释数据

`probe_raster_fractional_affine.py --double-round` 检查
O[k,d]=RTZ32(RNE_p(B[k]-d*s))，p=25..40。反推 RN_p 的前像时
使用精确有理数，并在二次幂处使用前驱间距。中点端点仅作为
宽松必要边界，不把边界相交当作模型成功。

八组偏移、24 条有非零块的轴，共 16 种中间精度×3 种斜率约束
（不限制、RNE 为实测系数、RTZ 为实测系数），48 个候选无一
全部非空：最多 18 条严格非空，至少 5 条严格为空。
即使允许每块任意未舍入 B，也不能用共享 s 和仅施加于最终结果
的这类双重舍入解释所有原点。--per-tile 放开跨块共享后最多
235/243 块严格非空，其余 8 块仅边界相交；此次未为这些新的
中间精度候选进行 singleton 精确舍入判定，不能宣称它们通过。

记录 `build/raster-double-round-affine{,-tiles}.log`，本机离线
约束验证，不传输/部署测量数据。下一步应检查更早的乘法、
加减或几何设置中间量，不能只在 B-d*s 的末尾增加舍入。
正式 GLES 未改变，原点生成与完整实时导出仍未完成。
