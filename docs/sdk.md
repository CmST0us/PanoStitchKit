# SDK 使用

安装后，通过 `CMAKE_PREFIX_PATH` 指定 SDK 的安装根目录：

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyStitcher LANGUAGES CXX)
find_package(PanoStitchKit CONFIG REQUIRED)
add_executable(my_stitcher main.cpp)
target_compile_features(my_stitcher PRIVATE cxx_std_20)
target_link_libraries(my_stitcher PRIVATE PanoStitchKit::Assembly)
```

**入口是两个 target**：`PanoStitchKit::Assembly`（组合根：探测机器、登记配方的
provider、把一条链装起来）与 `PanoStitchKit::Kit`（会话 API）。包里还有另外二十几个
target，它们是这两个的实现细节——静态库的传递依赖必须在同一个 export set 里，所以
它们装出去了，但不是公开接口。

`PanoStitchKit_RESOURCE_ROOT` 指向安装目录内的算法数据，
`PanoStitchKit_COREML_MODEL` 指向普通 Core ML 模型资源目录；其中的编码文件由
资源加载器处理。Linux 的 `PanoStitchKit_MODEL_ROOT` 指向转换模型目录，
`PanoStitchKit_RKNN_MODEL` 指向普通 FP16 RKNN 文件；这两个 Linux 路径在 macOS 包中
为空。`PanoStitchKit_PLATFORM` 表示所构建的平台。它们由当前安装位置计算，不引用原
构建者的源码或 `build/`。

[最小 CMake 消费者](../examples/sdk-consumer/) 会链接 SDK、解析资源并探测一台机器。

## 一次拼接会话

这条链的形状是**配方声明图、编译器选实现、执行器派发**，所以调用方写的是"要什么"，
不是"用哪个后端"。一次完整的导出见 [`apps/cli/export.cpp`](../apps/cli/export.cpp)：
它是产品命令，也是这份 API 最完整的示例。骨架是：

1. `pano::cameras::dji::readVideoMetadata()` 读 OSV 的标定、IMU 与时序。
2. `pano::assembly::Machine::probe()` 探这台机器。`report()` 逐条说明装起来了什么、
   缺什么以及为什么——**导出之前先看它**：给了 `--rknn-model` 而 NPU 没装起来时，
   计划会静静落到 host 那份可移植模型上。
3. `pano::recipes::studio1211::resolveOq101Configuration()` 把需求解成配置（它会
   校验互相咬合的尺寸），然后 `registerStudio1211()` 登记这条配方的 provider。
4. `buildOq101StageGraph()` 出 stage 图；高精度那条用
   `pano::assembly::buildHighPrecisionChainGraph()`（它把两个配方拼起来）。
5. `Machine::makeContext()` → `Context::prepare()` 编出 `ExecutionPlan`：每一步落在
   哪个 provider、哪台设备、哪个资源域，以及哪几条边要经过主机内存。
6. `Oq101Bindings::create()` 交出每一步的绑定（"这一步的输入是哪几张面"），
   `PanoramaSession` 收它们。
7. `pano::assembly::transportClip()` 把一条片段搬过会话并封成 MP4，或者调用方自己
   逐帧 `submit()` / `tryReceiveSample()`。

两眼的 `CameraID` 由调用方分派：OSV 的固定顺序是"第一路 Camera01/slave、第二路
Camera00/master"，而 oq102 的几何角色是交换的——用
`pano::assembly::studio1211EyeRolesSwapped()` 判断，不要在每个调用点各写一遍。

普通 AI 和高精度的支持范围见 [平台说明](platforms.md)。SDK 只提供本库自有的算法
实现，公共 API 不暴露任何需要 DJI Studio 运行时的对照后端。

## macOS 原生视频表面

Metal 与 VideoToolbox 可用时，组合根同时登记主机工厂和
`apple.videotoolbox.metal.decode` / `apple.videotoolbox.metal.encode`。
CLI 会探测原生解码支持，并将图的 `decodeDomain` 与解码请求的 `outputDomain`
一致设置为 `metal`；P010→RGBA 仍使用同一个显式转换算子。`hostP010` 是保留的
入口形态名称，现在也允许 P010 位于 Metal 域，不能仅凭名称推断存储位置。

SDK 调用方应从准备好的计划中读取编码 stage 的域，传给
`VideoEncoderRequest::inputDomain`，不要固定为 `host`。输入帧的完成信号在编码前
等待；原生表面及生产者租约持有到编码回调结束。解码帧由队列/调用方的租约保活，
其生命期可以跨过 decoder 的 flush 和销毁。无法使用 Metal 时仍可选择原有主机路径。

## 有界解码流水线

macOS CLI 在原生 Metal 解码路径上默认启用有界预取；`--serial` 可切回串行路径做
同设置对照。SDK 可在开好两路解码器、编码器并绑定 stage 后，首次提交前调用
`PanoramaSession::enableDecodePipeline()`。其他后端仍保持原来的调度方式，若显式
启用，需要先确认 provider 可从专属工作线程调用。

流水线用独立线程读取压缩包，解码/配对由另一个线程独占；调用线程依次执行完整的
拼接图和编码提交。VideoToolbox 编码继续异步完成。光流历史、warp→补偿→blend
顺序与时间戳契约均由原来的串行执行器维护。

待解码队列最多 4 个包，数据及配置字节合计不超过 32 MiB；已配对队列最多 2 对帧。
原生编码端最多接受 16 帧尚未被调用方取出对应样本的输入，包含异步回调前的帧；
接收口独立轮询回调结果以归还额度。此外还有输入线程待重试的包、工作中的包/帧，
以及各 provider 自己的重排序窗口
和配对器每路最多 8 个未配对观测。队列容量不是进程总内存上限；8K 租约仍受对应
资源池预算约束。满载返回 `wouldBlock`，超大单包返回 `insufficientMemory`。

启用后允许一个线程调用编码样本 `submit`，另一个线程调用输出接收口；其余配置
冻结。调用 `finish`、`cancel` 或销毁前须结束输入线程。`transportClip` 的真实会话
适配器自动遵循这个顺序，并串行访问同一 muxer 的音视频写口。自定义
`ClipSessionPort` 默认不并发；只有明确实现 `supportsConcurrentInput()` 才使用
并行搬运。EOF 时一边消费一边排空解码器，随后 join、排空编码器并封装；取消或
析构会唤醒满队列上的等待者并回收工作线程。

## Metal 颜色补偿

macOS 上 `Studio1211Assets::gpuCompensation` 默认开启。补偿图像的裁剪/缩放、
σ=1.5 模糊，以及高精度 warp 后两路逐像素颜色校正由 Metal 执行；统计归约、
增益求解及两条跨帧历史继续在主机维护。`--cpu-compensation` 可在保留 Metal 拼接、
Core ML、原生视频表面与有界流水线的同时，只关闭这项加速用于对照。

这个版本保留 Core ML warp/blend 的主机图像边界，所以计划中的补偿资源域仍是
`host`；后端报告会另外说明实际 Metal 图像计算。它尚未消除全部上传/回读。
GPU 端使用有固定槽位的 shared buffer 缓存，提交完成后才读回，调用间互斥，
返回图像拥有独立存储。主机输入映射直接用于分析，避免先复制整对输入。

Metal 编译禁用快速数学，用显式 fma、half 量化和整数舍入复现主机数值路径。
没有用另一个近似高斯替代原模糊，也没有改动补偿历史或七张柱面补偿表的交接。

### macOS 高精度前处理与模型张量转换

`HighPrecisionAssets::metalPreparation` 和 `metalTensorIO` 默认开启。前者执行Metal
金字塔/面积缩放/小张量打包，后者将高分辨率输入写入共享Metal张量，并直接转换
Core ML的原始输出。CLI分别以 `--cpu-preparation`、`--cpu-model-io` 关闭作性能对照。
模型计算策略、量化和历史顺序不变；所选Metal路径初始化失败会报错。

高精度 NNFlow 可通过 `HighPrecisionAssets::flowUnits` 单独选择计算单元，CLI 对应
`--high-precision --flow-compute gpu`（也支持 `all`、`ane`、`cpu`）。默认 `all`
保留原路径；Backbone 仍为 `all`、Warp/Blend 仍为 `cpuAndGpu`。M1 Max 上 GPU
策略有实测导出收益，但浮点输出与 ANE 路径不逐位一致，质量与速度数据见
[性能记录](validation/performance-macos-highprecision.md)。这不是跳帧或复用旧流场：
每帧仍执行完整模型并按原顺序提交历史。

大尺寸host图像租约采用64 KiB对齐存储。在统一内存Mac上，完整页对齐范围可由
Metal直接借用；Warp/Blend量化直接写输出租约，补偿及张量打包直接消费共享页。
不满足条件时使用原复制路径。该路径仍是真实可映射host资源，不冒充私有纹理映射；
CPU补偿求解读取缩小后的统计图，原8位量化及完成后发布规则不变。

`HighPrecisionAssets::overlapModelPreparation`默认开启：NNFlow与高分辨率打包
重叠，最多一个Metal任务；CLI以 `--serial-model-preparation`关闭作对照。打包任务
必须在输入映射释放前wait或析构排空；任务持有上下文和缓存，未完成时拒绝槽位复用。
`FlowHistory`以三槽和只读视图维护时序，只有Blend成功才提交特征与流场。

Core ML的自定义输出reader只能在同步回调期间借用 `CoreMlOutputView`；必须完成
逻辑元素有限值校验并保留stride语义，不能保留原始指针到回调之外。默认reader仍
返回独立拥有的float数组。Metal打包的借用span由每会话固定槽位保活，同槽位再次
打包或实例销毁会失效；调用及张量消费必须串行。

`PANO_PROFILE=1` 向stderr输出分层TSV计时，并以 `PANO_SHARED_BUFFER` 报告成功借用的字节范围。作用域含子调用，不能直接相加；Metal
等待时间含提交/排队，不是纯GPU时间。正常测速关闭诊断。当前host域图像交接仍然
存在，这些优化不等于整条后处理链已零复制。

Metal配方provider现在按会话创建。默认将全局旋转与紧随其后的P010转换合并提交；
`--unbatched-metal` 可关闭这段合并。旋转输出可能持有pending Completion，调用方
必须遵守完成信号：wait会完成旋转，poll也能推进执行；提前消费时下游P010恢复独立
提交。provider持有在途租约并在析构前排空，不能提前销毁它依赖的MetalContext。

高精度导出可用 `--native-metal-post` 实验原生 Metal Warp/Blend；SDK 对应
`HighPrecisionAssets::nativeMetalPost`，默认 false。该路径改变后处理浮点数值，
目前真实素材对照不满足等价替换要求，仅供性能和画面对照。Core ML 默认路径及
其输入校验保持不变。

`--inference-prefetch` 可实验跨帧PanoRect、图像预处理与Backbone流水线，必须同时
使用高精度及解码流水线。SDK在绑定和开启解码器后、启用解码流水线前调用
`PanoramaSession::enableInferencePrefetch()`。首个推理provider必须支持独立准备，
前缀计算provider必须提供独立实例工厂。准备票据不推进时序历史；帧参数在运行中
不得由另一线程修改。排队上限为1帧，另有1帧准备中和1帧消费中，内存预算需容纳
这些持有的租约。普通同步入口仍可使用。

`--flow-resample-gather` / `HighPrecisionAssets::gatherFlowResamples` 默认关闭，实验
将NNFlow的8处大批量相关性采样展开成有界gather。原加密资源仍先校验；派生模型
独立缓存，不修改源资源，不需要运行时Python。该变体改变完整模型及时序数值。
可与 `--native-metal-post --inference-prefetch` 组合做性能/画面对照；两项模型数值
替代都不是无损保证。详细计时与质量界限见高精度macOS性能验证报告。

`--fuse-metal-post` 在原生 Metal 高精度路径上合并颜色校正与 Blend 的 GPU 提交，
默认关闭；需要颜色补偿开启，不能与 `--cpu-compensation` 或 `--host-only` 同用。
校正后的两路图只存在于 GPU scratch，不再作为两个中间资源面发布。Warp 与补偿
统计后的 CPU 增益求解仍同步完成，Blend 成功发布之后才提交光流历史。

SDK 将 `fuseMetalPost=true` 同时传给 `buildHighPrecisionChainGraph`、
`attachHighPrecisionCompensation` 和 `highPrecisionAttachments`，并事先登记
`HighPrecisionAssets::nativeMetalPost=true`。装配会给会话自己的推理实例设置同步
补偿回调，图中的 `highprecision.compensated_blend` 显式区别于普通 Blend；漏接
回调会失败，不会静默跳过校正。配置完成后再启用跨帧预处理。两份配方仍互不依赖，
仅由 assembly 连接；回调不得重入相同后处理实例，也不得在返回后继续使用借用缓冲。

原生 Warp/Blend 的 packed、整页对齐且不与输入重叠的目标可直接借给 Metal 写入。
其余布局使用 scratch 与逐行复制回退；两种路径都等 GPU 完成才发布输出租约。
