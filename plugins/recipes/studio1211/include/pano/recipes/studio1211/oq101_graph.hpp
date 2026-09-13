#pragma once

// OQ101 Main10 这条配方向运行时声明的 **stage 图**。
//
// 配方在这里说的是「我需要什么能力、每一步产出什么图像」，**不说用哪个
// provider、哪块设备**——那是 `PlanCompiler` 在合法候选里选的事。这条分界是
// 整套架构的支点：策略（偏好、禁用、拒绝主机搬运）只有在"实现由编译器选"的
// 前提下才谈得上。
//
// ## 三种能力，不是一种
//
// 投影与圆柱走 `computeProviding`（配方的 kernel），AI 重叠走
// `inferenceProviding`。**都不是 `imageProcessing`**——那个协议描述的是固定功能
// 2D（resize / crop / copy / rotate），它自己的注释就写着要把全景投影与任意
// warp 如实拒掉。把配方 kernel 声明成 imageProcessing，诚实的实现会拒绝它，
// 不诚实的实现会拿一个"差不多"的操作顶上。
//
// ## 六个图像 stage
//
// 一帧里还有一个逻辑步骤不在这里：**rolling 网格与 EIS 矩阵那一步不产图像**，
// 它算的是后面几步要用的参数，由调用方在提交帧之前算好。
//
//   1. PanoRect —— 两眼投影到 seam 尺寸的 BGRA8，**一次出两张 MRT**
//      （`outputCount = 2`）；
//   2. AI 降采样 —— 两张 seam → 两张 960×96 的模型输入；
//   3. AI motion —— 两张模型输入 → 两张产品网格上的 motion 图；
//   4. AI 推理 —— 两张模型输入 → 两张 480×48 的流场；
//   5. AI 合成 —— seam + motion + 流场 → 拼好的 seam BGRA8；
//   6. Cylinder + GlobalRotation —— 出最终的 RGBA16Float 全景。
//
// ## 2–5 曾经是一个 stage，而那编不出计划
//
// 它声明成「seam 尺寸 BGRA8 进、seam 尺寸 BGRA8 出」的 `inferenceProviding`，
// 于是**没有探针可写**：模型要的是 960×96 进、480×48 的两张流场出，与那个形状
// 对不上；给它编一个探针就是编一个没有实现者的形状，编译当场失败。没有探针的
// 后果不是"少验一道"，是编译期根本没问过候选能不能做这一步，选中的实现可能
// 一个模型都不认。
//
// 拆开之后每一步都有真实的形状，四步各自的探针都能写，而且**只有中间那一步
// 需要推理能力**——这正是拆分要证明的事：一块只有 NPU 的设备能承担第 4 步而
// 不必假装自己会做降采样。
//
// motion 单独一步是因为它的**尺寸与模型输入不同**，而 `StageRequirement` 是一个
// 输出描述符加一个数量，表达不了"一步产出两种尺寸的四张图"。
//
// ## 尺寸全部来自已解析的配置
//
// 不在这里再算一遍几何：`Oq101Configuration` 是
// `resolveOq101Configuration()` 的产物，那一层已经把互相咬合的尺寸校验过。
// 这里再推导一次就等于给同一组约束留了两个可以分叉的实现。

#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/runtime/plan_compiler.hpp"

namespace pano::recipes::studio1211 {

// 各 stage 的稳定标识。它们会出现在诊断与 ExecutionPlan 里，所以是契约的
// 一部分，不要重排或改名。
//
// `kOq101SeamStage` 这个号**留给了 AI 推理那一步**，而不是被新号顶掉：它原先
// 指的就是"模型跑在哪儿"，现在仍然是。另外三步取新号。
inline constexpr StageID kOq101PanoRectStage{1};
inline constexpr StageID kOq101SeamStage{2};
inline constexpr StageID kOq101CylinderStage{3};
inline constexpr StageID kOq101AiPrepareStage{4};
inline constexpr StageID kOq101AiMotionStage{5};
inline constexpr StageID kOq101AiComposeStage{6};
// 解码与编码。**号排在六步之外**，而它们在图里的位置是第一与最后——
// `PanoramaSession::decodesInput()` / `encodesOutput()` 看的就是第一步与最后一步的
// 能力，所以这两步不是"顺便多两步"，它们决定调用方该交编码样本还是已解码的帧、
// 该取编码样本还是拼好的帧。
inline constexpr StageID kOq101DecodeStage{7};
inline constexpr StageID kOq101EncodeStage{8};
// P010 → RGBA16Float。**只在转码那条图里出现**：硬件解码器交出的是 P010，而这条
// 链的第一个 kernel 只收 RGBA16Float。旧实现里这次转换在 stitcher 之外，由驱动
// 解码器的那一层做；新架构把解码放进了计划，于是它也必须在计划里有位置。
inline constexpr StageID kOq101P010DecodeStage{9};
// RGBA16Float → P010，编码之前。与上面那一步对称：硬件编码器只收 P010，而这条链
// 交出来的全景是 RGBA16Float。少了它，`openEncoder` 会如实拒绝那份输入描述，
// 而那句拒绝指向的是编码器、不是图的形态。
inline constexpr StageID kOq101P010EncodeStage{10};
// 全景的后置全局旋转。**它此前整个缺着**：旧实现在 Cylinder 之后还有一步
// （GLES 那条单独调 `renderGlobalRotationRgba16Float`，Metal 那条与 Cylinder 融进
// 一次调用），而新链的 `cylinder_cpst` 参数块里没有旋转矩阵，于是谁都没做。
// 不报错，画面只是朝向不对。
inline constexpr StageID kOq101GlobalRotationStage{11};
// RGBA16Float → NV12（RK3588 那条出口）。**与 P010 那一步是两个不同的 stage**，
// 不是同一步换个格式：绑定按 StageID 挂，两者共用一个号会让"图里有哪一步"这件事
// 取决于一个布尔，而计划指纹里看不出区别。
inline constexpr StageID kOq101Nv12EncodeStage{12};

// 按配置产出 stage 图。
//
// `requireAcceleration` 为真时每个 stage 都标成必须由加速实现承担——用于
// 「严格硬件模式」。它**不是**性能偏好：不满足时编译必须失败，而不是悄悄
// 退到 host 实现。
// `colorAdjust` 为真时最后一步换成 `studio1211.cylinder_cpst`：多七张逐列补偿
// 表，而 Metal 那条着色器**只有**这一个变体（colorAdjust=0 那条分支在 Metal 上
// 没有对应实现）。所以它同时是"这一步能不能落到 GPU 上"的开关。
//
// 默认为假，与今天一致。**由上层分派决定**——产品按 DEVICE_TYPE 与低级颜色调整
// 的开关选，那不是这一层能判断的事；在这里替它选一个会把一次配置决定藏进配方。
// 三个开关，用结构体而不是位置参数。
//
// 四个相邻的 bool 参数是个已知的陷阱：调用处 `(config, false, true, false)` 读不出
// 哪个是哪个，而接错两个不会报错——它只会换一条计划，而那条计划照样编得出来。
// 转码那条图的**出口格式**。
//
// 两条不是一条的降级：Apple 的硬件编码器收 P010、出 HEVC Main10；RK3588 的硬件
// 编码器只出 8 bit（配了 Main10 也没用，MPP 交回来仍是 profileIdc 1，板子实测），
// 所以那条产品路径的成片是 Main 8 bit，旧实现的 Linux CLI 正是先转 NV12。
// **输出格式是平台事实，不是配方的选择**——所以它是调用方给的选项，而不是
// 配方按平台自己猜。
enum class Oq101EncodeInput : std::uint8_t {
    // RGBA16Float → P010 → 编码器（Apple）。
    p010,
    // RGBA16Float → NV12 → 编码器（RK3588）。
    nv12,
};

// 转码那条图的**入口**形态。
//
// `hostP010` 是保留的 P010 入口名称：图里有显式的 `studio1211.p010_decode`
// 转成 RGBA16Float。存储位置由 decodeDomain 声明，可以是 host，也可以是
// VideoToolbox 原生共享的 metal 域；二者使用相同的颜色转换数值。
//
// `nativeDmaBuf`：解码器把帧交到 DMA-BUF 域（RK3588 上是 AFBC 10 bit），PanoRect
// 直接把它绑成外部纹理采样，图里**没有** P010 转换那一步。
//
// **这不是一个性能开关，两条路的数值不同。** 外部纹理的 YUV→RGB 是**驱动**做的
// （`samplerExternalOES`），而 host 那条走的是我们精确复刻的 BT.709 limited。旧实现
// 在板子上走的正是外部纹理那条，所以想与它对上就必须走同一条——我们复刻不了驱动的
// 那一条。真素材上量过：走 host P010 时两侧的亮度残差随像素值增长（暗部 RMS 3.2、
// 亮部 14）、自上而下增长，而那既不是几何偏移也不是全局增益，正是 YUV→RGB 的形状。
//
// 顺带它也省掉每帧一次 8K P010 的搬运（60 MiB）。
enum class Oq101DecodeOutput : std::uint8_t {
    hostP010,
    nativeDmaBuf,
};

struct Oq101GraphOptions {
    // 每个 stage 都标成必须由加速实现承担（严格硬件模式）。**不是性能偏好**：
    // 不满足时编译必须失败，而不是悄悄退到 host。
    bool requireAcceleration = false;
    // 最后一步换成 `studio1211.cylinder_cpst`：多七张逐列补偿表。它同时是"这一步
    // 能不能落到 GPU 上"的开关（Metal 那条着色器只有这个变体）。
    bool colorAdjust = false;
    // 在六步**前面**加一步解码、**后面**加一步编码。见上面两个 StageID 的注释：
    // 它选的是会话的形态。
    bool transcode = false;
    // Cylinder 之后加一步全局旋转。**默认为真**：它是产品链的一部分，不是可选的
    // 后处理——旧实现无条件做它。给假只为那些只想看柱面中间结果的对照用例。
    bool globalRotation = true;
    // 转码那条图的出口格式，见 `Oq101EncodeInput`。只在 `transcode` 为真时有意义。
    Oq101EncodeInput encodeInput = Oq101EncodeInput::p010;
    // 转码那条图的入口形态，见 `Oq101DecodeOutput`。只在 `transcode` 为真时有意义。
    Oq101DecodeOutput decodeOutput = Oq101DecodeOutput::hostP010;
    // 中间那四步（降采样 / motion / 推理 / 合成）**不进图**：重叠带由别人产出。
    //
    // 这是 HighPrecision 那条链要的形状——它用自己的 warp + blend 代替那四步，而
    // 那两步属于另一个配方。**这个配方不认识谁来填这个洞**（它不链
    // `Pano::RecipeHighPrecision`，反过来也不链）：它只表达"重叠带从外面来"，
    // 由组合根去接——那是唯一允许同时依赖两个配方的地方。
    //
    // 为真时 `kOq101SeamStage` / `kOq101AiPrepareStage` / `kOq101AiMotionStage` /
    // `kOq101AiComposeStage` 都不在图里，Cylinder 的 `dependsOn` 由组合根改写成
    // 指向它插进去的那一步。**给错不会静默**：图里没有那四步而绑定挂了它们，
    // `bindStage` 会拒绝；反过来 Cylinder 第一帧会说"合成还没交出重叠带"。
    bool externalSeam = false;
    // 解码那一步的输出落在哪个域。**与 `VideoDecoderRequest::outputDomain` 是同一个
    // 值**，由同一个调用方给：配方不认识具体的域名字（域是平台的概念），它只把这个
    // 声明放进 stage 里，让计划把那条边算对（见 `StageRequirement::outputDomain`）。
    // `nativeDmaBuf` 时必须给一个非主机域。
    ResourceDomainID decodeDomain = domains::host;
};

Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        const Oq101GraphOptions& options);

// 位置参数的旧入口。保留给既有调用方。
Result<StageGraph> buildOq101StageGraph(const Oq101Configuration& configuration,
                                        bool requireAcceleration = false,
                                        bool colorAdjust = false);

}  // namespace pano::recipes::studio1211
