#pragma once

// 编解码的输入输出契约。
//
// 关键约束来自实际踩过的坑：解码器会重排、会在流中途改变格式、会保留输入
// 缓冲直到自己用完，也需要 drain 才能吐出最后几帧。这些不是实现细节，
// 而是调用方必须遵守的时序契约，因此写进接口而不是注释。

#include <string>
#include <cstdint>
#include <optional>
#include <memory>
#include <span>
#include <vector>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/resource_domain.hpp"
#include "pano/core/time.hpp"

namespace pano {

// 一个编码样本。pts 与 dts 分属不同时钟，不能互相替代。
struct EncodedSample {
    std::vector<std::uint8_t> data;
    MediaTime presentationTime;
    MediaTime decodeTime;
    MediaTime duration;
    bool keyframe = false;
    // 同步帧上携带的解码器配置（HEVC 是 hvcC 的 atom payload，不含 atom header）。
    //
    // 这个字段是写编码适配时补出来的：编码器**只在同步帧上**能给出完整的
    // 配置记录，而封装方必须拿到它才能写出可独立解码的片段。样本里没有这个
    // 字段时，唯一的出路是让封装方去别处问编码器要——那条路在多段、多分辨率
    // 的流上会取到另一段的配置，而且不报错。
    //
    // 用 optional 而不是空 vector：非同步帧是**根本没有**配置，与"有一个长度
    // 为零的配置"不是一回事，后者是坏数据。
    //
    // 它是**不透明字节**，与 `VideoDecoderRequest::configuration` 同一种东西：
    // 这一头产出、那一头消费，中间 Contracts 不解析。
    std::optional<std::vector<std::uint8_t>> decoderConfiguration;
};

// 提交的结果。队列满是背压信号，不是错误：调用方应等 credit 后重试，
// 而不是把样本无界地缓存在自己这边。
enum class SubmitOutcome : std::uint8_t {
    accepted,
    wouldBlock,
};

// 取结果时的状态。formatChanged 要求调用方重新准备下游：旧池不消费新尺寸。
enum class ReceiveOutcome : std::uint8_t {
    produced,
    // 暂时没有输出，但流未结束。
    notReady,
    // 输出格式变化。调用方须重新准备，而不是把新尺寸塞进旧池。
    formatChanged,
    // drain 完成，不会再有输出。
    endOfStream,
};

// 一帧画面**加上它的时间**。
//
// `receive` 一度只给 `ImageSurface`，而那里面没有时间——于是解码器手里明明有
// 呈现时间，交出去的时候却丢了，下游按时间配对的那一步无从下手。这不是"少了个
// 便利字段"：两路眼睛按呈现时间配对是整条链的前提，丢了它整个会话就配不起来。
//
// **编码那一侧要的是同一种东西。** `VideoEncoding::submit` 一度只收
// `ImageSurface`，于是同一个洞在另一个方向上又开了一次：编码器拿不到呈现时间，
// 只能自己按提交顺序编号，而那在丢帧或变帧率时立刻就错。所以两侧共用这一个
// 类型，而不是各长一个。
struct TimedPicture {
    ImageSurface image;
    MediaTime presentationTime;
    MediaTime duration;
};

// 解码侧沿用原来的名字：那一侧读起来是"解出来的一帧"。
using DecodedPicture = TimedPicture;

class VideoDecoding {
public:
    virtual ~VideoDecoding() = default;

    // 提交一个编码样本。实现方可能保留 sample 的存储直到自己用完，
    // 因此这里按值接收所有权。
    virtual Result<SubmitOutcome> submit(EncodedSample sample) = 0;
    // 取一帧。返回的面带租约与 ready completion，**并且带着它的时间**。
    virtual Result<ReceiveOutcome> receive(DecodedPicture* output) = 0;
    // 停止接收新输入，把已提交的样本全部吐完。
    virtual Status drain() = 0;
    // 丢弃在途工作与内部状态，用于 seek。之后属于新的 epoch。
    virtual Status flush() = 0;
    // 格式变化后的新描述。仅在 receive 返回 formatChanged 之后有意义。
    virtual Result<ImageDescriptor> currentFormat() const = 0;
};

// 开一路解码器要的事实。
//
// 配置字节是**不透明**的：Contracts 不解析它。HEVC 的那份是 hvcC 里的
// VPS/SPS/PPS，AV1 的是别的东西——让这个头去认识每一种编解码，就等于每接一种
// 新格式都要改核心契约。解析是容器插件与 provider 之间的约定，`codec` 是它们
// 对暗号的那个名字。
struct VideoDecoderRequest {
    // 形如 "hevc"。不认识的名字要如实拒绝，理由同 kernel 名。
    std::string codec;
    std::vector<std::uint8_t> configuration;
    // 期望解码结果落在哪个资源域。provider 不满足时如实拒绝，**不要**悄悄
    // 换一个——那会让计划里记的域与实际不符，跨域的边随之算错。
    ResourceDomainID outputDomain;
};

// 开解码器的工厂。
//
// **注册表发的是共享实例，而解码器每条流一个。** 对无状态协议（kernel 派发、
// 固定功能 2D）共享没问题；对解码器是错的：两路眼睛共用一个解码器会把两条流的
// 重排序缓冲、参数集与 EOS 状态混在一起，而那不会报错，只会给出错乱的帧。
//
// 所以按 `capabilities::videoDecoding` 注册的是这个工厂，不是 `VideoDecoding`
// 本身：「这台设备能解视频」是设备的性质，「这一条流的解码器」是每次会话的事。
class VideoDecoderFactory {
public:
    virtual ~VideoDecoderFactory() = default;

    // 这份请求这个 provider 接不接。不认识的 codec、解不了的参数集、给不出
    // 的输出域都要如实拒绝——**不要**返回 true 然后在第一帧失败。
    virtual bool supports(const VideoDecoderRequest& request) const = 0;
    // 开一路。每一路独立，互不影响。
    virtual Result<std::unique_ptr<VideoDecoding>> open(
        const VideoDecoderRequest& request) = 0;
};

class VideoEncoding {
public:
    virtual ~VideoEncoding() = default;

    // 提交一帧**和它的时间**。队列满时返回 wouldBlock——与解码侧同一种背压信号。
    //
    // 按值接收所有权：实现方可能把这一帧留到自己用完为止（B 帧重排就是这样），
    // 而调用方无从知道那是什么时候。
    virtual Result<SubmitOutcome> submit(TimedPicture frame) = 0;
    // 取一个编码样本。同步帧上 `decoderConfiguration` 非空。
    virtual Result<ReceiveOutcome> receive(EncodedSample* output) = 0;
    virtual Status drain() = 0;
    // 编码器实际接受的输入格式。计划编译时据此决定是否需要转换节点，
    // 而不是假定"位深一样就能直接喂"。
    virtual Result<ImageDescriptor> acceptedInputFormat() const = 0;
};

// 开一路编码器要的事实。
//
// 与 `VideoDecoderRequest` 对称：`codec` 是对暗号的名字，其余是这一路的参数。
// 码率、GOP、帧率**不是**设备的性质而是这一次会话的事——这正是要有工厂的理由。
struct VideoEncoderRequest {
    // 形如 "hevc"。不认识的名字如实拒绝。
    std::string codec;
    // 打算喂给它的帧格式。provider 接不了就拒绝，**不要**返回 true 然后在
    // 第一帧退化成另一种格式。
    ImageDescriptor input;
    // 输入帧所在的资源域。跨域要先由 `ResourceInterop` 协商，不在这里顺手搬。
    ResourceDomainID inputDomain;
    std::uint32_t averageBitrate = 0;
    // 两个同步帧之间最多隔多少帧。0 表示由实现方决定。
    std::uint32_t keyframeInterval = 0;
    std::uint32_t frameRateNumerator = 0;
    std::uint32_t frameRateDenominator = 0;
    // 为真时不接受软件编码器。产品路径应保持真——悄悄退到软件编码会让一次
    // 导出慢上十倍，而那看起来像是"这台机器慢"。
    bool requireHardware = true;
};

// 开编码器的工厂。理由与 `VideoDecoderFactory` 逐字相同：**注册表发的是共享
// 实例，而编码器每一路一个。** 一个编码器持有这一路的分辨率、码率控制状态与
// 重排序缓冲；两路共用会把它们混在一起，而那不会报错，只会给出错乱的码流。
//
// 所以按 `capabilities::videoEncoding` 注册的是这个工厂，不是 `VideoEncoding`。
// 这里曾经注册的是后者——与解码侧犯过的是同一个错，只是编码侧晚一步才写实现，
// 所以晚一步才暴露。
class VideoEncoderFactory {
public:
    virtual ~VideoEncoderFactory() = default;

    virtual bool supports(const VideoEncoderRequest& request) const = 0;
    virtual Result<std::unique_ptr<VideoEncoding>> open(
        const VideoEncoderRequest& request) = 0;
};

// 语义化的 2D 图像操作。RGA、VAAPI VPP、GPU 与 CPU 都实现它，但各自
// 支持的操作子集不同——因此 supports() 是接口的一部分，不是文档。
enum class ImageOperation : std::uint8_t {
    convert,
    resize,
    crop,
    copy,
    rotate,
};

struct ImageOperationRequest {
    ImageOperation operation = ImageOperation::copy;
    ImageDescriptor source;
    ImageDescriptor destination;
};

// **这个协议保持单输入单输出。** resize / crop / copy / rotate 各自就是一张图
// 进、一张图出；给它加上数量只会让每个实现都写一段"必须等于 1"的校验。配方
// kernel 与推理不同——那两者有真实的多输出，见各自的 outputCount。
class ImageProcessing {
public:
    virtual ~ImageProcessing() = default;

    // 这项操作在这组格式上是否真的被支持。全景投影、任意光流 warp 和融合
    // 不属于固定功能 2D 硬件，实现方应当如实拒绝。
    virtual bool supports(const ImageOperationRequest& request) const = 0;
    // 返回的是**已发布的只读租约**，不是一个裸 Completion。
    //
    // 写租约被交给实现方之后，只有它知道写完的时刻，因此也只有它能调用
    // `WritableLease::publish()`——而 publish 是唯一会剥掉 `deviceWrite` 的
    // 地方。只还一个 Completion 的话，那份被剥权的描述符就无人可达：调用方
    // 既拿不回资源、也无从知道它已经变成只读。`ResourceLease::ready()` 本身
    // 就是 Completion，所以返回租约严格覆盖了原来的返回值。
    virtual Result<ResourceLease> submit(const ImageOperationRequest& request,
                                         const ImageSurface& source,
                                         WritableLease destination) = 0;
};

// 一次 kernel 派发。
//
// 与 `ImageProcessing` 是**两件事**：那个协议描述的是固定功能 2D
// （resize / crop / copy / rotate），它的 `supports()` 注释明写「全景投影、
// 任意光流 warp 和融合不属于固定功能 2D 硬件，实现方应当如实拒绝」。配方的
// kernel——网格投影、圆柱重采样、融合——正是被那句话排除在外的那些。
//
// 所以它们走这里：kernel 由**标识**指定，provider 负责认识这个名字并提供一份
// 数值上等价的实现。同一个 kernel 在 Metal / GLES / host 上是三份不同的代码，
// 由编译器在合法候选里选，而不是由调用方点名后端。
struct ComputeRequest {
    // 形如 "studio1211.pano_rect"。配方与 provider 对这个名字达成一致。
    std::string kernel;
    // 图像输入的数量——PanoRect 要两眼，Cylinder 还要 seam。
    std::size_t imageInputCount = 0;
    // 缓冲输入的数量。网格、遮罩、逐列补偿因子走这里：它们既不是图像、也塞不进
    // 一段标量参数。见 `buffer.hpp`。
    std::size_t bufferInputCount = 0;
    ImageDescriptor output;
    // 输出面的数量。**同一个描述符，出几张。**
    //
    // 产品的 PanoRect 一次光栅出两张 MRT（upper=slave、lower=master），AI 光流
    // 一次推理出两张同尺寸的流场。把它们拆成两次提交不只是难看——那是**真的
    // 多跑一遍光栅、多跑一遍模型**，代价翻倍。
    //
    // 只声明数量、不逐个列出描述符，理由与 `imageInputCount` 一致：逐个列会让
    // 这个结构随 kernel 不断增长。已知的两个多输出 kernel 里，几张输出的描述符
    // 完全相同；真出现异构输出时再按那时的证据改。
    std::uint32_t outputCount = 1;

    // 逐帧的标量参数，按 kernel 名字约定布局。**只放标量**：大对象走
    // bufferInputCount，不要打包进这里——一段不透明字节里藏着几百 KB 的网格，
    // 越界时没有任何东西能发现。
    std::size_t parameterBytes = 0;
};

// Move-only frame-local compute state. Backend types stay behind this interface.
class ComputePreparation {
public:
    virtual ~ComputePreparation() = default;
};

class ComputeProviding {
public:
    virtual ~ComputeProviding() = default;

    // 这个 kernel 在这组描述上是否真的有实现。不认识的名字要如实拒绝，
    // **不要**退化成一个"差不多"的通用操作。
    virtual bool supports(const ComputeRequest& request) const = 0;

    // 这个实现是否**必须每个会话一份**。
    //
    // 默认 false：多数 kernel 派发是无状态的，一份实例服务任意多条流。
    // 返回 true 的是带跨帧状态的实现——时序历史、动态接缝约束、遮罩缓存。
    // 两条流共用这样一个实例，两段历史会混在一起：**不报错**，只在某几帧上
    // 表现成接缝跳一下。所以这件事不能只写在注释里，得让注册表能问出来
    // （`ProviderRegistry::add` 会拒绝这样的实例，要求改用 `addPerSession`）。
    virtual bool requiresPerSessionInstance() const noexcept { return false; }

    // 三组输入与输出的数量都必须与请求里声明的一致——provider 要自己核对，
    // 而不是相信调用方。数量对不上时返回错误，不要按较短的那个截断。
    // 返回已发布的只读租约，顺序与传入的写租约一一对应，理由同
    // `ImageProcessing::submit`。
    virtual Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) = 0;

    // Drain frame-local state at an isolated prefix boundary, including failure
    // cleanup. Default providers have no transferable state.
    virtual std::unique_ptr<ComputePreparation> takeFramePreparation() { return {}; }
    virtual Result<std::vector<ResourceLease>> submitPrepared(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers, std::span<const std::byte> parameters,
        std::span<WritableLease> outputs, std::unique_ptr<ComputePreparation> preparation) {
        if (preparation) return makeError(domain::contracts, ErrorCode::unsupported,
                                         "Compute provider cannot consume preparation");
        return submit(request, images, buffers, parameters, outputs);
    }
};

// 一次推理请求。
//
// 模型由**标识**指定，不由文件路径指定：同一个模型在不同后端上是不同的文件
// （.mlmodelc / .mnn / .rknn），让调用方传路径就等于让它替 provider 选后端。
// 权重从哪儿来是 provider 的事。
struct InferenceRequest {
    // 形如 "studio1211.ai_overlap"。配方与 provider 对这个名字达成一致。
    std::string model;
    ImageDescriptor input;
    // 输入面的数量。AI 重叠要两条带（两眼各一条），不是一张。
    std::uint32_t inputCount = 1;
    ImageDescriptor output;
    // 输出面的数量。同一个模型一次跑出两张同尺寸的流场（正反两向），
    // 拆成两次提交就是把推理跑两遍。理由与 `ComputeRequest::outputCount` 相同。
    std::uint32_t outputCount = 1;
    // 每帧都会变的张量形状要在这里声明；provider 据此判断能否支持，而不是
    // 在第一帧才发现形状不合。
    std::uint32_t batch = 1;
};

// 推理与图像处理是**两种能力**，不是同一种的两个用法。
//
// 分开声明是有代价的（多一个协议、多一次注册），但合并的代价更大：只有 NPU
// 的设备会因为不提供通用图像处理而被整条排除；反过来，一块能做 2D 但不能做
// 推理的 GPU 会被错误地选中，然后在第一帧失败。这两种错法都不会在编译期暴露。
// Opaque, owning, single-use preparation. It contains no committed temporal state.
class InferencePreparation {
public:
    virtual ~InferencePreparation() = default;
};

class InferenceProviding {
public:
    virtual ~InferenceProviding() = default;
    // One serial producer may prepare while the consumer submits earlier frames.
    // Opt-in implementations must isolate producer scratch and never advance history.
    virtual bool supportsPreparation(const InferenceRequest&) const { return false; }
    virtual Result<std::unique_ptr<InferencePreparation>> prepare(
        const InferenceRequest&, std::span<const ImageSurface>) {
        return makeError(domain::contracts, ErrorCode::unsupported, "Inference preparation unavailable");
    }
    virtual Result<std::vector<ResourceLease>> submitPrepared(
        const InferenceRequest& request, std::span<const ImageSurface> inputs,
        std::span<WritableLease> outputs, std::unique_ptr<InferencePreparation> prepared) {
        if (prepared) return makeError(domain::contracts, ErrorCode::invalidArgument, "Unexpected preparation");
        return submit(request, inputs, outputs);
    }


    // 这个模型在这组形状上是否真的能跑。缺权重、形状不支持、精度不满足都要
    // 如实拒绝——**不要**返回 true 然后在 submit 里退化成另一种精度。
    virtual bool supports(const InferenceRequest& request) const = 0;

    // 这个实现是否**必须每个会话一份**。
    //
    // 默认 false：多数 kernel 派发是无状态的，一份实例服务任意多条流。
    // 返回 true 的是带跨帧状态的实现——时序历史、动态接缝约束、遮罩缓存。
    // 两条流共用这样一个实例，两段历史会混在一起：**不报错**，只在某几帧上
    // 表现成接缝跳一下。所以这件事不能只写在注释里，得让注册表能问出来
    // （`ProviderRegistry::add` 会拒绝这样的实例，要求改用 `addPerSession`）。
    virtual bool requiresPerSessionInstance() const noexcept { return false; }
    // 返回已发布的只读租约，顺序与传入的写租约一一对应。
    virtual Result<std::vector<ResourceLease>> submit(
        const InferenceRequest& request, std::span<const ImageSurface> inputs,
        std::span<WritableLease> outputs) = 0;
};

}  // namespace pano
