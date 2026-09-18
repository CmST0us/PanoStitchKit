#pragma once

// 把一条 OSV 片段搬过一个会话，再封成 MP4。
//
// P5 清单的第 3 项。两端的插件早就在了（`osv::Demuxer`、`mp4::HevcMuxer`），
// 会话也在——计划以 `videoDecoding` 开头、`videoEncoding` 结尾时 `PanoramaSession`
// 自己管解码与编码。**缺的一直是中间那条搬运**，而它有四件不报错就发现不了的事：
//
//   1. **背压是信号，不是错误。** `submit` 与 `tryReceiveSample` 都会返回
//      `wouldBlock`。把它当错误会让导出在第一个满载点中断；无条件重试而不先排空
//      会死循环。
//   2. **音频必须能先于视频写。** muxer 允许音频前缀，但只有 4096 packet / 8 MiB
//      的上限；把音频攒到最后再写会在长片段上撞上那个上限。
//   3. **EOF 之后要排干。** 顺序是 `session.finish()` → 取完剩下的样本 →
//      `muxer.finish()`。少了中间那步，结尾会少几帧，而文件本身是合法的。
//   4. **两路相机号的对应关系由调用方说。** OSV 的固定顺序是"第一路是
//      Camera01/slave、第二路是 Camera00/master"，而会话里的 `CameraID` 来自
//      配方。接反不会报错，两只眼会换位。
//
// ## 它不做什么
//
// 不开解码器、不开编码器：那要 hvcC 与编码参数，属于调用方。也不碰 djmd / dbgi /
// 预览 MJPEG——muxer 只原样复用音频，其余 opaque 流**会被丢掉**，丢了多少记在
// 报告里而不是悄悄少几条轨。

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pano/containers/mp4/hevc_muxer.hpp"
#include "pano/containers/osv/demuxer.hpp"
#include "pano/kit/session.hpp"

namespace pano::assembly {

struct ClipTransportOptions {
    std::string outputPath;
    bool overwriteExisting = false;
    // 输出几何。会话的编码器已经按它开好了；这里只把它写进容器。
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    // 输出的颜色学。空着表示沿用源的第一路——**沿用是默认，不是猜测**：
    // 这条链不做色彩转换，所以输出的颜色学就是输入的。
    std::optional<ColorSpec> color;

    // 会话里两路相机的号。OSV 第一路是 slave、第二路是 master。
    // **0 是"未指定"**，所以默认是 1/2 而不是 0/1。
    CameraID masterCamera{1};
    CameraID slaveCamera{2};

    // 连续多少轮"既提交不进去、也取不出样本"之后放弃。
    //
    // **必须有这个上限。** 没有它，一个卡住的 provider 会让导出无声地转到天荒地老，
    // 而那比一条错误更难查。0 表示不限，只该在调试时用。
    std::size_t maxStallRounds = 4096;

    // 输出码流的档次。**封装器不做位深转换**：hvcC 必须与这个选择相符，否则
    // 它如实拒绝（"MP4 hvcC profile/bit depth must match..."）。
    //
    // 默认 Main10，因为 Apple 那条产品路径是 10 bit；RK3588 的硬件编码器只出
    // 8 bit，那条要显式选 `main_420_8bit`。**不要从源码流推**：源永远是 10 bit，
    // 而这里问的是输出。
    containers::mp4::StreamFormat streamFormat =
        containers::mp4::StreamFormat::main10_420;

    // 只搬前多少**对**视频包（每帧两路各一个包）。0 表示整片。
    //
    // 它是**诊断用的闸门**，不是产品选项：一条新链第一次跑真素材时，能先要五帧
    // 比要四百五十五帧有用得多。到了这个数就停止读新包，然后照常排干——所以停在
    // 这里的文件是合法的，只是短。
    std::size_t maxFramePairs = 0;

    // 每写出一份样本调一次，参数是已写出的样本数。
    //
    // **进度是可观测性，不是装饰。** 8K 的一帧在主机域上是秒级，整片是几十分钟，
    // 而在那之前这条链唯一的输出是结束时的一行汇总——"还在跑"与"卡住了"从外面
    // 看不出区别。空着表示不报。
    std::function<void(std::size_t)> progress;
};

struct ClipTransportReport {
    std::size_t videoPacketsIn = 0;
    std::size_t audioPacketsIn = 0;
    std::size_t droppedOpaquePackets = 0;
    std::size_t samplesOut = 0;
    // 撞上背压的轮数。不是错误，但它是"这条链在哪一端瓶颈"的唯一线索。
    std::size_t stalls = 0;
};

// —— 三个端口 ——
//
// **取接口不是为了可替换，是为了可验证。** 上面那四件事（背压、排干顺序、音频
// 前缀、EOF 之后的收尾）只有用替身才测得到：真素材那条路要等绑定装配齐——遮罩、
// 网格、七张补偿表——才跑得起来，而在那之前提交一段没人跑过的循环，正是这个仓库
// 反复撞到的那个形状："三个件都好了，件与件之间那条缝没人穿过"。
//
// 三个端口都刻意只有搬运真正用到的那几个方法。

class ClipPacketSource {
public:
    virtual ~ClipPacketSource() = default;
    virtual const containers::osv::DemuxInfo& info() const = 0;
    // 成功且 optional 为空表示 EOF。
    virtual Result<std::optional<containers::osv::DemuxedPacket>> readPacket() = 0;
};

class ClipSessionPort {
public:
    virtual ~ClipSessionPort() = default;
    virtual bool decodesInput() const = 0;
    virtual bool encodesOutput() const = 0;
    // Explicit opt-in: one input thread may submit while the caller receives.
    // finish is only called after the input thread has joined.
    virtual bool supportsConcurrentInput() const { return false; }
    // 满载时返回 `wouldBlock`——那是信号，搬运会先排空再重试同一个包。
    virtual Status submit(CameraID camera, EncodedSample sample) = 0;
    // **尚未就绪是 nullopt，不是 wouldBlock 错误。** 与
    // `PanoramaSession::tryReceiveSample` 一致。两种表示都接受会多出一条永远走
    // 不到的分支，而那种分支没人验得了。
    virtual Result<std::optional<EncodedSample>> tryReceiveSample() = 0;
    // Consumer-thread progress, including frames submitted to an asynchronous
    // encoder that has not produced a sample yet. Unknown ports keep returning 0.
    virtual std::uint64_t committedCount() const noexcept { return 0; }
    virtual Status finish() = 0;
};

class ClipSampleSink {
public:
    virtual ~ClipSampleSink() = default;
    virtual Status writeSample(containers::mp4::VideoSample sample) = 0;
    virtual Status writeAudioPacket(
        const containers::osv::OpaquePacket& packet) = 0;
    virtual Status finish() = 0;
};

// 搬运本体。`session` 必须是 `decodesInput() && encodesOutput()` 的那种，而且两路
// 解码器与输出编码器都已经开好——开它们要 hvcC 与编码参数，属于调用方。
//
// `audioStreamIndices` 是要透传的那几路音频的原 stream index。不在里面的 opaque
// 流会被丢掉并计数——**丢了多少要说出来**，而不是悄悄少几条轨。
Result<ClipTransportReport> transportClip(
    ClipPacketSource& source, ClipSessionPort& session, ClipSampleSink& sink,
    const std::vector<std::int32_t>& audioStreamIndices,
    const ClipTransportOptions& options);

// 真家伙那一条：自己按源的时基、帧率、颜色学与音轨建 muxer，再调上面那一条。
//
// 失败时**不会**留下一个半成品文件：muxer 的临时文件被删掉，`outputPath` 当前
// 指向的对象一个字节都不动。
Result<ClipTransportReport> transportClip(
    containers::osv::Demuxer& demuxer, PanoramaSession& session,
    const ClipTransportOptions& options);

}  // namespace pano::assembly
