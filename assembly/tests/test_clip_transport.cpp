// 容器两端到会话的搬运。
//
// 这一层只有搬运，没有编解码。它钉的是四件**不报错就发现不了**的事：
//
//   1. 背压是信号：`submit` 与 `tryReceiveSample` 返回 `wouldBlock` 时要先排空、
//      再重试，而不是当成错误中断导出；
//   2. 音频要**立刻**透传，不能攒到最后（封装器的音频前缀缓存有上限）；
//   3. EOF 之后的顺序是 `session.finish()` → 取完剩下的样本 → `sink.finish()`；
//   4. 卡住要报错，不能安静地转到天荒地老。
//
// 用替身而不是真素材：真的那条路要等绑定装配齐（遮罩、网格、七张补偿表）才跑得
// 起来，而在那之前提交一段没人跑过的循环，正是这个仓库反复撞到的那个形状。
// 替身的行为都是**可编排的**：第几次 submit 返回 wouldBlock、编码器攒几帧才出
// 一个样本、finish 之后还剩几个，都由用例说。

#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "pano/assembly/clip_transport.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace osv = pano::containers::osv;
namespace mp4 = pano::containers::mp4;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

MediaTime tick(std::int64_t value, ClockID clock) {
    return MediaTime::makeUnchecked(value, 30000, clock);
}

osv::CameraVideoPacket makeVideo(osv::Camera camera, std::int64_t index) {
    osv::CameraVideoPacket packet;
    packet.camera = camera;
    packet.streamIndex = camera == osv::Camera::camera01Slave ? 0 : 1;
    packet.sample.data.assign(16U + static_cast<std::size_t>(index),
                              static_cast<std::uint8_t>(index & 0xFF));
    packet.sample.presentationTime = tick(index * 1001, clocks::presentation);
    packet.sample.decodeTime = tick(index * 1001, clocks::decode);
    packet.sample.duration = tick(1001, clocks::presentation);
    packet.sample.keyframe = index == 0;
    if (index == 0) {
        packet.sample.decoderConfigurationRecord =
            std::vector<std::uint8_t>{1U, 2U, 3U};
    }
    return packet;
}

osv::OpaquePacket makeOpaque(std::int32_t streamIndex, std::uint8_t fill) {
    osv::OpaquePacket packet;
    packet.streamIndex = streamIndex;
    packet.data.assign(8U, fill);
    return packet;
}

// —— 三个替身 ——

class FakeSource final : public ClipPacketSource {
public:
    std::deque<osv::DemuxedPacket> packets;
    osv::DemuxInfo demuxInfo;
    // 读到第几个 packet 时如实失败。0 表示不失败。
    std::size_t failAt = 0;
    std::size_t reads = 0;

    const osv::DemuxInfo& info() const override { return demuxInfo; }

    Result<std::optional<osv::DemuxedPacket>> readPacket() override {
        ++reads;
        if (failAt != 0U && reads == failAt) {
            return makeError(domain::runtime, ErrorCode::ioError, "读不动了");
        }
        if (packets.empty()) return std::optional<osv::DemuxedPacket>{};
        osv::DemuxedPacket packet = std::move(packets.front());
        packets.pop_front();
        return std::optional<osv::DemuxedPacket>{std::move(packet)};
    }
};

class FakeSession final : public ClipSessionPort {
public:
    bool concurrentInput = false;
    std::mutex mutex;
    bool supportsConcurrentInput() const override { return concurrentInput; }
    bool decodes = true;
    bool encodes = true;
    // 每收到这么多个提交才吐一个样本。1 表示一进一出。
    std::size_t framesPerSample = 2U;
    // 在途上限。达到之后 submit 返回 wouldBlock，直到有样本被取走。
    std::size_t capacity = 3U;
    // 提交多少个之后就永远不再吐样本（模拟卡死的 provider）。0 表示不卡。
    std::size_t stallAfter = 0;
    // 一个字都不吐、也一个都不收（彻底卡死）。
    bool refuseEverything = false;
    // **每隔一次轮询才吐一个**（模拟重排序窗口）。配上 capacity=1，`submit` 才
    // 真的会返回 wouldBlock——第一版没有这一项，于是 drain 每轮都把在途清零，
    // 满载从来没发生过，"把 wouldBlock 当错误"那个变异一次都没红。
    bool emitEveryOtherPoll = false;
    std::size_t polls = 0;
    bool progressBeforeSample = false;
    std::uint64_t committed = 0;
    mutable std::size_t progressQueries = 0;
    std::uint64_t committedCount() const noexcept override {
        ++progressQueries;
        return committed;
    }

    std::vector<CameraID> submittedCameras;
    std::deque<EncodedSample> ready;
    std::size_t inFlight = 0;
    std::size_t submitted = 0;
    bool finished = false;
    std::size_t finishedWithInFlight = 0;

    bool decodesInput() const override { return decodes; }
    bool encodesOutput() const override { return encodes; }

    Status submit(CameraID camera, EncodedSample sample) override {
        std::lock_guard lock(mutex);
        if (finished) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "finish 之后还在提交");
        }
        if (refuseEverything || inFlight >= capacity) {
            return makeError(domain::runtime, ErrorCode::wouldBlock, "满载");
        }
        submittedCameras.push_back(camera);
        ++submitted;
        ++inFlight;
        // 两路各交一份才算一帧，所以这里按提交数攒。
        if (!(stallAfter != 0U && submitted > stallAfter) &&
            submitted % framesPerSample == 0U) {
            EncodedSample out;
            out.data = std::move(sample.data);
            out.presentationTime = sample.presentationTime;
            out.decodeTime = sample.decodeTime;
            out.duration = sample.duration;
            out.keyframe = ready.empty();
            if (ready.empty()) {
                out.decoderConfiguration =
                    std::vector<std::uint8_t>{9U, 9U, 9U};
            }
            ready.push_back(std::move(out));
        }
        return success();
    }

    Result<std::optional<EncodedSample>> tryReceiveSample() override {
        std::lock_guard lock(mutex);
        // Empty polls depend on thread scheduling; alternate only once there
        // is pending output so the delayed-sample scenario is deterministic.
        if (!concurrentInput || !progressBeforeSample || !ready.empty()) ++polls;
        if (emitEveryOtherPoll && polls % 2U == 1U) {
            if (progressBeforeSample && !ready.empty()) ++committed;
            return std::optional<EncodedSample>{};
        }
        if (ready.empty()) return std::optional<EncodedSample>{};
        EncodedSample sample = std::move(ready.front());
        ready.pop_front();
        if (inFlight >= framesPerSample) {
            inFlight -= framesPerSample;
        } else {
            inFlight = 0;
        }
        return std::optional<EncodedSample>{std::move(sample)};
    }

    Status finish() override {
        std::lock_guard lock(mutex);
        if (concurrentInput) {
            inFlight = 0; // all test samples already queued
            emitEveryOtherPoll = false;
        }
        finished = true;
        finishedWithInFlight = inFlight;
        // 排空在途：把攒着的那些吐出来。真会话在 finish 里做的就是这件事。
        while (inFlight != 0U) {
            EncodedSample out;
            out.data.assign(4U, 0xABU);
            out.presentationTime = tick(999999, clocks::presentation);
            out.decodeTime = tick(999999, clocks::decode);
            out.duration = tick(1001, clocks::presentation);
            ready.push_back(std::move(out));
            inFlight = inFlight > framesPerSample ? inFlight - framesPerSample : 0U;
        }
        return success();
    }
};

class FakeSink final : public ClipSampleSink {
public:
    // 写第几个样本时失败。0 表示不失败。
    std::size_t failSampleAt = 0;
    std::vector<std::size_t> sampleSizes;
    std::vector<std::int32_t> audioOrder;
    // 记下每个音频包是在第几个视频样本之后写的——**音频不能攒到最后**。
    std::vector<std::size_t> audioAfterSamples;
    bool finished = false;

    Status writeSample(mp4::VideoSample sample) override {
        if (failSampleAt != 0U && sampleSizes.size() + 1U == failSampleAt) {
            return makeError(domain::runtime, ErrorCode::ioError, "写不动了");
        }
        if (finished) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "finish 之后还在写样本");
        }
        sampleSizes.push_back(sample.data.size());
        return success();
    }

    Status writeAudioPacket(const osv::OpaquePacket& packet) override {
        if (finished) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "finish 之后还在写音频");
        }
        audioOrder.push_back(packet.streamIndex);
        audioAfterSamples.push_back(sampleSizes.size());
        return success();
    }

    Status finish() override {
        finished = true;
        return success();
    }
};

ClipTransportOptions makeOptions() {
    ClipTransportOptions options;
    options.outputPath = "/tmp/not-actually-written.mp4";
    options.width = 3840;
    options.height = 1920;
    options.masterCamera = CameraID{1};
    options.slaveCamera = CameraID{2};
    return options;
}

}  // namespace

int main() {
    std::printf("片段搬运：OSV → 会话 → MP4\n");

    const std::vector<std::int32_t> audioIndices{7};

    // ---- 正常一趟 ----
    {
        FakeSource source;
        // 两路交替，外加中途的音频与两个要丢掉的 opaque 流。
        for (std::int64_t index = 0; index < 6; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
            source.packets.push_back(makeVideo(osv::Camera::camera00Master, index));
            if (index == 1) source.packets.push_back(makeOpaque(7, 0xAAU));
            if (index == 2) source.packets.push_back(makeOpaque(9, 0xBBU));
        }
        FakeSession session;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(report.hasValue(),
              "一趟搬完" +
                  (report ? std::string() : "：" + report.error().message()));
        if (report) {
            check(report.value().videoPacketsIn == 12U, "读进了 12 个视频包");
            check(report.value().audioPacketsIn == 1U, "透传了 1 个音频包");
            check(report.value().droppedOpaquePackets == 1U,
                  "丢掉的 opaque 包被计数了");
            check(report.value().samplesOut == 6U, "写出了 6 个样本");
            check(session.finished, "会话收到了 finish");
            check(sink.finished, "封装器收到了 finish");
            check(session.submittedCameras.size() == 12U, "12 次提交");
            // 两路相机号不能接反：OSV 第一路是 slave。
            check(session.submittedCameras[0] == CameraID{2} &&
                      session.submittedCameras[1] == CameraID{1},
                  "第一路是 slave、第二路是 master");
            // **音频不能攒到最后。** 它出现在第 3 个视频包之后，所以它写下去的
            // 时候已经有样本写过了，但远不到全部 6 个。
            check(sink.audioOrder.size() == 1U && sink.audioOrder[0] == 7,
                  "音频按原 stream index 透传");
            check(!sink.audioAfterSamples.empty() &&
                      sink.audioAfterSamples[0] < 6U,
                  "音频在样本写完之前就写下去了");
            // 非空性：样本不是空的，而且大小各不相同（搬运没有把 payload 搞混）。
            bool varying = false;
            for (std::size_t size : sink.sampleSizes) {
                if (size != sink.sampleSizes[0]) varying = true;
                check(size != 0U, "样本不是空的");
            }
            check(varying, "样本大小各不相同（payload 没有被搞混）");
        }
    }

    // ---- 背压：在途上限只有 1，每一帧都要先排空才提交得进去 ----
    {
        FakeSource source;
        for (std::int64_t index = 0; index < 4; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
            source.packets.push_back(makeVideo(osv::Camera::camera00Master, index));
        }
        FakeSession session;
        session.capacity = 1U;
        session.framesPerSample = 1U;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(report.hasValue(),
              "满载也搬得完" +
                  (report ? std::string() : "：" + report.error().message()));
        if (report) {
            check(report.value().samplesOut == 8U, "满载也写出了 8 个样本");
            check(report.value().videoPacketsIn == 8U, "8 个视频包一个都没丢");
        }
    }

    // ---- 背压：submit 真的会满载 ----
    //
    // 在途上限 1 加上"每隔一次轮询才吐一个"，于是每隔一轮 `submit` 就会返回
    // wouldBlock，而那一个包必须**留着重试**，不能丢。
    {
        FakeSource source;
        for (std::int64_t index = 0; index < 5; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
            source.packets.push_back(makeVideo(osv::Camera::camera00Master, index));
        }
        FakeSession session;
        session.capacity = 1U;
        session.framesPerSample = 1U;
        session.emitEveryOtherPoll = true;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(report.hasValue(),
              "满载重试也搬得完" +
                  (report ? std::string() : "：" + report.error().message()));
        if (report) {
            // **非空性**：这一段必须真的撞上过背压，否则它测的是另一回事。
            check(report.value().stalls == 0U,
                  "撞上的是满载重试，不是彻底卡死");
            check(session.submitted == 10U, "10 个包一个都没丢，也没重复提交");
            check(report.value().samplesOut == 10U, "10 个样本都写出去了");
            check(sink.sampleSizes.size() == 10U, "封装器收到 10 个样本");
        }
    }

    // ---- 卡住要报错 ----
    {
        FakeSource source;
        for (std::int64_t index = 0; index < 20; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
        }
        FakeSession session;
        session.refuseEverything = true;
        FakeSink sink;
        ClipTransportOptions options = makeOptions();
        options.maxStallRounds = 8U;
        auto report = transportClip(source, session, sink, audioIndices, options);
        check(!report, "彻底卡死时报错");
        if (!report) {
            check(report.error().code() == ErrorCode::wouldBlock,
                  "卡死的错误码是 wouldBlock");
        }
        check(!sink.finished, "卡死时不把文件收尾");
    }

    // ---- 攒够一批才吐样本，而且 finish 之后还剩几个要取干 ----
    {
        FakeSource source;
        for (std::int64_t index = 0; index < 5; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
            source.packets.push_back(makeVideo(osv::Camera::camera00Master, index));
        }
        FakeSession session;
        // 4 个提交才出一个样本，于是 10 个提交结束时在途还剩 2 个。
        session.framesPerSample = 4U;
        session.capacity = 16U;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(report.hasValue(), "攒批也搬得完");
        if (report) {
            check(session.finishedWithInFlight != 0U,
                  "finish 的时候确实还有在途（这条断言不是空的）");
            // finish 之后 FakeSession 会把在途的吐出来，搬运必须把它们取干。
            check(report.value().samplesOut > 2U,
                  "finish 之后的样本也被取干了");
            check(sink.finished, "封装器最后收尾");
        }
    }

    // ---- 会话形态不对：在读第一个 packet 之前就拒 ----
    {
        FakeSource source;
        source.packets.push_back(makeVideo(osv::Camera::camera01Slave, 0));
        FakeSession session;
        session.decodes = false;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(!report, "不从解码开始的会话被拒");
        check(source.reads == 0U, "一个 packet 都没读就拒了");

        FakeSession noEncode;
        noEncode.encodes = false;
        FakeSource source2;
        source2.packets.push_back(makeVideo(osv::Camera::camera01Slave, 0));
        FakeSink sink2;
        check(!transportClip(source2, noEncode, sink2, audioIndices,
                             makeOptions()),
              "不以编码结束的会话被拒");
    }

    // ---- 两端的失败都要如实传出去 ----
    {
        FakeSource source;
        for (std::int64_t index = 0; index < 4; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
        }
        source.failAt = 3U;
        FakeSession session;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(!report, "读失败被传出去");
        check(!sink.finished, "读失败时不收尾");
    }
    {
        FakeSource source;
        for (std::int64_t index = 0; index < 6; ++index) {
            source.packets.push_back(makeVideo(osv::Camera::camera01Slave, index));
            source.packets.push_back(makeVideo(osv::Camera::camera00Master, index));
        }
        FakeSession session;
        FakeSink sink;
        sink.failSampleAt = 2U;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(!report, "写失败被传出去");
        check(!sink.finished, "写失败时不收尾");
    }

    // ---- 只有音频、没有视频：也要收尾 ----
    //
    // 空片段是合法输入。第一版在 `while (!eof || pending)` 之外没有任何东西，
    // 空输入会直接落到收尾，这一条就是钉住它。
    {
        FakeSource source;
        source.packets.push_back(makeOpaque(7, 0xCCU));
        FakeSession session;
        FakeSink sink;
        auto report = transportClip(source, session, sink, audioIndices,
                                    makeOptions());
        check(report.hasValue(), "只有音频也搬得完");
        if (report) {
            check(report.value().audioPacketsIn == 1U &&
                      report.value().videoPacketsIn == 0U &&
                      report.value().samplesOut == 0U,
                  "只有音频时的计数");
            check(session.finished && sink.finished, "两端都收了尾");
        }
    }

    for (int scenario = 0; scenario < 6; ++scenario) {
        FakeSource source;
        for (int index = 0; index < 100; ++index) {
            source.packets.push_back(makeVideo(index % 2 ? osv::Camera::camera00Master
                                                        : osv::Camera::camera01Slave, index));
            source.packets.push_back(makeOpaque(7, 0xCC));
        }
        FakeSession session;
        session.concurrentInput = true;
        session.framesPerSample = 1;
        session.capacity = 2;
        FakeSink sink;
        auto options = makeOptions();
        if (scenario == 1) source.failAt = 10;
        if (scenario == 2) sink.failSampleAt = 1;
        if (scenario == 3) { session.refuseEverything = true; options.maxStallRounds = 3; }
        if (scenario == 4 || scenario == 5) {
            session.emitEveryOtherPoll = true;
            session.progressBeforeSample = true;
        }
        // Exercise frequent full/available transitions with only one slot,
        // including progress that precedes the encoded output sample.
        if (scenario == 5) session.capacity = 1;
        auto result = transportClip(source, session, sink, audioIndices, options);
        if (scenario == 0 || scenario == 4 || scenario == 5) {
            check(result.hasValue(), "并行输入与输出完成");
            if (result) {
                check(result.value().videoPacketsIn == 100 && result.value().samplesOut == 100,
                      "有界并行输入不丢包、不重交");
                check(result.value().audioPacketsIn == 100 && sink.audioOrder.size() == 100,
                      "音视频串行访问同一封装器");
            }
            for (std::size_t index = 0; index < sink.sampleSizes.size(); ++index)
                check(sink.sampleSizes[index] == 16 + index, "并行后样本保持输入顺序");
            if (scenario == 4 || scenario == 5)
                check(session.committed > 0 && session.progressQueries > 0,
                      "区分已完成拼接与尚未返回的编码样本");
        } else {
            check(!result, "并行读写故障与持续背压返回错误且线程退出");
            if (!result) check(result.error().code() == (scenario == 3 ? ErrorCode::wouldBlock : ErrorCode::ioError),
                               "并行故障保留原错误码");
            check(!sink.finished, "失败不发布成片");
        }
    }

    if (failures == 0) {
        std::printf("  背压、音频前缀、排干顺序与卡死保护都对上了\n");
    }
    return failures == 0 ? 0 : 1;
}
