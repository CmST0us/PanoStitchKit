#include "pano/assembly/clip_transport.hpp"

#include <utility>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <variant>

namespace pano::assembly {
namespace {

namespace osv = containers::osv;
namespace mp4 = containers::mp4;

bool isWouldBlock(const Status& status) {
    return !status && status.error().code() == ErrorCode::wouldBlock;
}

// `hevc::Sample`、`EncodedSample`、`mp4::VideoSample` 是三个近乎相同的结构，分属
// 三层。**不合并**：容器认识 hvcC 的字节，契约层只认识"不透明配置"，而封装器还要
// 解析出的参数集。搬运这一层的工作就是在它们之间转，而转换写在这里、只写一次。
EncodedSample toEncodedSample(const osv::VideoSample& sample) {
    EncodedSample out;
    out.data = sample.data;
    out.presentationTime = sample.presentationTime;
    out.decodeTime = sample.decodeTime;
    out.duration = sample.duration;
    out.keyframe = sample.keyframe;
    out.decoderConfiguration = sample.decoderConfigurationRecord;
    return out;
}

mp4::VideoSample toMuxerSample(EncodedSample&& sample) {
    mp4::VideoSample out;
    out.data = std::move(sample.data);
    out.presentationTime = sample.presentationTime;
    out.decodeTime = sample.decodeTime;
    out.duration = sample.duration;
    out.keyframe = sample.keyframe;
    // 参数集留空：封装器只在首帧要求完整 hvcC，而编码器给的就是 hvcC 字节。
    // 这里**不去解析它**——解析出来再交一遍等于给同一件事留两份可以分叉的事实。
    out.decoderConfigurationRecord = std::move(sample.decoderConfiguration);
    return out;
}

Error transportError(std::string what) {
    return makeError(domain::runtime, ErrorCode::invalidArgument,
                     std::move(what));
}

// Reading and intake must continue while the output thread stitches, otherwise
// merely moving decode to a worker empties its queue during every frame.
Result<ClipTransportReport> transportPipelined(
    ClipPacketSource& source, ClipSessionPort& session, ClipSampleSink& sink,
    const std::vector<std::int32_t>& audioIndices, const ClipTransportOptions& options) {
    ClipTransportReport report;
    std::mutex sinkMutex;
    std::atomic<bool> stop{false}, done{false};
    std::mutex progressMutex;
    std::condition_variable progressChanged;
    std::uint64_t progressGeneration = 0;
    std::optional<Error> inputError; // published by done's release/acquire
    struct InputThread {
        std::atomic<bool>& stop;
        std::mutex& mutex;
        std::condition_variable& changed;
        std::thread worker;
        ~InputThread() {
            { std::lock_guard lock(mutex); stop = true; }
            changed.notify_one();
            if (worker.joinable()) worker.join();
        }
    } input{stop, progressMutex, progressChanged, std::thread{[&] {
        auto feed = [&]() -> Status {
            while (!stop) {
                if (options.maxFramePairs && report.videoPacketsIn >= options.maxFramePairs * 2U)
                    break;
                auto packet = source.readPacket();
                if (!packet) return std::move(packet).error();
                if (!packet.value()) break;
                if (auto* video = std::get_if<osv::CameraVideoPacket>(&*packet.value())) {
                    ++report.videoPacketsIn;
                    const auto camera = video->camera == osv::Camera::camera00Master
                        ? options.masterCamera : options.slaveCamera;
                    std::size_t stalls = 0;
                    while (!stop) {
                        // Snapshot before submit: progress between rejection and
                        // waiting must not be lost. Never hold this mutex across
                        // session calls (the consumer can be inside receive).
                        std::uint64_t observed;
                        { std::lock_guard lock(progressMutex); observed = progressGeneration; }
                        auto status = session.submit(camera, toEncodedSample(video->sample));
                        if (status) break;
                        if (!isWouldBlock(status)) return status;
                        ++report.stalls;
                        if (options.maxStallRounds && ++stalls > options.maxStallRounds)
                            return makeError(domain::runtime, ErrorCode::wouldBlock,
                                             "流水线输入持续满载，导出无法推进");
                        std::unique_lock lock(progressMutex);
                        progressChanged.wait_for(lock, std::chrono::milliseconds(10), [&] {
                            return stop || progressGeneration != observed;
                        });
                    }
                } else {
                    const auto& opaque = std::get<osv::OpaquePacket>(*packet.value());
                    bool audio = false;
                    for (auto index : audioIndices) if (index == opaque.streamIndex) audio = true;
                    if (audio) {
                        std::lock_guard lock(sinkMutex);
                        if (auto status = sink.writeAudioPacket(opaque); !status) return status;
                        ++report.audioPacketsIn;
                    } else ++report.droppedOpaquePackets;
                }
            }
            return success();
        };
        auto status = [&]() -> Status {
            try { return feed(); }
            catch (const std::exception& error) {
                return makeError(domain::runtime, ErrorCode::internalError, error.what());
            }
            catch (...) {
                return makeError(domain::runtime, ErrorCode::internalError, "输入工作线程异常");
            }
        }();
        if (!status) inputError = status.error();
        done = true;
    }}};
    auto receive = [&]() -> Result<bool> {
        auto sample = session.tryReceiveSample();
        if (!sample) return std::move(sample).error();
        if (!sample.value()) return false;
        {
            std::lock_guard lock(sinkMutex);
            if (auto status = sink.writeSample(toMuxerSample(std::move(*sample.value()))); !status)
                return std::move(status).error();
        }
        ++report.samplesOut;
        if (options.progress) options.progress(report.samplesOut);
        return true;
    };
    while (!done) {
        const auto committedBefore = session.committedCount();
        auto moved = receive();
        if (!moved) return std::move(moved).error();
        if (moved.value() || session.committedCount() != committedBefore) {
            { std::lock_guard lock(progressMutex); ++progressGeneration; }
            progressChanged.notify_one();
        } else
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    input.worker.join();
    if (inputError) return *inputError;
    if (auto status = session.finish(); !status) return std::move(status).error();
    for (;;) {
        auto moved = receive();
        if (!moved) return std::move(moved).error();
        if (!moved.value()) break;
    }
    if (auto status = sink.finish(); !status) return std::move(status).error();
    return report;
}

}  // namespace

Result<ClipTransportReport> transportClip(
    ClipPacketSource& source, ClipSessionPort& session, ClipSampleSink& sink,
    const std::vector<std::int32_t>& audioStreamIndices,
    const ClipTransportOptions& options) {
    if (!session.decodesInput() || !session.encodesOutput()) {
        // 计划决定这件事，所以它在第一个 packet 之前就能说清。
        return transportError("搬运需要一条从解码开始、到编码结束的会话")
            .with("decodesInput", session.decodesInput() ? "yes" : "no")
            .with("encodesOutput", session.encodesOutput() ? "yes" : "no");
    }

    if (session.supportsConcurrentInput())
        return transportPipelined(source, session, sink, audioStreamIndices, options);

    ClipTransportReport report;

    // 取走所有已就绪的样本。返回搬出去了几个——**0 与"出错"是两件事**，
    // 背压检测靠的正是这个计数。
    const auto drain = [&](std::size_t& moved) -> Status {
        moved = 0;
        for (;;) {
            auto sample = session.tryReceiveSample();
            // **"尚未就绪"是 nullopt，不是 wouldBlock 错误。** 这不是随手定的：
            // `PanoramaSession::tryReceiveSample` 就是这么做的，而在这里同时接受
            // 两种表示会多出一条永远走不到的分支——那种分支没人验得了。
            if (!sample) return std::move(sample).error();
            if (!sample.value().has_value()) return success();
            if (Status ok =
                    sink.writeSample(toMuxerSample(std::move(*sample.value())));
                !ok) {
                return ok;
            }
            ++moved;
            ++report.samplesOut;
            if (options.progress) options.progress(report.samplesOut);
        }
    };

    std::optional<osv::CameraVideoPacket> pending;
    std::size_t stallRounds = 0;
    bool eof = false;
    while (!eof || pending.has_value()) {
        if (!pending.has_value() && options.maxFramePairs != 0U &&
            report.videoPacketsIn >= options.maxFramePairs * 2U) {
            // 够了就不再读新包，但**照常排干**：停在这里的文件要是合法的。
            break;
        }
        if (!pending.has_value()) {
            auto packet = source.readPacket();
            if (!packet) return std::move(packet).error();
            if (!packet.value().has_value()) {
                eof = true;
                break;
            }
            if (auto* video =
                    std::get_if<osv::CameraVideoPacket>(&*packet.value())) {
                pending = std::move(*video);
                ++report.videoPacketsIn;
            } else {
                const auto& opaque =
                    std::get<osv::OpaquePacket>(*packet.value());
                bool isAudio = false;
                for (const std::int32_t index : audioStreamIndices) {
                    if (index == opaque.streamIndex) isAudio = true;
                }
                if (isAudio) {
                    // **音频立刻写。** 攒到最后会撞上封装器的前缀缓存上限。
                    if (Status ok = sink.writeAudioPacket(opaque); !ok) {
                        return std::move(ok).error();
                    }
                    ++report.audioPacketsIn;
                } else {
                    ++report.droppedOpaquePackets;
                }
                continue;
            }
        }

        const CameraID camera =
            pending->camera == osv::Camera::camera00Master
                ? options.masterCamera
                : options.slaveCamera;
        const Status submitted =
            session.submit(camera, toEncodedSample(pending->sample));
        if (submitted) {
            pending.reset();
        } else if (!isWouldBlock(submitted)) {
            Error failure = submitted.error();
            return std::move(failure).with("camera",
                                           std::to_string(camera.value()));
        }

        std::size_t moved = 0;
        if (Status ok = drain(moved); !ok) return std::move(ok).error();
        if (submitted || moved != 0U) {
            stallRounds = 0;
        } else {
            ++stallRounds;
            ++report.stalls;
            if (options.maxStallRounds != 0U &&
                stallRounds > options.maxStallRounds) {
                // 既提交不进去也取不出来。继续转下去只会安静地转到天荒地老。
                return makeError(domain::runtime, ErrorCode::wouldBlock,
                                 "搬运卡住了：既提交不进去也取不出样本")
                    .with("rounds", std::to_string(stallRounds))
                    .with("videoPacketsIn",
                          std::to_string(report.videoPacketsIn))
                    .with("samplesOut", std::to_string(report.samplesOut));
            }
        }
    }

    // 顺序：先告诉会话没有输入了，再把在途样本取干，最后封装器收尾。
    // 少了中间那步，结尾会少几帧，而文件本身合法。
    if (Status ok = session.finish(); !ok) return std::move(ok).error();
    std::size_t moved = 0;
    do {
        if (Status ok = drain(moved); !ok) return std::move(ok).error();
    } while (moved != 0U);
    if (Status ok = sink.finish(); !ok) return std::move(ok).error();
    return report;
}

namespace {

// 真家伙的三个适配。它们只转调，没有判断——判断全在上面那条搬运里。
class DemuxerSource final : public ClipPacketSource {
public:
    explicit DemuxerSource(osv::Demuxer& demuxer) : demuxer_(&demuxer) {}

    const osv::DemuxInfo& info() const override { return demuxer_->info(); }
    Result<std::optional<osv::DemuxedPacket>> readPacket() override {
        return demuxer_->readPacket();
    }

private:
    osv::Demuxer* demuxer_;
};

class SessionPort final : public ClipSessionPort {
public:
    explicit SessionPort(PanoramaSession& session) : session_(&session) {}

    bool decodesInput() const override { return session_->decodesInput(); }
    bool encodesOutput() const override { return session_->encodesOutput(); }
    bool supportsConcurrentInput() const override { return session_->decodePipelineEnabled(); }
    Status submit(CameraID camera, EncodedSample sample) override {
        return session_->submit(camera, std::move(sample));
    }
    Result<std::optional<EncodedSample>> tryReceiveSample() override {
        return session_->tryReceiveSample();
    }
    std::uint64_t committedCount() const noexcept override {
        return session_->committedCount();
    }
    Status finish() override { return session_->finish(); }

private:
    PanoramaSession* session_;
};

class MuxerSink final : public ClipSampleSink {
public:
    explicit MuxerSink(std::unique_ptr<mp4::HevcMuxer> muxer)
        : muxer_(std::move(muxer)) {}

    Status writeSample(mp4::VideoSample sample) override {
        return muxer_->writeSample(sample);
    }
    Status writeAudioPacket(const osv::OpaquePacket& packet) override {
        return muxer_->writeAudioPacket(packet);
    }
    Status finish() override { return muxer_->finish(); }

private:
    std::unique_ptr<mp4::HevcMuxer> muxer_;
};

}  // namespace

Result<ClipTransportReport> transportClip(
    osv::Demuxer& demuxer, PanoramaSession& session,
    const ClipTransportOptions& options) {
    if (options.outputPath.empty()) {
        return transportError("没有给输出路径");
    }
    if (options.width == 0U || options.height == 0U) {
        return transportError("输出尺寸为空");
    }

    const osv::DemuxInfo& info = demuxer.info();
    const osv::CameraStreamInfo& first = info.cameraStreams[0];

    mp4::MuxerConfig config;
    config.outputPath = options.outputPath;
    config.overwriteExisting = options.overwriteExisting;
    config.width = options.width;
    config.height = options.height;
    // 时基与帧率沿用源：这条链不改时间轴。改了不会报错，画面会变速。
    config.timeBase =
        mp4::Rational{first.timeBase.numerator, first.timeBase.denominator};
    config.frameRate = mp4::Rational{first.rFrameRate.numerator,
                                     first.rFrameRate.denominator};
    config.pixelRange = first.pixelRange;
    config.color = options.color.value_or(first.color);
    // 输出的档次由调用方给，见 `ClipTransportOptions::streamFormat`。
    config.streamFormat = options.streamFormat;

    // 音频原样复用；其余 opaque 流（djmd、dbgi、预览 MJPEG）封装器不收。
    std::vector<osv::OpaqueStreamInfo> audioStreams;
    std::vector<std::int32_t> audioIndices;
    for (const osv::OpaqueStreamInfo& stream : info.opaqueStreams) {
        if (stream.mediaKind != osv::MediaKind::audio) continue;
        // **截断导出不带音轨。** 音频包在容器里排在视频之后，只搬前几帧就一个都
        // 读不到；而声明了却一个包都没有的轨道是坏文件，封装器如实拒绝
        // （"声明的 AAC 音轨没有 packet"）。那条拒绝是对的——是这里不该声明它。
        if (options.maxFramePairs != 0U) continue;
        audioStreams.push_back(stream);
        audioIndices.push_back(stream.streamIndex);
    }
    auto created = audioStreams.empty()
        ? mp4::HevcMuxer::create(config)
        : mp4::HevcMuxer::create(config, audioStreams);
    if (!created) return std::move(created).error();

    DemuxerSource source{demuxer};
    SessionPort port{session};
    MuxerSink sink{std::move(created).value()};
    return transportClip(source, port, sink, audioIndices, options);
}

}  // namespace pano::assembly
