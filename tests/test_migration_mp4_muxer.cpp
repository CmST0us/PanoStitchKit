// 迁移等价性对照：新的 mp4 容器插件与旧的 panostitchkit::HevcMp4Muxer。
//
// 对照方式是**端到端的**：用真实素材解复用出来的样本与音频包，分别喂给新旧两个
// 封装器，要求产出的两个 MP4 文件**逐字节相同**。
//
// 这比逐个字段比较更有力——封装器的输出是一个完整的容器，box 顺序、时间表、
// chunk 偏移、trailer 里的每一项都在结果里。只要有一处不同，SHA 就不同。
//
// 没有素材或没有 FFmpeg 时返回 77。

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <variant>
#include <vector>

#include "panostitchkit/hevc_mp4_muxer.hpp"
#include "panostitchkit/osv_demuxer.hpp"

#include "pano/containers/mp4/hevc_muxer.hpp"
#include "pano/containers/osv/demuxer.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::vector<std::uint8_t> readAll(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(file),
                                     std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL");
    if (material == nullptr) {
        std::printf("没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过。\n");
        return 77;
    }
    if (!panostitchkit::ffmpegHevcMp4MuxAvailable() ||
        !pano::containers::mp4::available() ||
        !panostitchkit::ffmpegOsvDemuxAvailable()) {
        std::printf("这个构建没有 FFmpeg 容器能力，跳过。\n");
        return 77;
    }

    // 素材只用旧的解复用器读一次：这条对照要验证的是**封装**，用同一份输入喂
    // 两个封装器才能把差异归到封装上。解复用本身由 migration_osv_demuxer 对照。
    auto opened = panostitchkit::OsvDemuxer::open(material);
    if (!opened) {
        std::printf("打开素材失败：%s\n", opened.status().message.c_str());
        return 77;
    }
    panostitchkit::OsvDemuxer& demuxer = *opened.value();
    const auto& info = demuxer.info();

    // 只取第一路相机与全部音轨。
    const auto& camera = info.camera_streams[0];
    std::vector<panostitchkit::OsvOpaqueStreamInfo> audioStreams;
    for (const auto& stream : info.opaque_streams) {
        if (stream.media_type == panostitchkit::OsvMediaType::audio) {
            audioStreams.push_back(stream);
        }
    }

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "pano_mp4_parity";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string legacyPath = (dir / "legacy.mp4").string();
    const std::string migratedPath = (dir / "migrated.mp4").string();

    panostitchkit::HevcMp4MuxerConfig legacyConfig;
    legacyConfig.output_path = legacyPath;
    legacyConfig.width = camera.width;
    legacyConfig.height = camera.height;
    legacyConfig.time_base = {camera.time_base.numerator,
                              camera.time_base.denominator};
    legacyConfig.frame_rate = {camera.average_frame_rate.numerator,
                               camera.average_frame_rate.denominator};
    legacyConfig.pixel_format = camera.pixel_format;
    legacyConfig.color = camera.color;

    pano::containers::mp4::MuxerConfig migratedConfig;
    migratedConfig.outputPath = migratedPath;
    migratedConfig.width = camera.width;
    migratedConfig.height = camera.height;
    migratedConfig.timeBase = {camera.time_base.numerator,
                               camera.time_base.denominator};
    migratedConfig.frameRate = {camera.average_frame_rate.numerator,
                                camera.average_frame_rate.denominator};
    migratedConfig.pixelRange =
        camera.pixel_format ==
                panostitchkit::VideoToolboxPixelFormat::p010_video_range
            ? pano::containers::osv::PixelRange::videoRange
            : pano::containers::osv::PixelRange::fullRange;
    migratedConfig.color = {pano::ColorSpec::Primaries::bt709,
                            pano::ColorSpec::Transfer::bt709,
                            pano::ColorSpec::Matrix::bt709,
                            pano::ColorSpec::Range::limited};

    std::vector<pano::containers::osv::OpaqueStreamInfo> migratedAudio;
    for (const auto& stream : audioStreams) {
        pano::containers::osv::OpaqueStreamInfo converted;
        converted.streamIndex = stream.stream_index;
        converted.mediaKind = pano::containers::osv::MediaKind::audio;
        converted.codecName = stream.codec_name;
        converted.codecTag = stream.codec_tag;
        converted.codecTagFourcc = stream.codec_tag_fourcc;
        converted.timeBase = {stream.time_base.numerator,
                              stream.time_base.denominator};
        converted.codecExtradata = stream.codec_extradata;
        converted.width = stream.width;
        converted.height = stream.height;
        converted.sampleRate = stream.sample_rate;
        converted.channelCount = stream.channel_count;
        migratedAudio.push_back(converted);
    }

    auto legacyMuxer = audioStreams.empty()
        ? panostitchkit::HevcMp4Muxer::create(legacyConfig)
        : panostitchkit::HevcMp4Muxer::create(legacyConfig, audioStreams);
    auto migratedMuxer = migratedAudio.empty()
        ? pano::containers::mp4::HevcMuxer::create(migratedConfig)
        : pano::containers::mp4::HevcMuxer::create(migratedConfig, migratedAudio);
    check(legacyMuxer.ok() == migratedMuxer.operator bool(), "创建的成败判断一致");
    if (!legacyMuxer.ok() || !migratedMuxer) {
        if (!legacyMuxer.ok()) {
            std::printf("旧封装器创建失败：%s\n",
                        legacyMuxer.status().message.c_str());
        }
        return failures == 0 ? 77 : 1;
    }

    unsigned videoSamples = 0;
    unsigned audioPackets = 0;
    bool aborted = false;
    for (unsigned index = 0; index < 4000U && !aborted; ++index) {
        auto next = demuxer.readPacket();
        if (!next) break;
        if (!next.value().has_value()) break;
        if (const auto* video =
                std::get_if<panostitchkit::OsvCameraVideoPacket>(&*next.value())) {
            if (video->camera != camera.camera) continue;
            const panostitchkit::Status legacyStatus =
                legacyMuxer.value()->writeSample(video->sample);

            pano::containers::mp4::VideoSample migratedSample;
            migratedSample.data = video->sample.data;
            migratedSample.presentationTime = pano::MediaTime::makeUnchecked(
                video->sample.pts.value, video->sample.pts.timescale,
                pano::clocks::presentation);
            migratedSample.decodeTime = pano::MediaTime::makeUnchecked(
                video->sample.dts.value, video->sample.dts.timescale,
                pano::clocks::decode);
            migratedSample.duration = pano::MediaTime::makeUnchecked(
                video->sample.duration.value, video->sample.duration.timescale,
                pano::clocks::presentation);
            migratedSample.keyframe = video->sample.keyframe;
            if (video->sample.parameter_sets.has_value()) {
                pano::containers::hevc::ParameterSets sets;
                sets.vps = video->sample.parameter_sets->vps;
                sets.sps = video->sample.parameter_sets->sps;
                sets.pps = video->sample.parameter_sets->pps;
                sets.nalLengthSize = video->sample.parameter_sets->nal_length_size;
                migratedSample.parameterSets = sets;
            }
            migratedSample.decoderConfigurationRecord =
                video->sample.decoder_configuration_record;
            const pano::Status migratedStatus =
                migratedMuxer.value()->writeSample(migratedSample);
            if (legacyStatus.ok() != migratedStatus.operator bool()) {
                check(false, "样本 " + std::to_string(index) + "：写入成败判断不一致");
                aborted = true;
                break;
            }
            if (!legacyStatus.ok()) {
                aborted = true;
                break;
            }
            ++videoSamples;
        } else if (const auto* opaque = std::get_if<panostitchkit::OsvOpaquePacket>(
                       &*next.value())) {
            bool isAudio = false;
            for (const auto& stream : audioStreams) {
                if (stream.stream_index == opaque->stream_index) isAudio = true;
            }
            if (!isAudio) continue;
            const panostitchkit::Status legacyStatus =
                legacyMuxer.value()->writeAudioPacket(*opaque);

            pano::containers::osv::OpaquePacket converted;
            converted.streamIndex = opaque->stream_index;
            converted.originalTiming.timeBase = {
                opaque->original_timing.time_base.numerator,
                opaque->original_timing.time_base.denominator};
            converted.originalTiming.presentationTicks = opaque->original_timing.pts;
            converted.originalTiming.decodeTicks = opaque->original_timing.dts;
            converted.originalTiming.durationTicks = opaque->original_timing.duration;
            converted.data = opaque->data;
            for (const auto& side : opaque->side_data) {
                converted.sideData.push_back({side.type, side.data});
            }
            converted.keyframe = opaque->keyframe;
            converted.corrupt = opaque->corrupt;
            converted.discard = opaque->discard;
            const pano::Status migratedStatus =
                migratedMuxer.value()->writeAudioPacket(converted);
            if (legacyStatus.ok() != migratedStatus.operator bool()) {
                check(false, "音频包 " + std::to_string(index) +
                                 "：写入成败判断不一致");
                aborted = true;
                break;
            }
            if (!legacyStatus.ok()) {
                aborted = true;
                break;
            }
            ++audioPackets;
        }
    }

    const panostitchkit::Status legacyFinish = legacyMuxer.value()->finish();
    const pano::Status migratedFinish = migratedMuxer.value()->finish();
    check(legacyFinish.ok() == migratedFinish.operator bool(),
          "finish 的成败判断一致");
    if (!legacyFinish.ok()) {
        std::printf("旧封装器 finish 失败：%s\n", legacyFinish.message.c_str());
        std::filesystem::remove_all(dir);
        return failures == 0 ? 1 : 1;
    }

    check(legacyMuxer.value()->sampleCount() ==
              migratedMuxer.value()->sampleCount(),
          "样本计数一致");
    check(legacyMuxer.value()->audioSampleCount() ==
              migratedMuxer.value()->audioSampleCount(),
          "音频计数一致");

    const std::vector<std::uint8_t> legacyBytes = readAll(legacyPath);
    const std::vector<std::uint8_t> migratedBytes = readAll(migratedPath);
    check(!legacyBytes.empty(), "旧封装器产出了非空文件");
    check(legacyBytes.size() == migratedBytes.size(), "两个 MP4 长度一致");
    const bool identical = legacyBytes == migratedBytes;
    check(identical, "两个 MP4 逐字节相同");
    if (!identical && legacyBytes.size() == migratedBytes.size()) {
        for (std::size_t at = 0; at < legacyBytes.size(); ++at) {
            if (legacyBytes[at] != migratedBytes[at]) {
                std::printf("      首个不同字节在偏移 %zu：旧=0x%02x 新=0x%02x\n",
                            at, legacyBytes[at], migratedBytes[at]);
                break;
            }
        }
    }
    // 样本必须真的写进去过，否则"两个空文件相同"是平凡的。
    check(videoSamples > 0, "写入了视频样本");
    std::printf("写入 %u 个视频样本、%u 个音频包，产出 %zu 字节\n",
                videoSamples, audioPackets, legacyBytes.size());

    std::filesystem::remove_all(dir);
    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
