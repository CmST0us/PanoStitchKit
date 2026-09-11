// 迁移等价性对照：新的 osv 容器插件与旧的 panostitchkit::OsvDemuxer。
//
// 两边打开同一份素材，逐个 packet 对比：stream 归属、原始 tick、side data、
// payload 字节、同步帧的参数集与 hvcC，以及换算后的样本时间。
//
// 时间这一项要说清：新实现用带时钟标签的 `pano::MediaTime`，旧实现用无标签的
// `VideoCodecTime`。对照比的是 **value 与 timescale**——那是旧实现表达的全部
// 信息；ClockID 是新增的约束，旧实现里没有对应物，所以由契约测试单独验证。
//
// 没有素材时返回 77：这条对照的全部内容都是"两边读同一份文件"，没有文件就
// 无话可说。素材路径来自 PANOSTITCHKIT_OSV_TEST_MATERIAL。

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <variant>
#include <vector>

#include "panostitchkit/osv_demuxer.hpp"

#include "pano/containers/osv/demuxer.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

}  // namespace

int main() {
    const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL");
    if (material == nullptr) {
        std::printf("没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过。\n");
        return 77;
    }
    if (!panostitchkit::ffmpegOsvDemuxAvailable() ||
        !pano::containers::osv::available()) {
        std::printf("这个构建没有 FFmpeg OSV 解复用，跳过。\n");
        return 77;
    }

    auto legacyOpened = panostitchkit::OsvDemuxer::open(material);
    auto migratedOpened = pano::containers::osv::Demuxer::open(material);
    check(legacyOpened.ok() == migratedOpened.operator bool(),
          "打开的成败判断一致");
    if (!legacyOpened.ok() || !migratedOpened) {
        if (!legacyOpened.ok()) {
            std::printf("旧实现打开失败：%s\n", legacyOpened.status().message.c_str());
        }
        return failures == 0 ? 77 : 1;
    }
    panostitchkit::OsvDemuxer& legacy = *legacyOpened.value();
    pano::containers::osv::Demuxer& migrated = *migratedOpened.value();

    // ---- 容器信息 ----
    {
        const auto& a = legacy.info();
        const auto& b = migrated.info();
        check(a.container_name == b.containerName, "容器名一致");
        check(a.duration_microseconds == b.durationMicroseconds, "时长一致");
        check(a.opaque_streams.size() == b.opaqueStreams.size(),
              "opaque stream 数量一致");
        for (std::size_t index = 0;
             index < a.opaque_streams.size() && index < b.opaqueStreams.size();
             ++index) {
            const auto& x = a.opaque_streams[index];
            const auto& y = b.opaqueStreams[index];
            const std::string tag = "opaque stream " + std::to_string(index);
            check(x.stream_index == y.streamIndex, tag + "：index 一致");
            check(x.codec_name == y.codecName, tag + "：codec 名一致");
            check(x.codec_tag == y.codecTag, tag + "：codec tag 一致");
            check(x.codec_tag_fourcc == y.codecTagFourcc, tag + "：fourcc 一致");
            check(x.time_base.numerator == y.timeBase.numerator &&
                      x.time_base.denominator == y.timeBase.denominator,
                  tag + "：time_base 一致");
            check(x.codec_extradata == y.codecExtradata, tag + "：extradata 一致");
            check(x.width == y.width && x.height == y.height, tag + "：尺寸一致");
            check(x.sample_rate == y.sampleRate && x.channel_count == y.channelCount,
                  tag + "：音频参数一致");
        }
        for (unsigned eye = 0; eye < 2U; ++eye) {
            const auto& x = a.camera_streams[eye];
            const auto& y = b.cameraStreams[eye];
            const std::string tag = "camera " + std::to_string(eye);
            check(x.stream_index == y.streamIndex, tag + "：index 一致");
            check(x.camera_order == y.cameraOrder, tag + "：顺序一致");
            check(x.width == y.width && x.height == y.height, tag + "：尺寸一致");
            check(x.time_base.numerator == y.timeBase.numerator &&
                      x.time_base.denominator == y.timeBase.denominator,
                  tag + "：time_base 一致");
            check(x.r_frame_rate.numerator == y.rFrameRate.numerator &&
                      x.r_frame_rate.denominator == y.rFrameRate.denominator,
                  tag + "：r_frame_rate 一致");
            check(x.average_frame_rate.numerator == y.averageFrameRate.numerator &&
                      x.average_frame_rate.denominator ==
                          y.averageFrameRate.denominator,
                  tag + "：平均帧率一致");
            check(x.codec_tag == y.codecTag && x.codec_tag_fourcc == y.codecTagFourcc,
                  tag + "：codec tag 一致");
            check(x.hvcc == y.hvcc, tag + "：原始 hvcC 逐字节一致");
            check(x.parameter_sets.vps == y.parameterSets.vps &&
                      x.parameter_sets.sps == y.parameterSets.sps &&
                      x.parameter_sets.pps == y.parameterSets.pps &&
                      x.parameter_sets.nal_length_size ==
                          y.parameterSets.nalLengthSize,
                  tag + "：参数集一致");
            check(x.decoder_configuration.profile_idc ==
                          y.decoderConfiguration.profileIdc &&
                      x.decoder_configuration.level_idc ==
                          y.decoderConfiguration.levelIdc &&
                      x.decoder_configuration.chroma_format_idc ==
                          y.decoderConfiguration.chromaFormatIdc &&
                      x.decoder_configuration.bit_depth_luma_minus8 ==
                          y.decoderConfiguration.bitDepthLumaMinus8 &&
                      x.decoder_configuration.bit_depth_chroma_minus8 ==
                          y.decoderConfiguration.bitDepthChromaMinus8,
                  tag + "：解析出的 hvcC 字段一致");
            // 旧实现把 range 藏在 pixel_format 里，新实现用 pixelRange +
            // ColorSpec::Range 两处表达同一件事，这里核对它们没有分叉。
            const bool legacyVideoRange =
                x.pixel_format ==
                panostitchkit::VideoToolboxPixelFormat::p010_video_range;
            check(legacyVideoRange ==
                      (y.pixelRange ==
                       pano::containers::osv::PixelRange::videoRange),
                  tag + "：取值范围一致");
            check(legacyVideoRange ==
                      (y.color.range == pano::ColorSpec::Range::limited),
                  tag + "：ColorSpec 的 range 与 pixelRange 没有分叉");
        }
    }

    // ---- 逐 packet ----
    unsigned videoPackets = 0;
    unsigned opaquePackets = 0;
    unsigned keyframes = 0;
    // 哪些路径真的被走到了。素材决定这件事，而不是测试代码决定——不统计的话
    // "全部通过"会被读成"每条比较都验证过"，而空 vector 之间的比较是平凡的。
    unsigned packetsWithSideData = 0;
    unsigned packetsWithoutPts = 0;
    for (unsigned index = 0; index < 4000U; ++index) {
        auto legacyNext = legacy.readPacket();
        auto migratedNext = migrated.readPacket();
        check(legacyNext.ok() == migratedNext.operator bool(),
              "packet " + std::to_string(index) + "：读取成败一致");
        if (!legacyNext.ok() || !migratedNext) break;
        check(legacyNext.value().has_value() == migratedNext.value().has_value(),
              "packet " + std::to_string(index) + "：EOF 判断一致");
        if (!legacyNext.value().has_value() || !migratedNext.value().has_value()) {
            break;
        }
        const std::string tag = "packet " + std::to_string(index);

        const auto* legacyVideo = std::get_if<panostitchkit::OsvCameraVideoPacket>(
            &*legacyNext.value());
        const auto* migratedVideo =
            std::get_if<pano::containers::osv::CameraVideoPacket>(
                &*migratedNext.value());
        check((legacyVideo != nullptr) == (migratedVideo != nullptr),
              tag + "：是否为相机视频 packet 判断一致");
        if (legacyVideo != nullptr && migratedVideo != nullptr) {
            ++videoPackets;
            check(static_cast<int>(legacyVideo->camera) ==
                      static_cast<int>(migratedVideo->camera),
                  tag + "：眼别一致");
            check(legacyVideo->stream_index == migratedVideo->streamIndex,
                  tag + "：stream index 一致");
            check(legacyVideo->original_timing.pts ==
                          migratedVideo->originalTiming.presentationTicks &&
                      legacyVideo->original_timing.dts ==
                          migratedVideo->originalTiming.decodeTicks &&
                      legacyVideo->original_timing.duration ==
                          migratedVideo->originalTiming.durationTicks,
                  tag + "：原始 tick 一致");
            check(legacyVideo->sample.data == migratedVideo->sample.data,
                  tag + "：payload 逐字节一致");
            check(legacyVideo->sample.keyframe == migratedVideo->sample.keyframe,
                  tag + "：同步帧标记一致");
            // 时间只比 value 与 timescale——ClockID 是新增约束，旧实现没有。
            check(legacyVideo->sample.pts.value ==
                          migratedVideo->sample.presentationTime.value() &&
                      legacyVideo->sample.pts.timescale ==
                          migratedVideo->sample.presentationTime.timescale(),
                  tag + "：PTS 换算一致");
            check(legacyVideo->sample.dts.value ==
                          migratedVideo->sample.decodeTime.value() &&
                      legacyVideo->sample.dts.timescale ==
                          migratedVideo->sample.decodeTime.timescale(),
                  tag + "：DTS 换算一致");
            check(legacyVideo->sample.duration.value ==
                          migratedVideo->sample.duration.value() &&
                      legacyVideo->sample.duration.timescale ==
                          migratedVideo->sample.duration.timescale(),
                  tag + "：duration 换算一致");
            check(legacyVideo->sample.parameter_sets.has_value() ==
                      migratedVideo->sample.parameterSets.has_value(),
                  tag + "：参数集是否携带一致");
            if (legacyVideo->sample.keyframe) {
                ++keyframes;
                check(legacyVideo->sample.decoder_configuration_record ==
                          migratedVideo->sample.decoderConfigurationRecord,
                      tag + "：同步帧的 hvcC 一致");
            }
            if (!legacyVideo->side_data.empty() ||
                !migratedVideo->sideData.empty()) {
                ++packetsWithSideData;
            }
            if (!legacyVideo->original_timing.pts.has_value()) ++packetsWithoutPts;
            check(legacyVideo->side_data.size() == migratedVideo->sideData.size(),
                  tag + "：side data 数量一致");
            for (std::size_t at = 0; at < legacyVideo->side_data.size() &&
                                     at < migratedVideo->sideData.size();
                 ++at) {
                check(legacyVideo->side_data[at].type ==
                              migratedVideo->sideData[at].type &&
                          legacyVideo->side_data[at].data ==
                              migratedVideo->sideData[at].data,
                      tag + "：side data " + std::to_string(at) + " 一致");
            }
            continue;
        }

        const auto* legacyOpaque = std::get_if<panostitchkit::OsvOpaquePacket>(
            &*legacyNext.value());
        const auto* migratedOpaque =
            std::get_if<pano::containers::osv::OpaquePacket>(&*migratedNext.value());
        if (legacyOpaque != nullptr && migratedOpaque != nullptr) {
            ++opaquePackets;
            check(legacyOpaque->stream_index == migratedOpaque->streamIndex,
                  tag + "：opaque stream index 一致");
            check(legacyOpaque->data == migratedOpaque->data,
                  tag + "：opaque payload 逐字节一致");
            check(legacyOpaque->keyframe == migratedOpaque->keyframe &&
                      legacyOpaque->corrupt == migratedOpaque->corrupt &&
                      legacyOpaque->discard == migratedOpaque->discard,
                  tag + "：opaque 标记一致");
            check(legacyOpaque->original_timing.pts ==
                          migratedOpaque->originalTiming.presentationTicks &&
                      legacyOpaque->original_timing.dts ==
                          migratedOpaque->originalTiming.decodeTicks &&
                      legacyOpaque->original_timing.duration ==
                          migratedOpaque->originalTiming.durationTicks,
                  tag + "：opaque 原始 tick 一致");
            if (!legacyOpaque->side_data.empty() ||
                !migratedOpaque->sideData.empty()) {
                ++packetsWithSideData;
            }
            if (!legacyOpaque->original_timing.pts.has_value()) ++packetsWithoutPts;
            check(legacyOpaque->side_data.size() == migratedOpaque->sideData.size(),
                  tag + "：opaque side data 数量一致");
        }
    }

    // 两类 packet 都必须真的读到过，否则上面的比较全是在比"两边都 EOF"。
    check(videoPackets > 0, "读到了视频 packet");
    check(keyframes > 0, "读到了同步帧");

    if (failures == 0) {
        std::printf("容器信息一致；%u 个视频 packet（含 %u 个同步帧）与 %u 个 "
                    "opaque packet 逐字节一致\n",
                    videoPackets, keyframes, opaquePackets);
        // 明确说出哪几条没被走到。反向验证时"丢掉 side data 的拷贝"一处都不
        // 失败，就是因为这份素材里一个 side data 都没有——那不是测试的缺陷，
        // 但把它说成"已验证"就是了。
        std::printf("实际走到的路径：带 side data 的 packet %u 个%s；"
                    "缺 PTS 的 packet %u 个%s\n",
                    packetsWithSideData,
                    packetsWithSideData == 0 ? "（这条比较在本素材上是平凡的）" : "",
                    packetsWithoutPts,
                    packetsWithoutPts == 0 ? "（AV_NOPTS_VALUE 路径未被走到）" : "");
    } else {
        std::printf("\n共 %d 处不一致（只打印前 20 条）\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
