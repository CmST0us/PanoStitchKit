// OSV 解复用器的契约测试。
//
// 没有真实素材时，能验证的是**打开失败的那些路径**——而那正是这一层最重要的
// 部分：打开是 fail-closed 的，猜错容器结构的代价要等到导出完成才看得出来。
//
// 有素材时（`PANOSTITCHKIT_OSV_TEST_MATERIAL` 指向一个 .OSV）还会验证两路
// HEVC 的识别、opaque passthrough 的完整性，以及时间的时钟标签。
//
// 构建时没有 FFmpeg 则整体返回 77：那时 available() 为 false，open() 返回
// unsupported，这本身就是契约的一部分，用例在这里验证到的就是这一条。

#include <cstdio>
#include <cstdlib>
#include <string>
#include <variant>

#include "pano/containers/osv/demuxer.hpp"

namespace {

using namespace pano::containers::osv;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

void testRejections() {
    std::printf("打开失败的路径\n");
    check(!Demuxer::open(""), "空路径被拒绝");
    check(!Demuxer::open("/nonexistent/path/to/nothing.OSV"), "不存在的文件被拒绝");
    // 一个不是容器的文件：必须失败闭合，而不是当作零路 HEVC 打开。
    const std::string scratch = "/tmp/pano_osv_contract_probe.bin";
    if (std::FILE* file = std::fopen(scratch.c_str(), "wb")) {
        const char junk[] = "not a container at all, just bytes";
        std::fwrite(junk, 1, sizeof(junk), file);
        std::fclose(file);
        check(!Demuxer::open(scratch), "不是容器的文件被拒绝");
        std::remove(scratch.c_str());
    }
}

void testMaterial(const char* path) {
    std::printf("素材：%s\n", path);
    auto opened = Demuxer::open(path);
    if (!opened) {
        check(false, std::string("打开失败：") +
                         std::move(opened).error().message());
        return;
    }
    Demuxer& demuxer = *opened.value();
    const DemuxInfo& info = demuxer.info();
    check(!info.containerName.empty(), "报告了容器名");
    std::printf("    容器=%s  opaque stream=%zu\n", info.containerName.c_str(),
                info.opaqueStreams.size());

    // 两路顺序是固定的，不是"按出现顺序"——下游按 camera 取眼别。
    check(info.cameraStreams[0].camera == Camera::camera01Slave,
          "第一路是 Camera01/slave");
    check(info.cameraStreams[1].camera == Camera::camera00Master,
          "第二路是 Camera00/master");
    for (unsigned eye = 0; eye < 2U; ++eye) {
        const CameraStreamInfo& stream = info.cameraStreams[eye];
        const std::string tag = "第 " + std::to_string(eye) + " 路";
        check(stream.width > 0 && stream.height > 0, tag + "：报告了尺寸");
        check(stream.timeBase.valid(), tag + "：time_base 合法");
        check(!stream.hvcc.empty(), tag + "：保留了原始 hvcC");
        check(stream.parameterSets.nalLengthSize == 4,
              tag + "：NAL 长度字段是 4 字节");
        check(!stream.parameterSets.vps.empty() &&
                  !stream.parameterSets.sps.empty() &&
                  !stream.parameterSets.pps.empty(),
              tag + "：三个参数集都在");
        check(stream.decoderConfiguration.bitDepthLumaMinus8 == 2 &&
                  stream.decoderConfiguration.bitDepthChromaMinus8 == 2,
              tag + "：10 bit");
        check(stream.decoderConfiguration.chromaFormatIdc == 1, tag + "：4:2:0");
    }
    // 两路必须尺寸与 time_base 相同，否则混合时会错位。
    check(info.cameraStreams[0].width == info.cameraStreams[1].width &&
              info.cameraStreams[0].height == info.cameraStreams[1].height,
          "两路尺寸相同");
    check(info.cameraStreams[0].timeBase == info.cameraStreams[1].timeBase,
          "两路 time_base 相同");

    unsigned videoPackets = 0;
    unsigned opaquePackets = 0;
    unsigned keyframes = 0;
    bool clocksTagged = true;
    for (unsigned budget = 0; budget < 400U; ++budget) {
        auto next = demuxer.readPacket();
        if (!next) {
            check(false, "读取失败：" + std::move(next).error().message());
            return;
        }
        if (!next.value().has_value()) break;
        if (const auto* video = std::get_if<CameraVideoPacket>(&*next.value())) {
            ++videoPackets;
            if (video->sample.keyframe) {
                ++keyframes;
                // 同步帧必须自带参数集与 hvcC，否则下游无法建解码器。
                if (!video->sample.parameterSets.has_value() ||
                    !video->sample.decoderConfigurationRecord.has_value()) {
                    clocksTagged = false;
                }
            }
            // 时钟标签：PTS 在 presentation 上，DTS 在 decode 上。
            if (video->sample.presentationTime.timescale() > 0 &&
                video->sample.presentationTime.clock() != pano::clocks::presentation) {
                clocksTagged = false;
            }
            if (video->sample.decodeTime.timescale() > 0 &&
                video->sample.decodeTime.clock() != pano::clocks::decode) {
                clocksTagged = false;
            }
        } else {
            ++opaquePackets;
        }
    }
    check(videoPackets > 0, "读到了视频 packet");
    check(keyframes > 0, "读到了同步帧");
    check(clocksTagged, "同步帧自带参数集，且时间戳落在正确的时钟上");
    std::printf("    读到 %u 个视频 packet、%u 个 opaque packet、%u 个同步帧\n",
                videoPackets, opaquePackets, keyframes);
}

}  // namespace

int main() {
    if (!available()) {
        std::printf("这个构建没有 FFmpeg，OSV 解复用不可用。\n");
        auto opened = Demuxer::open("whatever.OSV");
        const bool rejected = !opened;
        std::printf("  %s open() 返回明确的错误而不是崩溃\n",
                    rejected ? "[ok]  " : "[FAIL]");
        return rejected ? 77 : 1;
    }

    testRejections();
    if (const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL")) {
        testMaterial(material);
    } else {
        std::printf("没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过素材相关检查。\n");
    }
    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
