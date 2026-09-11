// 迁移等价性对照：新的 Rockchip MPP HEVC 解码器与旧的 MppHevcDecoder 在同一份
// 真实素材上产出逐位相同的帧。
//
// 这不是合成数据能替代的：解码器的输出取决于码流内容、参数集重发时机、缓冲池
// 深度与重排窗口，随便造一段字节只会得到"两边都失败"。所以素材由
// PANOSTITCHKIT_OSV_TEST_MATERIAL 给出，没有素材时整个用例跳过。
//
// 三种输出各比一遍：
//
//   hostP010     逐位比较两个平面。这是唯一能逐字节对照的一种。
//   nativeNv15   比描述（尺寸、跨度、存储高度、格式）。像素在 DMA-BUF 里，
//                两边拿到的是**同一块** MPP 缓冲的两次借用，比内容没有意义。
//   nativeAfbc   同上，另加 AFBC 专有的存储宽度与裁剪原点。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "panostitchkit/mpp_video_decoder.hpp"

#include "pano/containers/osv/demuxer.hpp"
#include "pano/platforms/rockchip/hevc_decoder.hpp"

namespace {

namespace osv = pano::containers::osv;
namespace rk = pano::platforms::rockchip;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

struct Sample {
    std::vector<std::uint8_t> data;
    std::int64_t pts = 0;
    std::int64_t duration = 0;
    std::int32_t timescale = 0;
    bool keyframe = false;
};

// 取 camera 0 的前若干个样本。两个解码器喂的是同一批字节。
struct Material {
    osv::CameraStreamInfo stream;
    std::vector<Sample> samples;
};

bool collect(const char* path, std::size_t wanted, Material& out) {
    auto opened = osv::Demuxer::open(path);
    if (!opened) {
        std::printf("打开素材失败：%s\n", std::move(opened).error().message().c_str());
        return false;
    }
    osv::Demuxer& demuxer = *opened.value();
    out.stream = demuxer.info().cameraStreams[0];
    while (out.samples.size() < wanted) {
        auto packet = demuxer.readPacket();
        if (!packet) {
            std::printf("读包失败：%s\n", std::move(packet).error().message().c_str());
            return false;
        }
        if (!packet.value().has_value()) break;  // 到头了
        const auto& any = packet.value().value();
        const auto* video = std::get_if<osv::CameraVideoPacket>(&any);
        if (video == nullptr || video->streamIndex != out.stream.streamIndex) continue;
        Sample sample;
        sample.data = video->sample.data;
        sample.pts = video->sample.presentationTime.value();
        sample.timescale = video->sample.presentationTime.timescale();
        sample.duration = video->sample.duration.value();
        sample.keyframe = video->sample.keyframe;
        out.samples.push_back(std::move(sample));
    }
    return !out.samples.empty();
}

panostitchkit::MppHevcDecoderConfig legacyConfig(const osv::CameraStreamInfo& stream,
                                                 bool nativeDmaBuf, bool afbc) {
    panostitchkit::MppHevcDecoderConfig config;
    config.parameter_sets.vps = stream.parameterSets.vps;
    config.parameter_sets.sps = stream.parameterSets.sps;
    config.parameter_sets.pps = stream.parameterSets.pps;
    config.parameter_sets.nal_length_size = stream.parameterSets.nalLengthSize;
    config.native_dma_buf = nativeDmaBuf;
    config.afbc = afbc;
    return config;
}

rk::HevcDecoderConfig migratedConfig(const osv::CameraStreamInfo& stream,
                                     rk::DecoderOutput output) {
    rk::HevcDecoderConfig config;
    config.parameterSets = stream.parameterSets;
    config.output = output;
    return config;
}

// 跑一遍旧解码器，返回它产出的全部帧。
bool runLegacy(const Material& material, bool nativeDmaBuf, bool afbc,
               std::vector<panostitchkit::DecodedVideoFrame>& frames) {
    auto created = panostitchkit::MppHevcDecoder::create(
        legacyConfig(material.stream, nativeDmaBuf, afbc));
    if (!created.ok()) {
        std::printf("旧解码器创建失败：%s\n", created.status().message.c_str());
        return false;
    }
    auto& decoder = *created.value();
    for (const auto& sample : material.samples) {
        panostitchkit::EncodedVideoSample encoded;
        encoded.data = sample.data;
        encoded.pts = {sample.pts, sample.timescale};
        encoded.duration = {sample.duration, sample.timescale};
        encoded.keyframe = sample.keyframe;
        if (auto status = decoder.decode(encoded, frames); !status.ok()) {
            std::printf("旧解码器提交失败：%s\n", status.message.c_str());
            return false;
        }
    }
    if (auto status = decoder.finish(frames); !status.ok()) {
        std::printf("旧解码器收尾失败：%s\n", status.message.c_str());
        return false;
    }
    return true;
}

bool runMigrated(const Material& material, rk::DecoderOutput output,
                 std::vector<rk::DecodedFrame>& frames) {
    auto created = rk::HevcDecoder::create(migratedConfig(material.stream, output));
    if (!created) {
        std::printf("新解码器创建失败：%s\n",
                    std::move(created).error().message().c_str());
        return false;
    }
    auto& decoder = *created.value();
    for (const auto& sample : material.samples) {
        const auto pts = pano::MediaTime::makeUnchecked(sample.pts, sample.timescale,
                                                        pano::clocks::presentation);
        const auto duration = pano::MediaTime::makeUnchecked(
            sample.duration, sample.timescale, pano::clocks::presentation);
        if (auto status = decoder.decode(sample.data, pts, duration, sample.keyframe,
                                         frames);
            !status) {
            std::printf("新解码器提交失败：%s\n",
                        std::move(status).error().message().c_str());
            return false;
        }
    }
    if (auto status = decoder.finish(frames); !status) {
        std::printf("新解码器收尾失败：%s\n",
                    std::move(status).error().message().c_str());
        return false;
    }
    return true;
}

void compareHost(const Material& material) {
    std::printf("host P010 输出\n");
    std::vector<panostitchkit::DecodedVideoFrame> before;
    std::vector<rk::DecodedFrame> after;
    if (!runLegacy(material, false, false, before)) {
        check(false, "旧解码器跑通");
        return;
    }
    if (!runMigrated(material, rk::DecoderOutput::hostP010, after)) {
        check(false, "新解码器跑通");
        return;
    }
    check(before.size() == after.size(), "产出的帧数一致");
    check(before.size() == material.samples.size(),
          "每个提交的 access unit 恰好产出一帧");
    const std::size_t count = std::min(before.size(), after.size());
    std::size_t comparedSamples = 0;
    std::size_t nonZero = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const auto& a = before[index];
        const auto& b = after[index];
        const std::string tag = "第 " + std::to_string(index) + " 帧";
        check(a.pts.value == b.presentationTime.value() &&
                  a.pts.timescale == b.presentationTime.timescale(),
              tag + "：PTS 一致");
        check(a.duration.value == b.duration.value(), tag + "：时长一致");
        if (a.p010_frame == nullptr || b.host == nullptr) {
            check(false, tag + "：两边都给出 P010 平面");
            continue;
        }
        const auto& x = *a.p010_frame;
        const auto& y = *b.host;
        check(x.width == y.width && x.height == y.height, tag + "：尺寸一致");
        if (x.width != y.width || x.height != y.height) continue;
        check(x.y_plane == y.luma, tag + "：亮度平面逐位相同");
        check(x.uv_plane == y.chroma, tag + "：色度平面逐位相同");
        comparedSamples += y.luma.size() + y.chroma.size();
        for (const std::uint16_t value : y.luma) {
            if (value != 0U) ++nonZero;
        }
    }
    // 非空洞性：比较必须真的发生过，而且画面不能是一片全黑——全黑时"逐位相同"
    // 可以由两边都失败而成立。
    check(comparedSamples > 1000000U, "比较覆盖了足够多的像素");
    check(nonZero > comparedSamples / 100U, "解出的画面不是一片零");
    std::printf("    %zu 帧、%zu 个分量逐位相同\n", count, comparedSamples);
}

void compareNative(const Material& material, bool afbc) {
    const char* name = afbc ? "原生 AFBC 输出" : "原生 NV15 输出";
    std::printf("%s\n", name);
    std::vector<panostitchkit::DecodedVideoFrame> before;
    std::vector<rk::DecodedFrame> after;
    if (!runLegacy(material, true, afbc, before)) {
        check(false, std::string(name) + "：旧解码器跑通");
        return;
    }
    if (!runMigrated(material,
                     afbc ? rk::DecoderOutput::nativeAfbc : rk::DecoderOutput::nativeNv15,
                     after)) {
        check(false, std::string(name) + "：新解码器跑通");
        return;
    }
    check(before.size() == after.size(), std::string(name) + "：产出的帧数一致");
    const std::size_t count = std::min(before.size(), after.size());
    std::size_t withCrop = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const auto& a = before[index];
        const auto& b = after[index];
        const std::string tag =
            std::string(name) + " 第 " + std::to_string(index) + " 帧";
        if (a.dma_buf_frame == nullptr || b.native == nullptr) {
            check(false, tag + "：两边都给出原生帧");
            continue;
        }
        const auto& x = *a.dma_buf_frame;
        const auto& y = *b.native;
        check(x.width == y.width && x.height == y.height, tag + "：尺寸一致");
        check(x.stride_bytes == y.strideBytes, tag + "：跨度一致");
        check(x.storage_height == y.storageHeight, tag + "：存储高度一致");
        check(x.size_bytes == y.sizeBytes, tag + "：分配大小一致");
        check(static_cast<int>(x.format) == static_cast<int>(y.format),
              tag + "：像素格式一致");
        check(x.storage_width == y.storageWidth, tag + "：存储宽度一致");
        check(x.crop_left == y.cropLeft && x.crop_top == y.cropTop,
              tag + "：裁剪原点一致");
        check(y.fd >= 0 && y.lease != nullptr, tag + "：新帧持有 fd 与 lease");
        if (y.cropLeft != 0U || y.cropTop != 0U) ++withCrop;
        if (afbc) {
            check(y.storageWidth >= y.width && (y.storageWidth & 15U) == 0U,
                  tag + "：AFBC 的存储宽度按 16 对齐且不小于可见宽度");
        } else {
            check(y.storageWidth == 0U && y.cropLeft == 0U && y.cropTop == 0U,
                  tag + "：线性帧不带压缩布局字段");
        }
    }
    check(count > 0, std::string(name) + "：确实产出了帧");
    std::printf("    %zu 帧描述一致%s\n", count,
                afbc && withCrop > 0 ? "（其中有带裁剪原点的）" : "");
}

}  // namespace

int main() {
    std::printf("MPP HEVC 解码器的迁移对照\n");
    const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL");
    if (material == nullptr) {
        std::printf("没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过。\n");
        return 77;
    }
    if (!rk::mppAvailable()) {
        std::printf("这个构建没有 MPP，跳过。\n");
        return 77;
    }
    if (!osv::available()) {
        std::printf("这个构建没有 FFmpeg OSV 解复用，跳过。\n");
        return 77;
    }

    Material collected;
    if (!collect(material, 12U, collected)) {
        std::printf("取不到样本。\n");
        return 1;
    }
    std::printf("    取到 %zu 个 access unit，%ux%u\n", collected.samples.size(),
                collected.stream.width, collected.stream.height);

    compareHost(collected);
    compareNative(collected, false);
    compareNative(collected, true);

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
