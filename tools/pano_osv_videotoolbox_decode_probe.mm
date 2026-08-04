#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <sys/resource.h>

#import <CoreVideo/CVMetalTextureCache.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

#include "panostitchkit/osv_demuxer.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

using panostitchkit::DecodedVideoFrame;
using panostitchkit::ErrorCode;
using panostitchkit::OsvCamera;
using panostitchkit::OsvCameraStreamInfo;
using panostitchkit::OsvCameraVideoPacket;
using panostitchkit::OsvDemuxedPacket;
using panostitchkit::OsvDemuxer;
using panostitchkit::Status;
using panostitchkit::VideoCodecTime;
using panostitchkit::VideoColorInfo;
using panostitchkit::VideoToolboxDecoderConfig;
using panostitchkit::VideoToolboxHevcDecoder;
using panostitchkit::VideoToolboxPixelBuffer;

constexpr std::size_t kDefaultPairCount = 5U;
constexpr std::size_t kMaximumPairCount = 120U;
constexpr std::size_t kMaximumPacketsToScan = 100000U;

int fail(const std::string& operation, const Status& status) {
    std::cerr << operation << ": " << status.message << '\n';
    return 1;
}

Status probeError(std::string message) {
    return Status::error(ErrorCode::invalid_format, std::move(message));
}

bool sameColor(const VideoColorInfo& left,
               const VideoColorInfo& right) noexcept {
    return left.primaries == right.primaries &&
           left.transfer == right.transfer && left.matrix == right.matrix;
}

struct PtsKey {
    std::int64_t value = 0;
    std::int32_t timescale = 0;

    bool operator<(const PtsKey& other) const noexcept {
        if (timescale != other.timescale) return timescale < other.timescale;
        return value < other.value;
    }

    bool operator==(const PtsKey& other) const noexcept {
        return value == other.value && timescale == other.timescale;
    }
};

Status makePtsKey(VideoCodecTime time, PtsKey* output) {
    if (output == nullptr || !time.valid()) {
        return probeError("解码帧缺少有效 PTS");
    }
    *output = PtsKey{time.value, time.timescale};
    return Status::success();
}

const char* cameraName(OsvCamera camera) noexcept {
    return camera == OsvCamera::camera01_slave ? "Camera01/slave"
                                                : "Camera00/master";
}

class MetalPlaneValidator {
public:
    MetalPlaneValidator() = default;
    ~MetalPlaneValidator() {
        if (cache_ != nullptr) CFRelease(cache_);
        if (device_ != nil) [device_ release];
    }

    MetalPlaneValidator(const MetalPlaneValidator&) = delete;
    MetalPlaneValidator& operator=(const MetalPlaneValidator&) = delete;

    Status initialize() {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) {
            return Status::error(ErrorCode::unsupported,
                                 "当前机器没有可用 Metal device");
        }
        const CVReturn result = CVMetalTextureCacheCreate(
            kCFAllocatorDefault, nullptr, device_, nullptr, &cache_);
        if (result != kCVReturnSuccess || cache_ == nullptr) {
            return Status::error(ErrorCode::unsupported,
                                 "无法创建 CVMetalTextureCache");
        }
        return Status::success();
    }

    // 只有两个 plane 都能实际建立 Metal texture，才把缓冲认定为可直接进入
    // GPU 管线；只检查 creation attribute 不足以证明运行时兼容性。
    Status validate(const VideoToolboxPixelBuffer& wrapped,
                    std::uint32_t expected_width,
                    std::uint32_t expected_height) {
        auto pixel_buffer =
            static_cast<CVPixelBufferRef>(wrapped.nativeHandle());
        if (pixel_buffer == nullptr ||
            CVPixelBufferGetIOSurface(pixel_buffer) == nullptr) {
            return probeError("VideoToolbox 输出没有 IOSurface backing");
        }
        if (!CVPixelBufferIsPlanar(pixel_buffer) ||
            CVPixelBufferGetPlaneCount(pixel_buffer) != 2U ||
            CVPixelBufferGetWidth(pixel_buffer) != expected_width ||
            CVPixelBufferGetHeight(pixel_buffer) != expected_height ||
            CVPixelBufferGetWidthOfPlane(pixel_buffer, 0) != expected_width ||
            CVPixelBufferGetHeightOfPlane(pixel_buffer, 0) != expected_height ||
            CVPixelBufferGetWidthOfPlane(pixel_buffer, 1) !=
                expected_width / 2U ||
            CVPixelBufferGetHeightOfPlane(pixel_buffer, 1) !=
                expected_height / 2U) {
            return probeError("原生 P010 的尺寸或双平面布局不符合预期");
        }

        CVMetalTextureRef y_texture = nullptr;
        CVReturn result = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache_, pixel_buffer, nullptr,
            MTLPixelFormatR16Unorm, expected_width, expected_height, 0,
            &y_texture);
        if (result != kCVReturnSuccess || y_texture == nullptr ||
            CVMetalTextureGetTexture(y_texture) == nil) {
            if (y_texture != nullptr) CFRelease(y_texture);
            return probeError("无法从 P010 Y plane 创建 R16Unorm Metal texture");
        }

        CVMetalTextureRef uv_texture = nullptr;
        result = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache_, pixel_buffer, nullptr,
            MTLPixelFormatRG16Unorm, expected_width / 2U,
            expected_height / 2U, 1, &uv_texture);
        if (result != kCVReturnSuccess || uv_texture == nullptr ||
            CVMetalTextureGetTexture(uv_texture) == nil) {
            if (uv_texture != nullptr) CFRelease(uv_texture);
            CFRelease(y_texture);
            return probeError(
                "无法从 P010 UV plane 创建 RG16Unorm Metal texture");
        }

        CFRelease(uv_texture);
        CFRelease(y_texture);
        ++validated_frame_count_;
        return Status::success();
    }

    std::size_t validatedFrameCount() const noexcept {
        return validated_frame_count_;
    }

private:
    id<MTLDevice> device_ = nil;
    CVMetalTextureCacheRef cache_ = nullptr;
    std::size_t validated_frame_count_ = 0U;
};

struct DecoderState {
    const OsvCameraStreamInfo* info = nullptr;
    std::unique_ptr<VideoToolboxHevcDecoder> decoder;
    std::set<PtsKey> submitted_pts;
    std::set<PtsKey> output_pts;
    std::size_t submitted_frame_count = 0U;
    std::size_t output_frame_count = 0U;
    std::size_t compressed_bytes = 0U;
};

struct PairingState {
    std::array<std::map<PtsKey, DecodedVideoFrame>, 2> pending;
    std::vector<PtsKey> paired_pts;
    std::size_t maximum_pending_frames = 0U;
};

Status consumeCompleted(std::size_t slot,
                        std::vector<DecodedVideoFrame>* completed,
                        std::array<DecoderState, 2>* decoders,
                        PairingState* pairing,
                        MetalPlaneValidator* metal) {
    if (completed == nullptr || decoders == nullptr || pairing == nullptr ||
        metal == nullptr || slot >= decoders->size()) {
        return Status::error(ErrorCode::invalid_argument,
                             "consumeCompleted 参数非法");
    }
    DecoderState& state = (*decoders)[slot];
    const std::size_t other_slot = 1U - slot;
    for (auto& frame : *completed) {
        if (!frame.pixel_buffer.valid() ||
            frame.pixel_buffer.nativeHandle() == nullptr ||
            frame.pixel_buffer.width() != state.info->width ||
            frame.pixel_buffer.height() != state.info->height ||
            frame.pixel_buffer.pixelFormat() != state.info->pixel_format ||
            !sameColor(frame.color, state.info->color)) {
            return probeError(std::string(cameraName(state.info->camera)) +
                              " 没有返回匹配的原生 P010 CVPixelBuffer");
        }
        Status status = metal->validate(frame.pixel_buffer, state.info->width,
                                        state.info->height);
        if (!status) return status;

        PtsKey pts;
        status = makePtsKey(frame.pts, &pts);
        if (!status) return status;
        if (state.submitted_pts.count(pts) == 0U) {
            return probeError(std::string(cameraName(state.info->camera)) +
                              " 输出了未提交 PTS 的帧");
        }
        if (!state.output_pts.insert(pts).second) {
            return probeError(std::string(cameraName(state.info->camera)) +
                              " 输出了重复 PTS");
        }
        ++state.output_frame_count;

        auto matching = pairing->pending[other_slot].find(pts);
        if (matching != pairing->pending[other_slot].end()) {
            pairing->pending[other_slot].erase(matching);
            pairing->paired_pts.push_back(pts);
        } else {
            const auto inserted = pairing->pending[slot].emplace(
                pts, std::move(frame));
            if (!inserted.second) {
                return probeError("PTS pairing 队列出现重复帧");
            }
        }
        pairing->maximum_pending_frames = std::max(
            pairing->maximum_pending_frames,
            pairing->pending[0].size() + pairing->pending[1].size());
    }
    completed->clear();
    return Status::success();
}

Status submitPacket(std::size_t slot,
                    const OsvCameraVideoPacket& packet,
                    std::array<DecoderState, 2>* decoders,
                    PairingState* pairing,
                    MetalPlaneValidator* metal) {
    DecoderState& state = (*decoders)[slot];
    if (packet.camera != state.info->camera ||
        packet.stream_index != state.info->stream_index) {
        return probeError("camera packet 与 OsvDemuxInfo 的固定顺序不一致");
    }
    if (state.submitted_frame_count == 0U && !packet.sample.keyframe) {
        return probeError(std::string(cameraName(packet.camera)) +
                          " 首包不是同步帧，拒绝从非随机访问点硬解");
    }
    PtsKey pts;
    Status status = makePtsKey(packet.sample.pts, &pts);
    if (!status) return status;
    if (!state.submitted_pts.insert(pts).second) {
        return probeError(std::string(cameraName(packet.camera)) +
                          " 输入 packet PTS 重复");
    }

    std::vector<DecodedVideoFrame> completed;
    status = state.decoder->decode(packet.sample, &completed);
    if (!status) return status;
    ++state.submitted_frame_count;
    state.compressed_bytes += packet.sample.data.size();
    return consumeCompleted(slot, &completed, decoders, pairing, metal);
}

Status finishDecoder(std::size_t slot,
                     std::array<DecoderState, 2>* decoders,
                     PairingState* pairing,
                     MetalPlaneValidator* metal) {
    std::vector<DecodedVideoFrame> completed;
    Status status = (*decoders)[slot].decoder->drain(&completed);
    if (!status) return status;
    status = consumeCompleted(slot, &completed, decoders, pairing, metal);
    if (!status) return status;

    status = (*decoders)[slot].decoder->finish(&completed);
    if (!status) return status;
    return consumeCompleted(slot, &completed, decoders, pairing, metal);
}

bool parsePairCount(const char* text, std::size_t* output) {
    if (text == nullptr || output == nullptr || *text == '\0' || *text == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0U ||
        parsed > kMaximumPairCount) {
        return false;
    }
    *output = static_cast<std::size_t>(parsed);
    return true;
}

std::uint64_t peakResidentBytes() noexcept {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0) {
        return 0U;
    }
    // macOS 的 ru_maxrss 单位是 byte；本 probe 只在 Apple 平台构建。
    return static_cast<std::uint64_t>(usage.ru_maxrss);
}

int run(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: pano_osv_videotoolbox_decode_probe "
                     "<input.OSV> [pair-count]\n";
        return 2;
    }
    std::size_t requested_pairs = kDefaultPairCount;
    if (argc == 3 && !parsePairCount(argv[2], &requested_pairs)) {
        std::cerr << "pair-count 必须位于 1.." << kMaximumPairCount << '\n';
        return 2;
    }
    if (!panostitchkit::ffmpegOsvDemuxAvailable()) {
        std::cerr << "当前构建没有 FFmpeg OSV demux 支持\n";
        return 77;
    }

    const auto start = std::chrono::steady_clock::now();
    auto demux_result = OsvDemuxer::open(argv[1]);
    if (!demux_result) return fail("打开 OSV", demux_result.status());
    auto demuxer = std::move(demux_result).value();
    const auto& info = demuxer->info();

    if (info.camera_streams[0].camera != OsvCamera::camera01_slave ||
        info.camera_streams[1].camera != OsvCamera::camera00_master) {
        std::cerr << "OSV camera 顺序不是 Camera01/slave → Camera00/master\n";
        return 1;
    }

    MetalPlaneValidator metal;
    Status status = metal.initialize();
    if (!status) return fail("初始化 Metal plane 验证器", status);

    std::array<DecoderState, 2> decoders;
    for (std::size_t slot = 0; slot < decoders.size(); ++slot) {
        decoders[slot].info = &info.camera_streams[slot];
        VideoToolboxDecoderConfig config;
        config.parameter_sets = info.camera_streams[slot].parameter_sets;
        config.output_format = info.camera_streams[slot].pixel_format;
        config.color = info.camera_streams[slot].color;
        config.require_hardware = true;
        auto decoder_result = VideoToolboxHevcDecoder::create(config);
        if (!decoder_result) {
            return fail(std::string("创建 ") +
                            cameraName(info.camera_streams[slot].camera) +
                            " 硬件解码器",
                        decoder_result.status());
        }
        decoders[slot].decoder = std::move(decoder_result).value();
        if (!decoders[slot].decoder->hardwareAccelerated()) {
            std::cerr << cameraName(info.camera_streams[slot].camera)
                      << " 未确认使用硬件解码器\n";
            return 1;
        }
    }

    PairingState pairing;
    std::size_t scanned_packets = 0U;
    while ((decoders[0].submitted_frame_count < requested_pairs ||
            decoders[1].submitted_frame_count < requested_pairs) &&
           scanned_packets < kMaximumPacketsToScan) {
        auto packet_result = demuxer->readPacket();
        if (!packet_result) return fail("读取 OSV packet", packet_result.status());
        if (!packet_result.value().has_value()) break;
        ++scanned_packets;
        OsvDemuxedPacket& packet = *packet_result.value();
        auto* camera_packet = std::get_if<OsvCameraVideoPacket>(&packet);
        if (camera_packet == nullptr) continue;
        const std::size_t slot =
            camera_packet->camera == OsvCamera::camera01_slave ? 0U : 1U;
        if (decoders[slot].submitted_frame_count >= requested_pairs) continue;
        status = submitPacket(slot, *camera_packet, &decoders, &pairing, &metal);
        if (!status) {
            return fail(std::string("提交 ") + cameraName(camera_packet->camera) +
                            " HEVC packet",
                        status);
        }
    }
    if (decoders[0].submitted_frame_count != requested_pairs ||
        decoders[1].submitted_frame_count != requested_pairs) {
        std::cerr << "OSV 在安全扫描上限内没有足够的双路 camera packet\n";
        return 1;
    }

    // drain 先收走已经回调的帧，finish 再等待异步任务并释放所有 delayed frame；
    // pairing 使用 PTS map，因此从不假设 callback 顺序或一进一出。
    for (std::size_t slot = 0; slot < decoders.size(); ++slot) {
        status = finishDecoder(slot, &decoders, &pairing, &metal);
        if (!status) {
            return fail(std::string("结束 ") +
                            cameraName(info.camera_streams[slot].camera) +
                            " 硬件解码",
                        status);
        }
    }

    if (decoders[0].output_frame_count != requested_pairs ||
        decoders[1].output_frame_count != requested_pairs ||
        pairing.paired_pts.size() != requested_pairs ||
        !pairing.pending[0].empty() || !pairing.pending[1].empty() ||
        metal.validatedFrameCount() != requested_pairs * 2U) {
        std::cerr << "双路硬解输出数量或 PTS pairing 不完整: camera01="
                  << decoders[0].output_frame_count
                  << " camera00=" << decoders[1].output_frame_count
                  << " paired=" << pairing.paired_pts.size() << '\n';
        return 1;
    }
    std::sort(pairing.paired_pts.begin(), pairing.paired_pts.end());

    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);
    const std::uint64_t peak_rss = peakResidentBytes();
    const double peak_rss_mib =
        static_cast<double>(peak_rss) / (1024.0 * 1024.0);
    const PtsKey first_pts = pairing.paired_pts.front();
    const PtsKey last_pts = pairing.paired_pts.back();

    std::cout << "osv_videotoolbox_decode_ok=1"
              << " paired_frames=" << pairing.paired_pts.size()
              << " camera01_frames=" << decoders[0].output_frame_count
              << " camera00_frames=" << decoders[1].output_frame_count
              << " width=" << info.camera_streams[0].width
              << " height=" << info.camera_streams[0].height
              << " first_pts=" << first_pts.value << '/' << first_pts.timescale
              << " last_pts=" << last_pts.value << '/' << last_pts.timescale
              << " hardware_camera01="
              << decoders[0].decoder->hardwareAccelerated()
              << " hardware_camera00="
              << decoders[1].decoder->hardwareAccelerated()
              << " native_cv_pixel_buffer=1 p010=1 iosurface=1"
              << " metal_plane_textures=1 copy_to_p010_calls=0"
              << " ffmpeg_decoder_calls=0"
              << " compressed_bytes="
              << decoders[0].compressed_bytes + decoders[1].compressed_bytes
              << " scanned_packets=" << scanned_packets
              << " max_pending_frames=" << pairing.maximum_pending_frames
              << " elapsed_ms=" << std::fixed << std::setprecision(3)
              << elapsed.count() << " peak_rss_bytes=" << peak_rss
              << " peak_rss_mib=" << std::setprecision(2) << peak_rss_mib
              << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        return run(argc, argv);
    }
}
