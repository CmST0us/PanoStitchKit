#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <sys/resource.h>
#include <sys/stat.h>

#include "panostitchkit/hevc_mp4_muxer.hpp"
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "panostitchkit/osv_demuxer.hpp"
#include "panostitchkit/osv_frame_scheduler.hpp"
#include "panostitchkit/video_metadata.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

using panostitchkit::DecodedVideoFrame;
using panostitchkit::DjiOq101Main10AiBackend;
using panostitchkit::DjiOq101Main10ComputeBackend;
using panostitchkit::DjiOq101Main10FrameDiagnostics;
using panostitchkit::DjiOq101Main10Stitcher;
using panostitchkit::DjiOq101Main10StitcherOptions;
using panostitchkit::EncodedVideoSample;
using panostitchkit::ErrorCode;
using panostitchkit::HevcMp4Muxer;
using panostitchkit::HevcMp4MuxerConfig;
using panostitchkit::MetalP010Session;
using panostitchkit::OsvCamera;
using panostitchkit::OsvCameraStreamInfo;
using panostitchkit::OsvCameraVideoPacket;
using panostitchkit::OsvDecodedFramePair;
using panostitchkit::OsvDemuxedPacket;
using panostitchkit::OsvDemuxer;
using panostitchkit::OsvDualCameraFrameScheduler;
using panostitchkit::Status;
using panostitchkit::VideoCodecTime;
using panostitchkit::VideoColorInfo;
using panostitchkit::VideoToolboxDecoderConfig;
using panostitchkit::VideoToolboxEncoderConfig;
using panostitchkit::VideoToolboxHevcDecoder;
using panostitchkit::VideoToolboxHevcEncoder;
using panostitchkit::VideoToolboxPixelFormat;
using panostitchkit::VideoToolboxPixelBuffer;

constexpr std::size_t kDefaultFrameCount = 300U;
constexpr std::uint32_t kDefaultBitrate = 170'000'000U;
constexpr std::size_t kMaximumPacketsToScan = 1'000'000U;
constexpr std::uint32_t kExpectedInputWidth = 3840U;
constexpr std::uint32_t kExpectedInputHeight = 3840U;
constexpr std::uint32_t kExpectedOutputWidth = 7680U;
constexpr std::uint32_t kExpectedOutputHeight = 3840U;

struct CommandLineOptions {
    std::string input_path;
    std::string output_path;
    std::size_t frame_count = kDefaultFrameCount;
    std::uint32_t bitrate = kDefaultBitrate;
    bool overwrite = false;
    DjiOq101Main10AiBackend ai_backend = DjiOq101Main10AiBackend::mnn;
    DjiOq101Main10ComputeBackend compute_backend =
        DjiOq101Main10ComputeBackend::metal;
};

int fail(const std::string& operation, const Status& status) {
    std::cerr << operation << ": " << status.message << '\n';
    return 1;
}

Status withContext(const char* context, const Status& status) {
    return Status::error(status.code,
                         std::string(context) + ": " + status.message);
}

bool parseUnsigned(const char* text, std::uint64_t maximum,
                   std::uint64_t* output) {
    if (text == nullptr || output == nullptr || *text == '\0' || *text == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0U ||
        parsed > maximum) {
        return false;
    }
    *output = static_cast<std::uint64_t>(parsed);
    return true;
}

bool parseCommandLine(int argc, char** argv, CommandLineOptions* output) {
    if (output == nullptr || argc < 3) return false;
    output->input_path = argv[1];
    output->output_path = argv[2];
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--frames" && index + 1 < argc) {
            std::uint64_t value = 0U;
            if (!parseUnsigned(argv[++index],
                               std::numeric_limits<std::size_t>::max(),
                               &value)) {
                return false;
            }
            output->frame_count = static_cast<std::size_t>(value);
        } else if (argument == "--bitrate" && index + 1 < argc) {
            std::uint64_t value = 0U;
            if (!parseUnsigned(argv[++index],
                               std::numeric_limits<std::uint32_t>::max(),
                               &value)) {
                return false;
            }
            output->bitrate = static_cast<std::uint32_t>(value);
        } else if (argument == "--backend" && index + 1 < argc) {
            const std::string value = argv[++index];
            if (value == "mnn") {
                output->ai_backend = DjiOq101Main10AiBackend::mnn;
            } else if (value == "studio") {
                output->ai_backend = DjiOq101Main10AiBackend::studio;
            } else {
                return false;
            }
        } else if (argument == "--compute-backend" && index + 1 < argc) {
            const std::string value = argv[++index];
            if (value == "metal") {
                output->compute_backend =
                    DjiOq101Main10ComputeBackend::metal;
            } else if (value == "cpu") {
                output->compute_backend =
                    DjiOq101Main10ComputeBackend::cpu;
            } else {
                return false;
            }
        } else if (argument == "--overwrite") {
            output->overwrite = true;
        } else {
            return false;
        }
    }
    return !output->input_path.empty() && !output->output_path.empty();
}

void printUsage() {
    std::cerr
        << "usage: pano_stitch_dji_osv_main10 <input.OSV> <output.mp4>\n"
           "       [--frames N] [--backend mnn|studio]\n"
           "       [--compute-backend metal|cpu] [--bitrate bits_per_second]\n"
           "       [--overwrite]\n"
           "注意：当前原生工具只输出视频轨，不复用 OSV 音频。\n";
}

bool sameColor(const VideoColorInfo& left,
               const VideoColorInfo& right) noexcept {
    return left.primaries == right.primaries &&
           left.transfer == right.transfer && left.matrix == right.matrix;
}

bool sameTime(VideoCodecTime left, VideoCodecTime right) noexcept {
    return left.valid() && right.valid() &&
           static_cast<__int128>(left.value) * right.timescale ==
               static_cast<__int128>(right.value) * left.timescale;
}

bool pathEntryExists(const std::filesystem::path& path) noexcept {
    struct stat info {};
    return ::lstat(path.c_str(), &info) == 0;
}

panostitchkit::Result<bool> sameExistingFile(
    const std::filesystem::path& left,
    const std::filesystem::path& right) {
    struct stat left_info {};
    if (::stat(left.c_str(), &left_info) != 0) {
        return Status::error(ErrorCode::io_error,
                             "无法读取输入文件身份：" +
                                 std::string(std::strerror(errno)));
    }
    struct stat right_info {};
    if (::stat(right.c_str(), &right_info) != 0) {
        if (errno == ENOENT) return false;
        return Status::error(ErrorCode::io_error,
                             "无法读取输出文件身份：" +
                                 std::string(std::strerror(errno)));
    }
    return left_info.st_dev == right_info.st_dev &&
           left_info.st_ino == right_info.st_ino;
}

struct TimeKey {
    std::int64_t value = 0;
    std::int32_t timescale = 0;
};

struct TimeLess {
    bool operator()(const TimeKey& left, const TimeKey& right) const noexcept {
        return static_cast<__int128>(left.value) * right.timescale <
               static_cast<__int128>(right.value) * left.timescale;
    }
};

panostitchkit::Result<TimeKey> timeKey(VideoCodecTime time,
                                      const char* label) {
    if (!time.valid()) {
        return Status::error(ErrorCode::invalid_format,
                             std::string(label) + " 缺少有效时间");
    }
    return TimeKey{time.value, time.timescale};
}

panostitchkit::Result<std::int64_t> exactTicks(VideoCodecTime time,
                                               std::int32_t time_base_num,
                                               std::int32_t time_base_den,
                                               const char* label) {
    if (!time.valid() || time_base_num <= 0 || time_base_den <= 0) {
        return Status::error(ErrorCode::invalid_format,
                             std::string(label) + " 或 time_base 无效");
    }
    const __int128 numerator =
        static_cast<__int128>(time.value) * time_base_den;
    const __int128 denominator =
        static_cast<__int128>(time.timescale) * time_base_num;
    if (numerator % denominator != 0) {
        return Status::error(ErrorCode::invalid_format,
                             std::string(label) + " 不能精确换算到 stream tick");
    }
    const __int128 ticks = numerator / denominator;
    if (ticks < std::numeric_limits<std::int64_t>::min() ||
        ticks > std::numeric_limits<std::int64_t>::max()) {
        return Status::error(ErrorCode::out_of_bounds,
                             std::string(label) + " 换算后溢出 int64");
    }
    return static_cast<std::int64_t>(ticks);
}

class EncodedOutputQueue {
public:
    Status expect(VideoCodecTime pts) {
        auto key = timeKey(pts, "编码期望 PTS");
        if (!key) return key.status();
        const TimeLess less;
        if (last_expected_.has_value() &&
            !less(*last_expected_, key.value())) {
            return Status::error(ErrorCode::invalid_format,
                                 "编码期望 PTS 不是严格递增");
        }
        if (!expected_set_.insert(key.value()).second) {
            return Status::error(ErrorCode::invalid_format,
                                 "编码期望 PTS 重复");
        }
        last_expected_ = key.value();
        expected_.push_back(key.value());
        return Status::success();
    }

    Status ingest(std::vector<EncodedVideoSample>* samples) {
        if (samples == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "编码完成队列为空指针");
        }
        for (auto& sample : *samples) {
            auto key = timeKey(sample.pts, "编码输出 PTS");
            if (!key) return key.status();
            if (expected_set_.count(key.value()) == 0U) {
                return Status::error(ErrorCode::invalid_format,
                                     "编码器输出了未登记 PTS");
            }
            if (!seen_.insert(key.value()).second) {
                return Status::error(ErrorCode::invalid_format,
                                     "编码器重复输出同一 PTS");
            }
            if (!pending_.emplace(key.value(), std::move(sample)).second) {
                return Status::error(ErrorCode::invalid_format,
                                     "编码输出 pending 队列 PTS 重复");
            }
        }
        samples->clear();
        return Status::success();
    }

    Status drain(HevcMp4Muxer* muxer) {
        if (muxer == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "MP4 muxer 为空");
        }
        while (!expected_.empty()) {
            auto found = pending_.find(expected_.front());
            if (found == pending_.end()) break;
            const Status status = muxer->writeSample(found->second);
            if (!status) return status;
            compressed_bytes_ += found->second.data.size();
            pending_.erase(found);
            expected_.pop_front();
            ++written_count_;
        }
        return Status::success();
    }

    Status finish(std::size_t expected_count) const {
        if (!expected_.empty() || !pending_.empty() ||
            written_count_ != expected_count || seen_.size() != expected_count) {
            return Status::error(ErrorCode::invalid_format,
                                 "编码器 EOF 后仍有缺帧、乱序帧或未写样本");
        }
        return Status::success();
    }

    std::size_t writtenCount() const noexcept { return written_count_; }
    std::size_t compressedBytes() const noexcept { return compressed_bytes_; }

private:
    std::deque<TimeKey> expected_;
    std::set<TimeKey, TimeLess> expected_set_;
    std::set<TimeKey, TimeLess> seen_;
    std::map<TimeKey, EncodedVideoSample, TimeLess> pending_;
    std::optional<TimeKey> last_expected_;
    std::size_t written_count_ = 0U;
    std::size_t compressed_bytes_ = 0U;
};

struct DecoderState {
    const OsvCameraStreamInfo* info = nullptr;
    std::unique_ptr<VideoToolboxHevcDecoder> decoder;
    std::size_t submitted_count = 0U;
    std::size_t output_count = 0U;
    std::size_t compressed_bytes = 0U;
};

struct NativePipeline {
    std::array<DecoderState, 2> decoders;
    OsvDualCameraFrameScheduler scheduler;
    MetalP010Session p010;
    DjiOq101Main10Stitcher stitcher;
    std::unique_ptr<VideoToolboxHevcEncoder> encoder;
    std::unique_ptr<HevcMp4Muxer> muxer;
    EncodedOutputQueue encoded_output;
    std::size_t target_frame_count = 0U;
    std::size_t processed_frame_count = 0U;
    std::int32_t time_base_num = 1;
    std::int32_t time_base_den = 30000;
    std::int64_t expected_frame_duration_ticks = 1001;
    DjiOq101Main10FrameDiagnostics last_diagnostics;
    double p010_decode_ms = 0.0;
    double stitch_ms = 0.0;
    double p010_encode_ms = 0.0;
};

Status validateDecodedFrame(const DecoderState& state,
                            const DecodedVideoFrame& frame) {
    if (!frame.pixel_buffer.valid() ||
        frame.pixel_buffer.nativeHandle() == nullptr ||
        frame.pixel_buffer.width() != state.info->width ||
        frame.pixel_buffer.height() != state.info->height ||
        frame.pixel_buffer.pixelFormat() != state.info->pixel_format ||
        !sameColor(frame.color, state.info->color) || !frame.pts.valid() ||
        !frame.duration.valid()) {
        return Status::error(
            ErrorCode::invalid_format,
            "VideoToolbox 输出尺寸、P010 range、色彩或时间字段不一致");
    }
    return Status::success();
}

Status processReadyPairs(NativePipeline* pipeline) {
    while (true) {
        auto ready = pipeline->scheduler.popReady();
        if (!ready) return ready.status();
        if (!ready.value().has_value()) return Status::success();
        if (pipeline->processed_frame_count >= pipeline->target_frame_count) {
            return Status::error(ErrorCode::invalid_format,
                                 "解码器输出超过请求帧数");
        }
        OsvDecodedFramePair pair = std::move(*ready.value());
        auto slave_duration = exactTicks(
            pair.camera01_slave.duration, pipeline->time_base_num,
            pipeline->time_base_den, "slave duration");
        if (!slave_duration) return slave_duration.status();
        auto master_duration = exactTicks(
            pair.camera00_master.duration, pipeline->time_base_num,
            pipeline->time_base_den, "master duration");
        if (!master_duration) return master_duration.status();
        auto pts_ticks = exactTicks(pair.pts, pipeline->time_base_num,
                                    pipeline->time_base_den, "pair PTS");
        if (!pts_ticks) return pts_ticks.status();
        const std::int64_t expected_pts =
            static_cast<std::int64_t>(pipeline->processed_frame_count) *
            pipeline->expected_frame_duration_ticks;
        if (slave_duration.value() !=
                pipeline->expected_frame_duration_ticks ||
            master_duration.value() !=
                pipeline->expected_frame_duration_ticks ||
            pts_ticks.value() != expected_pts) {
            return Status::error(
                ErrorCode::invalid_format,
                "双路 PTS/duration 与 30000/1001 metadata frame_index 不一致");
        }

        const auto frame_start = std::chrono::steady_clock::now();
        const auto decode_start = frame_start;
        auto decode_end = decode_start;
        auto stitch_end = decode_start;
        VideoToolboxPixelBuffer output_p010;
        DjiOq101Main10FrameDiagnostics diagnostics;
        const auto stitch_config = pipeline->stitcher.configuration();

        if (stitch_config.compute_backend ==
            DjiOq101Main10ComputeBackend::metal) {
            auto slave_rgba =
                pipeline->p010.convertP010Bt709LimitedToGpuRgba16Float(
                    pair.camera01_slave.pixel_buffer);
            if (!slave_rgba) {
                return withContext("slave P010→GPU RGBA16F",
                                   slave_rgba.status());
            }
            auto master_rgba =
                pipeline->p010.convertP010Bt709LimitedToGpuRgba16Float(
                    pair.camera00_master.pixel_buffer);
            if (!master_rgba) {
                return withContext("master P010→GPU RGBA16F",
                                   master_rgba.status());
            }
            decode_end = std::chrono::steady_clock::now();

            auto stitched = pipeline->stitcher.processGpuFrame(
                pipeline->processed_frame_count, slave_rgba.value(),
                master_rgba.value());
            if (!stitched) {
                return withContext("OQ101 Main10 GPU 常驻拼接/EIS",
                                   stitched.status());
            }
            stitch_end = std::chrono::steady_clock::now();
            if (!stitched.value().panorama.valid() ||
                stitched.value().panorama.width() !=
                    stitch_config.output_width ||
                stitched.value().panorama.height() !=
                    stitch_config.output_height) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "GPU Stitcher 输出尺寸与初始化配置不一致");
            }
            auto converted =
                pipeline->p010.convertGpuRgba16FloatToEncoderP010(
                    stitched.value().panorama, *pipeline->encoder);
            if (!converted) {
                return withContext("GPU RGBA16F→encoder P010",
                                   converted.status());
            }
            output_p010 = std::move(converted).value();
            diagnostics = stitched.value().diagnostics;
        } else {
            auto slave_rgba =
                pipeline->p010.readP010Bt709LimitedToRgba16Float(
                    pair.camera01_slave.pixel_buffer);
            if (!slave_rgba) {
                return withContext("slave P010→CPU RGBA16F",
                                   slave_rgba.status());
            }
            auto master_rgba =
                pipeline->p010.readP010Bt709LimitedToRgba16Float(
                    pair.camera00_master.pixel_buffer);
            if (!master_rgba) {
                return withContext("master P010→CPU RGBA16F",
                                   master_rgba.status());
            }
            decode_end = std::chrono::steady_clock::now();

            auto stitched = pipeline->stitcher.processFrame(
                pipeline->processed_frame_count, slave_rgba.value().view(),
                master_rgba.value().view());
            if (!stitched) {
                return withContext("OQ101 Main10 CPU 边界拼接/EIS",
                                   stitched.status());
            }
            stitch_end = std::chrono::steady_clock::now();
            if (stitched.value().panorama.width !=
                    stitch_config.output_width ||
                stitched.value().panorama.height !=
                    stitch_config.output_height) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "CPU Stitcher 输出尺寸与初始化配置不一致");
            }
            auto converted = pipeline->p010.convertRgba16FloatToEncoderP010(
                stitched.value().panorama.view(), *pipeline->encoder);
            if (!converted) {
                return withContext("CPU RGBA16F→encoder P010",
                                   converted.status());
            }
            output_p010 = std::move(converted).value();
            diagnostics = stitched.value().diagnostics;
        }
        const auto p010_end = std::chrono::steady_clock::now();

        Status status = pipeline->encoded_output.expect(pair.pts);
        if (!status) return status;
        std::vector<EncodedVideoSample> completed;
        status = pipeline->encoder->encode(
            output_p010, pair.pts, pair.camera01_slave.duration, &completed);
        if (!status) return withContext("VideoToolbox Main10 编码", status);
        status = pipeline->encoded_output.ingest(&completed);
        if (!status) return status;
        status = pipeline->encoded_output.drain(pipeline->muxer.get());
        if (!status) return withContext("HEVC MP4 mux", status);

        pipeline->p010_decode_ms +=
            std::chrono::duration<double, std::milli>(decode_end - decode_start)
                .count();
        pipeline->stitch_ms +=
            std::chrono::duration<double, std::milli>(stitch_end - decode_end)
                .count();
        pipeline->p010_encode_ms +=
            std::chrono::duration<double, std::milli>(p010_end - stitch_end)
                .count();
        pipeline->last_diagnostics = diagnostics;
        ++pipeline->processed_frame_count;
        const double frame_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() -
                                    frame_start)
                                    .count();
        std::cerr << "frame=" << pipeline->processed_frame_count << '/'
                  << pipeline->target_frame_count << " pts=" << pts_ticks.value()
                  << '/' << pipeline->time_base_den << " frame_ms="
                  << std::fixed << std::setprecision(3) << frame_ms << '\n';
    }
}

Status consumeDecoded(std::size_t slot,
                      std::vector<DecodedVideoFrame>* completed,
                      NativePipeline* pipeline) {
    if (slot >= pipeline->decoders.size() || completed == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "consumeDecoded 参数非法");
    }
    DecoderState& decoder = pipeline->decoders[slot];
    for (auto& frame : *completed) {
        Status status = validateDecodedFrame(decoder, frame);
        if (!status) return status;
        status = pipeline->scheduler.pushDecodedFrame(
            decoder.info->camera, std::move(frame));
        if (!status) return status;
        ++decoder.output_count;
    }
    completed->clear();
    return processReadyPairs(pipeline);
}

Status finishDecoder(std::size_t slot, NativePipeline* pipeline) {
    std::vector<DecodedVideoFrame> completed;
    Status status = pipeline->decoders[slot].decoder->drain(&completed);
    if (!status) return status;
    status = consumeDecoded(slot, &completed, pipeline);
    if (!status) return status;
    status = pipeline->decoders[slot].decoder->finish(&completed);
    if (!status) return status;
    return consumeDecoded(slot, &completed, pipeline);
}

Status validateInputContracts(const panostitchkit::OsvDemuxInfo& info,
                              const panostitchkit::DjiVideoMetadata& metadata,
                              std::size_t requested_frames) {
    const auto& slave = info.camera_streams[0];
    const auto& master = info.camera_streams[1];
    const VideoColorInfo bt709;
    if (slave.camera != OsvCamera::camera01_slave ||
        master.camera != OsvCamera::camera00_master ||
        slave.width != kExpectedInputWidth ||
        slave.height != kExpectedInputHeight ||
        master.width != kExpectedInputWidth ||
        master.height != kExpectedInputHeight ||
        slave.pixel_format != VideoToolboxPixelFormat::p010_video_range ||
        master.pixel_format != VideoToolboxPixelFormat::p010_video_range ||
        !sameColor(slave.color, bt709) || !sameColor(master.color, bt709)) {
        return Status::error(
            ErrorCode::unsupported,
            "原生 OQ101 工具只接受固定顺序的双路 3840x3840 BT.709 limited P010");
    }
    if (slave.time_base.numerator != 1 ||
        slave.time_base.denominator != 30000 ||
        master.time_base.numerator != 1 ||
        master.time_base.denominator != 30000 ||
        slave.r_frame_rate.numerator != 30000 ||
        slave.r_frame_rate.denominator != 1001 ||
        master.r_frame_rate.numerator != 30000 ||
        master.r_frame_rate.denominator != 1001 ||
        slave.average_frame_rate.numerator != 30000 ||
        slave.average_frame_rate.denominator != 1001 ||
        master.average_frame_rate.numerator != 30000 ||
        master.average_frame_rate.denominator != 1001) {
        return Status::error(
            ErrorCode::unsupported,
            "原生 OQ101 工具要求 time_base=1/30000 与帧率=30000/1001");
    }
    if (!metadata.sensor_frame_rate.has_value() ||
        std::abs(static_cast<double>(*metadata.sensor_frame_rate) -
                 30000.0 / 1001.0) > 0.001 ||
        requested_frames > metadata.imu_frames.size()) {
        return Status::error(
            ErrorCode::invalid_format,
            "metadata sensorFrameRate/IMU 帧数与请求的视频帧范围不一致");
    }
    return Status::success();
}

std::uint64_t peakResidentBytes() noexcept {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0) return 0U;
    return static_cast<std::uint64_t>(usage.ru_maxrss);
}

int run(const CommandLineOptions& options) {
    if (!panostitchkit::ffmpegOsvDemuxAvailable() ||
        !panostitchkit::ffmpegHevcMp4MuxAvailable()) {
        std::cerr << "当前构建缺少 FFmpeg OSV demux 或 HEVC MP4 mux\n";
        return 77;
    }
    std::error_code path_error;
    const auto input_absolute = std::filesystem::absolute(
        options.input_path, path_error).lexically_normal();
    if (path_error) {
        std::cerr << "无法解析输入路径: " << path_error.message() << '\n';
        return 1;
    }
    const auto output_absolute = std::filesystem::absolute(
        options.output_path, path_error).lexically_normal();
    if (path_error || input_absolute == output_absolute) {
        std::cerr << "输出路径无效或与输入 OSV 相同\n";
        return 1;
    }
    const bool output_exists = pathEntryExists(output_absolute);
    auto aliases_input = sameExistingFile(input_absolute, output_absolute);
    if (!aliases_input) {
        return fail("检查输入/输出文件身份", aliases_input.status());
    }
    if (aliases_input.value()) {
        std::cerr << "输出路径与输入 OSV 指向同一文件（含符号/硬链接）\n";
        return 1;
    }
    if (output_exists && !options.overwrite) {
        std::cerr << "输出路径已存在或无法检查；请使用新路径或显式 --overwrite\n";
        return 1;
    }

    const auto begin = std::chrono::steady_clock::now();
    auto metadata_result =
        panostitchkit::readDjiVideoMetadata(options.input_path);
    if (!metadata_result) return fail("读取 DJI metadata",
                                      metadata_result.status());
    auto metadata = std::move(metadata_result).value();
    auto demux_result = OsvDemuxer::open(options.input_path);
    if (!demux_result) return fail("打开 OSV", demux_result.status());
    auto demuxer = std::move(demux_result).value();
    Status status = validateInputContracts(demuxer->info(), metadata,
                                           options.frame_count);
    if (!status) return fail("验证 OQ101 输入契约", status);

    auto capabilities = panostitchkit::queryVideoToolboxCapabilities();
    if (!capabilities) return fail("查询 VideoToolbox 能力",
                                   capabilities.status());
    if (!capabilities.value().hevc_hardware_decode ||
        !capabilities.value().hevc_main10_hardware_encode ||
        !capabilities.value().p010_video_range) {
        std::cerr << "当前机器没有完整 HEVC Main10/P010 硬编解能力\n";
        return 77;
    }

    NativePipeline pipeline;
    pipeline.target_frame_count = options.frame_count;
    pipeline.decoders[0].info = &demuxer->info().camera_streams[0];
    pipeline.decoders[1].info = &demuxer->info().camera_streams[1];
    for (std::size_t slot = 0; slot < pipeline.decoders.size(); ++slot) {
        VideoToolboxDecoderConfig config;
        config.parameter_sets = pipeline.decoders[slot].info->parameter_sets;
        config.output_format = pipeline.decoders[slot].info->pixel_format;
        config.color = pipeline.decoders[slot].info->color;
        config.require_hardware = true;
        auto decoder = VideoToolboxHevcDecoder::create(config);
        if (!decoder) return fail("创建双路 VideoToolbox 硬解码器",
                                  decoder.status());
        pipeline.decoders[slot].decoder = std::move(decoder).value();
        if (!pipeline.decoders[slot].decoder->hardwareAccelerated()) {
            std::cerr << "VideoToolbox 未确认双路硬件解码\n";
            return 1;
        }
    }

    status = pipeline.p010.initialize();
    if (!status) return fail("初始化原生 P010 Metal 会话", status);

    DjiOq101Main10StitcherOptions stitch_options;
    stitch_options.input_width = kExpectedInputWidth;
    stitch_options.input_height = kExpectedInputHeight;
    stitch_options.output_width = kExpectedOutputWidth;
    stitch_options.output_height = kExpectedOutputHeight;
    stitch_options.ai_backend = options.ai_backend;
    stitch_options.compute_backend = options.compute_backend;
    status = pipeline.stitcher.initialize(metadata, stitch_options);
    if (!status) return fail("初始化 OQ101 Main10 Stitcher", status);
    const auto stitch_config = pipeline.stitcher.configuration();
    if (stitch_config.output_width != kExpectedOutputWidth ||
        stitch_config.output_height != kExpectedOutputHeight ||
        pipeline.stitcher.metadataFrameCount() < options.frame_count) {
        std::cerr << "Stitcher 几何或 metadata frame count 不符合请求\n";
        return 1;
    }

    VideoToolboxEncoderConfig encoder_config;
    encoder_config.width = kExpectedOutputWidth;
    encoder_config.height = kExpectedOutputHeight;
    encoder_config.average_bitrate = options.bitrate;
    encoder_config.keyframe_interval = 60U;
    encoder_config.frame_rate_numerator = 30000U;
    encoder_config.frame_rate_denominator = 1001U;
    encoder_config.input_format =
        VideoToolboxPixelFormat::p010_video_range;
    encoder_config.color = VideoColorInfo{};
    encoder_config.real_time = false;
    encoder_config.allow_frame_reordering = false;
    encoder_config.require_hardware = true;
    auto encoder = VideoToolboxHevcEncoder::create(encoder_config);
    if (!encoder) return fail("创建 8K VideoToolbox Main10 编码器",
                              encoder.status());
    pipeline.encoder = std::move(encoder).value();
    if (!pipeline.encoder->hardwareAccelerated()) {
        std::cerr << "VideoToolbox 未确认 8K Main10 硬件编码\n";
        return 1;
    }

    HevcMp4MuxerConfig mux_config;
    mux_config.output_path = output_absolute.string();
    mux_config.overwrite_existing = options.overwrite;
    mux_config.width = kExpectedOutputWidth;
    mux_config.height = kExpectedOutputHeight;
    mux_config.time_base = {1, 30000};
    mux_config.frame_rate = {30000, 1001};
    auto muxer = HevcMp4Muxer::create(mux_config);
    if (!muxer) return fail("创建 video-only HEVC MP4 muxer",
                            muxer.status());
    pipeline.muxer = std::move(muxer).value();

    std::cerr << "native_pipeline=OSV_demux->VT_hardware_decode->Metal_P010"
                 "->GPU_OQ101_PanoRect_AI_CPST_EIS->Metal_P010"
                 "->VT_hardware_encode->MP4\n"
              << "video_only=1 audio_mux=0 frames=" << options.frame_count
              << " bitrate=" << options.bitrate << '\n';

    std::size_t scanned_packets = 0U;
    while ((pipeline.decoders[0].submitted_count < options.frame_count ||
            pipeline.decoders[1].submitted_count < options.frame_count) &&
           scanned_packets < kMaximumPacketsToScan) {
        auto packet_result = demuxer->readPacket();
        if (!packet_result) return fail("读取 OSV packet",
                                        packet_result.status());
        if (!packet_result.value().has_value()) break;
        ++scanned_packets;
        OsvDemuxedPacket& packet = *packet_result.value();
        auto* camera_packet = std::get_if<OsvCameraVideoPacket>(&packet);
        if (camera_packet == nullptr) continue;
        if (!sameTime(camera_packet->sample.pts,
                      camera_packet->sample.dts)) {
            std::cerr
                << "原生 OQ101 工具只接受无 B-frame 重排的 PTS=DTS 视频流\n";
            return 1;
        }
        const std::size_t slot =
            camera_packet->camera == OsvCamera::camera01_slave ? 0U : 1U;
        DecoderState& decoder = pipeline.decoders[slot];
        if (decoder.submitted_count >= options.frame_count) continue;
        if (decoder.submitted_count == 0U && !camera_packet->sample.keyframe) {
            std::cerr << "双路 camera 首包必须为同步帧\n";
            return 1;
        }
        status = pipeline.scheduler.registerSubmittedFrame(
            camera_packet->camera, camera_packet->sample.pts);
        if (!status) return fail("登记双路 demux PTS", status);
        std::vector<DecodedVideoFrame> completed;
        status = decoder.decoder->decode(camera_packet->sample, &completed);
        if (!status) return fail("提交 VideoToolbox 双路硬解", status);
        ++decoder.submitted_count;
        decoder.compressed_bytes += camera_packet->sample.data.size();
        status = consumeDecoded(slot, &completed, &pipeline);
        if (!status) return fail("消费异步硬解输出", status);
    }
    if (pipeline.decoders[0].submitted_count != options.frame_count ||
        pipeline.decoders[1].submitted_count != options.frame_count) {
        std::cerr << "OSV 在 EOF/安全上限前没有足够的双路视频帧\n";
        return 1;
    }

    status = pipeline.scheduler.endInput(OsvCamera::camera01_slave);
    if (!status) return fail("结束 slave 输入", status);
    status = pipeline.scheduler.endInput(OsvCamera::camera00_master);
    if (!status) return fail("结束 master 输入", status);
    for (std::size_t slot = 0; slot < pipeline.decoders.size(); ++slot) {
        status = finishDecoder(slot, &pipeline);
        if (!status) return fail("flush VideoToolbox 双路硬解", status);
    }
    status = processReadyPairs(&pipeline);
    if (!status) return fail("处理最终 PTS frame pair", status);
    status = pipeline.scheduler.finish();
    if (!status) return fail("完成双路 PTS 调度", status);
    if (pipeline.processed_frame_count != options.frame_count ||
        pipeline.decoders[0].output_count != options.frame_count ||
        pipeline.decoders[1].output_count != options.frame_count) {
        std::cerr << "双路解码或 Stitcher 最终帧数不一致\n";
        return 1;
    }

    std::vector<EncodedVideoSample> encoded_completed;
    status = pipeline.encoder->finish(&encoded_completed);
    if (!status) return fail("flush VideoToolbox Main10 编码", status);
    status = pipeline.encoded_output.ingest(&encoded_completed);
    if (!status) return fail("接收最终 Main10 样本", status);
    status = pipeline.encoded_output.drain(pipeline.muxer.get());
    if (!status) return fail("写最终 MP4 样本", status);
    status = pipeline.encoded_output.finish(options.frame_count);
    if (!status) return fail("完成编码输出调度", status);
    status = pipeline.muxer->finish();
    if (!status) return fail("完成 video-only MP4", status);

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
    const std::uint64_t peak_rss = peakResidentBytes();
    const double duration_seconds =
        static_cast<double>(options.frame_count * 1001U) / 30000.0;
    const auto p010_interop = pipeline.p010.gpuInteropInfo();
    std::cout << "dji_osv_main10_ok=1"
              << " video_only=1 audio_mux=0"
              << " frames=" << pipeline.processed_frame_count
              << " duration_seconds=" << std::fixed << std::setprecision(6)
              << duration_seconds
              << " input=3840x3840x2 output=7680x3840"
              << " frame_rate=30000/1001 time_base=1/30000"
              << " hardware_decode_camera01=1 hardware_decode_camera00=1"
              << " hardware_main10_encode=1"
              << " native_p010_metal=1 copy_to_p010_calls=0"
              << " gpu_native_input_output="
              << (pipeline.last_diagnostics.gpu_native_input_output ? 1 : 0)
              << " original_rgba16f_uploads="
              << pipeline.last_diagnostics.original_rgba16float_upload_count
              << " final_rgba16f_readbacks="
              << pipeline.last_diagnostics.final_rgba16float_readback_count
              << " pano_bgra8_readbacks="
              << pipeline.last_diagnostics.pano_bgra8_readback_count
              << " cylinder_seam_bgra8_uploads="
              << pipeline.last_diagnostics.cylinder_seam_bgra8_upload_count
              << " p010_gpu_decode_count="
              << p010_interop.gpu_decode_count
              << " p010_gpu_encode_count="
              << p010_interop.gpu_encode_count
              << " p010_cpu_readbacks="
              << p010_interop.cpu_readback_count
              << " p010_cpu_uploads="
              << p010_interop.cpu_upload_count
              << " ai_backend="
              << (options.ai_backend == DjiOq101Main10AiBackend::mnn
                      ? "mnn"
                      : "studio")
              << " compute_backend="
              << (options.compute_backend ==
                          DjiOq101Main10ComputeBackend::metal
                      ? "metal"
                      : "cpu")
              << " bitrate=" << options.bitrate
              << " decoded_compressed_bytes="
              << pipeline.decoders[0].compressed_bytes +
                     pipeline.decoders[1].compressed_bytes
              << " encoded_bytes=" << pipeline.encoded_output.compressedBytes()
              << " scanned_packets=" << scanned_packets
              << " p010_decode_ms=" << std::setprecision(3)
              << pipeline.p010_decode_ms
              << " stitch_ms=" << pipeline.stitch_ms
              << " p010_encode_ms=" << pipeline.p010_encode_ms
              << " elapsed_ms=" << elapsed_ms
              << " peak_rss_bytes=" << peak_rss
              << " rolling_changed="
              << pipeline.stitcher.rollingMeshChangedCount()
              << " global_changed="
              << pipeline.stitcher.globalMatrixChangedCount()
              << " output=" << output_absolute.string() << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        CommandLineOptions options;
        if (!parseCommandLine(argc, argv, &options)) {
            printUsage();
            return 2;
        }
        try {
            return run(options);
        } catch (const std::exception& exception) {
            std::cerr << "原生 OQ101 工具发生异常: " << exception.what()
                      << '\n';
            return 1;
        } catch (...) {
            std::cerr << "原生 OQ101 工具发生未知异常\n";
            return 1;
        }
    }
}
