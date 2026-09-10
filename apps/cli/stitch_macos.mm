#include "runtime_paths.hpp"
#include <mach-o/dyld.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pthread.h>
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

// This CLI performs an export explicitly initiated by the user. Declare the
// intent for Apple's P/E-core scheduler on all three pipeline threads.
void setExportThreadQos() {
    qos_class_t before=QOS_CLASS_UNSPECIFIED,after=QOS_CLASS_UNSPECIFIED;
    (void)pthread_get_qos_class_np(pthread_self(),&before,nullptr);
    const auto status=(before==QOS_CLASS_USER_INTERACTIVE||before==QOS_CLASS_USER_INITIATED)?0:pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    (void)pthread_get_qos_class_np(pthread_self(),&after,nullptr);
    const auto profile=std::getenv("PSK_PROFILE");
    if(profile && *profile=='1')std::cerr<<"profile export_qos_before="<<before
        <<" after="<<after<<" status="<<status<<'\n';
}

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
using panostitchkit::MetalRgba16FloatFrame;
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
    bool all_frames = true;
    std::size_t progress_every = 30U;
    std::uint32_t bitrate = kDefaultBitrate;
    std::optional<double> encoder_quality;
    bool encoder_speed_priority = false;
    bool overwrite = false;
    bool high_precision = false;
    DjiOq101Main10AiBackend ai_backend = DjiOq101Main10AiBackend::source;
    std::string resource_root;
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

bool parseEncoderQuality(const char* text, double* output) {
    if (text == nullptr || output == nullptr || *text == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' ||
        !std::isfinite(parsed) || parsed < 0.0 || parsed > 1.0) {
        return false;
    }
    *output = parsed;
    return true;
}

std::string encoderQualityLabel(const std::optional<double>& quality) {
    if (!quality.has_value()) return "default";
    std::ostringstream output;
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << *quality;
    return output.str();
}

bool parseCommandLine(int argc, char** argv, CommandLineOptions* output) {
    if (output == nullptr || argc < 3) return false;
    output->input_path = argv[1];
    output->output_path = argv[2];
    bool frame_range_set = false;
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--all-frames") {
            if (frame_range_set) return false;
            frame_range_set = true;
            output->all_frames = true;
        } else if (argument == "--progress-every" && index + 1 < argc) {
            std::uint64_t value = 0U;
            if (!parseUnsigned(argv[++index], std::numeric_limits<std::size_t>::max(), &value)) return false;
            output->progress_every = static_cast<std::size_t>(value);
        } else if (argument == "--frames" && index + 1 < argc) {
            if (frame_range_set) return false;
            frame_range_set = true;
            std::uint64_t value = 0U;
            if (!parseUnsigned(argv[++index],
                               std::numeric_limits<std::size_t>::max(),
                               &value)) {
                return false;
            }
            output->frame_count = static_cast<std::size_t>(value);
            output->all_frames = false;
        } else if (argument == "--bitrate" && index + 1 < argc) {
            std::uint64_t value = 0U;
            if (!parseUnsigned(argv[++index],
                               std::numeric_limits<std::uint32_t>::max(),
                               &value)) {
                return false;
            }
            output->bitrate = static_cast<std::uint32_t>(value);
        } else if (argument == "--encoder-speed-priority") {
            output->encoder_speed_priority = true;
        } else if (argument == "--encoder-quality" && index + 1 < argc) {
            double value = 0.0;
            if (!parseEncoderQuality(argv[++index], &value)) return false;
            output->encoder_quality = value;
        } else if (argument == "--resources" && index + 1 < argc) {
            output->resource_root = argv[++index];
        } else if (argument == "--backend" && index + 1 < argc) {
            const std::string value = argv[++index];
            if (value == "source") {
                output->ai_backend = DjiOq101Main10AiBackend::source;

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
        } else if (argument == "--high-precision") {
            output->high_precision = true;
        } else if (argument == "--overwrite") {
            output->overwrite = true;
        } else {
            return false;
        }
    }
    return !output->input_path.empty() && !output->output_path.empty() &&
        (!output->high_precision || output->ai_backend == DjiOq101Main10AiBackend::source);
}

void printUsage() {
    std::cerr
        << "usage: pano-stitch <input.OSV> <output.mp4>\n"
           "       [--frames N | --all-frames] [--progress-every N] [--high-precision] [--backend source] [--resources PATH]\n"
           "       [--compute-backend metal|cpu] [--bitrate bits_per_second]\n"
           "       [--encoder-quality 0..1] [--encoder-speed-priority]\n"
           "       [--overwrite]\n"
           "默认拼接完整视频，使用 source 后端并自动定位资源；可用 --resources 覆盖。\n"
           "注意：当前原生工具只输出视频轨，不复用 OSV 音频；未显式提供\n"
           "--encoder-quality 或 --encoder-speed-priority 时保留 VideoToolbox 默认码率/质量策略。\n"
           "速度优先可能改变压缩画质，不改变拼接算法、分辨率或帧率。\n";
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

// 导出流水线只保留第一个错误。失败会同时取消上下游队列，避免某个 worker
// 因有界队列已满而永久等待。
class PipelineFailure {
public:
    void set(Status status) {
        if (status.ok()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_.load(std::memory_order_relaxed)) return;
        status_ = std::move(status);
        failed_.store(true, std::memory_order_release);
    }

    bool failed() const noexcept {
        return failed_.load(std::memory_order_acquire);
    }

    Status status() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return status_;
    }

private:
    mutable std::mutex mutex_;
    std::atomic<bool> failed_{false};
    Status status_ = Status::success();
};

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity)
        : capacity_(std::max<std::size_t>(1U, capacity)) {}

    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    bool waitForSpace() {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] {
            return cancelled_ || closed_ || queue_.size() < capacity_;
        });
        return !cancelled_ && !closed_;
    }

    bool push(T&& value) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] {
            return cancelled_ || closed_ || queue_.size() < capacity_;
        });
        if (cancelled_ || closed_) return false;
        queue_.push_back(std::move(value));
        maximum_size_ = std::max(maximum_size_, queue_.size());
        not_empty_.notify_one();
        return true;
    }

    bool pop(T* output) {
        if (output == nullptr) return false;
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] {
            return cancelled_ || !queue_.empty() || closed_;
        });
        if (cancelled_ || queue_.empty()) return false;
        *output = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
        return true;
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void cancel() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
        queue_.clear();
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    std::size_t maximumSize() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return maximum_size_;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::deque<T> queue_;
    std::size_t maximum_size_ = 0U;
    bool closed_ = false;
    bool cancelled_ = false;
};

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

struct PreparedGpuFrame : panostitchkit::DjiOq101Main10GpuInput {
    std::int64_t pts_ticks = 0;
    VideoCodecTime pts;
    VideoCodecTime duration;
};

struct StitchedGpuFrame {
    std::size_t frame_index = 0U;
    VideoCodecTime pts;
    VideoCodecTime duration;
    VideoToolboxPixelBuffer panorama;
};

struct NativePipeline {
    std::array<DecoderState, 2> decoders;
    OsvDualCameraFrameScheduler scheduler;
    MetalP010Session p010;
    DjiOq101Main10Stitcher stitcher;
    std::unique_ptr<VideoToolboxHevcEncoder> encoder;
    std::unique_ptr<HevcMp4Muxer> muxer;
    EncodedOutputQueue encoded_output;
    std::size_t progress_every = 30U;
    std::size_t target_frame_count = 0U;
    std::size_t prepared_frame_count = 0U;
    std::size_t processed_frame_count = 0U;
    std::size_t scanned_packets = 0U;
    std::int32_t time_base_num = 1;
    std::int32_t time_base_den = 30000;
    std::int64_t expected_frame_duration_ticks = 1001;
    DjiOq101Main10FrameDiagnostics last_diagnostics;
    double p010_decode_ms = 0.0;
    double stitch_ms = 0.0;
    double p010_encode_ms = 0.0;
    double video_encode_submit_ms = 0.0;
    double mux_ms = 0.0;
    std::size_t prepared_queue_max_depth = 0U;
    std::size_t stitched_queue_max_depth = 0U;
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

Status validatePairTiming(const OsvDecodedFramePair& pair,
                          std::size_t frame_index,
                          const NativePipeline& pipeline,
                          std::int64_t* pts_ticks_output) {
    if (pts_ticks_output == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "PTS tick 输出为空");
    }
    auto slave_duration = exactTicks(
        pair.camera01_slave.duration, pipeline.time_base_num,
        pipeline.time_base_den, "slave duration");
    if (!slave_duration) return slave_duration.status();
    auto master_duration = exactTicks(
        pair.camera00_master.duration, pipeline.time_base_num,
        pipeline.time_base_den, "master duration");
    if (!master_duration) return master_duration.status();
    auto pts_ticks = exactTicks(pair.pts, pipeline.time_base_num,
                                pipeline.time_base_den, "pair PTS");
    if (!pts_ticks) return pts_ticks.status();
    const std::int64_t expected_pts =
        static_cast<std::int64_t>(frame_index) *
        pipeline.expected_frame_duration_ticks;
    if (slave_duration.value() != pipeline.expected_frame_duration_ticks ||
        master_duration.value() != pipeline.expected_frame_duration_ticks ||
        pts_ticks.value() != expected_pts) {
        return Status::error(
            ErrorCode::invalid_format,
            "双路 PTS/duration 与视频帧率及 metadata frame_index 不一致");
    }
    *pts_ticks_output = pts_ticks.value();
    return Status::success();
}

Status prepareReadyGpuPairs(
    NativePipeline* pipeline,
    BoundedQueue<PreparedGpuFrame>* prepared_queue) {
    if (pipeline == nullptr || prepared_queue == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU 预取流水线参数为空");
    }
    while (true) {
        auto ready = pipeline->scheduler.popReady();
        if (!ready) return ready.status();
        if (!ready.value().has_value()) return Status::success();
        if (pipeline->prepared_frame_count >= pipeline->target_frame_count) {
            return Status::error(ErrorCode::invalid_format,
                                 "解码器输出超过请求帧数");
        }

        // 先等队列空位再占用下一组双目 RGBA16F 槽。普通 NN 六槽池覆盖
        // 当前渲染、下一帧 AI 估计和一帧解码预取；其他路径仍用四槽。
        if (!prepared_queue->waitForSpace()) {
            return Status::error(ErrorCode::io_error,
                                 "GPU 预取队列已取消");
        }

        OsvDecodedFramePair pair = std::move(*ready.value());
        std::int64_t pts_ticks = 0;
        Status status = validatePairTiming(
            pair, pipeline->prepared_frame_count, *pipeline, &pts_ticks);
        if (!status) return status;

        const auto decode_start = std::chrono::steady_clock::now();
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
        pipeline->p010_decode_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - decode_start)
                .count();

        PreparedGpuFrame prepared;
        prepared.frame_index = pipeline->prepared_frame_count;
        prepared.pts_ticks = pts_ticks;
        prepared.pts = pair.pts;
        prepared.duration = pair.camera01_slave.duration;
        prepared.slave = std::move(slave_rgba).value();
        prepared.master = std::move(master_rgba).value();
        if (!prepared_queue->push(std::move(prepared))) {
            return Status::error(ErrorCode::io_error,
                                 "GPU 预取队列已关闭");
        }
        ++pipeline->prepared_frame_count;
    }
}

Status consumeDecodedForGpuPipeline(
    std::size_t slot,
    std::vector<DecodedVideoFrame>* completed,
    NativePipeline* pipeline,
    BoundedQueue<PreparedGpuFrame>* prepared_queue) {
    if (pipeline == nullptr || prepared_queue == nullptr ||
        slot >= pipeline->decoders.size() || completed == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU decode producer 参数非法");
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
    return prepareReadyGpuPairs(pipeline, prepared_queue);
}

Status finishDecoderForGpuPipeline(
    std::size_t slot,
    NativePipeline* pipeline,
    BoundedQueue<PreparedGpuFrame>* prepared_queue) {
    std::vector<DecodedVideoFrame> completed;
    Status status = pipeline->decoders[slot].decoder->drain(&completed);
    if (!status) return status;
    status = consumeDecodedForGpuPipeline(
        slot, &completed, pipeline, prepared_queue);
    if (!status) return status;
    status = pipeline->decoders[slot].decoder->finish(&completed);
    if (!status) return status;
    return consumeDecodedForGpuPipeline(
        slot, &completed, pipeline, prepared_queue);
}

Status producePreparedGpuFrames(
    OsvDemuxer* demuxer,
    NativePipeline* pipeline,
    BoundedQueue<PreparedGpuFrame>* prepared_queue,
    const PipelineFailure* failure) {
    if (demuxer == nullptr || pipeline == nullptr ||
        prepared_queue == nullptr || failure == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU decode producer 缺少依赖");
    }

    while ((pipeline->decoders[0].submitted_count <
                pipeline->target_frame_count ||
            pipeline->decoders[1].submitted_count <
                pipeline->target_frame_count) &&
           pipeline->scanned_packets < kMaximumPacketsToScan) {
        if (failure->failed()) return Status::success();
        auto packet_result = demuxer->readPacket();
        if (!packet_result) return packet_result.status();
        if (!packet_result.value().has_value()) break;
        ++pipeline->scanned_packets;
        OsvDemuxedPacket& packet = *packet_result.value();
        auto* camera_packet = std::get_if<OsvCameraVideoPacket>(&packet);
        if (camera_packet == nullptr) continue;
        if (!sameTime(camera_packet->sample.pts,
                      camera_packet->sample.dts)) {
            return Status::error(
                ErrorCode::invalid_format,
                "原生 OQ101 工具只接受无 B-frame 重排的 PTS=DTS 视频流");
        }
        const std::size_t slot =
            camera_packet->camera == OsvCamera::camera01_slave ? 0U : 1U;
        DecoderState& decoder = pipeline->decoders[slot];
        if (decoder.submitted_count >= pipeline->target_frame_count) continue;
        if (decoder.submitted_count == 0U &&
            !camera_packet->sample.keyframe) {
            return Status::error(ErrorCode::invalid_format,
                                 "双路 camera 首包必须为同步帧");
        }
        Status status = pipeline->scheduler.registerSubmittedFrame(
            camera_packet->camera, camera_packet->sample.pts);
        if (!status) return status;
        std::vector<DecodedVideoFrame> completed;
        status = decoder.decoder->decode(camera_packet->sample, &completed);
        if (!status) return status;
        ++decoder.submitted_count;
        decoder.compressed_bytes += camera_packet->sample.data.size();
        status = consumeDecodedForGpuPipeline(
            slot, &completed, pipeline, prepared_queue);
        if (!status) return status;
    }
    if (failure->failed()) return Status::success();
    if (pipeline->decoders[0].submitted_count !=
            pipeline->target_frame_count ||
        pipeline->decoders[1].submitted_count !=
            pipeline->target_frame_count) {
        return Status::error(
            ErrorCode::invalid_format,
            "OSV 在 EOF/安全上限前没有足够的双路视频帧");
    }

    Status status = pipeline->scheduler.endInput(OsvCamera::camera01_slave);
    if (!status) return status;
    status = pipeline->scheduler.endInput(OsvCamera::camera00_master);
    if (!status) return status;
    for (std::size_t slot = 0U; slot < pipeline->decoders.size(); ++slot) {
        status = finishDecoderForGpuPipeline(
            slot, pipeline, prepared_queue);
        if (!status) return status;
    }
    status = prepareReadyGpuPairs(pipeline, prepared_queue);
    if (!status) return status;
    status = pipeline->scheduler.finish();
    if (!status) return status;
    if (pipeline->prepared_frame_count != pipeline->target_frame_count ||
        pipeline->decoders[0].output_count != pipeline->target_frame_count ||
        pipeline->decoders[1].output_count != pipeline->target_frame_count) {
        return Status::error(
            ErrorCode::invalid_format,
            "双路解码或 GPU 预取最终帧数不一致");
    }
    return Status::success();
}

Status finishEncoderAndMux(NativePipeline* pipeline) {
    std::vector<EncodedVideoSample> completed;
    Status status = pipeline->encoder->finish(&completed);
    if (!status) return withContext("flush VideoToolbox Main10", status);
    status = pipeline->encoded_output.ingest(&completed);
    if (!status) return status;
    status = pipeline->encoded_output.drain(pipeline->muxer.get());
    if (!status) return withContext("写最终 MP4 样本", status);
    status = pipeline->encoded_output.finish(pipeline->target_frame_count);
    if (!status) return status;
    status = pipeline->muxer->finish();
    if (!status) return withContext("完成 video-only MP4", status);
    return Status::success();
}

Status encodeStitchedGpuFrames(
    NativePipeline* pipeline,
    BoundedQueue<StitchedGpuFrame>* stitched_queue,
    const PipelineFailure* failure) {
    if (pipeline == nullptr || stitched_queue == nullptr ||
        failure == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU encode worker 缺少依赖");
    }
    std::size_t consumed_count = 0U;
    StitchedGpuFrame frame;
    while (stitched_queue->pop(&frame)) {
        if (frame.frame_index != consumed_count || !frame.panorama.valid()) {
            return Status::error(
                ErrorCode::invalid_format,
                "GPU encode worker 收到乱序或无效的全景帧");
        }

        Status status = pipeline->encoded_output.expect(frame.pts);
        if (!status) return status;
        std::vector<EncodedVideoSample> completed;
        const auto encode_start = std::chrono::steady_clock::now();
        status = pipeline->encoder->encode(
            frame.panorama, frame.pts, frame.duration, &completed);
        pipeline->video_encode_submit_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - encode_start)
                .count();
        if (!status) return withContext("VideoToolbox Main10 编码", status);

        const auto mux_start = std::chrono::steady_clock::now();
        status = pipeline->encoded_output.ingest(&completed);
        if (!status) return status;
        status = pipeline->encoded_output.drain(pipeline->muxer.get());
        pipeline->mux_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - mux_start)
                .count();
        if (!status) return withContext("HEVC MP4 mux", status);
        ++consumed_count;
        frame = {};
    }

    if (failure->failed()) return Status::success();
    if (consumed_count != pipeline->target_frame_count) {
        return Status::error(ErrorCode::invalid_format,
                             "GPU encode worker 在目标帧数前结束");
    }
    return finishEncoderAndMux(pipeline);
}

Status runMetalPipelinedExport(OsvDemuxer* demuxer,
                               NativePipeline* pipeline) {
    if (demuxer == nullptr || pipeline == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "Metal 流水线缺少 demuxer 或状态");
    }
    const auto configuration=pipeline->stitcher.configuration();
    const bool ai_lookahead=configuration.ai_backend==DjiOq101Main10AiBackend::source&&!configuration.high_precision;
    const auto interop = pipeline->p010.gpuInteropInfo();
    if (interop.gpu_decode_pool_capacity < (ai_lookahead?6U:4U)) {
        return Status::error(
            ErrorCode::unsupported,
            "Metal 流水线的有界 RGBA16F 预取槽不足");
    }

    BoundedQueue<PreparedGpuFrame> prepared_queue(1U);
    BoundedQueue<StitchedGpuFrame> stitched_queue(1U);
    PipelineFailure failure;
    const auto signal_failure = [&](Status status) {
        failure.set(std::move(status));
        prepared_queue.cancel();
        stitched_queue.cancel();
    };

    std::thread producer;
    std::thread encoder;
    struct WorkerJoinGuard {
        std::thread& producer;
        std::thread& encoder;
        BoundedQueue<PreparedGpuFrame>& prepared_queue;
        BoundedQueue<StitchedGpuFrame>& stitched_queue;
        bool armed = true;

        ~WorkerJoinGuard() noexcept {
            if (!armed) return;
            prepared_queue.cancel();
            stitched_queue.cancel();
            if (producer.joinable()) producer.join();
            if (encoder.joinable()) encoder.join();
        }

        void dismiss() noexcept { armed = false; }
    } worker_guard{producer, encoder, prepared_queue, stitched_queue};
    try {
        producer = std::thread([&] {
            setExportThreadQos();
            @autoreleasepool {
                try {
                    Status status = producePreparedGpuFrames(
                        demuxer, pipeline, &prepared_queue, &failure);
                    if (!status) signal_failure(withContext(
                        "双路 demux/硬解/P010 预取", status));
                } catch (const std::exception& exception) {
                    signal_failure(Status::error(
                        ErrorCode::io_error,
                        std::string("GPU decode producer 异常：") +
                            exception.what()));
                } catch (...) {
                    signal_failure(Status::error(
                        ErrorCode::io_error,
                        "GPU decode producer 未知异常"));
                }
                prepared_queue.close();
            }
        });
        encoder = std::thread([&] {
            setExportThreadQos();
            @autoreleasepool {
                try {
                    Status status = encodeStitchedGpuFrames(
                        pipeline, &stitched_queue, &failure);
                    if (!status) signal_failure(withContext(
                        "P010/VideoToolbox/MP4 worker", status));
                } catch (const std::exception& exception) {
                    signal_failure(Status::error(
                        ErrorCode::io_error,
                        std::string("GPU encode worker 异常：") +
                            exception.what()));
                } catch (...) {
                    signal_failure(Status::error(
                        ErrorCode::io_error,
                        "GPU encode worker 未知异常"));
                }
            }
        });
    } catch (const std::exception& exception) {
        signal_failure(Status::error(
            ErrorCode::io_error,
            std::string("无法创建导出 worker：") + exception.what()));
        return failure.status();
    }

    std::shared_ptr<PreparedGpuFrame> carried;
    try {
        while (pipeline->processed_frame_count <
                   pipeline->target_frame_count &&
               !failure.failed()) {
            // 先等待下游空位，使编码器 P010 pool 的客户端在途帧严格有界。
            if (!stitched_queue.waitForSpace()) break;
            auto current=std::move(carried);
            if(!current){PreparedGpuFrame popped;if(!prepared_queue.pop(&popped))break;current=std::make_shared<PreparedGpuFrame>(std::move(popped));}
            std::shared_ptr<PreparedGpuFrame> next;
            if(ai_lookahead&&current->frame_index+1<pipeline->target_frame_count){
                PreparedGpuFrame popped;if(!prepared_queue.pop(&popped))break;
                next=std::make_shared<PreparedGpuFrame>(std::move(popped));
            }
            auto& prepared=*current;
            if (prepared.frame_index != pipeline->processed_frame_count) {
                signal_failure(Status::error(
                    ErrorCode::invalid_format,
                    "Stitcher 收到乱序的 GPU 预取帧"));
                break;
            }

            const auto stitch_start = std::chrono::steady_clock::now();
            auto stitched = pipeline->stitcher.processGpuFrameToEncoderP010(
                prepared.frame_index, prepared.slave, prepared.master,
                pipeline->p010, *pipeline->encoder,next);
            carried=std::move(next);
            const auto stitch_end = std::chrono::steady_clock::now();
            const double frame_ms =
                std::chrono::duration<double, std::milli>(
                    stitch_end - stitch_start)
                    .count();
            pipeline->stitch_ms += frame_ms;
            if (!stitched) {
                signal_failure(withContext(
                    "OQ101 Main10 GPU 常驻拼接/EIS", stitched.status()));
                break;
            }
            auto result = std::move(stitched).value();
            const auto stitch_config = pipeline->stitcher.configuration();
            if (!result.panorama.valid() ||
                result.panorama.width() != stitch_config.output_width ||
                result.panorama.height() != stitch_config.output_height ||
                result.panorama.pixelFormat() !=
                    VideoToolboxPixelFormat::p010_video_range) {
                signal_failure(Status::error(
                    ErrorCode::invalid_format,
                    "GPU Stitcher 的 P010 输出格式/尺寸与初始化配置不一致"));
                break;
            }

            StitchedGpuFrame output;
            output.frame_index = prepared.frame_index;
            output.pts = prepared.pts;
            output.duration = prepared.duration;
            output.panorama = std::move(result.panorama);
            pipeline->last_diagnostics = result.diagnostics;
            if (!stitched_queue.push(std::move(output))) break;
            ++pipeline->processed_frame_count;
            // 默认每 30 帧报告；TUI 可请求逐帧更新。
            if (pipeline->processed_frame_count == 1U ||
                pipeline->processed_frame_count ==
                    pipeline->target_frame_count ||
                (pipeline->processed_frame_count % pipeline->progress_every) == 0U) {
                std::cerr << "frame=" << pipeline->processed_frame_count << '/'
                          << pipeline->target_frame_count
                          << " pts=" << prepared.pts_ticks << '/'
                          << pipeline->time_base_den
                          << " stitch_ms=" << std::fixed
                          << std::setprecision(3) << frame_ms << '\n';
            }
        }

        if (!failure.failed() &&
            pipeline->processed_frame_count != pipeline->target_frame_count) {
            signal_failure(Status::error(
                ErrorCode::invalid_format,
                "GPU decode producer 在目标帧数前结束"));
        }
    } catch (const std::exception& exception) {
        signal_failure(Status::error(
            ErrorCode::io_error,
            std::string("GPU stitch 主流水线异常：") + exception.what()));
    } catch (...) {
        signal_failure(Status::error(
            ErrorCode::io_error,
            "GPU stitch 主流水线未知异常"));
    }
    if (!failure.failed()) stitched_queue.close();
    if (producer.joinable()) producer.join();
    if (encoder.joinable()) encoder.join();
    worker_guard.dismiss();
    pipeline->prepared_queue_max_depth = prepared_queue.maximumSize();
    pipeline->stitched_queue_max_depth = stitched_queue.maximumSize();

    if (failure.failed()) return failure.status();
    if (pipeline->prepared_frame_count != pipeline->target_frame_count ||
        pipeline->processed_frame_count != pipeline->target_frame_count ||
        pipeline->encoded_output.writtenCount() !=
            pipeline->target_frame_count) {
        return Status::error(ErrorCode::invalid_format,
                             "有界 GPU 导出流水线最终帧数不一致");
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
                "双路 PTS/duration 与视频帧率及 metadata frame_index 不一致");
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
    // Unknown product layouts can still expose generic IMU records while
    // leaving sensor timing/calibration unset. Diagnose the product first;
    // substituting video fps would hide an unsupported calibration/EIS path.
    if (!((metadata.product_schema == "oq101" && metadata.product_name == "Osmo 360") ||
          (metadata.product_schema == "oq102" && metadata.product_name == "Osmo 360 II"))) {
        return Status::error(
            ErrorCode::unsupported,
            "当前拼接入口支持 OQ101 / Osmo 360 与 OQ102 / Osmo 360 II；素材声明 product=" +
                (metadata.product_name.empty() ? std::string("<missing>") : metadata.product_name) +
                ", proto=" +
                (metadata.proto_file_name.empty() ? std::string("<missing>") : metadata.proto_file_name) +
                "。此机型的元数据、标定和 EIS 算法尚未适配，不能套用 OQ101 参数。");
    }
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
    const auto fps=slave.r_frame_rate;const auto tb=slave.time_base;
    if(fps.numerator<=0||fps.denominator<=0||tb.numerator<=0||tb.denominator<=0||
       master.time_base.numerator!=tb.numerator||master.time_base.denominator!=tb.denominator||
       master.r_frame_rate.numerator!=fps.numerator||master.r_frame_rate.denominator!=fps.denominator||
       slave.average_frame_rate.numerator!=fps.numerator||slave.average_frame_rate.denominator!=fps.denominator||
       master.average_frame_rate.numerator!=fps.numerator||master.average_frame_rate.denominator!=fps.denominator||
       (std::int64_t(tb.denominator)*fps.denominator)%(std::int64_t(tb.numerator)*fps.numerator)!=0||
       (std::int64_t(tb.denominator)*fps.denominator)/(std::int64_t(tb.numerator)*fps.numerator)<=0)
        return Status::error(ErrorCode::unsupported,"Dual streams require identical constant frame rates and integral timestamp ticks per frame");
    if (!metadata.sensor_frame_rate || !std::isfinite(*metadata.sensor_frame_rate) ||
        *metadata.sensor_frame_rate <= 0.0F) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 元数据缺少有效 sensorFrameRate；不能从视频帧率代填 EIS 时序");
    }
    const double video_fps = double(fps.numerator) / fps.denominator;
    if (std::abs(double(*metadata.sensor_frame_rate) - video_fps) >
        std::max(0.001, 1e-4 * video_fps)) {
        return Status::error(ErrorCode::invalid_format,
                             "传感器与视频帧率不一致：sensorFrameRate=" +
                                 std::to_string(*metadata.sensor_frame_rate) +
                                 ", videoFrameRate=" + std::to_string(video_fps));
    }
    if (requested_frames > metadata.imu_frames.size()) {
        return Status::error(ErrorCode::invalid_format,
                             "请求的视频帧数超过 IMU 元数据范围：requested=" +
                                 std::to_string(requested_frames) +
                                 ", imuFrames=" + std::to_string(metadata.imu_frames.size()));
    }
    return Status::success();
}

std::uint64_t peakResidentBytes() noexcept {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0) return 0U;
    return static_cast<std::uint64_t>(usage.ru_maxrss);
}

// The existing native decoder contract submits one HEVC packet per frame.
// Count both tracks to EOF rather than guessing from duration or IMU length.
panostitchkit::Result<std::size_t> countAllFrames(const std::string& input) {
    auto opened = OsvDemuxer::open(input);
    if (!opened) return opened.status();
    auto demuxer = std::move(opened).value();
    std::array<std::size_t, 2> counts{};
    for (std::size_t scanned = 0; scanned < kMaximumPacketsToScan; ++scanned) {
        auto packet = demuxer->readPacket();
        if (!packet) return packet.status();
        if (!packet.value()) {
            if (counts[0] == 0 || counts[0] != counts[1])
                return Status::error(ErrorCode::invalid_format, "双路视频帧数为空或不一致");
            return counts[0];
        }
        if (const auto* camera = std::get_if<OsvCameraVideoPacket>(&*packet.value()))
            ++counts[camera->camera == OsvCamera::camera01_slave ? 0U : 1U];
    }
    return Status::error(ErrorCode::unsupported, "视频超过原生工具的 packet 扫描上限");
}

int run(CommandLineOptions options) {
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
    if (options.all_frames) {
        std::cerr << "stage=counting_frames\n";
        auto count = countAllFrames(options.input_path);
        if (!count) return fail("统计完整视频帧数", count.status());
        options.frame_count = count.value();
    }
    std::cerr << "stage=initializing total=" << options.frame_count << '\n';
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
    if (!status) return fail("验证全景输入契约", status);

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
    pipeline.progress_every = options.progress_every;
    const auto frame_rate=demuxer->info().camera_streams[0].r_frame_rate;
    const auto time_base=demuxer->info().camera_streams[0].time_base;
    pipeline.time_base_num=time_base.numerator;pipeline.time_base_den=time_base.denominator;
    pipeline.expected_frame_duration_ticks=(std::int64_t(time_base.denominator)*frame_rate.denominator)/(std::int64_t(time_base.numerator)*frame_rate.numerator);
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

    if(options.ai_backend==DjiOq101Main10AiBackend::source&&!options.high_precision){
        status=pipeline.p010.setGpuDecodePoolCapacity(6);
        if(!status)return fail("配置三帧有界 GPU 输入池",status);
    }
    status = pipeline.p010.initialize();
    if (!status) return fail("初始化原生 P010 Metal 会话", status);

    DjiOq101Main10StitcherOptions stitch_options;
    stitch_options.input_width = kExpectedInputWidth;
    stitch_options.input_height = kExpectedInputHeight;
    stitch_options.output_width = kExpectedOutputWidth;
    stitch_options.output_height = kExpectedOutputHeight;
    stitch_options.ai_backend = options.ai_backend;
    stitch_options.high_precision = options.high_precision;
    if(options.ai_backend==DjiOq101Main10AiBackend::source){
        if(options.resource_root.empty()){std::cerr<<"Source backend requires --resources pointing to the 1.2.11 snapshot\n";return 1;}
        stitch_options.resource_root=std::filesystem::absolute(options.resource_root).string();
        stitch_options.dji_studio_application="/nonexistent/DJI Studio.app";
    }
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
    encoder_config.frame_rate_numerator = frame_rate.numerator;
    encoder_config.frame_rate_denominator = frame_rate.denominator;
    encoder_config.input_format =
        VideoToolboxPixelFormat::p010_video_range;
    encoder_config.color = VideoColorInfo{};
    // 有界 worker 会持续向 8K Main10 硬编提交帧。实时模式避免离线质量队列
    // 在 VTCompressionSessionEncodeFrame 内形成约 50 ms/帧的同步背压；码率、
    // profile、关键帧间隔与禁止重排契约保持不变。
    const bool encoder_realtime =
        options.compute_backend == DjiOq101Main10ComputeBackend::metal;
    encoder_config.real_time = encoder_realtime;
    // quality 会改变 VideoToolbox 的率控/画质语义，只接受调用方显式选择；
    // 不把特定设备、特定素材上校准出的性能档位偷设为 SDK 默认值。
    encoder_config.quality = options.encoder_quality;
    encoder_config.prioritize_encoding_speed_over_quality = options.encoder_speed_priority;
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
    mux_config.time_base = {time_base.numerator,time_base.denominator};
    mux_config.frame_rate = {frame_rate.numerator,frame_rate.denominator};
    auto muxer = HevcMp4Muxer::create(mux_config);
    if (!muxer) return fail("创建 video-only HEVC MP4 muxer",
                            muxer.status());
    pipeline.muxer = std::move(muxer).value();

    std::cerr << "native_pipeline=OSV_demux->VT_hardware_decode->Metal_P010"
                 "->GPU_OQ101_PanoRect_AI_CPST_EIS->Metal_P010"
                 "->VT_hardware_encode->MP4\n"
              << "video_only=1 audio_mux=0 frames=" << options.frame_count
              << " bitrate=" << options.bitrate
              << " encoder_realtime=" << (encoder_realtime ? 1 : 0)
              << " encoder_speed_priority=" << (options.encoder_speed_priority ? 1 : 0)
              << " encoder_quality="
              << encoderQualityLabel(options.encoder_quality)
              << '\n';

    if (options.compute_backend == DjiOq101Main10ComputeBackend::metal) {
        status = runMetalPipelinedExport(demuxer.get(), &pipeline);
        if (!status) return fail("执行有界 GPU 导出流水线", status);
    } else {
    while ((pipeline.decoders[0].submitted_count < options.frame_count ||
            pipeline.decoders[1].submitted_count < options.frame_count) &&
           pipeline.scanned_packets < kMaximumPacketsToScan) {
        auto packet_result = demuxer->readPacket();
        if (!packet_result) return fail("读取 OSV packet",
                                        packet_result.status());
        if (!packet_result.value().has_value()) break;
        ++pipeline.scanned_packets;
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
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
    const std::uint64_t peak_rss = peakResidentBytes();
    const double duration_seconds =
        static_cast<double>(options.frame_count) * frame_rate.denominator / frame_rate.numerator;
    const auto p010_interop = pipeline.p010.gpuInteropInfo();
    if (options.compute_backend == DjiOq101Main10ComputeBackend::metal &&
        (p010_interop.gpu_decode_count != options.frame_count * 2U ||
         p010_interop.gpu_encode_count != options.frame_count ||
         p010_interop.global_rotation_p010_encode_count !=
             options.frame_count ||
         p010_interop.cpu_readback_count != 0U ||
         p010_interop.cpu_upload_count != 0U)) {
        std::cerr << "GPU P010 主链计数不符合零 CPU 边界契约\n";
        return 1;
    }
    if(options.ai_backend==DjiOq101Main10AiBackend::source){
        for(unsigned i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","DualStitcher.framework","PanoPreview","libdInfer","libMNN","ml_fis.framework","openmcv2.framework"})if(path.find(name)!=std::string::npos){std::cerr<<"Source run loaded private runtime: "<<path<<'\n';return 1;}}
    }
    std::cout << "dji_osv_main10_ok=1"
              << " video_only=1 audio_mux=0"
              << " frames=" << pipeline.processed_frame_count
              << " duration_seconds=" << std::fixed << std::setprecision(6)
              << duration_seconds
              << " input=3840x3840x2 output=7680x3840"
              << " frame_rate=" << frame_rate.numerator << '/' << frame_rate.denominator
              << " time_base=" << time_base.numerator << '/' << time_base.denominator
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
              << " global_rotation_p010_encode_count="
              << p010_interop.global_rotation_p010_encode_count
              << " p010_cpu_readbacks="
              << p010_interop.cpu_readback_count
              << " p010_cpu_uploads="
              << p010_interop.cpu_upload_count
              << " high_precision=" << (options.high_precision ? 1 : 0)
              << " ai_backend="
              << (options.ai_backend == DjiOq101Main10AiBackend::mnn
                      ? "mnn"
                      : options.ai_backend == DjiOq101Main10AiBackend::source ? "source" : "studio")
              << " compute_backend="
              << (options.compute_backend ==
                          DjiOq101Main10ComputeBackend::metal
                      ? "metal"
                      : "cpu")
              << " bitrate=" << options.bitrate
              << " encoder_realtime=" << (encoder_realtime ? 1 : 0)
              << " encoder_speed_priority=" << (options.encoder_speed_priority ? 1 : 0)
              << " encoder_quality="
              << encoderQualityLabel(options.encoder_quality)
              << " decoded_compressed_bytes="
              << pipeline.decoders[0].compressed_bytes +
                     pipeline.decoders[1].compressed_bytes
              << " encoded_bytes=" << pipeline.encoded_output.compressedBytes()
              << " scanned_packets=" << pipeline.scanned_packets
              << " p010_decode_ms=" << std::setprecision(3)
              << pipeline.p010_decode_ms
              << " stitch_ms=" << pipeline.stitch_ms
              << " p010_encode_ms=" << pipeline.p010_encode_ms
              << " video_encode_submit_ms="
              << pipeline.video_encode_submit_ms
              << " mux_ms=" << pipeline.mux_ms
              << " prepared_queue_max_depth="
              << pipeline.prepared_queue_max_depth
              << " stitched_queue_max_depth="
              << pipeline.stitched_queue_max_depth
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
        try {
            if (argc == 2 && std::string(argv[1]) == "--help") {
                printUsage();
                return 0;
            }
            if (argc == 2 && std::string(argv[1]) == "--version") {
                std::cout << "PanoStitchKit " << PSK_VERSION << '\n';
                return 0;
            }
            if (argc == 2 && std::string(argv[1]) == "--check-resources")
                return psk_cli::checkResources();
            CommandLineOptions options;
            options.resource_root = psk_cli::resourceRoot();
            if (!parseCommandLine(argc, argv, &options)) {
                printUsage();
                return 2;
            }
            setExportThreadQos();
            return run(options);
        } catch (const std::exception& exception) {
            std::cerr << "pano-stitch: " << exception.what() << '\n';
            return 1;
        } catch (...) {
            std::cerr << "pano-stitch: unknown error\n";
            return 1;
        }
    }
}
