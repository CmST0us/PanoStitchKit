#include "panostitchkit/hw_video_codec.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "hevc_annexb.hpp"
#include "hw_video_codec_validation.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/log.h>
#include <libavutil/pixdesc.h>
}

namespace panostitchkit {
namespace {

struct BackendPlan {
    HwVideoCodecBackend backend;
    AVHWDeviceType device_type;
    const char* encoder_name;
    const char* decoder_name;
    AVPixelFormat hw_pixel_format;
    bool hardware;
};

// software 只用于没有 GPU 的构建机验证比特流契约；require_hardware=true 时
// 不会被自动选中。
constexpr BackendPlan kBackendPlans[] = {
    {HwVideoCodecBackend::vaapi, AV_HWDEVICE_TYPE_VAAPI, "hevc_vaapi", "hevc",
     AV_PIX_FMT_VAAPI, true},
    {HwVideoCodecBackend::cuda, AV_HWDEVICE_TYPE_CUDA, "hevc_nvenc",
     "hevc_cuvid", AV_PIX_FMT_CUDA, true},
    {HwVideoCodecBackend::software, AV_HWDEVICE_TYPE_NONE, "libx265", "hevc",
     AV_PIX_FMT_NONE, false},
};

const BackendPlan* planFor(HwVideoCodecBackend backend) {
    for (const auto& plan : kBackendPlans) {
        if (plan.backend == backend) return &plan;
    }
    return nullptr;
}

std::string averrorText(int code) {
    char buffer[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, buffer, sizeof(buffer));
    return buffer;
}

Status averrorStatus(const char* stage, int code) {
    return Status::error(ErrorCode::io_error,
                         std::string(stage) + " 失败: " + averrorText(code));
}

// 打开 hwdevice；device 为空时让 FFmpeg 走默认枚举。
Result<AVBufferRef*> openHwDevice(AVHWDeviceType type,
                                  const std::string& device) {
    AVBufferRef* context = nullptr;
    const int status = av_hwdevice_ctx_create(
        &context, type, device.empty() ? nullptr : device.c_str(), nullptr, 0);
    if (status < 0) {
        return Status::error(
            ErrorCode::unsupported,
            std::string("无法打开 ") + av_hwdevice_get_type_name(type) +
                " 设备: " + averrorText(status));
    }
    return context;
}

// P010：10 位有效值位于 uint16 的高 10 位。libx265 只接受 YUV420P10LE 的
// 低位对齐平面，因此软件路径需要显式移位与 UV 解交错。
void copyP010ToFrame(const P010FrameView& source, AVFrame* frame) {
    const std::uint32_t width = source.width;
    const std::uint32_t height = source.height;
    if (frame->format == AV_PIX_FMT_P010LE) {
        for (std::uint32_t y = 0; y < height; ++y) {
            std::memcpy(frame->data[0] + y * frame->linesize[0],
                        reinterpret_cast<const std::uint8_t*>(source.y_plane) +
                            y * source.y_stride_bytes,
                        static_cast<std::size_t>(width) * 2U);
        }
        for (std::uint32_t y = 0; y < height / 2U; ++y) {
            std::memcpy(frame->data[1] + y * frame->linesize[1],
                        reinterpret_cast<const std::uint8_t*>(source.uv_plane) +
                            y * source.uv_stride_bytes,
                        static_cast<std::size_t>(width) * 2U);
        }
        return;
    }
    // AV_PIX_FMT_YUV420P10LE
    for (std::uint32_t y = 0; y < height; ++y) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(source.y_plane) +
            y * source.y_stride_bytes);
        auto* target = reinterpret_cast<std::uint16_t*>(
            frame->data[0] + y * frame->linesize[0]);
        for (std::uint32_t x = 0; x < width; ++x) {
            target[x] = static_cast<std::uint16_t>(row[x] >> 6);
        }
    }
    for (std::uint32_t y = 0; y < height / 2U; ++y) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(source.uv_plane) +
            y * source.uv_stride_bytes);
        auto* cb = reinterpret_cast<std::uint16_t*>(
            frame->data[1] + y * frame->linesize[1]);
        auto* cr = reinterpret_cast<std::uint16_t*>(
            frame->data[2] + y * frame->linesize[2]);
        for (std::uint32_t x = 0; x < width / 2U; ++x) {
            cb[x] = static_cast<std::uint16_t>(row[x * 2U] >> 6);
            cr[x] = static_cast<std::uint16_t>(row[x * 2U + 1U] >> 6);
        }
    }
}

Result<P010Frame> frameToP010(const AVFrame* frame) {
    if (frame->width <= 0 || frame->height <= 0) {
        return Status::error(ErrorCode::invalid_format,
                             "解码输出帧尺寸无效");
    }
    P010Frame output;
    output.width = static_cast<std::uint32_t>(frame->width);
    output.height = static_cast<std::uint32_t>(frame->height);
    output.y_plane.resize(static_cast<std::size_t>(frame->width) *
                          static_cast<std::size_t>(frame->height));
    output.uv_plane.resize(static_cast<std::size_t>(frame->width) *
                           static_cast<std::size_t>(frame->height / 2));
    if (frame->format == AV_PIX_FMT_P010LE) {
        for (int y = 0; y < frame->height; ++y) {
            std::memcpy(output.y_plane.data() +
                            static_cast<std::size_t>(y) * frame->width,
                        frame->data[0] + y * frame->linesize[0],
                        static_cast<std::size_t>(frame->width) * 2U);
        }
        for (int y = 0; y < frame->height / 2; ++y) {
            std::memcpy(output.uv_plane.data() +
                            static_cast<std::size_t>(y) * frame->width,
                        frame->data[1] + y * frame->linesize[1],
                        static_cast<std::size_t>(frame->width) * 2U);
        }
        return output;
    }
    if (frame->format != AV_PIX_FMT_YUV420P10LE) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("解码输出不是 P010/YUV420P10LE，而是 ") +
                av_get_pix_fmt_name(static_cast<AVPixelFormat>(frame->format)));
    }
    for (int y = 0; y < frame->height; ++y) {
        const auto* row = reinterpret_cast<const std::uint16_t*>(
            frame->data[0] + y * frame->linesize[0]);
        std::uint16_t* target =
            output.y_plane.data() + static_cast<std::size_t>(y) * frame->width;
        for (int x = 0; x < frame->width; ++x) {
            target[x] = static_cast<std::uint16_t>(row[x] << 6);
        }
    }
    for (int y = 0; y < frame->height / 2; ++y) {
        const auto* cb = reinterpret_cast<const std::uint16_t*>(
            frame->data[1] + y * frame->linesize[1]);
        const auto* cr = reinterpret_cast<const std::uint16_t*>(
            frame->data[2] + y * frame->linesize[2]);
        std::uint16_t* target =
            output.uv_plane.data() + static_cast<std::size_t>(y) * frame->width;
        for (int x = 0; x < frame->width / 2; ++x) {
            target[x * 2] = static_cast<std::uint16_t>(cb[x] << 6);
            target[x * 2 + 1] = static_cast<std::uint16_t>(cr[x] << 6);
        }
    }
    return output;
}

AVColorPrimaries toAvPrimaries(VideoColorPrimaries value) {
    return value == VideoColorPrimaries::bt2020 ? AVCOL_PRI_BT2020
                                                : AVCOL_PRI_BT709;
}

AVColorTransferCharacteristic toAvTransfer(VideoTransferFunction value) {
    switch (value) {
        case VideoTransferFunction::pq:
            return AVCOL_TRC_SMPTE2084;
        case VideoTransferFunction::hlg:
            return AVCOL_TRC_ARIB_STD_B67;
        case VideoTransferFunction::bt709:
            break;
    }
    return AVCOL_TRC_BT709;
}

AVColorSpace toAvMatrix(VideoYCbCrMatrix value) {
    return value == VideoYCbCrMatrix::bt2020 ? AVCOL_SPC_BT2020_NCL
                                             : AVCOL_SPC_BT709;
}

}  // namespace

Result<std::vector<HwVideoCodecCapabilities>> queryHwVideoCodecBackends() {
    std::vector<HwVideoCodecCapabilities> found;
    for (const auto& plan : kBackendPlans) {
        HwVideoCodecCapabilities capabilities;
        capabilities.backend = plan.backend;
        const AVCodec* encoder = avcodec_find_encoder_by_name(
            plan.encoder_name);
        const AVCodec* decoder = avcodec_find_decoder_by_name(
            plan.decoder_name);
        if (encoder == nullptr && decoder == nullptr) continue;

        if (plan.hardware) {
            // 探测阶段打不开设备是常态（例如机器上没有 NVIDIA 卡），不应把
            // FFmpeg 的错误日志打到调用方的 stderr 上。
            const int previous_level = av_log_get_level();
            av_log_set_level(AV_LOG_QUIET);
            auto device = openHwDevice(plan.device_type, std::string());
            av_log_set_level(previous_level);
            if (!device) {
                // 编解码器编译进来了但设备打不开：不算可用后端。
                continue;
            }
            av_buffer_unref(&device.value());
            capabilities.device = av_hwdevice_get_type_name(plan.device_type);
        } else {
            capabilities.device = "cpu";
        }
        capabilities.encoder_name =
            encoder != nullptr ? plan.encoder_name : "";
        capabilities.decoder_name =
            decoder != nullptr ? plan.decoder_name : "";
        capabilities.hevc_main10_hardware_encode =
            plan.hardware && encoder != nullptr;
        capabilities.hevc_main10_hardware_decode =
            plan.hardware && decoder != nullptr;
        capabilities.detail =
            plan.hardware ? "libavcodec hwaccel" : "libavcodec 软件编解码";
        found.push_back(std::move(capabilities));
    }
    return found;
}

// ---------------------------------------------------------------------------
// 编码器
// ---------------------------------------------------------------------------

struct HwHevcEncoder::Impl {
    const BackendPlan* plan = nullptr;
    AVCodecContext* context = nullptr;
    AVBufferRef* hw_device = nullptr;
    AVBufferRef* hw_frames = nullptr;
    AVFrame* software_frame = nullptr;
    AVFrame* hardware_frame = nullptr;
    AVPacket* packet = nullptr;
    std::vector<std::uint8_t> configuration_record;
    HevcParameterSets parameter_sets;
    bool finished = false;
    std::int32_t timescale = 0;

    ~Impl() {
        if (packet != nullptr) av_packet_free(&packet);
        if (hardware_frame != nullptr) av_frame_free(&hardware_frame);
        if (software_frame != nullptr) av_frame_free(&software_frame);
        if (context != nullptr) avcodec_free_context(&context);
        if (hw_frames != nullptr) av_buffer_unref(&hw_frames);
        if (hw_device != nullptr) av_buffer_unref(&hw_device);
    }

    // 从 GLOBAL_HEADER 的 Annex-B extradata 抽出参数集并生成 hvcC。
    Status buildConfiguration() {
        if (context->extradata == nullptr || context->extradata_size <= 0) {
            return Status::error(ErrorCode::invalid_format,
                                 "编码器没有提供全局参数集 extradata");
        }
        const auto nal_units = internal::splitAnnexBNalUnits(
            context->extradata,
            static_cast<std::size_t>(context->extradata_size));
        std::vector<std::uint8_t> vps;
        std::vector<std::uint8_t> sps;
        std::vector<std::uint8_t> pps;
        for (const auto& nal : nal_units) {
            switch (internal::hevcNalUnitType(nal)) {
                case internal::kHevcNalVps: if (vps.empty()) vps = nal; break;
                case internal::kHevcNalSps: if (sps.empty()) sps = nal; break;
                case internal::kHevcNalPps: if (pps.empty()) pps = nal; break;
                default: break;
            }
        }
        if (vps.empty() || sps.empty() || pps.empty()) {
            return Status::error(ErrorCode::invalid_format,
                                 "编码器 extradata 缺少 VPS/SPS/PPS");
        }
        auto record = internal::buildHevcConfigurationFromParameterSets(
            vps, sps, pps);
        if (!record) return record.status();
        if (record.value().bit_depth_luma_minus8 != 2U ||
            record.value().bit_depth_chroma_minus8 != 2U ||
            record.value().chroma_format_idc != 1U) {
            return Status::error(
                ErrorCode::unsupported,
                "编码器产出的不是 Main10 4:2:0 10-bit 流");
        }
        auto blob = buildHevcDecoderConfigurationRecord(record.value());
        if (!blob) return blob.status();
        configuration_record = std::move(blob).value();
        parameter_sets = {vps, sps, pps, 4U};
        return Status::success();
    }

    Status collect(std::vector<EncodedVideoSample>* completed) {
        while (true) {
            const int status = avcodec_receive_packet(context, packet);
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) {
                return Status::success();
            }
            if (status < 0) {
                return averrorStatus("接收压缩包", status);
            }
            if (completed != nullptr) {
                const auto nal_units = internal::splitAnnexBNalUnits(
                    packet->data, static_cast<std::size_t>(packet->size));
                auto access_unit =
                    internal::buildLengthPrefixedAccessUnit(nal_units);
                if (!access_unit) {
                    av_packet_unref(packet);
                    return access_unit.status();
                }
                EncodedVideoSample sample;
                sample.data = std::move(access_unit).value();
                sample.pts = {packet->pts, timescale};
                sample.dts = {packet->dts, timescale};
                sample.duration = {packet->duration, timescale};
                sample.keyframe = (packet->flags & AV_PKT_FLAG_KEY) != 0;
                if (sample.keyframe) {
                    sample.parameter_sets = parameter_sets;
                    sample.decoder_configuration_record = configuration_record;
                }
                completed->push_back(std::move(sample));
            }
            av_packet_unref(packet);
        }
    }
};

HwHevcEncoder::HwHevcEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HwHevcEncoder::~HwHevcEncoder() = default;
HwHevcEncoder::HwHevcEncoder(HwHevcEncoder&&) noexcept = default;
HwHevcEncoder& HwHevcEncoder::operator=(HwHevcEncoder&&) noexcept = default;

Result<std::unique_ptr<HwHevcEncoder>> HwHevcEncoder::create(
    const HwHevcEncoderConfig& config) {
    const Status validated = internal::validateHwHevcEncoderConfig(config);
    if (!validated) return validated;

    std::vector<const BackendPlan*> candidates;
    if (config.backend == HwVideoCodecBackend::automatic) {
        for (const auto& plan : kBackendPlans) {
            if (config.require_hardware && !plan.hardware) continue;
            candidates.push_back(&plan);
        }
    } else {
        const BackendPlan* plan = planFor(config.backend);
        if (plan == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "硬件编解码后端枚举无效");
        }
        candidates.push_back(plan);
    }

    Status last = Status::error(ErrorCode::unsupported,
                                "没有可用的 HEVC Main10 硬件编码后端");
    for (const BackendPlan* plan : candidates) {
        const AVCodec* codec = avcodec_find_encoder_by_name(
            plan->encoder_name);
        if (codec == nullptr) {
            last = Status::error(
                ErrorCode::unsupported,
                std::string("libavcodec 没有编译进 ") + plan->encoder_name);
            continue;
        }
        auto impl = std::make_unique<Impl>();
        impl->plan = plan;
        if (plan->hardware) {
            auto device = openHwDevice(plan->device_type, config.device);
            if (!device) {
                last = device.status();
                continue;
            }
            impl->hw_device = device.value();
        }
        impl->context = avcodec_alloc_context3(codec);
        if (impl->context == nullptr) {
            last = Status::error(ErrorCode::io_error,
                                 "无法分配编码器上下文");
            continue;
        }
        AVCodecContext* context = impl->context;
        context->width = static_cast<int>(config.width);
        context->height = static_cast<int>(config.height);
        context->time_base = {
            static_cast<int>(config.frame_rate_denominator),
            static_cast<int>(config.frame_rate_numerator)};
        context->framerate = {
            static_cast<int>(config.frame_rate_numerator),
            static_cast<int>(config.frame_rate_denominator)};
        context->gop_size = static_cast<int>(config.keyframe_interval);
        context->bit_rate = static_cast<std::int64_t>(config.average_bitrate);
        context->color_primaries = toAvPrimaries(config.color.primaries);
        context->color_trc = toAvTransfer(config.color.transfer);
        context->colorspace = toAvMatrix(config.color.matrix);
        context->color_range =
            config.input_format == VideoToolboxPixelFormat::p010_full_range
                ? AVCOL_RANGE_JPEG
                : AVCOL_RANGE_MPEG;
        // 参数集必须走 extradata，样本内不重复内联，与 hvcC 的约定一致。
        context->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        impl->timescale = static_cast<std::int32_t>(
            config.frame_rate_numerator);

        if (plan->hardware) {
            context->pix_fmt = plan->hw_pixel_format;
            impl->hw_frames = av_hwframe_ctx_alloc(impl->hw_device);
            if (impl->hw_frames == nullptr) {
                last = Status::error(ErrorCode::io_error,
                                     "无法分配硬件帧池");
                continue;
            }
            auto* frames = reinterpret_cast<AVHWFramesContext*>(
                impl->hw_frames->data);
            frames->format = plan->hw_pixel_format;
            frames->sw_format = AV_PIX_FMT_P010LE;
            frames->width = context->width;
            frames->height = context->height;
            frames->initial_pool_size = 8;
            const int initialized = av_hwframe_ctx_init(impl->hw_frames);
            if (initialized < 0) {
                last = averrorStatus("初始化硬件帧池", initialized);
                continue;
            }
            context->hw_frames_ctx = av_buffer_ref(impl->hw_frames);
        } else {
            // libx265 接受低位对齐的 YUV420P10LE，不接受 P010 的半平面布局。
            context->pix_fmt = AV_PIX_FMT_YUV420P10LE;
            av_opt_set(context->priv_data, "x265-params", "log-level=none", 0);
        }

        const int opened = avcodec_open2(context, codec, nullptr);
        if (opened < 0) {
            last = Status::error(
                ErrorCode::io_error,
                std::string("打开编码器 ") + plan->encoder_name +
                    " 失败: " + averrorText(opened));
            continue;
        }
        impl->packet = av_packet_alloc();
        impl->software_frame = av_frame_alloc();
        if (impl->packet == nullptr || impl->software_frame == nullptr) {
            last = Status::error(ErrorCode::io_error,
                                 "无法分配编码器帧/包");
            continue;
        }
        impl->software_frame->format =
            plan->hardware ? AV_PIX_FMT_P010LE : AV_PIX_FMT_YUV420P10LE;
        impl->software_frame->width = context->width;
        impl->software_frame->height = context->height;
        const int buffered = av_frame_get_buffer(impl->software_frame, 0);
        if (buffered < 0) {
            last = averrorStatus("分配软件帧缓冲", buffered);
            continue;
        }
        if (plan->hardware) {
            // 只分配 AVFrame 壳；底层表面每次 encode 时从池里取。
            // avcodec_send_frame 会 ref 传入帧的缓冲，异步编码器可能仍在读
            // 上一帧的表面——复用同一块表面会让下一帧的
            // av_hwframe_transfer_data 覆盖尚未编码完的数据。
            impl->hardware_frame = av_frame_alloc();
            if (impl->hardware_frame == nullptr) {
                last = Status::error(ErrorCode::io_error,
                                     "无法分配硬件帧");
                continue;
            }
        }
        const Status configuration = impl->buildConfiguration();
        if (!configuration) {
            last = configuration;
            continue;
        }
        return std::unique_ptr<HwHevcEncoder>(
            new HwHevcEncoder(std::move(impl)));
    }
    return last;
}

bool HwHevcEncoder::hardwareAccelerated() const noexcept {
    return impl_ != nullptr && impl_->plan != nullptr && impl_->plan->hardware;
}

HwVideoCodecBackend HwHevcEncoder::backend() const noexcept {
    return impl_ != nullptr && impl_->plan != nullptr
        ? impl_->plan->backend
        : HwVideoCodecBackend::automatic;
}

std::string HwHevcEncoder::codecName() const {
    return impl_ != nullptr && impl_->plan != nullptr
        ? impl_->plan->encoder_name
        : std::string();
}

Status HwHevcEncoder::encode(const P010FrameView& frame,
                             std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "编码器未初始化");
    }
    if (impl_->finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "finish 之后不允许继续编码");
    }
    if (frame.y_plane == nullptr || frame.uv_plane == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 输入缺少 Y 或 UV 平面");
    }
    if (static_cast<int>(frame.width) != impl_->context->width ||
        static_cast<int>(frame.height) != impl_->context->height) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 输入尺寸与编码器初始化尺寸不一致");
    }
    if (!frame.pts.valid()) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码输入必须携带有效 PTS");
    }
    const int writable = av_frame_make_writable(impl_->software_frame);
    if (writable < 0) return averrorStatus("准备可写软件帧", writable);
    copyP010ToFrame(frame, impl_->software_frame);

    AVFrame* submitted = impl_->software_frame;
    if (impl_->plan->hardware) {
        // 每帧从池取一块新表面（池容量 8，编码器消费后即归还），send 之后
        // 立刻 unref 我们这份引用；绝不复用上一帧可能仍被编码器读取的表面。
        av_frame_unref(impl_->hardware_frame);
        const int acquired = av_hwframe_get_buffer(
            impl_->hw_frames, impl_->hardware_frame, 0);
        if (acquired < 0) {
            return averrorStatus("从硬件帧池取帧", acquired);
        }
        const int transferred = av_hwframe_transfer_data(
            impl_->hardware_frame, impl_->software_frame, 0);
        if (transferred < 0) {
            return averrorStatus("上传 P010 到硬件帧", transferred);
        }
        submitted = impl_->hardware_frame;
    }
    // 统一换算到编码器 time_base，避免调用方 timescale 与帧率不一致时漂移。
    submitted->pts = av_rescale_q(
        frame.pts.value, AVRational{1, frame.pts.timescale},
        impl_->context->time_base);
    const int sent = avcodec_send_frame(impl_->context, submitted);
    if (impl_->plan->hardware) {
        av_frame_unref(impl_->hardware_frame);
    }
    if (sent < 0) return averrorStatus("提交编码帧", sent);
    // time_base 的倒数即为样本时间轴；统一用 num/den 表达。
    impl_->timescale = impl_->context->time_base.den;
    return impl_->collect(completed);
}

Status HwHevcEncoder::drain(std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "编码器未初始化");
    }
    return impl_->collect(completed);
}

Status HwHevcEncoder::finish(std::vector<EncodedVideoSample>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "编码器未初始化");
    }
    if (impl_->finished) return Status::success();
    impl_->finished = true;
    const int sent = avcodec_send_frame(impl_->context, nullptr);
    if (sent < 0 && sent != AVERROR_EOF) {
        return averrorStatus("提交编码 EOF", sent);
    }
    return impl_->collect(completed);
}

// ---------------------------------------------------------------------------
// 解码器
// ---------------------------------------------------------------------------

struct HwHevcDecoder::Impl {
    const BackendPlan* plan = nullptr;
    AVCodecContext* context = nullptr;
    AVBufferRef* hw_device = nullptr;
    AVFrame* frame = nullptr;
    AVFrame* software_frame = nullptr;
    AVPacket* packet = nullptr;
    VideoColorInfo color;
    VideoToolboxPixelFormat output_format =
        VideoToolboxPixelFormat::p010_video_range;
    bool finished = false;

    ~Impl() {
        if (packet != nullptr) av_packet_free(&packet);
        if (software_frame != nullptr) av_frame_free(&software_frame);
        if (frame != nullptr) av_frame_free(&frame);
        if (context != nullptr) avcodec_free_context(&context);
        if (hw_device != nullptr) av_buffer_unref(&hw_device);
    }

    Status collect(std::vector<P010Frame>* completed) {
        while (true) {
            const int status = avcodec_receive_frame(context, frame);
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) {
                return Status::success();
            }
            if (status < 0) return averrorStatus("接收解码帧", status);

            const AVFrame* source = frame;
            if (frame->hw_frames_ctx != nullptr) {
                av_frame_unref(software_frame);
                software_frame->format = AV_PIX_FMT_P010LE;
                const int transferred =
                    av_hwframe_transfer_data(software_frame, frame, 0);
                if (transferred < 0) {
                    av_frame_unref(frame);
                    return averrorStatus("回读硬件解码帧", transferred);
                }
                source = software_frame;
            }
            auto converted = frameToP010(source);
            if (!converted) {
                av_frame_unref(frame);
                return converted.status();
            }
            if (completed != nullptr) {
                P010Frame output = std::move(converted).value();
                output.color = color;
                output.pixel_format = output_format;
                const std::int32_t timescale =
                    context->pkt_timebase.den > 0 ? context->pkt_timebase.den
                                                  : 0;
                output.pts = {frame->pts, timescale};
                output.duration = {frame->duration, timescale};
                completed->push_back(std::move(output));
            }
            av_frame_unref(frame);
        }
    }
};

HwHevcDecoder::HwHevcDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HwHevcDecoder::~HwHevcDecoder() = default;
HwHevcDecoder::HwHevcDecoder(HwHevcDecoder&&) noexcept = default;
HwHevcDecoder& HwHevcDecoder::operator=(HwHevcDecoder&&) noexcept = default;

Result<std::unique_ptr<HwHevcDecoder>> HwHevcDecoder::create(
    const HwHevcDecoderConfig& config) {
    const Status validated = internal::validateHwHevcDecoderConfig(config);
    if (!validated) return validated;
    auto record = internal::buildHevcConfigurationFromParameterSets(
        config.parameter_sets.vps, config.parameter_sets.sps,
        config.parameter_sets.pps);
    if (!record) return record.status();
    auto extradata = buildHevcDecoderConfigurationRecord(record.value());
    if (!extradata) return extradata.status();

    std::vector<const BackendPlan*> candidates;
    if (config.backend == HwVideoCodecBackend::automatic) {
        for (const auto& plan : kBackendPlans) {
            if (config.require_hardware && !plan.hardware) continue;
            candidates.push_back(&plan);
        }
    } else {
        const BackendPlan* plan = planFor(config.backend);
        if (plan == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "硬件编解码后端枚举无效");
        }
        candidates.push_back(plan);
    }

    Status last = Status::error(ErrorCode::unsupported,
                                "没有可用的 HEVC Main10 硬件解码后端");
    for (const BackendPlan* plan : candidates) {
        const AVCodec* codec = avcodec_find_decoder_by_name(
            plan->decoder_name);
        if (codec == nullptr) {
            last = Status::error(
                ErrorCode::unsupported,
                std::string("libavcodec 没有编译进 ") + plan->decoder_name);
            continue;
        }
        auto impl = std::make_unique<Impl>();
        impl->plan = plan;
        impl->color = config.color;
        impl->output_format = config.output_format;
        if (plan->hardware) {
            auto device = openHwDevice(plan->device_type, config.device);
            if (!device) {
                last = device.status();
                continue;
            }
            impl->hw_device = device.value();
        }
        impl->context = avcodec_alloc_context3(codec);
        if (impl->context == nullptr) {
            last = Status::error(ErrorCode::io_error,
                                 "无法分配解码器上下文");
            continue;
        }
        // extradata 是 hvcC，libavcodec 据此进入 length-prefixed 解析模式，
        // 与 SDK 的样本格式一致，不需要额外的 Annex-B 转换。
        impl->context->extradata = static_cast<std::uint8_t*>(
            av_mallocz(extradata.value().size() + AV_INPUT_BUFFER_PADDING_SIZE));
        if (impl->context->extradata == nullptr) {
            last = Status::error(ErrorCode::io_error,
                                 "无法分配解码器 extradata");
            continue;
        }
        std::memcpy(impl->context->extradata, extradata.value().data(),
                    extradata.value().size());
        impl->context->extradata_size =
            static_cast<int>(extradata.value().size());
        impl->context->pkt_timebase = {1, 90000};
        if (plan->hardware) {
            impl->context->hw_device_ctx = av_buffer_ref(impl->hw_device);
        }
        const int opened = avcodec_open2(impl->context, codec, nullptr);
        if (opened < 0) {
            last = averrorStatus("打开解码器", opened);
            continue;
        }
        impl->frame = av_frame_alloc();
        impl->software_frame = av_frame_alloc();
        impl->packet = av_packet_alloc();
        if (impl->frame == nullptr || impl->software_frame == nullptr ||
            impl->packet == nullptr) {
            last = Status::error(ErrorCode::io_error,
                                 "无法分配解码器帧/包");
            continue;
        }
        return std::unique_ptr<HwHevcDecoder>(
            new HwHevcDecoder(std::move(impl)));
    }
    return last;
}

bool HwHevcDecoder::hardwareAccelerated() const noexcept {
    return impl_ != nullptr && impl_->plan != nullptr && impl_->plan->hardware;
}

HwVideoCodecBackend HwHevcDecoder::backend() const noexcept {
    return impl_ != nullptr && impl_->plan != nullptr
        ? impl_->plan->backend
        : HwVideoCodecBackend::automatic;
}

std::string HwHevcDecoder::codecName() const {
    return impl_ != nullptr && impl_->plan != nullptr
        ? impl_->plan->decoder_name
        : std::string();
}

Status HwHevcDecoder::decode(const EncodedVideoSample& sample,
                             std::vector<P010Frame>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "解码器未初始化");
    }
    if (impl_->finished) {
        return Status::error(ErrorCode::invalid_argument,
                             "finish 之后不允许继续解码");
    }
    const Status validated = validateLengthPrefixedHevcAccessUnit(
        sample.data, 4U);
    if (!validated) return validated;

    av_packet_unref(impl_->packet);
    const int allocated = av_new_packet(
        impl_->packet, static_cast<int>(sample.data.size()));
    if (allocated < 0) return averrorStatus("分配解码包", allocated);
    std::memcpy(impl_->packet->data, sample.data.data(), sample.data.size());
    impl_->packet->pts = sample.pts.valid() ? sample.pts.value : AV_NOPTS_VALUE;
    impl_->packet->dts = sample.dts.valid() ? sample.dts.value : AV_NOPTS_VALUE;
    impl_->packet->duration = sample.duration.valid()
        ? sample.duration.value
        : 0;
    if (sample.keyframe) impl_->packet->flags |= AV_PKT_FLAG_KEY;
    if (sample.pts.valid()) {
        impl_->context->pkt_timebase = {1, sample.pts.timescale};
    }
    const int sent = avcodec_send_packet(impl_->context, impl_->packet);
    av_packet_unref(impl_->packet);
    if (sent < 0) return averrorStatus("提交解码包", sent);
    return impl_->collect(completed);
}

Status HwHevcDecoder::drain(std::vector<P010Frame>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "解码器未初始化");
    }
    return impl_->collect(completed);
}

Status HwHevcDecoder::finish(std::vector<P010Frame>* completed) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument, "解码器未初始化");
    }
    if (impl_->finished) return Status::success();
    impl_->finished = true;
    const int sent = avcodec_send_packet(impl_->context, nullptr);
    if (sent < 0 && sent != AVERROR_EOF) {
        return averrorStatus("提交解码 EOF", sent);
    }
    return impl_->collect(completed);
}

}  // namespace panostitchkit
