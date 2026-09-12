#include "pano/platforms/rockchip/hevc_encoder.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <mpp_buffer.h>
#include <mpp_meta.h>
#include <rk_mpi.h>
#include <rk_venc_cfg.h>

namespace pano::platforms::rockchip {
namespace {

Error invalid(const char* text) {
    return makeError(domain::platform, ErrorCode::invalidArgument, text);
}

void checked(MPP_RET result, const char* stage) {
    if (result != MPP_OK) {
        throw std::runtime_error(std::string(stage) + ": " +
                                 std::to_string(result));
    }
}

// 构造与销毁成对。MPP 的 frame/packet 是手动生命期，异常路径上漏一个就泄漏一块
// DRM 缓冲，而那要到缓冲池耗尽才表现出来（表现为超时，不是明确的错误）。
struct FramePacket {
    MppFrame frame = nullptr;
    MppPacket packet = nullptr;
    ~FramePacket() {
        if (frame != nullptr) mpp_frame_deinit(&frame);
        if (packet != nullptr) mpp_packet_deinit(&packet);
    }
};

bool isNative(EncoderInput input) noexcept {
    return input != EncoderInput::hostNv12 &&
        input != EncoderInput::hostP010;
}

interop::dmabuf::PixelFormat expectedFormat(EncoderInput input) noexcept {
    return input == EncoderInput::nativeRgba8
        ? interop::dmabuf::PixelFormat::rgba8
        : interop::dmabuf::PixelFormat::nv12;
}

}  // namespace

bool mppEncoderAvailable() noexcept {
    // 库在不在与设备能不能用是两件事，只有问它才知道。创建一个编码上下文再销毁
    // 是最轻的问法——它不碰任何配置，所以不会因为参数不合法而误报不可用。
    MppCtx context = nullptr;
    MppApi* api = nullptr;
    if (mpp_create(&context, &api) != MPP_OK) return false;
    const MPP_RET initialized =
        mpp_init(context, MPP_CTX_ENC, MPP_VIDEO_CodingHEVC);
    mpp_destroy(context);
    return initialized == MPP_OK;
}

bool mppMain10EncoderAvailable() noexcept {
    // 量一次就记住。`create` 自己会核对 MPP 交出来的档次，所以这里只看它成不成。
    static const bool available = [] {
        if (!mppEncoderAvailable()) return false;
        HevcEncoderConfig probe;
        probe.width = 64;
        probe.height = 64;
        probe.frameRateNumerator = 30;
        probe.frameRateDenominator = 1;
        probe.keyframeInterval = 30;
        probe.input = EncoderInput::hostP010;
        return HevcEncoder::create(probe).hasValue();
    }();
    return available;
}

struct HevcEncoder::State {
    HevcEncoderConfig config;
    bool done = false;
    Status failure = success();
    MediaTime previous;
    std::int64_t nextIdentifier = 1;

    MppCtx context = nullptr;
    MppApi* api = nullptr;
    MppEncCfg cfg = nullptr;
    MppBufferGroup group = nullptr;
    MppBuffer input = nullptr;
    MppBuffer output = nullptr;
    std::uint32_t rowStride = 0;
    std::uint32_t storageHeight = 0;
    MppFrameFormat format = MPP_FMT_YUV420SP;
    containers::hevc::ParameterSets parameters;
    std::vector<std::uint8_t> configuration;

    ~State() {
        if (context != nullptr) mpp_destroy(context);
        if (cfg != nullptr) mpp_enc_cfg_deinit(cfg);
        if (input != nullptr) mpp_buffer_put(input);
        if (output != nullptr) mpp_buffer_put(output);
        if (group != nullptr) mpp_buffer_group_put(group);
    }
};

HevcEncoder::HevcEncoder(std::unique_ptr<State> state)
    : state_(std::move(state)) {}
HevcEncoder::~HevcEncoder() = default;

bool HevcEncoder::finished() const noexcept { return state_->done; }
std::uint32_t HevcEncoder::requiredRowStride() const noexcept {
    return state_->rowStride;
}
std::uint32_t HevcEncoder::requiredStorageHeight() const noexcept {
    return state_->storageHeight;
}

Result<std::unique_ptr<HevcEncoder>> HevcEncoder::create(
    const HevcEncoderConfig& config) {
    if (Status valid = validateEncoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    try {
        auto state = std::make_unique<State>();
        state->config = config;
        const bool rgba = config.input == EncoderInput::nativeRgba8;
        const bool tenBit = config.input == EncoderInput::hostP010;
        // 64 字节行跨度、16 行存储高度——这是 MPP 的要求，也是 DMA-BUF 调用方
        // 必须按之分配的那两个数（`requiredRowStride` / `requiredStorageHeight`）。
        //
        // 每样本的字节数按输入档次算：RGBA8 四字节、P010 两字节、NV12 一字节。
        const std::uint32_t sampleBytes = rgba ? 4U : tenBit ? 2U : 1U;
        state->rowStride = (config.width * sampleBytes + 63U) & ~63U;
        state->storageHeight = (config.height + 15U) & ~15U;
        // MPP 的 RGBA8888 按内存里 R,G,B,A 的字节序解释。**不要**换成别的图形
        // API 里那个小端 ABGR 的名字：两者数值不同，而换错了不报错，只是颜色错。
        state->format = rgba      ? MPP_FMT_RGBA8888
            : tenBit              ? MPP_FMT_YUV420SP_10BIT
                                  : MPP_FMT_YUV420SP;

        checked(mpp_create(&state->context, &state->api), "create");
        checked(mpp_init(state->context, MPP_CTX_ENC, MPP_VIDEO_CodingHEVC),
                "init");
        MppPollType timeout = static_cast<MppPollType>(2000);
        checked(state->api->control(state->context, MPP_SET_INPUT_TIMEOUT,
                                    &timeout),
                "input timeout");
        checked(state->api->control(state->context, MPP_SET_OUTPUT_TIMEOUT,
                                    &timeout),
                "output timeout");
        checked(mpp_enc_cfg_init(&state->cfg), "config init");
        checked(state->api->control(state->context, MPP_ENC_GET_CFG, state->cfg),
                "get config");
        const auto set = [&](const char* key, int value) {
            checked(mpp_enc_cfg_set_s32(state->cfg, key, value), key);
        };
        set("prep:width", static_cast<int>(config.width));
        set("prep:height", static_cast<int>(config.height));
        set("prep:hor_stride", static_cast<int>(state->rowStride));
        set("prep:ver_stride", static_cast<int>(state->storageHeight));
        set("prep:format", state->format);
        // limited range BT.709——**显式写出来**。让它保持默认会让下游的转换各自
        // 猜，而猜错不报错。
        set("prep:range", MPP_FRAME_RANGE_MPEG);
        set("prep:colorprim", MPP_FRAME_PRI_BT709);
        set("prep:colortrc", MPP_FRAME_TRC_BT709);
        set("prep:colorspace", MPP_FRAME_SPC_BT709);
        // 固定 QP：导出要的是可复现的输出，而 ABR 的码率决策依赖运行时间。
        set("rc:mode", MPP_ENC_RC_MODE_FIXQP);
        set("rc:fps_in_num", static_cast<int>(config.frameRateNumerator));
        set("rc:fps_in_denom", static_cast<int>(config.frameRateDenominator));
        set("rc:fps_out_num", static_cast<int>(config.frameRateNumerator));
        set("rc:fps_out_denom", static_cast<int>(config.frameRateDenominator));
        set("rc:gop", static_cast<int>(config.keyframeInterval));
        set("rc:qp_init", static_cast<int>(config.quantizer));
        // h265:profile：1 = Main、2 = Main10。**配了不等于给了**，所以下面还要
        // 核对 MPP 实际产出的档次。
        set("h265:profile", tenBit ? 2 : 1);
        checked(state->api->control(state->context, MPP_ENC_SET_CFG, state->cfg),
                "set config");

        std::vector<std::uint8_t> header(65536);
        FramePacket headerPacket;
        checked(mpp_packet_init(&headerPacket.packet, header.data(),
                                header.size()),
                "header packet");
        mpp_packet_set_length(headerPacket.packet, 0);
        checked(state->api->control(state->context, MPP_ENC_GET_HDR_SYNC,
                                    headerPacket.packet),
                "header");
        const auto nals = containers::hevc::splitAnnexBNalUnits(
            static_cast<const std::uint8_t*>(
                mpp_packet_get_pos(headerPacket.packet)),
            mpp_packet_get_length(headerPacket.packet));
        for (const auto& nal : nals) {
            switch (containers::hevc::nalUnitType(nal)) {
                case 32: state->parameters.vps = nal; break;
                case 33: state->parameters.sps = nal; break;
                case 34: state->parameters.pps = nal; break;
                default: break;
            }
        }
        state->parameters.nalLengthSize = 4;
        auto record = containers::hevc::buildConfigurationFromParameterSets(
            state->parameters.vps, state->parameters.sps,
            state->parameters.pps);
        if (!record) return std::move(record).error();
        // **核对 MPP 实际产出的档次。** 配了 Main10 不等于它给的是 Main10：位深或
        // 色度格式不符时如实失败，而不是让封装器隐式收下这些样本。
        const unsigned wantedProfile = tenBit ? 2U : 1U;
        const unsigned wantedDepth = tenBit ? 2U : 0U;
        if (record.value().profileIdc != wantedProfile ||
            record.value().chromaFormatIdc != 1U ||
            record.value().bitDepthLumaMinus8 != wantedDepth ||
            record.value().bitDepthChromaMinus8 != wantedDepth) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             tenBit ? "MPP 没有产出 HEVC Main10 4:2:0"
                                    : "MPP 没有产出 HEVC Main 8 bit 4:2:0")
                .with("profileIdc", std::to_string(record.value().profileIdc))
                .with("bitDepth",
                      std::to_string(record.value().bitDepthLumaMinus8 + 8U));
        }
        auto configuration =
            containers::hevc::buildConfigurationRecord(record.value());
        if (!configuration) return std::move(configuration).error();
        state->configuration = std::move(configuration).value();

        checked(mpp_buffer_group_get_internal(
                    &state->group, static_cast<MppBufferType>(
                                       MPP_BUFFER_TYPE_DRM |
                                       MPP_BUFFER_FLAGS_CACHABLE)),
                "buffer group");
        const std::size_t size =
            static_cast<std::size_t>((config.width + 63U) & ~63U) *
            state->storageHeight * 3U / 2U;
        // native 输入不需要自有的输入缓冲——那一路导入调用方的 fd。
        if (!isNative(config.input)) {
            checked(mpp_buffer_get(state->group, &state->input, size),
                    "input buffer");
        }
        checked(mpp_buffer_get(state->group, &state->output, size + 65536),
                "output buffer");
        return std::unique_ptr<HevcEncoder>(
            new HevcEncoder(std::move(state)));
    } catch (const std::exception& error) {
        return makeError(domain::platform, ErrorCode::ioError, error.what());
    }
}

namespace {

// 两个时间是否严格递增。**用契约层的 `compare`**，不要自己算——跨时标的比较
// legacy 那边是手写的，而手写一次就多一处可以错的地方。
Result<bool> strictlyAfter(const MediaTime& later, const MediaTime& earlier) {
    auto ordering = compare(later, earlier);
    if (!ordering) return std::move(ordering).error();
    return ordering.value() == std::strong_ordering::greater;
}

}  // namespace

Result<EncodedAccessUnit> HevcEncoder::encodeHost(const HostNv12Frame& frame,
                                                  MediaTime presentationTime,
                                                  MediaTime duration,
                                                  bool last) {
    if (isNative(state_->config.input)) {
        return invalid("这个编码器配的是 DMA-BUF 输入，不收主机帧");
    }
    if (state_->config.input == EncoderInput::hostP010) {
        return invalid("这个编码器配的是主机 P010，不收 NV12");
    }
    if (frame.luma == nullptr || frame.chroma == nullptr) {
        return invalid("主机帧缺少亮度或色度平面");
    }
    if (frame.width != state_->config.width ||
        frame.height != state_->config.height) {
        return invalid("帧尺寸与编码器配置不一致");
    }
    if (frame.lumaRowStride < frame.width ||
        frame.chromaRowStride < frame.width) {
        return invalid("行跨度小于一行的字节数");
    }
    return encodeInternal(&frame, nullptr, nullptr, presentationTime, duration,
                          last);
}

Result<EncodedAccessUnit> HevcEncoder::encodeHostP010(
    const HostP010EncodeFrame& frame, MediaTime presentationTime, MediaTime duration,
    bool last) {
    if (state_->config.input != EncoderInput::hostP010) {
        return invalid("这个编码器没有配主机 P010 输入");
    }
    if (frame.luma == nullptr || frame.chroma == nullptr) {
        return invalid("P010 帧缺少亮度或色度平面");
    }
    if (frame.width != state_->config.width ||
        frame.height != state_->config.height) {
        return invalid("帧尺寸与编码器配置不一致");
    }
    // 一行的字节数是 `width * 2`：亮度每个样本两字节，色度一行是 W/2 对
    // （Cb,Cr），加起来也是 `width * 2`。
    const std::size_t rowBytes = static_cast<std::size_t>(frame.width) * 2U;
    if (frame.lumaRowStrideBytes < rowBytes ||
        frame.chromaRowStrideBytes < rowBytes) {
        return invalid("P010 的行跨度小于一行的字节数");
    }
    if (frame.lumaRowStrideBytes % sizeof(std::uint16_t) != 0U ||
        frame.chromaRowStrideBytes % sizeof(std::uint16_t) != 0U) {
        return invalid("P010 的行跨度必须是两字节的整数倍");
    }
    return encodeInternal(nullptr, &frame, nullptr, presentationTime, duration,
                          last);
}

Result<EncodedAccessUnit> HevcEncoder::encodeDmaBuf(
    const interop::dmabuf::Image& image, MediaTime presentationTime,
    MediaTime duration, bool last) {
    if (!isNative(state_->config.input)) {
        return invalid("这个编码器配的是主机输入，不收 DMA-BUF");
    }
    if (Status valid = image.validate(); !valid) return std::move(valid).error();
    if (image.format != expectedFormat(state_->config.input)) {
        return invalid("DMA-BUF 的格式与编码器配置不一致");
    }
    if (image.width != state_->config.width ||
        image.height != state_->config.height) {
        return invalid("帧尺寸与编码器配置不一致");
    }
    // **对齐必须已经对上。** MPP 按配置里的 stride/ver_stride 读那块内存；
    // 不符时它读到的是错位的像素，而不是一个错误。
    if (image.strideBytes != state_->rowStride ||
        image.storageHeight != state_->storageHeight) {
        return invalid("DMA-BUF 的行跨度或存储高度与编码器要求的对齐不符");
    }
    return encodeInternal(nullptr, nullptr, &image, presentationTime, duration,
                          last);
}

Result<EncodedAccessUnit> HevcEncoder::encodeInternal(
    const HostNv12Frame* host, const HostP010EncodeFrame* hostP010,
    const interop::dmabuf::Image* native, MediaTime presentationTime,
    MediaTime duration, bool last) {
    State& state = *state_;
    if (!state.failure) return state.failure.error();
    if (state.done) return invalid("编码器已经提交过 EOS");
    if (!presentationTime.valid() || !duration.valid() ||
        duration.value() <= 0) {
        return invalid("呈现时间与时长必须有效且时长为正");
    }
    if (state.previous.valid()) {
        auto increasing = strictlyAfter(presentationTime, state.previous);
        if (!increasing) return std::move(increasing).error();
        if (!increasing.value()) {
            return invalid("编码器的呈现时间必须严格递增");
        }
    }
    try {
        if (state.nextIdentifier == std::numeric_limits<std::int64_t>::max()) {
            throw std::runtime_error("帧标识用尽");
        }
        struct Imported {
            MppBuffer buffer = nullptr;
            ~Imported() {
                if (buffer != nullptr) mpp_buffer_put(buffer);
            }
        } imported;
        MppBuffer input = state.input;
        if (native != nullptr) {
            MppBufferInfo info{};
            info.type = MPP_BUFFER_TYPE_DRM;
            info.fd = native->fd;
            info.size = native->sizeBytes;
            checked(mpp_buffer_import(&imported.buffer, &info), "DMA-BUF 导入");
            input = imported.buffer;
        } else {
            auto* bytes =
                static_cast<std::uint8_t*>(mpp_buffer_get_ptr(state.input));
            if (bytes == nullptr) throw std::runtime_error("输入缓冲映射失败");
            checked(mpp_buffer_sync_begin(state.input), "input sync begin");
            const std::size_t luma =
                static_cast<std::size_t>(state.rowStride) * state.storageHeight;
            if (hostP010 != nullptr) {
                // **10 bit 的合法黑不是 memset 能写的**：limited range 的黑是 64
                // （10 bit 码值），P010 把它放在 uint16 的高位，也就是 64 << 6 =
                // 0x1000；色度中性是 512 << 6 = 0x8000。用 memset 写 16/128 会得到
                // 两个毫无意义的 16 位值，而 padding 区的内容会随帧变、白占码率。
                auto* words = reinterpret_cast<std::uint16_t*>(bytes);
                const std::size_t lumaWords = luma / sizeof(std::uint16_t);
                std::fill(words, words + lumaWords,
                          static_cast<std::uint16_t>(64U << 6U));
                std::fill(words + lumaWords, words + lumaWords + lumaWords / 2U,
                          static_cast<std::uint16_t>(512U << 6U));
                const std::size_t rowBytes =
                    static_cast<std::size_t>(hostP010->width) * 2U;
                for (std::uint32_t y = 0; y < hostP010->height; ++y) {
                    std::memcpy(
                        bytes + static_cast<std::size_t>(y) * state.rowStride,
                        reinterpret_cast<const std::uint8_t*>(hostP010->luma) +
                            static_cast<std::size_t>(y) *
                                hostP010->lumaRowStrideBytes,
                        rowBytes);
                }
                for (std::uint32_t y = 0; y < hostP010->height / 2U; ++y) {
                    std::memcpy(
                        bytes + luma +
                            static_cast<std::size_t>(y) * state.rowStride,
                        reinterpret_cast<const std::uint8_t*>(hostP010->chroma) +
                            static_cast<std::size_t>(y) *
                                hostP010->chromaRowStrideBytes,
                        rowBytes);
                }
            } else {
                // 先把整块填成合法的黑（Y=16、UV=128），再拷有效区。padding 里留着
                // 上一帧的字节会让编码器在对齐区域上浪费码率，而且那块内容会随帧变。
                std::memset(bytes, 16, luma);
                std::memset(bytes + luma, 128, luma / 2U);
                for (std::uint32_t y = 0; y < host->height; ++y) {
                    std::memcpy(bytes + static_cast<std::size_t>(y) * state.rowStride,
                                host->luma +
                                    static_cast<std::size_t>(y) * host->lumaRowStride,
                                host->width);
                }
                for (std::uint32_t y = 0; y < host->height / 2U; ++y) {
                    std::memcpy(bytes + luma +
                                    static_cast<std::size_t>(y) * state.rowStride,
                                host->chroma + static_cast<std::size_t>(y) *
                                                   host->chromaRowStride,
                                host->width);
                }
            }
            checked(mpp_buffer_sync_end(state.input), "input sync end");
        }

        FramePacket work;
        checked(mpp_frame_init(&work.frame), "frame init");
        mpp_frame_set_width(work.frame, state.config.width);
        mpp_frame_set_height(work.frame, state.config.height);
        mpp_frame_set_hor_stride(work.frame, state.rowStride);
        mpp_frame_set_ver_stride(work.frame, state.storageHeight);
        mpp_frame_set_fmt(work.frame, state.format);
        // **喂给 MPP 的 pts 是一个序号**，不是媒体时间：它只用来核对取回来的那个
        // packet 属于刚提交的那一帧。真正的时间戳由我们自己带下去。
        mpp_frame_set_pts(work.frame, state.nextIdentifier);
        mpp_frame_set_eos(work.frame, last);
        mpp_frame_set_buffer(work.frame, input);
        checked(mpp_packet_init_with_buffer(&work.packet, state.output),
                "packet init");
        mpp_packet_set_length(work.packet, 0);
        checked(mpp_meta_set_packet(mpp_frame_get_meta(work.frame),
                                    KEY_OUTPUT_PACKET, work.packet),
                "packet meta");
        checked(state.api->encode_put_frame(state.context, work.frame),
                "put frame");
        mpp_frame_deinit(&work.frame);
        checked(state.api->encode_get_packet(state.context, &work.packet),
                "get packet");
        if (work.packet == nullptr || mpp_packet_get_length(work.packet) == 0 ||
            (mpp_packet_is_partition(work.packet) != 0 &&
             mpp_packet_is_eoi(work.packet) == 0)) {
            throw std::runtime_error("MPP 没有交出一个完整的 access unit");
        }
        if (mpp_packet_get_pts(work.packet) != state.nextIdentifier ||
            (mpp_packet_get_eos(work.packet) != 0) != last) {
            throw std::runtime_error("MPP 交回的 packet 序号或 EOS 不符");
        }

        const auto nals = containers::hevc::splitAnnexBNalUnits(
            static_cast<const std::uint8_t*>(mpp_packet_get_pos(work.packet)),
            mpp_packet_get_length(work.packet));
        EncodedAccessUnit unit;
        bool hasSlice = false;
        for (const auto& nal : nals) {
            const std::uint8_t type = containers::hevc::nalUnitType(nal);
            hasSlice = hasSlice || type <= 31U;
            unit.keyframe = unit.keyframe || containers::hevc::isIrapNalType(type);
        }
        // 第一帧必须是同步帧，否则这条流无法独立解码——而那不会报错，只会让
        // 随机访问失败。
        if (!hasSlice || (state.nextIdentifier == 1 && !unit.keyframe)) {
            throw std::runtime_error("MPP 没有给出视频片段或起始同步帧");
        }
        auto data = containers::hevc::buildLengthPrefixedAccessUnit(nals);
        if (!data) {
            state.failure = std::move(data).error();
            return state.failure.error();
        }
        unit.data = std::move(data).value();
        unit.presentationTime = presentationTime;
        unit.duration = duration;
        if (unit.keyframe) {
            unit.parameterSets = state.parameters;
            unit.configuration = state.configuration;
        }
        state.previous = presentationTime;
        ++state.nextIdentifier;
        state.done = last;
        return unit;
    } catch (const std::exception& error) {
        state.failure = makeError(domain::platform, ErrorCode::ioError,
                                  error.what());
        return state.failure.error();
    }
}

}  // namespace pano::platforms::rockchip
