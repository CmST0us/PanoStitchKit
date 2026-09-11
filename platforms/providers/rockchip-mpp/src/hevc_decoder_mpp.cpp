#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <utility>

#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_packet.h>
#include <rk_mpi.h>

#include "pano/platforms/rockchip/hevc_decoder.hpp"
#include "pano/platforms/rockchip/p010_unpack.hpp"

namespace pano::platforms::rockchip {
namespace {

using interop::dmabuf::Image;
using interop::dmabuf::PixelFormat;

// 输出缓冲池的深度。MPP 的重排窗口加上调用方持有的帧都要放得下——太小时
// decode() 会以超时的形式失败，而不是一个说得清的错误。
constexpr int kBufferCount = 24;
constexpr auto kSubmitTimeout = std::chrono::seconds(30);

}  // namespace

bool mppAvailable() noexcept { return true; }

struct HevcDecoder::State {
    HevcDecoderConfig config;
    MppCtx context = nullptr;
    MppApi* api = nullptr;
    MppBufferGroup group = nullptr;

    struct Timing {
        MediaTime presentationTime;
        MediaTime duration;
    };
    // MPP 的 pts 字段这里当作**标识符**用，不是时间：真正的时间由这张表带过去。
    // 直接把 pts 塞进 MPP 再取回来会丢掉 timescale 与时钟身份。
    std::map<std::int64_t, Timing> pending;
    std::int64_t nextId = 1;
    bool eos = false;
    bool finished = false;
    std::string failure;

    ~State() {
        if (context != nullptr) mpp_destroy(context);
        if (group != nullptr) mpp_buffer_group_put(group);
    }

    // 第一次失败就记住，之后一律返回同一个原因。解码器失败之后继续喂数据只会
    // 得到一串互不相关的次生错误。
    Status fail(const char* message) {
        if (failure.empty()) failure = message;
        return makeError(domain::platform, ErrorCode::ioError, failure);
    }
    Status failed() const {
        return makeError(domain::platform, ErrorCode::ioError, failure);
    }

    bool afbc() const noexcept {
        return config.output == DecoderOutput::nativeAfbc;
    }
    bool native() const noexcept {
        return config.output != DecoderOutput::hostP010;
    }

    Status negotiateBuffers(MppFrame frame) {
        if (group != nullptr) {
            return fail("MPP 不支持流中途改变几何");
        }
        // DRM 类型 + 可缓存：native 输出要把 fd 交出去，host 输出要 CPU 读。
        const auto type =
            static_cast<MppBufferType>(MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE);
        if (mpp_buffer_group_get_internal(&group, type) != MPP_OK ||
            mpp_buffer_group_limit_config(group, mpp_frame_get_buf_size(frame),
                                          kBufferCount) != MPP_OK ||
            api->control(context, MPP_DEC_SET_EXT_BUF_GROUP, group) != MPP_OK ||
            api->control(context, MPP_DEC_SET_INFO_CHANGE_READY, nullptr) != MPP_OK) {
            return fail("MPP 输出缓冲协商失败");
        }
        return success();
    }

    Status emitNative(MppFrame frame, MppBuffer buffer, const Timing& timing,
                      std::vector<DecodedFrame>& completed) {
        auto image = std::make_shared<Image>();
        image->fd = mpp_buffer_get_fd(buffer);
        image->width = static_cast<std::uint32_t>(mpp_frame_get_width(frame));
        image->height = static_cast<std::uint32_t>(mpp_frame_get_height(frame));
        image->strideBytes =
            static_cast<std::uint32_t>(mpp_frame_get_hor_stride(frame));
        image->storageHeight =
            static_cast<std::uint32_t>(mpp_frame_get_ver_stride(frame));
        image->sizeBytes = mpp_buffer_get_size(buffer);
        image->format = afbc() ? PixelFormat::afbcYuv420_10bit : PixelFormat::nv15;
        if (afbc()) {
            image->storageWidth =
                static_cast<std::uint32_t>(mpp_frame_get_fbc_hdr_stride(frame));
            image->cropLeft =
                static_cast<std::uint32_t>(mpp_frame_get_offset_x(frame));
            image->cropTop = static_cast<std::uint32_t>(mpp_frame_get_offset_y(frame));
            // 头部跨度与像素跨度必须一致。不一致意味着这块 AFBC 的块布局与
            // 我们按 storageWidth 推出来的不同，按后者解读会得到一张错位的图。
            if (image->storageWidth !=
                static_cast<std::uint32_t>(mpp_frame_get_hor_stride_pixel(frame))) {
                return fail("MPP AFBC 的头部跨度与像素跨度不一致");
            }
        }
        if (mpp_buffer_inc_ref(buffer) != MPP_OK) {
            return fail("MPP DMA-BUF 引用失败");
        }
        // lease 持有的是 MPP 缓冲本身。放掉它缓冲才回到池里；不放池会耗尽，
        // 而耗尽表现为 decode() 超时。
        image->lease = std::shared_ptr<void>(buffer, [](void* owned) {
            mpp_buffer_put(owned);
        });
        if (Status valid = image->validate(); !valid) {
            failure = "MPP 交出的原生帧描述非法";
            return valid;
        }
        DecodedFrame out;
        out.presentationTime = timing.presentationTime;
        out.duration = timing.duration;
        out.native = std::move(image);
        completed.push_back(std::move(out));
        return success();
    }

    Status emitHost(MppFrame frame, MppBuffer buffer, const Timing& timing,
                    std::vector<DecodedFrame>& completed) {
        const auto width = static_cast<std::uint32_t>(mpp_frame_get_width(frame));
        const auto height = static_cast<std::uint32_t>(mpp_frame_get_height(frame));
        const auto stride = static_cast<std::size_t>(mpp_frame_get_hor_stride(frame));
        const auto verticalStride =
            static_cast<std::size_t>(mpp_frame_get_ver_stride(frame));
        const auto* base = static_cast<const std::uint8_t*>(mpp_buffer_get_ptr(buffer));
        if (base == nullptr ||
            mpp_buffer_get_size(buffer) < stride * verticalStride * 3U / 2U) {
            return fail("MPP 输出缓冲被截断");
        }
        if (mpp_buffer_sync_ro_begin(buffer) != MPP_OK) {
            return fail("MPP 的 CPU 读同步失败");
        }
        auto host = std::make_shared<HostP010Frame>();
        host->width = width;
        host->height = height;
        host->luma.resize(std::size_t(width) * height);
        host->chroma.resize(std::size_t(width) * (height / 2U));
        for (std::uint32_t y = 0; y < height; ++y) {
            unpackMpp10BitRow(base + std::size_t(y) * stride,
                              host->luma.data() + std::size_t(y) * width, width);
        }
        for (std::uint32_t y = 0; y < height / 2U; ++y) {
            unpackMpp10BitRow(base + stride * verticalStride + std::size_t(y) * stride,
                              host->chroma.data() + std::size_t(y) * width, width);
        }
        if (mpp_buffer_sync_ro_end(buffer) != MPP_OK) {
            return fail("MPP 的 CPU 读同步结束失败");
        }
        DecodedFrame out;
        out.presentationTime = timing.presentationTime;
        out.duration = timing.duration;
        out.host = std::move(host);
        completed.push_back(std::move(out));
        return success();
    }

    Status receive(std::vector<DecodedFrame>& completed, bool& received) {
        received = false;
        MppFrame frame = nullptr;
        const auto result = api->decode_get_frame(context, &frame);
        if (result != MPP_OK && result != MPP_ERR_TIMEOUT) {
            return fail("MPP 取帧失败");
        }
        if (frame == nullptr) return success();
        struct Guard {
            MppFrame& frame;
            ~Guard() { mpp_frame_deinit(&frame); }
        } guard{frame};
        received = true;

        if (mpp_frame_get_info_change(frame)) return negotiateBuffers(frame);

        eos = mpp_frame_get_eos(frame) != 0;
        MppBuffer buffer = mpp_frame_get_buffer(frame);
        if (buffer == nullptr) {
            return eos ? success() : fail("MPP 给出了一个非 EOS 的空帧");
        }
        if (mpp_frame_get_errinfo(frame) || mpp_frame_get_discard(frame)) {
            return fail("MPP 给出了损坏或被丢弃的帧");
        }
        const auto timing = pending.find(mpp_frame_get_pts(frame));
        if (timing == pending.end()) {
            return fail("MPP 返回了未知或重复的帧标识");
        }
        const auto width = mpp_frame_get_width(frame);
        const auto height = mpp_frame_get_height(frame);
        const auto stride = mpp_frame_get_hor_stride(frame);
        const auto verticalStride = mpp_frame_get_ver_stride(frame);
        const auto expected =
            MPP_FMT_YUV420SP_10BIT | (afbc() ? MPP_FRAME_FBC_AFBC_V2 : 0);
        if (mpp_frame_get_fmt(frame) != expected || width <= 0 || height <= 0 ||
            width > 16384 || height > 16384 || width % 2 || height % 2 ||
            stride < (width * 10 + 7) / 8 || verticalStride < height) {
            return fail("MPP 给出的 Main10 布局不受支持");
        }
        // 线性输出不该带裁剪原点：带了说明它其实是压缩布局，按线性解读会错位。
        if (!afbc() &&
            (mpp_frame_get_offset_x(frame) || mpp_frame_get_offset_y(frame))) {
            return fail("线性 MPP 帧带有意外的裁剪原点");
        }

        const Timing captured = timing->second;
        pending.erase(timing);
        return native() ? emitNative(frame, buffer, captured, completed)
                        : emitHost(frame, buffer, captured, completed);
    }

    Status drain(std::vector<DecodedFrame>& completed) {
        if (!failure.empty()) return failed();
        bool received = true;
        while (received) {
            if (Status step = receive(completed, received); !step) return step;
        }
        return success();
    }

    Status send(const std::vector<std::uint8_t>& bytes, std::int64_t id, bool last,
                std::vector<DecodedFrame>& completed) {
        MppPacket packet = nullptr;
        if (mpp_packet_init(&packet, const_cast<std::uint8_t*>(bytes.data()),
                            bytes.size()) != MPP_OK) {
            return fail("MPP packet 分配失败");
        }
        struct Guard {
            MppPacket& packet;
            ~Guard() { mpp_packet_deinit(&packet); }
        } guard{packet};
        mpp_packet_set_pts(packet, id);
        if (last) mpp_packet_set_eos(packet);
        const auto deadline = std::chrono::steady_clock::now() + kSubmitTimeout;
        while (api->decode_put_packet(context, packet) != MPP_OK) {
            // 提交不进去多半是输出池满了：先把已解出的帧取走再试。
            if (Status drained = drain(completed); !drained) return drained;
            if (std::chrono::steady_clock::now() >= deadline) {
                return fail("MPP packet 提交超时");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return drain(completed);
    }
};

HevcDecoder::HevcDecoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
HevcDecoder::~HevcDecoder() = default;

Result<std::unique_ptr<HevcDecoder>> HevcDecoder::create(
    const HevcDecoderConfig& config) {
    if (Status valid = validateDecoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    auto state = std::make_unique<State>();
    state->config = config;
    if (mpp_create(&state->context, &state->api) != MPP_OK) {
        return makeError(domain::platform, ErrorCode::ioError, "MPP 创建失败");
    }
    // split 模式关掉：我们送的是完整 access unit，不需要 MPP 再找边界。
    RK_U32 split = 0;
    if (state->api->control(state->context, MPP_DEC_SET_PARSER_SPLIT_MODE, &split) !=
            MPP_OK ||
        mpp_init(state->context, MPP_CTX_DEC, MPP_VIDEO_CodingHEVC) != MPP_OK) {
        return makeError(domain::platform, ErrorCode::ioError, "MPP HEVC 初始化失败");
    }
    if (config.output == DecoderOutput::nativeAfbc) {
        auto format = static_cast<MppFrameFormat>(MPP_FRAME_FBC_AFBC_V2);
        if (state->api->control(state->context, MPP_DEC_SET_OUTPUT_FORMAT, &format) !=
            MPP_OK) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "MPP 不接受 AFBC 输出请求");
        }
    }
    return std::unique_ptr<HevcDecoder>(new HevcDecoder(std::move(state)));
}

Status HevcDecoder::decode(std::span<const std::uint8_t> accessUnit,
                           MediaTime presentationTime, MediaTime duration,
                           bool keyframe, std::vector<DecodedFrame>& completed) {
    State& state = *state_;
    if (!state.failure.empty()) return state.failed();
    if (state.finished || state.eos) {
        return state.fail("MPP 解码器已经结束");
    }
    if (!presentationTime.valid() || accessUnit.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "MPP 提交需要有效的 PTS 与非空数据");
    }

    // MPP 收 Annex-B。参数集在**第一帧与每个同步帧**前重发：中途丢失参数集的
    // 流在随机访问时无法独立解码，而解码器不会因此报错，只会给出错误的画面。
    std::vector<std::uint8_t> bytes;
    const auto appendNal = [&](const std::vector<std::uint8_t>& nal) {
        bytes.insert(bytes.end(), {0, 0, 0, 1});
        bytes.insert(bytes.end(), nal.begin(), nal.end());
    };
    // 同步帧由**调用方**告知，不从码流推导。推导出来的结果多半一样，但"哪一帧
    // 需要重发参数集"是容器的语义，解码器改写它就等于悄悄换了一条策略。
    if (state.nextId == 1 || keyframe) {
        appendNal(state.config.parameterSets.vps);
        appendNal(state.config.parameterSets.sps);
        appendNal(state.config.parameterSets.pps);
    }
    for (std::size_t at = 0; at < accessUnit.size();) {
        if (accessUnit.size() - at < 4U) {
            return state.fail("HEVC 的 NAL 长度字段被截断");
        }
        std::uint32_t length = 0;
        for (unsigned index = 0; index < 4U; ++index) {
            length = (length << 8) | accessUnit[at++];
        }
        if (length < 2U || length > accessUnit.size() - at) {
            return state.fail("HEVC 的 NAL 长度非法");
        }
        bytes.insert(bytes.end(), {0, 0, 0, 1});
        bytes.insert(bytes.end(), accessUnit.begin() + std::ptrdiff_t(at),
                     accessUnit.begin() + std::ptrdiff_t(at + length));
        at += length;
    }

    if (state.nextId == std::numeric_limits<std::int64_t>::max()) {
        return state.fail("MPP 的帧标识用尽");
    }
    const auto id = state.nextId++;
    state.pending.emplace(id, State::Timing{presentationTime, duration});
    return state.send(bytes, id, false, completed);
}

Status HevcDecoder::drain(std::vector<DecodedFrame>& completed) {
    return state_->drain(completed);
}

Status HevcDecoder::finish(std::vector<DecodedFrame>& completed) {
    State& state = *state_;
    if (!state.failure.empty()) return state.failed();
    if (state.finished) return success();
    if (Status sent = state.send({}, 0, true, completed); !sent) return sent;
    const auto deadline = std::chrono::steady_clock::now() + kSubmitTimeout;
    while (!state.eos) {
        bool received = false;
        if (Status step = state.receive(completed, received); !step) return step;
        if (std::chrono::steady_clock::now() >= deadline) {
            return state.fail("MPP 等待 EOS 超时");
        }
        if (!received) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // 少一帧意味着码流或解码器出了问题。静默少一帧会让后续时间戳整体错位。
    if (!state.pending.empty()) {
        return state.fail("MPP 到达 EOS 时仍有未产出的帧");
    }
    state.finished = true;
    return success();
}

}  // namespace pano::platforms::rockchip
