#include <atomic>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <utility>
#include <vector>

#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "video_toolbox_codec test failed: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace

int main() {
    panostitchkit::P010Frame frame;
    frame.width = 8;
    frame.height = 4;
    frame.y_plane.resize(32);
    frame.uv_plane.resize(16);
    const auto view = frame.view();
    expect(view.y_stride_bytes == 16, "P010 Y stride");
    expect(view.uv_stride_bytes == 16, "P010 UV stride");
    expect(view.y_plane == frame.y_plane.data(), "P010 Y pointer");
    expect(view.uv_plane == frame.uv_plane.data(), "P010 UV pointer");

    auto null_buffer =
        panostitchkit::VideoToolboxPixelBuffer::retainApplePixelBuffer(nullptr);
    expect(!null_buffer, "null native pixel buffer must fail closed");

#if defined(__APPLE__)
    expect(null_buffer.status().code == panostitchkit::ErrorCode::invalid_argument,
           "Apple null pixel buffer error code");

    panostitchkit::VideoToolboxEncoderConfig invalid_config;
    invalid_config.width = 7;
    invalid_config.height = 4;
    invalid_config.average_bitrate = 1000;
    auto invalid_encoder =
        panostitchkit::VideoToolboxHevcEncoder::create(invalid_config);
    expect(!invalid_encoder, "odd P010 width must be rejected");
    expect(invalid_encoder.status().code ==
               panostitchkit::ErrorCode::invalid_argument,
           "invalid encoder config error code");

    invalid_config.width = 8;
    invalid_config.quality = 1.01;
    invalid_encoder =
        panostitchkit::VideoToolboxHevcEncoder::create(invalid_config);
    expect(!invalid_encoder, "out-of-range encoder quality must be rejected");
    expect(invalid_encoder.status().code ==
               panostitchkit::ErrorCode::invalid_argument,
           "invalid encoder quality error code");

    auto capabilities = panostitchkit::queryVideoToolboxCapabilities();
    expect(capabilities.ok(), "Apple capability query");
    if (capabilities.value().hevc_main10_hardware_encode) {
        expect(capabilities.value().p010_video_range,
               "Main10 hardware encode implies P010 support");

        panostitchkit::VideoToolboxEncoderConfig pool_config;
        pool_config.width = 640;
        pool_config.height = 360;
        pool_config.average_bitrate = 1'000'000;
        pool_config.keyframe_interval = 30;
        auto pool_encoder_result =
            panostitchkit::VideoToolboxHevcEncoder::create(pool_config);
        expect(pool_encoder_result.ok(), "create encoder for pool test");
        auto pool_encoder = std::move(pool_encoder_result).value();

        panostitchkit::VideoToolboxPixelBuffer retained_buffer;
        {
            auto allocated = pool_encoder->allocateInputPixelBuffer();
            expect(allocated.ok(), "allocate encoder-owned P010 buffer");
            expect(allocated.value().valid(), "allocated buffer valid");
            expect(allocated.value().nativeHandle() != nullptr,
                   "allocated native handle");
            expect(allocated.value().width() == pool_config.width,
                   "allocated buffer width");
            expect(allocated.value().height() == pool_config.height,
                   "allocated buffer height");
            expect(allocated.value().pixelFormat() == pool_config.input_format,
                   "allocated buffer pixel format");

            auto extra_retain =
                panostitchkit::VideoToolboxPixelBuffer::retainApplePixelBuffer(
                    allocated.value().nativeHandle());
            expect(extra_retain.ok(), "retain pool CVPixelBuffer");
            retained_buffer = std::move(extra_retain).value();
        }
        expect(retained_buffer.valid(),
               "retained buffer survives original wrapper lifetime");
        auto moved_buffer = std::move(retained_buffer);
        expect(moved_buffer.valid(), "moved buffer keeps CVPixelBuffer alive");
        const auto invalid_duration_status = pool_encoder->encode(
            moved_buffer,
            panostitchkit::VideoCodecTime{0, 30000},
            panostitchkit::VideoCodecTime{},
            nullptr);
        expect(!invalid_duration_status,
               "native encode must reject missing duration");
        expect(invalid_duration_status.code ==
                   panostitchkit::ErrorCode::invalid_argument,
               "missing native duration error code");

        panostitchkit::P010Frame wrong_frame;
        wrong_frame.width = pool_config.width;
        wrong_frame.height = pool_config.height;
        wrong_frame.y_plane.resize(
            static_cast<std::size_t>(wrong_frame.width) * wrong_frame.height);
        wrong_frame.uv_plane.resize(
            static_cast<std::size_t>(wrong_frame.width) *
            (wrong_frame.height / 2U));
        wrong_frame.pts = panostitchkit::VideoCodecTime{0, 30000};
        wrong_frame.duration = panostitchkit::VideoCodecTime{1001, 30000};
        wrong_frame.pixel_format =
            panostitchkit::VideoToolboxPixelFormat::p010_full_range;
        const auto wrong_format_status =
            pool_encoder->encode(wrong_frame.view(), nullptr);
        expect(!wrong_format_status, "mismatched P010 range must fail");
        expect(wrong_format_status.code ==
                   panostitchkit::ErrorCode::invalid_argument,
               "mismatched P010 range error code");

        wrong_frame.pixel_format = pool_config.input_format;
        wrong_frame.color.primaries =
            panostitchkit::VideoColorPrimaries::bt2020;
        const auto wrong_color_status =
            pool_encoder->encode(wrong_frame.view(), nullptr);
        expect(!wrong_color_status, "mismatched color tags must fail");
        expect(wrong_color_status.code ==
                   panostitchkit::ErrorCode::invalid_argument,
               "mismatched color tags error code");

        wrong_frame.color = pool_config.color;
        wrong_frame.width -= 2;
        const auto wrong_size_status =
            pool_encoder->encode(wrong_frame.view(), nullptr);
        expect(!wrong_size_status, "mismatched P010 dimensions must fail");
        expect(wrong_size_status.code ==
                   panostitchkit::ErrorCode::invalid_argument,
               "mismatched P010 dimensions error code");

        // 生产路径由拼接线程从 pool 分配/写入下一帧，同时编码线程提交上一帧。
        // 用同一实例并发分配与 native encode，覆盖 retain 后 pool 的线程契约。
        constexpr std::size_t kConcurrentFrameCount = 8U;
        std::atomic<bool> allocation_failed{false};
        std::atomic<std::size_t> allocation_count{0U};
        std::atomic<bool> allocator_ready{false};
        std::atomic<bool> start_concurrent_work{false};
        std::thread allocator([&] {
            allocator_ready.store(true, std::memory_order_release);
            while (!start_concurrent_work.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (std::size_t index = 0; index < 32U; ++index) {
                auto allocated = pool_encoder->allocateInputPixelBuffer();
                if (!allocated || !allocated.value().valid()) {
                    allocation_failed.store(true,
                                            std::memory_order_release);
                    return;
                }
                allocation_count.fetch_add(1U,
                                           std::memory_order_relaxed);
            }
        });
        std::vector<panostitchkit::EncodedVideoSample> concurrent_output;
        panostitchkit::Status concurrent_encode_status =
            panostitchkit::Status::success();
        while (!allocator_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        start_concurrent_work.store(true, std::memory_order_release);
        for (std::size_t index = 0; index < kConcurrentFrameCount; ++index) {
            concurrent_encode_status = pool_encoder->encode(
                moved_buffer,
                panostitchkit::VideoCodecTime{
                    static_cast<std::int64_t>(index) * 1001, 30000},
                panostitchkit::VideoCodecTime{1001, 30000},
                &concurrent_output);
            if (!concurrent_encode_status) break;
        }
        allocator.join();
        expect(concurrent_encode_status.ok(),
               "native encode concurrent with pool allocation");
        expect(!allocation_failed.load(std::memory_order_acquire),
               "concurrent pool allocation must not fail");
        expect(allocation_count.load(std::memory_order_relaxed) == 32U,
               "concurrent pool allocation count");

        const auto finish_status = pool_encoder->finish(&concurrent_output);
        expect(finish_status.ok(), "finish concurrent encoder");
        expect(concurrent_output.size() == kConcurrentFrameCount,
               "concurrent encoder output count");
        auto allocation_after_finish =
            pool_encoder->allocateInputPixelBuffer();
        expect(!allocation_after_finish,
               "pool allocation after finish must fail closed");
        expect(allocation_after_finish.status().code ==
                   panostitchkit::ErrorCode::invalid_argument,
               "post-finish pool allocation error code");
    }
#else
    expect(null_buffer.status().code == panostitchkit::ErrorCode::unsupported,
           "non-Apple native buffer must be unsupported");
    auto capabilities = panostitchkit::queryVideoToolboxCapabilities();
    expect(!capabilities, "non-Apple capability query must fail");
    expect(capabilities.status().code == panostitchkit::ErrorCode::unsupported,
           "non-Apple capability error code");
#endif

    std::cout << "video_toolbox_codec tests passed\n";
    return 0;
}
