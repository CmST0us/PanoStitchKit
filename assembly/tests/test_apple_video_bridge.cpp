#include "apple_video_bridge.hpp"
#include "pano/platforms/apple/video_codec.hpp"
#include "pano/containers/hevc/configuration.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include "pano/platforms/video/decoded_frame_queue.hpp"
#include <cstdio>
#include <chrono>
#include <thread>
#include <cstring>
#include <vector>

using namespace pano;
using namespace pano::assembly;
namespace metal = pano::platforms::metal;
namespace apple = pano::platforms::apple;
#define REQUIRE(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    metal::MetalContext context;
    if (!context.initialize(metal::kernels::p010ShaderSource())) return 77;
    auto made = metal::MetalResourcePool::create(context);
    REQUIRE(made);
    auto pool = made.value();
    ProviderRegistry registry;
    REQUIRE(registerAppleMetalVideo(context, pool, registry, BackendDeviceID{2}));
    auto host = platforms::host::HostResourcePool::create();
    auto access = std::make_shared<platforms::host::HostResourceAccess>(host);
    metal::MetalResourceAccess metalAccess(pool, access);
    auto descriptor = platforms::video::p010Descriptor(640, 480);
    VideoEncoderRequest encoding;
    encoding.codec = "hevc";
    encoding.input = descriptor;
    encoding.inputDomain = metal::kMetalDomain;
    encoding.averageBitrate = 4000000;
    encoding.frameRateNumerator = 50;
    encoding.frameRateDenominator = 1;
    auto factory = registry.acquireNamed<VideoEncoderFactory>("apple.videotoolbox.metal.encode");
    REQUIRE(factory && factory.value()->supports(encoding));
    auto encoder = factory.value()->open(encoding);
    REQUIRE(encoder);
    std::vector<std::weak_ptr<void>> encoderOwners;
    for (int i = 0; i < 4; ++i) {
        auto cpu = host->acquireImage(descriptor);
        REQUIRE(cpu);
        auto mapped = access->mapOutput(cpu.value(), descriptor);
        REQUIRE(mapped);
        for (unsigned plane = 0; plane < 2; ++plane) {
            auto pixels = mapped.value()->plane(plane);
            REQUIRE(pixels);
            for (unsigned y = 0; y < (plane ? 240U : 480U); ++y) {
                auto* row = reinterpret_cast<std::uint16_t*>(pixels.value().data + y * pixels.value().rowStride);
                for (unsigned x = 0; x < 640; ++x) row[x] = (plane ? 512 : 64 + (x + y + i * 37) % 800) << 6;
            }
        }
        mapped.value().reset();
        auto published = std::move(cpu).value().publish(immediateCompletion());
        REQUIRE(published);
        auto gpu = pool->acquireImage(descriptor);
        REQUIRE(gpu);
        REQUIRE(metalAccess.uploadFromHost(ImageSurface{descriptor, published.value()}, gpu.value(), descriptor));
        auto owner = pool->externalOwnerFor(gpu.value().descriptor(), "apple.cv-p010");
        REQUIRE(owner);
        encoderOwners.push_back(owner.value());
        auto gpuPublished = std::move(gpu).value().publish(immediateCompletion());
        REQUIRE(gpuPublished);
        TimedPicture picture;
        picture.image = ImageSurface{descriptor, std::move(gpuPublished).value()};
        picture.presentationTime = MediaTime::makeUnchecked(i, 50, clocks::presentation);
        picture.duration = MediaTime::makeUnchecked(1, 50, clocks::presentation);
        auto accepted = encoder.value()->submit(std::move(picture));
        REQUIRE(accepted && accepted.value() == SubmitOutcome::accepted);
        // No caller owns the producer lease after this scope. The VT callback
        // must be the last owner when the encoder is still reading the surface.
    }
    REQUIRE(encoder.value()->drain());
    for (const auto& owner : encoderOwners) REQUIRE(owner.expired());
    REQUIRE(pool->liveAllocationCount() == 0);
    std::vector<EncodedSample> samples;
    while (true) {
        EncodedSample sample;
        auto received = encoder.value()->receive(&sample);
        REQUIRE(received);
        if (received.value() == ReceiveOutcome::endOfStream) break;
        REQUIRE(received.value() == ReceiveOutcome::produced);
        samples.push_back(std::move(sample));
    }
    REQUIRE(samples.size() == 4 && samples.front().decoderConfiguration);
    auto record = containers::hevc::parseConfigurationRecord(*samples.front().decoderConfiguration);
    REQUIRE(record);
    auto sets = containers::hevc::extractParameterSets(record.value());
    REQUIRE(sets);
    apple::HevcDecoderConfig wrongMode;
    wrongMode.parameterSets = std::move(sets).value();
    wrongMode.color = descriptor.color;
    wrongMode.retainNative = true;
    REQUIRE(apple::validateDecoderConfig(wrongMode));
    REQUIRE(!apple::AppleVideoDecoding::create(wrongMode, host));
    VideoDecoderRequest decoding;
    decoding.codec = "hevc";
    decoding.configuration = *samples.front().decoderConfiguration;
    decoding.outputDomain = metal::kMetalDomain;
    auto decoderFactory = registry.acquireNamed<VideoDecoderFactory>("apple.videotoolbox.metal.decode");
    REQUIRE(decoderFactory);
    auto native = decoderFactory.value()->open(decoding);
    REQUIRE(native);
    apple::AppleVideoDecoderFactory hostFactory(host);
    decoding.outputDomain = domains::host;
    auto reference = hostFactory.open(decoding);
    REQUIRE(reference);
    for (const auto& sample : samples) {
        REQUIRE(native.value()->submit(sample));
        REQUIRE(reference.value()->submit(sample));
    }
    REQUIRE(native.value()->drain() && reference.value()->drain());
    std::vector<DecodedPicture> images[2];
    VideoDecoding* decoders[] = {native.value().get(), reference.value().get()};
    for (unsigned side = 0; side < 2; ++side) {
        for (;;) {
            DecodedPicture picture;
            auto received = decoders[side]->receive(&picture);
            REQUIRE(received);
            if (received.value() == ReceiveOutcome::formatChanged) continue;
            if (received.value() == ReceiveOutcome::endOfStream) break;
            REQUIRE(received.value() == ReceiveOutcome::produced);
            images[side].push_back(std::move(picture));
        }
    }
    REQUIRE(images[0].size() == 4 && images[1].size() == 4);
    REQUIRE(native.value()->flush());
    native.value().reset();
    reference.value().reset();
    // Native decoded buffers must outlive decoder destruction and flush.
    REQUIRE(pool->liveAllocationCount() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        REQUIRE(images[0][i].presentationTime.value() == images[1][i].presentationTime.value() &&
                images[0][i].presentationTime.timescale() == images[1][i].presentationTime.timescale());
        auto landing = host->acquireImage(descriptor);
        REQUIRE(landing);
        auto copy = metalAccess.copyToHost(images[0][i].image, descriptor, std::move(landing).value());
        REQUIRE(copy);
        auto a = access->mapRead(ImageSurface{descriptor, std::move(copy).value()});
        auto b = access->mapRead(images[1][i].image);
        REQUIRE(a && b);
        for (unsigned plane = 0; plane < 2; ++plane) {
            auto ap = a.value()->plane(plane), bp = b.value()->plane(plane);
            REQUIRE(ap && bp);
            for (unsigned y = 0; y < (plane ? 240U : 480U); ++y) {
                REQUIRE(std::memcmp(ap.value().data + y * ap.value().rowStride,
                                    bp.value().data + y * bp.value().rowStride, 640 * 2) == 0);
            }
        }
    }
    // Credit includes asynchronous VT work as well as completed samples. A
    // producer must not retain unlimited native surfaces when receive is slow.
    auto bounded = factory.value()->open(encoding);
    REQUIRE(bounded);
    auto pictureAt = [&](int index) {
        TimedPicture picture;
        picture.image = images[0][0].image;
        picture.presentationTime = MediaTime::makeUnchecked(index, 50, clocks::presentation);
        picture.duration = MediaTime::makeUnchecked(1, 50, clocks::presentation);
        return picture;
    };
    for (int index = 0; index < 16; ++index) {
        auto result = bounded.value()->submit(pictureAt(index));
        REQUIRE(result && result.value() == SubmitOutcome::accepted);
    }
    auto full = bounded.value()->submit(pictureAt(16));
    REQUIRE(full && full.value() == SubmitOutcome::wouldBlock);
    std::size_t collected = 0;
    for (int retry = 0; retry < 2000 && collected == 0; ++retry) {
        EncodedSample sample;
        auto result = bounded.value()->receive(&sample);
        REQUIRE(result);
        if (result.value() == ReceiveOutcome::produced) {
            REQUIRE(sample.presentationTime.value() == 0);
            ++collected;
        }
        else std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(collected == 1);
    auto retried = bounded.value()->submit(pictureAt(16));
    REQUIRE(retried && retried.value() == SubmitOutcome::accepted);
    REQUIRE(bounded.value()->drain());
    for (;;) {
        EncodedSample sample;
        auto result = bounded.value()->receive(&sample);
        REQUIRE(result);
        if (result.value() == ReceiveOutcome::endOfStream) break;
        REQUIRE(result.value() == ReceiveOutcome::produced);
        REQUIRE(sample.presentationTime.value() == static_cast<std::int64_t>(collected));
        ++collected;
    }
    REQUIRE(collected == 17);
    bounded.value().reset();

    // Destroy with submissions still queued/in flight: the worker must stop
    // before its encoder is destroyed, without requiring an explicit drain.
    auto cancelled = factory.value()->open(encoding);
    REQUIRE(cancelled);
    for (int index = 0; index < 16; ++index) {
        auto accepted = cancelled.value()->submit(pictureAt(index));
        REQUIRE(accepted && accepted.value() == SubmitOutcome::accepted);
    }
    cancelled.value().reset();

    // A native exporter that returns an empty handle fails on the worker.
    // The accepted submission must surface that error on all later operations.
    apple::HevcEncoderConfig failureConfig;
    failureConfig.width = 640; failureConfig.height = 480;
    failureConfig.averageBitrate = 4000000;
    failureConfig.color = descriptor.color;
    auto failed = apple::AppleVideoEncoding::create(failureConfig, {}, metal::kMetalDomain,
        [](const ImageSurface&) -> Result<std::shared_ptr<void>> { return std::shared_ptr<void>{}; });
    REQUIRE(failed);
    auto invalidTime = pictureAt(0);
    invalidTime.duration = {};
    REQUIRE(!failed.value()->submit(std::move(invalidTime)));
    auto acceptedFailure = failed.value()->submit(pictureAt(0));
    REQUIRE(acceptedFailure && acceptedFailure.value() == SubmitOutcome::accepted);
    REQUIRE(!failed.value()->drain());
    EncodedSample failedOutput;
    REQUIRE(!failed.value()->receive(&failedOutput));
    REQUIRE(!failed.value()->submit(pictureAt(1)));
    REQUIRE(!failed.value()->drain());
    failed.value().reset();

    auto stale = images[0][0].image.lease().descriptor();
    REQUIRE(!pool->externalOwnerFor(stale, "wrong.type"));
    // The generic queue must not accept a published surface from another domain.
    platforms::video::DecodedFrameQueue queue(domains::host);
    platforms::video::QueuedDecodedFrame wrong;
    wrong.surface = images[0][0].image;
    queue.push({wrong});
    REQUIRE(queue.rejectedCount() == 1);
    wrong.surface = {};
    images[0].clear();
    REQUIRE(pool->liveAllocationCount() == 0);
    REQUIRE(!pool->externalOwnerFor(stale, "apple.cv-p010"));
    std::puts("native encode/decode pixels, timestamps and lease lifetimes passed");
}
