#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/coreml_inference.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
using namespace pano;
using namespace pano::recipes::studio1211;
int main() {
    const char *model = std::getenv("PANO_ORDINARY_MODEL");
    if (!model || !coreMlInferenceAvailable())
        return 77;
    auto pool = platforms::host::HostResourcePool::create();
    auto access = std::make_shared<platforms::host::HostResourceAccess>(pool);
    auto provider = Studio1211CoreMlInference::create(model, access, domains::host);
    if (!provider) {
        std::puts(provider.error().describe().c_str());
        return 1;
    }
    InferenceRequest request;
    request.model = kAiOverlapModel;
    request.batch = 1;
    request.inputCount = 2;
    request.outputCount = 2;
    request.input.width = 960;
    request.input.height = 96;
    request.input.sample = SampleType::unorm8;
    request.input.channels = ChannelOrder::rgba;
    request.input.bitsPerSample = 8;
    request.input.hasAlpha = true;
    request.output.width = 480;
    request.output.height = 48;
    request.output.sample = SampleType::float32;
    request.output.channels = ChannelOrder::rg;
    request.output.bitsPerSample = 32;
    std::array<ImageSurface, 2> inputs;
    for (unsigned eye = 0; eye < 2; ++eye) {
        auto lease = pool->acquireImage(request.input).value();
        auto view = access->mapOutput(lease, request.input).value();
        auto plane = view->plane(0).value();
        for (unsigned y = 0; y < 96; ++y)
            for (unsigned x = 0; x < 960; ++x) {
                auto *p = plane.data + y * plane.rowStride + x * 4;
                p[0] = (x + eye * 7) % 256;
                p[1] = (y * 3) % 256;
                p[2] = (x / 3 + y) % 256;
                p[3] = x % 9 ? 255 : 128;
            }
        view.reset();
        inputs[eye] =
            ImageSurface{request.input, std::move(lease).publish(immediateCompletion()).value()};
    }
    auto outputs = [&] {
        return std::array<WritableLease, 2>{pool->acquireImage(request.output).value(),
                                            pool->acquireImage(request.output).value()};
    };
    {
        auto discarded = provider.value()->prepare(request, inputs);
        if (!discarded)
            return 1;
    }
    if (provider.value()->inferenceCount() != 0)
        return 1;
    auto wrongInputs = inputs;
    std::swap(wrongInputs[0], wrongInputs[1]);
    auto prepared = provider.value()->prepare(request, inputs);
    if (!prepared)
        return 1;
    auto refused = outputs();
    if (provider.value()->submitPrepared(request, wrongInputs, refused,
                                         std::move(prepared).value()))
        return 1;
    if (!refused[0].valid() || !refused[1].valid() || provider.value()->inferenceCount() != 0)
        return 1;
    struct Foreign final : InferencePreparation {};
    if (provider.value()->submitPrepared(request, inputs, refused, std::make_unique<Foreign>()))
        return 1;
    prepared = provider.value()->prepare(request, inputs);
    if (!prepared)
        return 1;
    auto next =
        std::async(std::launch::async, [&] { return provider.value()->prepare(request, inputs); });
    auto pendingOutputs = outputs();
    auto published = provider.value()->submitPrepared(request, inputs, pendingOutputs,
                                                      std::move(prepared).value());
    if (!published || !next.get())
        return 1;
    auto directOutputs = outputs();
    auto direct = provider.value()->submit(request, inputs, directOutputs);
    if (!direct)
        return 1;
    for (unsigned eye = 0; eye < 2; ++eye) {
        auto a = access->mapRead(ImageSurface{request.output, published.value()[eye]}).value();
        auto b = access->mapRead(ImageSurface{request.output, direct.value()[eye]}).value();
        auto x = a->plane(0).value(), y = b->plane(0).value();
        for (unsigned row = 0; row < 48; ++row)
            if (std::memcmp(x.data + row * x.rowStride, y.data + row * y.rowStride,
                            480 * 2 * sizeof(float)))
                return 1;
    }
    return provider.value()->inferenceCount() == 2 ? 0 : 1;
}
