#include "pano/assembly/studio1211.hpp"

#include <cstring>
#include <array>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include "pano/core/profile.hpp"
#include "pano/platforms/gles/fence.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/kernels/rgba8.hpp"
#include "pano/platforms/gles/transfer.hpp"
#include "pano/platforms/rockchip/rga.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"

namespace pano::assembly {
namespace {
constexpr const char* kNativePack = "studio1211.gles_rga_nv12";
constexpr const char* kProvider = "studio1211.gles.rga.output";

// Composition lives here: GLES owns quantization, RGA owns colour conversion,
// and the bus pool owns encoder-visible memory. No vendor headers escape providers.
class NativeNv12 final : public ComputeProviding {
public:
    NativeNv12(platforms::gles::GlesContext& context,
               std::shared_ptr<platforms::gles::GlesResourcePool> textures,
               std::shared_ptr<interop::dmabuf::DmaBufResourcePool> pool)
        : context_(context), textures_(std::move(textures)), pool_(std::move(pool)), imports_(context), worker_([this] { work(); }) {}
    ~NativeNv12() override {
        { std::lock_guard lock(mutex_); stopping_ = true; }
        changed_.notify_all();
        worker_.join();
    }
    bool requiresPerSessionInstance() const noexcept override { return true; }
    bool supports(const ComputeRequest& request) const override {
        const auto& out = request.output;
        return request.kernel == kNativePack && request.imageInputCount == 1 &&
            request.bufferInputCount == 0 && request.outputCount == 1 &&
            request.parameterBytes == sizeof(recipes::studio1211::Nv12EncodeKernelParameters) &&
            out.valid() && out.width % 2 == 0 && out.height % 2 == 0 &&
            out.sample == SampleType::unorm8 && out.bitsPerSample == 8 &&
            out.channels == ChannelOrder::yuv420SemiPlanar &&
            out.color.matrix == ColorSpec::Matrix::bt709 && out.color.range == ColorSpec::Range::limited;
    }
    Result<std::vector<ResourceLease>> submit(const ComputeRequest& request,
        std::span<const ImageSurface> images, std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters, std::span<WritableLease> outputs) override {
        if (!supports(request) || images.size() != 1 || !buffers.empty() || outputs.size() != 1 ||
            parameters.size() != request.parameterBytes || !images[0].valid())
            return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid native NV12 request");
        const auto& source = images[0].descriptor();
        recipes::studio1211::Nv12EncodeKernelParameters params;
        std::memcpy(&params, parameters.data(), sizeof(params));
        if (images[0].domain() != platforms::gles::kGlesDomain ||
            source.sample != SampleType::float16 || source.bitsPerSample != 16 || source.channels != ChannelOrder::rgba ||
            source.width != request.output.width || source.height != request.output.height ||
            params.width != source.width || params.height != source.height)
            return makeError(domain::platform, ErrorCode::incompatibleSurface, "Native NV12 requires matching GLES RGBA16Float");
        if (auto ok = context_.makeCurrent(); !ok) return ok.error();
        // Source textures belong to this context's pool. GL command order carries
        // the dependency into quantization; the worker also checks source failure.
        // Hold the source lease through the fence so the pool cannot reuse it.
        auto texture = textures_->textureFor(images[0].lease().descriptor());
        if (!texture) return texture.error();
        auto target = pool_->imageFor(outputs[0].descriptor());
        if (!target) return target.error();
        Slot& slot = slots_[nextSlot_];
        {
            ProfileScope wait("output.rga.slot_wait");
            if (auto ok = slot.done.wait(); !ok) return ok.error();
        }
        if (slot.rgba.width != source.width || slot.rgba.height != source.height) {
            auto allocated = interop::dmabuf::allocateFromHeap(source.width, source.height,
                interop::dmabuf::PixelFormat::rgba8);
            if (!allocated) return allocated.error();
            slot.rgba = std::move(allocated).value();
        }
        auto imported = imports_.import("encode.rgba." + std::to_string(nextSlot_), slot.rgba);
        if (!imported) return imported.error();
        if (imported.value().target != platforms::gles::kGlTexture2d)
            return makeError(domain::platform, ErrorCode::unsupported, "RGBA DMA-BUF is not writable GL_TEXTURE_2D");
        ProfileScope dispatch("output.rga.quantize_submit");
        auto encoded = platforms::gles::kernels::encodeRgba8Into(context_, texture.value(),
            imported.value().texture, source.width, source.height);
        if (!encoded) { context_.api().glFinish(); return encoded.error(); }
        auto fence = platforms::gles::publishFence(context_.api(), context_.display());
        if (!fence) { context_.api().glFinish(); return fence.error(); }
        dispatch.finish();
        auto done = std::make_shared<CompletionSource>();
        auto published = std::move(outputs[0]).publish(Completion{done});
        if (!published) { (void)fence.value().wait(); return published.error(); }
        // GLES pool retirement stays on the context thread. The worker only owns
        // completion handles and DMA allocations, never the GL resource lease.
        slot.source = images[0];
        slot.output = published.value();
        slot.done = Completion{done};
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(Job{images[0].ready(), slot.rgba, target.value(),
                                std::move(fence).value(), std::move(done)});
        }
        changed_.notify_one();
        nextSlot_ = (nextSlot_ + 1) % slots_.size();
        std::vector<ResourceLease> result;
        result.push_back(std::move(published).value());
        return result;
    }
private:
    platforms::gles::GlesContext& context_;
    std::shared_ptr<platforms::gles::GlesResourcePool> textures_;
    std::shared_ptr<interop::dmabuf::DmaBufResourcePool> pool_;
    struct Slot {
        interop::dmabuf::Image rgba;
        Completion done;
        ImageSurface source;
        ResourceLease output;
    };
    struct Job {
        Completion sourceReady;
        interop::dmabuf::Image rgba, nv12;
        Completion gpu;
        std::shared_ptr<CompletionSource> done;
    };
    void work() {
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            Status status;
            {
                ProfileScope wait("output.rga.gpu_wait");
                status = job.gpu.wait();
                if (status) status = job.sourceReady.wait();
            }
            if (status) {
                ProfileScope convert("output.rga.convert");
                status = platforms::rockchip::convertDmaBuf(job.rgba, job.nv12);
            }
            if (status) job.done->signalReady();
            else job.done->signalFailed(std::move(status).error());
        }
    }
    std::array<Slot, 2> slots_;
    std::size_t nextSlot_ = 0;
    platforms::gles::DmaBufImportCache imports_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Job> jobs_;
    bool stopping_ = false;
    std::thread worker_;
};
} // namespace

Status enableStudio1211RgaOutput(Machine& machine, StageGraph& graph) {
    auto* gpu = machine.gpu();
    if (!gpu || !gpu->usingGles || !machine.gpuDevice() || !machine.dmaBufDevice() ||
        !machine.dmaBufPool() || !platforms::rockchip::queryRgaSupport().available ||
        !platforms::gles::queryDmaBufImportSupport(gpu->gles).basicImport) return success();
    bool rgaEnabled = false;
    for (const auto& candidate : machine.registry().candidates(capabilities::imageProcessing))
        rgaEnabled |= candidate.id == "rockchip.rga";
    bool nativeEncoder = false;
    for (const auto& candidate : machine.registry().candidates(capabilities::videoEncoding))
        nativeEncoder |= candidate.id == "rockchip.mpp.encode";
    if (!rgaEnabled || !nativeEncoder) return success();
    // Only change the explicit 8-bit output graph. Main10 keeps its own contract.
    StageRequirement* pack = nullptr;
    StageRequirement* encode = nullptr;
    for (auto& stage : graph.stages) {
        if (stage.stage == recipes::studio1211::kOq101Nv12EncodeStage) pack = &stage;
        if (stage.capability == capabilities::videoEncoding) encode = &stage;
    }
    if (!pack || !encode || !pack->computeProbe) return success();
    bool registered = false;
    for (const auto& candidate : machine.registry().candidates(capabilities::computeProviding))
        registered |= candidate.id == kProvider;
    if (!registered) {
        auto added = machine.registry().addPerSession<ComputeProviding>(kProvider, *machine.dmaBufDevice(),
            [gpu, pool = machine.dmaBufPool()] {
                return std::make_shared<NativeNv12>(gpu->gles, gpu->glesPool, pool);
            });
        if (!added) return added;
    }
    pack->computeProbe->kernel = kNativePack;
    pack->inputDevice = machine.gpuDevice();
    pack->name = "OQ101 GPU RGBA8 → RGA NV12";
    encode->outputDomain = interop::dmabuf::kDmaBufDomain;
    return success();
}
} // namespace pano::assembly
