#include "pano/recipes/studio1211/metal_compute.hpp"

#include "pano/platforms/metal/render_pass.hpp"
#include <cstring>
#include <functional>
#include <mutex>
#include <utility>

#include "pano/platforms/metal/kernels/cylinder.hpp"
#include "pano/platforms/metal/kernels/global_rotation.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include "pano/platforms/metal/kernels/pano_rect.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::metal::kMetalDomain;

constexpr const char* kPositionsSlot = "studio1211.pano_rect.positions";
constexpr const char* kIndicesSlot = "studio1211.pano_rect.indices";
constexpr const char* kModelUvSlot = "studio1211.cylinder.model_uv";

bool isBgra8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::bgra &&
        descriptor.bitsPerSample == 8 && descriptor.hasAlpha;
}

bool isRgba16Float(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba &&
        descriptor.bitsPerSample == 16;
}

// 与 host 实现**逐条相同**的判据：10 bit 的半平面。容器宽度由 `sample` 说，
// `bitsPerSample` 说的是有效位深（见 `ImageDescriptor` 的注释）。
bool isP010(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm16 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.bitsPerSample == 10;
}

// 与 host 实现**逐条相同**的遮罩判据。两边不一致就等于同一个契约有两种解释。
bool isMask(const ImageDescriptor& descriptor) {
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8) {
        return false;
    }
    if (descriptor.channels != ChannelOrder::rgba &&
        descriptor.channels != ChannelOrder::bgra) {
        return false;
    }
    // 编码方式必须显式：unspecified 不能默认成 sRGB。
    return descriptor.color.transfer == ColorSpec::Transfer::sRgb ||
        descriptor.color.transfer == ColorSpec::Transfer::linear;
}

}  // namespace

// A bounded, unsubmitted rotation can be extended by P010 packing. Its producer
// owns both leases until completion; the Completion only weakly references it,
// so consumers can wait without creating a resource/completion ownership cycle.
struct Studio1211MetalCompute::PendingRotation : std::enable_shared_from_this<PendingRotation> {
    struct Signal : CompletionSource {
        std::weak_ptr<PendingRotation> pending;
        Status wait() const override {
            if (auto p = pending.lock())
                return p->finish();
            return CompletionSource::wait();
        }
        CompletionState state() const noexcept override {
            if (auto p = pending.lock()) {
                try {
                    return p->poll();
                } catch (...) {
                    return CompletionSource::state();
                }
            }
            return CompletionSource::state();
        }
    };
    platforms::metal::MetalContext *context;
    platforms::metal::RetainedMetalObject command;
    std::shared_ptr<Signal> signal = std::make_shared<Signal>();
    ResourceLease input, output;
    ResourceDescriptor target;
    std::mutex mutex;
    bool closed = false, submitted = false;
    explicit PendingRotation(platforms::metal::MetalContext &ctx)
        : context(&ctx), command(ctx.runtime()) {}
    Status settle(Status status) {
        closed = true;
        if (status)
            signal->signalReady();
        else
            signal->signalFailed(status.error());
        command.reset();
        input = {};
        output = {};
        return status;
    }
    Status completeLocked() {
        if (closed)
            return signal->CompletionSource::wait();
        if (!submitted) {
            return settle(platforms::metal::commitAndWait(context->runtime(), command.get(),
                                                          "Metal rotation + packing batch"));
        }
        context->runtime().send<void>(command.get(), "waitUntilCompleted");
        void *error = context->runtime().send<void *>(command.get(), "error");
        if (error)
            return settle(makeError(domain::platform, ErrorCode::deviceLost,
                                    platforms::metal::errorDescription(context->runtime(), error)));
        return settle(success());
    }
    Status finish() {
        std::lock_guard lock(mutex);
        return completeLocked();
    }
    CompletionState poll() {
        std::lock_guard lock(mutex);
        if (!closed) {
            if (!submitted) {
                context->runtime().send<void>(command.get(), "commit");
                submitted = true;
            }
            auto status = context->runtime().send<unsigned long long>(command.get(), "status");
            if (status == 4 || status == 5)
                (void)completeLocked();
        }
        return signal->CompletionSource::state();
    }
    // Atomically decide whether to append: a polling/waiting consumer can have
    // submitted rotation first. It then remains a valid standalone operation.
    Result<bool> appendAndFinish(const std::function<Status(void *)> &append) {
        std::lock_guard lock(mutex);
        if (closed || submitted) {
            if (auto status = completeLocked(); !status)
                return std::move(status).error();
            return false;
        }
        auto status = append(command.get());
        if (!status)
            return settle(std::move(status)).error();
        if (auto done = completeLocked(); !done)
            return std::move(done).error();
        return true;
    }
};
Studio1211MetalCompute::~Studio1211MetalCompute() {
    if (pendingRotation_)
        (void)pendingRotation_->finish();
}

bool Studio1211MetalCompute::supports(const ComputeRequest& request) const {
    if (!request.output.valid()) return false;
    // **与 host 实现逐条相同的判据。** 两边对同一个 kernel 名给出不同的
    // supports()，就等于同一个契约有两种解释——计划编译会按其中一种排好计划，
    // 执行时落到另一种上。
    if (request.kernel == kPanoRectKernel) {
        return request.imageInputCount == 4U &&
            request.bufferInputCount == 2U && request.outputCount == 2U &&
            request.parameterBytes == sizeof(PanoRectKernelParameters) &&
            isBgra8(request.output);
    }
    if (request.kernel == kCylinderCpstKernel) {
        return request.imageInputCount == 10U &&
            request.bufferInputCount == 2U && request.outputCount == 1U &&
            request.parameterBytes == sizeof(CylinderCpstKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kGlobalRotationKernel) {
        return request.imageInputCount == 1U && request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(GlobalRotationKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kP010DecodeKernel) {
        return request.imageInputCount == 2U && request.bufferInputCount == 0U &&
            request.outputCount == 2U &&
            request.parameterBytes == sizeof(P010DecodeKernelParameters) &&
            isRgba16Float(request.output);
    }
    // **P010 编码这一步在 Metal 上，不只是"也能"。** 产品那条路正是在 Metal 上做
    // 这一步（`convertGpuRgba16FloatToEncoderP010`），而新链此前只有 host 实现——
    // 两条路的量化与色度求和顺序各自与自己那侧的旧实现对照过，但**跨后端不保证
    // 逐位相同**（`p010_convert.hpp` 的抬头写了理由）。于是"与产品逐位一致"这句话
    // 在 macOS 上一直缺这一块。
    if (request.kernel == kP010EncodeKernel) {
        return request.imageInputCount == 1U && request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(P010EncodeKernelParameters) &&
            isP010(request.output);
    }
    // **NV12 那条出口不在这里。** 它是 RK3588 的平台事实（MPP 只出 8 bit），
    // Apple 的编码器收 P010。在这里返回 true 就等于承诺一条没有 kernel 会写的路。
    // **`studio1211.cylinder`（colorAdjust=0）在这里接不了。** 那条着色器总是
    // 应用 CPST，没有不应用的分支——见头文件。返回 true 然后在第一帧凑一组
    // 中性因子，等于发明一个产品没有的行为。
    return false;
}

Status Studio1211MetalCompute::ensureTopology(std::uint32_t meshWidth,
                                              std::uint32_t meshHeight) {
    // 尺寸没变就不重传。每帧重传一次 8K 网格的顶点与索引是白付的带宽，
    // 而网格拓扑在整段视频里不变——变的是 UV，那两块由调用方每帧给。
    if (meshWidth == topologyWidth_ && meshHeight == topologyHeight_ &&
        indexCount_ != 0U) {
        return success();
    }
    auto grid = buildPanoRectCpuGrid(meshWidth, meshHeight);
    if (!grid) return std::move(grid).error();

    positionsBytes_ = grid.value().vertices.size() * sizeof(PanoMeshVertex);
    indicesBytes_ = grid.value().indices.size() * sizeof(std::uint32_t);
    if (Status ok = cache_.uploadBuffer(kPositionsSlot,
                                        grid.value().vertices.data(),
                                        positionsBytes_);
        !ok) {
        return ok;
    }
    if (Status ok = cache_.uploadBuffer(kIndicesSlot,
                                        grid.value().indices.data(),
                                        indicesBytes_);
        !ok) {
        return ok;
    }
    topologyWidth_ = meshWidth;
    topologyHeight_ = meshHeight;
    indexCount_ = grid.value().indices.size();
    ++uploads_;
    return success();
}

Status Studio1211MetalCompute::ensureModelUv(std::uint32_t meshWidth,
                                             std::uint32_t meshHeight) {
    // 与拓扑同理：model UV 完全由网格尺寸决定，尺寸不变就不重传。
    if (meshWidth == modelUvWidth_ && meshHeight == modelUvHeight_ &&
        modelUvBytes_ != 0U) {
        return success();
    }
    // 归一化的网格坐标，逐行。它与顶点位置是**两件事**：柱面的顶点着色器
    // 单独插值 model position 与 model UV（着色器注释写着，把
    // `(position.x + 1) / 2` 换成 UV.x 会改变密网格上的 CPST 采样）。
    std::vector<float> modelUv;
    modelUv.reserve(static_cast<std::size_t>(meshWidth) * meshHeight * 2U);
    for (std::uint32_t y = 0; y < meshHeight; ++y) {
        for (std::uint32_t x = 0; x < meshWidth; ++x) {
            modelUv.push_back(meshWidth > 1U
                                  ? static_cast<float>(x) /
                                      static_cast<float>(meshWidth - 1U)
                                  : 0.0F);
            modelUv.push_back(meshHeight > 1U
                                  ? static_cast<float>(y) /
                                      static_cast<float>(meshHeight - 1U)
                                  : 0.0F);
        }
    }
    modelUvBytes_ = modelUv.size() * sizeof(float);
    if (Status ok = cache_.uploadBuffer(kModelUvSlot, modelUv.data(),
                                        modelUvBytes_);
        !ok) {
        return ok;
    }
    modelUvWidth_ = meshWidth;
    modelUvHeight_ = meshHeight;
    ++modelUvUploads_;
    return success();
}

Result<std::vector<ResourceLease>> Studio1211MetalCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Metal 配方 kernel 不支持这次请求：" + request.kernel);
    }
    if (images.size() != request.imageInputCount ||
        buffers.size() != request.bufferInputCount ||
        parameters.size() != request.parameterBytes ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }

    // 所有资源都必须已经在 Metal 域上。这个 adapter 不做跨域搬运——
    // 那要由 ResourceInterop 协商并由计划插入显式的 Transfer 节点。
    for (const ImageSurface& image : images) {
        if (!image.valid() || image.domain() != kMetalDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入图像无效或不在 Metal 资源域上");
        }
    }
    for (const BufferSurface& buffer : buffers) {
        if (!buffer.valid() || buffer.domain() != kMetalDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入缓冲无效或不在 Metal 资源域上");
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != kMetalDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在 Metal 资源域上");
        }
    }

    const bool appendRotation = pendingRotation_ && request.kernel == kP010EncodeKernel &&
                                images[0].lease().matches(pendingRotation_->target);
    if (pendingRotation_ && !appendRotation) {
        auto status = pendingRotation_->finish();
        pendingRotation_.reset();
        if (!status)
            return std::move(status).error();
    }
    for (const auto &image : images) {
        if (appendRotation && image.lease().matches(pendingRotation_->target))
            continue;
        if (auto status = image.ready().wait(); !status)
            return std::move(status).error();
    }
    for (const auto &buffer : buffers)
        if (auto status = buffer.ready().wait(); !status)
            return std::move(status).error();

    if (request.kernel == kCylinderCpstKernel) {
        return submitCylinderCpst(request, images, buffers, parameters, outputs);
    }
    if (request.kernel == kGlobalRotationKernel) {
        return submitGlobalRotation(request, images, parameters, outputs);
    }
    if (request.kernel == kP010EncodeKernel) {
        return submitP010Encode(request, images, parameters, outputs);
    }
    if (request.kernel == kP010DecodeKernel) {
        return submitP010Decode(request, images, parameters, outputs);
    }
    return submitPanoRect(request, images, buffers, parameters, outputs);
}

Result<std::vector<ResourceLease>> Studio1211MetalCompute::submitGlobalRotation(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    GlobalRotationKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转的参数尺寸与输出描述不一致");
    }
    if (!isRgba16Float(images[0].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "全局旋转的输入必须是 RGBA16Float");
    }
    // **管线要先建起来。** 这条着色器是预编译 AIR，不像 PanoRect / Cylinder 那样
    // 运行时从源码串编译——所以有人得把那份 AIR 注册进上下文。此前只有迁移对照做过
    // 这件事（它手里有旧库生成的那个头），于是产品路径上这一步在第一帧才失败，报的
    // 是"没有名为 global_rotation 的着色器库"。幂等，所以每帧叫一次没有代价。
    if (Status prepared = platforms::metal::kernels::prepareGlobalRotation(*context_);
        !prepared) {
        return std::move(prepared).error();
    }
    // **输入输出都已经是 Metal 纹理。** 走便利入口会让它们从 host 字节再走一遍。
    auto source = pool_->textureFor(images[0].lease().descriptor());
    if (!source) return std::move(source).error();
    auto target = pool_->textureFor(outputs[0].descriptor());
    if (!target) return std::move(target).error();

    platforms::metal::kernels::GlobalRotation3 rotation;
    rotation.values = params.rowMajor;
    platforms::metal::AutoreleasePool autorelease(context_->runtime());
    std::shared_ptr<PendingRotation> pending;
    if (batchCommands_) {
        pending = std::make_shared<PendingRotation>(*context_);
        void *command = context_->runtime().send<void *>(context_->commandQueue(), "commandBuffer");
        if (!command)
            return makeError(domain::platform, ErrorCode::internalError,
                             "Cannot create rotation batch");
        context_->runtime().send<void>(command, "retain");
        pending->command.reset(command);
        pending->signal->pending = pending;
        pending->input = images[0].lease();
        pending->target = outputs[0].descriptor();
    }
    if (Status ok = platforms::metal::kernels::encodeGlobalRotationInto(
            *context_, cache_, target.value(), source.value(), images[0].descriptor().width,
            images[0].descriptor().height, rotation, params.outputWidth, params.outputHeight,
            pending ? pending->command.get() : nullptr);
        !ok)
        return std::move(ok).error();
    auto lease = std::move(outputs[0])
                     .publish(pending ? Completion{pending->signal} : immediateCompletion());
    if (!lease)
        return std::move(lease).error();
    if (pending) {
        pending->output = lease.value();
        pendingRotation_ = std::move(pending);
    }
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211MetalCompute::submitP010Decode(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    P010DecodeKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.width != request.output.width || params.height != request.output.height ||
        params.width % 2U != 0U || params.height % 2U != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 解码参数必须与输出尺寸一致且宽高为偶数");
    }
    // Validate both eyes before dispatching either one.
    for (const auto& image : images) {
        const auto& source = image.descriptor();
        if (!isP010(source) || source.width != params.width || source.height != params.height) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "P010 解码输入格式或尺寸不匹配");
        }
    }
    std::vector<ResourceLease> published;
    std::array<platforms::metal::kernels::P010DecodeTarget, 2> targets;
    for (std::size_t eye = 0; eye < images.size(); ++eye) {
        auto luma = pool_->textureFor(images[eye].lease().descriptor(), 0U);
        if (!luma) return std::move(luma).error();
        auto chroma = pool_->textureFor(images[eye].lease().descriptor(), 1U);
        if (!chroma) return std::move(chroma).error();
        auto rgba = pool_->textureFor(outputs[eye].descriptor());
        if (!rgba) return std::move(rgba).error();
        targets[eye] = {rgba.value(), luma.value(), chroma.value()};
    }
    if (auto ok = platforms::metal::kernels::decodeP010Batch(*context_, targets, params.width,
                                                             params.height);
        !ok)
        return std::move(ok).error();
    for (std::size_t eye = 0; eye < images.size(); ++eye) {
        auto lease = std::move(outputs[eye]).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211MetalCompute::submitP010Encode(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    P010EncodeKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.width != request.output.width ||
        params.height != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 编码转换的参数尺寸与输出描述不一致");
    }
    // Cb/Cr 每 2×2 一对，所以宽高必须都是偶数。奇数不会报错，只会让最后一行
    // 或一列的色度取到越界的那一对。
    if (params.width % 2U != 0U || params.height % 2U != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 的宽高必须都是偶数");
    }
    const ImageDescriptor& source = images[0].descriptor();
    if (!isRgba16Float(source)) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "P010 编码转换的输入必须是 RGBA16Float");
    }
    if (source.width != params.width || source.height != params.height) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "P010 编码转换的输入尺寸与参数不一致");
    }
    // **这里不叫 `prepareP010`。** 那条是给便利入口用的（它要解码与编码两条管线）；
    // `encodeP010Into` 自己就会取编码那一条，而这一步用不到解码。多叫一次只是让
    // 一条用不到的管线也被编译出来——那不是幂等的代价问题，是一句不成立的话：
    // 这一步不依赖解码管线，写成依赖它会让"解码那半编不过"变成这一步的失败。
    // **输出是两张纹理**，不是一张：Y 是 R16Unorm 全分辨率、CbCr 是 RG16Unorm
    // 半分辨率，见 `metal/resource_pool.hpp` 的抬头。
    auto rgba = pool_->textureFor(images[0].lease().descriptor());
    if (!rgba) return std::move(rgba).error();
    auto luma = pool_->textureFor(outputs[0].descriptor(), 0U);
    if (!luma) return std::move(luma).error();
    auto chroma = pool_->textureFor(outputs[0].descriptor(), 1U);
    if (!chroma) return std::move(chroma).error();

    bool batched = false;
    if (pendingRotation_ && images[0].lease().matches(pendingRotation_->target)) {
        auto done = pendingRotation_->appendAndFinish([&](void *command) {
            return platforms::metal::kernels::encodeP010Into(*context_, luma.value(),
                                                             chroma.value(), rgba.value(),
                                                             params.width, params.height, command);
        });
        pendingRotation_.reset();
        if (!done)
            return std::move(done).error();
        batched = done.value();
        if (batched)
            ++fusedSubmissions_;
    }
    if (!batched) {
        if (auto ok = platforms::metal::kernels::encodeP010Into(
                *context_, luma.value(), chroma.value(), rgba.value(), params.width, params.height);
            !ok)
            return std::move(ok).error();
    }
    // 已经 commitAndWait 过，所以发布时给一个立即就绪的 Completion。
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211MetalCompute::submitPanoRect(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!isRgba16Float(images[0].descriptor()) ||
        !isRgba16Float(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两眼输入必须是 RGBA16Float");
    }
    if (!isMask(images[2].descriptor()) || !isMask(images[3].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两张遮罩必须是 4 通道 8 位，"
                         "且显式标明 sRGB 或线性编码");
    }

    PanoRectKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }

    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    if (Status ok = ensureTopology(params.meshWidth, params.meshHeight); !ok) {
        return std::move(ok).error();
    }
    auto positions = cache_.buffer(kPositionsSlot, positionsBytes_);
    if (!positions) return std::move(positions).error();
    auto indices = cache_.buffer(kIndicesSlot, indicesBytes_);
    if (!indices) return std::move(indices).error();

    platforms::metal::kernels::PanoRectResources resources;
    resources.positions = positions.value().buffer;
    resources.indices = indices.value().buffer;
    resources.indexCount = indexCount_;

    const auto texture = [&](const ImageSurface& surface) {
        return pool_->textureFor(surface.lease().descriptor());
    };
    auto master = texture(images[0]);
    if (!master) return std::move(master).error();
    auto slave = texture(images[1]);
    if (!slave) return std::move(slave).error();
    auto masterMask = texture(images[2]);
    if (!masterMask) return std::move(masterMask).error();
    auto slaveMask = texture(images[3]);
    if (!slaveMask) return std::move(slaveMask).error();
    resources.masterTexture = master.value();
    resources.slaveTexture = slave.value();
    resources.masterMask = masterMask.value();
    resources.slaveMask = slaveMask.value();

    auto masterUv = pool_->bufferFor(buffers[0].lease().descriptor());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = pool_->bufferFor(buffers[1].lease().descriptor());
    if (!slaveUv) return std::move(slaveUv).error();
    resources.masterUv = masterUv.value();
    resources.slaveUv = slaveUv.value();

    // **顺序按 camera 序号**：outputs[0] = lower = master = camera 0，
    // outputs[1] = upper = slave = camera 1。`PanoRectResources` 的字段名是
    // upper/lower，两处顺序不同是有意的，所以这一步必须显式写出来。
    auto lower = pool_->textureFor(outputs[0].descriptor());
    if (!lower) return std::move(lower).error();
    auto upper = pool_->textureFor(outputs[1].descriptor());
    if (!upper) return std::move(upper).error();
    resources.lower = lower.value();
    resources.upper = upper.value();

    platforms::metal::kernels::PanoRectGeometry geometry;
    geometry.outputWidth = params.outputWidth;
    // 见 `PanoRectKernelParameters::panoramaHeight`：光栅坐标按**全幅**算，
    // 只渲染 [firstRow, firstRow + 输出面高度) 这几行。
    geometry.outputHeight = params.panoramaHeight != 0U
        ? params.panoramaHeight
        : params.outputHeight;
    geometry.firstRow = params.firstRow;
    geometry.rowCount = params.outputHeight;
    if (geometry.firstRow + geometry.rowCount > geometry.outputHeight) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的带子越出全幅光栅");
    }

    if (Status ok = platforms::metal::kernels::encodePanoRectInto(
            *context_, resources, geometry);
        !ok) {
        return std::move(ok).error();
    }

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (WritableLease& output : outputs) {
        // 渲染已经 commitAndWait 过，所以发布时给一个立即就绪的 Completion。
        // 若将来改成不等待提交，这里必须换成真正的 GPU 完成信号——发布一个
        // 假的"已就绪"会让下游读到还没画完的纹理。
        auto lease = std::move(output).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211MetalCompute::submitCylinderCpst(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    // 顺序：slave 原图、master 原图、AI seam，然后七张逐列补偿表。
    // **与 PanoRect 相反**——柱面 framebuffer 顶部用 slave/Camera01。
    if (!isRgba16Float(images[0].descriptor()) ||
        !isRgba16Float(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的两眼原图必须是 RGBA16Float");
    }
    if (!isBgra8(images[2].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的 seam 输入必须是 BGRA8");
    }
    // 七张表：一行高的 float32。四通道的三个分量装 Y/Cr/Cb，两通道的装
    // master/slave 两路——与 host 那边逐条相同的判据。
    const bool wide[7] = {true, true, false, false, true, true, false};
    for (unsigned table = 0; table < 7U; ++table) {
        const ImageDescriptor& descriptor = images[3U + table].descriptor();
        if (descriptor.height != 1U || descriptor.width == 0U ||
            descriptor.sample != SampleType::float32 ||
            descriptor.bitsPerSample != 32) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "逐列补偿表必须是一行高的 float32");
        }
        const ChannelOrder expected =
            wide[table] ? ChannelOrder::rgba : ChannelOrder::rg;
        if (descriptor.channels != expected) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "逐列补偿表的通道数与它承载的分量数不符");
        }
    }

    CylinderCpstKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    // **因子表的宽度必须等于 seam 的宽度。** 着色器把因子的列索引直接当 seam
    // 的列索引用；错位不报错，只会让接缝处颜色整体偏移。
    if (images[3].descriptor().width != images[2].descriptor().width) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "CPST 因子表的宽度必须等于 seam 宽度");
    }
    if (params.cpstSourceHeight <= 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "CPST 的源图高度必须为正");
    }

    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    if (Status ok = ensureTopology(params.meshWidth, params.meshHeight); !ok) {
        return std::move(ok).error();
    }
    if (Status ok = ensureModelUv(params.meshWidth, params.meshHeight); !ok) {
        return std::move(ok).error();
    }
    auto positions = cache_.buffer(kPositionsSlot, positionsBytes_);
    if (!positions) return std::move(positions).error();
    auto indices = cache_.buffer(kIndicesSlot, indicesBytes_);
    if (!indices) return std::move(indices).error();
    auto modelUv = cache_.buffer(kModelUvSlot, modelUvBytes_);
    if (!modelUv) return std::move(modelUv).error();

    platforms::metal::kernels::CylinderResources resources;
    resources.positions = positions.value().buffer;
    resources.indices = indices.value().buffer;
    resources.modelUv = modelUv.value().buffer;
    resources.indexCount = indexCount_;

    const auto texture = [&](const ImageSurface& surface) {
        return pool_->textureFor(surface.lease().descriptor());
    };
    // **这七张表本来就是 Metal 纹理。** 这正是 `CylinderResources` 存在的理由：
    // 走 `encodeCylinder` 的便利入口会让它们从 host 字节再上传一遍。
    void** const slots[10] = {
        &resources.slaveTexture, &resources.masterTexture,
        &resources.seamTexture,  &resources.factor00,
        &resources.factor01,     &resources.alpha,
        &resources.meanGray,     &resources.edgeFactor00,
        &resources.edgeFactor01, &resources.edgeAlpha};
    // 表的位置只有 `compensation_tables.hpp` 一份说法。这里用它核对，而不是
    // 让第 3 到第 9 格的下标在这个文件里再写一遍。
    static_assert(kCylinderCpstFirstTableInput == 3U,
                  "七张表前面是 slave、master、seam 三张图");
    static_assert(cylinderCpstImageIndex(CompensationTableSlot::meanGray) == 6U,
                  "mean_gray 占第 6 格");
    for (unsigned index = 0; index < 10U; ++index) {
        auto handle = texture(images[index]);
        if (!handle) return std::move(handle).error();
        *slots[index] = handle.value();
    }

    auto masterUv = pool_->bufferFor(buffers[0].lease().descriptor());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = pool_->bufferFor(buffers[1].lease().descriptor());
    if (!slaveUv) return std::move(slaveUv).error();
    resources.masterUv = masterUv.value();
    resources.slaveUv = slaveUv.value();

    auto target = pool_->textureFor(outputs[0].descriptor());
    if (!target) return std::move(target).error();
    resources.target = target.value();

    platforms::metal::kernels::CylinderOptions options;
    options.stitchWidth = params.stitchWidth;
    options.textureScale = params.textureScale;
    options.sourceHeight = static_cast<float>(params.cpstSourceHeight);
    const platforms::metal::kernels::CylinderCompensationScalars scalars{
        params.extAlphaHeight, params.edgeExtAlphaHeight};

    if (Status ok = platforms::metal::kernels::encodeCylinderInto(
            *context_, resources, options, scalars, params.outputWidth,
            params.outputHeight, indexCount_);
        !ok) {
        return std::move(ok).error();
    }

    // 渲染已经 commitAndWait 过，所以发布时给一个立即就绪的 Completion。
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    ++dispatches_;
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

}  // namespace pano::recipes::studio1211
