#include "pano/interop/dmabuf/device_services.hpp"
#include "pano/interop/dmabuf/resource_access.hpp"
#include "pano/assembly/machine.hpp"

#include <sstream>
#include <utility>

#include "pano/interop/dmabuf/adopted.hpp"
#include "pano/interop/dmabuf/domain_interop.hpp"
#include "pano/interop/dmabuf/resource_access.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/interop/negotiator.hpp"
#include "pano/platforms/gles/device_services.hpp"
#include "pano/platforms/gles/domain_interop.hpp"
#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/domain_interop.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/metal/device_services.hpp"
#include "pano/platforms/metal/domain_interop.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/rockchip/image_processing.hpp"
#include "pano/platforms/rockchip/video_decoding.hpp"
#include "pano/platforms/rockchip/video_encoding.hpp"

#if defined(__APPLE__)
#include "pano/platforms/apple/video_codec.hpp"
#include "apple_video_bridge.hpp"
#include "pano/platforms/metal/kernels/cylinder.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include "pano/platforms/metal/kernels/pano_rect.hpp"
#endif

namespace pano::assembly {
namespace {

// 设备号。**写死而不是自增**：它们出现在冻结的计划里，自增会让同一份配置在
// 装了不同后端的两台机器上得到不同的计划指纹。
constexpr BackendDeviceID kHostDevice{1};
constexpr BackendDeviceID kGpuDevice{2};
constexpr BackendDeviceID kDmaBufDevice{3};

}  // namespace

struct Machine::State {
    // **`gpuHandles` 必须第一个声明，也就是最后一个销毁。**
    //
    // `MetalResourcePool` 的抬头写着「context 必须在池的整个生命期内有效」，而它
    // 持有的是指向 `MetalContext` 里那个 `ObjcRuntime` 的裸指针——析构时要用它
    // 给每一块 `release`。而池的最后一份引用在 `services` 里（`MetalDeviceServices`
    // 与 `gpuAccess` 都持有它）。`gpuHandles` 原先声明在最后，于是它第一个销毁：
    // 上下文没了，池还在，析构里那个 `send` 跳到地址 0。
    //
    // 这个顺序错误一直存在，但**一直不显形**：在补上上传那条路之前，没有任何
    // 用例真的从 Metal 池里分配过纹理，于是池的析构里那个循环是空的。
    std::unique_ptr<GpuHandles> gpuHandles;

    MachineOptions options;
    DeviceCatalog catalog;
    ProviderRegistry registry;
    DeviceServicesSet services;
    interop::Negotiator negotiator;
    std::vector<BackendReport> report;

    std::shared_ptr<platforms::host::HostResourcePool> hostPool;
    std::shared_ptr<ResourceAccess> hostAccess;
    // GPU 域的映射口。**它要活到 Machine 结束**：`DeviceServicesSet` 只存
    // shared_ptr，而 `DomainUploader` 拿的是裸指针。
    std::shared_ptr<ResourceAccess> gpuAccess;
    std::shared_ptr<interop::dmabuf::DmaBufResourcePool> dmaBufPool;
    std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions;
    std::shared_ptr<interop::dmabuf::ImageSource> dmaBufSource;
    std::optional<BackendDeviceID> gpu;
    std::optional<BackendDeviceID> dmaBuf;

    void note(std::string id, bool available, std::string detail) {
        report.push_back(
            BackendReport{std::move(id), available, std::move(detail)});
    }
};

Machine::Machine(std::unique_ptr<State> state) : state_(std::move(state)) {}
Machine::~Machine() = default;

const DeviceCatalog& Machine::catalog() const noexcept {
    return state_->catalog;
}
ProviderRegistry& Machine::registry() noexcept { return state_->registry; }
const ProviderRegistry& Machine::registry() const noexcept {
    return state_->registry;
}
const DeviceServicesSet& Machine::services() const noexcept {
    return state_->services;
}
ResourceInterop& Machine::interop() noexcept { return state_->negotiator; }
const std::vector<BackendReport>& Machine::report() const noexcept {
    return state_->report;
}
BackendDeviceID Machine::hostDevice() const noexcept { return kHostDevice; }
std::optional<BackendDeviceID> Machine::gpuDevice() const noexcept {
    return state_->gpu;
}
std::optional<BackendDeviceID> Machine::dmaBufDevice() const noexcept {
    return state_->dmaBuf;
}
const std::shared_ptr<ResourceAccess>& Machine::hostAccess() const noexcept {
    return state_->hostAccess;
}
Machine::GpuHandles* Machine::gpu() noexcept {
    return state_->gpuHandles.get();
}
const Machine::GpuHandles* Machine::gpu() const noexcept {
    return state_->gpuHandles.get();
}
const std::shared_ptr<interop::dmabuf::DmaBufResourcePool>& Machine::dmaBufPool() const noexcept { return state_->dmaBufPool; }

const std::shared_ptr<interop::dmabuf::ImageSource>& Machine::dmaBufSource()
    const noexcept {
    return state_->dmaBufSource;
}

Result<DomainUploader> Machine::uploaderFor(BackendDeviceID device) const {
    return DomainUploader::create(state_->services, kHostDevice, device);
}

Context Machine::makeContext() {
    return Context{state_->catalog, state_->registry, state_->negotiator,
                   state_->services};
}

void Machine::noteBackend(std::string id, bool available, std::string detail) {
    state_->note(std::move(id), available, std::move(detail));
}

std::string Machine::describe() const {
    std::ostringstream out;
    for (const BackendReport& entry : state_->report) {
        out << entry.id << '=' << (entry.available ? "yes" : "no");
        if (!entry.detail.empty()) out << " (" << entry.detail << ')';
        out << '\n';
    }
    return out.str();
}

Result<std::unique_ptr<Machine>> Machine::probe(MachineOptions options) {
    const bool tunedAppleEncoder =
        options.appleEncoderPolicy.realTime != platforms::apple::AppleEncoderPolicy{}.realTime ||
        options.appleEncoderPolicy.prioritizeSpeedOverQuality || options.appleEncoderPolicy.quality.has_value();
    if (tunedAppleEncoder && !options.enableHardwareCodec)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Encoder policy requires enabled codec backend");
#if !defined(__APPLE__)
    if (tunedAppleEncoder)
        return makeError(domain::platform, ErrorCode::unsupported, "Apple encoder policy requires an Apple platform");
#endif
    auto state = std::make_unique<State>();
    state->options = options;

    // ---- 主机域。它一定要有：连它都装不起来意味着连内存都分配不出来。 ----
    state->hostPool = platforms::host::HostResourcePool::create();
    if (state->hostPool == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "主机资源池建不起来");
    }
    state->hostAccess =
        std::make_shared<platforms::host::HostResourceAccess>(state->hostPool);
    DeviceDescriptor host;
    host.physical = PhysicalDeviceID{1};
    host.backend = kHostDevice;
    host.name = "Host CPU";
    host.domains = {domains::host};
    if (Status added = state->catalog.add(host); !added) {
        return std::move(added).error();
    }
    if (Status added = state->services.add(
            kHostDevice,
            std::make_shared<platforms::host::HostDeviceServices>(
                state->hostPool, options.hostBudgetBytes),
            state->hostAccess);
        !added) {
        return std::move(added).error();
    }
    (void)state->negotiator.add(
        std::make_shared<platforms::host::HostDomainInterop>());
    state->note("host", true, "HostResourcePool");

    // ---- GPU：Apple 上是 Metal，Linux 上是 GLES。两者互斥。 ----
    if (!options.enableGpu) {
        state->note("gpu", false, "调用方显式关闭");
    } else {
        auto handles = std::make_unique<GpuHandles>();
#if defined(__APPLE__)
        // **每个 kernel 的着色器源码都要一起编进默认库**：一个 `MetalContext`
        // 只有一个默认库，而 PanoRect、Cylinder 与 P010 各有自己的源码。分几个
        // 上下文会让它们各自持有一份设备与队列，那样同一帧的几步之间就要跨队列同步。
        //
        // 少拼一份不会在这里报错，只会让那个 kernel 在**第一帧**才失败，报的是
        // "找不到这个函数"——而那句话指向的是着色器名，不是这里。
        const std::string combined =
            std::string{platforms::metal::kernels::panoRectShaderSource()} +
            "\n" + platforms::metal::kernels::cylinderShaderSource() + "\n" +
            platforms::metal::kernels::p010ShaderSource();
        if (Status ready = handles->metal.initialize(combined); !ready) {
            state->note("gpu.metal", false, ready.error().message());
        } else {
            auto pool = platforms::metal::MetalResourcePool::create(handles->metal);
            if (!pool) {
                state->note("gpu.metal", false, pool.error().message());
            } else {
                handles->metalPool = std::move(pool).value();
                handles->usingMetal = true;
                state->note("gpu.metal", true, handles->metal.deviceName());
            }
        }
#else
        if (Status ready = handles->gles.initialize(); !ready) {
            state->note("gpu.gles", false, ready.error().message());
        } else {
            auto pool =
                platforms::gles::GlesResourcePool::create(handles->gles.api());
            if (!pool) {
                state->note("gpu.gles", false, pool.error().message());
            } else {
                handles->glesPool = std::move(pool).value();
                handles->usingGles = true;
                std::string detail = handles->gles.deviceInfo().renderer;
                // **软件光栅要说出来。** llvmpipe 跑得出正确结果但比 host provider
                // 还慢，把它当成"有 GPU"会让计划把重活排给它。
                if (handles->gles.deviceInfo().softwareRasterizer) {
                    detail += "（软件光栅，不作为加速后端）";
                }
                state->note("gpu.gles", true, detail);
            }
        }
#endif
        if (handles->usingMetal || handles->usingGles) {
            DeviceDescriptor gpu;
            gpu.physical = PhysicalDeviceID{2};
            gpu.backend = kGpuDevice;
            gpu.domains = {handles->usingMetal ? platforms::metal::kMetalDomain
                                               : platforms::gles::kGlesDomain};
            if (handles->usingMetal) {
                gpu.name = "Metal";
                // 映射口一起登记：少了它，`DomainUploader` 建不出来，于是
                // 配方层的遮罩、网格、补偿表都没法送上 GPU——那正是 D-9。
                state->gpuAccess =
                    std::make_shared<platforms::metal::MetalResourceAccess>(
                        handles->metalPool, state->hostAccess);
                (void)state->services.add(
                    kGpuDevice,
                    std::make_shared<platforms::metal::MetalDeviceServices>(
                        handles->metalPool, options.deviceBudgetBytes),
                    state->gpuAccess);
                (void)state->negotiator.add(
                    std::make_shared<platforms::metal::MetalDomainInterop>());
            } else {
                gpu.name = "OpenGL ES";
                state->gpuAccess =
                    std::make_shared<platforms::gles::GlesResourceAccess>(
                        handles->glesPool, state->hostAccess);
                (void)state->services.add(
                    kGpuDevice,
                    std::make_shared<platforms::gles::GlesDeviceServices>(
                        handles->gles.api(), handles->glesPool,
                        options.deviceBudgetBytes),
                    state->gpuAccess);
                (void)state->negotiator.add(
                    std::make_shared<platforms::gles::GlesDomainInterop>(
                        handles->gles));
            }
            if (Status added = state->catalog.add(gpu); added) {
                state->gpu = kGpuDevice;
            }
            state->gpuHandles = std::move(handles);
        }
    }

    // ---- DMA-BUF。它属于总线，不属于某台设备——但计划要一个设备号。 ----
    if (!options.enableDmaBuf) {
        state->note("dmabuf", false, "调用方显式关闭");
    } else {
        auto pool = interop::dmabuf::DmaBufResourcePool::create();
        if (!pool) {
            state->note("dmabuf", false, pool.error().message());
        } else {
            state->dmaBufPool = std::move(pool).value();
            state->adoptions = interop::dmabuf::AdoptedDmaBufTable::create();
            // 消费侧要的是"把描述符换成原生 `Image`"，而**分配来的与收养来的都要
            // 能换**：池管自己分配的那些（RGA 的输出），解码器的帧由收养表管，而
            // `AllocationID` 只在各自的登记表里唯一。
            //
            // 这里交出一个把两者串起来的源。只交池那一份的时候，板子上零拷贝那条
            // 输入（解码器的 DMA-BUF 直接喂 GLES PanoRect）会报"池里没有这块
            // 分配"——那句话听起来像生命周期问题，其实是问错了对象。
            state->dmaBufSource =
                std::make_shared<interop::dmabuf::CompositeImageSource>(
                    std::vector<std::shared_ptr<interop::dmabuf::ImageSource>>{
                        state->dmaBufPool, state->adoptions});
            DeviceDescriptor bus;
            bus.physical = PhysicalDeviceID{3};
            bus.backend = kDmaBufDevice;
            bus.name = "DMA-BUF";
            bus.domains = {interop::dmabuf::kDmaBufDomain};
            if (Status added = state->catalog.add(bus); added) {
                state->dmaBuf = kDmaBufDevice;
                (void)state->services.add(kDmaBufDevice,
                    std::make_shared<interop::dmabuf::DmaBufDeviceServices>(state->dmaBufPool),
                    std::make_shared<interop::dmabuf::DmaBufResourceAccess>(state->dmaBufPool, state->hostAccess));
            }
            (void)state->negotiator.add(
                std::make_shared<interop::dmabuf::DmaBufDomainInterop>());
            state->note("dmabuf", true, "系统堆");
        }
    }

    // ---- RGA：固定功能 2D，在 DMA-BUF 域上。 ----
    if (!options.enableRga) {
        state->note("rga", false, "调用方显式关闭");
    } else if (state->dmaBufPool == nullptr) {
        // **原因要说准。** "没有 RGA"与"有 RGA 但没有 DMA-BUF 可喂"是两种不同的
        // 下一步。
        state->note("rga", false, "没有 DMA-BUF，RGA 无从取用");
    } else {
        auto processing = std::make_shared<platforms::rockchip::RgaImageProcessing>(
            state->dmaBufPool);
        ImageOperationRequest probe;
        probe.operation = ImageOperation::copy;
        // 用一份最小的合法请求问它，而不是直接问库在不在：`supports()` 的答案才是
        // 计划编译会看到的那个。
        ImageDescriptor descriptor;
        descriptor.width = 64;
        descriptor.height = 64;
        descriptor.sample = SampleType::unorm8;
        descriptor.channels = ChannelOrder::rgba;
        descriptor.bitsPerSample = 8;
        descriptor.hasAlpha = true;
        descriptor.validRegion = Rect{0, 0, 64, 64};
        probe.source = descriptor;
        probe.destination = descriptor;
        if (!processing->supports(probe)) {
            state->note("rga", false, "这台机器上没有可用的 RGA");
        } else if (Status added = state->registry.add<ImageProcessing>(
                       "rockchip.rga", kDmaBufDevice, std::move(processing));
                   !added) {
            state->note("rga", false, added.error().message());
        } else {
            state->note("rga", true, "librga");
        }
    }

    // ---- 编解码。 ----
    if (!options.enableHardwareCodec) {
        state->note("codec", false, "调用方显式关闭");
    } else {
#if defined(__APPLE__)
        auto decoderFactory =
            std::make_shared<platforms::apple::AppleVideoDecoderFactory>(
                state->hostPool);
        auto encoderFactory =
            std::make_shared<platforms::apple::AppleVideoEncoderFactory>(
                state->hostAccess, domains::host, options.appleEncoderPolicy);
        (void)state->registry.add<VideoDecoderFactory>(
            "apple.videotoolbox.decode", kHostDevice, decoderFactory);
        (void)state->registry.add<VideoEncoderFactory>(
            "apple.videotoolbox.encode", kHostDevice, encoderFactory);
        state->note("codec.videotoolbox", true, "VideoToolbox");
        if (state->gpuHandles && state->gpuHandles->usingMetal) {
            auto native = registerAppleMetalVideo(state->gpuHandles->metal,
                state->gpuHandles->metalPool, state->registry, kGpuDevice, options.appleEncoderPolicy);
            state->note("codec.videotoolbox.metal", bool(native),
                native ? "CVPixelBuffer shared Metal planes" : native.error().message());
        }
#else
        if (!platforms::rockchip::mppAvailable()) {
            state->note("codec.mpp", false, "这台机器上没有 MPP");
        } else {
            // 解码器同时能出主机 P010 与原生 DMA-BUF；给了收养表它才接后者。
            auto decoderFactory =
                std::make_shared<platforms::rockchip::MppVideoDecoderFactory>(
                    state->hostPool, state->adoptions);
            (void)state->registry.add<VideoDecoderFactory>(
                "rockchip.mpp.decode", kHostDevice, decoderFactory);
            auto encoderFactory =
                std::make_shared<platforms::rockchip::MppVideoEncoderFactory>(
                    state->hostAccess, state->dmaBufPool);
            (void)state->registry.add<VideoEncoderFactory>(
                "rockchip.mpp.encode", kHostDevice, encoderFactory);
            state->note("codec.mpp", true, "librockchip_mpp");
        }
#endif
    }

    return std::unique_ptr<Machine>(new Machine(std::move(state)));
}

}  // namespace pano::assembly
