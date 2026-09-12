// `studio1211.pano_rect` 的 GLES 后端**直接采 DMA-BUF 的两眼**。
//
// 这是板子上真正的输入路径：MPP 解出来的帧就在 DMA-BUF 里，协商方对
// `dmabuf → gles` 给出的是 `nativeShare`（`interop.real_domains` 在板子上量到的）。
// 也就是说那条**零拷贝边是真的**——但此前这个 adapter 只收 `kGlesDomain`，于是
// 协商出来的那条边在 `ComputeProviding` 这条路上根本用不上：解码出来的帧必须先经
// 主机内存搬一遍，而那正是整套设计要避免的事。
//
// 平台层早就备好了（`PanoRectBindings::external` + `DmaBufImportCache` + 改写出来
// 的外部采样着色器，并由 `sdk.migration_gles_dmabuf_pano_rect` 用 MPP 的真实
// AFBC / NV15 帧与旧实现逐位对照过）。这个用例验的是**接线**：
//
//   1. 适配层真的做了 EGL 导入——`dmaBufImportCount()` 是"零拷贝真的发生了"的
//      唯一证据。只断言"跑出了图"的话，一条悄悄经过主机内存的路同样跑得出图；
//   2. 与直接调 `encodePanoRectInto` 的那条路**逐位相同**；
//   3. 同一块分配连续两帧**不重复导入**（导入很贵）；
//   4. 两眼混域、以及没有 DMA-BUF 池时如实拒绝，而不是退回一条经主机的路。
//
// 需要板子：DMA-BUF 堆 + EGL 的 DMA-BUF 导入扩展。缺任一项返回 77。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/interop/dmabuf/resource_access.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/kernels/pano_rect.hpp"
#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/gles_compute.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::interop::dmabuf::DmaBufResourceAccess;
using pano::interop::dmabuf::DmaBufResourcePool;
using pano::interop::dmabuf::kDmaBufDomain;
using pano::platforms::gles::GlesContext;
using pano::platforms::gles::GlesMeshSlot;
using pano::platforms::gles::GlesResourceAccess;
using pano::platforms::gles::GlesResourceCache;
using pano::platforms::gles::GlesResourcePool;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
namespace kernels = pano::platforms::gles::kernels;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kEyeWidth = 64;
// **偶数高度**：4:2:0 半平面的色度平面是半高，奇数高度没有唯一的取整方式。
constexpr std::uint32_t kEyeHeight = 64;
constexpr std::uint32_t kMeshWidth = 24;
constexpr std::uint32_t kMeshHeight = 12;
constexpr std::uint32_t kOutWidth = 64;
constexpr std::uint32_t kOutHeight = 32;

ImageDescriptor nv12(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 8;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::bt709;
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

ImageDescriptor bgra8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

ImageDescriptor maskDescriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.color.transfer = ColorSpec::Transfer::sRgb;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

// 在 DMA-BUF 上造一张 NV12。亮度逐列递增、色度逐行变化——两者都常数的话
// "采样坐标接错了"不可观测。
Result<ImageSurface> makeNv12(DmaBufResourcePool& pool,
                              DmaBufResourceAccess& access, std::uint8_t base) {
    const ImageDescriptor descriptor = nv12(kEyeWidth, kEyeHeight);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto luma = view.value()->plane(0U);
        if (!luma) return std::move(luma).error();
        for (std::uint32_t y = 0; y < kEyeHeight; ++y) {
            std::uint8_t* row = luma.value().data + y * luma.value().rowStride;
            for (std::uint32_t x = 0; x < kEyeWidth; ++x) {
                row[x] = static_cast<std::uint8_t>(base + (x * 3U) % 200U);
            }
        }
        if (view.value()->planeCount() > 1U) {
            auto chroma = view.value()->plane(1U);
            if (!chroma) return std::move(chroma).error();
            for (std::uint32_t y = 0; y < kEyeHeight / 2U; ++y) {
                std::uint8_t* row =
                    chroma.value().data + y * chroma.value().rowStride;
                for (std::uint32_t x = 0; x < kEyeWidth; x += 2U) {
                    row[x] = static_cast<std::uint8_t>(96U + (y * 5U) % 120U);
                    row[x + 1U] = static_cast<std::uint8_t>(160U - (y * 3U) % 100U);
                }
            }
        }
    }
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<ImageSurface> makeMask(HostResourcePool& hostPool,
                             HostResourceAccess& hostAccess,
                             GlesResourcePool& glesPool,
                             GlesResourceAccess& glesAccess,
                             std::uint8_t coverage) {
    const ImageDescriptor descriptor = maskDescriptor(kEyeWidth, kEyeHeight);
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < descriptor.width; ++x) {
                row[x * 4U + 0U] = coverage;
                row[x * 4U + 1U] = coverage;
                row[x * 4U + 2U] = coverage;
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto hostPublished = std::move(hostLease).value().publish(Completion{});
    if (!hostPublished) return std::move(hostPublished).error();
    const ImageSurface hostSurface{descriptor,
                                   std::move(hostPublished).value()};
    auto deviceLease = glesPool.acquireImage(descriptor);
    if (!deviceLease) return std::move(deviceLease).error();
    if (Status ok = glesAccess.uploadFromHost(hostSurface, deviceLease.value(),
                                              descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(deviceLease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<BufferSurface> makeMesh(GlesResourcePool& pool,
                               GlesResourceAccess& access, bool uReversed) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
    descriptor.byteSize = static_cast<std::uint64_t>(descriptor.elementStride) *
        kMeshWidth * kMeshHeight;
    std::vector<PanoMeshTexCoord> points(kMeshWidth * kMeshHeight);
    for (std::uint32_t y = 0; y < kMeshHeight; ++y) {
        for (std::uint32_t x = 0; x < kMeshWidth; ++x) {
            const float ramp =
                static_cast<float>(x) / static_cast<float>(kMeshWidth - 1U);
            points[y * kMeshWidth + x].u =
                uReversed ? (0.9F - 0.8F * ramp) : (0.1F + 0.8F * ramp);
            points[y * kMeshWidth + x].v =
                static_cast<float>(y) / static_cast<float>(kMeshHeight - 1U);
        }
    }
    auto lease = pool.acquireBuffer(descriptor);
    if (!lease) return std::move(lease).error();
    const auto* raw = reinterpret_cast<const std::byte*>(points.data());
    if (Status ok = access.uploadBuffer(
            lease.value(),
            std::span<const std::byte>{
                raw, points.size() * sizeof(PanoMeshTexCoord)});
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

ComputeRequest makeRequest() {
    ComputeRequest request;
    request.kernel = kPanoRectKernel;
    request.imageInputCount = 4;
    request.bufferInputCount = 2;
    request.output = bgra8(kOutWidth, kOutHeight);
    request.outputCount = 2;
    request.parameterBytes = sizeof(PanoRectKernelParameters);
    return request;
}

PanoRectKernelParameters makeParameters() {
    PanoRectKernelParameters params;
    params.outputWidth = kOutWidth;
    params.outputHeight = kOutHeight;
    params.meshWidth = kMeshWidth;
    params.meshHeight = kMeshHeight;
    params.slaveRowBegin = 0;
    params.slaveRowEnd = kMeshHeight * 65U / 100U;
    params.masterRowBegin = kMeshHeight * 35U / 100U;
    params.masterRowEnd = kMeshHeight;
    return params;
}

}  // namespace

int main() {
    std::printf("GLES 后端直接采 DMA-BUF 的两眼\n");

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("\n这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        return failures == 0 ? 77 : 1;
    }
    const auto support = platforms::gles::queryDmaBufImportSupport(context);
    if (!support.basicImport) {
        std::printf("\n这台机器的 EGL 没有 DMA-BUF 导入扩展，跳过。\n");
        return failures == 0 ? 77 : 1;
    }
    auto dmaBufPool = DmaBufResourcePool::create();
    if (!dmaBufPool) {
        std::printf("\n这台机器上没有 DMA-BUF 堆：%s\n",
                    dmaBufPool.error().message().c_str());
        return failures == 0 ? 77 : 1;
    }
    std::printf("  渲染器：%s\n", context.deviceInfo().renderer.c_str());

    auto glesPool = GlesResourcePool::create(context.api());
    check(glesPool.hasValue(), "建 GLES 资源池");
    if (!glesPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess glesAccess{glesPool.value(), hostAccess};
    DmaBufResourceAccess dmaAccess{dmaBufPool.value(), hostAccess};

    auto master = makeNv12(*dmaBufPool.value(), dmaAccess, 40U);
    auto slave = makeNv12(*dmaBufPool.value(), dmaAccess, 150U);
    auto masterMask = makeMask(*hostPool, *hostAccess, *glesPool.value(),
                               glesAccess, 255U);
    auto slaveMask = makeMask(*hostPool, *hostAccess, *glesPool.value(),
                              glesAccess, 144U);
    auto masterMesh = makeMesh(*glesPool.value(), glesAccess, false);
    auto slaveMesh = makeMesh(*glesPool.value(), glesAccess, true);
    check(master.hasValue() && slave.hasValue() && masterMask.hasValue() &&
              slaveMask.hasValue() && masterMesh.hasValue() &&
              slaveMesh.hasValue(),
          "夹具建起来了（两眼在 DMA-BUF，遮罩与网格在 GLES）");
    if (!master || !slave || !masterMask || !slaveMask || !masterMesh ||
        !slaveMesh) {
        std::printf("  [调试] %s\n",
                    master ? "" : master.error().describe().c_str());
        return 1;
    }
    check(master.value().domain() == kDmaBufDomain, "两眼真的在 DMA-BUF 域上");

    const std::vector<ImageSurface> images{master.value(), slave.value(),
                                           masterMask.value(),
                                           slaveMask.value()};
    const std::vector<BufferSurface> buffers{masterMesh.value(),
                                             slaveMesh.value()};
    const PanoRectKernelParameters parameters = makeParameters();
    std::vector<std::byte> bytes(sizeof(parameters));
    std::memcpy(bytes.data(), &parameters, sizeof(parameters));
    const ComputeRequest request = makeRequest();

    // ---- 没有 DMA-BUF 池时如实拒绝 ----
    //
    // 不是退回一条经主机内存的路——那正是这条零拷贝边要避免的事，而"悄悄慢一倍"
    // 不会有任何东西报出来。
    {
        Studio1211GlesCompute without{context, glesPool.value()};
        auto first = glesPool.value()->acquireImage(request.output);
        auto second = glesPool.value()->acquireImage(request.output);
        if (first && second) {
            WritableLease targets[2];
            targets[0] = std::move(first).value();
            targets[1] = std::move(second).value();
            auto refused = without.submit(request, images, buffers, bytes,
                                         std::span{targets, 2});
            check(!refused, "没有 DMA-BUF 池时收不了 DMA-BUF 的两眼");
            if (!refused) {
                check(refused.error().code() == ErrorCode::unsupported,
                      "理由是不支持");
            }
        }
    }

    Studio1211GlesCompute gles{context, glesPool.value(), dmaBufPool.value()};

    // ---- 两眼混域时如实拒绝 ----
    {
        // 一只眼换成 GLES 的遮罩（域对、格式不对都不要紧：域的检查在前面）。
        const std::vector<ImageSurface> mixed{master.value(), masterMask.value(),
                                              masterMask.value(),
                                              slaveMask.value()};
        auto first = glesPool.value()->acquireImage(request.output);
        auto second = glesPool.value()->acquireImage(request.output);
        if (first && second) {
            WritableLease targets[2];
            targets[0] = std::move(first).value();
            targets[1] = std::move(second).value();
            auto refused = gles.submit(request, mixed, buffers, bytes,
                                       std::span{targets, 2});
            check(!refused, "两眼混域被拒绝");
            if (!refused) {
                check(refused.error().code() == ErrorCode::incompatibleSurface,
                      "理由是面不兼容");
            }
        }
    }

    // ---- 真派发：走适配层 ----
    std::vector<std::vector<std::uint8_t>> viaAdapter;
    {
        auto first = glesPool.value()->acquireImage(request.output);
        auto second = glesPool.value()->acquireImage(request.output);
        check(first.hasValue() && second.hasValue(), "申请两张输出纹理");
        if (!first || !second) return 1;
        WritableLease targets[2];
        targets[0] = std::move(first).value();
        targets[1] = std::move(second).value();
        auto produced =
            gles.submit(request, images, buffers, bytes, std::span{targets, 2});
        if (!produced) {
            check(false, "适配层失败：" + produced.error().describe());
            return 1;
        }
        // **零拷贝真的发生了。** 这是唯一的证据：只断言"跑出了图"的话，一条悄悄
        // 经过主机内存的路同样跑得出图。
        check(gles.dmaBufImportCount() == 2U, "两眼各做了一次 EGL 导入");
        check(produced.value().size() == 2U, "拿回两张 MRT");

        for (const ResourceLease& lease : produced.value()) {
            const ImageSurface surface{request.output, lease};
            auto landing = hostPool->acquireImage(request.output);
            if (!landing) break;
            auto landed = glesAccess.copyToHost(surface, request.output,
                                                std::move(landing).value());
            if (!landed) break;
            const ImageSurface onHost{request.output,
                                      std::move(landed).value()};
            auto view = hostAccess->mapRead(onHost);
            if (!view) break;
            auto plane = view.value()->plane(0U);
            if (!plane) break;
            std::vector<std::uint8_t> pixels(
                static_cast<std::size_t>(kOutWidth) * kOutHeight * 4U);
            for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                std::memcpy(pixels.data() +
                                static_cast<std::size_t>(y) * kOutWidth * 4U,
                            plane.value().data + y * plane.value().rowStride,
                            static_cast<std::size_t>(kOutWidth) * 4U);
            }
            viaAdapter.push_back(std::move(pixels));
        }
        check(viaAdapter.size() == 2U, "两张都回读成功");
        if (viaAdapter.size() == 2U) {
            bool anyNonZero = false;
            for (std::uint8_t value : viaAdapter[0]) {
                if (value != 0U) { anyNonZero = true; break; }
            }
            check(anyNonZero, "outputs[0] 里有渲染结果");
            check(viaAdapter[0] != viaAdapter[1], "两张 MRT 内容不同");
        }
    }

    // ---- 同一块分配再跑一帧：不重复导入 ----
    {
        const std::size_t importsBefore = gles.dmaBufImportCount();
        const std::size_t hitsBefore = gles.dmaBufImportHitCount();
        auto first = glesPool.value()->acquireImage(request.output);
        auto second = glesPool.value()->acquireImage(request.output);
        if (first && second) {
            WritableLease targets[2];
            targets[0] = std::move(first).value();
            targets[1] = std::move(second).value();
            auto again = gles.submit(request, images, buffers, bytes,
                                     std::span{targets, 2});
            check(again.hasValue(), "第二帧派发成功");
            // 导入很贵。同一块分配跨帧必须命中缓存。
            check(gles.dmaBufImportCount() == importsBefore,
                  "同一块分配没有重复导入");
            check(gles.dmaBufImportHitCount() == hitsBefore + 2U,
                  "两眼都命中了导入缓存");
        }
    }

    // ---- 与直接调 kernel 的那条路逐位对照 ----
    //
    // 同一份导入、同一个着色器。适配层要是把哪一样接错了（遮罩顺序、上下两张
    // MRT 的去向、外部纹理的裁剪原点），这里就会显出来。
    {
        GlesResourceCache cache(context.api());
        GlesMeshSlot slot(context.api());
        platforms::gles::DmaBufImportCache imports(context);
        auto masterImage =
            dmaBufPool.value()->imageFor(master.value().lease().descriptor());
        auto slaveImage =
            dmaBufPool.value()->imageFor(slave.value().lease().descriptor());
        check(masterImage.hasValue() && slaveImage.hasValue(),
              "取到两眼的原生 DMA-BUF 描述");
        if (!masterImage || !slaveImage) return 1;
        auto masterTexture = imports.import("direct.master", masterImage.value());
        auto slaveTexture = imports.import("direct.slave", slaveImage.value());
        check(masterTexture.hasValue() && slaveTexture.hasValue(),
              "直接路径也导入成功");
        if (!masterTexture || !slaveTexture) return 1;

        auto grid = buildPanoRectCpuGrid(kMeshWidth, kMeshHeight);
        if (!grid) return 1;
        GlesMeshSlot::MeshTopology topology;
        topology.width = kMeshWidth;
        topology.height = kMeshHeight;
        topology.positions = {
            reinterpret_cast<const float*>(grid.value().vertices.data()),
            grid.value().vertices.size() * 4U};
        topology.indices = grid.value().indices;
        auto masterUv =
            glesPool.value()->bufferFor(masterMesh.value().lease().descriptor());
        auto slaveUv =
            glesPool.value()->bufferFor(slaveMesh.value().lease().descriptor());
        if (!masterUv || !slaveUv) return 1;
        if (Status ok = slot.bindDeviceUv(topology, /*withModelUv=*/false,
                                          masterUv.value(), slaveUv.value());
            !ok) {
            check(false, "直接路径绑网格失败：" + std::move(ok).error().message());
            return 1;
        }

        auto lower = glesPool.value()->acquireImage(request.output);
        auto upper = glesPool.value()->acquireImage(request.output);
        if (!lower || !upper) return 1;
        WritableLease lowerLease = std::move(lower).value();
        WritableLease upperLease = std::move(upper).value();
        auto lowerTexture =
            glesPool.value()->textureFor(lowerLease.descriptor());
        auto upperTexture =
            glesPool.value()->textureFor(upperLease.descriptor());
        auto framebuffer = cache.framebuffer("direct.render");
        if (!lowerTexture || !upperTexture || !framebuffer) return 1;

        kernels::PanoRectBindings bindings;
        bindings.masterTexture = masterTexture.value().texture;
        bindings.slaveTexture = slaveTexture.value().texture;
        bindings.masterMask =
            glesPool.value()->textureFor(masterMask.value().lease().descriptor())
                .valueOr(0U);
        bindings.slaveMask =
            glesPool.value()->textureFor(slaveMask.value().lease().descriptor())
                .valueOr(0U);
        bindings.lower = lowerTexture.value();
        bindings.upper = upperTexture.value();
        bindings.framebuffer = framebuffer.value();
        bindings.external = true;
        bindings.masterImage = &masterImage.value();
        bindings.slaveImage = &slaveImage.value();
        const kernels::PanoRectGeometry geometry{kOutWidth, kOutHeight, 0U,
                                                 kOutHeight};
        if (Status ok = kernels::encodePanoRectInto(context, slot, bindings,
                                                    geometry);
            !ok) {
            check(false, "直接路径失败：" + std::move(ok).error().message());
            return 1;
        }

        // 读回顺序与适配层一致：outputs[0] = lower、outputs[1] = upper。
        WritableLease* order[2] = {&lowerLease, &upperLease};
        std::vector<std::vector<std::uint8_t>> direct;
        for (WritableLease* slotLease : order) {
            auto published = std::move(*slotLease).publish(Completion{});
            if (!published) break;
            const ImageSurface surface{request.output,
                                       std::move(published).value()};
            auto landing = hostPool->acquireImage(request.output);
            if (!landing) break;
            auto landed = glesAccess.copyToHost(surface, request.output,
                                                std::move(landing).value());
            if (!landed) break;
            const ImageSurface onHost{request.output,
                                      std::move(landed).value()};
            auto view = hostAccess->mapRead(onHost);
            if (!view) break;
            auto plane = view.value()->plane(0U);
            if (!plane) break;
            std::vector<std::uint8_t> pixels(
                static_cast<std::size_t>(kOutWidth) * kOutHeight * 4U);
            for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                std::memcpy(pixels.data() +
                                static_cast<std::size_t>(y) * kOutWidth * 4U,
                            plane.value().data + y * plane.value().rowStride,
                            static_cast<std::size_t>(kOutWidth) * 4U);
            }
            direct.push_back(std::move(pixels));
        }
        check(direct.size() == 2U, "直接路径的两张都回读成功");
        if (direct.size() == 2U && viaAdapter.size() == 2U) {
            std::size_t differing = 0;
            for (unsigned index = 0; index < 2U; ++index) {
                for (std::size_t at = 0; at < direct[index].size(); ++at) {
                    if (direct[index][at] != viaAdapter[index][at]) ++differing;
                }
            }
            std::printf("  与直接路径不同的字节：%zu / %zu\n", differing,
                        direct[0].size() * 2U);
            check(differing == 0U, "适配层与直接调 kernel 逐位相同");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
