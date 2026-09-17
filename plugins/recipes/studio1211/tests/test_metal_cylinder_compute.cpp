// `studio1211.cylinder_cpst` 的 **Metal 后端**：与 `kernels::cylinder(...)` 逐位对照。
//
// 同时验证普通三纹理 fragment 与 CPST 十纹理 fragment：
//
//   1. Metal 适配把十张图、两块缓冲、一份参数接对了——与便利入口
//      `kernels::cylinder(...)` 逐位相同。那条便利入口自己已经与旧实现对照过
//      （`sdk.migration_metal_cylinder`），所以这一条把适配层接进了那条链。
//   2. 普通 fragment 只接三张纹理，采样与已有 Metal 路径关闭补偿区域时一致。
//
// 两个后端的**输出**不互比：`cylinder.hpp` 的抬头写着三条路径各自只与自己那侧
// 的旧实现对照。

#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platform/upload.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/metal/kernels/cylinder.hpp"
#include "pano/platforms/metal/kernels/pano_rect.hpp"
#include "pano/platforms/metal/device_services.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/metal_compute.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::platforms::metal::MetalContext;
using pano::platforms::metal::MetalResourceAccess;
using pano::platforms::metal::MetalResourceCache;
using pano::platforms::metal::MetalResourcePool;
namespace kernels = pano::platforms::metal::kernels;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kMeshWidth = 24;
constexpr std::uint32_t kMeshHeight = 12;
constexpr std::uint32_t kEyeSide = 64;
constexpr std::uint32_t kSeamWidth = 128;
constexpr std::uint32_t kSeamHeight = 16;
constexpr std::uint32_t kOutWidth = 128;
constexpr std::uint32_t kOutHeight = 64;
constexpr std::int32_t kAlphaHeight = 16;
constexpr std::int32_t kEdgeAlphaHeight = 8;

std::uint16_t toHalf(float value) { return encodeBinary16(value); }

ImageDescriptor rgba16Float(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::float16;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 16;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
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

struct Payload {
    std::vector<float> rows[20];
};

// 逐列不同的补偿数值。常数因子会让"列索引接错了"不可观测。
Payload makePayload() {
    Payload payload;
    const auto fill = [](std::vector<float>* values, std::size_t count,
                         float base, float step) {
        values->resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            (*values)[index] = base + step * static_cast<float>(index);
        }
    };
    fill(&payload.rows[0], kSeamWidth, 0.80F, 0.0010F);   // y00
    fill(&payload.rows[1], kSeamWidth, 0.90F, 0.0005F);   // cr00
    fill(&payload.rows[2], kSeamWidth, 1.10F, -0.0004F);  // cb00
    fill(&payload.rows[3], kSeamWidth, 1.20F, -0.0009F);  // y01
    fill(&payload.rows[4], kSeamWidth, 1.05F, 0.0003F);   // cr01
    fill(&payload.rows[5], kSeamWidth, 0.85F, 0.0006F);   // cb01
    fill(&payload.rows[6], static_cast<std::size_t>(kAlphaHeight), 0.10F,
         0.05F);  // alpha00
    fill(&payload.rows[7], static_cast<std::size_t>(kAlphaHeight), 0.20F,
         0.04F);  // alpha01
    fill(&payload.rows[8], kSeamWidth, 0.40F, 0.0007F);   // mean_gray00
    fill(&payload.rows[9], kSeamWidth, 0.60F, -0.0008F);  // mean_gray01
    fill(&payload.rows[10], kSeamWidth, 0.020F, 0.00004F);
    fill(&payload.rows[11], kSeamWidth, -0.010F, 0.00002F);
    fill(&payload.rows[12], kSeamWidth, 0.030F, -0.00003F);
    fill(&payload.rows[13], kSeamWidth, -0.015F, 0.00005F);
    fill(&payload.rows[14], kSeamWidth, 0.025F, -0.00001F);
    fill(&payload.rows[15], kSeamWidth, -0.020F, 0.00006F);
    fill(&payload.rows[16], static_cast<std::size_t>(kEdgeAlphaHeight), 0.25F,
         0.03F);
    fill(&payload.rows[17], static_cast<std::size_t>(kEdgeAlphaHeight), 0.75F,
         -0.02F);
    return payload;
}


}  // namespace

int main() {
    std::printf("studio1211.cylinder_cpst 的 Metal 后端\n");

    MetalContext context;
    if (Status ready = context.initialize(kernels::cylinderShaderSource());
        !ready) {
        std::printf("\n这台机器上没有可用的 Metal：%s\n",
                    std::move(ready).error().message().c_str());
        return failures == 0 ? 77 : 1;
    }
    if (Status prepared = kernels::prepareCylinder(context); !prepared) {
        check(false, "建 Cylinder 渲染管线：" +
                         std::move(prepared).error().message());
        return 1;
    }
    std::printf("  设备：%s\n", context.deviceName().c_str());

    auto metalPool = MetalResourcePool::create(context);
    check(metalPool.hasValue(), "建 Metal 资源池");
    if (!metalPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    auto metalAccessShared =
        std::make_shared<MetalResourceAccess>(metalPool.value(), hostAccess);
    MetalResourceAccess& metalAccess = *metalAccessShared;

    // **上传走那一份中立的 `DomainUploader`。** 这个用例第一版自己写了一份
    // `uploadImage`：主机侧分配 → 映射 → 逐行写 → publish → 目标侧分配 →
    // `uploadFromHost` → publish，七步。另外两个用例又各写了一份，三份都要自己
    // 记得"Metal 的纹理给不了 hostMappable"这类事——记错一条不会报错，只会让某
    // 一张表是旧内容。
    constexpr BackendDeviceID kHostDevice{1};
    constexpr BackendDeviceID kMetalDevice{2};
    DeviceServicesSet servicesSet;
    check(servicesSet
              .add(kHostDevice,
                   std::make_shared<pano::platforms::host::HostDeviceServices>(
                       hostPool, 0U),
                   hostAccess)
              .operator bool(),
          "登记主机设备服务");
    check(servicesSet
              .add(kMetalDevice,
                   std::make_shared<pano::platforms::metal::MetalDeviceServices>(
                       metalPool.value(), 0U),
                   metalAccessShared)
              .operator bool(),
          "登记 Metal 设备服务");
    auto uploaderResult =
        DomainUploader::create(servicesSet, kHostDevice, kMetalDevice);
    check(uploaderResult.hasValue(),
          "建 uploader" + (uploaderResult
                               ? std::string()
                               : "：" + uploaderResult.error().message()));
    if (!uploaderResult) return 1;
    const DomainUploader& uploader = uploaderResult.value();

    Studio1211MetalCompute metal{context, metalPool.value()};
    Studio1211HostCompute host{hostAccess, domains::host};

    // ---- 两个后端对两个 kernel 名的判断 ----
    ComputeRequest cpst;
    cpst.kernel = kCylinderCpstKernel;
    cpst.imageInputCount = 10;
    cpst.bufferInputCount = 2;
    cpst.outputCount = 1;
    cpst.parameterBytes = sizeof(CylinderCpstKernelParameters);
    cpst.output = rgba16Float(kOutWidth, kOutHeight);
    check(metal.supports(cpst), "Metal 接受 cylinder_cpst");
    check(host.supports(cpst), "host 也接受 cylinder_cpst");

    ComputeRequest plain;
    plain.kernel = kCylinderKernel;
    plain.imageInputCount = 3;
    plain.bufferInputCount = 2;
    plain.outputCount = 1;
    plain.parameterBytes = sizeof(CylinderKernelParameters);
    plain.output = rgba16Float(kOutWidth, kOutHeight);
    check(host.supports(plain), "host 接受 colorAdjust=0 的 cylinder");
    check(metal.supports(plain), "Metal 接受独立的普通 Cylinder fragment");

    // ---- 真的跑一次，与便利入口逐位对照 ----
    std::vector<std::uint16_t> eyes[2];
    for (unsigned eye = 0; eye < 2U; ++eye) {
        eyes[eye].resize(static_cast<std::size_t>(kEyeSide) * kEyeSide * 4U);
        const float level = eye == 0U ? 0.75F : 0.25F;
        for (std::uint32_t y = 0; y < kEyeSide; ++y) {
            for (std::uint32_t x = 0; x < kEyeSide; ++x) {
                const float shade = level *
                    (0.3F + 0.6F * static_cast<float>(x + y) /
                                static_cast<float>(2U * kEyeSide));
                std::uint16_t* pixel =
                    eyes[eye].data() +
                    (static_cast<std::size_t>(y) * kEyeSide + x) * 4U;
                pixel[0] = toHalf(shade);
                pixel[1] = toHalf(shade * 0.8F + 0.1F);
                pixel[2] = toHalf(1.0F - shade);
                pixel[3] = toHalf(1.0F);
            }
        }
    }
    std::vector<std::uint8_t> seamBytes(
        static_cast<std::size_t>(kSeamWidth) * kSeamHeight * 4U);
    for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            std::uint8_t* pixel = seamBytes.data() +
                (static_cast<std::size_t>(y) * kSeamWidth + x) * 4U;
            pixel[0] = static_cast<std::uint8_t>(40U + (x * 3U) % 200U);
            pixel[1] = static_cast<std::uint8_t>(90U + (y * 9U) % 150U);
            pixel[2] = static_cast<std::uint8_t>(200U - (x * 2U) % 180U);
            pixel[3] = 255U;
        }
    }
    const Payload payload = makePayload();

    // 网格：两路各自反向的 U 斜坡，逐点不同。
    std::vector<PanoMeshTexCoord> master;
    std::vector<PanoMeshTexCoord> slave;
    master.reserve(static_cast<std::size_t>(kMeshWidth) * kMeshHeight);
    slave.reserve(master.capacity());
    for (std::uint32_t y = 0; y < kMeshHeight; ++y) {
        for (std::uint32_t x = 0; x < kMeshWidth; ++x) {
            const float ramp =
                static_cast<float>(x) / static_cast<float>(kMeshWidth - 1U);
            const float down =
                static_cast<float>(y) / static_cast<float>(kMeshHeight - 1U);
            master.push_back(PanoMeshTexCoord{0.1F + 0.8F * ramp, down});
            slave.push_back(PanoMeshTexCoord{0.9F - 0.8F * ramp, down});
        }
    }

    // ---- 参考：便利入口 ----
    //
    // 它自己已经与旧实现逐位对照过（`sdk.migration_metal_cylinder`），所以拿它
    // 做参考等于把适配层接进了那条链。
    MetalResourceCache cache(context.runtime(), context.device());
    auto grid = buildPanoRectCpuGrid(kMeshWidth, kMeshHeight);
    check(grid.hasValue(), "建网格拓扑");
    if (!grid) return 1;
    WarpMeshView meshView;
    meshView.width = kMeshWidth;
    meshView.height = kMeshHeight;
    meshView.positions = std::span<const float>{
        reinterpret_cast<const float*>(grid.value().vertices.data()),
        grid.value().vertices.size() * sizeof(PanoMeshVertex) / sizeof(float)};
    meshView.indices = grid.value().indices;
    meshView.masterUv = std::span<const float>{
        reinterpret_cast<const float*>(master.data()), master.size() * 2U};
    meshView.slaveUv = std::span<const float>{
        reinterpret_cast<const float*>(slave.data()), slave.size() * 2U};
    meshView.masterRowBegin = kMeshHeight * 35U / 100U;
    meshView.masterRowEnd = kMeshHeight;
    meshView.slaveRowBegin = 0;
    meshView.slaveRowEnd = kMeshHeight * 65U / 100U;

    ColumnCompensationView compensation;
    compensation.factorWidth = kSeamWidth;
    compensation.extAlphaHeight = kAlphaHeight;
    compensation.edgeExtAlphaHeight = kEdgeAlphaHeight;
    compensation.master = {payload.rows[0], payload.rows[1], payload.rows[2]};
    compensation.slave = {payload.rows[3], payload.rows[4], payload.rows[5]};
    compensation.alphas = {payload.rows[6], payload.rows[7]};
    compensation.meanGray = {payload.rows[8], payload.rows[9]};
    compensation.edgeMaster = {payload.rows[10], payload.rows[11],
                               payload.rows[12]};
    compensation.edgeSlave = {payload.rows[13], payload.rows[14],
                              payload.rows[15]};
    compensation.edgeAlphas = {payload.rows[16], payload.rows[17]};
    check(compensation.validate().operator bool(), "补偿视图通过校验");

    kernels::CylinderOptions options;
    options.stitchWidth = 0.2F;
    options.textureScale = 1.0F;
    options.sourceHeight = static_cast<float>(kEyeSide);
    const Rgba16FloatSpan masterSpan{eyes[1].data(), kEyeSide, kEyeSide,
                                     kEyeSide * 4U * sizeof(std::uint16_t)};
    const Rgba16FloatSpan slaveSpan{eyes[0].data(), kEyeSide, kEyeSide,
                                    kEyeSide * 4U * sizeof(std::uint16_t)};
    auto reference =
        kernels::cylinder(context, cache, meshView, compensation, options,
                          kOutWidth, kOutHeight, masterSpan, slaveSpan,
                          seamBytes, kSeamWidth, kSeamHeight,
                          static_cast<std::size_t>(kSeamWidth) * 4U);
    if (!reference) {
        check(false, "便利入口失败：" + reference.error().message());
        return 1;
    }
    bool referenceVaries = false;
    for (std::uint16_t value : reference.value().half_bits) {
        if (value != reference.value().half_bits[0]) referenceVaries = true;
    }
    // **非空性守卫**：一张常数图也"逐位相同"。
    check(referenceVaries, "参考输出不是一片常数");

    // ---- 适配层 ----
    std::vector<ImageSurface> images;
    const auto asBytesOf = [](const void* data, std::size_t size) {
        return std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(data), size};
    };
    auto slaveSurface = uploader.image(
        rgba16Float(kEyeSide, kEyeSide),
        asBytesOf(eyes[0].data(), eyes[0].size() * sizeof(std::uint16_t)));
    auto masterSurface = uploader.image(
        rgba16Float(kEyeSide, kEyeSide),
        asBytesOf(eyes[1].data(), eyes[1].size() * sizeof(std::uint16_t)));
    auto seamSurface =
        uploader.image(bgra8(kSeamWidth, kSeamHeight),
                       asBytesOf(seamBytes.data(), seamBytes.size()));
    if (!slaveSurface || !masterSurface || !seamSurface) {
        check(false, "上传两眼或 seam 失败");
        return 1;
    }
    images.push_back(slaveSurface.value());
    images.push_back(masterSurface.value());
    images.push_back(seamSurface.value());
    // 七张表的**顺序与打包由配方那一份负责**（`compensation_tables.hpp`），
    // 这里不再手抄一遍。手抄过一遍的代价已经付过：GLES 适配那侧错了一格，板子
    // 上 32768 个半字里 7166 个不同。
    auto packedTables = packCompensationTables(compensation);
    if (!packedTables) {
        check(false, "打包七张补偿表失败：" + packedTables.error().message());
        return 1;
    }
    for (unsigned slot = 0; slot < kCompensationTableCount; ++slot) {
        const std::vector<float>& values = packedTables.value().values[slot];
        auto table =
            uploader.image(packedTables.value().descriptors[slot],
                           asBytesOf(values.data(),
                                     values.size() * sizeof(float)));
        if (!table) {
            check(false, "上传补偿表失败：" + table.error().message());
            return 1;
        }
        images.push_back(table.value());
    }

    BufferDescriptor meshDescriptor;
    meshDescriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
    meshDescriptor.byteSize =
        static_cast<std::uint64_t>(meshDescriptor.elementStride) * master.size();
    auto masterMesh = uploader.buffer(
        meshDescriptor,
        asBytesOf(master.data(), master.size() * sizeof(PanoMeshTexCoord)));
    auto slaveMesh = uploader.buffer(
        meshDescriptor,
        asBytesOf(slave.data(), slave.size() * sizeof(PanoMeshTexCoord)));
    if (!masterMesh || !slaveMesh) {
        check(false, "上传网格失败");
        return 1;
    }

    CylinderCpstKernelParameters params;
    params.outputWidth = kOutWidth;
    params.outputHeight = kOutHeight;
    params.meshWidth = kMeshWidth;
    params.meshHeight = kMeshHeight;
    params.masterRowBegin = kMeshHeight * 35U / 100U;
    params.masterRowEnd = kMeshHeight;
    params.slaveRowBegin = 0;
    params.slaveRowEnd = kMeshHeight * 65U / 100U;
    params.stitchWidth = 0.2F;
    params.meshContainsIntraFrameStabilization = 1;
    params.cpstSourceHeight = static_cast<std::int32_t>(kEyeSide);
    params.extAlphaHeight = kAlphaHeight;
    params.edgeExtAlphaHeight = kEdgeAlphaHeight;
    params.textureScale = 1.0F;
    std::vector<std::byte> bytes(sizeof(params));
    std::memcpy(bytes.data(), &params, sizeof(params));

    const std::vector<BufferSurface> buffers = {masterMesh.value(),
                                                slaveMesh.value()};
    auto target = metalPool.value()->acquireImage(cpst.output);
    check(target.hasValue(), "申请 Metal 输出纹理");
    if (!target) return 1;
    WritableLease targets[1];
    targets[0] = std::move(target).value();
    auto produced =
        metal.submit(cpst, images, buffers, bytes, std::span{targets, 1});
    if (!produced) {
        check(false, "Metal 适配失败：" + produced.error().message());
        return 1;
    }

    // 读回。Metal 的纹理不可映射，所以要显式 copyToHost。
    const ImageSurface rendered{cpst.output, produced.value().front()};
    auto landing = hostPool->acquireImage(cpst.output);
    check(landing.hasValue(), "申请落地面");
    if (!landing) return 1;
    auto copied = metalAccess.copyToHost(rendered, cpst.output,
                                         std::move(landing).value());
    if (!copied) {
        check(false, "读回失败：" + copied.error().message());
        return 1;
    }
    const ImageSurface landed{cpst.output, std::move(copied).value()};
    auto view = hostAccess->mapRead(landed);
    check(view.hasValue(), "落地面可读");
    if (!view) return 1;
    auto plane = view.value()->plane(0U);
    if (!plane) return 1;

    std::size_t differing = 0;
    for (std::uint32_t y = 0; y < kOutHeight; ++y) {
        const auto* want = reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(
                reference.value().half_bits.data()) +
            static_cast<std::size_t>(y) * reference.value().rowStride);
        const auto* have = reinterpret_cast<const std::uint16_t*>(
            plane.value().data + static_cast<std::size_t>(y) *
                plane.value().rowStride);
        for (std::uint32_t index = 0; index < kOutWidth * 4U; ++index) {
            if (want[index] != have[index]) ++differing;
        }
    }
    std::printf("  与便利入口不同的半字：%zu / %u\n", differing,
                kOutWidth * kOutHeight * 4U);
    check(differing == 0U, "Metal 适配与便利入口逐位相同");

    // model UV 只按网格尺寸重传。同一尺寸再跑一次不该再传。
    const std::size_t uploadsBefore = metal.modelUvUploadCount();
    auto again = metalPool.value()->acquireImage(cpst.output);
    if (again) {
        WritableLease more[1];
        more[0] = std::move(again).value();
        (void)metal.submit(cpst, images, buffers, bytes, std::span{more, 1});
        check(metal.modelUvUploadCount() == uploadsBefore,
              "尺寸没变时 model UV 不重传");
    }

    // Ordinary sampling must match the established Metal sampling path when
    // the CPST shader's correction regions are disabled. Only the oracle gets
    // tables; the ordinary provider is submitted exactly three textures.
    compensation.extAlphaHeight = 0;
    compensation.edgeExtAlphaHeight = 0;
    auto plainReference = kernels::cylinder(
        context, cache, meshView, compensation, options, kOutWidth, kOutHeight,
        masterSpan, slaveSpan, seamBytes, kSeamWidth, kSeamHeight, kSeamWidth * 4U);
    if (!plainReference) return 1;
    CylinderKernelParameters ordinary;
    ordinary.outputWidth = kOutWidth;
    ordinary.outputHeight = kOutHeight;
    ordinary.meshWidth = kMeshWidth;
    ordinary.meshHeight = kMeshHeight;
    ordinary.stitchWidth = options.stitchWidth;
    auto ordinaryTarget = metalPool.value()->acquireImage(plain.output);
    if (!ordinaryTarget) return 1;
    WritableLease ordinaryTargets[] = {std::move(ordinaryTarget).value()};
    auto ordinaryResult = metal.submit(
        plain, std::span<const ImageSurface>(images.data(), 3), buffers,
        asBytesOf(&ordinary, sizeof(ordinary)), ordinaryTargets);
    if (!ordinaryResult) {
        check(false, ordinaryResult.error().message());
        return 1;
    }
    auto plainLanding = hostPool->acquireImage(plain.output);
    if (!plainLanding) return 1;
    auto plainCopy = metalAccess.copyToHost(
        ImageSurface{plain.output, ordinaryResult.value().front()}, plain.output,
        std::move(plainLanding).value());
    if (!plainCopy) return 1;
    auto plainView = hostAccess->mapRead(ImageSurface{plain.output, plainCopy.value()});
    if (!plainView) return 1;
    auto plainPlane = plainView.value()->plane(0U);
    if (!plainPlane) return 1;
    for (std::size_t y = 0; y < kOutHeight; ++y) {
        check(std::memcmp(plainPlane.value().data + y * plainPlane.value().rowStride,
                          reinterpret_cast<const std::uint8_t*>(plainReference.value().half_bits.data()) +
                              y * plainReference.value().rowStride,
                          kOutWidth * 8U) == 0,
              "普通 Cylinder 与已有 Metal 采样路径逐位相同");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
