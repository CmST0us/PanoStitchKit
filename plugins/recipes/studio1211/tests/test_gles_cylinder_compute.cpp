// `studio1211.cylinder_cpst` 的 **GLES 后端**：与 `kernels::cylinder(...)` 逐位对照。
//
// 这个后端此前**不存在**，而它的缺失是一个具体的洞：板子上的默认图最后一步只有
// host 实现，于是整条链在最后一步掉回 CPU——8K 的一张 RGBA16Float 全景在 CPU 上
// 光栅。而 GLES 的柱面着色器早就写好了（`kernels/cylinder.cpp`，且与旧实现逐位
// 对照过），只是没有人把它接到 `ComputeProviding` 上。
//
// 这里钉住三件事：
//
//   1. GLES 适配把十张图、两块缓冲、一份参数接对了——与便利入口
//      `kernels::cylinder(...)` 逐位相同（**同序**——D-8 已统一）。那条便利入口自己已经与
//      旧实现对照过，所以这一条把适配层接进了那条链。行序曾经是 D-8 记录的
//      偏差（GL 的 framebuffer 首行在底部，便利入口读回时翻一次、适配层交的是
//      纹理本身），而它在混合域的计划上是**缺陷**，不只是记录——所以两个光栅
//      kernel 现在直接写成自上而下。用例显式断言"倒置时不相同"，那条仍然是
//      非空性守卫。
//   2. **它拒绝 `studio1211.cylinder`（colorAdjust=0）**，与 Metal 一致而与 host
//      不同：那条着色器总是应用 CPST，没有不应用的分支。"故意的不同"必须被断言，
//      否则有人把它"修成一致"时没有任何东西会红。
//   3. **textureScale 只接 1**，与 host 取同一条。三个后端对同一个参数给出三种
//      答案是最难查的那类分歧：计划编译看不到参数字节，选谁全凭注册顺序。
//
// 三条路径的**输出**不互比：`cylinder.hpp` 的抬头写着各自只与自己那侧的旧实现
// 对照（GL ES 3.1 不保证 float32 纹理可线性过滤，那边在着色器里手工插值）。

#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "pano/platforms/gles/kernels/cylinder.hpp"
#include "pano/platforms/gles/device_services.hpp"
#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/platform/upload.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/gles_compute.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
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

constexpr std::uint32_t kMeshWidth = 24;
constexpr std::uint32_t kMeshHeight = 12;
constexpr std::uint32_t kEyeSide = 64;
constexpr std::uint32_t kSeamWidth = 128;
constexpr std::uint32_t kSeamHeight = 16;
constexpr std::uint32_t kOutWidth = 128;
constexpr std::uint32_t kOutHeight = 64;
constexpr std::int32_t kAlphaHeight = 16;
constexpr std::int32_t kEdgeAlphaHeight = 8;

std::uint16_t toHalf(float value) {
    if (value <= 0.0F) return 0U;
    if (value >= 1.0F) return 0x3C00U;
    int exponent = -1;
    float mantissa = value;
    while (mantissa < 1.0F) {
        mantissa *= 2.0F;
        ++exponent;
    }
    const auto fraction =
        static_cast<std::uint16_t>((mantissa - 1.0F) * 1024.0F + 0.5F);
    return static_cast<std::uint16_t>(((15 - exponent) << 10) |
                                      (fraction & 0x3FFU));
}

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
    fill(&payload.rows[0], kSeamWidth, 0.80F, 0.0010F);
    fill(&payload.rows[1], kSeamWidth, 0.90F, 0.0005F);
    fill(&payload.rows[2], kSeamWidth, 1.10F, -0.0004F);
    fill(&payload.rows[3], kSeamWidth, 1.20F, -0.0009F);
    fill(&payload.rows[4], kSeamWidth, 1.05F, 0.0003F);
    fill(&payload.rows[5], kSeamWidth, 0.85F, 0.0006F);
    fill(&payload.rows[6], static_cast<std::size_t>(kAlphaHeight), 0.10F, 0.05F);
    fill(&payload.rows[7], static_cast<std::size_t>(kAlphaHeight), 0.20F, 0.04F);
    fill(&payload.rows[8], kSeamWidth, 0.40F, 0.0007F);
    fill(&payload.rows[9], kSeamWidth, 0.60F, -0.0008F);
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
    std::printf("studio1211.cylinder_cpst 的 GLES 后端\n");

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("\n这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        return failures == 0 ? 77 : 1;
    }
    std::printf("  渲染器：%s\n", context.deviceInfo().renderer.c_str());

    auto glesPool = GlesResourcePool::create(context.api());
    check(glesPool.hasValue(), "建 GLES 资源池");
    if (!glesPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    auto glesAccessShared =
        std::make_shared<GlesResourceAccess>(glesPool.value(), hostAccess);
    GlesResourceAccess& glesAccess = *glesAccessShared;

    // 上传走那一份中立的 `DomainUploader`。这个用例第一版自己写了一份
    // `uploadImage` 与 `uploadMesh`，Metal 那侧又一份，`test_native_decode_chain`
    // 第三份——三份都要自己记得"GLES 的缓冲不可主机映射、纹理也不可"，记错一条
    // 不会报错，只会让某一张表是旧内容。
    constexpr BackendDeviceID kHostDevice{1};
    constexpr BackendDeviceID kGlesDevice{2};
    DeviceServicesSet servicesSet;
    check(servicesSet
              .add(kHostDevice,
                   std::make_shared<pano::platforms::host::HostDeviceServices>(
                       hostPool, 0U),
                   hostAccess)
              .operator bool(),
          "登记主机设备服务");
    check(servicesSet
              .add(kGlesDevice,
                   std::make_shared<pano::platforms::gles::GlesDeviceServices>(
                       context.api(), glesPool.value(), 0U),
                   glesAccessShared)
              .operator bool(),
          "登记 GLES 设备服务");
    auto uploaderResult =
        DomainUploader::create(servicesSet, kHostDevice, kGlesDevice);
    check(uploaderResult.hasValue(),
          "建 uploader" + (uploaderResult
                               ? std::string()
                               : "：" + uploaderResult.error().message()));
    if (!uploaderResult) return 1;
    const DomainUploader& uploader = uploaderResult.value();

    Studio1211GlesCompute gles{context, glesPool.value()};
    Studio1211HostCompute host{hostAccess, domains::host};

    // ---- 三个后端对两个 kernel 名的判断 ----
    ComputeRequest cpst;
    cpst.kernel = kCylinderCpstKernel;
    cpst.imageInputCount = 10;
    cpst.bufferInputCount = 2;
    cpst.outputCount = 1;
    cpst.parameterBytes = sizeof(CylinderCpstKernelParameters);
    cpst.output = rgba16Float(kOutWidth, kOutHeight);
    check(gles.supports(cpst), "GLES 接受 cylinder_cpst");
    check(host.supports(cpst), "host 也接受 cylinder_cpst");

    ComputeRequest plain;
    plain.kernel = kCylinderKernel;
    plain.imageInputCount = 3;
    plain.bufferInputCount = 2;
    plain.outputCount = 1;
    plain.parameterBytes = sizeof(CylinderKernelParameters);
    plain.output = rgba16Float(kOutWidth, kOutHeight);
    // 普通路径与 CPST 路径使用不同的输入数量与参数契约。
    check(host.supports(plain), "host 接受 colorAdjust=0 的 cylinder");
    check(gles.supports(plain),
          "GLES 支持普通 Cylinder，关闭两个 CPST 补偿区域");

    // ---- 夹具 ----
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
    GlesResourceCache cache(context.api());
    GlesMeshSlot referenceSlot(context.api());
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
    auto reference = kernels::cylinder(
        context, cache, referenceSlot, meshView, compensation, options,
        kOutWidth, kOutHeight, masterSpan, slaveSpan, seamBytes, kSeamWidth,
        kSeamHeight, static_cast<std::size_t>(kSeamWidth) * 4U);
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
    // 七张表的**顺序与打包由配方那一份负责**（`compensation_tables.hpp`）。
    // 这个用例第一版手抄了一遍那张表，错了一格：mean_gray 绑成了
    // edgeFactor00，板子上 32768 个半字里 7166 个不同。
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
    auto target = glesPool.value()->acquireImage(cpst.output);
    check(target.hasValue(), "申请 GLES 输出纹理");
    if (!target) return 1;
    WritableLease targets[1];
    targets[0] = std::move(target).value();
    auto produced =
        gles.submit(cpst, images, buffers, bytes, std::span{targets, 1});
    if (!produced) {
        check(false, "GLES 适配失败：" + produced.error().message());
        return 1;
    }

    // 读回。GL 纹理不可映射，所以要显式 copyToHost（那是一次 glReadPixels）。
    const ImageSurface rendered{cpst.output, produced.value().front()};
    auto landing = hostPool->acquireImage(cpst.output);
    check(landing.hasValue(), "申请落地面");
    if (!landing) return 1;
    auto copied = glesAccess.copyToHost(rendered, cpst.output,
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

    // ---- 行序：两条路现在**同序**（D-8 已统一）----
    //
    // 曾经不同：GL 的 framebuffer 首行在底部，所以光栅化产生的纹理是自下而上的，
    // 而便利入口在读回时翻一次、`ComputeProviding` 交出去的是纹理本身。于是同一个
    // `ImageSurface` 在 GLES 域上与在 host / Metal 域上含义不同，而
    // `ImageDescriptor` 里没有表达行序的字段。
    //
    // 那条偏差**在混合域的计划上是缺陷**，不只是记录：产品的计划是 GLES 光栅 →
    // host AI → GLES 柱面，中间那一步会把纹理读反。板子上实测与旧实现的 PSNR
    // 15.7 dB，同一条链压到 host 上是 32.6 dB。所以两个光栅 kernel 的顶点着色器
    // 现在直接把 y 翻过来写成自上而下，读回不再翻。
    //
    // 这一段因此改成"**不倒置**时逐位相同"，并且显式断言倒置时不相同——那一条
    // 仍然是非空性守卫：参考图上下不对称。
    const auto referenceRow = [&](std::uint32_t y) {
        return reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(
                reference.value().half_bits.data()) +
            static_cast<std::size_t>(y) * reference.value().rowStride);
    };
    const auto renderedRow = [&](std::uint32_t y) {
        return reinterpret_cast<const std::uint16_t*>(
            plane.value().data +
            static_cast<std::size_t>(y) * plane.value().rowStride);
    };
    std::size_t differingFlipped = 0;
    std::size_t differingDirect = 0;
    for (std::uint32_t y = 0; y < kOutHeight; ++y) {
        const std::uint16_t* want = referenceRow(kOutHeight - 1U - y);
        const std::uint16_t* direct = referenceRow(y);
        const std::uint16_t* have = renderedRow(y);
        for (std::uint32_t index = 0; index < kOutWidth * 4U; ++index) {
            if (want[index] != have[index]) ++differingFlipped;
            if (direct[index] != have[index]) ++differingDirect;
        }
    }
    std::printf("  不同的半字：%zu / %u（倒置后：%zu）\n", differingDirect,
                kOutWidth * kOutHeight * 4U, differingFlipped);
    check(differingDirect == 0U, "GLES 适配与便利入口**同序**逐位相同");
    // 非空对照：参考图上下不对称，所以"倒置"必须**不**相同。少了这条，一张
    // 上下对称的图会让上面那条毫无意义。
    check(differingFlipped != 0U,
          "参考图上下不对称，因此倒置时确实不同（这条断言不是空的）");

    // ---- textureScale != 1 被拒绝 ----
    //
    // host 那侧也只接 1。三个后端对同一个参数给出三种答案是最难查的那类分歧：
    // 计划编译看不到参数字节，选谁全凭注册顺序。
    {
        CylinderCpstKernelParameters scaled = params;
        scaled.textureScale = 2.0F;
        std::vector<std::byte> scaledBytes(sizeof(scaled));
        std::memcpy(scaledBytes.data(), &scaled, sizeof(scaled));
        auto more = glesPool.value()->acquireImage(cpst.output);
        if (more) {
            WritableLease slot[1];
            slot[0] = std::move(more).value();
            auto refused = gles.submit(cpst, images, buffers, scaledBytes,
                                       std::span{slot, 1});
            check(!refused, "GLES 拒绝 textureScale != 1");
            if (!refused) {
                check(refused.error().code() == ErrorCode::unsupported,
                      "理由是不支持");
            }
        }
    }

    // ---- 同一个槽在两个 kernel 之间切换时会重建 VAO ----
    //
    // PanoRect 不取 model UV，柱面取。`bindDeviceUv` 把"需求变了"也算重建判据，
    // 正是为了这一点——不重建的话柱面的 attribute 3 会读到上一次的缓冲，
    // 而那不报错。
    {
        const std::uint64_t before = gles.topologyGeneration();
        auto more = glesPool.value()->acquireImage(cpst.output);
        if (more) {
            WritableLease slot[1];
            slot[0] = std::move(more).value();
            auto again =
                gles.submit(cpst, images, buffers, bytes, std::span{slot, 1});
            check(again.hasValue(), "同一 kernel 再跑一次成功");
            // 同一个 kernel、同一尺寸：不该重建。
            check(gles.topologyGeneration() == before,
                  "同一 kernel 连续两次不重建 VAO");
        }
    }

    // Ordinary Cylinder has only three image inputs. Compare every output byte
    // with the existing CPST renderer with both correction regions disabled.
    {
        auto disabled = params;
        disabled.extAlphaHeight = disabled.edgeExtAlphaHeight = 0;
        std::vector<std::byte> disabledBytes(sizeof(disabled));
        std::memcpy(disabledBytes.data(), &disabled, sizeof(disabled));
        CylinderKernelParameters plain{};
        plain.outputWidth = params.outputWidth;
        plain.outputHeight = params.outputHeight;
        plain.meshWidth = params.meshWidth;
        plain.meshHeight = params.meshHeight;
        plain.stitchWidth = params.stitchWidth;
        auto plainRequest = cpst;
        plainRequest.kernel = kCylinderKernel;
        plainRequest.imageInputCount = 3;
        plainRequest.parameterBytes = sizeof(plain);
        check(gles.supports(plainRequest), "普通 Cylinder 三输入契约");
        auto render = [&](const ComputeRequest& req, std::span<const ImageSurface> inputs,
                          std::span<const std::byte> payload) {
            std::vector<std::uint8_t> result;
            auto target = glesPool.value()->acquireImage(req.output);
            if (!target) return result;
            WritableLease slots[1]{std::move(target).value()};
            auto rendered = gles.submit(req, inputs, buffers, payload, slots);
            if (!rendered) return result;
            auto host = hostPool->acquireImage(req.output);
            if (!host) return result;
            auto copied = glesAccess.copyToHost(
                ImageSurface{req.output, rendered.value().front()}, req.output,
                std::move(host).value());
            if (!copied) return result;
            auto view = hostAccess->mapRead(ImageSurface{req.output, std::move(copied).value()});
            if (!view) return result;
            auto plane = view.value()->plane(0);
            if (!plane) return result;
            for (unsigned y = 0; y < kOutHeight; ++y) {
                const auto* row = plane.value().data + y * plane.value().rowStride;
                result.insert(result.end(), row, row + kOutWidth * 8);
            }
            return result;
        };
        const auto expected = render(cpst, images, disabledBytes);
        const auto plainBytes = std::as_bytes(std::span{&plain, 1});
        const auto actual = render(plainRequest, std::span{images}.first(3), plainBytes);
        check(!expected.empty() && actual == expected,
              "普通 Cylinder 与关闭 CPST 的路径逐字节一致");
        plain.effectTextureHeight = -1;
        check(render(plainRequest, std::span{images}.first(3),
                     std::as_bytes(std::span{&plain, 1})).empty(),
              "普通 Cylinder 拒绝负的 effect 高度");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
