// `studio1211.cylinder_cpst` 的 **Metal 后端**：与 `kernels::cylinder(...)` 逐位对照。
//
// cylinder 这个 kernel 此前只有 host 一个后端。给它第二个后端只能是这个 CPST
// 变体——Metal 那条着色器**总是**应用逐列颜色补偿，colorAdjust=0 那条分支在
// Metal 上没有对应实现。所以这里同时钉住两件事：
//
//   1. Metal 适配把十张图、两块缓冲、一份参数接对了——与便利入口
//      `kernels::cylinder(...)` 逐位相同。那条便利入口自己已经与旧实现对照过
//      （`sdk.migration_metal_cylinder`），所以这一条把适配层接进了那条链。
//   2. **两个后端对 `studio1211.cylinder` 的判断故意不同。** host 接，Metal 拒。
//      那不是不一致，是那条着色器的事实——而"故意的不同"必须被断言，否则有人
//      把它"修成一致"时没有任何东西会红。
//
// 两个后端的**输出**不互比：`cylinder.hpp` 的抬头写着三条路径各自只与自己那侧
// 的旧实现对照。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/metal/kernels/cylinder.hpp"
#include "pano/platforms/metal/kernels/pano_rect.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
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

ImageDescriptor tableDescriptor(std::uint32_t width, bool wide) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = 1;
    descriptor.sample = SampleType::float32;
    descriptor.channels = wide ? ChannelOrder::rgba : ChannelOrder::rg;
    descriptor.bitsPerSample = 32;
    descriptor.validRegion = Rect{0, 0, width, 1};
    return descriptor;
}

// 把一块主机字节搬进 Metal 域。
//
// Metal 的纹理**不可主机映射**（资源域表里那一行就是这么写的），所以写入必须
// 经过显式的 `uploadFromHost`——不是"顺手 map 一下"。
Result<ImageSurface> uploadImage(HostResourcePool& hostPool,
                                 HostResourceAccess& hostAccess,
                                 MetalResourcePool& metalPool,
                                 MetalResourceAccess& metalAccess,
                                 const ImageDescriptor& descriptor,
                                 const void* bytes, std::size_t rowBytes,
                                 std::size_t sourceStride) {
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::memcpy(plane.value().data + y * plane.value().rowStride,
                        static_cast<const std::uint8_t*>(bytes) +
                            static_cast<std::size_t>(y) * sourceStride,
                        rowBytes);
        }
    }
    auto hostPublished = std::move(hostLease).value().publish(Completion{});
    if (!hostPublished) return std::move(hostPublished).error();
    const ImageSurface hostSurface{descriptor,
                                   std::move(hostPublished).value()};

    auto deviceLease = metalPool.acquireImage(descriptor);
    if (!deviceLease) return std::move(deviceLease).error();
    if (Status ok = metalAccess.uploadFromHost(hostSurface, deviceLease.value(),
                                               descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto devicePublished = std::move(deviceLease).value().publish(Completion{});
    if (!devicePublished) return std::move(devicePublished).error();
    return ImageSurface{descriptor, std::move(devicePublished).value()};
}

// 网格直接写进 Metal 的缓冲。
//
// **纹理与缓冲的可映射性是两件事**（资源域表里那两行分开列着）：Metal 的纹理
// 不可主机映射，而缓冲可以。所以网格不需要走 `uploadFromHost`，而两眼与补偿表
// 必须走。把这两件事合成一个"能不能映射"的布尔，就会在其中一侧上错。
Result<BufferSurface> uploadMesh(MetalResourcePool& metalPool,
                                 MetalResourceAccess& metalAccess,
                                 const std::vector<PanoMeshTexCoord>& points) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
    descriptor.byteSize =
        static_cast<std::uint64_t>(descriptor.elementStride) * points.size();
    auto lease = metalPool.acquireBuffer(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = metalAccess.mapOutputBuffer(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        std::memcpy(view.value()->data(), points.data(),
                    points.size() * sizeof(PanoMeshTexCoord));
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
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

// 七张表的打包。**与两个适配里的顺序是同一份。**
struct TableSpec {
    bool wide;
    std::uint32_t width;
    int rows[3];
};

const TableSpec kTables[7] = {
    {true, kSeamWidth, {0, 1, 2}},
    {true, kSeamWidth, {3, 4, 5}},
    {false, static_cast<std::uint32_t>(kAlphaHeight), {6, 7, -1}},
    {false, kSeamWidth, {8, 9, -1}},
    {true, kSeamWidth, {10, 11, 12}},
    {true, kSeamWidth, {13, 14, 15}},
    {false, static_cast<std::uint32_t>(kEdgeAlphaHeight), {16, 17, -1}},
};

std::vector<float> packTable(const Payload& payload, const TableSpec& spec) {
    const unsigned channels = spec.wide ? 4U : 2U;
    std::vector<float> packed(static_cast<std::size_t>(spec.width) * channels,
                              0.0F);
    for (unsigned channel = 0; channel < 3U; ++channel) {
        if (spec.rows[channel] < 0) break;
        const std::vector<float>& row = payload.rows[spec.rows[channel]];
        for (std::uint32_t x = 0; x < spec.width && x < row.size(); ++x) {
            packed[static_cast<std::size_t>(x) * channels + channel] = row[x];
        }
    }
    return packed;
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
    MetalResourceAccess metalAccess{metalPool.value(), hostAccess};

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
    // **故意的不同。** 不断言它的话，有人把 Metal"修成一致"（凑一组中性因子）
    // 时没有任何东西会红，而那是在发明一个产品没有的行为。
    check(host.supports(plain), "host 接受 colorAdjust=0 的 cylinder");
    check(!metal.supports(plain),
          "Metal 拒绝它：那条着色器总是应用 CPST，没有不应用的分支");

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
    auto slaveSurface = uploadImage(
        *hostPool, *hostAccess, *metalPool.value(), metalAccess,
        rgba16Float(kEyeSide, kEyeSide), eyes[0].data(),
        static_cast<std::size_t>(kEyeSide) * 4U * sizeof(std::uint16_t),
        static_cast<std::size_t>(kEyeSide) * 4U * sizeof(std::uint16_t));
    auto masterSurface = uploadImage(
        *hostPool, *hostAccess, *metalPool.value(), metalAccess,
        rgba16Float(kEyeSide, kEyeSide), eyes[1].data(),
        static_cast<std::size_t>(kEyeSide) * 4U * sizeof(std::uint16_t),
        static_cast<std::size_t>(kEyeSide) * 4U * sizeof(std::uint16_t));
    auto seamSurface = uploadImage(
        *hostPool, *hostAccess, *metalPool.value(), metalAccess,
        bgra8(kSeamWidth, kSeamHeight), seamBytes.data(),
        static_cast<std::size_t>(kSeamWidth) * 4U,
        static_cast<std::size_t>(kSeamWidth) * 4U);
    if (!slaveSurface || !masterSurface || !seamSurface) {
        check(false, "上传两眼或 seam 失败");
        return 1;
    }
    images.push_back(slaveSurface.value());
    images.push_back(masterSurface.value());
    images.push_back(seamSurface.value());
    for (const TableSpec& spec : kTables) {
        const std::vector<float> packed = packTable(payload, spec);
        auto table = uploadImage(
            *hostPool, *hostAccess, *metalPool.value(), metalAccess,
            tableDescriptor(spec.width, spec.wide), packed.data(),
            packed.size() * sizeof(float), packed.size() * sizeof(float));
        if (!table) {
            check(false, "上传补偿表失败：" + table.error().message());
            return 1;
        }
        images.push_back(table.value());
    }

    auto masterMesh = uploadMesh(*metalPool.value(), metalAccess, master);
    auto slaveMesh = uploadMesh(*metalPool.value(), metalAccess, slave);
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

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
