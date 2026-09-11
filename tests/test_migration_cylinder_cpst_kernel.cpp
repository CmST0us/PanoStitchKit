// `studio1211.cylinder_cpst` 的两个后端，各自与自己那侧的入口对照。
//
// cylinder 这个 kernel 原先只有 host 一个后端，而 Metal 那条着色器**总是**应用
// 逐列颜色补偿（colorAdjust=0 那条分支在 Metal 上没有对应实现）。所以给 cylinder
// 第二个后端的唯一方式就是这个 CPST 变体——它不是"新功能"，它是那条着色器本来
// 就在做的事。
//
// ## 两个后端之间**不**互相比较
//
// `cylinder.hpp` 的抬头写着：Metal 用线性采样器直接采 float32 纹理，GL ES 3.1
// 不保证 float32 可线性过滤，而 host 是另一套；**三条路径各自只与自己那侧的旧
// 实现对照**。在这里让它们互比会得到一条必然失败、然后被放宽成"接近"的断言，
// 而放宽了的断言拦不住任何东西。
//
// 所以是两条独立的逐位对照，**分在两个用例里**：
//
//   这里                              host 适配 → `renderEisCpuCylinderRgba16Float(..., cpst, options)`
//   recipe.studio1211.metal_compute   Metal 适配 → `platforms::metal::kernels::cylinder(...)`
//
// 分开不是为了整洁：这个文件在任何平台都跑，而 Metal 那条只在 Apple 上有意义。
// 合在一起的话非 Apple 上那一半会退化成一个 `return 77`，而那会把 host 这一半
// 也一起跳过。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::platforms::host::ImageBuffer;
using pano::platforms::host::Rgba16FloatBuffer;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// 网格与输出都取小尺寸：这条对照验的是"适配层有没有把同一组资源接对"，
// 不是性能。
constexpr std::uint32_t kMeshWidth = 8;
constexpr std::uint32_t kMeshHeight = 8;
constexpr std::uint32_t kEyeSize = 16;
constexpr std::uint32_t kSeamWidth = 8;
constexpr std::uint32_t kSeamHeight = 4;
constexpr std::uint32_t kOutWidth = 8;
constexpr std::uint32_t kOutHeight = 8;
constexpr std::int32_t kCpstSourceHeight = 16;

std::uint16_t toHalf(float value) {
    return encodeBinary16(value);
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

ImageDescriptor factorTable(std::uint32_t width, bool wide) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = 1;
    descriptor.sample = SampleType::float32;
    descriptor.channels = wide ? ChannelOrder::rgba : ChannelOrder::rg;
    descriptor.bitsPerSample = 32;
    descriptor.validRegion = Rect{0, 0, width, 1};
    return descriptor;
}

// 一只眼：逐像素不同，否则"接对了没有"不可观测。
Rgba16FloatBuffer makeEye(float level) {
    Rgba16FloatBuffer image =
        Rgba16FloatBuffer::allocate(kEyeSize, kEyeSize).value();
    for (std::uint32_t y = 0; y < kEyeSize; ++y) {
        auto* row = image.half_bits.data() +
            static_cast<std::size_t>(y) * image.rowStride / sizeof(std::uint16_t);
        for (std::uint32_t x = 0; x < kEyeSize; ++x) {
            const float shade = level *
                (0.3F + 0.6F * static_cast<float>(x + y) /
                            static_cast<float>(2U * kEyeSize));
            row[x * 4U + 0U] = toHalf(shade);
            row[x * 4U + 1U] = toHalf(shade * 0.8F + 0.1F);
            row[x * 4U + 2U] = toHalf(1.0F - shade);
            row[x * 4U + 3U] = toHalf(1.0F);
        }
    }
    return image;
}

ImageBuffer makeSeam() {
    ImageBuffer seam = ImageBuffer::allocate(bgra8(kSeamWidth, kSeamHeight)).value();
    for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
        std::uint8_t* row = seam.pixels.data() +
            static_cast<std::size_t>(y) * seam.rowStride;
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            row[x * 4U + 0U] = static_cast<std::uint8_t>(40U + x * 11U);
            row[x * 4U + 1U] = static_cast<std::uint8_t>(90U + y * 17U);
            row[x * 4U + 2U] = static_cast<std::uint8_t>(200U - x * 7U);
            row[x * 4U + 3U] = 255U;
        }
    }
    return seam;
}

// 与 `sdk.cylinder_cpst` 同一套数值的 payload。**逐列不同**：常数因子会让
// "列索引接错了"不可观测。
AiSepCpstPayload makeCpst() {
    AiSepCpstPayload cpst;
    cpst.factor_width = kSeamWidth;
    cpst.ext_alpha_h = 4;
    cpst.edge_ext_alpha_h = 2;
    const auto fill = [](std::vector<float>* values, float base, float step) {
        values->resize(kSeamWidth);
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            (*values)[x] = base + step * static_cast<float>(x);
        }
    };
    fill(&cpst.y00, 0.8F, 0.05F);
    fill(&cpst.cr00, 0.9F, 0.0F);
    fill(&cpst.cb00, 1.1F, 0.0F);
    fill(&cpst.y01, 1.2F, -0.03F);
    fill(&cpst.cr01, 1.05F, 0.0F);
    fill(&cpst.cb01, 0.85F, 0.0F);
    fill(&cpst.mean_gray00, 0.4F, 0.01F);
    fill(&cpst.mean_gray01, 0.6F, -0.01F);
    fill(&cpst.edge_y_00, 0.02F, 0.002F);
    fill(&cpst.edge_cr_00, -0.01F, 0.0F);
    fill(&cpst.edge_cb_00, 0.03F, 0.0F);
    fill(&cpst.edge_y_01, -0.015F, 0.0F);
    fill(&cpst.edge_cr_01, 0.025F, -0.001F);
    fill(&cpst.edge_cb_01, -0.02F, 0.0F);
    cpst.alpha00 = {0.1F, 0.3F, 0.7F, 0.9F};
    cpst.alpha01 = {0.2F, 0.4F, 0.6F, 0.8F};
    cpst.edge_alpha_00 = {0.25F, 0.8F};
    cpst.edge_alpha_01 = {0.75F, 0.35F};
    cpst.valid = true;
    return cpst;
}

EisDualCameraCpuMesh makeMesh() {
    EisDualCameraCpuMesh mesh;
    mesh.width = kMeshWidth;
    mesh.height = kMeshHeight;
    mesh.masterRowBegin = kMeshHeight * 35U / 100U;
    mesh.masterRowEnd = kMeshHeight;
    mesh.slaveRowBegin = 0;
    mesh.slaveRowEnd = kMeshHeight * 65U / 100U;
    const std::size_t points =
        static_cast<std::size_t>(kMeshWidth) * kMeshHeight;
    mesh.master.resize(points);
    mesh.slave.resize(points);
    for (std::uint32_t y = 0; y < kMeshHeight; ++y) {
        for (std::uint32_t x = 0; x < kMeshWidth; ++x) {
            const float ramp =
                static_cast<float>(x) / static_cast<float>(kMeshWidth - 1U);
            const float down =
                static_cast<float>(y) / static_cast<float>(kMeshHeight - 1U);
            mesh.master[y * kMeshWidth + x] =
                PanoMeshTexCoord{0.1F + 0.8F * ramp, down};
            mesh.slave[y * kMeshWidth + x] =
                PanoMeshTexCoord{0.9F - 0.8F * ramp, down};
        }
    }
    return mesh;
}

CylinderCpstKernelParameters makeParameters() {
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
    params.cpstSourceHeight = kCpstSourceHeight;
    params.extAlphaHeight = 4;
    params.edgeExtAlphaHeight = 2;
    params.textureScale = 1.0F;
    return params;
}

// 七张表的打包顺序。**与两个适配里的顺序是同一份**——各写一遍的话装错一个
// 分量不会报错，只会让补偿在某一路或某一个通道上失效。
struct TableSpec {
    bool wide;
    std::uint32_t width;
    const std::vector<float>* rows[3];
};

std::vector<TableSpec> tableSpecs(const AiSepCpstPayload& cpst) {
    const std::uint32_t alphaWidth =
        static_cast<std::uint32_t>(cpst.alpha00.size());
    const std::uint32_t edgeAlphaWidth =
        static_cast<std::uint32_t>(cpst.edge_alpha_00.size());
    return {
        {true, kSeamWidth, {&cpst.y00, &cpst.cr00, &cpst.cb00}},
        {true, kSeamWidth, {&cpst.y01, &cpst.cr01, &cpst.cb01}},
        {false, alphaWidth, {&cpst.alpha00, &cpst.alpha01, nullptr}},
        {false, kSeamWidth, {&cpst.mean_gray00, &cpst.mean_gray01, nullptr}},
        {true, kSeamWidth, {&cpst.edge_y_00, &cpst.edge_cr_00, &cpst.edge_cb_00}},
        {true, kSeamWidth, {&cpst.edge_y_01, &cpst.edge_cr_01, &cpst.edge_cb_01}},
        {false, edgeAlphaWidth,
         {&cpst.edge_alpha_00, &cpst.edge_alpha_01, nullptr}},
    };
}

std::vector<float> packTable(const TableSpec& spec) {
    const unsigned channels = spec.wide ? 4U : 2U;
    std::vector<float> packed(static_cast<std::size_t>(spec.width) * channels,
                              0.0F);
    for (unsigned channel = 0; channel < 3U; ++channel) {
        if (spec.rows[channel] == nullptr) break;
        if (channel >= channels) break;
        const std::vector<float>& row = *spec.rows[channel];
        for (std::uint32_t x = 0; x < spec.width && x < row.size(); ++x) {
            packed[static_cast<std::size_t>(x) * channels + channel] = row[x];
        }
    }
    return packed;
}

std::size_t differingHalfWords(const Rgba16FloatBuffer& expected,
                               const std::uint8_t* got, std::size_t gotStride) {
    std::size_t count = 0;
    for (std::uint32_t y = 0; y < kOutHeight; ++y) {
        const auto* want = reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(expected.half_bits.data()) +
            static_cast<std::size_t>(y) * expected.rowStride);
        const auto* have = reinterpret_cast<const std::uint16_t*>(
            got + static_cast<std::size_t>(y) * gotStride);
        for (std::uint32_t index = 0; index < kOutWidth * 4U; ++index) {
            if (want[index] != have[index]) ++count;
        }
    }
    return count;
}

bool varies(const Rgba16FloatBuffer& image) {
    const std::uint16_t first =
        image.half_bits.empty() ? 0U : image.half_bits[0];
    for (std::uint16_t value : image.half_bits) {
        if (value != first) return true;
    }
    return false;
}

}  // namespace

int main() {
    std::printf("studio1211.cylinder_cpst 的两个后端\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto sharedAccess = std::make_shared<HostResourceAccess>(pool);

    const Rgba16FloatBuffer slaveEye = makeEye(0.75F);
    const Rgba16FloatBuffer masterEye = makeEye(0.25F);
    const ImageBuffer seam = makeSeam();
    const AiSepCpstPayload cpst = makeCpst();
    const EisDualCameraCpuMesh mesh = makeMesh();
    const CylinderCpstKernelParameters params = makeParameters();
    const std::vector<TableSpec> specs = tableSpecs(cpst);

    // ---- 参考：host 那一侧的入口 ----
    EisCpuCylinderOptions options;
    options.stitch_width = params.stitchWidth;
    options.effect_control.texture_height = params.cpstSourceHeight;
    options.mesh_contains_intra_frame_stabilization = true;
    platforms::host::Rgba16FloatSpan slaveSpan{
        slaveEye.half_bits.data(), kEyeSize, kEyeSize, slaveEye.rowStride};
    platforms::host::Rgba16FloatSpan masterSpan{
        masterEye.half_bits.data(), kEyeSize, kEyeSize, masterEye.rowStride};
    auto reference = renderEisCpuCylinderRgba16Float(
        mesh, slaveSpan, masterSpan, seam.span(), kOutWidth, kOutHeight, cpst,
        options);
    if (!reference) {
        std::printf("  [FAIL] host 参考入口失败：%s\n",
                    reference.error().message().c_str());
        return 1;
    }
    // **非空性守卫**：一张常数图也"逐位相同"。
    check(varies(reference.value()), "host 参考的输出不是一片常数");

    // ---- 把同一组资源放进主机资源域 ----
    const auto uploadEye = [&](const Rgba16FloatBuffer& source) {
        const ImageDescriptor descriptor = rgba16Float(kEyeSize, kEyeSize);
        auto lease = pool->acquireImage(descriptor);
        {
            auto view = access.mapOutput(lease.value(), descriptor);
            auto plane = view.value()->plane(0U);
            for (std::uint32_t y = 0; y < kEyeSize; ++y) {
                std::memcpy(plane.value().data + y * plane.value().rowStride,
                            reinterpret_cast<const std::uint8_t*>(
                                source.half_bits.data()) +
                                static_cast<std::size_t>(y) * source.rowStride,
                            static_cast<std::size_t>(kEyeSize) * 4U *
                                sizeof(std::uint16_t));
            }
            view.value().reset();
        }
        return ImageSurface{descriptor,
                            std::move(lease).value().publish(
                                immediateCompletion()).value()};
    };
    const ImageSurface slaveSurface = uploadEye(slaveEye);
    const ImageSurface masterSurface = uploadEye(masterEye);

    const ImageDescriptor seamDescriptor = bgra8(kSeamWidth, kSeamHeight);
    ImageSurface seamSurface;
    {
        auto lease = pool->acquireImage(seamDescriptor);
        auto view = access.mapOutput(lease.value(), seamDescriptor);
        auto plane = view.value()->plane(0U);
        for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
            std::memcpy(plane.value().data + y * plane.value().rowStride,
                        seam.pixels.data() +
                            static_cast<std::size_t>(y) * seam.rowStride,
                        static_cast<std::size_t>(kSeamWidth) * 4U);
        }
        view.value().reset();
        seamSurface = ImageSurface{
            seamDescriptor,
            std::move(lease).value().publish(immediateCompletion()).value()};
    }

    std::vector<ImageSurface> tables;
    for (const TableSpec& spec : specs) {
        const ImageDescriptor descriptor = factorTable(spec.width, spec.wide);
        const std::vector<float> packed = packTable(spec);
        auto lease = pool->acquireImage(descriptor);
        auto view = access.mapOutput(lease.value(), descriptor);
        auto plane = view.value()->plane(0U);
        std::memcpy(plane.value().data, packed.data(),
                    packed.size() * sizeof(float));
        view.value().reset();
        tables.push_back(ImageSurface{
            descriptor,
            std::move(lease).value().publish(immediateCompletion()).value()});
    }

    const auto uploadMesh = [&](const std::vector<PanoMeshTexCoord>& points) {
        BufferDescriptor descriptor;
        descriptor.elementStride =
            static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
        descriptor.byteSize =
            static_cast<std::uint64_t>(descriptor.elementStride) * points.size();
        auto lease = pool->acquireBuffer(descriptor);
        auto view = access.mapOutputBuffer(lease.value(), descriptor);
        std::memcpy(view.value()->data(), points.data(),
                    points.size() * sizeof(PanoMeshTexCoord));
        view.value().reset();
        return BufferSurface{descriptor,
                             std::move(lease).value().publish(
                                 immediateCompletion()).value()};
    };
    const BufferSurface masterMesh = uploadMesh(mesh.master);
    const BufferSurface slaveMesh = uploadMesh(mesh.slave);

    ComputeRequest request;
    request.kernel = kCylinderCpstKernel;
    request.imageInputCount = 10;
    request.bufferInputCount = 2;
    request.outputCount = 1;
    request.parameterBytes = sizeof(CylinderCpstKernelParameters);
    request.output = rgba16Float(kOutWidth, kOutHeight);

    std::vector<ImageSurface> images = {slaveSurface, masterSurface,
                                        seamSurface};
    images.insert(images.end(), tables.begin(), tables.end());
    const std::vector<BufferSurface> buffers = {masterMesh, slaveMesh};
    std::vector<std::byte> bytes(sizeof(params));
    std::memcpy(bytes.data(), &params, sizeof(params));

    // ---- host 适配 ----
    {
        Studio1211HostCompute compute{sharedAccess, domains::host};
        check(compute.supports(request), "host 接受这次请求（非空性守卫）");
        auto lease = pool->acquireImage(request.output);
        WritableLease targets[1];
        targets[0] = std::move(lease).value();
        auto produced = compute.submit(request, images, buffers, bytes,
                                       std::span{targets, 1});
        if (!produced) {
            std::printf("  [FAIL] host 适配失败：%s\n",
                        produced.error().message().c_str());
            return 1;
        }
        const ImageSurface surface{request.output, produced.value().front()};
        auto view = access.mapRead(surface);
        auto plane = view.value()->plane(0U);
        const std::size_t count = differingHalfWords(
            reference.value(), plane.value().data, plane.value().rowStride);
        std::printf("  host 与参考入口不同的半字：%zu / %u\n", count,
                    kOutWidth * kOutHeight * 4U);
        check(count == 0U, "host 适配与它那侧的入口逐位相同");
    }

    // ---- textureScale 不是 1 时 host 如实拒绝 ----
    //
    // Metal 那边它是着色器的一个参数；host 那条链里没有对应的缩放，接了别的值
    // 就得发明一个产品没有的行为。
    {
        Studio1211HostCompute compute{sharedAccess, domains::host};
        CylinderCpstKernelParameters scaled = params;
        scaled.textureScale = 2.0F;
        std::vector<std::byte> scaledBytes(sizeof(scaled));
        std::memcpy(scaledBytes.data(), &scaled, sizeof(scaled));
        auto lease = pool->acquireImage(request.output);
        WritableLease targets[1];
        targets[0] = std::move(lease).value();
        auto refused = compute.submit(request, images, buffers, scaledBytes,
                                      std::span{targets, 1});
        check(!refused, "host 拒绝 textureScale != 1");
        if (!refused) {
            check(refused.error().code() == ErrorCode::unsupported,
                  "理由是不支持，不是参数不合法");
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
