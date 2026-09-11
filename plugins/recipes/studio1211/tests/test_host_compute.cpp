// 第一个真实的 `ComputeProviding` 的契约。
//
// 这里钉的不是"渲染结果对不对"——那由 `pano_rect` 自己的逐位对照测试管着。
// 这里钉的是**派发这件事本身**：
//
//   * 不认识的 kernel 名、对不上的输入数量、错的输出格式，都要被拒绝；
//   * 三种输入（图像面、缓冲面、标量 span）真的各走各的路；
//   * 写租约真的被 publish 掉，发布出来的租约真的是只读的；
//   * 同一份输入换一个 eye 参数，输出必须**不同**——否则参数是摆设。
//
// 最后那条是这个文件里唯一有可能空转的断言，所以夹具是按它设计的：两眼填不同
// 的内容，remap 表让两眼都落在有效区内。两眼一样、或者 remap 只覆盖一只眼，
// 这条断言就恒真而测不出任何东西。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kSourceWidth = 16;
constexpr std::uint32_t kSourceHeight = 16;
constexpr std::uint32_t kOutWidth = 8;
constexpr std::uint32_t kOutHeight = 4;
constexpr std::uint32_t kPanoWidth = 16;
constexpr std::uint32_t kPanoHeight = 8;
constexpr std::uint32_t kMeshWidth = 8;
constexpr std::uint32_t kMeshHeight = 8;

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

// half 的位型。这里只需要 [0,1] 内的几个值，直接按公式算，不引第三方。
std::uint16_t toHalf(float value) {
    if (value <= 0.0F) return 0U;
    if (value >= 1.0F) return 0x3C00U;  // 1.0
    int exponent = -1;
    float mantissa = value;
    while (mantissa < 1.0F) {
        mantissa *= 2.0F;
        ++exponent;
    }
    const int biased = 15 - exponent;
    const auto fraction =
        static_cast<std::uint16_t>((mantissa - 1.0F) * 1024.0F + 0.5F);
    return static_cast<std::uint16_t>((biased << 10) | (fraction & 0x3FFU));
}

float fromHalf(std::uint16_t bits) {
    const int exponent = (bits >> 10) & 0x1F;
    const int fraction = bits & 0x3FF;
    if (exponent == 0) {
        return static_cast<float>(fraction) / 16384.0F / 64.0F;
    }
    float value = 1.0F + static_cast<float>(fraction) / 1024.0F;
    for (int i = 15; i > exponent; --i) value *= 0.5F;
    for (int i = 15; i < exponent; ++i) value *= 2.0F;
    return value;
}

// 两眼填不同的常数，这样 eye 参数一旦失效就能被看出来。
Result<ImageSurface> makeEye(HostResourcePool& pool, HostResourceAccess& access,
                             float level) {
    const ImageDescriptor descriptor =
        rgba16Float(kSourceWidth, kSourceHeight);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kSourceHeight; ++y) {
            auto* row = reinterpret_cast<std::uint16_t*>(
                plane.value().data + y * plane.value().rowStride);
            for (std::uint32_t x = 0; x < kSourceWidth; ++x) {
                // 逐像素略有变化，避免"整幅常数"让采样位置变得不可观测。
                const float shade =
                    level * (0.5F + 0.5F * static_cast<float>(x) /
                                        static_cast<float>(kSourceWidth));
                row[x * 4U + 0U] = toHalf(shade);
                row[x * 4U + 1U] = toHalf(shade);
                row[x * 4U + 2U] = toHalf(shade);
                row[x * 4U + 3U] = toHalf(1.0F);
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

// 遮罩的描述符。编码方式写在 transfer 里——那是契约说它的地方。
ImageDescriptor maskDescriptor(std::uint32_t width, std::uint32_t height,
                               bool srgb) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.transfer =
        srgb ? ColorSpec::Transfer::sRgb : ColorSpec::Transfer::linear;
    return descriptor;
}

// 一张遮罩。`coverage` 是它的码值——两张给不同的值，遮罩接反就能被看出来。
//
// `allocationWidth` 大于逻辑宽度时，分配的是一张更宽的面而描述只说逻辑宽度：
// 于是映射出来的 `Plane::rowStride` 严格大于 `width`。主机池的行跨度总是紧密
// 排列，这是**唯一**能在这里造出带 padding 的映射的办法——而 `Plane` 把
// rowStride 与 width 分开列出来，正是因为两者可以不等。
Result<ImageSurface> makeMask(HostResourcePool& pool,
                              HostResourceAccess& access,
                              std::uint8_t coverage,
                              std::uint32_t allocationWidth = 0,
                              bool srgb = true) {
    const ImageDescriptor descriptor =
        maskDescriptor(kSourceWidth, kSourceHeight, srgb);
    const ImageDescriptor allocated =
        allocationWidth == 0
            ? descriptor
            : maskDescriptor(allocationWidth, kSourceHeight, srgb);
    auto lease = pool.acquireImage(allocated);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), allocated);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < allocated.height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            // **逐行不同**：整幅常数会让"这一行的值真的来自这一行"不可观测，
            // 于是忽略行跨度的整块拷贝完全看不出来。
            const auto value = static_cast<std::uint8_t>(
                coverage - static_cast<int>(y % 8U) * 8);
            // **只有通道 0 是遮罩值**，其余三个刻意填别的。
            //
            // 产品里四个通道装的是同一个码值，但夹具照做的话"读错通道"就完全
            // 不可观测——那条变异因此惰性过一次。这里让它们不同，读错哪个都
            // 会显出来。
            for (std::uint32_t x = 0; x < allocated.width; ++x) {
                row[x * 4U + 0U] = value;
                row[x * 4U + 1U] = static_cast<std::uint8_t>(255U - value);
                row[x * 4U + 2U] = static_cast<std::uint8_t>(value / 2U);
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    // 描述只说逻辑宽度；分配更宽时映射出来的行跨度就带 padding。
    return ImageSurface{descriptor, std::move(published).value()};
}

// 两眼都落在有效区内的 remap 表。**两眼都有效是必要的**：只有一眼有效时，
// 换 eye 只会把有内容的一张换成透明黑，那条断言就退化成"非零 vs 全零"，
// 而那种差别连采样都没走到。
Result<BufferSurface> makeRemap(HostResourcePool& pool,
                                HostResourceAccess& access) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoRectCpuRemapPoint));
    descriptor.byteSize = static_cast<std::uint64_t>(descriptor.elementStride) *
        kOutWidth * kOutHeight;
    auto lease = pool.acquireBuffer(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutputBuffer(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto* points = reinterpret_cast<PanoRectCpuRemapPoint*>(
            view.value()->data());
        for (std::uint32_t y = 0; y < kOutHeight; ++y) {
            for (std::uint32_t x = 0; x < kOutWidth; ++x) {
                PanoRectCpuRemapPoint point;
                point.master_u =
                    static_cast<float>(x) / static_cast<float>(kOutWidth);
                point.master_v =
                    static_cast<float>(y) / static_cast<float>(kOutHeight);
                // slave 采到另一处，避免两眼恰好采到同一个像素。
                point.slave_u = 1.0F - point.master_u;
                point.slave_v = point.master_v;
                point.master_alpha = 1.0F;
                point.slave_alpha = 1.0F;
                // bit 0 = master UV 有效，bit 1 = slave UV 有效。位定义写在
                // `PanoRectCpuRemapPoint::valid` 的字段注释里；这里不借用
                // panorama_remap.hpp 的同名常量——那是另一张表的位。
                point.valid = 0x1U | 0x2U;
                points[y * kOutWidth + x] = point;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

ImageDescriptor rgba16FloatOut(std::uint32_t width, std::uint32_t height) {
    return rgba16Float(width, height);
}

// 一张 BGRA8 的 seam。内容要有变化——整幅常数会让"seam 有没有被采到"不可观测。
Result<ImageSurface> makeSeam(HostResourcePool& pool,
                              HostResourceAccess& access) {
    const ImageDescriptor descriptor = bgra8(kOutWidth, kOutHeight);
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kOutHeight; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < kOutWidth; ++x) {
                row[x * 4U + 0U] = static_cast<std::uint8_t>(16U * x + 8U);
                row[x * 4U + 1U] = static_cast<std::uint8_t>(32U * y + 16U);
                row[x * 4U + 2U] = 200U;
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

// 网格的一张 texcoord 表。uv 铺满 [0,1]^2，保证采样都落在原图内——落到界外
// 会写不透明黑，那样"输出非零"这条守卫就靠边框而不是靠采样成立。
Result<BufferSurface> makeMesh(HostResourcePool& pool,
                               HostResourceAccess& access, bool uReversed) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
    descriptor.byteSize = static_cast<std::uint64_t>(descriptor.elementStride) *
        kMeshWidth * kMeshHeight;
    auto lease = pool.acquireBuffer(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutputBuffer(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto* points =
            reinterpret_cast<PanoMeshTexCoord*>(view.value()->data());
        for (std::uint32_t y = 0; y < kMeshHeight; ++y) {
            for (std::uint32_t x = 0; x < kMeshWidth; ++x) {
                PanoMeshTexCoord point;
                const float ramp = static_cast<float>(x) /
                    static_cast<float>(kMeshWidth - 1U);
                // uReversed 为真时 u 随 x **递减**。两张网格因此在输出上留下
                // 方向相反的横向梯度——没有这个差别，把两张网格接反就完全
                // 不可观测（前一版夹具只差一个 0.1 的偏移，正是那样）。
                point.u = uReversed ? (0.9F - 0.8F * ramp) : (0.1F + 0.8F * ramp);
                point.v = static_cast<float>(y) /
                    static_cast<float>(kMeshHeight - 1U);
                points[y * kMeshWidth + x] = point;
            }
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

ComputeRequest makeCylinderRequest() {
    ComputeRequest request;
    request.kernel = kCylinderKernel;
    request.imageInputCount = 3;
    request.bufferInputCount = 2;
    request.output = rgba16FloatOut(kPanoWidth, kPanoHeight);
    request.parameterBytes = sizeof(CylinderKernelParameters);
    return request;
}

CylinderKernelParameters makeCylinderParameters(float stitchWidth) {
    CylinderKernelParameters params;
    params.outputWidth = kPanoWidth;
    params.outputHeight = kPanoHeight;
    params.meshWidth = kMeshWidth;
    params.meshHeight = kMeshHeight;
    // 产品的行区间：slave 写 [0, 0.65H)，master 写 [0.35H, H)。
    params.slaveRowBegin = 0;
    params.slaveRowEnd = static_cast<std::uint32_t>(kMeshHeight * 65 / 100);
    params.masterRowBegin = static_cast<std::uint32_t>(kMeshHeight * 35 / 100);
    params.masterRowEnd = kMeshHeight;
    params.stitchWidth = stitchWidth;
    params.effectTextureHeight = static_cast<std::int32_t>(kPanoHeight);
    return params;
}

std::span<const std::byte> asBytes(const CylinderKernelParameters& params) {
    return std::span<const std::byte>{
        reinterpret_cast<const std::byte*>(&params), sizeof(params)};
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
    params.slaveRowEnd = static_cast<std::uint32_t>(kMeshHeight * 65 / 100);
    params.masterRowBegin = static_cast<std::uint32_t>(kMeshHeight * 35 / 100);
    params.masterRowEnd = kMeshHeight;
    return params;
}

std::span<const std::byte> asBytes(const PanoRectKernelParameters& params) {
    return std::span<const std::byte>{
        reinterpret_cast<const std::byte*>(&params), sizeof(params)};
}

// 把一张已发布的输出面读回字节。
Result<std::vector<std::uint8_t>> readBack(HostResourceAccess& access,
                                           const ImageDescriptor& descriptor,
                                           const ResourceLease& lease,
                                           std::size_t bytesPerPixel) {
    if (contains(lease.access(), Access::deviceWrite)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "submit 返回的租约仍然可写");
    }
    const ImageSurface surface{descriptor, lease};
    auto view = access.mapRead(surface);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes =
        static_cast<std::size_t>(descriptor.width) * bytesPerPixel;
    std::vector<std::uint8_t> pixels(rowBytes * descriptor.height);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(pixels.data() + row * rowBytes,
                    plane.value().data + row * plane.value().rowStride,
                    rowBytes);
    }
    return pixels;
}

// 跑一次 PanoRect 派发，把**两张** MRT 都取回来。
Result<std::vector<std::vector<std::uint8_t>>> dispatchPanoRect(
    Studio1211HostCompute& compute, HostResourcePool& pool,
    HostResourceAccess& access, const ComputeRequest& request,
    std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    const PanoRectKernelParameters& params) {
    std::vector<WritableLease> targets;
    for (std::uint32_t index = 0; index < request.outputCount; ++index) {
        auto target = pool.acquireImage(request.output);
        if (!target) return std::move(target).error();
        targets.push_back(std::move(target).value());
    }
    auto published = compute.submit(request, images, buffers, asBytes(params),
                                    std::span<WritableLease>{targets});
    if (!published) return std::move(published).error();
    if (published.value().size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "返回的租约数与请求的输出数不一致");
    }
    std::vector<std::vector<std::uint8_t>> planes;
    for (const ResourceLease& lease : published.value()) {
        auto pixels = readBack(access, request.output, lease, 4U);
        if (!pixels) return std::move(pixels).error();
        planes.push_back(std::move(pixels).value());
    }
    return planes;
}

}  // namespace

int main() {
    std::printf("host 配方 kernel 的派发契约\n");

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    Studio1211HostCompute compute{
        std::make_shared<HostResourceAccess>(pool), domains::host};

    auto master = makeEye(*pool, access, 0.25F);
    auto slave = makeEye(*pool, access, 0.75F);
    // 两张遮罩给不同的码值：接反就能被看出来。
    auto masterMask = makeMask(*pool, access, 255U);
    auto slaveMask = makeMask(*pool, access, 128U);
    auto masterMesh = makeMesh(*pool, access, /*uReversed=*/false);
    auto slaveMesh = makeMesh(*pool, access, /*uReversed=*/true);
    check(master.hasValue() && slave.hasValue() && masterMask.hasValue() &&
              slaveMask.hasValue() && masterMesh.hasValue() &&
              slaveMesh.hasValue(),
          "夹具建起来了");
    if (!master || !slave || !masterMask || !slaveMask || !masterMesh ||
        !slaveMesh) {
        return 1;
    }

    const std::vector<ImageSurface> images{master.value(), slave.value(),
                                           masterMask.value(),
                                           slaveMask.value()};
    const std::vector<BufferSurface> buffers{masterMesh.value(),
                                             slaveMesh.value()};

    // ---- supports() 要真的会说不 ----
    {
        check(compute.supports(makeRequest()), "认得自己的 kernel");

        ComputeRequest other = makeRequest();
        other.kernel = "studio1211.cylinder";
        check(!compute.supports(other), "不认识的 kernel 被拒绝");

        other = makeRequest();
        other.kernel = "studio1211.pano_rect.v2";
        check(!compute.supports(other),
              "前缀相同但不相等的名字也被拒绝（名字是契约，不做宽松匹配）");

        other = makeRequest();
        other.imageInputCount = 2;
        check(!compute.supports(other),
              "只给两眼、不给遮罩被拒绝");

        other = makeRequest();
        other.bufferInputCount = 1;
        check(!compute.supports(other), "只给一块网格缓冲被拒绝");

        other = makeRequest();
        other.parameterBytes = sizeof(PanoRectKernelParameters) - 1U;
        check(!compute.supports(other), "参数字节数不对被拒绝");

        other = makeRequest();
        other.output.channels = ChannelOrder::rgba;
        check(!compute.supports(other), "RGBA 输出被拒绝（这个 kernel 出 BGRA8）");

        other = makeRequest();
        other.output.sample = SampleType::float16;
        other.output.bitsPerSample = 16;
        check(!compute.supports(other), "float16 输出被拒绝");

        // 只要一张输出的 PanoRect 请求必须在 supports() 就被拒。
        //
        // submit 里另有一条数量核对，但那条**太晚**：supports() 是计划编译
        // 阶段的判据，它说 yes 之后编译器会照着一张输出排好计划、分配好面，
        // 到提交才失败。media.hpp 明写了不要"返回 true 然后在 submit 里
        // 退化/失败"。
        other = makeRequest();
        other.outputCount = 1;
        check(!compute.supports(other), "只要一张输出的 PanoRect 请求被拒绝");
    }

    // n 张写租约。多输出之后每次提交都要一组，不再是一个。
    auto acquireTargets = [&](const ImageDescriptor& descriptor,
                              std::uint32_t count) {
        std::vector<WritableLease> targets;
        for (std::uint32_t index = 0; index < count; ++index) {
            auto target = pool->acquireImage(descriptor);
            if (target) targets.push_back(std::move(target).value());
        }
        return targets;
    };

    // ---- 提交的数量必须与声明一致 ----
    {
        const ComputeRequest request = makeRequest();
        const PanoRectKernelParameters params = makeParameters();
        auto targets = acquireTargets(request.output, request.outputCount);
        check(targets.size() == 2U, "申请两张输出");
        // 声明四张图却只给两张：按较短的那个截断就是越界读。
        auto shorted = compute.submit(
            request, std::span<const ImageSurface>{images.data(), 2U}, buffers,
            asBytes(params), std::span<WritableLease>{targets});
        check(!shorted, "图像少给两张被拒绝");

        // 输出少给一张同理。PanoRect 是双 MRT，只给一张就会丢一眼。
        auto single = acquireTargets(request.output, 1U);
        auto shortOutputs = compute.submit(request, images, buffers,
                                           asBytes(params),
                                           std::span<WritableLease>{single});
        check(!shortOutputs, "输出少给一张被拒绝");
    }

    // ---- 参数块里的尺寸必须与输出描述对得上 ----
    {
        const ComputeRequest request = makeRequest();
        PanoRectKernelParameters params = makeParameters();
        params.outputWidth = kOutWidth + 1U;
        auto targets = acquireTargets(request.output, request.outputCount);
        auto mismatch = compute.submit(request, images, buffers,
                                       asBytes(params),
                                       std::span<WritableLease>{targets});
        check(!mismatch, "参数尺寸与输出描述不一致被拒绝");
    }

    // ---- 网格缓冲的元素数必须正好覆盖网格 ----
    {
        BufferDescriptor wrong;
        wrong.elementStride =
            static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
        wrong.byteSize =
            static_cast<std::uint64_t>(wrong.elementStride) * kMeshWidth;
        auto lease = pool->acquireBuffer(wrong);
        check(lease.hasValue(), "申请一块短的网格缓冲");
        auto publishedShort = std::move(lease).value().publish(Completion{});
        if (publishedShort) {
            const BufferSurface shortBuffer{wrong,
                                            std::move(publishedShort).value()};
            const std::vector<BufferSurface> wrongBuffers{shortBuffer,
                                                          slaveMesh.value()};
            const ComputeRequest request = makeRequest();
            auto targets = acquireTargets(request.output, request.outputCount);
            auto refused = compute.submit(request, images, wrongBuffers,
                                          asBytes(makeParameters()),
                                          std::span<WritableLease>{targets});
            check(!refused, "网格元素数不覆盖网格尺寸被拒绝");
        }
    }

    // ---- 带 padding 的遮罩：行跨度不等于宽度 ----
    {
        // 同样的逻辑内容，一张紧密排列、一张分配得更宽。两者渲染出来必须
        // **逐字节相同**——忽略行跨度按整块拷贝的话，宽的那张会整幅错位。
        auto paddedMaster = makeMask(*pool, access, 255U, kSourceWidth * 2U);
        auto paddedSlave = makeMask(*pool, access, 128U, kSourceWidth * 2U);
        check(paddedMaster.hasValue() && paddedSlave.hasValue(),
              "建出带 padding 的遮罩");
        if (paddedMaster && paddedSlave) {
            const std::vector<ImageSurface> paddedImages{
                master.value(), slave.value(), paddedMaster.value(),
                paddedSlave.value()};
            auto tight = dispatchPanoRect(compute, *pool, access, makeRequest(),
                                          images, buffers, makeParameters());
            auto padded =
                dispatchPanoRect(compute, *pool, access, makeRequest(),
                                 paddedImages, buffers, makeParameters());
            check(tight.hasValue() && padded.hasValue(), "两次派发都成功");
            if (tight && padded) {
                check(tight.value() == padded.value(),
                      "行跨度带 padding 的遮罩给出相同结果（逐行拷贝正确）");
            }
        }
    }

    // ---- 遮罩必须是单通道 8 位 ----
    {
        // 放一张 RGBA16Float 进遮罩位：位深不对不会报错，只会把 half 位型
        // 当成 8 位码值。
        const std::vector<ImageSurface> wrongMask{
            master.value(), slave.value(), master.value(), slaveMask.value()};
        const ComputeRequest request = makeRequest();
        auto targets = acquireTargets(request.output, request.outputCount);
        check(!compute.submit(request, wrongMask, buffers,
                              asBytes(makeParameters()),
                              std::span<WritableLease>{targets}),
              "遮罩位放 RGBA16Float 被拒绝");

        // 编码方式没说明白的遮罩也要拒绝：unspecified 不能默认成 sRGB。
        ImageDescriptor vague = maskDescriptor(kSourceWidth, kSourceHeight, true);
        vague.color.transfer = ColorSpec::Transfer::unspecified;
        auto vagueLease = pool->acquireImage(vague);
        if (vagueLease) {
            auto publishedVague =
                std::move(vagueLease).value().publish(Completion{});
            if (publishedVague) {
                const ImageSurface vagueMask{vague,
                                             std::move(publishedVague).value()};
                const std::vector<ImageSurface> unclear{
                    master.value(), slave.value(), vagueMask,
                    slaveMask.value()};
                auto more = acquireTargets(request.output, request.outputCount);
                check(!compute.submit(request, unclear, buffers,
                                      asBytes(makeParameters()),
                                      std::span<WritableLease>{more}),
                      "编码方式未标明的遮罩被拒绝");
            }
        }
    }

    // ---- 真派发：一次出两张 MRT，两张必须不同 ----
    {
        const std::size_t before = compute.dispatchCount();
        auto mrt = dispatchPanoRect(compute, *pool, access, makeRequest(),
                                    images, buffers, makeParameters());
        check(mrt.hasValue(), "PanoRect 派发成功");
        if (mrt) {
            check(mrt.value().size() == 2U, "一次派发拿回两张");
            const std::vector<std::uint8_t>& lower = mrt.value()[0];
            const std::vector<std::uint8_t>& upper = mrt.value()[1];
            // 非空性守卫：两张都不能全零，否则下面那条"两者不同"可以由
            // "有内容 vs 全黑"意外满足，那说明有一张根本没写。
            bool lowerNonZero = false;
            for (std::uint8_t value : lower) {
                if (value != 0U) { lowerNonZero = true; break; }
            }
            bool upperNonZero = false;
            for (std::uint8_t value : upper) {
                if (value != 0U) { upperNonZero = true; break; }
            }
            check(lowerNonZero, "outputs[0]（master/lower）不是全零");
            check(upperNonZero, "outputs[1]（slave/upper）不是全零");
            check(lower != upper,
                  "两张 MRT 内容不同（不是把同一张写了两遍）");

            // 顺序有判据：master 眼填 0.25、slave 眼填 0.75，所以
            // outputs[0] 必须比 outputs[1] 暗。把两张接反这条就翻过来。
            std::uint64_t lowerSum = 0;
            std::uint64_t upperSum = 0;
            for (std::size_t index = 0; index < lower.size(); index += 4U) {
                lowerSum += lower[index + 2U];  // BGRA 的 R
                upperSum += upper[index + 2U];
            }
            check(lowerSum < upperSum,
                  "outputs[0] 比 outputs[1] 暗：[0]=master(0.25)、"
                  "[1]=slave(0.75)，接反这条就翻过来");

            // ---- 遮罩的去向：它进的是 alpha，不是 RGB ----
            //
            // `renderPanoRectCpuMeshBgra8` 的注释写着"mask alpha 取代原图
            // alpha，RGB 不预乘"。所以只看 R 通道**永远看不出遮罩接没接反**
            // ——第一版就是这样，那条变异完全惰性。
            std::uint64_t lowerAlpha = 0;
            std::uint64_t upperAlpha = 0;
            for (std::size_t index = 0; index < lower.size(); index += 4U) {
                lowerAlpha += lower[index + 3U];
                upperAlpha += upper[index + 3U];
            }
            // master 遮罩 255、slave 遮罩 128：outputs[0] 的 alpha 必须更高。
            check(lowerAlpha > upperAlpha,
                  "outputs[0] 的 alpha 高于 outputs[1]（两张遮罩没接反）");

            // ---- 网格的去向：横向梯度方向 ----
            //
            // master 网格的 u 随 x 递增、slave 递减，而两眼的明度也随 x 递增。
            // 两块网格接反，两条梯度方向都会翻过来。
            auto rowGradient = [&](const std::vector<std::uint8_t>& pixels) {
                const std::size_t rowBytes =
                    static_cast<std::size_t>(kOutWidth) * 4U;
                std::int64_t left = 0;
                std::int64_t right = 0;
                for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                    left += pixels[y * rowBytes + 1U * 4U + 2U];
                    right += pixels[y * rowBytes + (kOutWidth - 2U) * 4U + 2U];
                }
                return right - left;
            };
            check(rowGradient(lower) > 0,
                  "outputs[0] 横向递增（master 网格的 u 随 x 递增）");
            check(rowGradient(upper) < 0,
                  "outputs[1] 横向递减（slave 网格的 u 随 x 递减）");
        }
        // 比**增量**，不比绝对值：上面几段用例也派发过。
        check(compute.dispatchCount() == before + 1U,
              "一次派发只计一次（两张 MRT 是一次光栅，不是两次）");

        // 编码方式不是可以默认的开关：1.2.11 的 PNG 回退路径按码值采样，
        // 采错了整条过渡带的亮度都会偏。换成线性编码的遮罩，输出必须变。
        auto linearMaster = makeMask(*pool, access, 255U, 0U, /*srgb=*/false);
        auto linearSlave = makeMask(*pool, access, 128U, 0U, /*srgb=*/false);
        check(linearMaster.hasValue() && linearSlave.hasValue(),
              "建出线性编码的遮罩");
        if (mrt && linearMaster && linearSlave) {
            const std::vector<ImageSurface> linearImages{
                master.value(), slave.value(), linearMaster.value(),
                linearSlave.value()};
            auto asLinear =
                dispatchPanoRect(compute, *pool, access, makeRequest(),
                                 linearImages, buffers, makeParameters());
            check(asLinear.hasValue(), "线性编码的遮罩也能派发");
            if (asLinear) {
                check(mrt.value()[0] != asLinear.value()[0],
                      "描述符里的 transfer 真的影响输出（不是摆设）");
            }
        }
    }

    // ---- 第二个 kernel：cylinder ----
    {
        auto seam = makeSeam(*pool, access);
        auto masterMesh = makeMesh(*pool, access, /*uReversed=*/false);
        auto slaveMesh = makeMesh(*pool, access, /*uReversed=*/true);
        check(seam.hasValue() && masterMesh.hasValue() && slaveMesh.hasValue(),
              "cylinder 夹具建起来了");
        if (seam && masterMesh && slaveMesh) {
            const std::vector<ImageSurface> cylImages{
                slave.value(), master.value(), seam.value()};
            const std::vector<BufferSurface> cylBuffers{masterMesh.value(),
                                                        slaveMesh.value()};

            check(compute.supports(makeCylinderRequest()),
                  "认得 cylinder kernel");
            ComputeRequest wrong = makeCylinderRequest();
            wrong.output = bgra8(kPanoWidth, kPanoHeight);
            check(!compute.supports(wrong),
                  "cylinder 的 BGRA8 输出被拒绝（它出 RGBA16Float）");
            wrong = makeCylinderRequest();
            wrong.bufferInputCount = 1;
            check(!compute.supports(wrong), "cylinder 只给一块网格被拒绝");

            // 行区间倒序与越界是两种不同的输入错误，分别要有人拦。
            {
                CylinderKernelParameters bad = makeCylinderParameters(0.2F);
                bad.masterRowBegin = bad.masterRowEnd + 1U;
                auto targets =
                    acquireTargets(makeCylinderRequest().output, 1U);
                check(!compute.submit(makeCylinderRequest(), cylImages,
                                      cylBuffers, asBytes(bad),
                                      std::span<WritableLease>{targets}),
                      "网格行区间倒序被拒绝");
            }
            {
                CylinderKernelParameters bad = makeCylinderParameters(0.2F);
                bad.masterRowEnd = kMeshHeight + 1U;
                auto targets =
                    acquireTargets(makeCylinderRequest().output, 1U);
                check(!compute.submit(makeCylinderRequest(), cylImages,
                                      cylBuffers, asBytes(bad),
                                      std::span<WritableLease>{targets}),
                      "网格行区间超出网格高度被拒绝");
            }
            // seam 必须是 BGRA8。人工升位成 RGBA16 会静默改掉数值链。
            {
                const std::vector<ImageSurface> upcast{
                    slave.value(), master.value(), master.value()};
                auto targets =
                    acquireTargets(makeCylinderRequest().output, 1U);
                check(!compute.submit(makeCylinderRequest(), upcast, cylBuffers,
                                      asBytes(makeCylinderParameters(0.2F)),
                                      std::span<WritableLease>{targets}),
                      "seam 位置放 RGBA16Float 被拒绝");
            }
            // 上面那条其实被下游 `renderEisCpuCylinderRgba16Float` 也拦得住，
            // 所以它单独证明不了适配器里的格式校验承重。**只有这一条能。**
            //
            // 下游收的是 `View`，而 View 只带 `ChannelOrder`——`sample` 与
            // `bitsPerSample` 在转换时就丢了。于是一张声明成 **unorm16/bgra**
            // 的 seam 在下游看来就是合法的 bgra，行跨度也对得上，然后被按 8 位
            // 采样：读到的不是错误，是错位的像素。这种输入只有适配器拦得住。
            {
                ImageDescriptor sixteen = bgra8(kOutWidth, kOutHeight);
                sixteen.sample = SampleType::unorm16;
                sixteen.bitsPerSample = 16;
                auto lease = pool->acquireImage(sixteen);
                auto publishedSeam =
                    std::move(lease).value().publish(Completion{});
                if (publishedSeam) {
                    const ImageSurface wideSeam{sixteen,
                                                std::move(publishedSeam).value()};
                    const std::vector<ImageSurface> wrongDepth{
                        slave.value(), master.value(), wideSeam};
                    auto targets =
                        acquireTargets(makeCylinderRequest().output, 1U);
                    check(!compute.submit(
                              makeCylinderRequest(), wrongDepth, cylBuffers,
                              asBytes(makeCylinderParameters(0.2F)),
                              std::span<WritableLease>{targets}),
                          "16 位深的 BGRA seam 被拒绝（下游只看 ChannelOrder，"
                          "拦不住它）");
                }
            }

            auto runCylinder = [&](float stitchWidth)
                -> Result<std::vector<std::uint8_t>> {
                const ComputeRequest request = makeCylinderRequest();
                auto targets = acquireTargets(request.output, 1U);
                if (targets.size() != 1U) {
                    return makeError(domain::platform, ErrorCode::invalidArgument,
                                     "申请输出失败");
                }
                auto published = compute.submit(
                    request, cylImages, cylBuffers,
                    asBytes(makeCylinderParameters(stitchWidth)),
                    std::span<WritableLease>{targets});
                if (!published) return std::move(published).error();
                if (published.value().size() != 1U) {
                    return makeError(domain::platform,
                                     ErrorCode::invalidArgument,
                                     "cylinder 应当只返回一张");
                }
                return readBack(access, request.output,
                                published.value().front(), 8U);
            };

            // 网格元素数不覆盖网格尺寸必须被拒。前一版没有这条用例，于是
            // "不校验网格元素数"这条变异完全惰性——不是代码不承重，是没人试过。
            {
                BufferDescriptor shortMesh;
                shortMesh.elementStride =
                    static_cast<std::uint32_t>(sizeof(PanoMeshTexCoord));
                shortMesh.byteSize =
                    static_cast<std::uint64_t>(shortMesh.elementStride) *
                    kMeshWidth;
                auto lease = pool->acquireBuffer(shortMesh);
                auto publishedMesh =
                    std::move(lease).value().publish(Completion{});
                if (publishedMesh) {
                    const std::vector<BufferSurface> badBuffers{
                        BufferSurface{shortMesh,
                                      std::move(publishedMesh).value()},
                        slaveMesh.value()};
                    auto targets =
                        acquireTargets(makeCylinderRequest().output, 1U);
                    check(!compute.submit(
                              makeCylinderRequest(), cylImages, badBuffers,
                              asBytes(makeCylinderParameters(0.2F)),
                              std::span<WritableLease>{targets}),
                          "网格元素数与网格尺寸不符被拒绝");
                }
            }

            auto narrow = runCylinder(0.2F);
            auto wide = runCylinder(0.6F);
            check(narrow.hasValue(), "cylinder 派发成功");
            check(wide.hasValue(), "换一个 stitchWidth 也能派发");
            if (narrow && wide) {
                bool nonZero = false;
                for (std::uint8_t value : narrow.value()) {
                    if (value != 0U) { nonZero = true; break; }
                }
                bool wideNonZero = false;
                for (std::uint8_t value : wide.value()) {
                    if (value != 0U) { wideNonZero = true; break; }
                }
                check(nonZero, "cylinder 的输出不是全零");
                // 两边都要非零：只要有一边全黑，下面那条"两者不同"就会由
                // "有内容 vs 全黑"意外满足，而那连 seam 带都没走到。
                check(wideNonZero, "换宽之后的输出也不是全零");
                // stitchWidth 决定中央 seam 带的宽度。它要是没被用上，两次
                // 渲染会逐字节相同——那说明参数块白传了。
                check(narrow.value() != wide.value(),
                      "stitchWidth 真的影响输出（参数不是摆设）");

                // ---- 输入到输出的对应关系要有判据 ----
                //
                // 上面那两条只说"结果变了"，说不出**谁进了哪里**。把两眼的亮度
                // 与两张网格的梯度方向都做成可观测的，才谈得上接反能被发现。
                //
                //   framebuffer v=0 在顶，走 colorTexture0 = slave（亮、0.75）；
                //   v=1 在底，走 colorTexture1 = master（暗、0.25）。
                //   slave 网格的 u 随 x 递减，master 网格递增。
                auto redAt = [&](const std::vector<std::uint8_t>& pixels,
                                 std::uint32_t x, std::uint32_t y) {
                    const std::size_t offset =
                        (static_cast<std::size_t>(y) * kPanoWidth + x) * 8U;
                    std::uint16_t bits = 0;
                    std::memcpy(&bits, pixels.data() + offset, sizeof(bits));
                    return fromHalf(bits);
                };
                const float topLeft = redAt(narrow.value(), 1, 0);
                const float topRight =
                    redAt(narrow.value(), kPanoWidth - 2U, 0);
                const float bottomLeft =
                    redAt(narrow.value(), 1, kPanoHeight - 1U);
                const float bottomRight =
                    redAt(narrow.value(), kPanoWidth - 2U, kPanoHeight - 1U);

                check(topLeft > bottomLeft && topRight > bottomRight,
                      "顶部比底部亮：顶走 slave(0.75)、底走 master(0.25)，"
                      "两眼接反这条就翻过来");
                check(topLeft > topRight,
                      "顶部横向梯度递减：slave 网格的 u 随 x 递减");
                check(bottomLeft < bottomRight,
                      "底部横向梯度递增：master 网格的 u 随 x 递增");
            }
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
