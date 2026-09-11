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

constexpr std::uint32_t kPanoWidth = 16;
constexpr std::uint32_t kPanoHeight = 8;
constexpr std::uint32_t kMeshWidth = 8;
constexpr std::uint32_t kMeshHeight = 8;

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
    request.imageInputCount = 2;
    request.bufferInputCount = 1;
    request.output = bgra8(kOutWidth, kOutHeight);
    request.parameterBytes = sizeof(PanoRectKernelParameters);
    return request;
}

PanoRectKernelParameters makeParameters(PanoRectEye eye) {
    PanoRectKernelParameters params;
    params.outputWidth = kOutWidth;
    params.outputHeight = kOutHeight;
    params.meshWidth = 4;
    params.meshHeight = 4;
    params.eye = eye;
    return params;
}

std::span<const std::byte> asBytes(const PanoRectKernelParameters& params) {
    return std::span<const std::byte>{
        reinterpret_cast<const std::byte*>(&params), sizeof(params)};
}

// 跑一次派发，把输出像素取回来。
Result<std::vector<std::uint8_t>> dispatch(
    Studio1211HostCompute& compute, HostResourcePool& pool,
    HostResourceAccess& access, const ComputeRequest& request,
    std::span<const ImageSurface> images, std::span<const BufferSurface> buffers,
    const PanoRectKernelParameters& params) {
    auto target = pool.acquireImage(request.output);
    if (!target) return std::move(target).error();
    auto published = compute.submit(request, images, buffers, asBytes(params),
                                    std::move(target).value());
    if (!published) return std::move(published).error();
    const ResourceLease lease = published.value();
    if (contains(lease.access(), Access::deviceWrite)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "submit 返回的租约仍然可写");
    }
    ImageSurface surface{request.output, lease};
    auto view = access.mapRead(surface);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes = static_cast<std::size_t>(kOutWidth) * 4U;
    std::vector<std::uint8_t> pixels(rowBytes * kOutHeight);
    for (std::uint32_t row = 0; row < kOutHeight; ++row) {
        std::memcpy(pixels.data() + row * rowBytes,
                    plane.value().data + row * plane.value().rowStride,
                    rowBytes);
    }
    return pixels;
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
    auto remap = makeRemap(*pool, access);
    check(master.hasValue() && slave.hasValue() && remap.hasValue(),
          "夹具建起来了");
    if (!master || !slave || !remap) return 1;

    const std::vector<ImageSurface> images{master.value(), slave.value()};
    const std::vector<BufferSurface> buffers{remap.value()};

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
        other.imageInputCount = 1;
        check(!compute.supports(other), "图像输入数不对被拒绝");

        other = makeRequest();
        other.bufferInputCount = 0;
        check(!compute.supports(other), "缺少 remap 缓冲被拒绝");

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
    }

    // ---- 提交的数量必须与声明一致 ----
    {
        const ComputeRequest request = makeRequest();
        const PanoRectKernelParameters params =
            makeParameters(PanoRectEye::master);
        auto target = pool->acquireImage(request.output);
        check(target.hasValue(), "申请输出");
        // 声明两张图却只给一张：按较短的那个截断就是越界读。
        auto shorted = compute.submit(
            request, std::span<const ImageSurface>{images.data(), 1U}, buffers,
            asBytes(params), std::move(target).value());
        check(!shorted, "图像少给一张被拒绝");
    }

    // ---- 参数块里的尺寸必须与输出描述对得上 ----
    {
        const ComputeRequest request = makeRequest();
        PanoRectKernelParameters params = makeParameters(PanoRectEye::master);
        params.outputWidth = kOutWidth + 1U;
        auto target = pool->acquireImage(request.output);
        auto mismatch = compute.submit(request, images, buffers,
                                       asBytes(params),
                                       std::move(target).value());
        check(!mismatch, "参数尺寸与输出描述不一致被拒绝");
    }

    // ---- remap 缓冲的元素数必须正好覆盖输出 ----
    {
        BufferDescriptor wrong;
        wrong.elementStride =
            static_cast<std::uint32_t>(sizeof(PanoRectCpuRemapPoint));
        wrong.byteSize =
            static_cast<std::uint64_t>(wrong.elementStride) * kOutWidth;
        auto lease = pool->acquireBuffer(wrong);
        check(lease.hasValue(), "申请一块短的 remap 缓冲");
        auto publishedShort = std::move(lease).value().publish(Completion{});
        if (publishedShort) {
            const BufferSurface shortBuffer{wrong,
                                            std::move(publishedShort).value()};
            const std::vector<BufferSurface> wrongBuffers{shortBuffer};
            const ComputeRequest request = makeRequest();
            auto target = pool->acquireImage(request.output);
            auto refused = compute.submit(
                request, images, wrongBuffers,
                asBytes(makeParameters(PanoRectEye::master)),
                std::move(target).value());
            check(!refused, "remap 元素数不覆盖输出被拒绝");
        }
    }

    // ---- 真派发：两眼必须给出不同的结果 ----
    {
        auto asMaster =
            dispatch(compute, *pool, access, makeRequest(), images, buffers,
                     makeParameters(PanoRectEye::master));
        auto asSlave =
            dispatch(compute, *pool, access, makeRequest(), images, buffers,
                     makeParameters(PanoRectEye::slave));
        check(asMaster.hasValue(), "master 派发成功");
        check(asSlave.hasValue(), "slave 派发成功");
        if (asMaster && asSlave) {
            // 非空性守卫：输出不能全零，否则下面那条"两者不同"可以由
            // "全零 vs 全零之外的噪声"意外满足，也可能根本没渲染。
            bool masterNonZero = false;
            for (std::uint8_t value : asMaster.value()) {
                if (value != 0U) { masterNonZero = true; break; }
            }
            bool slaveNonZero = false;
            for (std::uint8_t value : asSlave.value()) {
                if (value != 0U) { slaveNonZero = true; break; }
            }
            check(masterNonZero, "master 的输出不是全零");
            check(slaveNonZero, "slave 的输出不是全零");
            check(asMaster.value() != asSlave.value(),
                  "换一个 eye 参数得到不同的输出（参数不是摆设）");
        }
        check(compute.dispatchCount() == 2U, "成功派发计了两次");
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
                auto target = pool->acquireImage(makeCylinderRequest().output);
                check(!compute.submit(makeCylinderRequest(), cylImages,
                                      cylBuffers, asBytes(bad),
                                      std::move(target).value()),
                      "网格行区间倒序被拒绝");
            }
            {
                CylinderKernelParameters bad = makeCylinderParameters(0.2F);
                bad.masterRowEnd = kMeshHeight + 1U;
                auto target = pool->acquireImage(makeCylinderRequest().output);
                check(!compute.submit(makeCylinderRequest(), cylImages,
                                      cylBuffers, asBytes(bad),
                                      std::move(target).value()),
                      "网格行区间超出网格高度被拒绝");
            }
            // seam 必须是 BGRA8。人工升位成 RGBA16 会静默改掉数值链。
            {
                const std::vector<ImageSurface> upcast{
                    slave.value(), master.value(), master.value()};
                auto target = pool->acquireImage(makeCylinderRequest().output);
                check(!compute.submit(makeCylinderRequest(), upcast, cylBuffers,
                                      asBytes(makeCylinderParameters(0.2F)),
                                      std::move(target).value()),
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
                    auto target =
                        pool->acquireImage(makeCylinderRequest().output);
                    check(!compute.submit(
                              makeCylinderRequest(), wrongDepth, cylBuffers,
                              asBytes(makeCylinderParameters(0.2F)),
                              std::move(target).value()),
                          "16 位深的 BGRA seam 被拒绝（下游只看 ChannelOrder，"
                          "拦不住它）");
                }
            }

            auto runCylinder = [&](float stitchWidth)
                -> Result<std::vector<std::uint8_t>> {
                const ComputeRequest request = makeCylinderRequest();
                auto target = pool->acquireImage(request.output);
                if (!target) return std::move(target).error();
                auto published = compute.submit(
                    request, cylImages, cylBuffers,
                    asBytes(makeCylinderParameters(stitchWidth)),
                    std::move(target).value());
                if (!published) return std::move(published).error();
                const ResourceLease lease = published.value();
                if (contains(lease.access(), Access::deviceWrite)) {
                    return makeError(domain::platform,
                                     ErrorCode::invalidArgument,
                                     "submit 返回的租约仍然可写");
                }
                ImageSurface surface{request.output, lease};
                auto view = access.mapRead(surface);
                if (!view) return std::move(view).error();
                auto plane = view.value()->plane(0U);
                if (!plane) return std::move(plane).error();
                const std::size_t rowBytes =
                    static_cast<std::size_t>(kPanoWidth) * 8U;
                std::vector<std::uint8_t> pixels(rowBytes * kPanoHeight);
                for (std::uint32_t row = 0; row < kPanoHeight; ++row) {
                    std::memcpy(pixels.data() + row * rowBytes,
                                plane.value().data +
                                    row * plane.value().rowStride,
                                rowBytes);
                }
                return pixels;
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
                    auto target =
                        pool->acquireImage(makeCylinderRequest().output);
                    check(!compute.submit(
                              makeCylinderRequest(), cylImages, badBuffers,
                              asBytes(makeCylinderParameters(0.2F)),
                              std::move(target).value()),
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
