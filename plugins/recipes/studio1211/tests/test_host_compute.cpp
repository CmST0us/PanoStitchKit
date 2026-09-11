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

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
