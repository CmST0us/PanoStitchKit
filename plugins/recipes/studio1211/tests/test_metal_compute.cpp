// 同一个 kernel 契约，两个后端。
//
// 这个文件钉的**不是** Metal 渲染得对不对——那由 `sdk.migration_metal_pano_rect`
// 的逐位对照管着。这里钉的是"契约是不是契约"：
//
//   * 两个实现对同一批请求给出**逐条相同**的 supports() 判断；
//   * Metal 实现遵守同样的语义（outputs[0]=master、横向梯度方向）；
//   * 所有输入都必须已经在 Metal 域上——kernel 里不做跨域搬运；
//   * 网格拓扑只在尺寸变化时重传。
//
// 两边对同一个 kernel 名给出不同的 supports()，就等于同一个契约有两种解释：
// 计划编译按其中一种排好计划，执行时落到另一种上，而两处都"看起来对"。
//
// 没有 Metal 的机器上返回 77（ctest 记为 Skipped）。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/metal/kernels/pano_rect.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/metal_compute.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::platforms::metal::MetalContext;
using pano::platforms::metal::MetalResourceAccess;
using pano::platforms::metal::MetalResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kSourceSize = 32;
constexpr std::uint32_t kOutWidth = 16;
constexpr std::uint32_t kOutHeight = 8;
constexpr std::uint32_t kMeshWidth = 8;
constexpr std::uint32_t kMeshHeight = 8;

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

ImageDescriptor r8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::r;
    descriptor.bitsPerSample = 8;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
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

std::span<const std::byte> asBytes(const PanoRectKernelParameters& params) {
    return std::span<const std::byte>{
        reinterpret_cast<const std::byte*>(&params), sizeof(params)};
}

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

// 在主机上造一张图，再显式上传到 Metal 域。
//
// **上传是显式的一步**，不是 kernel 的副作用：它计数、进预算、出现在诊断里。
Result<ImageSurface> uploadEye(HostResourcePool& hostPool,
                               HostResourceAccess& hostAccess,
                               MetalResourcePool& metalPool,
                               MetalResourceAccess& metalAccess, float level) {
    const ImageDescriptor descriptor = rgba16Float(kSourceSize, kSourceSize);
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kSourceSize; ++y) {
            auto* row = reinterpret_cast<std::uint16_t*>(
                plane.value().data + y * plane.value().rowStride);
            for (std::uint32_t x = 0; x < kSourceSize; ++x) {
                const float shade = level *
                    (0.4F + 0.6F * static_cast<float>(x) /
                                static_cast<float>(kSourceSize));
                row[x * 4U + 0U] = toHalf(shade);
                row[x * 4U + 1U] = toHalf(shade);
                row[x * 4U + 2U] = toHalf(shade);
                row[x * 4U + 3U] = toHalf(1.0F);
            }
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

Result<ImageSurface> uploadMask(HostResourcePool& hostPool,
                                HostResourceAccess& hostAccess,
                                MetalResourcePool& metalPool,
                                MetalResourceAccess& metalAccess,
                                std::uint8_t coverage) {
    const ImageDescriptor descriptor = r8(kSourceSize, kSourceSize);
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kSourceSize; ++y) {
            std::memset(plane.value().data + y * plane.value().rowStride,
                        coverage, kSourceSize);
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

Result<BufferSurface> makeMesh(MetalResourcePool& pool,
                               MetalResourceAccess& access, bool uReversed) {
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
                const float ramp = static_cast<float>(x) /
                    static_cast<float>(kMeshWidth - 1U);
                PanoMeshTexCoord point;
                point.u = uReversed ? (0.9F - 0.8F * ramp)
                                    : (0.1F + 0.8F * ramp);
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

// 两个实现必须对同一批请求给出逐条相同的判断。
void testSupportsAgrees(Studio1211MetalCompute& metal,
                        Studio1211HostCompute& host) {
    struct Case {
        const char* name;
        ComputeRequest request;
    };
    std::vector<Case> cases;
    cases.push_back({"正常请求", makeRequest()});

    ComputeRequest other = makeRequest();
    other.kernel = "studio1211.cylinder";
    cases.push_back({"另一个 kernel", other});

    other = makeRequest();
    other.kernel = "studio1211.pano_rect.v2";
    cases.push_back({"前缀相同的名字", other});

    other = makeRequest();
    other.imageInputCount = 2;
    cases.push_back({"只给两眼", other});

    other = makeRequest();
    other.bufferInputCount = 1;
    cases.push_back({"只给一块网格", other});

    other = makeRequest();
    other.outputCount = 1;
    cases.push_back({"只要一张输出", other});

    other = makeRequest();
    other.parameterBytes = sizeof(PanoRectKernelParameters) - 1U;
    cases.push_back({"参数字节数不对", other});

    other = makeRequest();
    other.output.channels = ChannelOrder::rgba;
    cases.push_back({"RGBA 输出", other});

    other = makeRequest();
    other.output.sample = SampleType::float16;
    other.output.bitsPerSample = 16;
    cases.push_back({"float16 输出", other});

    bool anyAccepted = false;
    bool anyRefused = false;
    for (const Case& item : cases) {
        const bool onMetal = metal.supports(item.request);
        const bool onHost = host.supports(item.request);
        anyAccepted = anyAccepted || onMetal;
        anyRefused = anyRefused || !onMetal;
        check(onMetal == onHost,
              std::string{"两个后端对「"} + item.name + "」判断一致");
    }
    // 非空性守卫：这批用例里必须既有接受的也有拒绝的，否则"判断一致"可以由
    // "两边都恒真"或"两边都恒假"意外满足。
    check(anyAccepted, "这批用例里有被接受的");
    check(anyRefused, "这批用例里有被拒绝的");
}

}  // namespace

int main() {
    std::printf("同一个 kernel 契约，两个后端\n");

    MetalContext context;
    const Status ready = context.initialize(
        pano::platforms::metal::kernels::panoRectShaderSource());
    if (!ready) {
        std::printf("\n这台机器上没有可用的 Metal：%s\n",
                    ready.error().message().c_str());
        return failures == 0 ? 77 : 1;
    }

    auto metalPool = MetalResourcePool::create(context);
    check(metalPool.hasValue(), "建 Metal 资源池");
    if (!metalPool) return 1;

    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    MetalResourceAccess metalAccess{metalPool.value(), hostAccess};

    Studio1211MetalCompute metal{context, metalPool.value()};
    Studio1211HostCompute host{hostAccess, domains::host};

    testSupportsAgrees(metal, host);

    auto master = uploadEye(*hostPool, *hostAccess, *metalPool.value(),
                            metalAccess, 0.25F);
    auto slave = uploadEye(*hostPool, *hostAccess, *metalPool.value(),
                           metalAccess, 0.85F);
    auto masterMask = uploadMask(*hostPool, *hostAccess, *metalPool.value(),
                                 metalAccess, 255U);
    auto slaveMask = uploadMask(*hostPool, *hostAccess, *metalPool.value(),
                                metalAccess, 255U);
    auto masterMesh = makeMesh(*metalPool.value(), metalAccess,
                               /*uReversed=*/false);
    auto slaveMesh = makeMesh(*metalPool.value(), metalAccess,
                              /*uReversed=*/true);
    check(master.hasValue() && slave.hasValue() && masterMask.hasValue() &&
              slaveMask.hasValue() && masterMesh.hasValue() &&
              slaveMesh.hasValue(),
          "夹具建起来了（两眼与遮罩都是显式上传的）");
    if (!master || !slave || !masterMask || !slaveMask || !masterMesh ||
        !slaveMesh) {
        return 1;
    }

    const std::vector<ImageSurface> images{master.value(), slave.value(),
                                           masterMask.value(),
                                           slaveMask.value()};
    const std::vector<BufferSurface> buffers{masterMesh.value(),
                                             slaveMesh.value()};

    auto acquireTargets = [&](std::uint32_t count) {
        std::vector<WritableLease> targets;
        for (std::uint32_t index = 0; index < count; ++index) {
            auto target = metalPool.value()->acquireImage(bgra8(kOutWidth,
                                                                kOutHeight));
            if (target) targets.push_back(std::move(target).value());
        }
        return targets;
    };

    // ---- 主机域的输入必须被拒绝：kernel 里不做跨域搬运 ----
    {
        auto hostEye = hostPool->acquireImage(rgba16Float(kSourceSize,
                                                          kSourceSize));
        if (hostEye) {
            auto published = std::move(hostEye).value().publish(Completion{});
            if (published) {
                const ImageSurface onHost{rgba16Float(kSourceSize, kSourceSize),
                                          std::move(published).value()};
                const std::vector<ImageSurface> mixed{
                    onHost, slave.value(), masterMask.value(),
                    slaveMask.value()};
                auto targets = acquireTargets(2);
                auto refused = metal.submit(makeRequest(), mixed, buffers,
                                            asBytes(makeParameters()),
                                            std::span<WritableLease>{targets});
                check(!refused,
                      "主机域的输入被拒绝（跨域要由计划插显式 Transfer）");
                if (!refused) {
                    // **错误码要说清是哪种错。** 资源池查表时也会拒绝别的域
                    // 的描述符，但它报的是 invalidArgument（"池里没有这张纹理
                    // 或代次过期"）——那对一个跨域的错误是误导，会让人去查
                    // 生命周期。adapter 的这条报 incompatibleSurface。
                    check(refused.error().code() ==
                              ErrorCode::incompatibleSurface,
                          "理由是面不兼容（跨域），不是查不到（生命周期）");
                }
            }
        }
    }

    // ---- 真派发 ----
    {
        auto targets = acquireTargets(2);
        check(targets.size() == 2U, "申请两张 Metal 输出纹理");
        auto published = metal.submit(makeRequest(), images, buffers,
                                      asBytes(makeParameters()),
                                      std::span<WritableLease>{targets});
        check(published.hasValue(), "Metal 派发成功");
        if (published) {
            check(published.value().size() == 2U, "拿回两张");
            check(metal.dispatchCount() == 1U, "派发计了一次");
            check(metal.topologyUploadCount() == 1U, "网格拓扑传了一次");

            // 输出是 Metal 纹理，读它必须走显式回读——这正是 Metal 域与
            // 主机域的实质差别。
            std::vector<std::vector<std::uint8_t>> planes;
            for (const ResourceLease& lease : published.value()) {
                const ImageSurface surface{bgra8(kOutWidth, kOutHeight), lease};
                auto landing = hostPool->acquireImage(bgra8(kOutWidth,
                                                            kOutHeight));
                if (!landing) break;
                auto landed = metalAccess.copyToHost(
                    surface, bgra8(kOutWidth, kOutHeight),
                    std::move(landing).value());
                if (!landed) break;
                const ImageSurface onHost{bgra8(kOutWidth, kOutHeight),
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
                planes.push_back(std::move(pixels));
            }
            check(planes.size() == 2U, "两张都回读成功");
            if (planes.size() == 2U) {
                bool anyNonZero = false;
                for (std::uint8_t value : planes[0]) {
                    if (value != 0U) { anyNonZero = true; break; }
                }
                check(anyNonZero, "outputs[0] 里有渲染结果");
                check(planes[0] != planes[1], "两张 MRT 内容不同");

                // 与 host 实现同样的判据：outputs[0] = master(0.25)，
                // outputs[1] = slave(0.85)。接反这条就翻过来。
                std::uint64_t lowerSum = 0;
                std::uint64_t upperSum = 0;
                for (std::size_t i = 0; i < planes[0].size(); i += 4U) {
                    lowerSum += planes[0][i + 2U];
                    upperSum += planes[1][i + 2U];
                }
                check(lowerSum < upperSum,
                      "outputs[0] 比 outputs[1] 暗（顺序与 host 实现一致）");

                // 两块 UV 缓冲的去向：master 网格 u 随 x 递增、slave 递减，
                // 而两眼的明度也随 x 递增。只比整体明暗看不出 UV 接没接反
                // ——那由两眼的 level 决定，与网格无关。
                auto gradient = [&](const std::vector<std::uint8_t>& pixels) {
                    std::int64_t left = 0;
                    std::int64_t right = 0;
                    for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                        const std::size_t row =
                            static_cast<std::size_t>(y) * kOutWidth * 4U;
                        left += pixels[row + 1U * 4U + 2U];
                        right += pixels[row + (kOutWidth - 2U) * 4U + 2U];
                    }
                    return right - left;
                };
                check(gradient(planes[0]) > 0,
                      "outputs[0] 横向递增（master 网格的 u 随 x 递增）");
                check(gradient(planes[1]) < 0,
                      "outputs[1] 横向递减（slave 网格的 u 随 x 递减）");
            }
        }
    }

    // ---- kernel 的资源校验：十一个绑定点，漏一个要说得出是哪个 ----
    {
        // adapter 要填满 `PanoRectResources` 的每一项。漏了哪一个都不会在
        // 编译期暴露——它们全是 void*。这条用例钉的是那层校验真的在。
        pano::platforms::metal::kernels::PanoRectResources incomplete;
        pano::platforms::metal::kernels::PanoRectGeometry geometry;
        geometry.outputWidth = kOutWidth;
        geometry.outputHeight = kOutHeight;
        geometry.firstRow = 0;
        geometry.rowCount = kOutHeight;
        auto refused = pano::platforms::metal::kernels::encodePanoRectInto(
            context, incomplete, geometry);
        check(!refused, "缺资源的派发被拒绝，而不是拿空指针去编码");
        if (!refused) {
            check(refused.error().code() == ErrorCode::invalidArgument,
                  "理由是参数不对");
            // 诊断要说得出**是哪一样**。一句"有资源为空"会让人把十一个
            // 绑定点挨个试过去。
            check(refused.error().message().find("顶点位置缓冲") !=
                      std::string::npos,
                  "诊断点名了缺的那一样");
        }
    }

    // ---- 网格尺寸不变时不重传拓扑 ----
    {
        auto targets = acquireTargets(2);
        auto again = metal.submit(makeRequest(), images, buffers,
                                  asBytes(makeParameters()),
                                  std::span<WritableLease>{targets});
        check(again.hasValue(), "第二次派发成功");
        check(metal.dispatchCount() == 2U, "派发计了两次");
        // 拓扑只由网格尺寸决定，尺寸没变就不该重传。每帧重传一次 8K 网格的
        // 顶点与索引是白付的带宽。
        check(metal.topologyUploadCount() == 1U,
              "尺寸不变时拓扑没有重传");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过（%s）\n", context.deviceName().c_str());
    return 0;
}
