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
#include "pano/platforms/metal/device_services.hpp"
#include "pano/recipes/studio1211/metal_compute.hpp"
#include "pano/platform/catalog.hpp"
#include "pano/runtime/stage_executor.hpp"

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

// 遮罩：4 通道 8 位，编码方式写在 transfer 里。GL ES 核心没有单通道 sRGB
// 格式，所以遮罩必须以 4 通道到达，由驱动做硬件 EOTF。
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
                                std::uint8_t coverage, bool srgb = true) {
    ImageDescriptor descriptor = maskDescriptor(kSourceSize, kSourceSize);
    descriptor.color.transfer =
        srgb ? ColorSpec::Transfer::sRgb : ColorSpec::Transfer::linear;
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < kSourceSize; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            // 只有通道 0 是遮罩值，其余刻意填别的——读错通道要显出来。
            for (std::uint32_t x = 0; x < kSourceSize; ++x) {
                row[x * 4U + 0U] = coverage;
                row[x * 4U + 1U] = static_cast<std::uint8_t>(255U - coverage);
                row[x * 4U + 2U] = static_cast<std::uint8_t>(coverage / 2U);
                row[x * 4U + 3U] = 255U;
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

    other = makeRequest();
    other.kernel = kGlobalRotationKernel;
    other.imageInputCount = 1;
    other.bufferInputCount = 0;
    other.outputCount = 1;
    other.parameterBytes = sizeof(GlobalRotationKernelParameters);
    other.output = rgba16Float(kOutWidth, kOutHeight);
    cases.push_back({"全局旋转", other});
    // 上面那一条必预期被**接受**；下面三条各毁一个字段。
    ComputeRequest rotation = other;
    rotation.output = bgra8(kOutWidth, kOutHeight);
    cases.push_back({"全局旋转但输出是 BGRA8", rotation});
    rotation = other;
    rotation.imageInputCount = 2;
    cases.push_back({"全局旋转但给两张输入", rotation});
    rotation = other;
    rotation.parameterBytes = sizeof(GlobalRotationKernelParameters) - 1U;
    cases.push_back({"全局旋转但参数字节数不对", rotation});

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
    // 「逐条相同」还不够：三边一起**不认**这个 kernel 也能让上面全绿。
    // 所以直接钉住新加那一条的方向。
    ComputeRequest accepted = makeRequest();
    accepted.kernel = kGlobalRotationKernel;
    accepted.imageInputCount = 1;
    accepted.bufferInputCount = 0;
    accepted.outputCount = 1;
    accepted.parameterBytes = sizeof(GlobalRotationKernelParameters);
    accepted.output = rgba16Float(kOutWidth, kOutHeight);
    check(metal.supports(accepted), "Metal 认全局旋转");
    check(host.supports(accepted), "host 也认全局旋转");
    accepted.output = bgra8(kOutWidth, kOutHeight);
    check(!metal.supports(accepted), "Metal 不认 BGRA8 的全局旋转");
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
    // 两张遮罩给不同的覆盖值：接反、或者遮罩没进 alpha，都要显出来。
    auto masterMask = uploadMask(*hostPool, *hostAccess, *metalPool.value(),
                                 metalAccess, 255U);
    auto slaveMask = uploadMask(*hostPool, *hostAccess, *metalPool.value(),
                                metalAccess, 144U);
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

    // sRGB 遮罩那一次的 alpha 和，留给下面与线性编码的那次比。
    std::uint64_t srgbAlphaSum = 0;

    auto acquireTargets = [&](std::uint32_t count) {
        std::vector<WritableLease> targets;
        for (std::uint32_t index = 0; index < count; ++index) {
            auto target = metalPool.value()->acquireImage(bgra8(kOutWidth,
                                                                kOutHeight));
            if (target) targets.push_back(std::move(target).value());
        }
        return targets;
    };

    // Metal 纹理只能显式回读——这正是 Metal 域与主机域的实质差别。
    // 提成 lambda 是为了让下面"走执行器"那一段用**同一条**回读路径：
    // 两条派发路径的结果要逐位比，回读方式不同就比不出派发的差别。
    auto readBackAll = [&](const std::vector<ResourceLease>& leases) {
        std::vector<std::vector<std::uint8_t>> planes;
        for (const ResourceLease& lease : leases) {
            const ImageSurface surface{bgra8(kOutWidth, kOutHeight), lease};
            auto landing = hostPool->acquireImage(bgra8(kOutWidth, kOutHeight));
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
        return planes;
    };

    // 直接派发的结果，留给"走执行器"那一段逐位比。
    std::vector<std::vector<std::uint8_t>> directPlanes;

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

            const std::vector<std::vector<std::uint8_t>> planes =
                readBackAll(published.value());
            directPlanes = planes;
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

                // 遮罩进的是 alpha：master 遮罩 255、slave 遮罩 144。
                std::uint64_t lowerAlpha = 0;
                std::uint64_t upperAlpha = 0;
                for (std::size_t i = 0; i < planes[0].size(); i += 4U) {
                    lowerAlpha += planes[0][i + 3U];
                    upperAlpha += planes[1][i + 3U];
                }
                check(lowerAlpha > upperAlpha,
                      "outputs[0] 的 alpha 高于 outputs[1]（遮罩没接反）");
                // **记 slave 那张（遮罩 144）。**
                // master 的遮罩是 255，而 255 无论按 sRGB 还是按码值解码都是
                // 1.0——拿它去比"编码方式有没有生效"永远相等。只有中间调
                // 才区分得开：144 按 sRGB 解出约 0.27，按码值是 0.565。
                srgbAlphaSum = upperAlpha;
            }
        }
    }

    // ---- 遮罩的编码方式：描述符说了算，而且必须说明白 ----
    {
        // 一、线性编码的遮罩：纹理格式随之不同（非 sRGB 变体），输出必须变。
        //    Metal 的 sRGB 变体由硬件做 EOTF，选错格式不报错、只是亮度偏。
        auto linearMaster =
            uploadMask(*hostPool, *hostAccess, *metalPool.value(), metalAccess,
                       255U, /*srgb=*/false);
        auto linearSlave =
            uploadMask(*hostPool, *hostAccess, *metalPool.value(), metalAccess,
                       144U, /*srgb=*/false);
        check(linearMaster.hasValue() && linearSlave.hasValue(),
              "建出线性编码的遮罩");
        if (linearMaster && linearSlave) {
            const std::vector<ImageSurface> linearImages{
                master.value(), slave.value(), linearMaster.value(),
                linearSlave.value()};
            auto targets = acquireTargets(2);
            auto ran = metal.submit(makeRequest(), linearImages, buffers,
                                    asBytes(makeParameters()),
                                    std::span<WritableLease>{targets});
            check(ran.hasValue(), "线性编码的遮罩也能派发");
            if (ran && ran.value().size() == 2U) {
                // 读 outputs[1]：遮罩 144 的那张，理由同上。
                const ImageSurface surface{bgra8(kOutWidth, kOutHeight),
                                           ran.value()[1]};
                auto landing = hostPool->acquireImage(bgra8(kOutWidth,
                                                            kOutHeight));
                if (landing) {
                    auto landed = metalAccess.copyToHost(
                        surface, bgra8(kOutWidth, kOutHeight),
                        std::move(landing).value());
                    if (landed) {
                        const ImageSurface onHost{bgra8(kOutWidth, kOutHeight),
                                                  std::move(landed).value()};
                        auto view = hostAccess->mapRead(onHost);
                        if (view) {
                            auto plane = view.value()->plane(0U);
                            std::uint64_t alpha = 0;
                            if (plane) {
                                for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                                    const std::uint8_t* row =
                                        plane.value().data +
                                        y * plane.value().rowStride;
                                    for (std::uint32_t x = 0; x < kOutWidth;
                                         ++x) {
                                        alpha += row[x * 4U + 3U];
                                    }
                                }
                            }
                            // sRGB 与线性两种采样给出不同的 alpha。相等就说明
                            // transfer 根本没进纹理格式。
                            check(alpha != srgbAlphaSum,
                                  "描述符里的 transfer 真的进了纹理格式");
                        }
                    }
                }
            }
        }

        // 二、编码方式没说明白的遮罩要被拒绝。supports() 看不到输入面，
        //    所以这条只能在 submit 上验——两个后端都要有。
        ImageDescriptor vague = maskDescriptor(kSourceSize, kSourceSize);
        vague.color.transfer = ColorSpec::Transfer::unspecified;
        auto vagueLease = metalPool.value()->acquireImage(vague);
        if (vagueLease) {
            auto published = std::move(vagueLease).value().publish(Completion{});
            if (published) {
                const ImageSurface vagueMask{vague, std::move(published).value()};
                const std::vector<ImageSurface> unclear{
                    master.value(), slave.value(), vagueMask,
                    slaveMask.value()};
                auto targets = acquireTargets(2);
                check(!metal.submit(makeRequest(), unclear, buffers,
                                    asBytes(makeParameters()),
                                    std::span<WritableLease>{targets}),
                      "编码方式未标明的遮罩被拒绝");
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
        const std::size_t before = metal.dispatchCount();
        auto targets = acquireTargets(2);
        auto again = metal.submit(makeRequest(), images, buffers,
                                  asBytes(makeParameters()),
                                  std::span<WritableLease>{targets});
        check(again.hasValue(), "再派发一次成功");
        // 比**增量**，不比绝对值：上面几段用例也派发过。
        check(metal.dispatchCount() == before + 1U, "派发计了一次");
        // 拓扑只由网格尺寸决定，尺寸没变就不该重传。每帧重传一次 8K 网格的
        // 顶点与索引是白付的带宽。
        check(metal.topologyUploadCount() == 1U,
              "尺寸不变时拓扑没有重传");
    }

    // ---- 走 StageExecutor：输出面由**Metal 自己的分配器**给 ----
    //
    // 这是 GPU 路径第一次真的走通执行器。在 `MetalDeviceServices` 之前，执行器
    // 只有一份 `DeviceResourceServices`，而唯一的实现是主机域的——于是这个
    // provider 拿到的会是一张主机内存的租约，它只能拒绝（上面"主机域的输入
    // 必须被拒绝"那一段就是这条规矩）。也就是说**新链上不存在能跑的 GPU 路径**，
    // 而它一直看不出来：所有执行器用例都只有主机域一台设备。
    {
        constexpr BackendDeviceID kMetalDevice{30};
        constexpr StageID kStage{1};

        DeviceCatalog catalog;
        DeviceDescriptor device;
        device.physical = PhysicalDeviceID{1};
        device.backend = kMetalDevice;
        device.name = context.deviceName();
        device.domains = {platforms::metal::kMetalDomain};
        check(catalog.add(device).hasValue(), "登记 Metal 设备");

        ProviderRegistry registry;
        auto shared = std::shared_ptr<Studio1211MetalCompute>(
            &metal, [](Studio1211MetalCompute*) {});
        check(registry
                  .add<ComputeProviding>("metal.studio1211", kMetalDevice,
                                         shared)
                  .hasValue(),
              "注册 Metal kernel");

        // **预算给 0（不限）。** 这一段问的是"输出从哪个域来"，不是预算；
        // 预算有自己的用例。
        auto services = std::make_shared<platforms::metal::MetalDeviceServices>(
            metalPool.value(), 0U);
        DeviceServicesSet servicesSet;
        check(servicesSet.add(kMetalDevice, services).hasValue(),
              "登记 Metal 的资源服务");

        PlannedStage planned;
        planned.stage = kStage;
        planned.name = "pano_rect on metal";
        planned.capability = capabilities::computeProviding;
        planned.provider = "metal.studio1211";
        planned.device = kMetalDevice;
        planned.domain = platforms::metal::kMetalDomain;
        planned.output = bgra8(kOutWidth, kOutHeight);
        planned.outputCount = 2U;
        planned.computeProbe = makeRequest();
        const ExecutionPlan plan{{planned}, {}, 0U};

        // 绑定只回答"输入是什么"，与上面直接派发用的是同一组输入。
        class Binding : public StageBinding {
        public:
            Binding(std::vector<ImageSurface> images,
                    std::vector<BufferSurface> buffers,
                    std::vector<std::byte> parameters)
                : images_(std::move(images)),
                  buffers_(std::move(buffers)),
                  parameters_(std::move(parameters)) {}
            Result<StageInputs> bind(const FrameSet&,
                                     const StageOutputs&) override {
                return StageInputs{images_, buffers_, parameters_};
            }

        private:
            std::vector<ImageSurface> images_;
            std::vector<BufferSurface> buffers_;
            std::vector<std::byte> parameters_;
        };
        // **参数对象要有名字。** `asBytes(makeParameters())` 里那个临时量在
        // 整个表达式结束时就没了，span 随之悬空——拷出来的是垃圾，而 kernel
        // 报的会是"参数块里的输出尺寸与请求不一致"，指向一个不存在的原因。
        const PanoRectKernelParameters parameters = makeParameters();
        const auto parameterBytes = asBytes(parameters);
        auto binding = std::make_shared<Binding>(
            images, buffers,
            std::vector<std::byte>{parameterBytes.begin(),
                                   parameterBytes.end()});

        StageExecutor executor{plan, registry, std::move(servicesSet)};
        check(executor.bindStage(kStage, binding).hasValue(), "绑定那一步");
        const FrameSet frames{FrameID{ClipID{1}, Epoch{1}, 1}, {}};
        auto ran = executor.run(frames);
        check(ran.hasValue(), "执行器跑通了 Metal 的 stage");
        if (!ran) {
            std::printf("  [调试] %s\n", ran.error().describe().c_str());
        } else {
            check(ran.value().size() == 2U, "两张 MRT 都交出来了");
            for (const ImageSurface& surface : ran.value()) {
                // **要点**：面在 Metal 域里，不在主机域。
                check(surface.domain() == platforms::metal::kMetalDomain,
                      "输出面在 Metal 域（不是主机域）");
            }
            // 与直接派发**逐位相同**。差一点就是走了另一条数值链，而那不会报错。
            std::vector<std::vector<std::uint8_t>> viaExecutor;
            for (const ImageSurface& surface : ran.value()) {
                viaExecutor.push_back({});
                std::vector<ResourceLease> one{surface.lease()};
                auto read = readBackAll(one);
                if (!read.empty()) viaExecutor.back() = std::move(read.front());
            }
            check(directPlanes.size() == 2U && viaExecutor.size() == 2U,
                  "两条路径的结果都读回来了");
            if (directPlanes.size() == 2U && viaExecutor.size() == 2U) {
                // 非空对照：两条路径都不是一片零，否则"相同"毫无意义。
                bool anyNonZero = false;
                for (std::uint8_t value : viaExecutor[0]) {
                    if (value != 0U) { anyNonZero = true; break; }
                }
                check(anyNonZero, "走执行器的结果里有渲染内容");
                check(viaExecutor[0] == directPlanes[0],
                      "走执行器与直接派发的 outputs[0] 逐位相同");
                check(viaExecutor[1] == directPlanes[1],
                      "走执行器与直接派发的 outputs[1] 逐位相同");
            }
        }
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过（%s）\n", context.deviceName().c_str());
    return 0;
}
