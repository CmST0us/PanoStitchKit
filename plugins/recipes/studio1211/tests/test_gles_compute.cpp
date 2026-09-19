// 同一个 kernel 契约，第三个后端。
//
// 钉的是"契约是不是契约"，不是 GLES 渲染得对不对（那由
// `sdk.migration_gles_pano_rect` 的逐位对照管着）：
//
//   * 三个实现对同一批请求给出**逐条相同**的 supports() 判断；
//   * 所有输入都必须已经在 GLES 域上——kernel 里不做跨域搬运；
//   * 遮罩的判据与另外两个后端逐条相同（含 transfer 必须显式）；
//   * 网格拓扑只在尺寸变化时重建；
//   * 输出里真的有东西，而且 outputs[0]/[1] 的顺序与另外两个后端一致。
//
// 没有 EGL/GLES 的机器上返回 77（ctest 记为 Skipped）。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platform/catalog.hpp"
#include "pano/platforms/gles/device_services.hpp"
#include "pano/recipes/studio1211/gles_compute.hpp"
#include "pano/runtime/stage_executor.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::gles::GlesContext;
using pano::platforms::gles::GlesResourceAccess;
using pano::platforms::gles::GlesResourcePool;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t kSourceSize = 32;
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

// 在主机上造图再**显式上传**到 GLES 域。上传是可计量的一步，不是 kernel 的
// 副作用。
Result<ImageSurface> upload(HostResourcePool& hostPool,
                            HostResourceAccess& hostAccess,
                            GlesResourcePool& glesPool,
                            GlesResourceAccess& glesAccess,
                            const ImageDescriptor& descriptor,
                            const std::function<void(std::uint8_t*, std::uint32_t,
                                                     std::uint32_t)>& fill) {
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            fill(plane.value().data + y * plane.value().rowStride, y,
                 descriptor.width);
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
            std::span<const std::byte>{raw, points.size() *
                                                sizeof(PanoMeshTexCoord)});
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

// 三个实现必须对同一批请求给出逐条相同的判断。
void testSupportsAgrees(Studio1211GlesCompute& gles,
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
        const bool onGles = gles.supports(item.request);
        const bool onHost = host.supports(item.request);
        anyAccepted = anyAccepted || onGles;
        anyRefused = anyRefused || !onGles;
        check(onGles == onHost,
              std::string{"GLES 与 host 对「"} + item.name + "」判断一致");
    }
    // 非空性守卫：既要有被接受的也要有被拒绝的，否则"判断一致"可以由
    // "两边都恒真/恒假"意外满足。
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
    check(gles.supports(accepted), "GLES 认全局旋转");
    check(host.supports(accepted), "host 也认全局旋转");
    accepted.output = bgra8(kOutWidth, kOutHeight);
    check(!gles.supports(accepted), "GLES 不认 BGRA8 的全局旋转");
}

}  // namespace

int main(int argc, char**) {
    const bool resize = argc > 1;
    if (resize) kSourceSize = 512;
    std::printf("同一个 kernel 契约，第三个后端\n");

    // 网格拓扑的校验是纯函数，没有 GLES 的机器上照样该跑。
    //
    // **越界索引在驱动里是未定义行为**——有的驱动读到垃圾，有的直接掉设备，
    // 都不会报错。正常路径上的拓扑来自 `buildPanoRectCpuGrid`，永远是对的，
    // 所以这条检查只能这样直接验。
    {
        const std::vector<float> positions(2U * 2U * 4U, 0.0F);
        std::vector<std::uint32_t> good{0U, 1U, 2U, 3U};
        pano::platforms::gles::GlesMeshSlot::MeshTopology topology;
        topology.width = 2;
        topology.height = 2;
        topology.positions = positions;
        topology.indices = good;
        check(topology.validate().hasValue(), "合法拓扑通过校验");

        std::vector<std::uint32_t> outOfRange{0U, 1U, 2U, 4U};
        topology.indices = outOfRange;
        auto refused = topology.validate();
        check(!refused, "索引超出顶点数量被拒绝");
        if (!refused) {
            check(refused.error().code() == ErrorCode::outOfBounds,
                  "理由是越界");
        }

        topology.indices = good;
        topology.width = 1;
        check(!topology.validate(), "1×2 的网格被拒绝（至少要 2×2）");
        topology.width = 2;
        topology.positions = std::span<const float>{positions.data(), 4U};
        check(!topology.validate(), "顶点数量与网格尺寸不符被拒绝");
    }

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("\n这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        return failures == 0 ? 77 : 1;
    }

    auto glesPool = GlesResourcePool::create(context.api());
    check(glesPool.hasValue(), "建 GLES 资源池");
    if (!glesPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess glesAccess{glesPool.value(), hostAccess};

    Studio1211GlesCompute gles{context, glesPool.value(), nullptr, resize ? 256U : 0U};
    Studio1211HostCompute host{hostAccess, domains::host};
    testSupportsAgrees(gles, host);

    const auto eyeFill = [](float level) {
        return [level](std::uint8_t* row, std::uint32_t, std::uint32_t width) {
            auto* samples = reinterpret_cast<std::uint16_t*>(row);
            for (std::uint32_t x = 0; x < width; ++x) {
                const float shade = level *
                    (0.4F + 0.6F * static_cast<float>(x) /
                                static_cast<float>(width));
                samples[x * 4U + 0U] = toHalf(shade);
                samples[x * 4U + 1U] = toHalf(shade);
                samples[x * 4U + 2U] = toHalf(shade);
                samples[x * 4U + 3U] = toHalf(1.0F);
            }
        };
    };
    const auto maskFill = [](std::uint8_t coverage) {
        return [coverage](std::uint8_t* row, std::uint32_t,
                          std::uint32_t width) {
            // 只有通道 0 是遮罩值，其余刻意填别的——读错通道要显出来。
            for (std::uint32_t x = 0; x < width; ++x) {
                row[x * 4U + 0U] = coverage;
                row[x * 4U + 1U] = static_cast<std::uint8_t>(255U - coverage);
                row[x * 4U + 2U] = static_cast<std::uint8_t>(coverage / 2U);
                row[x * 4U + 3U] = 255U;
            }
        };
    };

    auto master = upload(*hostPool, *hostAccess, *glesPool.value(), glesAccess,
                         rgba16Float(kSourceSize, kSourceSize), eyeFill(0.25F));
    auto slave = upload(*hostPool, *hostAccess, *glesPool.value(), glesAccess,
                        rgba16Float(kSourceSize, kSourceSize), eyeFill(0.85F));
    auto masterMask =
        upload(*hostPool, *hostAccess, *glesPool.value(), glesAccess,
               maskDescriptor(kSourceSize, kSourceSize, true), maskFill(255U));
    auto slaveMask =
        upload(*hostPool, *hostAccess, *glesPool.value(), glesAccess,
               maskDescriptor(kSourceSize, kSourceSize, true), maskFill(144U));
    auto masterMesh = makeMesh(*glesPool.value(), glesAccess, false);
    auto slaveMesh = makeMesh(*glesPool.value(), glesAccess, true);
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
            auto target =
                glesPool.value()->acquireImage(bgra8(kOutWidth, kOutHeight));
            if (target) targets.push_back(std::move(target).value());
        }
        return targets;
    };

    // GL 纹理只能显式回读。提成 lambda 是为了让下面"走执行器"那一段用**同一条**
    // 回读路径：两条派发路径的结果要逐位比，回读方式不同就比不出派发的差别。
    auto readBackAll = [&](const std::vector<ResourceLease>& leases) {
        std::vector<std::vector<std::uint8_t>> read;
        for (const ResourceLease& lease : leases) {
            const ImageSurface surface{bgra8(kOutWidth, kOutHeight), lease};
            auto landing = hostPool->acquireImage(bgra8(kOutWidth, kOutHeight));
            if (!landing) break;
            auto landed = glesAccess.copyToHost(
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
            read.push_back(std::move(pixels));
        }
        return read;
    };

    // ---- 主机域的输入必须被拒绝 ----
    {
        auto hostEye =
            hostPool->acquireImage(rgba16Float(kSourceSize, kSourceSize));
        if (hostEye) {
            auto published = std::move(hostEye).value().publish(Completion{});
            if (published) {
                const ImageSurface onHost{rgba16Float(kSourceSize, kSourceSize),
                                          std::move(published).value()};
                const std::vector<ImageSurface> mixed{
                    onHost, slave.value(), masterMask.value(),
                    slaveMask.value()};
                auto targets = acquireTargets(2);
                auto refused = gles.submit(makeRequest(), mixed, buffers,
                                           asBytes(makeParameters()),
                                           std::span<WritableLease>{targets});
                check(!refused, "主机域的输入被拒绝");
                if (!refused) {
                    check(refused.error().code() ==
                              ErrorCode::incompatibleSurface,
                          "理由是面不兼容（跨域），不是查不到");
                }
            }
        }
    }

    // ---- 编码方式未标明的遮罩要被拒绝 ----
    {
        ImageDescriptor vague = maskDescriptor(kSourceSize, kSourceSize, true);
        vague.color.transfer = ColorSpec::Transfer::unspecified;
        auto lease = glesPool.value()->acquireImage(vague);
        if (lease) {
            auto published = std::move(lease).value().publish(Completion{});
            if (published) {
                const ImageSurface vagueMask{vague,
                                             std::move(published).value()};
                const std::vector<ImageSurface> unclear{
                    master.value(), slave.value(), vagueMask,
                    slaveMask.value()};
                auto targets = acquireTargets(2);
                check(!gles.submit(makeRequest(), unclear, buffers,
                                   asBytes(makeParameters()),
                                   std::span<WritableLease>{targets}),
                      "编码方式未标明的遮罩被拒绝");
            }
        }
    }

    // ---- 真派发 ----
    std::vector<std::vector<std::uint8_t>> planes;
    {
        auto targets = acquireTargets(2);
        check(targets.size() == 2U, "申请两张 GLES 输出纹理");
        auto published = gles.submit(makeRequest(), images, buffers,
                                     asBytes(makeParameters()),
                                     std::span<WritableLease>{targets});
        check(published.hasValue(), "GLES 派发成功");
        if (!published) {
            std::printf("  [调试] %s\n", published.error().message().c_str());
        }
        if (published) {
            check(published.value().size() == 2U, "拿回两张");
            check(gles.dispatchCount() == 1U, "派发计了一次");

            planes = readBackAll(published.value());
            check(planes.size() == 2U, "两张都回读成功");
        }
    }

    if (planes.size() == 2U) {
        bool anyNonZero = false;
        for (std::uint8_t value : planes[0]) {
            if (value != 0U) { anyNonZero = true; break; }
        }
        check(anyNonZero, "outputs[0] 里有渲染结果");
        check(planes[0] != planes[1], "两张 MRT 内容不同");

        // 与另外两个后端同样的判据。
        // **注意通道序**：GLES 的回读走 GL_RGBA，而描述符说的是 BGRA——
        // 通道顺序由调用方负责（见 resource_access.cpp 的注释），所以这里
        // 取的下标是 R 在前。
        std::uint64_t lowerLevel = 0;
        std::uint64_t upperLevel = 0;
        std::uint64_t lowerAlpha = 0;
        std::uint64_t upperAlpha = 0;
        for (std::size_t i = 0; i < planes[0].size(); i += 4U) {
            lowerLevel += planes[0][i];
            upperLevel += planes[1][i];
            lowerAlpha += planes[0][i + 3U];
            upperAlpha += planes[1][i + 3U];
        }
        check(lowerLevel < upperLevel,
              "outputs[0] 比 outputs[1] 暗（[0]=master(0.25)、[1]=slave(0.85)）");
        check(lowerAlpha > upperAlpha,
              "outputs[0] 的 alpha 高于 outputs[1]（遮罩 255 vs 144，没接反）");

        auto gradient = [&](const std::vector<std::uint8_t>& pixels) {
            std::int64_t left = 0;
            std::int64_t right = 0;
            for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                const std::size_t row =
                    static_cast<std::size_t>(y) * kOutWidth * 4U;
                left += pixels[row + 1U * 4U];
                right += pixels[row + (kOutWidth - 2U) * 4U];
            }
            return right - left;
        };
        check(gradient(planes[0]) > 0,
              "outputs[0] 横向递增（master 网格的 u 随 x 递增）");
        check(gradient(planes[1]) < 0,
              "outputs[1] 横向递减（slave 网格的 u 随 x 递减）");
    }

    // ---- 换一对 UV 缓冲：必须真的重绑 ----
    //
    // VAO 记的是"调用 glVertexAttribPointer 那一刻绑着的缓冲"。第二帧给的是
    // 另一个分配，不重绑就会继续画上一帧的 UV，而且不会有任何地方报错。
    // **用同一对缓冲再派发一次是验不出这一条的**——那正是第一版的写法。
    {
        auto swappedMaster = makeMesh(*glesPool.value(), glesAccess, true);
        auto swappedSlave = makeMesh(*glesPool.value(), glesAccess, false);
        check(swappedMaster.hasValue() && swappedSlave.hasValue(),
              "建出方向对调的一对 UV 缓冲");
        if (swappedMaster && swappedSlave && planes.size() == 2U) {
            const std::vector<BufferSurface> swapped{swappedMaster.value(),
                                                     swappedSlave.value()};
            const std::uint64_t generationBefore = gles.topologyGeneration();
            const std::size_t buildsBefore = gles.topologyBuildCount();
            auto targets = acquireTargets(2);
            auto again = gles.submit(makeRequest(), images, swapped,
                                     asBytes(makeParameters()),
                                     std::span<WritableLease>{targets});
            check(again.hasValue(), "换一对 UV 缓冲后派发成功");
            // 拓扑只由网格尺寸决定；尺寸没变，VAO 与 CPU 侧都不该重来。
            check(gles.topologyGeneration() == generationBefore,
                  "尺寸不变时 VAO 没有重建");
            check(gles.topologyBuildCount() == buildsBefore,
                  "尺寸不变时 CPU 侧的拓扑也没有重算");

            if (again && again.value().size() == 2U) {
                const ImageSurface surface{bgra8(kOutWidth, kOutHeight),
                                           again.value()[0]};
                auto landing =
                    hostPool->acquireImage(bgra8(kOutWidth, kOutHeight));
                if (landing) {
                    auto landed = glesAccess.copyToHost(
                        surface, bgra8(kOutWidth, kOutHeight),
                        std::move(landing).value());
                    if (landed) {
                        const ImageSurface onHost{bgra8(kOutWidth, kOutHeight),
                                                  std::move(landed).value()};
                        auto view = hostAccess->mapRead(onHost);
                        if (view) {
                            auto plane = view.value()->plane(0U);
                            std::int64_t left = 0;
                            std::int64_t right = 0;
                            if (plane) {
                                for (std::uint32_t y = 0; y < kOutHeight; ++y) {
                                    const std::uint8_t* row =
                                        plane.value().data +
                                        y * plane.value().rowStride;
                                    left += row[1U * 4U];
                                    right += row[(kOutWidth - 2U) * 4U];
                                }
                            }
                            // master 位上现在是**反向**的 UV，所以 outputs[0]
                            // 的横向梯度必须翻过来。不重绑的话它仍然递增。
                            check(right - left < 0,
                                  "换了 UV 缓冲后 outputs[0] 的梯度翻过来了"
                                  "（attribute 真的重绑了）");
                        }
                    }
                }
            }
        }
    }

    // ---- 走 StageExecutor：输出面由**GLES 自己的分配器**给 ----
    //
    // 板子上的 GPU 路径第一次真的走通执行器。在 `GlesDeviceServices` 之前，
    // 执行器只有一份 `DeviceResourceServices`，唯一的实现是主机域的——这个
    // provider 拿到的会是一张主机内存的租约，只能拒绝。也就是说新链上不存在
    // 能跑的 GPU 路径，而它一直看不出来：所有执行器用例都只有主机域一台设备。
    {
        constexpr BackendDeviceID kGlesDevice{31};
        constexpr StageID kStage{1};

        DeviceCatalog catalog;
        DeviceDescriptor device;
        device.physical = PhysicalDeviceID{1};
        device.backend = kGlesDevice;
        device.name = context.deviceInfo().renderer;
        device.domains = {platforms::gles::kGlesDomain};
        check(catalog.add(device).hasValue(), "登记 GLES 设备");

        ProviderRegistry registry;
        auto shared = std::shared_ptr<Studio1211GlesCompute>(
            &gles, [](Studio1211GlesCompute*) {});
        check(registry
                  .add<ComputeProviding>("gles.studio1211", kGlesDevice, shared)
                  .hasValue(),
              "注册 GLES kernel");

        auto services = std::make_shared<platforms::gles::GlesDeviceServices>(
            context.api(), glesPool.value(), 0U);
        DeviceServicesSet servicesSet;
        check(servicesSet.add(kGlesDevice, services).hasValue(),
              "登记 GLES 的资源服务");

        PlannedStage planned;
        planned.stage = kStage;
        planned.name = "pano_rect on gles";
        planned.capability = capabilities::computeProviding;
        planned.provider = "gles.studio1211";
        planned.device = kGlesDevice;
        planned.domain = platforms::gles::kGlesDomain;
        planned.output = bgra8(kOutWidth, kOutHeight);
        planned.outputCount = 2U;
        planned.computeProbe = makeRequest();
        const ExecutionPlan plan{{planned}, {}, 0U};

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
        // **参数对象要有名字**：`asBytes(makeParameters())` 里的临时量在表达式
        // 结束时就没了，span 随之悬空。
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
        check(ran.hasValue(), "执行器跑通了 GLES 的 stage");
        if (!ran) {
            std::printf("  [调试] %s\n", ran.error().describe().c_str());
        } else {
            check(ran.value().size() == 2U, "两张 MRT 都交出来了");
            for (const ImageSurface& surface : ran.value()) {
                check(surface.domain() == platforms::gles::kGlesDomain,
                      "输出面在 GLES 域（不是主机域）");
            }
            std::vector<std::vector<std::uint8_t>> viaExecutor;
            for (const ImageSurface& surface : ran.value()) {
                std::vector<ResourceLease> one{surface.lease()};
                auto read = readBackAll(one);
                viaExecutor.push_back(read.empty() ? std::vector<std::uint8_t>{}
                                                   : std::move(read.front()));
            }
            check(planes.size() == 2U && viaExecutor.size() == 2U,
                  "两条路径的结果都读回来了");
            if (planes.size() == 2U && viaExecutor.size() == 2U) {
                bool anyNonZero = false;
                for (std::uint8_t value : viaExecutor[0]) {
                    if (value != 0U) { anyNonZero = true; break; }
                }
                check(anyNonZero, "走执行器的结果里有渲染内容");
                check(viaExecutor[0] == planes[0],
                      "走执行器与直接派发的 outputs[0] 逐位相同");
                check(viaExecutor[1] == planes[1],
                      "走执行器与直接派发的 outputs[1] 逐位相同");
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
