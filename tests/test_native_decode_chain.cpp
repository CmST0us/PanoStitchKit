// **端到端零拷贝**：MPP 解码 → DMA-BUF(AFBC) → GLES PanoRect。
//
// 这条链上的每一段之前都验过，但没有一次是**串起来**的，而串不起来的原因恰好在
// 两端各有一半：
//
//   * 产出侧：`MppVideoDecoding` 只接 hostP010，它的抬头写着为什么——「原生
//     DMA-BUF 输出要一个 DMA-BUF 资源域，还没有，先不摆空壳」；
//   * 消费侧：`Studio1211GlesCompute` 只收 `kGlesDomain`，于是协商方给出的那条
//     `dmabuf → gles` 的 `nativeShare` 边在 `ComputeProviding` 上用不上。
//
// 两半都补上之后，这个用例问的是**一个不能靠"跑出了图"回答的问题**：那一帧到底
// 有没有经过主机内存。三条证据：
//
//   1. 解出来的面落在 `kDmaBufDomain` 上，不是主机域；
//   2. AFBC 那一帧带着**非线性**的 `NativeLayoutToken`，而且**不声明**
//      `hostMappable`——按线性解读那块内存会得到一张错位的图；
//   3. GLES 适配的 `dmaBufImportCount()` 增长了，也就是真的做了 EGL 导入。
//
// 需要板子：MPP、EGL 的 DMA-BUF modifier 导入、以及 PANOSTITCHKIT_OSV_TEST_MATERIAL。
// 缺任一项返回 77。

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pano/containers/osv/demuxer.hpp"
#include "pano/interop/dmabuf/adopted.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/rockchip/video_decoding.hpp"
#include "pano/recipes/studio1211/gles_compute.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
namespace osv = pano::containers::osv;
namespace rk = pano::platforms::rockchip;
using pano::interop::dmabuf::AdoptedDmaBufTable;
using pano::interop::dmabuf::kDmaBufDomain;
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

constexpr std::uint32_t kMeshWidth = 24;
constexpr std::uint32_t kMeshHeight = 12;
constexpr std::uint32_t kOutWidth = 128;
constexpr std::uint32_t kOutHeight = 64;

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

Result<ImageSurface> makeMask(HostResourcePool& hostPool,
                             HostResourceAccess& hostAccess,
                             GlesResourcePool& glesPool,
                             GlesResourceAccess& glesAccess,
                             std::uint32_t width, std::uint32_t height,
                             std::uint8_t coverage) {
    const ImageDescriptor descriptor = maskDescriptor(width, height);
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < width; ++x) {
                row[x * 4U + 0U] = coverage;
                row[x * 4U + 1U] = coverage;
                row[x * 4U + 2U] = coverage;
                row[x * 4U + 3U] = 255U;
            }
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
            std::span<const std::byte>{
                raw, points.size() * sizeof(PanoMeshTexCoord)});
        !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return BufferSurface{descriptor, std::move(published).value()};
}

// 用 `MppVideoDecoding` 解出**两帧**，走的是 DMA-BUF 那条路。
//
// 走适配器而不是裸解码器：要验的正是那一层——`VideoDecoding` 的输出带租约、
// 落在某个资源域上，而裸解码器给的是 `shared_ptr`，没有这些。
bool decodeTwoNative(const char* path,
                     const std::shared_ptr<AdoptedDmaBufTable>& adoptions,
                     std::vector<DecodedPicture>& pictures) {
    auto opened = osv::Demuxer::open(path);
    if (!opened) return false;
    osv::Demuxer& demuxer = *opened.value();
    const auto stream = demuxer.info().cameraStreams[0];

    rk::MppVideoDecoderFactory factory{nullptr, adoptions};
    VideoDecoderRequest request;
    request.codec = "hevc";
    request.configuration = stream.hvcc;
    request.outputDomain = kDmaBufDomain;
    if (!factory.supports(request)) {
        std::printf("    工厂不接受 DMA-BUF 域的请求\n");
        return false;
    }
    auto decoder = factory.open(request);
    if (!decoder) {
        std::printf("    开解码器失败：%s\n",
                    decoder.error().describe().c_str());
        return false;
    }

    int fed = 0;
    while (pictures.size() < 2U && fed < 24) {
        auto packet = demuxer.readPacket();
        if (!packet || !packet.value().has_value()) break;
        const auto* video =
            std::get_if<osv::CameraVideoPacket>(&packet.value().value());
        if (video == nullptr || video->streamIndex != stream.streamIndex) {
            continue;
        }
        // `hevc::Sample` 与 `EncodedSample` 不是同一个类型——容器不认识执行协议。
        // 逐字段搬过去，而**不是**加一个隐式转换：那两个类型的字段集会各自演化。
        EncodedSample sample;
        sample.data = video->sample.data;
        sample.presentationTime = video->sample.presentationTime;
        sample.decodeTime = video->sample.decodeTime;
        sample.duration = video->sample.duration;
        sample.keyframe = video->sample.keyframe;
        auto submitted = decoder.value()->submit(std::move(sample));
        if (!submitted) {
            std::printf("    submit 失败：%s\n",
                        submitted.error().describe().c_str());
            return false;
        }
        ++fed;
        for (;;) {
            DecodedPicture picture;
            auto outcome = decoder.value()->receive(&picture);
            if (!outcome) {
                std::printf("    receive 失败：%s\n",
                            outcome.error().describe().c_str());
                return false;
            }
            if (outcome.value() == ReceiveOutcome::produced) {
                pictures.push_back(std::move(picture));
                continue;
            }
            // formatChanged 时那一帧留在队列里，再取一次就拿到了。
            if (outcome.value() == ReceiveOutcome::formatChanged) continue;
            break;
        }
    }
    return pictures.size() >= 2U;
}

}  // namespace

int main() {
    std::printf("端到端零拷贝：MPP → DMA-BUF(AFBC) → GLES PanoRect\n");

    const char* material = std::getenv("PANOSTITCHKIT_OSV_TEST_MATERIAL");
    if (material == nullptr || *material == '\0') {
        std::printf("\n没有设置 PANOSTITCHKIT_OSV_TEST_MATERIAL，跳过。\n");
        return 77;
    }
    if (!rk::mppAvailable()) {
        std::printf("\n这台机器上没有 MPP，跳过。\n");
        return 77;
    }
    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("\n没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        return 77;
    }
    const auto support = platforms::gles::queryDmaBufImportSupport(context);
    if (!support.basicImport || !support.modifiers) {
        // AFBC 要 modifier 扩展。**不能退化成线性**——那会得到一张错位的图。
        std::printf("\nEGL 没有 DMA-BUF modifier 导入，AFBC 这条路不可用，跳过。\n");
        return 77;
    }
    std::printf("  渲染器：%s\n", context.deviceInfo().renderer.c_str());

    auto adoptions = AdoptedDmaBufTable::create();
    std::vector<DecodedPicture> pictures;
    if (!decodeTwoNative(material, adoptions, pictures)) {
        check(false, "解出两帧 DMA-BUF 输出");
        return 1;
    }
    check(pictures.size() >= 2U, "解出了两帧");
    check(adoptions->adoptionCount() >= 2U, "收养表登记了这两帧");

    // ---- 证据一：面在 DMA-BUF 域上 ----
    for (const DecodedPicture& picture : pictures) {
        check(picture.image.domain() == kDmaBufDomain,
              "解出来的面在 DMA-BUF 域上（不是主机域）");
    }

    // ---- 证据二：AFBC 带非线性布局，且不声明 hostMappable ----
    {
        const ResourceDescriptor& resource =
            pictures[0].image.lease().descriptor();
        check(!resource.layout.linear(),
              "AFBC 那一帧带着非线性的 NativeLayoutToken");
        std::printf("  布局：%s\n", resource.layout.describe().c_str());
        // 这一位不是"方便与否"，是"读出来对不对"：按线性解读一块 AFBC 会得到
        // 一张错位的图。
        check(!contains(resource.access, Access::hostMappable),
              "AFBC 不声明 hostMappable");
        check(contains(resource.access, Access::exportable),
              "它可导出（跨域共享正是它存在的理由）");
        // 两帧是**两块**缓冲：给同一个 AllocationID 会让按分配身份缓存的导入
        // 交出上一帧的纹理。
        check(pictures[0].image.lease().descriptor().allocation.value() !=
                  pictures[1].image.lease().descriptor().allocation.value(),
              "两帧各有自己的 AllocationID");
    }

    // ---- 证据三：GLES 真的做了 EGL 导入 ----
    auto glesPool = GlesResourcePool::create(context.api());
    check(glesPool.hasValue(), "建 GLES 资源池");
    if (!glesPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess glesAccess{glesPool.value(), hostAccess};

    const std::uint32_t eyeWidth = pictures[0].image.descriptor().width;
    const std::uint32_t eyeHeight = pictures[0].image.descriptor().height;
    std::printf("  眼睛尺寸：%ux%u\n", eyeWidth, eyeHeight);

    auto masterMask = makeMask(*hostPool, *hostAccess, *glesPool.value(),
                               glesAccess, eyeWidth, eyeHeight, 255U);
    auto slaveMask = makeMask(*hostPool, *hostAccess, *glesPool.value(),
                              glesAccess, eyeWidth, eyeHeight, 144U);
    auto masterMesh = makeMesh(*glesPool.value(), glesAccess, false);
    auto slaveMesh = makeMesh(*glesPool.value(), glesAccess, true);
    check(masterMask.hasValue() && slaveMask.hasValue() &&
              masterMesh.hasValue() && slaveMesh.hasValue(),
          "遮罩与网格建起来了");
    if (!masterMask || !slaveMask || !masterMesh || !slaveMesh) return 1;

    // **收养表就是那个 `ImageSource`。** 适配层不需要知道这些缓冲是谁分配的
    // ——它们根本不是分配来的，是解码器的。
    Studio1211GlesCompute gles{context, glesPool.value(), adoptions};

    ComputeRequest request;
    request.kernel = kPanoRectKernel;
    request.imageInputCount = 4;
    request.bufferInputCount = 2;
    request.output = bgra8(kOutWidth, kOutHeight);
    request.outputCount = 2;
    request.parameterBytes = sizeof(PanoRectKernelParameters);

    PanoRectKernelParameters params;
    params.outputWidth = kOutWidth;
    params.outputHeight = kOutHeight;
    params.meshWidth = kMeshWidth;
    params.meshHeight = kMeshHeight;
    params.slaveRowBegin = 0;
    params.slaveRowEnd = kMeshHeight * 65U / 100U;
    params.masterRowBegin = kMeshHeight * 35U / 100U;
    params.masterRowEnd = kMeshHeight;
    std::vector<std::byte> bytes(sizeof(params));
    std::memcpy(bytes.data(), &params, sizeof(params));

    // **不是 const**：下面要清掉它来验租约释放，而 `const_cast` 会让"谁持有这
    // 两个面"这件事从代码里消失。
    std::vector<ImageSurface> images{pictures[0].image, pictures[1].image,
                                    masterMask.value(), slaveMask.value()};
    const std::vector<BufferSurface> buffers{masterMesh.value(),
                                             slaveMesh.value()};
    auto first = glesPool.value()->acquireImage(request.output);
    auto second = glesPool.value()->acquireImage(request.output);
    check(first.hasValue() && second.hasValue(), "申请两张输出纹理");
    if (!first || !second) return 1;
    WritableLease targets[2];
    targets[0] = std::move(first).value();
    targets[1] = std::move(second).value();
    auto produced =
        gles.submit(request, images, buffers, bytes, std::span{targets, 2});
    if (!produced) {
        check(false, "适配层失败：" + produced.error().describe());
        return 1;
    }
    // **这一条是"零拷贝真的发生了"的证据。** 只断言"跑出了图"的话，一条悄悄经过
    // 主机内存的路同样跑得出图。
    check(gles.dmaBufImportCount() == 2U, "两眼各做了一次 EGL 导入");
    check(produced.value().size() == 2U, "拿回两张 MRT");

    // 输出里真的有东西，而且两张不同。
    std::vector<std::vector<std::uint8_t>> planes;
    for (const ResourceLease& lease : produced.value()) {
        const ImageSurface surface{request.output, lease};
        auto landing = hostPool->acquireImage(request.output);
        if (!landing) break;
        auto landed = glesAccess.copyToHost(surface, request.output,
                                            std::move(landing).value());
        if (!landed) break;
        const ImageSurface onHost{request.output, std::move(landed).value()};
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
    }

    // ---- 所有持有者都放手之后，收养表松手 ----
    //
    // 那块缓冲不是我们的。留着登记等于把解码器的缓冲钉住不放。
    //
    // **两个持有者都要放手**：`pictures` 与 `images`（后者复制了那两个
    // `ImageSurface`）。只清一个的话租约还在，登记当然也还在——那不是缺陷。
    check(adoptions->liveCount() >= 2U, "两帧的登记都还在");
    pictures.clear();
    check(adoptions->liveCount() >= 2U,
          "只清掉 pictures 时登记仍在（images 还持有那两个面）");
    images.clear();
    check(adoptions->liveCount() == 0U, "所有持有者放手之后登记被删掉");
    // 导入缓存自己 dup 了一份 fd（`retainAllocation`），所以它**不**拖住收养表
    // ——那正是那个选项存在的理由。
    check(gles.dmaBufImportCount() == 2U, "导入计数不受租约释放影响");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
