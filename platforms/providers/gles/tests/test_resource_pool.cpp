// GLES 资源域的契约。
//
// 三个资源域凑齐了三种可映射性组合，而这个域是最严格的那个：
//
//   | | host | Metal | GLES |
//   | 纹理可映射 | 是 | 否 | 否 |
//   | 缓冲可映射 | 是 | 是 | **否** |
//
// GL 对象是句柄不是地址：纹理只能 `glReadPixels` / `glTexSubImage2D`，而这个
// provider 的入口表里没有 `glMapBufferRange`。所以四个映射入口全部如实拒绝，
// 读写一律走显式传输。`interop.hpp` 把图像与缓冲的可映射性分开声明，理由正是
// 上面这三列都真实存在——合并成一个 bool 的话中间那一列没法表达。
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

namespace {

using namespace pano;
using namespace pano::platforms::gles;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

ImageDescriptor rgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

void testLeaseLifecycle(const GlApi& api) {
    auto pool = GlesResourcePool::create(api);
    check(pool.hasValue(), "建 GLES 资源池");
    if (!pool) return;
    auto& gles = pool.value();

    check(gles->liveAllocationCount() == 0U, "初始没有在用分配");
    ResourceDescriptor stale;
    {
        auto lease = gles->acquireImage(rgba8(32, 16));
        check(lease.hasValue(), "申请一张纹理的写租约");
        if (!lease) return;
        const Access access = lease.value().descriptor().access;
        check(contains(access, Access::renderTarget),
              "纹理声明了 renderTarget");
        // **这个域里什么都不可映射。**
        check(!contains(access, Access::hostMappable),
              "纹理没有声明 hostMappable");
        check(lease.value().descriptor().domain == kGlesDomain, "域是 GLES 域");
        check(gles->textureFor(lease.value().descriptor()).hasValue(),
              "拿得到原生句柄");
        stale = lease.value().descriptor();
        check(gles->liveAllocationCount() == 1U, "有一个在用分配");
    }
    // 写租约被丢弃（没有 publish）也要回池。
    check(gles->liveAllocationCount() == 0U, "丢弃写租约后不再在用");
    check(gles->freeBlockCount() == 1U, "回到了空闲块");

    auto reused = gles->acquireImage(rgba8(32, 16));
    check(reused.hasValue(), "复用同样描述的纹理");
    if (reused) {
        check(reused.value().descriptor().allocation == stale.allocation,
              "复用的是同一个 AllocationID");
        check(reused.value().descriptor().generation != stale.generation,
              "复用推进了 generation");
        check(!gles->textureFor(stale), "用旧代次取句柄被拒绝");
    }

    // 尺寸不同就不复用：更大的纹理不能当小的用。**先确认手里真有一张空闲的**，
    // 否则"没有复用"这条恒真。
    reused = Result<WritableLease>{WritableLease{}};
    check(gles->freeBlockCount() == 1U, "确实有一张空闲的 32x16 可供误用");
    const std::size_t freeBefore = gles->freeBlockCount();
    auto smaller = gles->acquireImage(rgba8(8, 8));
    check(smaller.hasValue(), "分配一张更小的纹理");
    check(gles->freeBlockCount() == freeBefore, "没有复用尺寸不同的空闲纹理");

    // 缓冲与纹理不互相复用。
    BufferDescriptor buffer;
    buffer.byteSize = 32ULL * 16ULL * 4ULL;  // 与上面那张纹理字节数相同
    buffer.elementStride = 8;
    auto bufferLease = gles->acquireBuffer(buffer);
    check(bufferLease.hasValue(), "分配一块缓冲");
    if (bufferLease) {
        check(!contains(bufferLease.value().descriptor().access,
                        Access::hostMappable),
              "缓冲也没有声明 hostMappable（没有 glMapBufferRange）");
        check(gles->bufferFor(bufferLease.value().descriptor()).hasValue(),
              "拿得到缓冲句柄");
        check(!gles->textureFor(bufferLease.value().descriptor()),
              "缓冲的描述符取不到纹理");
    }

    // CPST 的逐列补偿表：一行高的 float32，四通道与**两通道**都要能分配。
    // 两种分开列的理由在池里写着：按四通道分配一张两通道的表，宽度对得上而每行
    // 多读一倍，采出来的是相邻列的值，不报错。
    {
        ImageDescriptor wide = rgba8(128, 1);
        wide.sample = SampleType::float32;
        wide.bitsPerSample = 32;
        check(gles->acquireImage(wide).hasValue(), "四通道 float32 的表能分配");

        ImageDescriptor narrow = wide;
        narrow.channels = ChannelOrder::rg;
        narrow.hasAlpha = false;
        check(gles->acquireImage(narrow).hasValue(), "两通道 float32 的表能分配");
    }

    // 不认识的内部格式如实拒绝。**换一个真的不在表里的**：float32 四通道曾经在
    // 这里当"不认识"的例子用，而 CPST 的补偿表恰好就是那个形状，加进表之后这条
    // 断言就成了空的。
    ImageDescriptor exotic = rgba8(8, 8);
    exotic.sample = SampleType::unorm16;
    exotic.bitsPerSample = 16;
    check(!gles->acquireImage(exotic), "不认识的内部格式被拒绝");
}

void testNothingIsMappable(const GlApi& api) {
    auto pool = GlesResourcePool::create(api);
    if (!pool) return;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess access{pool.value(), hostAccess};

    auto imageLease = pool.value()->acquireImage(rgba8(16, 8));
    BufferDescriptor bufferDescriptor;
    bufferDescriptor.byteSize = 64;
    bufferDescriptor.elementStride = 4;
    auto bufferLease = pool.value()->acquireBuffer(bufferDescriptor);
    check(imageLease.hasValue() && bufferLease.hasValue(), "申请两样资源");
    if (!imageLease || !bufferLease) return;

    auto writable = access.mapOutput(imageLease.value(), rgba8(16, 8));
    check(!writable, "纹理的写映射被拒绝");
    if (!writable) {
        check(writable.error().code() == ErrorCode::unsupported,
              "理由是不支持，不是尚未就绪");
    }
    auto writableBuffer =
        access.mapOutputBuffer(bufferLease.value(), bufferDescriptor);
    check(!writableBuffer, "缓冲的写映射也被拒绝（这一条是 GLES 独有的）");
    if (!writableBuffer) {
        check(writableBuffer.error().code() == ErrorCode::unsupported,
              "理由同样是不支持");
    }

    auto publishedImage = std::move(imageLease).value().publish(Completion{});
    auto publishedBuffer = std::move(bufferLease).value().publish(Completion{});
    if (publishedImage) {
        const ImageSurface surface{rgba8(16, 8),
                                   std::move(publishedImage).value()};
        check(!access.mapRead(surface), "纹理的读映射被拒绝");
    }
    if (publishedBuffer) {
        const BufferSurface surface{bufferDescriptor,
                                    std::move(publishedBuffer).value()};
        check(!access.mapReadBuffer(surface), "缓冲的读映射被拒绝");
    }
}

void testExplicitTransferRoundTrip(const GlApi& api) {
    auto pool = GlesResourcePool::create(api);
    if (!pool) return;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess access{pool.value(), hostAccess};

    const ImageDescriptor descriptor = rgba8(16, 8);

    // 逐像素不同的源。整幅常数会让"搬过去的是不是这一块"无法观测，
    // 行错位也看不出来。
    auto sourceLease = hostPool->acquireImage(descriptor);
    if (!sourceLease) return;
    {
        auto view = hostAccess->mapOutput(sourceLease.value(), descriptor);
        if (!view) return;
        auto plane = view.value()->plane(0U);
        if (!plane) return;
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < descriptor.width; ++x) {
                row[x * 4U + 0U] = static_cast<std::uint8_t>(x * 8U + 1U);
                row[x * 4U + 1U] = static_cast<std::uint8_t>(y * 16U + 2U);
                row[x * 4U + 2U] = static_cast<std::uint8_t>(x + y * 3U);
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto sourcePublished = std::move(sourceLease).value().publish(Completion{});
    if (!sourcePublished) return;
    const ImageSurface hostSource{descriptor,
                                  std::move(sourcePublished).value()};

    auto deviceLease = pool.value()->acquireImage(descriptor);
    if (!deviceLease) return;
    check(access.hostTransferCount() == 0U, "传输前计数为零");
    auto uploaded =
        access.uploadFromHost(hostSource, deviceLease.value(), descriptor);
    check(uploaded.hasValue(), "上传成功");
    if (!uploaded) {
        std::printf("  [调试] %s\n", uploaded.error().message().c_str());
        return;
    }
    check(access.hostTransferCount() == 1U, "上传计了一次");

    auto devicePublished = std::move(deviceLease).value().publish(Completion{});
    if (!devicePublished) return;
    const ImageSurface deviceSurface{descriptor,
                                     std::move(devicePublished).value()};

    auto landingLease = hostPool->acquireImage(descriptor);
    if (!landingLease) return;
    auto landed = access.copyToHost(deviceSurface, descriptor,
                                    std::move(landingLease).value());
    check(landed.hasValue(), "回读成功");
    if (!landed) {
        std::printf("  [调试] %s\n", landed.error().message().c_str());
        return;
    }
    check(access.hostTransferCount() == 2U, "回读也计一次");
    check(access.hostTransferBytes() == 16ULL * 8ULL * 4ULL * 2ULL,
          "两次传输的字节数都记对了");

    const ImageSurface landedSurface{descriptor, std::move(landed).value()};
    auto originalView = hostAccess->mapRead(hostSource);
    auto landedView = hostAccess->mapRead(landedSurface);
    if (originalView && landedView) {
        auto a = originalView.value()->plane(0U);
        auto b = landedView.value()->plane(0U);
        bool identical = a.hasValue() && b.hasValue();
        if (identical) {
            const std::size_t rowBytes =
                static_cast<std::size_t>(descriptor.width) * 4U;
            for (std::uint32_t y = 0; y < descriptor.height && identical; ++y) {
                identical = std::memcmp(a.value().data + y * a.value().rowStride,
                                        b.value().data + y * b.value().rowStride,
                                        rowBytes) == 0;
            }
        }
        check(identical, "绕一圈回来逐字节相同（上传与回读都没有错位）");
    }

    // 目标带 padding：回读必须按**映射给出的行跨度**逐行写。
    {
        ImageDescriptor wide = descriptor;
        wide.width = descriptor.width * 2U;
        wide.validRegion = Rect{0, 0, wide.width, wide.height};
        auto paddedLease = hostPool->acquireImage(wide);
        if (paddedLease) {
            auto padded = access.copyToHost(deviceSurface, descriptor,
                                            std::move(paddedLease).value());
            check(padded.hasValue(), "回读到带 padding 的面成功");
            if (padded) {
                const ImageSurface paddedSurface{descriptor,
                                                 std::move(padded).value()};
                auto paddedView = hostAccess->mapRead(paddedSurface);
                auto originView = hostAccess->mapRead(hostSource);
                if (paddedView && originView) {
                    auto a = originView.value()->plane(0U);
                    auto b = paddedView.value()->plane(0U);
                    bool same = a.hasValue() && b.hasValue();
                    if (same) {
                        check(b.value().rowStride > a.value().rowStride,
                              "落地面的行跨度确实更大（夹具有效）");
                        const std::size_t rowBytes =
                            static_cast<std::size_t>(descriptor.width) * 4U;
                        for (std::uint32_t y = 0;
                             y < descriptor.height && same; ++y) {
                            same = std::memcmp(
                                       a.value().data + y * a.value().rowStride,
                                       b.value().data + y * b.value().rowStride,
                                       rowBytes) == 0;
                        }
                    }
                    check(same, "带 padding 的回读逐行相同");
                }
            }
        }
    }

    // 跨域串号：三个池都从 1 开始发号。
    //
    // **必须用全新的池来撞。** 两个用过一阵的池里 AllocationID 恰好错开，
    // 于是"拒绝了别的域的描述符"这条会由"本来就查不到"意外满足——那样它
    // 证明不了域检查承重。新池的第一块必然是 allocation 1 / generation 1，
    // 两边完全相同，只有域不同。
    {
        auto freshGles = GlesResourcePool::create(api);
        auto freshHost = HostResourcePool::create();
        check(freshGles.hasValue(), "建一对全新的池");
        if (freshGles) {
            auto glesFirst = freshGles.value()->acquireImage(descriptor);
            auto hostFirst = freshHost->acquireImage(descriptor);
            check(glesFirst.hasValue() && hostFirst.hasValue(), "各取第一块");
            if (glesFirst && hostFirst) {
                // 夹具有效性：两个描述符除了域之外完全相同。
                check(glesFirst.value().descriptor().allocation ==
                          hostFirst.value().descriptor().allocation,
                      "两个池的第一块确实同号");
                check(glesFirst.value().descriptor().generation ==
                          hostFirst.value().descriptor().generation,
                      "代次也相同");
                check(!freshGles.value()->textureFor(
                          hostFirst.value().descriptor()),
                      "GLES 池拒绝同号但属于主机域的描述符");
            }
        }
    }

    // 缓冲上传的字节数必须与租约一致。
    {
        BufferDescriptor buffer;
        buffer.byteSize = 64;
        buffer.elementStride = 4;
        auto lease = pool.value()->acquireBuffer(buffer);
        if (lease) {
            std::vector<std::byte> tooSmall(32);
            check(!access.uploadBuffer(lease.value(), tooSmall),
                  "字节数与租约不符的缓冲上传被拒绝");
            std::vector<std::byte> exact(64);
            check(access.uploadBuffer(lease.value(), exact).hasValue(),
                  "字节数一致时上传成功");
        }
    }
}

// **产品形状的宽面，逐字节相同。** 这一条是为一个真缺陷立的。
//
// `uploadFromHost` 与 `copyToHost` 原先都是**逐行**调 `glTexSubImage2D` /
// `glReadPixels`（注释写的理由是"源的行跨度可能带 padding"），而那条路在宽面上是
// 错的：7680×768 的面上传再读回，从 x≈2059 起出现越来越密的像素重复，每行同一列
// 开始，44%–49% 的字节不同。板子上**每一帧都在过这条路**（seam 就是这个形状），
// 所以那是一个每帧都在发生的损坏，而它此前没有任何用例看得见——上面那条 16×8 的
// 往返在窄面上恰好是对的。
//
// 修法是整幅传输一次。这条用例守的是不要退回逐行：**它必须是产品的宽度**，
// 窄面复现不出来。
void testWideSurfaceRoundTrip(const GlApi& api) {
    auto pool = GlesResourcePool::create(api);
    if (!pool) return;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess access{pool.value(), hostAccess};

    // 产品那条链上 seam 的形状（`--seam-width 7680`）。
    const ImageDescriptor descriptor = rgba8(7680, 768);

    // **内容必须是高频的。** 像素重复那种损坏在平滑图上看不见；这里每个像素的四个
    // 通道都随 x 与 y 变，而且带一个按列的高频项。
    auto sourceLease = hostPool->acquireImage(descriptor);
    if (!sourceLease) return;
    {
        auto view = hostAccess->mapOutput(sourceLease.value(), descriptor);
        if (!view) return;
        auto plane = view.value()->plane(0U);
        if (!plane) return;
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::uint8_t* row = plane.value().data + y * plane.value().rowStride;
            for (std::uint32_t x = 0; x < descriptor.width; ++x) {
                row[x * 4U + 0U] = static_cast<std::uint8_t>(x & 0xffU);
                row[x * 4U + 1U] = static_cast<std::uint8_t>((x / 7U + y) & 0xffU);
                row[x * 4U + 2U] = static_cast<std::uint8_t>((x * 3U + y * 5U) & 0xffU);
                row[x * 4U + 3U] = static_cast<std::uint8_t>(x % 97U == 0U ? 0U : 255U);
            }
        }
    }
    auto sourcePublished = std::move(sourceLease).value().publish(Completion{});
    if (!sourcePublished) return;
    const ImageSurface hostSource{descriptor, std::move(sourcePublished).value()};

    auto deviceLease = pool.value()->acquireImage(descriptor);
    if (!deviceLease) return;
    auto uploaded =
        access.uploadFromHost(hostSource, deviceLease.value(), descriptor);
    check(uploaded.hasValue(), "宽面上传成功");
    if (!uploaded) {
        std::printf("  [调试] %s\n", uploaded.error().message().c_str());
        return;
    }
    auto devicePublished = std::move(deviceLease).value().publish(Completion{});
    if (!devicePublished) return;
    const ImageSurface onDevice{descriptor, std::move(devicePublished).value()};

    auto landing = hostPool->acquireImage(descriptor);
    if (!landing) return;
    auto landed = access.copyToHost(onDevice, descriptor, std::move(landing).value());
    check(landed.hasValue(), "宽面回读成功");
    if (!landed) {
        std::printf("  [调试] %s\n", landed.error().message().c_str());
        return;
    }
    const ImageSurface back{descriptor, std::move(landed).value()};

    auto want = hostAccess->mapRead(hostSource);
    auto got = hostAccess->mapRead(back);
    if (!want || !got) return;
    auto wantPlane = want.value()->plane(0U);
    auto gotPlane = got.value()->plane(0U);
    if (!wantPlane || !gotPlane) return;
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) * 4U;
    std::size_t differing = 0;
    std::size_t firstColumn = descriptor.width;
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        const std::uint8_t* a = wantPlane.value().data + y * wantPlane.value().rowStride;
        const std::uint8_t* b = gotPlane.value().data + y * gotPlane.value().rowStride;
        for (std::size_t at = 0; at < rowBytes; ++at) {
            if (a[at] == b[at]) continue;
            ++differing;
            if (at / 4U < firstColumn) firstColumn = at / 4U;
        }
    }
    // 差在哪一列**要打出来**：那个缺陷的指纹正是"每行从同一列开始"。
    std::printf("  宽面往返：%ux%u，不同的字节 %zu / %zu%s\n", descriptor.width,
                descriptor.height, differing, rowBytes * descriptor.height,
                differing == 0U ? ""
                                : ("，最早在第 " + std::to_string(firstColumn) +
                                   " 列").c_str());
    check(differing == 0U, "产品形状的宽面上传再读回逐字节相同");
}

}  // namespace

int main() {
    std::printf("GLES 资源域的契约\n");

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("\n这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        std::printf("契约要求这种情况返回错误而不是崩溃——已满足。\n");
        return failures == 0 ? 77 : 1;
    }

    testLeaseLifecycle(context.api());
    testNothingIsMappable(context.api());
    testExplicitTransferRoundTrip(context.api());
    testWideSurfaceRoundTrip(context.api());

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
