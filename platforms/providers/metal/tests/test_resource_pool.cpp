// Metal 资源域的契约。
//
// 与主机域的那份对照着看：租约、代次、回收的规则完全相同，**唯一的实质差别**
// 是可映射性——而那一条差别正是资源域这个概念存在的理由。
//
//   * 普通 `MTLTexture` 不可映射，`mapRead` 如实拒绝；显式启用的
//     buffer-backed RGBA/BGRA 纹理可以映射，并遵守完成事件与租约生命周期；
//   * shared 的 `MTLBuffer` 有 contents，所以缓冲是真映射；
//   * 读纹理必须走显式的 `copyToHost`，它会计数、会进预算、会出现在诊断里。
//
// 没有 Metal 的机器上返回 77（ctest 记为 Skipped）——"这台机器上没有 GPU"
// 必须是一个可以返回的结果，而不是一次崩溃。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/contracts/completion.hpp"
#include "pano/platforms/metal/command_batch.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/metal/resource_pool.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::metal;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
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

void testPoolNeedsAReadyContext() {
    MetalContext idle;
    auto pool = MetalResourcePool::create(idle);
    check(!pool, "上下文未就绪时建池失败，而不是给一个半成品");
    if (!pool) {
        check(pool.error().code() == ErrorCode::notReady, "理由是尚未就绪");
    }
}

void testCommandBatch(MetalContext& context) {
    auto pool=MetalResourcePool::create(context).value();
    auto batch=MetalCommandBatch::create(context).value();
    auto writable=pool->acquireImage(bgra8(64,64)).value();
    auto resource=writable.descriptor();
    auto lease=std::move(writable).publish(batch->completion()).value();
    batch->hold(lease);
    check(bool(pool->attachBatch(resource,batch)),"attach batch to live resource");
    check(pool->batchFor(resource)==batch,"find pending batch");
    auto stale=resource;++stale.generation;
    check(!pool->batchFor(stale),"batch lookup rejects stale generation");
    check(!pool->attachBatch(stale,batch),"batch attachment rejects stale generation");
    lease={};
    check(pool->liveAllocationCount()==1,"batch retains unpublished work resources");
    auto completion=batch->completion();
    check(bool(completion.wait()),"ordinary consumer flushes batch");
    check(pool->liveAllocationCount()==0,"completed batch releases leases");
    check(!pool->batchFor(resource),"released allocation loses batch association");
    bool encoded=false;
    auto late=batch->append([&](void*) {encoded=true;return success();});
    check(late && !late.value() && !encoded,"completed batch refuses append without executing it");
    auto failed=MetalCommandBatch::create(context).value();
    auto failedCompletion=failed->completion();
    auto error=failed->append([](void*) -> Status {
        return makeError(domain::platform,ErrorCode::invalidArgument,"injected encode failure");
    });
    check(!error && !failedCompletion.wait(),"encode failure settles completion");
    auto bounded=MetalCommandBatch::create(context).value();
    for(unsigned i=0;i<4;++i) {
        auto added=bounded->append([](void*) {return success();});
        check(added && added.value(),"bounded chain accepts four stages");
    }
    auto fifth=bounded->append([](void*) {return success();});
    check(fifth && !fifth.value() && bounded->completion().ready(),"fifth stage flushes instead of growing chain");
    auto last=MetalCommandBatch::create(context).value();
    auto lastCompletion=last->completion();last.reset();
    check(bool(lastCompletion.wait()),"last producer drains abandoned batch");
}

void testLeaseLifecycle(MetalContext& context) {
    auto pool = MetalResourcePool::create(context);
    check(pool.hasValue(), "建 Metal 资源池");
    if (!pool) return;
    auto& metal = pool.value();

    check(metal->liveAllocationCount() == 0U, "初始没有在用分配");
    ResourceDescriptor stale;
    {
        auto lease = metal->acquireImage(bgra8(32, 16));
        check(lease.hasValue(), "申请一张纹理的写租约");
        if (!lease) return;
        // Metal 的纹理**可以**是渲染目标——这一位与主机域相反。
        check(contains(lease.value().descriptor().access, Access::renderTarget),
              "纹理声明了 renderTarget");
        // 但它**不可映射**。
        check(!contains(lease.value().descriptor().access, Access::hostMappable),
              "纹理没有声明 hostMappable（MTLTexture 没有 contents）");
        check(lease.value().descriptor().domain == kMetalDomain,
              "域是 Metal 域，不是 host");
        check(metal->liveAllocationCount() == 1U, "有一个在用分配");
        stale = lease.value().descriptor();
    }
    // 写租约被丢弃（没有 publish）也要回池——失败路径比成功路径多。
    check(metal->liveAllocationCount() == 0U, "丢弃写租约后不再在用");
    check(metal->freeBlockCount() == 1U, "回到了空闲块");

    auto reused = metal->acquireImage(bgra8(32, 16));
    check(reused.hasValue(), "复用同样描述的纹理");
    if (reused) {
        check(reused.value().descriptor().allocation == stale.allocation,
              "复用的是同一个 AllocationID");
        check(reused.value().descriptor().generation != stale.generation,
              "复用推进了 generation");
        // 拿旧描述去取纹理必须被拒——否则旧持有者会拿到别人的内容。
        check(!metal->textureFor(stale), "用旧代次取纹理被拒绝");
        check(metal->textureFor(reused.value().descriptor()).hasValue(),
              "用当前代次取得到");
    }
    check(metal->reuseCount() >= 1U, "复用计数增加了");

    // 描述不同就不复用：更大的纹理不能当小的用，采样坐标会错。
    //
    // **先把那张放回空闲**：手里没有空闲块的时候，"没有复用"这条恒真。
    reused = Result<WritableLease>{WritableLease{}};
    check(metal->freeBlockCount() == 1U, "确实有一张空闲的 32x16 可供误用");
    const std::size_t freeBefore = metal->freeBlockCount();
    auto other = metal->acquireImage(bgra8(8, 8));
    check(other.hasValue(), "分配一张不同尺寸的纹理");
    check(metal->freeBlockCount() == freeBefore,
          "没有复用尺寸不同的空闲纹理");

    // 不认识的像素格式如实拒绝，不退到"差不多"的那个。
    ImageDescriptor exotic = bgra8(8, 8);
    exotic.sample = SampleType::unorm16;
    exotic.bitsPerSample = 16;
    check(!metal->acquireImage(exotic), "不认识的像素格式被拒绝");
}

void testTexturesAreNotMappableButBuffersAre(MetalContext& context) {
    auto pool = MetalResourcePool::create(context);
    if (!pool) return;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    MetalResourceAccess access{pool.value(), hostAccess};

    // ---- 纹理：读写都不可映射 ----
    {
        auto lease = pool.value()->acquireImage(bgra8(16, 8));
        check(lease.hasValue(), "申请纹理");
        if (lease) {
            auto writable = access.mapOutput(lease.value(), bgra8(16, 8));
            check(!writable, "纹理的写映射被拒绝");
            if (!writable) {
                check(writable.error().code() == ErrorCode::unsupported,
                      "理由是不支持，不是尚未就绪");
            }
            auto published = std::move(lease).value().publish(Completion{});
            if (published) {
                const ImageSurface surface{bgra8(16, 8),
                                           std::move(published).value()};
                auto read = access.mapRead(surface);
                check(!read, "纹理的读映射被拒绝（不许把回读伪装成映射）");
                if (!read) {
                    // **理由必须是"不支持"**，不是"尚未就绪"。后者会让调用方
                    // 以为等一等就能映射，于是写出一个永远等不到的循环。
                    check(read.error().code() == ErrorCode::unsupported,
                          "读映射的理由是不支持");
                }
            }
        }
    }

    // ---- 缓冲：真映射，读得到写进去的字节 ----
    {
        BufferDescriptor descriptor;
        descriptor.byteSize = 256;
        descriptor.elementStride = 4;
        auto lease = pool.value()->acquireBuffer(descriptor);
        check(lease.hasValue(), "申请缓冲");
        if (lease) {
            check(contains(lease.value().descriptor().access,
                           Access::hostMappable),
                  "shared 缓冲声明了 hostMappable");
            {
                auto view = access.mapOutputBuffer(lease.value(), descriptor);
                check(view.hasValue(), "缓冲的写映射成功");
                if (view) view.value()->data()[7] = 0x5AU;
            }
            auto published = std::move(lease).value().publish(Completion{});
            if (published) {
                const BufferSurface surface{descriptor,
                                            std::move(published).value()};
                auto view = access.mapReadBuffer(surface);
                check(view.hasValue(), "缓冲的读映射成功");
                if (view) {
                    // 同一块内存：中间有拷贝就看不到刚写进去的字节。
                    check(view.value()->data()[7] == 0x5AU,
                          "读映射看到写映射写进去的字节（是真映射）");
                }
            }
        }
    }
}

void testLinearImages(MetalContext& context, ChannelOrder order) {
    auto pool = MetalResourcePool::create(context).value();
    pool->setLinearImageLimit(960, 96);
    if (order == ChannelOrder::bgra) {
        auto ordinary = pool->acquireImage(bgra8(17, 9));
        check(ordinary && !contains(ordinary.value().descriptor().access, Access::hostMappable),
              "BGRA stays unmappable without explicit opt-in");
        pool->setLinearBgraImageLimit(960, 96);
    }
    MetalResourceAccess access{pool, std::make_shared<HostResourceAccess>(HostResourcePool::create())};
    auto d = bgra8(17, 9); d.channels = order;
    ResourceDescriptor old;
    std::unique_ptr<MappedImageView> held;
    {
        auto output = pool->acquireImage(d); check(bool(output), "allocate linear texture");
        if (!output) return;
        old = output.value().descriptor();
        check(contains(old.access, Access::hostMappable), "linear texture is mappable");
        auto writable = access.mapOutput(output.value(), d); if (!writable) {check(false,"map output");return;}
        auto row = writable.value()->plane(0).value();
        check(row.rowStride >= d.width * 4, "aligned row stride");
        row.data[row.rowStride * 8 + 16 * 4] = 91;
        auto wrong=d; wrong.width++; check(!access.mapOutput(output.value(),wrong),"wrong geometry rejected");
        writable.value().reset();
        auto published=std::move(output).value().publish(immediateCompletion()).value();
        auto mapped=access.mapRead(ImageSurface{d,published}); if(!mapped){check(false,"map read");return;}
        held=std::move(mapped).value();
        check(held->plane(0).value().data == row.data, "read and write use same backing");
        check(row.data[row.rowStride * 8 + 16 * 4] == 91, "last row visible");
    }
    check(pool->liveAllocationCount()==1,"read mapping pins allocation");
    held.reset(); check(pool->liveAllocationCount()==0,"mapping releases allocation");
    auto reused=pool->acquireImage(d); check(bool(reused),"reuse linear image");
    check(!pool->linearImage(old,d),"stale generation rejected");
    auto failed=std::make_shared<CompletionSource>();
    failed->signalFailed(makeError(domain::platform,ErrorCode::deviceLost,"test"));
    auto pub=std::move(reused).value().publish(Completion{failed}).value();
    check(!access.mapRead(ImageSurface{d,pub}),"failed GPU work cannot be mapped");
    check(access.hostTransferCount()==0,"mapping performs no transfer");
    d.width=961; auto large=pool->acquireImage(d);
    check(large && !contains(large.value().descriptor().access,Access::hostMappable),"large texture stays unmappable");
}

void testExplicitTransferRoundTrip(MetalContext& context) {
    auto pool = MetalResourcePool::create(context);
    if (!pool) return;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    MetalResourceAccess access{pool.value(), hostAccess};

    const ImageDescriptor descriptor = bgra8(16, 8);

    // 在主机上造一幅**逐像素不同**的图。整幅常数会让"搬过去的是不是这一块"
    // 无法观测，行错位也看不出来。
    auto sourceLease = hostPool->acquireImage(descriptor);
    check(sourceLease.hasValue(), "在主机上申请源图");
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
                row[x * 4U + 2U] = static_cast<std::uint8_t>(x + y);
                row[x * 4U + 3U] = 255U;
            }
        }
    }
    auto sourcePublished = std::move(sourceLease).value().publish(Completion{});
    if (!sourcePublished) return;
    const ImageSurface hostSource{descriptor,
                                  std::move(sourcePublished).value()};

    // host → Metal
    auto deviceLease = pool.value()->acquireImage(descriptor);
    check(deviceLease.hasValue(), "在 Metal 上申请目标纹理");
    if (!deviceLease) return;
    check(access.hostTransferCount() == 0U, "传输前计数为零");
    check(access.uploadFromHost(hostSource, deviceLease.value(), descriptor)
              .hasValue(),
          "上传成功");
    check(access.hostTransferCount() == 1U, "上传计了一次");

    auto devicePublished = std::move(deviceLease).value().publish(Completion{});
    if (!devicePublished) return;
    const ImageSurface deviceSurface{descriptor,
                                     std::move(devicePublished).value()};

    // Metal → host
    auto landingLease = hostPool->acquireImage(descriptor);
    if (!landingLease) return;
    auto landed = access.copyToHost(deviceSurface, descriptor,
                                    std::move(landingLease).value());
    check(landed.hasValue(), "回读成功");
    check(access.hostTransferCount() == 2U, "回读也计一次");
    check(access.hostTransferBytes() == 16ULL * 8ULL * 4ULL * 2ULL,
          "两次传输的字节数都记对了");
    if (!landed) return;

    const ImageSurface landedSurface{descriptor, std::move(landed).value()};
    auto originalView = hostAccess->mapRead(hostSource);
    auto landedView = hostAccess->mapRead(landedSurface);
    check(originalView.hasValue() && landedView.hasValue(), "两端都读得回来");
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

    // 目标的行跨度带 padding 时，回读必须按**映射给出的行跨度**写。
    //
    // 主机池的行跨度总是紧密排列，所以逻辑行宽与行跨度平时恰好相等——
    // 用错哪一个都看不出来。造出不等的唯一办法是：分配一张更宽的面，
    // 而描述只说逻辑宽度。
    {
        ImageDescriptor wide = descriptor;
        wide.width = descriptor.width * 2U;
        wide.validRegion = Rect{0, 0, wide.width, wide.height};
        auto paddedLease = hostPool->acquireImage(wide);
        check(paddedLease.hasValue(), "申请一张更宽的落地面");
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
                    // 行跨度不同，所以必须逐行比——按整块比会把 padding
                    // 也算进去，那条断言就永远不成立。
                    if (same) {
                        check(b.value().rowStride > a.value().rowStride,
                              "落地面的行跨度确实比逻辑行宽大（夹具有效）");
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
                    check(same, "带 padding 的回读逐行相同（用了映射的行跨度）");
                }
            }
        }
    }

    // 源尚未就绪时不能读。
    //
    // GPU 还在写的时候 getBytes 读到的是半成品——而那不会报错，只会给出一帧
    // 坏画面。用一个**失败**的 Completion 来验：wait() 会立刻返回错误，
    // 不需要起线程，也不会挂住测试。
    {
        auto failing = std::make_shared<CompletionSource>();
        failing->signalFailed(makeError(domain::platform, ErrorCode::deviceLost,
                                        "模拟：设备在写这张纹理时丢了"));
        auto pendingLease = pool.value()->acquireImage(descriptor);
        if (pendingLease) {
            auto pendingPublished = std::move(pendingLease).value().publish(
                Completion{failing});
            if (pendingPublished) {
                const ImageSurface notReady{descriptor,
                                            std::move(pendingPublished).value()};
                auto landing = hostPool->acquireImage(descriptor);
                if (landing) {
                    const std::size_t before = access.hostTransferCount();
                    check(!access.copyToHost(notReady, descriptor,
                                             std::move(landing).value()),
                          "源未就绪（这里是失败）时不读，如实报错");
                    check(access.hostTransferCount() == before,
                          "没读就不该计传输");
                }
            }
        }
    }

    // 目标不在主机域必须拒绝，**而且在等待源就绪之前就拒绝**。
    //
    // 只断言"失败了"证明不了这条检查承重：主机池查表时也会拒绝别的域的描述符，
    // 所以去掉它照样失败。区别在**顺序**——源给一个失败的 Completion，
    // 若先等就绪就会报 deviceLost，先查参数才会报 invalidArgument。
    {
        auto failing = std::make_shared<CompletionSource>();
        failing->signalFailed(makeError(domain::platform, ErrorCode::deviceLost,
                                        "模拟：源上的设备工作失败了"));
        auto badSource = pool.value()->acquireImage(descriptor);
        auto wrongTarget = pool.value()->acquireImage(descriptor);
        if (badSource && wrongTarget) {
            auto publishedBad =
                std::move(badSource).value().publish(Completion{failing});
            if (publishedBad) {
                const ImageSurface unreadable{descriptor,
                                              std::move(publishedBad).value()};
                auto refused = access.copyToHost(
                    unreadable, descriptor, std::move(wrongTarget).value());
                check(!refused, "copyToHost 的目标不在 host 域时被拒绝");
                if (!refused) {
                    check(refused.error().code() == ErrorCode::invalidArgument,
                          "先查参数再等设备：理由是参数不对，不是设备丢失");
                }
            }
        }
    }

    // 跨域串号：两个池都从 1 开始发号，所以一个 Metal 描述符拿到主机池去查
    // **会命中同号的主机块**，代次也可能恰好相同。那不报错，会读到完全无关的
    // 另一块内存。两个池都必须先看域。
    //
    // **必须用全新的池来撞。** 用过一阵的池里 AllocationID 恰好错开，于是
    // "拒绝了别的域的描述符"会由"本来就查不到"意外满足。新池的第一块必然是
    // allocation 1 / generation 1，两边完全相同，只有域不同。
    {
        auto freshMetal = MetalResourcePool::create(context);
        auto freshHost = HostResourcePool::create();
        check(freshMetal.hasValue(), "建一对全新的池");
        if (freshMetal) {
            auto metalFirst = freshMetal.value()->acquireImage(descriptor);
            auto hostFirst = freshHost->acquireImage(descriptor);
            check(metalFirst.hasValue() && hostFirst.hasValue(), "各取第一块");
            if (metalFirst && hostFirst) {
                check(metalFirst.value().descriptor().allocation ==
                          hostFirst.value().descriptor().allocation,
                      "两个池的第一块确实同号");
                check(metalFirst.value().descriptor().generation ==
                          hostFirst.value().descriptor().generation,
                      "代次也相同");
                check(!freshHost->bytesFor(metalFirst.value().descriptor()),
                      "主机池拒绝同号但属于 Metal 域的描述符");
                check(!freshHost->rowStrideFor(
                          metalFirst.value().descriptor()),
                      "主机池的行跨度查询同样拒绝");
                check(!freshMetal.value()->textureFor(
                          hostFirst.value().descriptor()),
                      "Metal 池拒绝同号但属于主机域的描述符");
            }
        }
    }
}

}  // namespace

int main() {
    std::printf("Metal 资源域的契约\n");
    testPoolNeedsAReadyContext();

    MetalContext context;
    if (auto ready = context.initialize(""); !ready) {
        std::printf("\n这台机器上没有可用的 Metal：%s\n",
                    std::move(ready).error().message().c_str());
        std::printf("契约要求这种情况返回错误而不是崩溃——已满足。\n");
        return failures == 0 ? 77 : 1;
    }

    testCommandBatch(context);
    testLeaseLifecycle(context);
    testTexturesAreNotMappableButBuffersAre(context);
    testExplicitTransferRoundTrip(context);
    testLinearImages(context, ChannelOrder::rgba);
    testLinearImages(context, ChannelOrder::bgra);

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过（%s）\n", context.deviceName().c_str());
    return 0;
}
