// 主机资源域的契约：租约、代次、回收、真映射、**唯一的写入口**。
//
// 这是第一个真实的资源域实现，所以这里钉的不只是"能分配"，而是那几条**让
// 租约机制有意义**的性质：代次在复用时推进、旧租约因此失效、映射是真映射、
// 可映射性按声明而不是按域推导、以及写权限在 publish 之后真的消失。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::host;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// 申请 → 映射 → 填 → 发布。这是拿到一张有内容的 ImageSurface 的唯一路径，
// 所以测试里也走它，而不是另开一个后门。
Result<ImageSurface> makeImage(HostResourcePool& pool,
                               HostResourceAccess& access,
                               const ImageDescriptor& descriptor,
                               std::uint8_t fill) {
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t row = 0; row < descriptor.height; ++row) {
            std::memset(plane.value().data + row * plane.value().rowStride,
                        fill, plane.value().rowStride);
        }
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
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

}  // namespace

int main() {
    std::printf("主机资源域的契约\n");

    auto pool = HostResourcePool::create();

    // ---- 分配与释放 ----
    {
        check(pool->liveAllocationCount() == 0U, "初始没有在用分配");
        {
            HostResourceAccess access{pool};
            auto lease = pool->acquireImage(rgba8(64, 32));
            check(lease.hasValue(), "申请一张图像的写租约");
            if (lease) {
                check(contains(lease.value().descriptor().access,
                               Access::deviceWrite),
                      "写租约带着 deviceWrite");
                // 主机内存**不是**渲染目标：那一位不能点上。
                check(!contains(lease.value().descriptor().access,
                                Access::renderTarget),
                      "主机面没有 renderTarget");
                check(contains(lease.value().descriptor().access,
                               Access::hostMappable),
                      "主机面可映射");
            }
            auto published =
                std::move(lease).value().publish(Completion{});
            check(published.hasValue(), "发布成只读租约");
            if (published) {
                ImageSurface image{rgba8(64, 32),
                                   std::move(published).value()};
                check(image.valid(), "面是有效的");
                check(image.domain() == domains::host, "域是主机域");
                // **发布之后写权限必须消失。** 没有这一条，publish 就只是
                // 换了个类型名，同一块内存仍然可以被任意多个持有者写。
                check(!contains(image.lease().access(), Access::deviceWrite),
                      "发布后 deviceWrite 被剥掉了");
                check(pool->liveAllocationCount() == 1U, "有一个在用分配");
            }
        }
        check(pool->liveAllocationCount() == 0U, "租约销毁后回池");
        check(pool->freeBlockCount() == 1U, "空闲块留了一个");
    }

    // ---- 没发布的写租约也必须回池 ----
    {
        const std::size_t freeBefore = pool->freeBlockCount();
        {
            auto abandoned = pool->acquireImage(rgba8(128, 1));
            check(abandoned.hasValue(), "申请一块之后不发布");
            check(pool->liveAllocationCount() == 1U, "持有期间记为在用");
        }
        // 提交失败、编译中止、异常——写租约被丢弃的路径比发布的路径多。
        // 只有 publish 才回池的话，每一条失败路径都在漏内存。
        check(pool->liveAllocationCount() == 0U, "丢弃写租约后不再在用");
        check(pool->freeBlockCount() == freeBefore + 1U,
              "丢弃的写租约回到了空闲块");
    }

    // ---- 代次：复用必须让旧租约失效 ----
    {
        HostResourceAccess access{pool};
        ResourceDescriptor stale;
        {
            auto first = makeImage(*pool, access, rgba8(64, 32), 0x11U);
            check(first.hasValue(), "再分配同样大小");
            if (first) stale = first.value().lease().descriptor();
        }
        auto second = makeImage(*pool, access, rgba8(64, 32), 0x22U);
        check(second.hasValue(), "复用同一块");
        if (second) {
            check(second.value().lease().descriptor().allocation == stale.allocation,
                  "复用的是同一个 AllocationID");
            // **这一条是整套机制的意义所在。**
            check(second.value().lease().descriptor().generation !=
                      stale.generation,
                  "复用推进了 generation");
            check(!second.value().lease().matches(stale),
                  "旧租约的 matches() 变成 false");

            // 拿旧描述去取字节必须被拒——否则旧持有者会读到别人的内容。
            auto bytes = pool->bytesFor(stale);
            check(!bytes, "用旧代次取字节被拒绝");
        }
        check(pool->reuseCount() >= 1U, "复用计数增加了");
    }

    // ---- 不按"够大就行"复用 ----
    {
        const std::size_t freeBefore = pool->freeBlockCount();
        auto small = pool->acquireImage(rgba8(8, 8));
        check(small.hasValue(), "分配一张小图");
        // 空闲块里有更大的，但字节数不同，不能拿来顶——stride 会对不上。
        check(pool->freeBlockCount() == freeBefore, "没有复用尺寸不同的空闲块");
    }

    // ---- 缓冲与图像不互相复用 ----
    {
        BufferDescriptor descriptor;
        descriptor.byteSize = 64U * 32U * 4U;  // 与上面那张图字节数相同
        descriptor.elementStride = 4U;
        HostResourceAccess access{pool};
        auto lease = pool->acquireBuffer(descriptor);
        check(lease.hasValue(), "申请一块缓冲的写租约");
        if (lease) {
            auto view = access.mapOutputBuffer(lease.value(), descriptor);
            check(view.hasValue(), "缓冲的写映射成功");
            if (view) view.value()->data()[0] = 0x7EU;
            auto published = std::move(lease).value().publish(Completion{});
            check(published.hasValue(), "缓冲发布成只读租约");
            if (published) {
                BufferSurface buffer{descriptor, std::move(published).value()};
                check(buffer.domain() == domains::host, "缓冲也在主机域");
                // 行跨度参与复用匹配，所以字节数相同的图像空闲块不会被顶走。
                check(buffer.descriptor().elementCount() == 64U * 32U,
                      "元素数按跨度算出来");
                auto readable = access.mapReadBuffer(buffer);
                check(readable.hasValue() &&
                          readable.value()->data()[0] == 0x7EU,
                      "缓冲的读映射看到写映射写进去的字节");
            }
        }
    }

    // ---- 映射是真映射 ----
    {
        HostResourceAccess access{pool};
        auto lease = pool->acquireImage(rgba8(16, 4));
        check(lease.hasValue(), "申请用于映射的图像");
        if (lease) {
            auto writable = access.mapOutput(lease.value(), rgba8(16, 4));
            check(writable.hasValue(), "写租约映射成功");
            if (writable) {
                auto plane = writable.value()->plane(0U);
                check(plane.hasValue(), "取到唯一平面");
                if (plane) {
                    plane.value().data[0] = 0xABU;
                    check(plane.value().rowStride == 16U * 4U,
                          "行跨度是紧密排列");
                }
                writable.value().reset();
            }
            // 描述超出分配必须被拒——写租约只知道字节数，图像描述来自调用方。
            check(!access.mapOutput(lease.value(), rgba8(16, 8)),
                  "超出分配的图像描述被拒绝");

            auto published = std::move(lease).value().publish(Completion{});
            check(published.hasValue(), "发布");
            if (!published) return 1;
            ImageSurface image{rgba8(16, 4), std::move(published).value()};
            // **同一块内存**：读映射看得到刚写进去的字节。中间有拷贝就看不到。
            auto readable = access.mapRead(image);
            check(readable.hasValue(), "只读映射成功");
            if (readable) {
                auto plane = readable.value()->plane(0U);
                check(plane.hasValue() && plane.value().data[0] == 0xABU,
                      "读映射看到写映射写进去的字节（是真映射，不是拷贝）");
                check(!readable.value()->plane(1U), "越界平面被拒绝");
            }
        }
    }

    // ---- 同域拷贝也计数 ----
    {
        HostResourceAccess access{pool};
        auto source = makeImage(*pool, access, rgba8(8, 2), 0x5AU);
        auto destination = pool->acquireImage(rgba8(8, 2));
        check(source.hasValue() && destination.hasValue(), "分配拷贝两端");
        if (source && destination) {
            check(access.hostTransferCount() == 0U, "拷贝前计数为零");
            auto copied = access.copyToHost(source.value(), rgba8(8, 2),
                                            std::move(destination).value());
            check(copied.hasValue(), "同域拷贝成功");
            check(access.hostTransferCount() == 1U, "同域拷贝也计一次");
            check(access.hostTransferBytes() == 8U * 2U * 4U, "字节数记对了");
            if (copied) {
                ImageSurface landed{rgba8(8, 2), std::move(copied).value()};
                auto readable = access.mapRead(landed);
                if (readable) {
                    auto plane = readable.value()->plane(0U);
                    check(plane.hasValue() && plane.value().data[3] == 0x5AU,
                          "拷贝确实把内容搬过去了");
                }
            }
            // 描述不一致必须拒绝，而不是按较小的那个截断。
            auto mismatched = pool->acquireImage(rgba8(16, 2));
            if (mismatched) {
                check(!access.copyToHost(source.value(), rgba8(16, 2),
                                         std::move(mismatched).value()),
                      "尺寸不一致的拷贝被拒绝");
            }
        }
    }

    // ---- 预算是硬上限，而且按当前在用的字节算 ----
    {
        auto budgetPool = HostResourcePool::create();
        const std::uint64_t oneImage = 16ULL * 4ULL * 4ULL;  // rgba8(16,4)
        HostAllocator allocator{budgetPool, oneImage * 2U};

        check(allocator.reservedBytes() == 0U, "起初没有占用");
        auto first = allocator.allocateImage(rgba8(16, 4),
                                             Access::deviceRead);
        check(first.hasValue(), "第一张在预算内");
        check(allocator.reservedBytes() == oneImage, "占用报的是在用字节");
        auto second = allocator.allocateImage(rgba8(16, 4),
                                              Access::deviceRead);
        check(second.hasValue(), "第二张也在预算内");
        // 第三张超预算：必须如实拒绝，而不是先分配再指望别处失败。
        auto third = allocator.allocateImage(rgba8(16, 4),
                                             Access::deviceRead);
        check(!third, "第三张超出预算被拒绝");
        if (!third) {
            check(third.error().code() == ErrorCode::insufficientMemory,
                  "拒绝的理由是预算不足");
        }
        // 零字节分配由描述自己的 valid() 拦下——分配器不再重复校验一遍。
        check(!allocator.allocate(0U, Access::deviceRead),
              "零字节分配被拒绝");
    }

    // ---- 设备丢失后不再分配、也不回池 ----
    {
        auto lost = HostResourcePool::create();
        HostResourceAccess lostAccess{lost};
        auto image = makeImage(*lost, lostAccess, rgba8(4, 4), 0U);
        check(image.hasValue(), "丢失前能分配");
        lost->markLost();
        check(!lost->alive(), "已标记为丢失");
        check(!lost->acquireImage(rgba8(4, 4)), "丢失后拒绝分配");
        // 释放原租约。**这条由契约保证**：`ResourceLease::State::~State()` 在
        // owner 不再 alive 时根本不调用 onLeaseReleased，所以池里不需要也不应该
        // 再写一遍隔离逻辑。这里钉的是那条契约行为，不是池的实现细节。
        image = Result<ImageSurface>{ImageSurface{}};
        check(lost->freeBlockCount() == 0U, "丢失后资源被隔离，不回池");
        check(lost->liveAllocationCount() == 1U,
              "那块仍记为在用——它被隔离了，不是被释放了");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
