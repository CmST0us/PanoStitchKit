// 主机资源域的契约：租约、代次、回收、真映射。
//
// 这是第一个真实的资源域实现，所以这里钉的不只是"能分配"，而是那几条**让
// 租约机制有意义**的性质：代次在复用时推进、旧租约因此失效、映射是真映射、
// 可映射性按声明而不是按域推导。

#include <cstdio>
#include <string>
#include <vector>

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
            auto image = pool->allocateImage(rgba8(64, 32));
            check(image.hasValue(), "分配一张图像");
            if (image) {
                check(image.value().valid(), "面是有效的");
                check(image.value().domain() == domains::host, "域是主机域");
                // 主机内存**不是**渲染目标：那一位不能点上。
                check(!contains(image.value().lease().access(),
                                Access::renderTarget),
                      "主机面没有 renderTarget");
                check(contains(image.value().lease().access(),
                               Access::hostMappable),
                      "主机面可映射");
            }
            check(pool->liveAllocationCount() == 1U, "有一个在用分配");
        }
        check(pool->liveAllocationCount() == 0U, "租约销毁后回池");
        check(pool->freeBlockCount() == 1U, "空闲块留了一个");
    }

    // ---- 代次：复用必须让旧租约失效 ----
    {
        ResourceDescriptor stale;
        {
            auto first = pool->allocateImage(rgba8(64, 32));
            check(first.hasValue(), "再分配同样大小");
            if (first) stale = first.value().lease().descriptor();
        }
        auto second = pool->allocateImage(rgba8(64, 32));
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

            HostResourceAccess access{pool};
            // 拿旧描述去取字节必须被拒——否则旧持有者会读到别人的内容。
            auto bytes = pool->bytesFor(stale);
            check(!bytes, "用旧代次取字节被拒绝");
        }
        check(pool->reuseCount() >= 1U, "复用计数增加了");
    }

    // ---- 不按"够大就行"复用 ----
    {
        const std::size_t freeBefore = pool->freeBlockCount();
        auto small = pool->allocateImage(rgba8(8, 8));
        check(small.hasValue(), "分配一张小图");
        // 空闲块里有更大的，但字节数不同，不能拿来顶——stride 会对不上。
        check(pool->freeBlockCount() == freeBefore, "没有复用尺寸不同的空闲块");
    }

    // ---- 缓冲与图像不互相复用 ----
    {
        BufferDescriptor descriptor;
        descriptor.byteSize = 64U * 32U * 4U;  // 与上面那张图字节数相同
        descriptor.elementStride = 4U;
        auto buffer = pool->allocateBuffer(descriptor);
        check(buffer.hasValue(), "分配一块缓冲");
        if (buffer) {
            check(buffer.value().domain() == domains::host, "缓冲也在主机域");
            // 行跨度参与复用匹配，所以字节数相同的图像空闲块不会被顶走。
            check(buffer.value().descriptor().elementCount() == 64U * 32U,
                  "元素数按跨度算出来");
        }
    }

    // ---- 映射是真映射 ----
    {
        HostResourceAccess access{pool};
        auto image = pool->allocateImage(rgba8(16, 4));
        check(image.hasValue(), "分配用于映射的图像");
        if (image) {
            auto writable = access.mapWrite(image.value());
            check(writable.hasValue(), "可写映射成功");
            if (writable) {
                auto plane = writable.value()->plane(0U);
                check(plane.hasValue(), "取到唯一平面");
                if (plane) {
                    plane.value().data[0] = 0xABU;
                    check(plane.value().rowStride == 16U * 4U,
                          "行跨度是紧密排列");
                }
            }
            // **同一块内存**：读映射看得到刚写进去的字节。中间有拷贝就看不到。
            auto readable = access.mapRead(image.value());
            check(readable.hasValue(), "只读映射成功");
            if (readable) {
                auto plane = readable.value()->plane(0U);
                check(plane.hasValue() && plane.value().data[0] == 0xABU,
                      "读映射看到写映射写进去的字节（是真映射，不是拷贝）");
            }
            check(!readable.value()->plane(1U), "越界平面被拒绝");
        }
    }

    // ---- 同域拷贝也计数 ----
    {
        HostResourceAccess access{pool};
        auto source = pool->allocateImage(rgba8(8, 2));
        auto destination = pool->allocateImage(rgba8(8, 2));
        check(source.hasValue() && destination.hasValue(), "分配拷贝两端");
        if (source && destination) {
            auto writable = access.mapWrite(source.value());
            if (writable) {
                auto plane = writable.value()->plane(0U);
                if (plane) plane.value().data[3] = 0x5AU;
            }
            check(access.hostTransferCount() == 0U, "拷贝前计数为零");
            auto done = access.copyToHost(source.value(), destination.value());
            check(done.hasValue(), "同域拷贝成功");
            check(access.hostTransferCount() == 1U, "同域拷贝也计一次");
            check(access.hostTransferBytes() == 8U * 2U * 4U, "字节数记对了");
            auto readable = access.mapRead(destination.value());
            if (readable) {
                auto plane = readable.value()->plane(0U);
                check(plane.hasValue() && plane.value().data[3] == 0x5AU,
                      "拷贝确实把内容搬过去了");
            }
            // 描述不一致必须拒绝，而不是按较小的那个截断。
            auto mismatched = pool->allocateImage(rgba8(16, 2));
            if (mismatched) {
                check(!access.copyToHost(source.value(), mismatched.value()),
                      "尺寸不一致的拷贝被拒绝");
            }
        }
    }

    // ---- 设备丢失后不再分配、也不回池 ----
    {
        auto lost = HostResourcePool::create();
        auto image = lost->allocateImage(rgba8(4, 4));
        check(image.hasValue(), "丢失前能分配");
        lost->markLost();
        check(!lost->alive(), "已标记为丢失");
        check(!lost->allocateImage(rgba8(4, 4)), "丢失后拒绝分配");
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
