// DMA-BUF 资源域的契约。
//
// 四个资源域到这里凑齐。这一个的特别之处有两条：
//
//   1. **它属于总线，不属于某个设备。** MPP 解出来的帧、GLES 导入的外部纹理、
//      RGA 的源与目的，是同一块内存的三种看法。
//   2. **映射前后必须发 `DMA_BUF_IOCTL_SYNC`。** 没有它 CPU 读到的可能是旧
//      缓存行，而那不会报错，只会偶尔给出一帧花屏。所以视图持有映射对象，
//      析构时先 endCpuAccess 再 munmap。
//
// 还有一条顺带：堆把行跨度对齐到 64 字节，所以这个域的面**几乎总是带 padding**
// ——它正好用来验那些"行跨度等于宽度"的隐含假设。
//
// 没有 dma_heap 的机器上返回 77（ctest 记为 Skipped）。

#include <cstdio>
#include <atomic>
#include <thread>
#include <array>
#include <cstring>
#include <string>
#include <vector>

#include "pano/interop/dmabuf/resource_access.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"

namespace {

using namespace pano;
using namespace pano::interop::dmabuf;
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

}  // namespace

int main() {
    std::printf("DMA-BUF 资源域的契约\n");

    auto pool = DmaBufResourcePool::create();
    if (!pool) {
        std::printf("\n这台机器上没有 dma_heap：%s\n",
                    std::move(pool).error().message().c_str());
        std::printf("契约要求这种情况返回错误而不是崩溃——已满足。\n");
        return failures == 0 ? 77 : 1;
    }

    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    DmaBufResourceAccess access{pool.value(), hostAccess};

    // ---- 租约、代次、回收 ----
    ResourceDescriptor stale;
    {
        auto lease = pool.value()->acquireImage(rgba8(64, 32));
        check(lease.hasValue(), "申请一块 DMA-BUF 的写租约");
        if (!lease) return 1;
        const Access granted = lease.value().descriptor().access;
        check(contains(granted, Access::hostMappable),
              "DMA-BUF 可映射（要发 SYNC，但确实可映射）");
        check(contains(granted, Access::exportable), "可导出给别的设备");
        // **不是渲染目标。** 那是导入方给自己的纹理点的位，不是这块内存的性质。
        check(!contains(granted, Access::renderTarget),
              "DMA-BUF 本身不是渲染目标");
        check(lease.value().descriptor().domain == kDmaBufDomain, "域是 dmabuf");
        stale = lease.value().descriptor();
        check(pool.value()->liveAllocationCount() == 1U, "有一个在用分配");
    }
    check(pool.value()->liveAllocationCount() == 0U, "丢弃写租约后回池");
    check(pool.value()->freeBlockCount() == 1U, "回到了空闲块");

    auto reused = pool.value()->acquireImage(rgba8(64, 32));
    check(reused.hasValue(), "复用同样尺寸的块");
    if (reused) {
        check(reused.value().descriptor().allocation == stale.allocation,
              "复用的是同一个 AllocationID");
        check(reused.value().descriptor().generation != stale.generation,
              "复用推进了 generation");
        check(!pool.value()->imageFor(stale), "用旧代次取原生描述被拒绝");
    }

    // 尺寸不同就不复用。**先确认手里真有一块空闲的**，否则这条恒真。
    reused = Result<WritableLease>{WritableLease{}};
    check(pool.value()->freeBlockCount() == 1U, "确实有一块空闲的 64x32");
    const std::size_t freeBefore = pool.value()->freeBlockCount();
    auto other = pool.value()->acquireImage(rgba8(32, 16));
    check(other.hasValue(), "分配一块更小的");
    check(pool.value()->freeBlockCount() == freeBefore,
          "没有复用尺寸不同的空闲块（堆的行跨度会对不上）");

    // ---- 映射：行跨度来自堆，几乎总是带 padding ----
    {
        const ImageDescriptor descriptor = rgba8(100, 16);
        auto lease = pool.value()->acquireImage(descriptor);
        check(lease.hasValue(), "申请一块宽度不是 16 倍数的面");
        if (lease) {
            const std::size_t before = access.syncCount();
            {
                auto view = access.mapOutput(lease.value(), descriptor);
                check(view.hasValue(), "写映射成功");
                if (view) {
                    auto plane = view.value()->plane(0U);
                    check(plane.hasValue(), "取到平面");
                    if (plane) {
                        // 100 × 4 = 400 字节，对齐到 64 之后是 448。
                        check(plane.value().rowStride >
                                  static_cast<std::size_t>(descriptor.width) * 4U,
                              "行跨度大于逻辑行宽（堆对齐到 64 字节）");
                        check(plane.value().width == 100U, "宽度报的是逻辑宽度");
                        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
                            std::uint8_t* row =
                                plane.value().data + y * plane.value().rowStride;
                            for (std::uint32_t x = 0; x < descriptor.width; ++x) {
                                row[x * 4U + 0U] =
                                    static_cast<std::uint8_t>(x + y * 7U);
                                row[x * 4U + 1U] =
                                    static_cast<std::uint8_t>(255U - x);
                                row[x * 4U + 2U] = static_cast<std::uint8_t>(y);
                                row[x * 4U + 3U] = 255U;
                            }
                        }
                    }
                }
                check(access.syncCount() == before + 1U,
                      "映射时发了一次 SYNC（begin）");
            }
            // **视图析构之后才发第二次。** 把 endCpuAccess 交给调用方记得调，
            // 等于把一类不报错的数据竞争交给人去记。
            check(access.syncCount() == before + 2U,
                  "视图析构时发了第二次 SYNC（end），成对");

            // 描述超出分配要被拒绝。
            check(!access.mapOutput(lease.value(), rgba8(200, 16)),
                  "超出分配的描述被拒绝");

            auto published = std::move(lease).value().publish(pano::Completion{});
            if (published) {
                const ImageSurface surface{descriptor,
                                           std::move(published).value()};
                // ---- 回读到主机域：两端行跨度不同，必须逐行 ----
                auto landing = hostPool->acquireImage(descriptor);
                if (landing) {
                    auto landed = access.copyToHost(surface, descriptor,
                                                    std::move(landing).value());
                    check(landed.hasValue(), "回读到主机域成功");
                    if (landed) {
                        const ImageSurface onHost{descriptor,
                                                  std::move(landed).value()};
                        auto view = hostAccess->mapRead(onHost);
                        if (view) {
                            auto plane = view.value()->plane(0U);
                            bool same = plane.hasValue();
                            if (same) {
                                // 主机池是紧密排列的，堆是 448——两端跨度不同，
                                // 一次整块 memcpy 会把 padding 当像素搬过去。
                                check(plane.value().rowStride ==
                                          static_cast<std::size_t>(
                                              descriptor.width) * 4U,
                                      "主机侧是紧密排列（两端跨度确实不同）");
                                for (std::uint32_t y = 0;
                                     y < descriptor.height && same; ++y) {
                                    const std::uint8_t* row =
                                        plane.value().data +
                                        y * plane.value().rowStride;
                                    for (std::uint32_t x = 0;
                                         x < descriptor.width && same; ++x) {
                                        same = row[x * 4U + 0U] ==
                                                   static_cast<std::uint8_t>(
                                                       x + y * 7U) &&
                                            row[x * 4U + 1U] ==
                                                static_cast<std::uint8_t>(255U - x);
                                    }
                                }
                            }
                            check(same, "回读的内容逐像素正确（逐行搬运）");
                        }
                    }
                }
            }
        }
    }

    // ---- 跨域串号：四个池都从 1 开始发号 ----
    {
        auto freshDma = DmaBufResourcePool::create();
        auto freshHost = HostResourcePool::create();
        if (freshDma) {
            auto dmaFirst = freshDma.value()->acquireImage(rgba8(64, 32));
            auto hostFirst = freshHost->acquireImage(rgba8(64, 32));
            if (dmaFirst && hostFirst) {
                check(dmaFirst.value().descriptor().allocation ==
                          hostFirst.value().descriptor().allocation,
                      "两个池的第一块确实同号（夹具有效）");
                check(!freshDma.value()->imageFor(
                          hostFirst.value().descriptor()),
                      "DMA-BUF 池拒绝同号但属于主机域的描述符");
            }
        }
    }

    // Concurrent allocation/lookup/retirement models the encoder worker and producer.
    {
        auto shared = DmaBufResourcePool::create();
        if (!shared) return 1;
        std::atomic<bool> valid{true};
        std::array<std::thread, 4> workers;
        for (auto& worker : workers) worker = std::thread([&] {
            for (unsigned i = 0; i != 200; ++i) {
                auto lease = shared.value()->acquireImage(rgba8(64, 32));
                if (!lease) { valid = false; return; }
                auto image = shared.value()->imageFor(lease.value().descriptor());
                if (!image || !image.value().validate()) { valid = false; return; }
                auto published = std::move(lease).value().publish(pano::Completion{});
                if (!published || !published.value().valid()) { valid = false; return; }
                (void)shared.value()->liveBytes();
            }
        });
        for (auto& worker : workers) worker.join();
        check(valid && shared.value()->liveAllocationCount() == 0 &&
                  shared.value()->freeBlockCount() <= workers.size(),
              "并发分配、查询及释放保持代次和池容量正确");
    }

    // ---- 不认识的格式如实拒绝 ----
    {
        ImageDescriptor exotic = rgba8(64, 32);
        exotic.sample = SampleType::float16;
        exotic.bitsPerSample = 16;
        check(!pool.value()->acquireImage(exotic), "不认识的格式被拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
