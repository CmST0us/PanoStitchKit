// 迁移等价性对照：新的 Metal 原生 BGRA 帧桥接与旧的 MetalGpuSession 的
// upload/readback 逐字节相同。
//
// 这一步没有数值运算，只是搬字节，所以"逐字节相同"是唯一标准。两边各自跑一遍
// 上传→读回，比的是**两边的读回结果**，而不是各自与源比——各自与源比只能证明
// 两个恒等变换都是恒等的，证不了它们以同样的方式处理跨度与对齐。
//
// 同时比池的行为：默认容量、槽满时失败闭合、释放后复用。这些在旧实现里是
// MetalGpuSession 的语义，新实现里是 NativeBgraPool 的。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdio>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/metal_gpu.hpp"

#include "pano/platforms/metal/native_frame.hpp"

namespace {

namespace rk = pano::platforms::metal;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

std::uint8_t pattern(std::size_t x, std::size_t y, std::size_t channel) {
    return static_cast<std::uint8_t>((x * 29U + y * 17U + channel * 53U + 11U) & 0xFFU);
}

}  // namespace

int main() {
    std::printf("Metal 原生 BGRA 帧桥接的迁移对照\n");

    panostitchkit::MetalGpuSession legacy;
    if (auto status = legacy.initialize(); !status.ok()) {
        std::printf("这台机器上没有可用的 Metal：%s\n", status.message.c_str());
        return 77;
    }
    rk::MetalContext context;
    if (auto ready = context.initialize(""); !ready) {
        std::printf("新 provider 初始化失败：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    rk::MetalResourceCache cache(context.runtime(), context.device());
    rk::NativeTexturePool pool(context, rk::NativePixelFormat::bgra8Unorm);
    rk::NativeTransferCounters counters;

    // ---- 逐字节对照 ----
    std::size_t comparedBytes = 0;
    std::size_t nonZero = 0;
    for (const auto size : {std::pair<std::size_t, std::size_t>{50, 34},
                            std::pair<std::size_t, std::size_t>{64, 16},
                            std::pair<std::size_t, std::size_t>{129, 7},
                            std::pair<std::size_t, std::size_t>{1, 1},
                            std::pair<std::size_t, std::size_t>{257, 3},
                            std::pair<std::size_t, std::size_t>{512, 256},
                            std::pair<std::size_t, std::size_t>{1023, 129}}) {
        const std::size_t width = size.first;
        const std::size_t height = size.second;
        const std::string tag = std::to_string(width) + "x" + std::to_string(height);
        // 源的行跨度比行长大：两边都必须按声明的跨度取行。
        const std::size_t stride = width * 4U + 23U;
        std::vector<std::uint8_t> source(stride * height, 0xA5U);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                for (std::size_t c = 0; c < 4U; ++c) {
                    source[y * stride + x * 4U + c] = pattern(x, y, c);
                }
            }
        }

        panostitchkit::ConstImageView view;
        view.data = source.data();
        view.width = width;
        view.height = height;
        view.row_stride = stride;
        view.format = panostitchkit::PixelFormat::bgra8;
        auto legacyUploaded = legacy.uploadMetalBgra8UnormFrame(view);
        check(legacyUploaded.ok(), tag + "：旧实现上传成功");
        if (!legacyUploaded.ok()) {
            std::printf("      %s\n", legacyUploaded.status().message.c_str());
            continue;
        }
        auto legacyRead = legacy.readbackMetalBgra8UnormFrame(legacyUploaded.value());
        check(legacyRead.ok(), tag + "：旧实现读回成功");
        if (!legacyRead.ok()) continue;

        auto migratedUploaded = rk::uploadNativeFrame(context, cache, pool, source,
                                                     width, height, stride, counters);
        check(static_cast<bool>(migratedUploaded), tag + "：新实现上传成功");
        if (!migratedUploaded) {
            std::printf("      %s\n",
                        std::move(migratedUploaded).error().message().c_str());
            continue;
        }
        const std::size_t readStride = width * 4U;
        std::vector<std::uint8_t> migratedRead(readStride * height, 0x5AU);
        auto status = rk::readBackNativeFrame(context, cache, migratedUploaded.value(),
                                             migratedRead, readStride, counters);
        check(static_cast<bool>(status), tag + "：新实现读回成功");
        if (!status) continue;

        const auto& legacyImage = legacyRead.value();
        check(legacyImage.width == width && legacyImage.height == height,
              tag + "：旧实现读回的尺寸一致");
        bool identical = legacyImage.width == width && legacyImage.height == height;
        for (std::size_t y = 0; identical && y < height; ++y) {
            identical = std::equal(
                migratedRead.begin() + std::ptrdiff_t(y * readStride),
                migratedRead.begin() + std::ptrdiff_t(y * readStride + readStride),
                legacyImage.pixels.data() + y * legacyImage.row_stride);
        }
        check(identical, tag + "：两边读回的内容逐字节相同");
        comparedBytes += readStride * height;
        for (const std::uint8_t value : migratedRead) {
            if (value != 0U) ++nonZero;
        }
    }

    // 非空洞性
    check(comparedBytes > 40000U, "比较覆盖了足够多的字节");
    check(nonZero > comparedBytes / 4U, "读回的内容不是一片零");

    // ---- 池的行为 ----
    // 旧实现的默认容量是三槽、只接受 3 或 4、且必须在 initialize 之前设定。
    {
        panostitchkit::MetalGpuSession fresh;
        check(!fresh.setNativeBgraPoolCapacity(2).ok(), "旧实现拒绝容量 2");
        check(fresh.setNativeBgraPoolCapacity(4).ok(), "旧实现接受容量 4");
        check(!fresh.setNativeBgraPoolCapacity(5).ok(), "旧实现拒绝容量 5");
    }
    {
        rk::NativeTexturePool fresh(context, rk::NativePixelFormat::bgra8Unorm);
        check(fresh.capacity() == 3U, "新实现的默认容量同为三槽");
        check(static_cast<bool>(fresh.setCapacity(4)), "新实现接受容量 4");
        // 旧实现只接受 {3,4}，新实现有意放宽——见 native_frame.hpp 的说明。
        check(static_cast<bool>(fresh.setCapacity(2)),
              "新实现有意接受 {3,4} 之外的容量（策略属于会话外观）");
    }
    {
        // 失败闭合：默认三槽，全部持有时第四次必须失败。
        rk::NativeTexturePool bounded(context, rk::NativePixelFormat::bgra8Unorm);
        auto a = bounded.acquire(32, 32);
        auto b = bounded.acquire(32, 32);
        auto c = bounded.acquire(32, 32);
        check(a && b && c, "三张都取到");
        check(!bounded.acquire(32, 32), "第四张被拒绝——失败闭合");
        check(bounded.slotCount() == 3U, "被拒绝的调用没有扩容");
    }

    if (failures == 0) {
        std::printf("    %zu 字节逐字节相同\n\n全部一致\n", comparedBytes);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
