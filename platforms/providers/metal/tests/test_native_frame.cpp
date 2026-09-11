// Metal 原生 BGRA 帧与有界池的契约测试。
//
// 三件事各自会以静默的方式出错，所以逐条钉住：
//
//   槽的复用   空闲判定是 lease 的引用计数为 1。判错了会把一张仍被采样的纹理
//              交给下一帧——不报错，只是画面错。
//   失败闭合   池满时必须返回错误，既不覆盖也不扩容。扩容会把"下游没释放"变成
//              静默的内存增长。
//   行对齐     staging buffer 的行跨度按 max(256, 设备查询) 补齐。上传再读回
//              必须**逐字节**相同。
//
// 关于最后一条要说清一件事：反向验证把跨度改成完全不对齐的行长，这里**一条都
// 没失败**。查下来 M1 Max 对这三种格式的 minimumLinearTextureAlignment 一律返回
// 16，恒小于 256 的下限，而 blit 本身只要求是像素大小的整数倍。所以这些用例覆盖
// 的是"行跨度换算正确"，**不是**"对齐规则正确"——后者在手边这台设备上没有可观测
// 的后果，详见 native_frame.hpp 的说明。

#include <cstdio>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "pano/platforms/metal/native_frame.hpp"

namespace {

using namespace pano::platforms::metal;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::uint8_t pattern(std::size_t x, std::size_t y, std::size_t channel) {
    return static_cast<std::uint8_t>((x * 13U + y * 41U + channel * 71U + 7U) & 0xFFU);
}

void testPoolWithoutContext() {
    std::printf("未初始化的上下文\n");
    MetalContext context;
    NativeBgraPool pool(context);
    check(!pool.acquire(16, 16), "上下文未就绪时取槽被拒绝");
    check(pool.slotCount() == 0, "被拒绝的调用没有创建槽");
    check(static_cast<bool>(pool.setCapacity(4)), "还没取过槽时可以改容量");
    check(!pool.setCapacity(0), "容量为零被拒绝");
    check(!pool.setCapacity(65), "容量过大被拒绝");
    check(pool.capacity() == 4, "被拒绝的设定没有改掉容量");
}

void testPoolSemantics(MetalContext& context) {
    std::printf("有界池的语义\n");
    NativeBgraPool pool(context);
    check(pool.capacity() == 3, "默认容量是三个槽");

    auto first = pool.acquire(64, 32);
    check(static_cast<bool>(first), "取到第一张");
    if (!first) return;
    check(first.value().width() == 64 && first.value().height() == 32,
          "尺寸与请求一致");
    check(first.value().texture() != nullptr, "拿到了纹理");
    check(pool.slotCount() == 1 && pool.inUseCount() == 1, "一个槽，正在使用");
    check(!pool.setCapacity(4), "取过槽之后不能再改容量");

    auto second = pool.acquire(64, 32);
    auto third = pool.acquire(64, 32);
    check(second && third, "取到第二、第三张");
    check(!second || !third ||
              (first.value().texture() != second.value().texture() &&
               second.value().texture() != third.value().texture()),
          "三张是不同的纹理");
    check(pool.slotCount() == 3 && pool.inUseCount() == 3, "三个槽全在使用");

    auto fourth = pool.acquire(64, 32);
    check(!fourth, "槽满时失败闭合，而不是扩容或覆盖");
    check(pool.slotCount() == 3, "被拒绝的调用没有新建槽");

    // 释放一张之后，那个槽才回到池里。
    void* freedTexture = second ? second.value().texture() : nullptr;
    second = pano::Result<NativeBgraFrame>(NativeBgraFrame{});
    check(pool.inUseCount() == 2, "释放之后正在使用的数量减一");
    auto reused = pool.acquire(64, 32);
    check(static_cast<bool>(reused), "释放之后能再取到");
    check(reused && reused.value().texture() == freedTexture,
          "同尺寸时复用的是那一张纹理，不是新建的");
    check(pool.slotCount() == 3, "复用没有新建槽");

    // 换尺寸：同一个槽会重建纹理。
    reused = pano::Result<NativeBgraFrame>(NativeBgraFrame{});
    auto resized = pool.acquire(48, 24);
    check(static_cast<bool>(resized), "换尺寸后仍能取到");
    check(resized && resized.value().width() == 48 && resized.value().height() == 24,
          "重建后的尺寸是新的");
    check(pool.slotCount() == 3, "重建没有新建槽");

    check(!pool.acquire(0, 16) && !pool.acquire(16, 0), "零尺寸被拒绝");
}

void testRoundTrip(MetalContext& context) {
    std::printf("上传与读回\n");
    MetalResourceCache cache(context.runtime(), context.device());
    NativeBgraPool pool(context);
    NativeTransferCounters counters;

    // 宽度取 50：行长 200 字节，会被补齐到设备要求的对齐（至少 256）。
    // 行长本身就对齐的宽度测不出跨度有没有用对。
    for (const auto size : {std::pair<std::size_t, std::size_t>{50, 34},
                            std::pair<std::size_t, std::size_t>{64, 16},
                            std::pair<std::size_t, std::size_t>{129, 7}}) {
        const std::size_t width = size.first;
        const std::size_t height = size.second;
        const std::string tag =
            std::to_string(width) + "x" + std::to_string(height);
        // 源的行跨度故意比行长大：搬运必须按声明的跨度取行。
        const std::size_t sourceStride = width * 4U + 37U;
        std::vector<std::uint8_t> source(sourceStride * height, 0xA5U);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                for (std::size_t c = 0; c < 4U; ++c) {
                    source[y * sourceStride + x * 4U + c] = pattern(x, y, c);
                }
            }
        }
        auto uploaded = uploadNativeBgra(context, cache, pool, source, width, height,
                                         sourceStride, counters);
        if (!uploaded) {
            check(false, tag + "：上传成功");
            std::printf("      %s\n", std::move(uploaded).error().message().c_str());
            continue;
        }
        const std::size_t readStride = width * 4U + 11U;
        std::vector<std::uint8_t> readBack(readStride * height, 0x5AU);
        if (auto status = readBackNativeBgra(context, cache, uploaded.value(),
                                             readBack, readStride, counters);
            !status) {
            check(false, tag + "：读回成功");
            std::printf("      %s\n", std::move(status).error().message().c_str());
            continue;
        }
        std::size_t same = 0;
        std::size_t paddingIntact = 0;
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                for (std::size_t c = 0; c < 4U; ++c) {
                    if (readBack[y * readStride + x * 4U + c] == pattern(x, y, c)) {
                        ++same;
                    }
                }
            }
            for (std::size_t at = width * 4U; at < readStride; ++at) {
                if (readBack[y * readStride + at] == 0x5AU) ++paddingIntact;
            }
        }
        const std::size_t total = width * height * 4U;
        if (same != total) {
            std::printf("      逐字节吻合 %zu/%zu\n", same, total);
        }
        check(same == total, tag + "：上传再读回逐字节相同");
        check(paddingIntact == (readStride - width * 4U) * height,
              tag + "：读回没有越过目标的行长写进补齐区");
    }

    check(counters.bgraUploads == 3 && counters.bgraReadbacks == 3,
          "两个方向的计数各自累加");

    // 非空洞性：图案必须真的在变化。
    check(pattern(0, 0, 0) != pattern(1, 0, 0) && pattern(0, 0, 0) != pattern(0, 1, 0),
          "图案沿 x 与 y 都在变化");

    // 拒绝路径
    std::vector<std::uint8_t> tiny(16, 0);
    check(!uploadNativeBgra(context, cache, pool, tiny, 64, 64, 256, counters),
          "源缓冲装不下声明的尺寸时被拒绝");
    auto frame = pool.acquire(8, 8);
    if (frame) {
        std::vector<std::uint8_t> small(8 * 4 * 8 - 1, 0);
        check(!readBackNativeBgra(context, cache, frame.value(), small, 32, counters),
              "目标缓冲装不下时被拒绝");
    }
    check(!readBackNativeBgra(context, cache, NativeBgraFrame{}, tiny, 4, counters),
          "无效的 frame 被拒绝");
}

}  // namespace

int main() {
    testPoolWithoutContext();

    MetalContext context;
    if (auto ready = context.initialize(""); !ready) {
        std::printf("\n这台机器上没有可用的 Metal：%s\n",
                    std::move(ready).error().message().c_str());
        std::printf("provider 的契约要求这种情况返回错误而不是崩溃——已满足。\n");
        return failures == 0 ? 77 : 1;
    }

    testPoolSemantics(context);
    testRoundTrip(context);

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
