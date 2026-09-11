// MPP 紧凑 10 bit 解包的契约测试。
//
// 这里钉住的是**两条实现彼此逐位相同**，而不是各自对一个参考值。NEON 与标量
// 不是快慢两档：它们是同一个函数的两种写法，差一位就是解码出来的像素差一位。
//
// 另外两条性质也是承重的：低 6 位必须为零（P010 的有效位在高 10 位），以及
// NEON 那条的读取不越出 `ceil(width * 10 / 8)` 字节——它一次读 20 字节里的
// src+12..src+19，正好压在边界上，越界会在行尾读到下一行甚至分配之外。

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "pano/platforms/rockchip/p010_unpack.hpp"

namespace {

using namespace pano::platforms::rockchip;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what);
    if (!ok) ++failures;
}

std::size_t packedBytes(std::size_t width) { return (width * 10U + 7U) / 8U; }

}  // namespace

int main() {
    std::printf("MPP 紧凑 10 bit 解包\n");
    std::printf("    向量化路径：%s\n",
                vectorizedUnpackAvailable() ? "有（NEON）" : "无，两条都是标量");

    std::mt19937 rng(0x10b17u);
    std::uniform_int_distribution<unsigned> byteValue(0, 255);

    bool identical = true;
    bool lowBitsZero = true;
    bool untouchedTail = true;
    std::size_t compared = 0;
    std::size_t nonZero = 0;
    std::size_t pastVectorBlock = 0;  // 宽度不是 16 的倍数，尾部走标量
    std::size_t exactVectorBlock = 0;
    std::size_t belowVectorBlock = 0;

    for (std::size_t width = 2; width <= 128; width += 2) {
        for (int trial = 0; trial < 40; ++trial) {
            // 源缓冲之后放一段哨兵：向量化路径若多读，改动会显示在这里。
            const std::size_t bytes = packedBytes(width);
            std::vector<std::uint8_t> source(bytes + 64, 0xC7U);
            for (std::size_t index = 0; index < bytes; ++index) {
                source[index] = static_cast<std::uint8_t>(byteValue(rng));
            }
            const std::vector<std::uint8_t> untouched(source.begin() + bytes,
                                                      source.end());

            std::vector<std::uint16_t> viaScalar(width, 0x1234U);
            std::vector<std::uint16_t> viaBest(width, 0x4321U);
            unpackMpp10BitRowScalar(source.data(), viaScalar.data(), width);
            unpackMpp10BitRow(source.data(), viaBest.data(), width);

            if (viaScalar != viaBest) identical = false;
            if (!std::equal(source.begin() + bytes, source.end(), untouched.begin())) {
                untouchedTail = false;
            }
            for (const std::uint16_t value : viaBest) {
                if ((value & 0x003FU) != 0U) lowBitsZero = false;
                if (value != 0U) ++nonZero;
            }
            ++compared;
            if (width % 16U == 0U) {
                ++exactVectorBlock;
            } else if (width > 16U) {
                ++pastVectorBlock;
            } else {
                ++belowVectorBlock;
            }
        }
    }

    check(identical, "NEON 与标量两条路径逐位相同");
    check(lowBitsZero, "低 6 位全为零");
    check(untouchedTail, "源缓冲之后的字节没有被改写");

    // 读越界不会改动任何字节，所以上面那条**证明不了**读取的边界。真正能证明的
    // 只有守护页：把紧凑行贴着一个 PROT_NONE 的页尾放，多读一个字节就是 SIGSEGV。
    // NEON 那条一次读 20 字节里的 src+12..src+19，正好压在边界上。
    // 越界会以 SIGSEGV/SIGBUS 收场，先把已有结果刷出去，免得崩溃吞掉诊断。
    std::fflush(stdout);
    {
        const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        auto* region = static_cast<std::uint8_t*>(
            ::mmap(nullptr, page * 2U, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (region == MAP_FAILED) {
            check(false, "分配守护页");
        } else {
            const bool guarded = ::mprotect(region + page, page, PROT_NONE) == 0;
            check(guarded, "第二页设为不可访问");
            if (guarded) {
                bool survived = true;
                for (std::size_t width = 2; width <= 128 && survived; width += 2) {
                    const std::size_t bytes = packedBytes(width);
                    std::uint8_t* row = region + page - bytes;
                    for (std::size_t index = 0; index < bytes; ++index) {
                        row[index] = static_cast<std::uint8_t>(byteValue(rng));
                    }
                    std::vector<std::uint16_t> out(width, 0);
                    unpackMpp10BitRow(row, out.data(), width);
                    std::vector<std::uint16_t> reference(width, 0);
                    unpackMpp10BitRowScalar(row, reference.data(), width);
                    if (out != reference) survived = false;
                }
                check(survived, "紧贴守护页时两条路径仍逐位相同且未越界读取");
            }
            ::munmap(region, page * 2U);
        }
    }
    // 非空洞性：三类宽度都要出现，否则"相同"可能只覆盖了其中一条分支。
    check(exactVectorBlock > 0 && pastVectorBlock > 0 && belowVectorBlock > 0,
          "宽度覆盖了 16 的倍数、带标量尾部、以及短于一个向量块三种情形");
    check(nonZero > compared * 10, "解包结果不是一片零");

    // 边界：最小宽度 2（只有标量的两分量尾部），以及正好一个向量块 16。
    const std::uint8_t twoComponents[] = {0xFFU, 0xFFU, 0xFFU};
    std::uint16_t pair[2] = {0, 0};
    unpackMpp10BitRow(twoComponents, pair, 2);
    check(pair[0] == 0xFFC0U && pair[1] == 0xFFC0U,
          "全 1 的两个分量解出 0xFFC0");
    const std::uint8_t zeros[3] = {0, 0, 0};
    unpackMpp10BitRow(zeros, pair, 2);
    check(pair[0] == 0U && pair[1] == 0U, "全 0 的两个分量解出 0");

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
