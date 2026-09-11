#include "pano/platforms/rockchip/p010_unpack.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pano::platforms::rockchip {

void unpackMpp10BitRowScalar(const std::uint8_t* source, std::uint16_t* destination,
                             std::size_t width) {
    std::size_t x = 0;
    // 四个紧凑的 10 bit 分量正好占五个字节。
    for (; x + 4 <= width; x += 4, source += 5) {
        destination[x] = std::uint16_t(
            (unsigned(source[0]) | ((unsigned(source[1]) & 3) << 8)) << 6);
        destination[x + 1] = std::uint16_t(
            ((unsigned(source[1]) >> 2) | ((unsigned(source[2]) & 15) << 6)) << 6);
        destination[x + 2] = std::uint16_t(
            ((unsigned(source[2]) >> 4) | ((unsigned(source[3]) & 63) << 4)) << 6);
        destination[x + 3] = std::uint16_t(
            ((unsigned(source[3]) >> 6) | (unsigned(source[4]) << 2)) << 6);
    }
    // 宽度是偶数，所以剩下的要么是零个要么是两个分量。
    if (x < width) {
        destination[x] = std::uint16_t(
            (unsigned(source[0]) | ((unsigned(source[1]) & 3) << 8)) << 6);
        destination[x + 1] = std::uint16_t(
            ((unsigned(source[1]) >> 2) | ((unsigned(source[2]) & 15) << 6)) << 6);
    }
}

void unpackMpp10BitRow(const std::uint8_t* source, std::uint16_t* destination,
                       std::size_t width) {
#if defined(__aarch64__)
    // 十六个分量正好消费 20 个源字节。第二次加载从 src+12 起读 8 字节，触及
    // src+19，仍在这 20 字节之内——包括一行的最后一块。
    const uint8x16_t lowIndices = {0,  1,  2,  3,  5,  6,  7,  8,
                                   10, 11, 12, 13, 15, 20, 21, 22};
    const uint8x16_t highIndices = {1,  2,  3,  4,  6,  7,  8,  9,
                                    11, 12, 13, 14, 20, 21, 22, 23};
    const int16x8_t shifts = {6, 4, 2, 0, 6, 4, 2, 0};
    const auto mask = vdupq_n_u16(0xffc0);
    while (width >= 16) {
        uint8x16x2_t bytes;
        bytes.val[0] = vld1q_u8(source);
        bytes.val[1] = vcombine_u8(vld1_u8(source + 12), vdup_n_u8(0));
        const auto low = vqtbl2q_u8(bytes, lowIndices);
        const auto high = vqtbl2q_u8(bytes, highIndices);
        const auto first =
            vorrq_u16(vmovl_u8(vget_low_u8(low)), vshll_n_u8(vget_low_u8(high), 8));
        const auto second =
            vorrq_u16(vmovl_u8(vget_high_u8(low)), vshll_n_u8(vget_high_u8(high), 8));
        vst1q_u16(destination, vandq_u16(vshlq_u16(first, shifts), mask));
        vst1q_u16(destination + 8, vandq_u16(vshlq_u16(second, shifts), mask));
        source += 20;
        destination += 16;
        width -= 16;
    }
#endif
    unpackMpp10BitRowScalar(source, destination, width);
}

bool vectorizedUnpackAvailable() noexcept {
#if defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

}  // namespace pano::platforms::rockchip
