#pragma once

// 普通模型的可移植定点核。
//
// 这是**功能基线**：平台 provider 可以加速这些阶段，但缺加速时这里必须仍然
// 算出完整正确的结果。算术是从锁定的模型反推出来的，逐字保留：
//
//   - 有限 binary16 输入；次正规数使用有效指数 -14，不重新规格化尾数；
//   - 定点和转 binary16 时就近舍入，平局远离零；
//   - 系数舍入到偶数，而水平/垂直方向的定点和平局远离零——两处规则不同。
//
// 行并行不影响结果：各行写入互不重叠的输出，因此并行与串行逐位相同。

#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::platforms::host {

inline std::int64_t fixed16Product(std::uint16_t a,std::uint16_t b) noexcept {
    const unsigned ea=(a>>10)&31, eb=(b>>10)&31;
    if((ea?ea:1)+(eb?eb:1)<14)return 0;
    const std::uint64_t ma=(a&1023)+(ea?1024:0), mb=(b&1023)+(eb?1024:0);
    const std::uint64_t product=ma*mb;
    const int shift=int(ea?ea:1)+int(eb?eb:1)-34;
    const std::uint64_t magnitude=shift>=0?product<<shift:(product+(UINT64_C(1)<<(-shift-1)))>>(-shift);
    return (a^b)&0x8000?-static_cast<std::int64_t>(magnitude):static_cast<std::int64_t>(magnitude);
}
// Fixed 16-fraction-bit sum -> binary16, nearest with ties away from zero.
// Sums produced by the bounded internal kernels cannot overflow int64_t.
inline std::uint16_t fixed16ToHalf(std::int64_t value) noexcept {
    const auto sign=std::uint16_t(value<0?0x8000:0);
    std::uint64_t magnitude=value<0?std::uint64_t(-(value+1))+1:std::uint64_t(value);
    if(magnitude<4)return sign|std::uint16_t(magnitude<<8);
    unsigned leading=0;
    for(auto bits=magnitude;bits>>=1;)++leading;
    std::uint64_t significand=leading>10?(magnitude+(UINT64_C(1)<<(leading-11)))>>(leading-10):magnitude<<(10-leading);
    if(significand==2048){significand=1024;++leading;}
    if(leading>=32)return sign|0x7c00;
    return sign|std::uint16_t((leading-1)<<10)|std::uint16_t(significand-1024);
}

// 稠密或 depthwise 卷积的几何。
struct Fixed16Geometry {
    std::size_t width;
    std::size_t height;
    std::size_t channels;
    std::size_t outputs;
    std::size_t kernel;
    std::size_t stride;
    std::size_t padding;
    std::size_t groups;
};

// CPU 与 GLES 可分离上采样共用的轴设置。
struct InterpolationAxis {
    std::size_t low;
    std::size_t high;
    std::uint16_t nearWeight;
    std::uint16_t farWeight;
};

// 尺寸落在 [1, 8192] 之外时返回空。不含任何图像或模型相关数据。
std::vector<InterpolationAxis> interpolationAxisFor(std::size_t size);

// NCHW batch-one、align-corners 的 2 倍插值。
Result<std::vector<std::uint16_t>> upsampleFixed16(
    const std::vector<std::uint16_t>& input, std::size_t width,
    std::size_t height, std::size_t channels);

enum class Elementwise { cast, add, subtract, multiply, relu, concatenate };

// 有限 float32 输入；二元操作的右操作数与左操作数等长或为标量。
// 拼接是连续的 batch-one NCHW 通道拼接。
Result<std::vector<std::uint16_t>> elementwiseHalf(
    const std::vector<float>& input, const std::vector<float>& other,
    Elementwise operation);

Result<std::vector<std::uint16_t>> convFixed16(
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias, const Fixed16Geometry& geometry);

// 三个固定阶段。几何是模型的一部分，不是可调参数。
Result<std::vector<std::uint16_t>> firstConvFixed16(
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias);
Result<std::vector<std::uint16_t>> secondConvFixed16(
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias);
Result<std::vector<std::uint16_t>> thirdConvFixed16(
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias);

}  // namespace pano::platforms::host
