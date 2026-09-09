#pragma once
#include <cstdint>
#include <vector>
#include "panostitchkit/status.hpp"
namespace panostitchkit::internal {
// Arithmetic observed in the locked ordinary model; the complete research graph
// matches the first three native fixtures with this convolution/upsample policy.
// Finite binary16 inputs are required; subnormals use effective exponent -14
// without renormalizing their mantissa. Arbitrary input parity remains unproven.
inline std::int64_t ordinaryFirstFixed16Product(std::uint16_t a,std::uint16_t b) noexcept {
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
inline std::uint16_t ordinaryFixed16ToHalf(std::int64_t value) noexcept {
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
// Internal research geometry for dense or depthwise convolutions.
struct OrdinaryFixed16Geometry {
    std::size_t width,height,channels,outputs,kernel,stride,padding,groups;
};
// Shared mathematical axis setup for CPU and GLES separable upsampling.
struct OrdinaryInterpolationAxis {std::size_t low,high;std::uint16_t near_weight,far_weight;};
// Empty for sizes outside [1,8192]. No image/model-dependent data.
std::vector<OrdinaryInterpolationAxis> ordinaryInterpolationAxis(std::size_t size);
// NCHW batch-one, align-corners 2x interpolation. Coefficients round to even;
// horizontal and vertical fixed16 sums round to half with ties away.
Result<std::vector<std::uint16_t>> ordinaryUpsampleFixed16(
    const std::vector<std::uint16_t>& input,std::size_t width,std::size_t height,std::size_t channels);
enum class OrdinaryElementwise {cast,add,subtract,multiply,relu,concatenate};
// Finite float32 input; binary operands are equal-sized or scalar on the right.
// Concatenation is contiguous batch-one NCHW channel concatenation.
Result<std::vector<std::uint16_t>> ordinaryElementwiseHalf(
    const std::vector<float>& input,const std::vector<float>& other,OrdinaryElementwise operation);
Result<std::vector<std::uint16_t>> ordinaryConvFixed16(
    const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias,const OrdinaryFixed16Geometry& geometry);
// Second/third stages consume ReLU half features [1,32,48,480]. Weights are
// [32,32,3,3] and [32,32,1,1], respectively. Outputs retain signed preactivation.
Result<std::vector<std::uint16_t>> ordinarySecondConvFixed16(
    const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias);
Result<std::vector<std::uint16_t>> ordinaryThirdConvFixed16(
    const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias);
// NCHW input [1,6,96,960], weights [32,6,3,3], bias [32]. Signed output
// [1,32,48,480], stride 2 / zero pad 1. Internal until the entire NN is ported.
Result<std::vector<std::uint16_t>> ordinaryFirstConvFixed16(
    const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias);
}
