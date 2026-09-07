#pragma once
#include "panostitchkit/high_precision_tensor.hpp"
#include <cstring>
namespace hp_tensor_fixture {
struct Input {
    std::vector<std::uint8_t> bytes;
    std::size_t width, height, stride;
    panostitchkit::PixelFormat format;
    panostitchkit::ConstImageView view() const { return {bytes.data(),width,height,stride,format}; }
};
inline Input input(std::size_t width, std::size_t height, bool bgra) {
    Input in{{},width,height,width*4+13,bgra?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8};
    in.bytes.resize(in.stride*height, 0xcd);
    for(std::size_t y=0;y<height;++y)for(std::size_t x=0;x<width;++x)for(unsigned c=0;c<4;++c)
        in.bytes[y*in.stride+x*4+c]=std::uint8_t(x+37*y+61*c);
    return in;
}
inline std::uint64_t hash(const std::vector<float>& data) {
    std::uint64_t h=14695981039346656037ULL;
    for(float f:data){std::uint32_t b;std::memcpy(&b,&f,4);for(unsigned i=0;i<4;++i)h=(h^((b>>(8*i))&255))*1099511628211ULL;}
    return h;
}
inline constexpr std::size_t shapes[][2]={{1,1},{2,1},{3,1},{4,1},{5,1},{6,1},{7,1},{8,1},{9,1},{3,3},{7,3},{17,5},{256,1},{257,3},{768,96},{3840,384}};
}
