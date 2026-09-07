#include "panostitchkit/high_precision_prepare.hpp"
#include "panostitchkit/high_precision_tensor.hpp"
#include <algorithm>
#include <cmath>
#include <climits>
namespace panostitchkit {
Result<Image> downsampleDjiHighPrecisionPyramid(ConstImageView image) {
    auto status = image.validate();
    if (!status) return status;
    if (image.format != PixelFormat::bgra8 && image.format != PixelFormat::rgba8)
        return Status::error(ErrorCode::unsupported, "HighPrecision pyramid requires BGRA8 or RGBA8");
    if (image.width < 2 || image.height < 2)
        return Status::error(ErrorCode::invalid_argument, "HighPrecision pyramid needs both dimensions >=2");
    auto output = Image::allocate(image.width / 2, image.height / 2, image.format);
    if (!output) return output.status();
    constexpr unsigned weights[] = {1,4,6,4,1};
    // Coordinates lie within two pixels of the edge; avoid signed casts of
    // potentially large dimensions and preserve reflect-101 (edge not repeated).
    const auto coordinate = [](std::size_t center, int offset, std::size_t size) {
        if (offset < 0) {
            const auto distance = std::size_t(-offset);
            return center >= distance ? center-distance : (distance-center) % (2*(size-1));
        }
        const auto distance = std::size_t(offset);
        return distance < size-center ? center+distance : size-2-(distance-(size-center));
    };
    for (std::size_t y=0; y<output.value().height; ++y)
        for (std::size_t x=0; x<output.value().width; ++x)
            for (std::size_t c=0; c<4; ++c) {
                unsigned sum=0;
                for (int ky=-2; ky<=2; ++ky) {
                    const auto sy=coordinate(2*y,ky,image.height);
                    for (int kx=-2; kx<=2; ++kx) {
                        const auto sx=coordinate(2*x,kx,image.width);
                        sum+=weights[ky+2]*weights[kx+2]*image.data[sy*image.row_stride+sx*4+c];
                    }
                }
                output.value().pixels[y*output.value().row_stride+x*4+c]=std::uint8_t((sum+128)>>8);
            }
    return output;
}

namespace {
struct AreaTerm { std::size_t source; float weight; };
using AreaTable = std::vector<std::vector<AreaTerm>>;
AreaTable areaTable(std::size_t source, std::size_t target) {
    const double scale = 1.0 / (double(target) / double(source));
    AreaTable table(target);
    for (std::size_t d=0; d<target; ++d) {
        volatile double beginProduct = double(d)*scale;
        const double begin = beginProduct, end = begin+scale;
        const double cell = std::min(scale, double(source)-begin);
        const auto last = std::min(std::size_t(std::floor(end)), source-1);
        const auto first = std::min(std::size_t(std::ceil(begin)), last);
        if (double(first)-begin > 1e-3)
            table[d].push_back({first-1,float((double(first)-begin)/cell)});
        for (auto s=first; s<last; ++s) table[d].push_back({s,float(1.0/cell)});
        if (end-double(last)>1e-3)
            table[d].push_back({last,float(std::min(std::min(end-double(last),1.0),cell)/cell)});
    }
    return table;
}
std::uint8_t areaRound(float value) {
    if (value<=0) return 0;
    if (value>=255) return 255;
    const float low=std::floor(value), fraction=value-low;
    const auto integer=static_cast<unsigned>(low);
    return std::uint8_t(integer+(fraction>0.5f||(fraction==0.5f&&(integer&1))));
}
}
Result<Image> resizeDjiHighPrecisionArea(ConstImageView image,
    std::size_t width, std::size_t height) {
    auto valid=image.validate(); if (!valid) return valid;
    if (image.format!=PixelFormat::bgra8&&image.format!=PixelFormat::rgba8)
        return Status::error(ErrorCode::unsupported,"HighPrecision area resize requires four byte channels");
    if (!width||!height||width>image.width||height>image.height)
        return Status::error(ErrorCode::invalid_argument,"HighPrecision area resize requires nonzero downscale dimensions");
    if (image.width>INT_MAX/4||image.height>INT_MAX)
        return Status::error(ErrorCode::out_of_bounds,"HighPrecision area resize exceeds native dimensions");
    auto result=Image::allocate(width,height,image.format);if(!result)return result.status();
    if (image.width%width==0&&image.height%height==0) {
        const auto sx=image.width/width, sy=image.height/height;
        if (sx>std::size_t(INT_MAX)/255/sy)
            return Status::error(ErrorCode::out_of_bounds,"HighPrecision area integer accumulator overflow");
        const float scale=1.f/float(sx*sy);
        for(std::size_t y=0;y<height;++y)for(std::size_t x=0;x<width;++x)for(unsigned c=0;c<4;++c){
            unsigned sum=0;
            for(std::size_t iy=0;iy<sy;++iy)for(std::size_t ix=0;ix<sx;++ix)
                sum+=image.data[(y*sy+iy)*image.row_stride+(x*sx+ix)*4+c];
            result.value().pixels[(y*width+x)*4+c]=sx==2&&sy==2?std::uint8_t((sum+2)>>2):areaRound(float(sum)*scale);
        }
    } else {
        const auto xt=areaTable(image.width,width), yt=areaTable(image.height,height);
        for(std::size_t y=0;y<height;++y)for(std::size_t x=0;x<width;++x)for(unsigned c=0;c<4;++c){
            float sum=0;
            for(const auto& ay:yt[y]) {
                float horizontal=0;
                for(const auto& ax:xt[x]) {
                    volatile float product=float(image.data[ay.source*image.row_stride+ax.source*4+c])*ax.weight;
                    horizontal=horizontal+product;
                }
                volatile float product=horizontal*ay.weight;
                sum=sum+product;
            }
            result.value().pixels[(y*width+x)*4+c]=areaRound(sum);
        }
    }
    return result;
}
Result<DjiHighPrecisionPreparedImage> prepareDjiHighPrecisionImage(ConstImageView image) {
    auto valid=image.validate();if(!valid)return valid;
    if(image.width<1536||image.height<192)
        return Status::error(ErrorCode::unsupported,"HighPrecision input is smaller than its two-stage downscale contract");
    auto pyramid=downsampleDjiHighPrecisionPyramid(image);if(!pyramid)return pyramid.status();
    auto resized=resizeDjiHighPrecisionArea(pyramid.value().view());if(!resized)return resized.status();
    auto color=packDjiHighPrecisionTensor(resized.value().view());if(!color)return color.status();
    auto mask=packDjiHighPrecisionTensor(resized.value().view(),true);if(!mask)return mask.status();
    return DjiHighPrecisionPreparedImage{std::move(resized).value(),std::move(color).value(),std::move(mask).value()};
}
}
