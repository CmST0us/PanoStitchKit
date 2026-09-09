#include "internal/nn_fixed16.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace panostitchkit::internal {
namespace {
std::uint16_t halfAway(float value) {
    std::uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
    const auto sign=std::uint16_t((bits>>16)&0x8000);
    const int exponent=int((bits>>23)&255)-127;
    if(exponent < -25)return sign;
    if(exponent > 15)return sign|0x7c00;
    const std::uint32_t significand=(bits&0x7fffff)|0x800000;
    const unsigned shift=exponent < -14 ? unsigned(-exponent-1):13;
    const auto rounded=(significand+(1u<<(shift-1)))>>shift;
    return sign|std::uint16_t(exponent < -14 ? rounded:((exponent+14)<<10)+rounded);
}
// Restricted to finite nonnegative unit-interval interpolation coefficients.
std::uint16_t coefficientHalf(float value) {
    std::uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
    const int exponent=int((bits>>23)&255)-127;
    if(value==0)return 0;
    const std::uint32_t significand=(bits&0x7fffff)|0x800000;
    const unsigned shift=exponent < -14 ? unsigned(-exponent-1):13;
    if(shift>24)return 0;
    const auto truncated=significand>>shift;
    const auto remainder=significand&((1u<<shift)-1);
    const auto midpoint=1u<<(shift-1);
    const auto rounded=truncated+(remainder>midpoint || (remainder==midpoint && (truncated&1)));
    return std::uint16_t(exponent < -14 ? rounded:((exponent+14)<<10)+rounded);
}
float coefficientValue(std::uint16_t bits) {
    const int exponent=(bits>>10)&31;
    return exponent?std::ldexp(float(1024+(bits&1023)),exponent-25):std::ldexp(float(bits&1023),-24);
}
std::vector<OrdinaryInterpolationAxis> interpolationAxis(std::size_t size) {
    std::vector<OrdinaryInterpolationAxis> result(size*2);
    const float scale=float(double(size-1)/double(size*2-1));
    for(std::size_t i=0;i<result.size();++i) {
        // Separate multiply/subtract intentionally; no fused coordinate arithmetic.
        const float position=std::min(float(i)*scale,float(size-1));
        const auto low=std::size_t(position);
        const auto fraction=coefficientHalf(position-float(low));
        result[i]={low,std::min(low+1,size-1),coefficientHalf(1.0f-coefficientValue(fraction)),fraction};
    }
    return result;
}
}
std::vector<OrdinaryInterpolationAxis> ordinaryInterpolationAxis(std::size_t size) {
    if(!size || size>8192)return {};
    return interpolationAxis(size);
}
Result<std::vector<std::uint16_t>> ordinaryElementwiseHalf(
    const std::vector<float>& input,const std::vector<float>& other,OrdinaryElementwise operation) {
    const bool binary=operation==OrdinaryElementwise::add || operation==OrdinaryElementwise::subtract || operation==OrdinaryElementwise::multiply;
    const bool concat=operation==OrdinaryElementwise::concatenate;
    const bool unary=operation==OrdinaryElementwise::cast || operation==OrdinaryElementwise::relu;
    constexpr std::size_t limit=64*1024*1024;
    if(input.empty() || input.size()>limit || other.size()>limit || (!binary && !concat && !unary) ||
       (binary && other.size()!=1 && other.size()!=input.size()) || (unary && !other.empty()) ||
       (concat && (other.empty() || input.size()>limit-other.size())))
        return Status::error(ErrorCode::invalid_argument,"Unsupported elementwise shape");
    for(const auto* values:{&input,&other})if(std::any_of(values->begin(),values->end(),[](float v){return !std::isfinite(v);}))
        return Status::error(ErrorCode::invalid_argument,"Nonfinite elementwise input");
    std::vector<std::uint16_t> output(input.size()+(concat?other.size():0));
    parallelForRows(output.size(),[&](std::size_t begin,std::size_t end){
        for(auto i=begin;i<end;++i){float value=i<input.size()?input[i]:other[i-input.size()];
            if(binary){const float rhs=other[other.size()==1?0:i];
                if(operation==OrdinaryElementwise::add)value+=rhs;
                else if(operation==OrdinaryElementwise::subtract)value-=rhs;
                else value*=rhs;
            }else if(operation==OrdinaryElementwise::relu && value<=0)value=0;
            output[i]=halfAway(value);
        }
    });
    if(std::any_of(output.begin(),output.end(),[](auto v){return (v&0x7c00)==0x7c00;}))
        return Status::error(ErrorCode::invalid_format,"Elementwise output exceeds finite half range");
    return output;
}
Result<std::vector<std::uint16_t>> ordinaryUpsampleFixed16(
    const std::vector<std::uint16_t>& input,std::size_t width,std::size_t height,std::size_t channels) {
    constexpr std::uint64_t limit=64*1024*1024;
    if(!width || !height || width>8192 || height>8192 || !channels || channels>1024 ||
       std::uint64_t(width)*height*channels>limit/4 || input.size()!=width*height*channels)
        return Status::error(ErrorCode::invalid_argument,"Unsupported fixed16 upsample geometry");
    if(std::any_of(input.begin(),input.end(),[](auto v){return (v&0x7c00)==0x7c00;}))
        return Status::error(ErrorCode::invalid_argument,"Nonfinite upsample input");
    const auto xs=interpolationAxis(width),ys=interpolationAxis(height);
    const auto ow=width*2,oh=height*2;
    std::vector<std::uint16_t> horizontal(channels*height*ow),output(channels*oh*ow);
    parallelForRows(channels*height,[&](std::size_t begin,std::size_t end){
        for(auto row=begin;row<end;++row)for(std::size_t x=0;x<ow;++x){const auto a=xs[x];
            horizontal[row*ow+x]=ordinaryFixed16ToHalf(
                ordinaryFirstFixed16Product(input[row*width+a.low],a.near_weight)+
                ordinaryFirstFixed16Product(input[row*width+a.high],a.far_weight));
        }
    });
    if(std::any_of(horizontal.begin(),horizontal.end(),[](auto v){return (v&0x7c00)==0x7c00;}))
        return Status::error(ErrorCode::invalid_format,"Upsample intermediate exceeds finite half range");
    parallelForRows(channels*oh,[&](std::size_t begin,std::size_t end){
        for(auto row=begin;row<end;++row){const auto c=row/oh;const auto a=ys[row%oh];
            for(std::size_t x=0;x<ow;++x)output[row*ow+x]=ordinaryFixed16ToHalf(
                ordinaryFirstFixed16Product(horizontal[(c*height+a.low)*ow+x],a.near_weight)+
                ordinaryFirstFixed16Product(horizontal[(c*height+a.high)*ow+x],a.far_weight));
        }
    });
    if(std::any_of(output.begin(),output.end(),[](auto v){return (v&0x7c00)==0x7c00;}))
        return Status::error(ErrorCode::invalid_format,"Upsample output exceeds finite half range");
    return output;
}
Result<std::vector<std::uint16_t>> ordinaryConvFixed16(
    const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,
    const std::vector<std::uint16_t>& bias,const OrdinaryFixed16Geometry& g) {
    const auto width=g.width,height=g.height,channels=g.channels,outputs=g.outputs,kernel=g.kernel,stride=g.stride,padding=g.padding;
    if(!width || !height || width>16384 || height>16384 || !channels || channels>1024 || !outputs || outputs>1024 ||
       (kernel!=1 && kernel!=3 && kernel!=5) || (stride!=1 && stride!=2) || padding>2 ||
       (g.groups!=1 && !(g.groups==channels && outputs==channels)) || width+2*padding<kernel || height+2*padding<kernel)
        return Status::error(ErrorCode::invalid_argument,"Unsupported fixed16 convolution geometry");
    const auto channels_per_group=channels/g.groups;
    const auto ow=(width+2*padding-kernel)/stride+1,oh=(height+2*padding-kernel)/stride+1;
    constexpr std::uint64_t max_values=64*1024*1024;
    const std::uint64_t input_count=std::uint64_t(width)*height*channels,output_count=std::uint64_t(ow)*oh*outputs;
    if(input_count>max_values || output_count>max_values || input.size()!=input_count || weights.size()!=outputs*channels_per_group*kernel*kernel || bias.size()!=outputs)
        return Status::error(ErrorCode::invalid_argument,"Fixed16 convolution shape or size limit differs");
    for(const auto* values:{&input,&weights,&bias})
        if(std::any_of(values->begin(),values->end(),[](auto v){return (v&0x7c00)==0x7c00;}))
            return Status::error(ErrorCode::invalid_argument,"Nonfinite prefix convolution input");
    std::vector<std::uint16_t> output(outputs*oh*ow);
    parallelForRows(outputs*oh,[&](std::size_t begin,std::size_t end){
        for(auto row=begin;row<end;++row){const auto oc=row/oh,y=row%oh;
            const auto offset=ordinaryFirstFixed16Product(bias[oc],0x3c00);
            for(std::size_t x=0;x<ow;++x){std::int64_t sum=offset;
                for(std::size_t group_ic=0;group_ic<channels_per_group;++group_ic)for(std::size_t ky=0;ky<kernel;++ky){
                    const auto ic=g.groups==1?group_ic:oc;
                    const int iy=int(y*stride+ky)-int(padding);if(iy<0 || iy>=int(height))continue;
                    for(std::size_t kx=0;kx<kernel;++kx){const int ix=int(x*stride+kx)-int(padding);if(ix<0 || ix>=int(width))continue;
                        sum+=ordinaryFirstFixed16Product(input[(ic*height+iy)*width+ix],weights[((oc*channels_per_group+group_ic)*kernel+ky)*kernel+kx]);}}
                output[row*ow+x]=ordinaryFixed16ToHalf(sum);
            }
        }
    });
    if(std::any_of(output.begin(),output.end(),[](auto v){return (v&0x7c00)==0x7c00;}))
        return Status::error(ErrorCode::invalid_format,"Prefix convolution output exceeds finite half range");
    return output;
}
Result<std::vector<std::uint16_t>> ordinaryFirstConvFixed16(const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,const std::vector<std::uint16_t>& bias) {
    if(std::any_of(input.begin(),input.end(),[](auto v){return (v&0x7fff)>0x3c00;}))
        return Status::error(ErrorCode::invalid_argument,"First convolution expects normalized features");
    return ordinaryConvFixed16(input,weights,bias,{960,96,6,32,3,2,1,1});
}
Result<std::vector<std::uint16_t>> ordinarySecondConvFixed16(const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,const std::vector<std::uint16_t>& bias) {
    if(std::any_of(input.begin(),input.end(),[](auto v){return (v&0x8000) && (v&0x7fff);}))
        return Status::error(ErrorCode::invalid_argument,"Expected nonnegative ReLU features");
    return ordinaryConvFixed16(input,weights,bias,{480,48,32,32,3,1,1,1});
}
Result<std::vector<std::uint16_t>> ordinaryThirdConvFixed16(const std::vector<std::uint16_t>& input,const std::vector<std::uint16_t>& weights,const std::vector<std::uint16_t>& bias) {
    if(std::any_of(input.begin(),input.end(),[](auto v){return (v&0x8000) && (v&0x7fff);}))
        return Status::error(ErrorCode::invalid_argument,"Expected nonnegative ReLU features");
    return ordinaryConvFixed16(input,weights,bias,{480,48,32,32,1,1,0,1});
}
}
