#include "../src/internal/nn_fixed16.hpp"
#include "../src/internal/nn_sha256.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit::internal;
namespace {
double half(std::uint16_t bits){
    const int exponent=(bits>>10)&31;
    const double magnitude=exponent?std::ldexp(1.0+(bits&1023)/1024.0,exponent-15):std::ldexp(double(bits&1023),-24);
    return bits&0x8000?-magnitude:magnitude;
}
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
}
int main()try{
    for(const auto& test:std::vector<std::pair<std::string,std::string>>{
        {"","e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {std::string(1000000,'a'),"cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}}){
        Sha256 sha;
        for(char c:test.first){const auto byte=std::uint8_t(c);sha.update(&byte,1);}
        std::string actual;const char* hex="0123456789abcdef";
        for(auto b:sha.finish()){actual+=hex[b>>4];actual+=hex[b&15];}
        require(actual==test.second,"Portable model fingerprint SHA256 differs");
    }
    const std::uint16_t operands[]={0,1,0x100,0x3ff,0x400,0x1800,0x1bff,0x2000,0x2800,0x3c00,0x3c01,0x4000,0x7bff,0x8001,0x9bff,0xbc00,0xfbff};
    std::size_t count=0;
    for(unsigned bits=0;bits<65536;++bits){if((bits&0x7c00)==0x7c00)continue;
        for(auto b:operands){
            double value=half(bits)*half(b)*65536.0;
            std::int64_t expected=std::int64_t(std::copysign(std::floor(std::abs(value)+.5),value));
            const int ea=(bits>>10)&31,eb=(b>>10)&31;
            if((ea?ea:1)+(eb?eb:1)<14)expected=0;
            require(ordinaryFirstFixed16Product(bits,b)==expected,"Integer product differs from independent exact double reference");++count;
        }
    }
    require(ordinaryFirstFixed16Product(0x03ff,0x3400)==1,"Subnormal effective exponent regression");
    require(ordinaryFirstFixed16Product(0x83ff,0x3400)==-1,"Signed subnormal effective exponent regression");
    for(unsigned low=0;low<0x7bff;++low){
        const double lower=half(low)*65536.0,upper=half(low+1)*65536.0;
        if(upper-lower<2)continue;
        auto mid=std::int64_t((lower+upper)/2);
        require(ordinaryFixed16ToHalf(mid)==low+1,"Positive midpoint must round away");
        require(ordinaryFixed16ToHalf(-mid)==((low+1)|0x8000),"Negative midpoint must round away");
        require(ordinaryFixed16ToHalf(mid-1)==low,"Below midpoint differs");
        require(ordinaryFixed16ToHalf(mid+1)==low+1,"Above midpoint differs");
    }
    require(ordinaryFixed16ToHalf(1)==0x100 && ordinaryFixed16ToHalf(-1)==0x8100,"Subnormal conversion differs");
    require(ordinaryFixed16ToHalf(0)==0,"Zero differs");
    require(ordinaryFixed16ToHalf(INT64_C(65520)*65536)==0x7c00,"Overflow midpoint differs");
    for(std::size_t groups:{1,4})for(std::size_t stride:{1,2})for(std::size_t pad:{0,1,2})for(std::size_t kernel:{1,3,5}) {
        OrdinaryFixed16Geometry g{9,7,4,4,kernel,stride,pad,groups};
        std::vector<std::uint16_t> input(4*7*9),weights(4*(4/groups)*kernel*kernel),bias(4);
        for(std::size_t i=0;i<input.size();++i)input[i]=ordinaryFixed16ToHalf((std::int64_t(i%7)-3)*65536);
        for(std::size_t i=0;i<weights.size();++i)weights[i]=ordinaryFixed16ToHalf((std::int64_t(i%3)-1)*65536);
        for(std::size_t i=0;i<bias.size();++i)bias[i]=ordinaryFixed16ToHalf((std::int64_t(i)-2)*65536);
        const auto before=input;
        auto result=ordinaryConvFixed16(input,weights,bias,g);require(result.ok(),"Dense/depthwise layout rejected");
        const auto oh=(7+2*pad-kernel)/stride+1,ow=(9+2*pad-kernel)/stride+1;
        require(result.value().size()==4*oh*ow,"Output size differs");
        for(std::size_t oc=0;oc<4;++oc)for(std::size_t y=0;y<oh;++y)for(std::size_t x=0;x<ow;++x){
            double expected=half(bias[oc]);
            for(std::size_t local=0;local<4/groups;++local)for(int ky=0;ky<int(kernel);++ky)for(int kx=0;kx<int(kernel);++kx){
                const int iy=int(y*stride)-int(pad)+ky,ix=int(x*stride)-int(pad)+kx;
                if(iy<0 || iy>=7 || ix<0 || ix>=9)continue;
                const auto ic=groups==1?local:oc;
                expected+=half(input[(ic*7+iy)*9+ix])*half(weights[((oc*(4/groups)+local)*kernel+ky)*kernel+kx]);
            }
            require(half(result.value()[(oc*oh+y)*ow+x])==expected,"Dense/depthwise layout result differs");
        }
        require(input==before,"Convolution modified source");
        g.groups=2;require(!ordinaryConvFixed16(input,weights,bias,g),"Unsupported grouping accepted");
        g.groups=groups;g.width=0;require(!ordinaryConvFixed16(input,weights,bias,g),"Zero width accepted");
    }
    std::vector<float> midpoints;std::vector<std::uint16_t> rounded_midpoints;
    for(unsigned low=0;low<0x7bff;++low){
        const float midpoint=float((half(low)+half(low+1))/2);
        midpoints.push_back(midpoint);midpoints.push_back(-midpoint);
        rounded_midpoints.push_back(low+1);rounded_midpoints.push_back((low+1)|0x8000);
    }
    const auto midpoint_cast=ordinaryElementwiseHalf(midpoints,{},OrdinaryElementwise::cast);
    require(midpoint_cast.ok() && midpoint_cast.value()==rounded_midpoints,"Float/half signed midpoint cast differs");
    const auto added=ordinaryElementwiseHalf({1,-2},{0.5f},OrdinaryElementwise::add);
    require(added.ok() && added.value()==std::vector<std::uint16_t>({0x3e00,0xbe00}),"Scalar broadcast differs");
    const auto concatenated=ordinaryElementwiseHalf({1,-2},{3},OrdinaryElementwise::concatenate);
    require(concatenated.ok() && concatenated.value()==std::vector<std::uint16_t>({0x3c00,0xc000,0x4200}),"Channel concatenation differs");
    require(!ordinaryElementwiseHalf({65504},{2},OrdinaryElementwise::multiply),"Overflow output accepted");
    require(!ordinaryElementwiseHalf({1,2},{1,2,3},OrdinaryElementwise::add),"Unsupported broadcast accepted");
    require(!ordinaryElementwiseHalf({INFINITY},{},OrdinaryElementwise::cast),"Infinite cast accepted");
    const std::vector<std::uint16_t> pixels={0x3c00,0x4000,0x4200,0x4400};
    const auto resized=ordinaryUpsampleFixed16(pixels,2,2,1);
    require(resized.ok() && resized.value().size()==16,"Upsample shape rejected");
    require(resized.value()[0]==pixels[0] && resized.value()[3]==pixels[1] &&
            resized.value()[12]==pixels[2] && resized.value()[15]==pixels[3],"Align-corners geometry differs");
    const auto singleton=ordinaryUpsampleFixed16({0x3c00,0xc000},1,1,2);
    require(singleton.ok() && singleton.value()==std::vector<std::uint16_t>({0x3c00,0x3c00,0x3c00,0x3c00,0xc000,0xc000,0xc000,0xc000}),"Singleton/channel layout differs");
    require(!ordinaryUpsampleFixed16(pixels,0,2,1),"Zero upsample size accepted");
    require(!ordinaryUpsampleFixed16(pixels,8193,2,1),"Oversized upsample accepted");
    require(!ordinaryUpsampleFixed16(pixels,2,2,2),"Truncated channels accepted");
    require(!ordinaryUpsampleFixed16({0x7c00},1,1,1),"Infinite upsample input accepted");
    require(!ordinaryUpsampleFixed16({0x7e00},1,1,1),"NaN upsample input accepted");
    std::cout<<count<<" finite products, fixed/half midpoint boundaries and interpolation guards passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
