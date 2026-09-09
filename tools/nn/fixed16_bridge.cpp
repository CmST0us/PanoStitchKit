// Research ctypes bridge. No DJI runtime or model data are embedded here.
#include "../../src/internal/nn_fixed16.hpp"
#include <algorithm>
#include <cstring>
#include <exception>
extern "C" int pano_fixed16_elementwise(const float* x,std::size_t nx,const float* b,std::size_t nb,int operation,
    std::uint16_t* y,std::size_t ny,char* error,std::size_t capacity) noexcept {
    auto fail=[&](const char* message){if(error && capacity){std::strncpy(error,message,capacity-1);error[capacity-1]=0;}return 1;};
    try {
        if(!x || !y || (nb && !b) || operation<0 || operation>5 || nx>64*1024*1024 || nb>64*1024*1024 || ny>64*1024*1024)return fail("Invalid elementwise bridge input");
        std::vector<float> other;if(nb)other.assign(b,b+nb);
        auto result=panostitchkit::internal::ordinaryElementwiseHalf({x,x+nx},other,static_cast<panostitchkit::internal::OrdinaryElementwise>(operation));
        if(!result)return fail(result.status().message.c_str());
        if(result.value().size()!=ny)return fail("Bridge output shape differs");
        std::copy(result.value().begin(),result.value().end(),y);return 0;
    }catch(const std::exception& e){return fail(e.what());}catch(...){return fail("Unknown bridge error");}
}
extern "C" int pano_fixed16_upsample(const std::uint16_t* x,std::size_t nx,std::size_t width,std::size_t height,
    std::size_t channels,std::uint16_t* y,std::size_t ny,char* error,std::size_t capacity) noexcept {
    auto fail=[&](const char* message){if(error && capacity){std::strncpy(error,message,capacity-1);error[capacity-1]=0;}return 1;};
    try {
        if(!x || !y || nx>64*1024*1024 || ny>64*1024*1024)return fail("Invalid upsample bridge input");
        auto result=panostitchkit::internal::ordinaryUpsampleFixed16({x,x+nx},width,height,channels);
        if(!result)return fail(result.status().message.c_str());
        if(result.value().size()!=ny)return fail("Bridge output shape differs");
        std::copy(result.value().begin(),result.value().end(),y);return 0;
    }catch(const std::exception& e){return fail(e.what());}catch(...){return fail("Unknown bridge error");}
}
extern "C" int pano_fixed16_conv(const std::uint16_t* x,std::size_t nx,const std::uint16_t* w,std::size_t nw,
    const std::uint16_t* b,std::size_t nb,const std::size_t* geometry,std::uint16_t* y,std::size_t ny,char* error,std::size_t capacity) noexcept {
    auto fail=[&](const char* message){if(error && capacity){std::strncpy(error,message,capacity-1);error[capacity-1]=0;}return 1;};
    try {
        if(!x || !w || !b || !geometry || !y)return fail("Null bridge input");
        constexpr std::size_t limit=64*1024*1024;
        if(nx>limit || nw>limit || nb>limit || ny>limit)return fail("Bridge size limit");
        panostitchkit::internal::OrdinaryFixed16Geometry g{geometry[0],geometry[1],geometry[2],geometry[3],geometry[4],geometry[5],geometry[6],geometry[7]};
        auto result=panostitchkit::internal::ordinaryConvFixed16({x,x+nx},{w,w+nw},{b,b+nb},g);
        if(!result)return fail(result.status().message.c_str());
        if(result.value().size()!=ny)return fail("Bridge output shape differs");
        std::copy(result.value().begin(),result.value().end(),y);return 0;
    }catch(const std::exception& e){return fail(e.what());}catch(...){return fail("Unknown bridge error");}
}
