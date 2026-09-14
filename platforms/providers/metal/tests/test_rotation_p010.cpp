#include "pano/platforms/metal/kernels/global_rotation.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace pano;
using namespace pano::platforms::metal;
using namespace pano::platforms::metal::kernels;
#define REQUIRE(x) do { auto result=(x); if(!result){std::fprintf(stderr,"line %d: %s\n",__LINE__,result.error().describe().c_str());return 1;} }while(false)
int main(int argc,char**) {
#if !defined(__APPLE__)
    return 77;
#else
    MetalContext ctx;
    REQUIRE(ctx.initialize(p010ShaderSource(),false));
    REQUIRE(prepareGlobalRotation(ctx));
    MetalResourceCache cache(ctx.runtime(),ctx.device());
    const auto &r=ctx.runtime();
    AutoreleasePool pool(r);
    std::mt19937 rng(567);
    for(unsigned trial=0;trial<(argc>1?1U:4U);++trial) {
        const std::size_t w=argc>1?7680:trial<2?256:1024,h=argc>1?3840:trial==3?384:w/2;
        std::vector<std::uint16_t> pixels(w*h*4);
        for(auto &v:pixels) v=std::uint16_t(0x2000+rng()%0x1c00);
        auto src=cache.uploadTexture("src",w,h,kPixelFormatRgba16Float,pixels.data(),w*8);
        REQUIRE(src);
        auto rgba=cache.texture("rgba",{w,h,kPixelFormatRgba16Float,5,0}); REQUIRE(rgba);
        auto uv=cache.texture("uv",{w,h,105,5,0}); REQUIRE(uv);
        auto y=cache.texture("y",{w,h,20,3,0});REQUIRE(y);
        auto c=cache.texture("c",{w/2,h/2,60,3,0});REQUIRE(c);
        REQUIRE(encodeRotationCoordinates(ctx,cache,uv.value(),src.value(),w,h));
        GlobalRotation3 rotation;
        float a=argc>1?.62F:trial*.31F;
        rotation.values={std::cos(a),0,std::sin(a),0,1,0,-std::sin(a),0,std::cos(a)};
        auto original=[&]() -> Status {
            void *cmd=r.send<void *>(ctx.commandQueue(),"commandBuffer");
            auto ok=encodeGlobalRotationInto(ctx,cache,rgba.value(),src.value(),w,h,rotation,w,h,cmd);
            if(!ok)return ok;
            ok=encodeP010Into(ctx,y.value(),c.value(),rgba.value(),w,h,cmd);
            if(!ok)return ok;
            return commitAndWait(r,cmd,"reference rotation P010");
        };
        auto fused=[&](){return encodeRotatedP010(ctx,src.value(),uv.value(),y.value(),c.value(),w,h,rotation,w,h);};
        auto read=[&](){std::vector<std::uint16_t> out(w*h*3/2);
            r.send<void>(y.value(),"getBytes:bytesPerRow:fromRegion:mipmapLevel:",static_cast<void*>(out.data()),w*2,region2d(w,h),std::size_t(0));
            r.send<void>(c.value(),"getBytes:bytesPerRow:fromRegion:mipmapLevel:",static_cast<void*>(out.data()+w*h),w*2,region2d(w/2,h/2),std::size_t(0));return out;};
        REQUIRE(original());auto expected=read();
        REQUIRE(fused());auto actual=read();
        std::size_t mismatch=0;unsigned maxDelta=0;
        for(std::size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i]){++mismatch;maxDelta=std::max(maxDelta,unsigned(std::abs(int(actual[i])-int(expected[i]))/64));}
        std::printf("%zux%zu rotation %.3f mismatches=%zu/%zu maxCodeDelta=%u\n",w,h,a,mismatch,actual.size(),maxDelta);
        if(argc==1 && mismatch)return 1;
        if(argc>1) {
            for(unsigned pass=0;pass<6;++pass){auto start=std::chrono::steady_clock::now();
                for(unsigned n=0;n<100;++n){if(pass%2){REQUIRE(fused());}else{REQUIRE(original());}}
                std::printf("%s average %.3f ms\n",pass%2?"fused":"reference",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/100);}
        }
    }
    return 0;
#endif
}
