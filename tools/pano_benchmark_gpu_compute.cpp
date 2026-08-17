// GPU 计算后端基准：对 GpuComputeSession 的三个 stage 各测 5 次取均值/最优。
// 用法：pano_benchmark_gpu_compute [宽度]（默认 1920，高度恒为宽度一半）。
// 注意：llvmpipe 等软件光栅化后端的绝对耗时不代表硬件 GPU；该工具主要用于
// 对比同一后端上的实现改动，以及在真实硬件上验证吞吐。
#include <panostitchkit/gpu_compute.hpp>
#include <panostitchkit/eis_mesh.hpp>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace panostitchkit;
using Clock = std::chrono::steady_clock;

static Rgba16FloatImage makeGradient(std::size_t W,std::size_t H){
    auto img=Rgba16FloatImage::allocate(W,H).value();
    for(std::size_t i=0;i<W*H;++i){
        auto*p=img.half_bits.data()+i*4;
        p[0]=encodeIeee754Binary16(float(i%W)/W); p[1]=encodeIeee754Binary16(0.5f);
        p[2]=encodeIeee754Binary16(0.25f); p[3]=encodeIeee754Binary16(1.0f);
    } return img;
}
static DjiEisDualCameraCpuMesh makeMesh(std::size_t w,std::size_t h){
    DjiEisDualCameraCpuMesh m; m.width=w; m.height=h;
    m.master.resize(w*h); m.slave.resize(w*h);
    for(std::size_t r=0;r<h;++r)for(std::size_t c=0;c<w;++c){
        float u=float(c)/(w-1), v=float(r)/(h-1);
        m.master[r*w+c]={u,v}; m.slave[r*w+c]={u,v};
    } return m;
}
static DjiPisFlowAiSepCpstPayload makeCpst(std::size_t width){
    DjiPisFlowAiSepCpstPayload c; c.factor_width=width; c.ext_alpha_h=64; c.edge_ext_alpha_h=32;
    auto rs=[width](std::vector<float>*v){v->assign(width,1.0f);};
    rs(&c.y00);rs(&c.cr00);rs(&c.cb00);rs(&c.y01);rs(&c.cr01);rs(&c.cb01);
    rs(&c.mean_gray00);rs(&c.mean_gray01);
    rs(&c.edge_y_00);rs(&c.edge_cr_00);rs(&c.edge_cb_00);
    rs(&c.edge_y_01);rs(&c.edge_cr_01);rs(&c.edge_cb_01);
    c.alpha00.assign(64,0.5f); c.alpha01.assign(64,0.5f);
    c.edge_alpha_00.assign(32,0.5f); c.edge_alpha_01.assign(32,0.5f);
    c.valid=true; return c;
}
template<class F> static void bench(const char* label,int warm,int iters,F&&f){
    for(int i=0;i<warm;++i) f();
    double best=1e30,sum=0;
    for(int i=0;i<iters;++i){
        auto t0=Clock::now(); f(); auto t1=Clock::now();
        double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
        best=std::min(best,ms); sum+=ms;
    }
    printf("%-24s mean=%8.2f ms  best=%8.2f ms\n", label, sum/iters, best);
}
int main(int argc,char**argv){
    const std::size_t W = argc>1 ? std::stoul(argv[1]) : 1920;
    const std::size_t H = W/2;
    GpuComputeSession s;
    auto st=s.initialize(); if(!st){printf("init: %s\n",st.message.c_str());return 1;}
    printf("device: %s  %zux%zu\n", s.deviceInfo().device_name.c_str(), W, H);

    auto input=makeGradient(W,H);
    DjiEisGlobalRotation3 rot;
    bench("global_rotation",2,5,[&]{ (void)s.renderGlobalRotationRgba16Float(input.view(),rot); });

    auto mesh=makeMesh(240,120);
    auto eye0=makeGradient(W,H), eye1=makeGradient(W,H);
    auto seam=Image::allocate(W,128,PixelFormat::bgra8).value();
    auto cpst=makeCpst(W);
    DjiEisCpuCylinderOptions opt; opt.stitch_width=0.1f;
    opt.effect_control={(std::int32_t)H,0};
    bench("cpst_cylinder",2,5,[&]{ (void)s.renderCpstCylinderRgba16Float(mesh,eye0.view(),eye1.view(),seam.view(),W,H,cpst,opt); });

    DjiPanoRectSrgbMask mask; mask.width=512; mask.height=256; mask.encoded_red.assign(512*256,200);
    DjiPanoRectMaskPair masks{mask,mask};
    bench("pano_rect_rows(128)",2,5,[&]{ (void)s.renderPanoRectBgra8Rows(mesh,masks,W,H,H/2-64,128,eye0.view(),eye1.view()); });
    return 0;
}
