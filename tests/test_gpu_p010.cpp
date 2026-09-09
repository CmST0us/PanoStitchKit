#include "panostitchkit/gpu_compute.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
}
int main(int argc,char**argv)try {
    using namespace panostitchkit;
    GpuComputeSession gpu;auto ready=gpu.initialize(GpuComputeBackend::opengl_es);
    if(!ready){std::cerr<<ready.message<<'\n';return argc>1 && std::string(argv[1])=="--require-gles"?1:77;}
    require(!gpu.deviceInfo().software_rasterizer,"Software renderer cannot satisfy this hardware gate");
    std::cout<<gpu.deviceInfo().device_name<<'\n';
    for(unsigned trial=0;trial<8;++trial){
        const std::size_t widths[]={2,6,38,128},heights[]={2,4,18,64};
        auto w=widths[trial%4],h=heights[trial%4],stride=w+5;
        std::vector<std::uint16_t> y(stride*h,0xa55a),uv(stride*h/2,0xa55a);
        for(std::size_t row=0;row<h;++row)for(std::size_t x=0;x<w;++x)y[row*stride+x]=std::uint16_t((((x*37+row*19+trial*107)%1024)<<6)|(x%64));
        for(std::size_t row=0;row<h/2;++row)for(std::size_t x=0;x<w;++x)uv[row*stride+x]=std::uint16_t((((x*71+row*43+trial*79)%1024)<<6)|(row%64));
        const auto before_y=y,before_uv=uv;
        ConstP010Bt709LimitedView input{w,h,{y.data(),stride*2,y.size()*2},{uv.data(),stride*2,uv.size()*2}};
        auto allocated=Rgba16FloatImage::allocate(w,h);require(allocated.ok(),"CPU allocation failed");auto cpu=std::move(allocated.value());
        auto status=convertP010Bt709LimitedToRgba16Float(input,{cpu.half_bits.data(),w,h,cpu.row_stride,cpu.half_bits.size()*2});require(status.ok(),"CPU conversion failed");
        auto actual=gpu.convertP010Bt709Limited(input);if(!actual)throw std::runtime_error(actual.status().message);
        if(actual.value().half_bits!=cpu.half_bits){std::size_t differences=0;for(std::size_t i=0;i<cpu.half_bits.size();++i)if(actual.value().half_bits[i]!=cpu.half_bits[i]){if(differences<5)std::cerr<<"trial="<<trial<<" index="<<i<<" expected="<<cpu.half_bits[i]<<" actual="<<actual.value().half_bits[i]<<'\n';++differences;}throw std::runtime_error("GPU P010 half bits differ from CPU contract");}
        auto y2=y,uv2=uv;
        for(std::size_t row=0;row<h;++row)for(std::size_t x=0;x<w;++x)y2[row*stride+x]^=0xffc0;
        for(std::size_t row=0;row<h/2;++row)for(std::size_t x=0;x<w;++x)uv2[row*stride+x]^=0x7fc0;
        ConstP010Bt709LimitedView second{w,h,{y2.data(),stride*2,y2.size()*2},{uv2.data(),stride*2,uv2.size()*2}};
        auto cpu2=Rgba16FloatImage::allocate(w,h);require(cpu2.ok(),"Second CPU allocation failed");
        require(convertP010Bt709LimitedToRgba16Float(second,{cpu2.value().half_bits.data(),w,h,cpu2.value().row_stride,cpu2.value().half_bits.size()*2}).ok(),"Second CPU conversion failed");
        DjiEisDualCameraCpuMesh mesh;mesh.width=2;mesh.height=2;mesh.master={{0,0},{1,0},{0,1},{1,1}};mesh.slave={{1,0},{0,0},{1,1},{0,1}};
        DjiPanoRectMaskPair masks{{2,2,{255,128,0,255},false},{2,2,{64,255,255,0},false}};
        auto direct=gpu.renderPanoRectP010Bt709LimitedRows(mesh,masks,32,16,3,7,input,second);if(!direct)throw std::runtime_error(direct.status().message);
        auto reference=gpu.renderPanoRectBgra8Rows(mesh,masks,32,16,3,7,cpu.view(),cpu2.value().view());require(reference.ok(),"Reference PanoRect failed");
        require(direct.value().upper.pixels==reference.value().upper.pixels && direct.value().lower.pixels==reference.value().lower.pixels,"Resident P010 PanoRect differs from reference");
        require(y==before_y && uv==before_uv,"GPU conversion modified source/padding");
        auto invalid=input;invalid.cbcr.size_bytes=0;require(!gpu.convertP010Bt709Limited(invalid),"Truncated P010 accepted");
        require(gpu.state()==GpuComputeSessionState::ready,"Input rejection poisoned session");
    }
    std::cout<<"P010 GPU conversion bit-exact and resident PanoRect equivalent: 8 padded cases\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
