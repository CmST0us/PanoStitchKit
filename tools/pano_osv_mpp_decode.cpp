#include "panostitchkit/mpp_video_decoder.hpp"
#include "panostitchkit/osv_frame_scheduler.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <cstdint>
using namespace panostitchkit;
namespace {
void check(Status status){if(!status)throw std::runtime_error(status.message);}
bool same(VideoCodecTime a,VideoCodecTime b){return a.value==b.value && a.timescale==b.timescale;}
std::uint64_t hash(const P010Frame& image){
    std::uint64_t h=UINT64_C(14695981039346656037);
    for(const auto* p:{&image.y_plane,&image.uv_plane})for(auto v:*p){h=(h^(v&255))*UINT64_C(1099511628211);h=(h^(v>>8))*UINT64_C(1099511628211);}return h;
}
}
int main(int argc,char**argv)try {
    if(argc!=2 && argc!=3)throw std::runtime_error("Usage: pano_osv_mpp_decode input.OSV [--hash-frames|--hash-first-three|--gpu-p010-first-pair]");
    const bool gpu_check=argc==3 && std::string(argv[2])=="--gpu-p010-first-pair";
    const bool first_three=argc==3 && std::string(argv[2])=="--hash-first-three";
    const bool hashes=argc==3 && (std::string(argv[2])=="--hash-frames" || first_three);
    if(argc==3 && !hashes && !gpu_check)throw std::runtime_error("Unknown option");
    auto opened=OsvDemuxer::open(argv[1]);if(!opened)throw std::runtime_error(opened.status().message);
    auto demux=std::move(opened.value());std::array<std::unique_ptr<MppHevcDecoder>,2> decoders;
    for(unsigned i=0;i<2;++i){const auto& info=demux->info().camera_streams[i];
        auto decoder=MppHevcDecoder::create({info.parameter_sets,info.color,info.pixel_format});
        if(!decoder)throw std::runtime_error(decoder.status().message);decoders[i]=std::move(decoder.value());}
    GpuComputeSession gpu;
    if(gpu_check){check(gpu.initialize(GpuComputeBackend::opengl_es));
        if(gpu.deviceInfo().software_rasterizer)throw std::runtime_error("OpenGL software renderer rejected");
        std::cout<<"gpu="<<gpu.deviceInfo().device_name<<'\n';}
    OsvDualCameraFrameScheduler scheduler;std::array<std::size_t,2> submitted{};
    auto start=std::chrono::steady_clock::now();
    auto consume=[&](){while(true){auto result=scheduler.popReady();if(!result)throw std::runtime_error(result.status().message);if(!result.value())break;
        if(scheduler.emittedPairCount()%50==0)std::cerr<<"pairs="<<scheduler.emittedPairCount()<<" elapsed="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
        std::array<Rgba16FloatImage,2> cpu_references;
        std::array<ConstP010Bt709LimitedView,2> gpu_inputs{};
        const auto& pair=*result.value();const DecodedVideoFrame* frames[]={&pair.camera01_slave,&pair.camera00_master};
        for(unsigned i=0;i<2;++i){const auto& f=*frames[i];const auto& info=demux->info().camera_streams[i];
            if(!f.p010_frame || f.pixel_buffer.valid() || !same(f.pts,f.p010_frame->pts) || !same(f.duration,f.p010_frame->duration) ||
               f.p010_frame->width!=info.width || f.p010_frame->height!=info.height)throw std::runtime_error("Decoded frame contract differs");
            if(gpu_check && scheduler.emittedPairCount()==1){
                if(f.color.primaries!=VideoColorPrimaries::bt709 || f.color.matrix!=VideoYCbCrMatrix::bt709 || f.color.transfer!=VideoTransferFunction::bt709 ||
                   f.p010_frame->pixel_format!=VideoToolboxPixelFormat::p010_video_range)throw std::runtime_error("GPU check requires BT.709 video range");
                const auto& image=*f.p010_frame;
                ConstP010Bt709LimitedView view{image.width,image.height,
                    {image.y_plane.data(),std::size_t(image.width)*2,image.y_plane.size()*2},
                    {image.uv_plane.data(),std::size_t(image.width)*2,image.uv_plane.size()*2}};
                auto converted=gpu.convertP010Bt709Limited(view);if(!converted)throw std::runtime_error(converted.status().message);
                auto reference=Rgba16FloatImage::allocate(image.width,image.height);if(!reference)throw std::runtime_error(reference.status().message);
                auto& cpu=reference.value();check(convertP010Bt709LimitedToRgba16Float(view,{cpu.half_bits.data(),cpu.width,cpu.height,cpu.row_stride,cpu.half_bits.size()*2}));
                if(converted.value().half_bits!=cpu.half_bits)throw std::runtime_error("Real MPP -> OpenGL conversion differs from CPU contract");
                std::cout<<"camera="<<i<<" mpp_to_opengl_half_bits=exact pixels="<<std::size_t(image.width)*image.height<<'\n';
                gpu_inputs[i]=view;cpu_references[i]=std::move(cpu);
            }
            if(hashes && (!first_three || scheduler.emittedPairCount()<=3))std::cout<<"frame="<<scheduler.emittedPairCount()-1<<" camera="<<i<<" pts="<<f.pts.value<<'/'<<f.pts.timescale<<" hash="<<std::hex<<hash(*f.p010_frame)<<std::dec<<'\n';}
        if(gpu_check && scheduler.emittedPairCount()==1){
            // Diagnostic mesh exercises both actual camera textures; it is not OSV calibration.
            DjiEisDualCameraCpuMesh mesh;mesh.width=2;mesh.height=2;
            mesh.master={{0,0},{1,0},{0,1},{1,1}};
            mesh.slave={{1,0},{0,0},{1,1},{0,1}};
            DjiPanoRectMaskPair masks{{2,2,{255,128,0,255},false},{2,2,{64,255,255,0},false}};
            auto resident=gpu.renderPanoRectP010Bt709LimitedRows(mesh,masks,960,480,192,96,gpu_inputs[1],gpu_inputs[0]);
            if(!resident)throw std::runtime_error(resident.status().message);
            auto reference=gpu.renderPanoRectBgra8Rows(mesh,masks,960,480,192,96,cpu_references[1].view(),cpu_references[0].view());
            if(!reference)throw std::runtime_error(reference.status().message);
            if(resident.value().upper.pixels!=reference.value().upper.pixels || resident.value().lower.pixels!=reference.value().lower.pixels)
                throw std::runtime_error("Real MPP resident PanoRect differs from CPU-converted GPU input");
            std::cout<<"mpp_to_resident_panorect=exact diagnostic_mesh=1 rows=96\n";
        }
    }};
    auto push=[&](unsigned i,std::vector<DecodedVideoFrame>& frames){for(auto& f:frames)check(scheduler.pushDecodedFrame(demux->info().camera_streams[i].camera,std::move(f)));consume();
        if(scheduler.pendingDecodedFrameCount()>48)throw std::runtime_error("Demux interleave exceeds bounded P010 queue");};
    while(true){auto read=demux->readPacket();if(!read)throw std::runtime_error(read.status().message);if(!read.value())break;
        auto* packet=std::get_if<OsvCameraVideoPacket>(&*read.value());if(!packet)continue;
        unsigned i=packet->camera==OsvCamera::camera01_slave?0:1;
        check(scheduler.registerSubmittedFrame(packet->camera,packet->sample.pts));++submitted[i];
        std::vector<DecodedVideoFrame> frames;check(decoders[i]->decode(packet->sample,frames));push(i,frames);
    }
    for(unsigned i=0;i<2;++i)check(scheduler.endInput(demux->info().camera_streams[i].camera));
    for(unsigned i=0;i<2;++i){std::vector<DecodedVideoFrame> frames;check(decoders[i]->finish(frames));push(i,frames);}
    check(scheduler.finish());
    if(submitted[0]!=scheduler.emittedPairCount() || submitted[1]!=scheduler.emittedPairCount())throw std::runtime_error("Submitted/output counts differ");
    std::cout<<"backend=mpp pairs="<<scheduler.emittedPairCount()<<" pending="<<scheduler.pendingDecodedFrameCount()<<" eos=both seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
