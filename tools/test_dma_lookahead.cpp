// Manual Rockchip hardware regression. Uses caller-provided OSV/resources/model;
// creates no output video and contains no reference images or model data.
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "panostitchkit/mpp_video_decoder.hpp"
#include "panostitchkit/osv_frame_scheduler.hpp"
#include "panostitchkit/rga_video.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace panostitchkit;
namespace {
void require(bool value,const std::string& message) {
    if(!value)throw std::runtime_error(message);
}
void check(Status status) { require(status.ok(),status.message); }
template<class T> T take(Result<T> result) {
    if(!result)throw std::runtime_error(result.status().message);
    return std::move(result).value();
}
std::size_t positive(const std::string& text) {
    require(!text.empty() && text.find_first_not_of("0123456789")==std::string::npos,
            "Expected a positive integer");
    const auto value=std::stoull(text);
    require(value && value<=std::numeric_limits<std::size_t>::max(),"Integer is out of range");
    return static_cast<std::size_t>(value);
}
struct Fixture {
    bool asynchronous=false;
    DjiVideoMetadata metadata;
    DjiOq101Main10StitcherOptions options;
    // Decoder contexts outlive their retained native surfaces.
    std::array<std::unique_ptr<MppHevcDecoder>,2> decoders;
    std::vector<DjiOq101Main10DmaBufInput> frames;
    DmaBufImage output;
};
Fixture load(const std::string& path,const std::string& resources,
             const std::string& model,std::size_t width,std::size_t seamWidth,bool afbc) {
    constexpr std::size_t count=3;
    Fixture fixture;
    fixture.metadata=take(readDjiVideoMetadata(path));
    require(fixture.metadata.imu_frames.size()>=count,"At least three metadata frames are required");
    auto demux=take(OsvDemuxer::open(path));
    const auto streams=demux->info().camera_streams;
    const auto fps=streams[0].r_frame_rate;
    require(fps.valid() && fixture.metadata.sensor_frame_rate &&
            std::abs(double(*fixture.metadata.sensor_frame_rate)-double(fps.numerator)/fps.denominator)<.01,
            "Video and metadata frame rates differ");
    for(unsigned eye=0;eye<2;++eye) {
        const auto& stream=streams[eye];
        require(stream.width==streams[0].width && stream.height==streams[0].height &&
                stream.r_frame_rate.numerator==fps.numerator && stream.r_frame_rate.denominator==fps.denominator &&
                stream.pixel_format==VideoToolboxPixelFormat::p010_video_range &&
                stream.color.primaries==VideoColorPrimaries::bt709 &&
                stream.color.transfer==VideoTransferFunction::bt709 && stream.color.matrix==VideoYCbCrMatrix::bt709,
                "Requires matching BT.709 limited Main10 eyes");
        if(afbc){
            auto invalid=MppHevcDecoder::create({stream.parameter_sets,stream.color,stream.pixel_format,false,true});
            require(!invalid && invalid.status().code==ErrorCode::invalid_argument,
                    "AFBC request without native DMA output was accepted");
        }
        fixture.decoders[eye]=take(MppHevcDecoder::create(
            {stream.parameter_sets,stream.color,stream.pixel_format,true,afbc}));
    }
    OsvDualCameraFrameScheduler scheduler;
    std::array<std::size_t,2> submitted{};
    auto collect=[&](unsigned eye,std::vector<DecodedVideoFrame>& frames) {
        for(auto& frame:frames)check(scheduler.pushDecodedFrame(streams[eye].camera,std::move(frame)));
        while(auto pair=take(scheduler.popReady())) {
            const auto index=fixture.frames.size();
            require(index<count && pair->pts.valid() &&
                    static_cast<__int128>(pair->pts.value)*fps.numerator==
                    static_cast<__int128>(index)*fps.denominator*pair->pts.timescale,
                    "Decoded frame order does not match metadata");
            require(pair->camera01_slave.dma_buf_frame && pair->camera00_master.dma_buf_frame,
                    "MPP did not return native DMA-BUF frames");
            const auto slave=*pair->camera01_slave.dma_buf_frame;
            const auto master=*pair->camera00_master.dma_buf_frame;
            check(slave.validate());check(master.validate());
            const auto expected=afbc?DmaBufPixelFormat::afbc_yuv420_10bit:DmaBufPixelFormat::nv15;
            require(slave.format==expected && master.format==expected,
                    "This lifecycle test requires the requested direct MPP layout");
            fixture.frames.push_back({index,slave,master});
        }
        require(scheduler.pendingDecodedFrameCount()<=count*2,"Unexpected decode queue growth");
    };
    while(submitted[0]<count || submitted[1]<count) {
        auto packet=take(demux->readPacket());
        require(bool(packet),"Input ended before three frames per eye");
        const auto* video=std::get_if<OsvCameraVideoPacket>(&*packet);
        if(!video)continue;
        const unsigned eye=video->camera==OsvCamera::camera01_slave?0:1;
        if(submitted[eye]==count)continue;
        check(scheduler.registerSubmittedFrame(video->camera,video->sample.pts));
        ++submitted[eye];
        std::vector<DecodedVideoFrame> frames;
        check(fixture.decoders[eye]->decode(video->sample,frames));
        collect(eye,frames);
    }
    for(unsigned eye=0;eye<2;++eye)check(scheduler.endInput(streams[eye].camera));
    for(unsigned eye=0;eye<2;++eye) {
        std::vector<DecodedVideoFrame> frames;
        check(fixture.decoders[eye]->finish(frames));collect(eye,frames);
    }
    check(scheduler.finish());
    require(fixture.frames.size()==count,"Did not decode exactly three paired frames");
    auto& options=fixture.options;
    options.input_width=streams[0].width;options.input_height=streams[0].height;
    options.output_width=width;options.output_height=width/2;
    options.resource_root=resources;options.ordinary_rknn_model=model;
    options.compute_backend=DjiOq101Main10ComputeBackend::opengl_es;
    options.ordinary_inference_backend=DjiAiInferenceBackend::rknn_fp16;
    options.ordinary_seam_width=seamWidth;
    fixture.output=take(allocateDmaBufImage(static_cast<std::uint32_t>(width),
        static_cast<std::uint32_t>(width/2),DmaBufPixelFormat::rgba8));
    if(afbc){
        auto status=convertRgaDmaBuf(fixture.frames[0].slave,fixture.output);
        require(!status && status.code==ErrorCode::unsupported,"RGA accepted an unimplemented compressed input layout");
        auto allocated=allocateDmaBufImage(64,64,DmaBufPixelFormat::afbc_yuv420_10bit);
        require(!allocated && allocated.status().code==ErrorCode::invalid_argument,"RGA allocated a fake AFBC surface");
    }
    return fixture;
}
void initialize(DjiOq101Main10Stitcher& stitcher,const Fixture& fixture) {
    check(stitcher.initialize(fixture.metadata,fixture.options));
    require(stitcher.state()==DjiOq101Main10StitcherState::ready && stitcher.nextFrameIndex()==0,
            "Initialization did not start a fresh clip");
}
bool residentImagesEnabled() {
    const char* images=std::getenv("PSK_GLES_RESIDENT_IMAGES");
    const char* overlap=std::getenv("PSK_GLES_RESIDENT_OVERLAP");
    // Match SDK initialization: both default on; either exact "0" selects
    // the diagnostic route with CPU overlap images.
    return (!images || std::strcmp(images,"0")!=0) &&
           (!overlap || std::strcmp(overlap,"0")!=0);
}
void checkTransfers(const DjiOq101Main10FrameDiagnostics& diagnostics) {
    const auto detail="frame="+std::to_string(diagnostics.frame_index)+
        " Pano="+std::to_string(diagnostics.pano_bgra8_readback_count)+
        " seam="+std::to_string(diagnostics.cylinder_seam_bgra8_upload_count)+
        " explicit="+std::to_string(diagnostics.explicit_bgra8_readback_count);
    require(diagnostics.gpu_native_input_output && !diagnostics.original_rgba16float_upload_count &&
            !diagnostics.final_rgba16float_readback_count,"DMA raw/final surfaces crossed the CPU boundary: "+detail);
    require(!diagnostics.explicit_bgra8_readback_count,"DMA processing performed an explicit image readback: "+detail);
    if(residentImagesEnabled()) {
        require(!diagnostics.pano_bgra8_readback_count && !diagnostics.cylinder_seam_bgra8_upload_count,
                "Resident current/next processing transferred an overlap image: "+detail);
    } else {
        // A prefetched final frame can legitimately have no Pano readback in
        // this call. Every legacy Cylinder still uploads its CPU seam.
        require(diagnostics.cylinder_seam_bgra8_upload_count>0,
                "Legacy route failed to report its measured seam upload: "+detail);
    }
}
DjiOq101Main10FrameDiagnostics process(DjiOq101Main10Stitcher& stitcher,const Fixture& fixture,
    std::size_t index,std::shared_ptr<const DjiOq101Main10DmaBufInput> next={},
    std::shared_ptr<const DjiOq101Main10DmaBufInput> second={}) {
    const auto& frame=fixture.frames.at(index);
    auto result=take(fixture.asynchronous
        ?stitcher.submitDmaBufFrame(index,frame.slave,frame.master,fixture.output,std::move(next),std::move(second))
        :stitcher.processDmaBufFrame(index,frame.slave,frame.master,fixture.output,std::move(next),std::move(second)));
    require(bool(result.completion)==fixture.asynchronous,"Unexpected DMA completion mode");
    if(result.completion)check(result.completion->wait());
    require(result.diagnostics.frame_index==index && stitcher.nextFrameIndex()==index+1 &&
            stitcher.state()==DjiOq101Main10StitcherState::ready,
            "Successful DMA frame did not advance exactly once");
    require(result.panorama.fd==fixture.output.fd && std::isfinite(result.diagnostics.flow_min) &&
            std::isfinite(result.diagnostics.flow_max),"Invalid output surface or flow diagnostics");
    checkTransfers(result.diagnostics);
    return result.diagnostics;
}
void rejected(DjiOq101Main10Stitcher& stitcher,const Fixture& fixture,
              std::size_t index,const DjiOq101Main10DmaBufInput& frame,const char* name) {
    auto result=stitcher.processDmaBufFrame(index,frame.slave,frame.master,fixture.output);
    require(!result && result.status().code==ErrorCode::invalid_argument,
            std::string(name)+": bad lookahead identity was not rejected before device work");
    require(stitcher.state()==DjiOq101Main10StitcherState::execution_failed && stitcher.nextFrameIndex()==1,
            std::string(name)+": rejection did not close the clip at frame one");
    const auto& original=fixture.frames[1];
    auto retry=stitcher.processDmaBufFrame(1,original.slave,original.master,fixture.output);
    require(!retry && retry.status().code==ErrorCode::unsupported,
            std::string(name)+": failed clip accepted a retry without reset");
    std::cout<<"passed="<<name<<'\n';
}
// A new control block retaining the original allocation, with the same get()
// pointer. This must not compare equal merely because fd and pointer agree.
std::shared_ptr<void> differentOwner(const std::shared_ptr<void>& lease) {
    return std::shared_ptr<void>(lease.get(),[keep=lease](void*){});
}
struct TrackedAnnouncement {
    std::shared_ptr<DjiOq101Main10DmaBufInput> input;
    std::array<std::weak_ptr<void>,2> leases;
};
TrackedAnnouncement tracked(const DjiOq101Main10DmaBufInput& frame) {
    auto input=std::make_shared<DjiOq101Main10DmaBufInput>(frame);
    input->slave.lease=differentOwner(frame.slave.lease);
    input->master.lease=differentOwner(frame.master.lease);
    return {input,{input->slave.lease,input->master.lease}};
}
void checkReleased(const TrackedAnnouncement& item,const char* operation) {
    require(item.leases[0].expired() && item.leases[1].expired(),
            std::string(operation)+" retained unconsumed input leases");
}
} // namespace

int main(int argc,char** argv) try {
    require(argc>=2,"Usage: pano_test_dma_lookahead input.OSV --resources snapshot --rknn-model file [--int8] [--afbc] [--async-gpu] [--width 3840] [--seam-width 960]");
    std::string resources,model;bool asynchronous=false,quantized=false,afbc=false;
    std::size_t width=3840,seamWidth=960;
    for(int at=2;at<argc;++at) {
        const std::string option=argv[at];
        if(option=="--async-gpu"){asynchronous=true;continue;}
        if(option=="--int8"){quantized=true;continue;}
        if(option=="--afbc"){afbc=true;continue;}
        require(at+1<argc,"Missing value for "+option);
        const std::string value=argv[++at];
        if(option=="--resources")resources=std::filesystem::absolute(value).string();
        else if(option=="--rknn-model")model=std::filesystem::absolute(value).string();
        else if(option=="--width")width=positive(value);
        else if(option=="--seam-width")seamWidth=positive(value);
        else throw std::runtime_error("Unknown option: "+option);
    }
    require(!resources.empty() && !model.empty(),"--resources and --rknn-model are required");
    require(width>=4 && width<=7680 && width%4==0,"Output width must be a multiple of four in 4..7680");
    auto fixture=load(argv[1],resources,model,width,seamWidth,afbc);
    if(quantized)fixture.options.ordinary_inference_backend=DjiAiInferenceBackend::rknn_int8;
    fixture.asynchronous=asynchronous;
    std::cout<<"transfer_expectation="<<(residentImagesEnabled()?"resident_zero_overlap_transfers":"legacy_measured_overlap_transfers")<<'\n';
    DjiOq101Main10Stitcher stitcher;
    initialize(stitcher,fixture);
    auto next=std::make_shared<DjiOq101Main10DmaBufInput>(fixture.frames[1]);
    const auto first=process(stitcher,fixture,0,next);
    // Mutation through a caller-owned alias must not change the SDK snapshot.
    next->frame_index=2;++next->slave.size_bytes;
    const auto second=process(stitcher,fixture,1,std::make_shared<DjiOq101Main10DmaBufInput>(fixture.frames[2]));
    const auto last=process(stitcher,fixture,2);
    if(!residentImagesEnabled())require(first.pano_bgra8_readback_count || second.pano_bgra8_readback_count ||
        last.pano_bgra8_readback_count,"Legacy three-frame route never reported its Pano readback");
    std::cout<<"passed=three_frames_and_announcement_snapshot\n";
    if(residentImagesEnabled()) {
        const auto announcement=[&](std::size_t index){return std::make_shared<DjiOq101Main10DmaBufInput>(fixture.frames[index]);};
        stitcher.reset();initialize(stitcher,fixture);
        auto first_next=announcement(1),second_next=announcement(2);
        const auto deep_first=process(stitcher,fixture,0,first_next,second_next);
        second_next->frame_index=0;++second_next->slave.size_bytes;
        const auto deep_second=process(stitcher,fixture,1,announcement(2));
        const auto deep_last=process(stitcher,fixture,2);
        require(deep_first.flow_min==first.flow_min && deep_first.flow_max==first.flow_max &&
                deep_second.flow_min==second.flow_min && deep_second.flow_max==second.flow_max &&
                deep_last.flow_min==last.flow_min && deep_last.flow_max==last.flow_max,
                "Two-frame lookahead changed ordered flow diagnostics");
        std::cout<<"passed=two_frame_order_snapshot_and_drain\n";
        for(unsigned kind=0;kind<3;++kind){
            stitcher.reset();initialize(stitcher,fixture);
            auto following=announcement(1),far=announcement(2);
            if(kind==0)following.reset();
            if(kind==1)far->frame_index=1;
            if(kind==2)far->slave.size_bytes=0;
            auto rejected=stitcher.processDmaBufFrame(0,fixture.frames[0].slave,fixture.frames[0].master,
                fixture.output,following,far);
            require(!rejected && rejected.status().code==ErrorCode::invalid_argument &&
                stitcher.state()==DjiOq101Main10StitcherState::execution_failed && stitcher.nextFrameIndex()==0,
                "Invalid second announcement was accepted");
        }
        for(unsigned kind=0;kind<3;++kind){
            stitcher.reset();initialize(stitcher,fixture);
            process(stitcher,fixture,0,announcement(1),announcement(2));
            auto repeated=announcement(2);
            if(kind==0)repeated.reset();
            if(kind==1)++repeated->slave.size_bytes;
            if(kind==2)repeated->master.lease=differentOwner(repeated->master.lease);
            auto rejected=stitcher.processDmaBufFrame(1,fixture.frames[1].slave,fixture.frames[1].master,
                fixture.output,repeated);
            require(!rejected && rejected.status().code==ErrorCode::invalid_argument &&
                stitcher.state()==DjiOq101Main10StitcherState::execution_failed && stitcher.nextFrameIndex()==1,
                "Changed or missing repeated second announcement was accepted");
        }
        std::cout<<"passed=two_frame_rejects_invalid_and_changed_announcements\n";
        {
            stitcher.reset();initialize(stitcher,fixture);
            auto near=tracked(fixture.frames[1]),far=tracked(fixture.frames[2]);
            process(stitcher,fixture,0,near.input,far.input);
            auto consumed=*near.input;near.input.reset();far.input.reset();
            auto failed=stitcher.processDmaBufFrame(1,consumed.slave,consumed.master,fixture.output);
            require(!failed && stitcher.state()==DjiOq101Main10StitcherState::execution_failed,
                    "Missing repeated announcement did not fail the clip");
            consumed={};
            checkReleased(near,"Two-frame failed call near input");
            checkReleased(far,"Two-frame failed call far input");
        }
        {
            stitcher.reset();initialize(stitcher,fixture);
            auto far=announcement(2);far->slave.fd=std::numeric_limits<int>::max();
            check(far->slave.validate());
            auto failed=stitcher.processDmaBufFrame(0,fixture.frames[0].slave,fixture.frames[0].master,
                fixture.output,announcement(1),far);
            require(!failed && stitcher.state()==DjiOq101Main10StitcherState::execution_failed &&
                    stitcher.nextFrameIndex()==0,"Second-frame GPU preparation failure committed a frame");
        }
        std::cout<<"passed=two_frame_error_joins_pending_and_discards_compensation\n";
        for(bool destroy:{false,true}){
            auto near=tracked(fixture.frames[1]),far=tracked(fixture.frames[2]);
            auto pending=std::make_unique<DjiOq101Main10Stitcher>();initialize(*pending,fixture);
            auto result=take(pending->submitDmaBufFrame(0,fixture.frames[0].slave,fixture.frames[0].master,
                fixture.output,near.input,far.input));
            near.input.reset();far.input.reset();
            if(destroy)pending.reset();else pending->reset();
            check(result.completion->wait());result.completion.reset();
            checkReleased(near,"Two-frame reset/destruction near input");
            checkReleased(far,"Two-frame reset/destruction far input");
        }
        stitcher.reset();initialize(stitcher,fixture);
        const auto replay=process(stitcher,fixture,0,announcement(1),announcement(2));
        require(replay.flow_min==first.flow_min && replay.flow_max==first.flow_max,"Two-frame reset replay changed flow");
        stitcher.reset();
        std::cout<<"passed=two_frame_pending_reset_destroy_and_replay\n";
    }
    for(unsigned kind=0;kind<(afbc?4U:3U);++kind) {
        stitcher.reset();initialize(stitcher,fixture);
        process(stitcher,fixture,0,std::make_shared<DjiOq101Main10DmaBufInput>(fixture.frames[1]));
        auto changed=fixture.frames[1];
        if(kind==0)rejected(stitcher,fixture,2,changed,"wrong_frame");
        else if(kind==1) {
            ++changed.slave.size_bytes;check(changed.slave.validate());
            rejected(stitcher,fixture,1,changed,"changed_descriptor");
        } else if(kind==3) {
            changed.slave.crop_top+=2;check(changed.slave.validate());
            rejected(stitcher,fixture,1,changed,"changed_afbc_crop");
        } else {
            changed.slave.lease=differentOwner(changed.slave.lease);
            require(changed.slave.fd==fixture.frames[1].slave.fd &&
                    changed.slave.lease.get()==fixture.frames[1].slave.lease.get() &&
                    (changed.slave.lease.owner_before(fixture.frames[1].slave.lease) ||
                     fixture.frames[1].slave.lease.owner_before(changed.slave.lease)),
                    "Different-owner fixture did not preserve fd and pointer");
            rejected(stitcher,fixture,1,changed,"same_fd_pointer_different_lease");
        }
    }
    stitcher.reset();initialize(stitcher,fixture);
    auto pending=tracked(fixture.frames[1]);
    process(stitcher,fixture,0,pending.input);pending.input.reset();
    require(!pending.leases[0].expired() && !pending.leases[1].expired(),"SDK did not retain announced leases");
    stitcher.reset();checkReleased(pending,"reset");
    require(stitcher.state()==DjiOq101Main10StitcherState::uninitialized && stitcher.nextFrameIndex()==0,
            "Reset retained frame state");
    initialize(stitcher,fixture);process(stitcher,fixture,0);
    stitcher.reset();
    std::cout<<"passed=reset_unconsumed_pending_and_reinitialize\n";
    {
        auto scoped=std::make_unique<DjiOq101Main10Stitcher>();
        initialize(*scoped,fixture);
        auto held=tracked(fixture.frames[1]);
        process(*scoped,fixture,0,held.input);held.input.reset();
        require(!held.leases[0].expired() && !held.leases[1].expired(),"Destructor fixture has no retained pending");
        scoped.reset();checkReleased(held,"destruction");
    }
    if(asynchronous){
        initialize(stitcher,fixture);
        auto nextTracked=tracked(fixture.frames[1]);
        const auto& frame=fixture.frames[0];
        auto submitted=take(stitcher.submitDmaBufFrame(0,frame.slave,frame.master,fixture.output,nextTracked.input));
        require(bool(submitted.completion),"Missing completion before pending reset");
        nextTracked.input.reset();stitcher.reset();
        check(submitted.completion->wait());checkReleased(nextTracked,"asynchronous pending reset");
        std::cout<<"passed=async_pending_inference_and_render_reset\n";
    }
    std::cout<<"passed=destruct_unconsumed_pending\nDMA lookahead lifecycle: all cases passed\n";
    return 0;
} catch(const std::exception& error) {
    std::cerr<<"DMA lookahead lifecycle failed: "<<error.what()<<'\n';return 1;
}
