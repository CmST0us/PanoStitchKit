// Non-installed diagnostic. Uses the same bounded native factories as export.
// Preload/generate/upload is outside timing. No stitch, scaling, muxing or disk I/O
// in timed loops. A decode pair means one completed picture from each OSV eye.
#include "apple_video_bridge.hpp"
#include "pano/containers/mp4/hevc_muxer.hpp"
#include "pano/platforms/apple/video_codec.hpp"
#include "pano/containers/osv/demuxer.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/platforms/metal/kernels/p010_convert.hpp"
#include "pano/platforms/video/decoded_frame_queue.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace pano;
namespace metal=pano::platforms::metal;
namespace osv=pano::containers::osv;
using Clock=std::chrono::steady_clock;
template<class T> T take(Result<T> result) {
    if(!result) throw std::runtime_error(result.error().describe());
    return std::move(result).value();
}
void check(Status result) { if(!result)throw std::runtime_error(result.error().describe()); }
struct Timing {
    Clock::time_point start=Clock::now(),last=start;
    std::size_t target,completed=0;
    explicit Timing(std::size_t n):target(n){}
    void progress(std::size_t n) {
        if(n==completed)return;
        completed=n;last=Clock::now();
        if(n%50==0 || n==target) std::printf("BENCH_PROGRESS\t%zu\t%.9f\n",n,std::chrono::duration<double>(last-start).count());
    }
    void stalled() const { if(Clock::now()-last>std::chrono::seconds(30))throw std::runtime_error("No codec progress for 30 seconds"); }
    void finish() {if(completed!=target)throw std::runtime_error("Incomplete output count");
        const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        std::printf("BENCH_RESULT\t%zu\t%.9f\t%.6f\n",completed,seconds,completed/seconds);}
};
int main(int argc,char**argv) try {
    pano::platforms::apple::AppleEncoderPolicy policy;
    std::string policyName="default", outputPath;
    // Evaluation flags are tool-only; product registration remains unchanged.
    std::vector<char*> positional{argv[0]};
    for(int i=1;i<argc;++i) {
        std::string_view arg=argv[i];
        if(arg=="--policy" && i+1<argc) {
            policyName=argv[++i];policy={};
            if(policyName=="speed")policy.prioritizeSpeedOverQuality=true;
            else if(policyName=="realtime")policy.realTime=true;
            else if(policyName=="speed-realtime")policy.realTime=policy.prioritizeSpeedOverQuality=true;
            else if(policyName!="default")throw std::runtime_error("Unknown encoder policy");
        } else if(arg=="--output" && i+1<argc)outputPath=argv[++i];
        else positional.push_back(argv[i]);
    }
    argc=static_cast<int>(positional.size());argv=positional.data();
    if(argc<3)throw std::runtime_error("Usage: pano-bench-apple-codec decode INPUT.OSV FRAMES | encode FRAMES [RAW_P010]");
    const bool decode=std::string_view(argv[1])=="decode";
    if(!decode && std::string_view(argv[1])!="encode")throw std::runtime_error("Unknown mode");
    if(decode && argc!=4)throw std::runtime_error("decode needs input and pair count");
    if(!decode && argc!=3 && argc!=4)throw std::runtime_error("encode takes count and optional P010 file");
    const auto count=std::stoul(argv[decode?3:2]);
    if(!count || count>6000)throw std::runtime_error("Frame count must be 1..6000");
    metal::MetalContext context;
    check(context.initialize(metal::kernels::p010ShaderSource(),false));
    auto pool=take(metal::MetalResourcePool::create(context));
    ProviderRegistry registry;
    check(pano::assembly::registerAppleMetalVideo(context,pool,registry,BackendDeviceID{2},policy));
    if(decode) {
        auto demux=take(osv::Demuxer::open(argv[2]));
        std::array<std::vector<EncodedSample>,2> packets;
        std::size_t bytes=0;
        while(packets[0].size()<count || packets[1].size()<count) {
            auto p=take(demux->readPacket());
            if(!p)throw std::runtime_error("Input shorter than requested");
            if(auto* v=std::get_if<osv::CameraVideoPacket>(&*p)) {
                unsigned eye=v->camera==osv::Camera::camera01Slave?0:1;
                if(packets[eye].size()==count)continue;
                bytes+=v->sample.data.size();
                if(bytes>512U*1024U*1024U)throw std::runtime_error("Compressed preload exceeds 512 MiB cap");
                EncodedSample s;s.data=std::move(v->sample.data);s.presentationTime=v->sample.presentationTime;
                s.decodeTime=v->sample.decodeTime;s.duration=v->sample.duration;s.keyframe=v->sample.keyframe;
                packets[eye].push_back(std::move(s));
            }
        }
        auto factory=take(registry.acquireNamed<VideoDecoderFactory>("apple.videotoolbox.metal.decode"));
        std::array<std::unique_ptr<VideoDecoding>,2> decoders;
        for(unsigned eye=0;eye<2;++eye) {
            VideoDecoderRequest request;request.codec="hevc";request.outputDomain=metal::kMetalDomain;
            request.configuration=demux->info().cameraStreams[eye].hvcc;
            decoders[eye]=take(factory->open(request));
            const auto &info=demux->info().cameraStreams[eye];
            std::printf("BENCH_INPUT\t%u\t%ux%u\n",eye,info.width,info.height);
        }
        std::printf("BENCH_CONFIG\tdecode\t%zu pairs\t%zu compressed bytes\tnative Metal import\n",count,bytes);
        std::array<std::size_t,2> sent{},received{};
        Timing timer(count);
        auto drainReady=[&](unsigned eye) {
            for(;;) {DecodedPicture picture;auto outcome=take(decoders[eye]->receive(&picture));
                if(outcome==ReceiveOutcome::produced) {++received[eye];timer.progress(std::min(received[0],received[1]));}
                else if(outcome==ReceiveOutcome::formatChanged)continue;
                else break;
            }
        };
        while(sent[0]<count || sent[1]<count) {
            bool moved=false;
            for(unsigned eye=0;eye<2;++eye) {
                drainReady(eye);
                if(sent[eye]<count) {
                    auto outcome=take(decoders[eye]->submit(packets[eye][sent[eye]]));
                    if(outcome==SubmitOutcome::accepted){++sent[eye];moved=true;}
                }
            }
            timer.stalled();
            if(!moved)std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        for(unsigned eye=0;eye<2;++eye) {check(decoders[eye]->drain());drainReady(eye);}
        if(received[0]!=count || received[1]!=count)throw std::runtime_error("Missing decoded pictures");
        timer.finish();
    } else {
        auto host=platforms::host::HostResourcePool::create();
        auto access=std::make_shared<platforms::host::HostResourceAccess>(host);
        metal::MetalResourceAccess metalAccess(pool,access);
        const std::size_t width=7680,height=3840;
        auto descriptor=platforms::video::p010Descriptor(width,height);
        // The generic queue helper defaults to HDR. Export is limited BT.709.
        descriptor.color={ColorSpec::Primaries::bt709,ColorSpec::Transfer::bt709,
                          ColorSpec::Matrix::bt709,ColorSpec::Range::limited};
        std::ifstream raw;
        if(argc==4) {raw.open(argv[3],std::ios::binary);if(!raw)throw std::runtime_error("Cannot open raw P010");}
        std::vector<ImageSurface> inputs;
        // Four immutable GPU inputs, 354 MB; no mutation while VT is reading.
        for(unsigned frame=0;frame<4;++frame) {
            auto cpu=take(host->acquireImage(descriptor));
            auto mapped=take(access->mapOutput(cpu,descriptor));
            for(unsigned plane=0;plane<2;++plane) {
                auto view=take(mapped->plane(plane));
                for(std::size_t y=0;y<(plane?height/2:height);++y) {
                    auto *row=reinterpret_cast<std::uint16_t*>(view.data+y*view.rowStride);
                    if(raw.is_open()) {raw.read(reinterpret_cast<char*>(row),width*2);if(!raw)throw std::runtime_error("Need four packed P010 frames");}
                    else for(std::size_t x=0;x<width;++x)row[x]=(plane?512:64+(x/8+y/8+frame*37)%877)<<6;
                }
            }
            mapped.reset();
            auto ready=take(std::move(cpu).publish(immediateCompletion()));
            auto gpu=take(pool->acquireImage(descriptor));
            check(metalAccess.uploadFromHost(ImageSurface{descriptor,std::move(ready)},gpu,descriptor));
            inputs.emplace_back(descriptor,take(std::move(gpu).publish(immediateCompletion())));
        }
        VideoEncoderRequest request;request.codec="hevc";request.input=descriptor;request.inputDomain=metal::kMetalDomain;
        request.averageBitrate=60000000;request.frameRateNumerator=50;request.frameRateDenominator=1;request.requireHardware=true;
        auto factory=take(registry.acquireNamed<VideoEncoderFactory>("apple.videotoolbox.metal.encode"));
        auto encoder=take(factory->open(request));
        std::printf("BENCH_CONFIG\tencode\t7680x3840\tMain10\t50/1\t60000000\tBT.709 limited\t%s four-frame loop\n",raw.is_open()?"real P010":"gradient");
        std::printf("BENCH_POLICY\t%s\n",policyName.c_str());
        // Keep only compressed samples during timing; mux afterwards.
        std::vector<EncodedSample> saved;
        Timing timer(count);std::size_t received=0,sent=0,bytes=0;
        auto drainReady=[&](){for(;;){EncodedSample sample;auto outcome=take(encoder->receive(&sample));
            if(outcome!=ReceiveOutcome::produced)break;
            bytes+=sample.data.size();timer.progress(++received);
            if(!outputPath.empty()) {
                if(bytes>512U*1024U*1024U)throw std::runtime_error("Compressed output exceeds 512 MiB cap");
                saved.push_back(std::move(sample));
            }}};
        while(sent<count) {
            drainReady();TimedPicture picture;picture.image=inputs[sent%inputs.size()];
            picture.presentationTime=MediaTime::makeUnchecked(sent,50,clocks::presentation);
            picture.duration=MediaTime::makeUnchecked(1,50,clocks::presentation);
            auto outcome=take(encoder->submit(std::move(picture)));
            if(outcome==SubmitOutcome::accepted)++sent;
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
            timer.stalled();
        }
        check(encoder->drain());drainReady();timer.finish();
        std::printf("BENCH_BYTES\t%zu\n",bytes);
        if(!outputPath.empty()) {
            containers::mp4::MuxerConfig config;config.outputPath=outputPath;config.width=width;config.height=height;
            config.timeBase={1,50000};config.frameRate={50,1};config.color=descriptor.color;
            auto mux=take(containers::mp4::HevcMuxer::create(config));
            for(auto& sample:saved) {
                containers::mp4::VideoSample v;v.data=std::move(sample.data);v.presentationTime=sample.presentationTime;
                v.decodeTime=sample.decodeTime;v.duration=sample.duration;v.keyframe=sample.keyframe;
                v.decoderConfigurationRecord=std::move(sample.decoderConfiguration);check(mux->writeSample(v));
            }
            check(mux->finish());
        }
    }
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
