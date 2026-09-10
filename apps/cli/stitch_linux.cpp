#include "runtime_paths.hpp"
// Linux ordinary AI/EIS export: MPP Main10 decode -> GLES + source AI -> MPP
// HEVC Main 8-bit -> MP4. Native GPU arithmetic, not a Metal parity claim.
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "panostitchkit/mpp_video_decoder.hpp"
#include "panostitchkit/mpp_video_encoder.hpp"
#include "panostitchkit/osv_frame_scheduler.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/rga_video.hpp"
#include "../../src/internal/bounded_channel.hpp"
#include <thread>
#include <mutex>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>

using namespace panostitchkit;
using Clock = std::chrono::steady_clock;
static void check(Status status) { if (!status) throw std::runtime_error(status.message); }
template<class T> static T take(Result<T> result) {
    if (!result) throw std::runtime_error(result.status().message);
    return std::move(result).value();
}
static std::size_t positive(const std::string& text) {
    std::size_t end = 0;
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected positive integer");
    auto value = std::stoull(text, &end);
    if (!value || end != text.size() || value > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Expected positive integer");
    return value;
}
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
static std::size_t countPairs(const std::string& input) {
    auto demux = take(OsvDemuxer::open(input));
    std::array<std::size_t, 2> count{};
    while (auto packet = take(demux->readPacket()))
        if (auto video = std::get_if<OsvCameraVideoPacket>(&*packet))
            ++count[video->camera == OsvCamera::camera01_slave ? 0 : 1];
    if (!count[0] || count[0] != count[1]) throw std::runtime_error("Dual video frame counts differ or are empty");
    return count[0];
}
static ConstP010Bt709LimitedView p010(const DecodedVideoFrame& frame) {
    if (!frame.p010_frame) throw std::runtime_error("MPP did not return owned P010");
    const auto& f = *frame.p010_frame;
    return {f.width, f.height,
        {f.y_plane.data(), std::size_t(f.width)*2, f.y_plane.size()*2},
        {f.uv_plane.data(), std::size_t(f.width)*2, f.uv_plane.size()*2}};
}
// Explicit BT.709 limited quantization with 2x2 chroma averaging. A half lookup
// avoids scalar bit decoding in the full-resolution output loop.
static void nv12(ConstRgba16FloatImageView input, std::vector<std::uint8_t>& output) {
    static const auto lut = [] {
        std::array<float, 65536> table{};
        for (unsigned i=0;i<table.size();++i) {
            float v = decodeIeee754Binary16(i);
            table[i] = std::isnan(v) ? 0.f : std::clamp(v, 0.f, 1.f);
        }
        return table;
    }();
    const auto w=input.width, h=input.height;
    output.resize(w*h*3/2);
    auto code=[](float x,int lo,int hi){return std::uint8_t(std::clamp(int(std::floor(x+0.5f)),lo,hi));};
    for (std::size_t y=0;y<h;y+=2) for (std::size_t x=0;x<w;x+=2) {
        float cb=0, cr=0;
        for (unsigned dy=0;dy<2;++dy) for (unsigned dx=0;dx<2;++dx) {
            const auto* p=input.data+(y+dy)*(input.row_stride/2)+(x+dx)*4;
            float r=lut[p[0]],g=lut[p[1]],b=lut[p[2]];
            float l=.2126f*r+.7152f*g+.0722f*b;
            output[(y+dy)*w+x+dx]=code(16.f+219.f*l,16,235);
            cb+=(b-l)*(1.f/1.8556f); cr+=(r-l)*(1.f/1.5748f);
        }
        auto at=w*h+(y/2)*w+x;
        output[at]=code(128.f+56.f*cb,16,240);
        output[at+1]=code(128.f+56.f*cr,16,240);
    }
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--check-resources") return psk_cli::checkResources();
    if (argc == 2 && std::string(argv[1]) == "--version") {std::cout << "PanoStitchKit " << PSK_VERSION << "\n"; return 0;}
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "Usage: pano-stitch input.OSV output.mp4 [--resources DIR] [--rknn-model FILE] [--frames N] [--width 3840] [--no-audio]\n"
                     "Defaults: full video, RKNN FP16, DMA-BUF NV15, seam width 960; resources are located automatically.\n";
        return 0;
    }
    if (argc<3) throw std::runtime_error(
        "Usage: pano-stitch input.OSV output.mp4 [--resources snapshot] [--no-audio] [--dma-buf] [--async-gpu] [--dma-input rgba|nv12|nv15|afbc] [--serial] [--no-ai-lookahead] [--mnn-model file | --rknn-model file | --rknn-int8-model file | --nn-native-float] [--seam-width 960] [--frames N] [--width 3840]");
    const std::string input=argv[1], output=argv[2];
    std::string resources=psk_cli::resourceRoot();
    std::string mnnModel,rknnModel,rknnInt8Model;
    std::string dmaInput="nv15";
    std::size_t limit=0,width=3840,progress=1;
    std::size_t seamWidth=960;
    bool dma=true,serial=false,noAiLookahead=false,asyncGpu=false;
    bool nativeFloat=false,mnnVulkan=false;
    bool noAudio=false;
    const auto* fixedMasks=std::getenv("PSK_DMA_FIXED_MASKS");
    if(fixedMasks && std::string(fixedMasks)!="0" && std::string(fixedMasks)!="1")
        throw std::runtime_error("PSK_DMA_FIXED_MASKS must be 0 or 1");
    const auto* splitEstimation=std::getenv("PSK_DMA_SPLIT_ESTIMATION");
    if(splitEstimation && std::string(splitEstimation)!="0" && std::string(splitEstimation)!="1")
        throw std::runtime_error("PSK_DMA_SPLIT_ESTIMATION must be 0 or 1");
    const auto* rotationGrid=std::getenv("PSK_DMA_ROTATION_GRID");
    if(rotationGrid && std::string(rotationGrid)!="0" && std::string(rotationGrid)!="8" &&
       std::string(rotationGrid)!="16" && std::string(rotationGrid)!="32")
        throw std::runtime_error("PSK_DMA_ROTATION_GRID must be 0, 8, 16 or 32");
    const auto* rgbaInput=std::getenv("PSK_MPP_RGBA_INPUT");
    if(rgbaInput && std::string(rgbaInput)!="0" && std::string(rgbaInput)!="1")
        throw std::runtime_error("PSK_MPP_RGBA_INPUT must be 0 or 1");
    const bool rgbaEncode=rgbaInput && std::string(rgbaInput)=="1";
    const auto* lookaheadDepth=std::getenv("PSK_DMA_AI_LOOKAHEAD");
    if(lookaheadDepth && std::string(lookaheadDepth)!="1" && std::string(lookaheadDepth)!="2")
        throw std::runtime_error("PSK_DMA_AI_LOOKAHEAD must be 1 or 2");
    for (int i=3;i<argc;++i) {
        std::string key=argv[i];
        if(key=="--no-audio"){noAudio=true;continue;}
        if(key=="--dma-buf"){dma=true;continue;}
        if(key=="--async-gpu"){asyncGpu=true;continue;}
        if(key=="--serial"){serial=true;continue;}
        if(key=="--no-ai-lookahead"){noAiLookahead=true;continue;}
        if(key=="--mnn-vulkan"){mnnVulkan=true;continue;}
        if(key=="--nn-native-float"){nativeFloat=true;continue;}
        if (key=="--all-frames") {limit=0;continue;}
        if (i+1==argc) throw std::runtime_error("Missing value for "+key);
        std::string value=argv[++i];
        if (key=="--resources") resources=std::filesystem::absolute(value).string();
        else if(key=="--dma-input")dmaInput=value;
        else if(key=="--mnn-model")mnnModel=std::filesystem::absolute(value).string();
        else if(key=="--rknn-model")rknnModel=std::filesystem::absolute(value).string();
        else if(key=="--rknn-int8-model")rknnInt8Model=std::filesystem::absolute(value).string();
        else if(key=="--seam-width")seamWidth=positive(value);
        else if (key=="--frames") limit=positive(value);
        else if (key=="--width") width=positive(value);
        else if (key=="--progress-every") progress=positive(value);
        else if (key=="--backend" && value=="source") {}
        else throw std::runtime_error("Unknown option/value: "+key+" "+value);
    }
    if(mnnModel.empty() && rknnModel.empty() && rknnInt8Model.empty() && !nativeFloat) rknnModel=psk_cli::rknnModel();
    if(asyncGpu && !dma)throw std::runtime_error("--async-gpu requires --dma-buf");
    if (resources.empty()) throw std::runtime_error("--resources must name the 1.2.11 snapshot");
    if(dmaInput!="rgba" && dmaInput!="nv12" && dmaInput!="nv15" && dmaInput!="afbc")throw std::runtime_error("--dma-input must be rgba, nv12, nv15 or afbc");
    const bool directInput=dmaInput=="nv15" || dmaInput=="afbc";
    if(dmaInput=="afbc")std::cerr<<"dma_afbc=experimental sampling_reference_equivalent=0\n";
    if(dmaInput!="rgba" && !dma)throw std::runtime_error("--dma-input requires --dma-buf");
    if(rgbaEncode && !dma)throw std::runtime_error("PSK_MPP_RGBA_INPUT requires --dma-buf");
    if(fixedMasks && std::string(fixedMasks)=="1" && !dma)
        throw std::runtime_error("PSK_DMA_FIXED_MASKS requires --dma-buf");
    if(splitEstimation && std::string(splitEstimation)=="1" && !dma)
        throw std::runtime_error("PSK_DMA_SPLIT_ESTIMATION requires --dma-buf");
    if(rotationGrid && std::string(rotationGrid)!="0"){
        const auto* mesh=std::getenv("PSK_DMA_DIRECT_MESH");
        if(!dma || !mesh || std::string(mesh)!="1")
            throw std::runtime_error("PSK_DMA_ROTATION_GRID requires --dma-buf and PSK_DMA_DIRECT_MESH=1");
    }
    if (width<4 || width>7680 || width%4) throw std::runtime_error("Panorama width must be a multiple of 4 in 4..7680");
    if (std::filesystem::exists(output)) throw std::runtime_error("Output already exists");
    const auto started=Clock::now();
    if (!limit) {std::cerr<<"stage=counting_frames\n";limit=countPairs(input);}
    std::cerr<<"stage=initializing total="<<limit<<'\n';
    auto metadata=take(readDjiVideoMetadata(input));
    auto demux=take(OsvDemuxer::open(input));
    std::vector<OsvOpaqueStreamInfo> audioStreams;
    if(!noAudio) for(const auto& stream:demux->info().opaque_streams)
        if(stream.media_type==OsvMediaType::audio) audioStreams.push_back(stream);
    const auto& streams=demux->info().camera_streams;
    const auto fps=streams[0].r_frame_rate;
    if (!fps.valid() || fps.numerator>1000000 || fps.denominator>1000000 || !metadata.sensor_frame_rate ||
        std::abs(double(*metadata.sensor_frame_rate)-double(fps.numerator)/fps.denominator)>.01 ||
        limit>metadata.imu_frames.size()) throw std::runtime_error("Video/IMU frame range or sensor frame rate mismatch");
    std::array<std::unique_ptr<MppHevcDecoder>,2> decoders;
    for (unsigned i=0;i<2;++i) {
        const auto& s=streams[i];
        if (s.width!=streams[0].width || s.height!=streams[0].height ||
            s.r_frame_rate.numerator!=fps.numerator || s.r_frame_rate.denominator!=fps.denominator ||
            s.color.primaries!=VideoColorPrimaries::bt709 || s.color.transfer!=VideoTransferFunction::bt709 ||
            s.color.matrix!=VideoYCbCrMatrix::bt709 || s.pixel_format!=VideoToolboxPixelFormat::p010_video_range)
            throw std::runtime_error("Requires matching BT.709 limited Main10 eyes and frame rates");
        decoders[i]=take(MppHevcDecoder::create({s.parameter_sets,s.color,s.pixel_format,dma,dmaInput=="afbc"}));
    }
    GpuComputeSession gpu;
    check(gpu.initialize(GpuComputeBackend::opengl_es));
    if (gpu.deviceInfo().software_rasterizer) throw std::runtime_error("Hardware GLES renderer required");
    DjiOq101Main10Stitcher stitcher;
    DjiOq101Main10StitcherOptions options;
    options.input_width=streams[0].width;options.input_height=streams[0].height;
    options.output_width=width;options.output_height=width/2;options.resource_root=resources;
    options.compute_backend=DjiOq101Main10ComputeBackend::opengl_es;
    options.ordinary_seam_width=seamWidth;
    options.ordinary_inference_backend=DjiAiInferenceBackend::opengl_es;
    if(nativeFloat)options.ordinary_inference_backend=DjiAiInferenceBackend::opengl_es_native_float;
    if(mnnVulkan && mnnModel.empty())throw std::runtime_error("--mnn-vulkan requires --mnn-model");
    if(int(!mnnModel.empty())+int(!rknnModel.empty())+int(!rknnInt8Model.empty())+int(nativeFloat)>1)
        throw std::runtime_error("Select one of --mnn-model, --rknn-model, --rknn-int8-model or --nn-native-float");
    if(!rknnModel.empty()){
        options.ordinary_rknn_model=rknnModel;options.ordinary_inference_backend=DjiAiInferenceBackend::rknn_fp16;
    }
    if(!rknnInt8Model.empty()){
        options.ordinary_rknn_model=rknnInt8Model;options.ordinary_inference_backend=DjiAiInferenceBackend::rknn_int8;
        std::cerr<<"nn_precision=int8_experimental reference_equivalent=0\n";
    }
    if(!mnnModel.empty()){
        if(nativeFloat)throw std::runtime_error("Select either --mnn-model or --nn-native-float");
        options.ordinary_mnn_model=mnnModel;options.ordinary_inference_backend=mnnVulkan?DjiAiInferenceBackend::mnn_vulkan:DjiAiInferenceBackend::mnn_cpu;
    }
    check(stitcher.initialize(metadata,options));
    MppHevc8EncoderConfig ec;
    ec.width=width;ec.height=width/2;
    ec.frame_rate_numerator=fps.numerator;ec.frame_rate_denominator=fps.denominator;
    ec.keyframe_interval=std::max(1,fps.numerator/fps.denominator);
    auto encoder=take(MppHevc8Encoder::create(ec,rgbaEncode?DmaBufPixelFormat::rgba8:DmaBufPixelFormat::nv12));
    HevcMp4MuxerConfig mc;
    mc.output_path=output;mc.width=width;mc.height=width/2;
    mc.frame_rate={fps.numerator,fps.denominator};mc.time_base={1,fps.numerator*1000};
    mc.stream_format=HevcMp4StreamFormat::main_420_8bit;
    auto muxer=take(HevcMp4Muxer::create(mc,audioStreams));
    std::mutex muxMutex;
    auto writeVideo=[&](const EncodedVideoSample& sample) {
        std::lock_guard<std::mutex> lock(muxMutex);
        check(muxer->writeSample(sample));
    };
    const bool aiLookahead=dma&&!serial&&!noAiLookahead;
    const bool deepAiLookahead=aiLookahead && lookaheadDepth && std::string(lookaheadDepth)=="2";
    const auto* forceGlesFinish=std::getenv("PSK_AI_FINISH_GLES");
    const bool cpuFinish=dma&&(!forceGlesFinish || std::string(forceGlesFinish)!="1");
    auto enabled=[](const char* name){const auto* value=std::getenv(name);return !value || std::string(value)!="0";};
    const auto* compensationLookahead=std::getenv("PSK_COMPENSATION_LOOKAHEAD");
    const auto* parallelAlpha=std::getenv("PSK_GLES_PARALLEL_ALPHA");
    const auto* directMesh=std::getenv("PSK_DMA_DIRECT_MESH");
    std::cerr<<"stage=stitching decoder=mpp encoder=mpp output_bit_depth=8 video_only="<<audioStreams.empty()
             <<" audio_tracks="<<audioStreams.size()<<" audio_mode="<<(audioStreams.empty()?"none":"aac_copy")
             <<" ai=source eis=1 width="
             <<width<<" height="<<width/2<<" fps="<<double(fps.numerator)/fps.denominator
             <<" dma_buf="<<dma<<" dma_input="<<dmaInput<<" encoder_input="<<(rgbaEncode?"rgba":"nv12")<<" resident_overlap="<<(dma&&enabled("PSK_GLES_RESIDENT_OVERLAP"))
             <<" resident_images="<<(dma&&enabled("PSK_GLES_RESIDENT_IMAGES")&&enabled("PSK_GLES_RESIDENT_OVERLAP"))
             <<" projection="<<(dma && directMesh && std::string(directMesh)=="1"?"direct_mesh_experimental":"cylinder")
             <<" async_gpu="<<(dma&&asyncGpu)
             <<" rotation_grid_step="<<(rotationGrid?rotationGrid:"0")
             <<" split_estimation="<<(splitEstimation && std::string(splitEstimation)=="1")
             <<" fixed_masks="<<(dma && (!fixedMasks || std::string(fixedMasks)!="0"))
             <<" allocation_cache="<<(dma&&enabled("PSK_DMA_ALLOCATION_CACHE"))
             <<" fused_edge_statistics="<<enabled("PSK_FUSED_EDGE_STATISTICS")
             <<" parallel_alpha="<<(parallelAlpha && std::string(parallelAlpha)=="1")
             <<" geometry_prefetch="<<(dma&&enabled("PSK_GEOMETRY_PREFETCH"))<<" pipeline_depth="<<(dma&&!serial?3:1)
             <<" ai_lookahead="<<aiLookahead
             <<" ai_lookahead_depth="<<(aiLookahead?(deepAiLookahead?2:1):0)
             <<" compensation_lookahead="<<(aiLookahead && enabled("PSK_GLES_RESIDENT_IMAGES") &&
                 enabled("PSK_GLES_RESIDENT_OVERLAP") && compensationLookahead && std::string(compensationLookahead)=="1")
             <<" ai_finish="<<(cpuFinish?"cpu":"gles")
             <<" raw_final_cpu_copies="<<(dma?0:1)<<" nn_native_float="<<nativeFloat<<" mnn="<<!mnnModel.empty()<<" rknn="<<!rknnModel.empty()
             <<" seam_width="<<stitcher.configuration().seam_width<<" gpu="<<gpu.deviceInfo().device_name<<'\n';
    std::size_t processed=0;
    double decodeSeconds=0,convertSeconds=0,stitchSeconds=0,encodeSeconds=0;
    double inputConversion=0,outputConversion=0,gpuWaitSeconds=0,inputGpuWaitSeconds=0;
    std::size_t panoReadbacks=0,seamUploads=0,explicitReads=0;
    auto recordTransfers=[&](const DjiOq101Main10FrameDiagnostics& diagnostics) {
        panoReadbacks+=diagnostics.pano_bgra8_readback_count;
        seamUploads+=diagnostics.cylinder_seam_bgra8_upload_count;
        explicitReads+=diagnostics.explicit_bgra8_readback_count;
    };
    const auto processingStart=Clock::now();
    auto report=[&] {
        ++processed;
        if (processed==1 || processed==limit || processed%progress==0)
            std::cerr<<"frame="<<processed<<'/'<<limit<<" elapsed="<<seconds(started)
                     <<" fps="<<processed/seconds(processingStart)<<'\n';
    };
    auto decodeAll=[&](auto&& consume) {
        OsvDualCameraFrameScheduler scheduler;
        std::array<std::size_t,2> submitted{};
        std::vector<bool> audioReachedEnd(audioStreams.size(),false);
        std::size_t paired=0;
        auto push=[&](unsigned i,std::vector<DecodedVideoFrame>& frames) {
            for(auto& frame:frames)check(scheduler.pushDecodedFrame(streams[i].camera,std::move(frame)));
            while(auto pair=take(scheduler.popReady())) {
                const auto& t=pair->pts;
                if(paired>=limit || !t.valid() || static_cast<__int128>(t.value)*fps.numerator !=
                   static_cast<__int128>(paired)*fps.denominator*t.timescale)
                    throw std::runtime_error("Decoded timestamp does not match IMU frame index");
                if(!consume(*pair,paired++))return false;
            }
            if(scheduler.pendingDecodedFrameCount()>48)throw std::runtime_error("Decoded queue limit exceeded");
            return true;
        };
        // Drain selected audio even when its final packet follows the final eye
        // packet in the container. Keep complete AAC packets starting before the
        // video endpoint; a crossing packet may extend by less than one AAC frame.
        while(submitted[0]<limit || submitted[1]<limit ||
              std::find(audioReachedEnd.begin(),audioReachedEnd.end(),false)!=audioReachedEnd.end()) {
            auto packet=take(demux->readPacket());
            if(!packet) {
                if(submitted[0]<limit || submitted[1]<limit)
                    throw std::runtime_error("Input ended before requested frame count");
                break;
            }
            auto video=std::get_if<OsvCameraVideoPacket>(&*packet);
            if(!video) {
                const auto& audio=std::get<OsvOpaquePacket>(*packet);
                for(std::size_t i=0;i<audioStreams.size();++i) {
                    if(audio.stream_index!=audioStreams[i].stream_index || audioReachedEnd[i])continue;
                    const auto& t=audio.original_timing;
                    if(!t.pts || !t.dts || t.pts!=t.dts || !t.time_base.valid())
                        throw std::runtime_error("AAC packet requires matching PTS/DTS and a valid time base");
                    if(static_cast<__int128>(*t.pts)*t.time_base.numerator*fps.numerator >=
                       static_cast<__int128>(limit)*fps.denominator*t.time_base.denominator) {
                        audioReachedEnd[i]=true;
                    } else {
                        std::lock_guard<std::mutex> lock(muxMutex);
                        check(muxer->writeAudioPacket(audio));
                    }
                    break;
                }
                continue;
            }
            unsigned i=video->camera==OsvCamera::camera01_slave?0:1;
            if(submitted[i]==limit)continue;
            check(scheduler.registerSubmittedFrame(video->camera,video->sample.pts));++submitted[i];
            std::vector<DecodedVideoFrame> frames;
            auto tick=Clock::now();check(decoders[i]->decode(video->sample,frames));decodeSeconds+=seconds(tick);
            if(!push(i,frames))return;
        }
        for(unsigned i=0;i<2;++i)check(scheduler.endInput(streams[i].camera));
        for(unsigned i=0;i<2;++i) {
            std::vector<DecodedVideoFrame> frames;
            auto tick=Clock::now();check(decoders[i]->finish(frames));decodeSeconds+=seconds(tick);
            if(!push(i,frames))return;
        }
        check(scheduler.finish());
        if(paired!=limit || scheduler.emittedPairCount()!=limit)throw std::runtime_error("Decoded frame count mismatch");
    };
    if(dma) {
        // Outputs return after encoding. Converted inputs wait on their previous
        // GPU completion before an RGA rewrite; native MPP inputs instead keep
        // the decoder frame lease in the GPU completion until it signals.
        const std::size_t depth=serial?1:3;
        struct Input {std::array<DmaBufImage,2> images;std::shared_ptr<DmaBufCompletion> completion;};
        struct Output {DmaBufImage rgba,nv12;std::shared_ptr<DmaBufCompletion> completion;};
        struct Job {std::size_t slot,index;};
        std::vector<Input> inputs(depth);
        std::vector<Output> outputs(depth);
        if(!directInput)for(auto& slot:inputs)for(auto& image:slot.images)
            image=take(allocateDmaBufImage(streams[0].width,streams[0].height,
                dmaInput=="nv12"?DmaBufPixelFormat::nv12:DmaBufPixelFormat::rgba8));
        for(auto& slot:outputs) {
            slot.rgba=take(allocateDmaBufImage(width,width/2,DmaBufPixelFormat::rgba8));
            if(!rgbaEncode)slot.nv12=take(allocateDmaBufImage(width,width/2,DmaBufPixelFormat::nv12));
        }
        auto prepare=[&](OsvDecodedFramePair& pair,std::size_t slot,std::size_t index) {
            if(!pair.camera01_slave.dma_buf_frame || !pair.camera00_master.dma_buf_frame)
                throw std::runtime_error("MPP did not return DMA-BUF frames");
            if(!index)std::cerr<<"dma_input_stride="<<pair.camera01_slave.dma_buf_frame->stride_bytes<<'\n';
            auto tick=Clock::now();
            if(inputs[slot].completion){
                check(inputs[slot].completion->wait());inputs[slot].completion.reset();
                inputGpuWaitSeconds+=seconds(tick);tick=Clock::now();
            }
            if(directInput) {
                const auto expected=dmaInput=="afbc"?DmaBufPixelFormat::afbc_yuv420_10bit:DmaBufPixelFormat::nv15;
                if(pair.camera01_slave.dma_buf_frame->format!=expected ||
                   pair.camera00_master.dma_buf_frame->format!=expected)
                    throw std::runtime_error("Direct DMA input did not match requested MPP layout");
                // Keep the decoder leases until both GLES consumers complete.
                inputs[slot].images={*pair.camera01_slave.dma_buf_frame,*pair.camera00_master.dma_buf_frame};
            } else {
                check(convertRgaDmaBuf(*pair.camera01_slave.dma_buf_frame,inputs[slot].images[0]));
                check(convertRgaDmaBuf(*pair.camera00_master.dma_buf_frame,inputs[slot].images[1]));
            }
            inputConversion+=seconds(tick);
        };
        auto stitch=[&](std::size_t in,std::size_t out,std::size_t index,
                       std::shared_ptr<const DjiOq101Main10DmaBufInput> following={},
                       std::shared_ptr<const DjiOq101Main10DmaBufInput> followingSecond={}) {
            auto tick=Clock::now();
            if(asyncGpu){
                auto result=take(stitcher.submitDmaBufFrame(index,inputs[in].images[0],inputs[in].images[1],outputs[out].rgba,std::move(following),std::move(followingSecond)));
                outputs[out].completion=std::move(result.completion);
                if(!directInput)inputs[in].completion=outputs[out].completion;
                recordTransfers(result.diagnostics);
            } else if(aiLookahead)
                recordTransfers(take(stitcher.processDmaBufFrame(index,inputs[in].images[0],inputs[in].images[1],outputs[out].rgba,std::move(following),std::move(followingSecond))).diagnostics);
            else
                recordTransfers(take(stitcher.processDmaBufFrame(index,inputs[in].images[0],inputs[in].images[1],outputs[out].rgba)).diagnostics);
            if(directInput)inputs[in].images={};
            stitchSeconds+=seconds(tick);
        };
        auto encode=[&](std::size_t slot,std::size_t index) {
            if(index!=processed)throw std::runtime_error("Encoder frame ordering mismatch");
            auto tick=Clock::now();
            if(outputs[slot].completion){
                check(outputs[slot].completion->wait());outputs[slot].completion.reset();
                gpuWaitSeconds+=seconds(tick);tick=Clock::now();
            }
            if(!rgbaEncode)check(convertRgaDmaBuf(outputs[slot].rgba,outputs[slot].nv12));
            outputConversion+=seconds(tick);tick=Clock::now();
            writeVideo(take(encoder->encodeDmaBuf(rgbaEncode?outputs[slot].rgba:outputs[slot].nv12,
                {std::int64_t(index)*fps.denominator,fps.numerator},
                {fps.denominator,fps.numerator},index+1==limit)));
            encodeSeconds+=seconds(tick);report();
        };
        if(serial) {
            decodeAll([&](auto& pair,std::size_t index){prepare(pair,0,index);stitch(0,0,index);encode(0,index);return true;});
        } else {
            internal::BoundedChannel<std::size_t> freeInput(depth),freeOutput(depth);
            internal::BoundedChannel<Job> prepared(depth),rendered(depth);
            for(std::size_t i=0;i<depth;++i){freeInput.push(i);freeOutput.push(i);}
            std::mutex errorMutex;std::exception_ptr failure;
            auto fail=[&] {
                {std::lock_guard<std::mutex> lock(errorMutex);if(!failure)failure=std::current_exception();}
                freeInput.cancel();freeOutput.cancel();prepared.cancel();rendered.cancel();
            };
            std::thread decoderThread,encoderThread;
            try {
                decoderThread=std::thread([&] {try {
                    decodeAll([&](auto& pair,std::size_t index) {
                        auto slot=freeInput.pop();if(!slot)return false;
                        prepare(pair,*slot,index);return prepared.push({*slot,index});
                    });
                    prepared.close();
                }catch(...){fail();}});
                encoderThread=std::thread([&] {try {
                    while(auto job=rendered.pop()) {
                        encode(job->slot,job->index);
                        if(!freeOutput.push(job->slot))break;
                    }
                }catch(...){fail();}});
                // The SDK owns GPU/NN overlap; frame submission and temporal
                // state remain ordered on this thread. Retained Jobs keep all
                // announced input slots unavailable to the decoder until their
                // stitch calls return. Two-frame lookahead still uses three slots.
                std::size_t expected=0;
                auto current=prepared.pop();
                std::optional<Job> following,followingSecond;
                while(current) {
                    if(current->index!=expected++)throw std::runtime_error("Stitch frame ordering mismatch");
                    std::shared_ptr<const DjiOq101Main10DmaBufInput> lookahead,lookaheadSecond;
                    if(aiLookahead&&current->index+1<limit){
                        if(!following)following=prepared.pop();
                        if(!following)throw std::runtime_error("Decoded queue ended before the next AI frame");
                        if(following->index!=current->index+1)
                            throw std::runtime_error("AI lookahead frame ordering mismatch");
                        auto owned=std::make_shared<DjiOq101Main10DmaBufInput>();
                        owned->frame_index=following->index;
                        owned->slave=inputs[following->slot].images[0];
                        owned->master=inputs[following->slot].images[1];
                        lookahead=std::move(owned);
                    }
                    if(deepAiLookahead&&current->index+2<limit){
                        followingSecond=prepared.pop();
                        if(!followingSecond || followingSecond->index!=current->index+2)
                            throw std::runtime_error("Second AI lookahead frame ordering mismatch");
                        auto owned=std::make_shared<DjiOq101Main10DmaBufInput>();
                        owned->frame_index=followingSecond->index;
                        owned->slave=inputs[followingSecond->slot].images[0];
                        owned->master=inputs[followingSecond->slot].images[1];
                        lookaheadSecond=std::move(owned);
                    }
                    auto out=freeOutput.pop();if(!out)break;
                    // nullptr on the last frame flushes the SDK's lookahead;
                    // serial/diagnostic mode calls the original four-arg API.
                    stitch(current->slot,*out,current->index,std::move(lookahead),std::move(lookaheadSecond));
                    if(!freeInput.push(current->slot) || !rendered.push({*out,current->index}))break;
                    if(aiLookahead){current=following;following=followingSecond;followingSecond.reset();}
                    else current=prepared.pop();
                }
                rendered.close();
            }catch(...){fail();}
            if(decoderThread.joinable())decoderThread.join();
            if(encoderThread.joinable())encoderThread.join();
            if(failure)std::rethrow_exception(failure);
        }
        convertSeconds=inputConversion+outputConversion;
    } else {
        std::vector<std::uint8_t> converted;
        decodeAll([&](auto& pair,std::size_t index) {
            auto tick=Clock::now();
            auto slave=take(gpu.convertP010Bt709Limited(p010(pair.camera01_slave)));
            auto master=take(gpu.convertP010Bt709Limited(p010(pair.camera00_master)));
            convertSeconds+=seconds(tick);tick=Clock::now();
            auto result=take(stitcher.processFrame(index,slave.view(),master.view()));
            recordTransfers(result.diagnostics);
            stitchSeconds+=seconds(tick);tick=Clock::now();
            nv12(result.panorama.view(),converted);
            convertSeconds+=seconds(tick);tick=Clock::now();
            Nv12VideoFrameView frame;
            frame.width=width;frame.height=width/2;frame.y_plane=converted.data();
            frame.uv_plane=converted.data()+width*(width/2);frame.y_stride_bytes=width;frame.uv_stride_bytes=width;
            frame.pts={std::int64_t(index)*fps.denominator,fps.numerator};
            frame.duration={fps.denominator,fps.numerator};
            writeVideo(take(encoder->encode(frame,index+1==limit)));
            encodeSeconds+=seconds(tick);report();return true;
        });
    }
    if(processed!=limit)throw std::runtime_error("Output frame count mismatch");
    check(muxer->finish());
    std::cerr<<"audio_packets="<<muxer->audioSampleCount()<<'\n';
    double elapsed=seconds(started),duration=double(processed)*fps.denominator/fps.numerator;
    std::cerr<<std::fixed<<std::setprecision(3)<<"stage=done frames="<<processed<<" elapsed="<<elapsed
             <<" video_seconds="<<duration<<" realtime_factor="<<duration/elapsed
             <<" decode_seconds="<<decodeSeconds<<" conversion_seconds="<<convertSeconds
             <<" input_rga_seconds="<<inputConversion<<" output_rga_seconds="<<outputConversion
             <<" gpu_wait_seconds="<<(gpuWaitSeconds+inputGpuWaitSeconds)
             <<" stitch_seconds="<<stitchSeconds<<" encode_seconds="<<encodeSeconds
             <<" pano_readbacks="<<panoReadbacks<<" seam_uploads="<<seamUploads
             <<" explicit_image_readbacks="<<explicitReads<<'\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr<<"stage=failed error="<<error.what()<<'\n';
    return 1;
}
