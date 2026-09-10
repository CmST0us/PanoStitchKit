// Manual GLES + Rockchip DMA-heap regression. All input images and masks are
// generated here: no OSV, calibration package or captured fixture. The default
// checks generate flows too; optional callback checks use a caller-owned RKNN
// model already present on the machine, never bundled in this tool.
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/rga_video.hpp"
#include "../src/internal/ai_gpu_overlap.hpp"
#include "../src/internal/edge_mask_portable.hpp"
#include "../src/internal/compensation_histogram_portable.hpp"
#include "../src/internal/compensation_color_portable.hpp"
#include "../src/internal/edge_light_portable.hpp"
#include "../src/internal/gpu_image_processing.hpp"
#include "../src/internal/ai_estimator_stages.hpp"
#include "../src/internal/serial_worker.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <thread>
#include <future>
#include <vector>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/dma-buf.h>
#endif

using namespace panostitchkit;
namespace {
constexpr unsigned width=960,fullHeight=480,firstRow=191,rows=98;
void require(bool value,const std::string& message) {
    if(!value)throw std::runtime_error(message);
}
void check(Status status) {require(status.ok(),status.message);}
template<class T>T take(Result<T> result) {
    if(!result)throw std::runtime_error(result.status().message);
    return std::move(result).value();
}
void initialize(GpuComputeSession& session) {
    check(session.initialize(GpuComputeBackend::opengl_es));
    require(!session.deviceInfo().software_rasterizer,"Requires a hardware GLES renderer");
}
void noImplicitTransfers(const GpuComputeSession& session,const char* stage) {
    const auto count=session.transferCounters();
    require(!count.pano_bgra8_readback_count && !count.cylinder_seam_bgra8_upload_count,
        std::string(stage)+": full overlap crossed the CPU boundary: Pano="+
        std::to_string(count.pano_bgra8_readback_count)+", seam="+std::to_string(count.cylinder_seam_bgra8_upload_count));
}
void dmaSync(const DmaBufImage& image,bool start,bool write) {
#ifdef __linux__
    dma_buf_sync sync{};
    sync.flags=(start?DMA_BUF_SYNC_START:DMA_BUF_SYNC_END)|(write?DMA_BUF_SYNC_WRITE:DMA_BUF_SYNC_READ);
    int result;do {result=ioctl(image.fd,DMA_BUF_IOCTL_SYNC,&sync);}while(result<0 && errno==EINTR);
    require(result==0,std::string("DMA CPU synchronization: ")+std::strerror(errno));
#else
    (void)image;(void)start;(void)write;
    throw std::runtime_error("This manual regression requires Linux DMA-BUF");
#endif
}
struct MappedDma {
    DmaBufImage image;
    std::uint8_t* data=nullptr;
    MappedDma(unsigned w,unsigned h):image(take(allocateDmaBufImage(w,h,DmaBufPixelFormat::rgba8))) {
        auto* mapped=mmap(nullptr,image.size_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,image.fd,0);
        require(mapped!=MAP_FAILED,"Could not map generated DMA image");
        data=static_cast<std::uint8_t*>(mapped);
    }
    ~MappedDma(){if(data)munmap(data,image.size_bytes);}
    MappedDma(const MappedDma&)=delete;
    MappedDma& operator=(const MappedDma&)=delete;
    void pattern(unsigned eye,unsigned frame) {
        dmaSync(image,true,true);std::memset(data,0xa5,image.size_bytes);
        for(unsigned y=0;y<image.height;++y)for(unsigned x=0;x<image.width;++x) {
            auto* pixel=data+std::size_t(y)*image.stride_bytes+x*4;
            pixel[0]=20+150*(frame?image.width-1-x:x)/image.width;
            pixel[1]=25+170*(frame?image.height-1-y:y)/image.height;
            pixel[2]=eye?170-25*frame:55+25*frame;pixel[3]=255;
        }
        dmaSync(image,false,true);
    }
    Image read() const {
        auto out=take(Image::allocate(image.width,image.height,PixelFormat::rgba8));
        dmaSync(image,true,false);
        for(unsigned y=0;y<image.height;++y)
            std::memcpy(out.pixels.data()+y*out.row_stride,data+std::size_t(y)*image.stride_bytes,image.width*4);
        dmaSync(image,false,false);return out;
    }
};
struct AllocationCacheScope {
    bool had_value=false;std::string previous;
    AllocationCacheScope() {
        if(const char* value=std::getenv("PSK_DMA_ALLOCATION_CACHE")){had_value=true;previous=value;}
        require(setenv("PSK_DMA_ALLOCATION_CACHE","1",1)==0,"Could not enable allocation-cache test");
    }
    ~AllocationCacheScope() {
        if(had_value)setenv("PSK_DMA_ALLOCATION_CACHE",previous.c_str(),1);
        else unsetenv("PSK_DMA_ALLOCATION_CACHE");
    }
};
struct ParallelAlphaScope {
    bool had_value=false;std::string previous;
    explicit ParallelAlphaScope(bool enabled) {
        if(const char* value=std::getenv("PSK_GLES_PARALLEL_ALPHA")){had_value=true;previous=value;}
        require(setenv("PSK_GLES_PARALLEL_ALPHA",enabled?"1":"0",1)==0,"Could not configure alpha-scan test");
    }
    ~ParallelAlphaScope() {
        if(had_value)setenv("PSK_GLES_PARALLEL_ALPHA",previous.c_str(),1);
        else unsetenv("PSK_GLES_PARALLEL_ALPHA");
    }
};
struct StatisticsPackingScope {
    bool existed=false;std::string saved;
    explicit StatisticsPackingScope(bool enabled) {
        if(const auto* value=std::getenv("PSK_GLES_PACK_STATISTICS")){existed=true;saved=value;}
        require(setenv("PSK_GLES_PACK_STATISTICS",enabled?"1":"0",1)==0,"Could not configure statistics packing");
    }
    ~StatisticsPackingScope(){if(existed)setenv("PSK_GLES_PACK_STATISTICS",saved.c_str(),1);else unsetenv("PSK_GLES_PACK_STATISTICS");}
};
struct TrackedDma {
    DmaBufImage image;
    std::weak_ptr<void> frame_lease;
    void release(){image.lease.reset();}
};
TrackedDma trackedDma(const DmaBufImage& image) {
    auto copy=image;
    // Like separate decoded frames borrowing the same MPP allocation, these
    // have independent frame owners while retaining the original allocator.
    copy.lease=std::shared_ptr<void>(image.lease.get(),[keep=image.lease](void*){});
    return {copy,copy.lease};
}
DmaBufImage duplicateDma(const DmaBufImage& image) {
    auto duplicate=image;duplicate.fd=fcntl(image.fd,F_DUPFD_CLOEXEC,0);
    require(duplicate.fd>=0,"Could not duplicate synthetic DMA fd");
    duplicate.lease=std::shared_ptr<void>(new int(duplicate.fd),[](void* value){
        auto* fd=static_cast<int*>(value);close(*fd);delete fd;
    });
    return duplicate;
}
DjiEisDualCameraCpuMesh mesh() {
    DjiEisDualCameraCpuMesh result;result.width=2;result.height=2;
    result.master={{0,0},{1,0},{0,1},{1,1}};result.slave=result.master;
    return result;
}
DjiPanoRectMaskPair masks() {
    DjiPanoRectMaskPair result;
    for(auto* mask:{&result.camera_0_master,&result.camera_1_slave}) {
        mask->width=width;mask->height=fullHeight;mask->srgb_sampling=true;
        mask->encoded_red.resize(width*fullHeight);
    }
    // After sRGB sampling, 187/188 straddle byte alpha 127/128, while
    // 253/254 straddle the 0.99 validity threshold. Vary borders by odd
    // column periods and use an odd crop origin to exercise both row axes.
    constexpr std::uint8_t transition[]={255,254,253,188,187,0};
    for(unsigned y=0;y<fullHeight;++y)for(unsigned x=0;x<width;++x) {
        const int local=int(y)-int(firstRow);
        const int top=73+int(x%7),bottom=x%13==0?43:17+int(x%11);
        result.camera_1_slave.encoded_red[y*width+x]=transition[std::clamp(local-top,0,5)];
        result.camera_0_master.encoded_red[y*width+x]=transition[std::clamp(bottom-local,0,5)];
    }
    return result;
}
unsigned compare(const Image& expected,const Image& actual,unsigned tolerance,const std::string& name) {
    require(expected.width==actual.width && expected.height==actual.height && expected.format==actual.format,
        name+": geometry or channel format differs");
    unsigned maximum=0;
    for(std::size_t y=0;y<expected.height;++y)for(std::size_t x=0;x<expected.width*4;++x)
        maximum=std::max(maximum,unsigned(std::abs(int(expected.pixels[y*expected.row_stride+x])-
            int(actual.pixels[y*actual.row_stride+x]))));
    require(maximum<=tolerance,name+": maximum byte difference "+std::to_string(maximum)+
        " exceeds "+std::to_string(tolerance));
    return maximum;
}
DjiPanoRectBgra8Pair readPair(GpuComputeSession& session,const DjiPanoRectGpuBgra8Pair& pair) {
    require(pair.upper.valid() && pair.lower.valid() && pair.upper.width()==width && pair.lower.width()==width &&
        pair.upper.height()==rows && pair.lower.height()==rows,"Invalid resident Pano pair geometry");
    return {take(session.readBgra8Frame(pair.upper)),take(session.readBgra8Frame(pair.lower))};
}
void comparePair(const DjiPanoRectBgra8Pair& expected,const DjiPanoRectBgra8Pair& actual,const char* name) {
    compare(expected.upper,actual.upper,0,std::string(name)+" upper");
    compare(expected.lower,actual.lower,0,std::string(name)+" lower");
}
FlowField flow(bool moving) {
    FlowField result;result.width=480;result.height=48;result.row_stride=480*2+6;
    result.values.resize(result.row_stride*result.height,17.f);
    for(unsigned y=0;y<48;++y)for(unsigned x=0;x<480;++x) {
        result.values[y*result.row_stride+x*2]=moving?std::sin(float(x)*.03f)*2.f:0.f;
        result.values[y*result.row_stride+x*2+1]=moving?std::cos(float(y)*.17f)*1.5f:0.f;
    }
    return result;
}
std::vector<std::int32_t> seam() {
    std::vector<std::int32_t> result(width);
    for(unsigned x=0;x<width;++x)result[x]=int(rows/2)+int(x%19)-9;
    return result;
}
void compareBounds(const DjiWarpedMaskBoundaries& a,const DjiWarpedMaskBoundaries& b,unsigned columns=width) {
    require(a.imageL_last_valid_row.size()==columns && a.imageR_first_valid_row.size()==columns &&
        b.imageL_last_valid_row.size()==columns && b.imageR_first_valid_row.size()==columns,"Wrong alpha-boundary width");
    for(unsigned x=0;x<columns;++x)
        require(a.imageL_last_valid_row[x]==b.imageL_last_valid_row[x] && a.imageR_first_valid_row[x]==b.imageR_first_valid_row[x],
            "Alpha boundary differs at x="+std::to_string(x)+": expected L/R="+
            std::to_string(a.imageL_last_valid_row[x])+"/"+std::to_string(a.imageR_first_valid_row[x])+
            ", actual="+std::to_string(b.imageL_last_valid_row[x])+"/"+std::to_string(b.imageR_first_valid_row[x]));
}
void expectRejected(const Status& status,const GpuComputeSession& session,const char* name) {
    require(!status && status.code==ErrorCode::invalid_argument,std::string(name)+": expected invalid_argument");
    require(session.state()==GpuComputeSessionState::ready,std::string(name)+": poisoned a usable session");
}

void noSplitTransfers(const GpuComputeSession& session,const char* name) {
    noImplicitTransfers(session,name);
    require(!session.transferCounters().explicit_bgra8_readback_count,
        std::string(name)+": split overlap hid an explicit readback");
}
std::array<Image,2> readWarped(GpuComputeSession& session,const GpuAiOverlapPreparation& preparation) {
    std::array<Image,2> out;
    for(unsigned eye=0;eye<2;++eye) {
        const auto& image=preparation.warped[eye];
        require(image.valid() && image.width()==width && image.height()==rows,"Invalid leased warp geometry");
        out[eye]=take(session.readBgra8Frame(image));
    }
    return out;
}
void compareImages(const std::array<Image,2>& expected,const std::array<Image,2>& actual,const char* name) {
    for(unsigned eye=0;eye<2;++eye)compare(expected[eye],actual[eye],0,std::string(name)+" eye "+std::to_string(eye));
}
void compareCompensation(const DjiAiCompensationRenderFrame& a,const DjiAiCompensationRenderFrame& b) {
    require(a.parameters.vertical_alpha==b.parameters.vertical_alpha &&
        a.parameters.horizontal_factors==b.parameters.horizontal_factors &&
        a.parameters.edge_gains==b.parameters.edge_gains,"Split compensation render parameters differ");
    const auto payload=[](const DjiPisFlowAiSepCpstPayload& p) {
        return std::tie(p.valid,p.factor_width,p.ext_alpha_h,p.edge_ext_alpha_h,p.y00,p.cr00,p.cb00,p.y01,p.cr01,p.cb01,
            p.alpha00,p.alpha01,p.mean_gray00,p.mean_gray01,p.edge_y_00,p.edge_cr_00,p.edge_cb_00,
            p.edge_y_01,p.edge_cr_01,p.edge_cb_01,p.edge_alpha_00,p.edge_alpha_01);
    };
    require(payload(a.cylinder_cpst)==payload(b.cylinder_cpst),"Split compensation Cylinder payload differs");
}

std::uint8_t scanAlpha(unsigned pattern,unsigned eye,unsigned x,unsigned y,unsigned h) {
    if(pattern<2)return pattern?0:255; // Entirely valid/invalid, including h=1.
    switch(x%16) {
        case 0:return 255;
        case 1:return 0;
        case 2:return eye?255:128;
        case 3:return eye?255:127;
        case 4:return eye?128:255;
        case 5:return eye?127:255;
        case 6:return eye?253:252;
        case 7:return eye?252:253;
        case 8:return y==(eye?h-1:0)?127:255;
        case 9:return y==(eye?0:h-1)?127:255;
        // Multiple holes distinguish the FIRST upper invalid row and LAST
        // lower invalid row from counting coverage or finding any valid row.
        case 10:return (eye?(y==h/8 || y==h/4):(y==3*h/4 || y==7*h/8))?127:255;
        case 11:return (eye?(y==h/8 || y==h/4):(y==3*h/4 || y==7*h/8))?252:253;
        case 12:case 13:case 14:return !eye && y>44+x%16-12?127:255;
        default:return eye?(y<3?127:255):(y>48?127:255);
    }
}
DjiPanoRectMaskPair alphaScanMasks(unsigned w,unsigned h,unsigned pattern) {
    DjiPanoRectMaskPair result;
    for(unsigned eye=0;eye<2;++eye) {
        auto& mask=eye?result.camera_0_master:result.camera_1_slave;
        mask.width=w*2;mask.height=h+2;mask.srgb_sampling=true;
        mask.encoded_red.resize(mask.width*mask.height);
        for(unsigned y=0;y<h+2;++y)for(unsigned x=0;x<w;++x) {
            const auto alpha=scanAlpha(pattern,eye,x,std::clamp(int(y)-1,0,int(h)-1),h);
            // Each projected pixel samples two horizontal mask texels equally.
            // sRGB 253/254 average to alpha byte 252; a pair of 254s gives 253.
            // This puts consecutive bytes on both sides of the .99 predicate.
            std::uint8_t lo=alpha,hi=alpha;
            if(alpha==127)lo=hi=187;
            else if(alpha==128)lo=hi=188;
            else if(alpha==252){lo=253;hi=254;}
            else if(alpha==253)lo=hi=254;
            mask.encoded_red[y*mask.width+x*2]=lo;
            mask.encoded_red[y*mask.width+x*2+1]=hi;
        }
    }
    return result;
}
void packedStatistics() {
    GpuComputeSession reference,packed;
    {StatisticsPackingScope scope(false);initialize(reference);}
    {StatisticsPackingScope scope(true);initialize(packed);}
    struct Size {unsigned columns,width,height;};
    const std::array<Size,10> sizes={{{1,1,1},{7,13,7},{960,1920,74},{960,960,148},
        {960,1920,192},{960,1921,192},{960,1920,193},{1921,1920,74},{129,33,7},{960,1920,74}}};
    std::array<Image,2> retained,snapshot;unsigned count=0;
    for(auto size:sizes){
        MappedDma master((size.columns+1)&~1u,100),slave((size.columns+1)&~1u,100);
        master.pattern(0,count%2);slave.pattern(1,count%2);
        const auto mask=alphaScanMasks(size.columns,98,count%3);
        const auto first=take(reference.renderPanoRectDmaBufGpuRows(mesh(),mask,size.columns,100,1,98,master.image,slave.image));
        const auto second=take(packed.renderPanoRectDmaBufGpuRows(mesh(),mask,size.columns,100,1,98,master.image,slave.image));
        FlowField displacement;displacement.width=2;displacement.height=2;displacement.row_stride=6;
        displacement.values.assign(12,0.f);
        for(unsigned y=0;y<2;++y)for(unsigned x=0;x<2;++x)
            displacement.values[y*6+x*2+1]=count%2?-3.f:0.f;
        const auto expected=take(reference.prepareAiOverlap(first,displacement,1.f,1.f,size.width,size.height,36));
        const auto actual=take(packed.prepareAiOverlap(second,displacement,1.f,1.f,size.width,size.height,36));
        const auto name="packed statistics case="+std::to_string(count)+" columns="+std::to_string(size.columns)+
            " size="+std::to_string(size.width)+"x"+std::to_string(size.height);
        compareImages(expected.statistics,actual.statistics,name.c_str());
        compareBounds(expected.boundaries,actual.boundaries,size.columns);
        if(count)compareImages(retained,snapshot,"retained statistics after buffer reuse");
        retained=actual.statistics;snapshot=retained;
        for(unsigned eye=0;eye<2;++eye)
            compare(take(reference.readBgra8Frame(expected.warped[eye])),
                take(packed.readBgra8Frame(actual.warped[eye])),0,"packed statistics source warp preserved");
        expectRejected(packed.prepareAiOverlap(second,displacement,1.f,1.f,0,size.height,36).status(),packed,"invalid packed statistics width");
        const auto replay=take(packed.prepareAiOverlap(second,displacement,1.f,1.f,size.width,size.height,36));
        compareImages(expected.statistics,replay.statistics,"packed statistics after rejected input");
        compareBounds(expected.boundaries,replay.boundaries,size.columns);
        ++count;
    }
    packed.reset();compareImages(retained,snapshot,"retained statistics after session destruction");
    std::cout<<"passed=packed_statistics_boundaries_shape_reuse_fallback_ownership checks="<<count<<'\n';
}

template<class Array>void exactEdgeArrays(const Array& expected,const Array& actual,const char* label) {
    for(unsigned i=0;i<expected.size();++i)
        require(expected[i].size()==actual[i].size() &&
            std::memcmp(expected[i].data(),actual[i].data(),expected[i].size()*sizeof(expected[i][0]))==0,
            std::string("Resident edge statistics differ: ")+label+" plane="+std::to_string(i));
}
void exactEdge(const DjiEdgeCompensationFrameInput& expected,const DjiEdgeCompensationFrameInput& actual) {
    exactEdgeArrays(expected.columns,actual.columns,"columns");exactEdgeArrays(expected.curves,actual.curves,"curves");
    exactEdgeArrays(expected.histogram,actual.histogram,"histogram");exactEdgeArrays(expected.light_infos,actual.light_infos,"light infos");
}
DjiEdgeCompensationFrameInput referenceEdge(const std::array<Image,2>& images,float threshold) {
    auto mask=take(internal::collectEdgeMaskPortable(images[0].view(),images[1].view(),threshold));
    DjiEdgeCompensationFrameInput result;result.columns=std::move(mask.columns);
    for(unsigned eye=0;eye<2;++eye){
        auto light=take(internal::collectEdgeLightPortable(images[eye].view(),mask.mask.view(),result.columns[0],result.columns[1],eye));
        result.curves[eye*2]=std::move(light.curves[0]);result.curves[eye*2+1]=std::move(light.curves[1]);
        result.histogram[eye]=std::move(light.histogram);result.light_infos[eye]=std::move(light.infos);
    }
    return result;
}
void residentEdgeStatistics() {
    require(setenv("PSK_GLES_EDGE_STATISTICS","1",1)==0,"Could not enable resident edge statistics");
    GpuComputeSession session;initialize(session);
    MappedDma master(width,fullHeight),slave(width,fullHeight);
    FlowField flow;flow.width=2;flow.height=2;flow.row_stride=4;flow.values.assign(8,0.f);
    DjiAiCompensationAnalyzer cpu,gpu;check(cpu.initialize(width,rows));gpu=cpu;
    std::optional<DjiPreparedEdgeStatistics> retained;DjiEdgeCompensationFrameInput snapshot;
    const std::array<std::array<unsigned,2>,8> sizes={{{32,1},{65,7},{1919,64},{1920,146},{128,384},{31,7},{1921,7},{65,385}}};
    unsigned count=0;
    for(const auto& size:sizes)for(float threshold:{0.f,.08f,1.f}){
        master.pattern(0,count%2);slave.pattern(1,count%2);
        auto pair=take(session.renderPanoRectDmaBufGpuRows(mesh(),alphaScanMasks(width,rows,count%3),width,fullHeight,firstRow,rows,master.image,slave.image));
        auto prepared=take(session.prepareAiOverlap(pair,flow,1,1,size[0],size[1],36,threshold));
        const bool supported=size[0]>=32 && size[0]<=1920 && size[1]<=384;
        require(bool(prepared.edge_statistics)==supported,"Resident edge bounded-shape selection differs");
        if(supported){
            exactEdge(referenceEdge(prepared.statistics,threshold),prepared.edge_statistics->input);
            if(retained)exactEdge(snapshot,retained->input);
            retained=std::move(prepared.edge_statistics);snapshot=retained->input;
        }
        expectRejected(session.prepareAiOverlap(pair,flow,1,1,size[0],size[1],36,
            std::numeric_limits<float>::quiet_NaN()).status(),session,"nonfinite edge threshold");
        ++count;
    }
    for(unsigned frame=0;frame<8;++frame){
        master.pattern(0,frame%2);slave.pattern(1,frame%2);
        auto pair=take(session.renderPanoRectDmaBufGpuRows(mesh(),alphaScanMasks(width,rows,frame%3),width,fullHeight,firstRow,rows,master.image,slave.image));
        auto prepared=take(session.prepareAiOverlap(pair,flow,1,1,cpu.statisticsWidth(),cpu.statisticsHeight(),cpu.roiHeight(),cpu.edgeDifferenceThreshold()));
        require(bool(prepared.edge_statistics),"Missing native edge statistics");
        exactEdge(referenceEdge(prepared.statistics,cpu.edgeDifferenceThreshold()),prepared.edge_statistics->input);
        auto& edge=*prepared.edge_statistics;
        const auto analyze=[&](DjiAiCompensationAnalyzer& analyzer,const DjiPreparedEdgeStatistics* input){
            return analyzer.processStatisticsForRender(prepared.statistics[0].view(),prepared.statistics[1].view(),frame%2,input);
        };
        for(unsigned invalid=0;invalid<7;++invalid){
            auto broken=edge;
            if(invalid==0)++broken.width;else if(invalid==1)++broken.height;
            else if(invalid==2)broken.difference_threshold=.5f;
            else if(invalid==3)broken.input.columns[0].pop_back();
            else if(invalid==4)broken.input.curves[1].pop_back();
            else if(invalid==5)broken.input.histogram[0].pop_back();
            else broken.input.light_infos[1].pop_back();
            require(!analyze(gpu,&broken) && gpu.frameCount()==frame,"Invalid precomputed input advanced history");
        }
        compareCompensation(take(analyze(cpu,nullptr)),take(analyze(gpu,&edge)));
        require(cpu.frameCount()==frame+1 && gpu.frameCount()==frame+1,"Edge history frame count differs");
        auto omitted=take(session.prepareAiOverlap(pair,flow,1,1,cpu.statisticsWidth(),cpu.statisticsHeight(),cpu.roiHeight()));
        require(!omitted.edge_statistics,"Absent threshold triggered GPU edge work");
        noImplicitTransfers(session,"resident edge statistics");
    }
    session.reset();exactEdge(snapshot,retained->input);
    std::cout<<"passed=resident_edge_statistics_exact_shape_threshold_reuse_ownership cases="<<count<<" temporal_frames=8 invalid_cases=56\n";
}

template<class V>void exactOrdinaryVector(const V& a,const V& b,const char* label) {
    require(a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0]))==0,
        std::string("Resident ordinary statistics differ: ")+label);
}
void exactOrdinary(const DjiPreparedOrdinaryStatistics& a,const DjiPreparedOrdinaryStatistics& b){
    require(a.width==b.width && a.height==b.height && a.thresholds==b.thresholds,"Ordinary statistics metadata differs");
    exactEdgeArrays(a.columns,b.columns,"ordinary columns");exactEdgeArrays(a.histogram,b.histogram,"ordinary histogram");
    exactOrdinaryVector(a.gray,b.gray,"gray");
    for(unsigned mode=0;mode<2;++mode){const auto& c=a.colors[mode];const auto& d=b.colors[mode];
        exactOrdinaryVector(c.counts,d.counts,"counts");exactOrdinaryVector(c.y,d.y,"Y");
        exactOrdinaryVector(c.cr,d.cr,"Cr");exactOrdinaryVector(c.cb,d.cb,"Cb");}
}
DjiPreparedOrdinaryStatistics referenceOrdinary(const std::array<Image,2>& images,std::array<float,2> thresholds) {
    const auto a=images[0].view(),b=images[1].view();
    auto histogram=take(internal::collectCompensationHistogramPortable(a,b,thresholds[0],thresholds[1]));
    DjiPreparedOrdinaryStatistics out;out.width=a.width;out.height=a.height;out.thresholds=thresholds;
    out.columns={histogram.valid_left,histogram.valid_right,histogram.matches};out.gray=histogram.gray;
    out.histogram=take(reduceDjiCompensationHistogram(histogram)).histogram;
    DjiCompensationBlocks blocks;blocks.column_blocks.resize(a.width);
    for(unsigned x=0;x<a.width;++x)blocks.column_blocks[x]=x%64;
    for(unsigned mode=0;mode<2;++mode){DjiCompensationGrayStatistics gray;
        for(unsigned block=0;block<64;++block){const float values[]={mode?.9f:0.f,1.f,.5f,.5f};
            for(unsigned plane=0;plane<4;++plane)std::memcpy(&gray.metadata[128+plane*64+block],&values[plane],4);}
        out.colors[mode]=take(internal::collectCompensationColorPortable(a,b,histogram,gray,blocks));
    }
    return out;
}
void residentOrdinaryStatistics(){
    require(setenv("PSK_GLES_EDGE_STATISTICS","1",1)==0 && setenv("PSK_GLES_ORDINARY_STATISTICS","1",1)==0,"Cannot enable GPU statistics");
    GpuComputeSession session;initialize(session);MappedDma master(width,fullHeight),slave(width,fullHeight);
    FlowField flow;flow.width=2;flow.height=2;flow.row_stride=4;flow.values.assign(8,0.f);
    std::optional<DjiPreparedOrdinaryStatistics> retained,snapshot;
    unsigned count=0;
    for(const auto size:std::array<std::array<unsigned,2>,8>{{{1,1},{33,7},{1919,64},{1920,146},{65,384},{31,7},{1921,7},{65,385}}})
        for(const auto thresholds:std::array<std::array<float,2>,3>{{{0,0},{.18f,.22f},{1,0}}}){
            master.pattern(0,count%2);slave.pattern(1,count%2);
            auto pair=take(session.renderPanoRectDmaBufGpuRows(mesh(),alphaScanMasks(width,rows,count%3),width,fullHeight,firstRow,rows,master.image,slave.image));
            GpuAiStatisticsRequest request{size[0],size[1],36,.08f,thresholds,true};
            auto prepared=take(session.prepareAiOverlap(pair,flow,1,1,request));
            const bool supported=size[0]<=1920 && size[1]<=384;
            require(bool(prepared.ordinary_statistics)==supported,"Ordinary shape fallback differs");
            if(supported){exactOrdinary(referenceOrdinary(prepared.statistics,thresholds),*prepared.ordinary_statistics);
                if(retained)exactOrdinary(*retained,*snapshot);
                retained=std::move(prepared.ordinary_statistics);snapshot=retained;}
            request.ordinary_thresholds=std::array<float,2>{std::numeric_limits<float>::quiet_NaN(),.22f};
            expectRejected(session.prepareAiOverlap(pair,flow,1,1,request).status(),session,"nonfinite ordinary threshold");++count;
        }
    DjiAiCompensationAnalyzer cpu,with_images,without_images;check(cpu.initialize(width,rows));with_images=cpu;without_images=cpu;
    unsigned invalid_count=0;
    for(unsigned frame=0;frame<8;++frame){
        master.pattern(0,frame%2);slave.pattern(1,frame%2);
        auto pair=take(session.renderPanoRectDmaBufGpuRows(mesh(),alphaScanMasks(width,rows,frame%3),width,fullHeight,firstRow,rows,master.image,slave.image));
        auto request=GpuAiStatisticsRequest::forAnalyzer(cpu);request.retain_images=true;
        auto prepared=take(session.prepareAiOverlap(pair,flow,1,1,request));
        require(prepared.edge_statistics && prepared.ordinary_statistics,"Missing paired statistics");
        exactOrdinary(referenceOrdinary(prepared.statistics,*request.ordinary_thresholds),*prepared.ordinary_statistics);
        request.retain_images=false;auto compact=take(session.prepareAiOverlap(pair,flow,1,1,request));
        require(compact.edge_statistics && compact.ordinary_statistics && compact.statistics[0].pixels.empty() && compact.statistics[1].pixels.empty(),"Statistics images were not omitted");
        exactOrdinary(*prepared.ordinary_statistics,*compact.ordinary_statistics);exactEdge(prepared.edge_statistics->input,compact.edge_statistics->input);
        for(unsigned invalid=0;invalid<16;++invalid){
            auto broken=*compact.ordinary_statistics;
            if(invalid==0)++broken.width;else if(invalid==1)++broken.height;else if(invalid==2)broken.thresholds[0]=.5f;
            else if(invalid==3)broken.columns[0].pop_back();else if(invalid==4)broken.columns[1][0]=-1;
            else if(invalid==5)broken.columns[2][0]=broken.height+1;else if(invalid==6)broken.gray.pop_back();
            else if(invalid==7)broken.gray[0]=std::numeric_limits<float>::quiet_NaN();else if(invalid==8)broken.gray[1]=broken.height+1;
            else if(invalid==9)broken.histogram[0].pop_back();else if(invalid==10)broken.histogram[1][0]=-1;
            else if(invalid==11)broken.histogram[1][0]=std::numeric_limits<int>::max();else if(invalid==12)broken.colors[0].counts[0]=-1;
            else if(invalid==13)broken.colors[1].y[0]=std::numeric_limits<float>::infinity();
            else if(invalid==14)broken.colors[1].cb.pop_back();else broken.colors[1].counts[0]=broken.height+1;
            require(!without_images.processStatisticsForRender({}, {},frame%2,&*compact.edge_statistics,&broken) && without_images.frameCount()==frame,"Invalid ordinary input advanced history");++invalid_count;
        }
        require(!without_images.processStatisticsForRender({}, {},false,&*compact.edge_statistics) && without_images.frameCount()==frame,"Missing CPU images accepted for partial statistics");
        const auto expected=take(cpu.processStatisticsForRender(prepared.statistics[0].view(),prepared.statistics[1].view(),frame%2));
        compareCompensation(expected,take(with_images.processStatisticsForRender(prepared.statistics[0].view(),prepared.statistics[1].view(),frame%2,&*prepared.edge_statistics,&*prepared.ordinary_statistics)));
        compareCompensation(expected,take(without_images.processStatisticsForRender({}, {},frame%2,&*compact.edge_statistics,&*compact.ordinary_statistics)));
        require(with_images.frameCount()==frame+1 && without_images.frameCount()==frame+1,"Ordinary history count differs");
        noImplicitTransfers(session,"ordinary statistics");
    }
    session.reset();exactOrdinary(*retained,*snapshot);
    // Both flags are captured per session; all four combinations retain CPU
    // images exactly when at least one compensator still needs them.
    for(unsigned mode=0;mode<4;++mode){
        setenv("PSK_GLES_EDGE_STATISTICS",mode&1?"1":"0",1);setenv("PSK_GLES_ORDINARY_STATISTICS",mode&2?"1":"0",1);
        GpuComputeSession variant;initialize(variant);auto pair=take(variant.renderPanoRectDmaBufGpuRows(mesh(),masks(),width,fullHeight,firstRow,rows,master.image,slave.image));
        auto prepared=take(variant.prepareAiOverlap(pair,flow,1,1,GpuAiStatisticsRequest::forAnalyzer(cpu)));
        require(bool(prepared.edge_statistics)==bool(mode&1) && bool(prepared.ordinary_statistics)==bool(mode&2),"Independent statistics flags differ");
        require(prepared.statistics[0].pixels.empty()==(mode==3) && prepared.statistics[1].pixels.empty()==(mode==3),"Partial statistics omitted needed images");
        DjiAiCompensationAnalyzer analyzer;check(analyzer.initialize(width,rows));
        take(analyzer.processStatisticsForRender(prepared.statistics[0].view(),prepared.statistics[1].view(),false,
            prepared.edge_statistics?&*prepared.edge_statistics:nullptr,prepared.ordinary_statistics?&*prepared.ordinary_statistics:nullptr));
    }
    std::cout<<"passed=resident_ordinary_statistics_exact_omission_fallback_ownership cases="<<count<<" temporal_frames=8 invalid_cases="<<invalid_count<<" flag_modes=4\n";
}

void parallelAlphaScans() {
    // The option is captured by the backend, so use separate sessions and
    // restore the caller's environment before running either one.
    GpuComputeSession serial,parallel;
    {ParallelAlphaScope scope(false);initialize(serial);}
    {ParallelAlphaScope scope(true);initialize(parallel);}
    const std::array<std::array<unsigned,2>,7> geometries={{{1,1},{7,45},{8,46},{9,47},{65,97},{129,129},{33,257}}};
    std::array<bool,256> observed{};unsigned checks=0;bool limitedWarp=false;
    const auto read=[&](GpuComputeSession& session,const auto& handles) {
        return std::array<Image,2>{take(session.readBgra8Frame(handles[0])),take(session.readBgra8Frame(handles[1]))};
    };
    for(const auto& size:geometries) {
        const auto w=size[0],h=size[1];
        MappedDma master((w+1)&~1u,(h+3)&~1u),slave((w+1)&~1u,(h+3)&~1u);
        master.pattern(0,0);slave.pattern(1,1);
        for(unsigned pattern=0;pattern<3;++pattern) {
            const auto mask=alphaScanMasks(w,h,pattern);
            const auto a=take(serial.renderPanoRectDmaBufGpuRows(mesh(),mask,w,h+2,1,h,master.image,slave.image));
            const auto b=take(parallel.renderPanoRectDmaBufGpuRows(mesh(),mask,w,h+2,1,h,master.image,slave.image));
            const auto pano=read(serial,std::array<GpuBgra8Frame,2>{a.upper,a.lower});
            compareImages(pano,read(parallel,std::array<GpuBgra8Frame,2>{b.upper,b.lower}),"alpha-scan Pano inputs");
            for(const auto& image:pano)for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)
                observed[image.pixels[y*image.row_stride+x*4+3]]=true;
            const auto thresholds=take(calculateDjiAiWarpThresholds(pano[0].view(),pano[1].view()));
            if(pattern==1 || h<46)require(std::all_of(thresholds.begin(),thresholds.end(),[](float t){return t==0;}),
                "Empty/short alpha scan did not produce zero warp limits");
            for(unsigned moving=0;moving<2;++moving) {
                FlowField input;input.width=2;input.height=2;input.row_stride=6;input.values.assign(12,0.f);
                for(unsigned y=0;y<2;++y)for(unsigned x=0;x<2;++x)
                    input.values[y*input.row_stride+x*2+1]=moving?-float(h):0.f;
                serial.resetTransferCounters();parallel.resetTransferCounters();
                const auto left=take(serial.prepareAiOverlap(a,input,1.f,1.f,std::min(w,17u),std::min(h,7u),h));
                const auto right=take(parallel.prepareAiOverlap(b,input,1.f,1.f,std::min(w,17u),std::min(h,7u),h));
                noSplitTransfers(serial,"serial alpha scan");noSplitTransfers(parallel,"parallel alpha scan");
                const auto oldPixels=read(serial,left.warped),newPixels=read(parallel,right.warped);
                const std::string name="alpha scan "+std::to_string(w)+"x"+std::to_string(h)+
                    " pattern="+std::to_string(pattern)+" moving="+std::to_string(moving);
                for(unsigned eye=0;eye<2;++eye)compare(oldPixels[eye],newPixels[eye],0,name+" serial/parallel warp");
                compareImages(left.statistics,right.statistics,"serial/parallel alpha statistics");
                // The public warp takes CPU-computed .5 limits; this exposes a
                // wrong GPU limit through a deliberately limit-clamped flow.
                const auto cpuThresholdWarp=take(warpDjiAiImages(pano[0].view(),pano[1].view(),input,thresholds,w,h,1.f,1.f));
                for(unsigned eye=0;eye<2;++eye)compare(cpuThresholdWarp[eye],newPixels[eye],0,name+" CPU threshold warp");
                const auto expected=take(updateDjiWarpedMaskBoundaries(newPixels[0].view(),newPixels[1].view(),.99f));
                require(left.boundaries.imageL_last_valid_row==expected.imageL_last_valid_row &&
                    left.boundaries.imageR_first_valid_row==expected.imageR_first_valid_row &&
                    right.boundaries.imageL_last_valid_row==expected.imageL_last_valid_row &&
                    right.boundaries.imageR_first_valid_row==expected.imageR_first_valid_row,name+": .99 boundary scan differs from CPU");
                if(!moving && pattern<2)for(unsigned x=0;x<w;++x)
                    require(expected.imageL_last_valid_row[x]==(pattern?0:int(h)-1) &&
                        expected.imageR_first_valid_row[x]==(pattern?int(h):0),name+": full/empty boundary defaults changed");
                if(moving && pattern==0 && h>=47 && newPixels[0].pixels!=pano[0].pixels)limitedWarp=true;
                ++checks;
            }
        }
    }
    require(observed[0] && observed[127] && observed[128] && observed[252] && observed[253] && observed[255],
        "Alpha-scan fixture missed consecutive bytes around .5/.99 or empty/full alpha");
    require(limitedWarp,"Alpha-scan test never exercised a nonzero warp limit");
    std::cout<<"passed=serial_parallel_alpha_scans checks="<<checks<<" dimensions=7 thresholds=0.5,0.99\n";
}

void splitOverlap(const DjiEisDualCameraCpuMesh& geometry,const DjiPanoRectMaskPair& mask,
    const std::array<const MappedDma*,2>& masters,const std::array<const MappedDma*,2>& slaves) {
    GpuComputeSession session,reference,foreign;initialize(session);initialize(reference);initialize(foreign);
    DjiAiCompensationAnalyzer analyzer,legacy;check(analyzer.initialize(width,rows));check(legacy.initialize(width,rows));
    std::array<DjiPanoRectGpuBgra8Pair,2> pairs,referencePairs;
    for(unsigned frame=0;frame<2;++frame) {
        pairs[frame]=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
            masters[frame]->image,slaves[frame]->image));
        referencePairs[frame]=take(reference.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
            masters[frame]->image,slaves[frame]->image));
    }
    const auto sw=analyzer.statisticsWidth(),sh=analyzer.statisticsHeight(),roi=analyzer.roiHeight();
    const auto prepare=[&](const DjiPanoRectGpuBgra8Pair& pair,unsigned frame) {
        return session.prepareAiOverlap(pair,flow(frame!=0),2.f,float(rows)/48.f,sw,sh,roi);
    };
    std::array<GpuAiOverlapPreparation,2> prepared;
    std::array<std::array<Image,2>,2> snapshots,statistics;
    prepared[0]=take(prepare(pairs[0],0));
    noSplitTransfers(session,"split Pano/prepare");
    snapshots[0]=readWarped(session,prepared[0]);statistics[0]=prepared[0].statistics;
    for(const auto& image:statistics[0])require(image.width==sw && image.height==sh && image.format==PixelFormat::bgra8,
        "Split statistics geometry or channel format differs");
    // There is still a free warp slot, so each rejection exercises its own
    // parameter check rather than just returning pool exhaustion.
    expectRejected(session.prepareAiOverlap(pairs[1],flow(true),2.f,float(rows)/48.f,0,sh,roi).status(),session,"zero statistics width");
    expectRejected(session.prepareAiOverlap(pairs[1],flow(true),2.f,float(rows)/48.f,sw,sh,rows+1).status(),session,"oversized statistics ROI");
    expectRejected(session.prepareAiOverlap(pairs[1],flow(true),std::numeric_limits<float>::quiet_NaN(),1.f,sw,sh,roi).status(),
        session,"nonfinite split warp scale");
    expectRejected(foreign.prepareAiOverlap(pairs[0],flow(false),2.f,float(rows)/48.f,sw,sh,roi).status(),foreign,"foreign split preparation");
    compareImages(snapshots[0],readWarped(session,prepared[0]),"current warp after bad preparation");
    session.resetTransferCounters();
    // Exercise the real lookahead gap too: next Pano and NN preparation use
    // the same GLES session before the current frame is blended.
    pairs[1]={};
    pairs[1]=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
        masters[1]->image,slaves[1]->image));
    take(session.prepareAiImages(pairs[1],480,48));
    prepared[1]=take(prepare(pairs[1],1));
    noSplitTransfers(session,"next frame preparation while current warp is live");
    compareImages(snapshots[0],readWarped(session,prepared[0]),"current warp after next preparation");
    compareImages(statistics[0],prepared[0].statistics,"current statistics after next preparation");
    snapshots[1]=readWarped(session,prepared[1]);statistics[1]=prepared[1].statistics;
    require(snapshots[0][0].pixels!=snapshots[1][0].pixels,"Split warp pattern cannot detect slot overwrite");
    require(analyzer.frameCount()==0,"GPU preparation advanced CPU compensation history");
    expectRejected(prepare(pairs[0],0).status(),session,"two live warp pairs exhaust the fixed pool");
    for(unsigned frame=0;frame<2;++frame)compareImages(snapshots[frame],readWarped(session,prepared[frame]),"warp after pool exhaustion");

    auto candidate=analyzer;
    const auto firstCompensation=take(candidate.processStatisticsForRender(statistics[0][0].view(),statistics[0][1].view()));
    const auto rejectBlend=[&](const GpuAiOverlapPreparation& input,const std::vector<std::int32_t>& path,
        const DjiAiCompensationRenderFrame& compensation,int device,const char* name) {
        const auto failed=session.blendAiOverlap(input,path,compensation,device);
        require(!failed && (failed.status().code==ErrorCode::invalid_argument || failed.status().code==ErrorCode::out_of_bounds),
            std::string(name)+": invalid split blend was accepted or misclassified");
        require(session.state()==GpuComputeSessionState::ready,std::string(name)+": poisoned the session");
        compareImages(snapshots[0],readWarped(session,prepared[0]),name);
    };
    rejectBlend(prepared[0],{},firstCompensation,2,"short split seam");
    auto badSeam=seam();badSeam[17]=rows;
    rejectBlend(prepared[0],badSeam,firstCompensation,2,"out-of-range split seam");
    rejectBlend(prepared[0],seam(),firstCompensation,0,"invalid split device");
    auto bad=prepared[0];bad.boundaries.imageL_last_valid_row.pop_back();
    rejectBlend(bad,seam(),firstCompensation,2,"short split boundaries");
    bad=prepared[0];bad.warped={pairs[0].upper,pairs[0].lower};
    rejectBlend(bad,seam(),firstCompensation,2,"Pano handles used as warped images");
    bad=prepared[0];std::swap(bad.warped[0],bad.warped[1]);
    rejectBlend(bad,seam(),firstCompensation,2,"reversed split warp eyes");
    bad=prepared[0];bad.warped[1]=prepared[1].warped[1];
    rejectBlend(bad,seam(),firstCompensation,2,"mixed split warp owners");
    bad={};
    auto badCompensation=firstCompensation;badCompensation.parameters.vertical_alpha[0].clear();
    rejectBlend(prepared[0],seam(),badCompensation,2,"short split compensation");
    badCompensation=firstCompensation;badCompensation.parameters.horizontal_factors[1][0]=std::numeric_limits<float>::infinity();
    rejectBlend(prepared[0],seam(),badCompensation,2,"nonfinite split compensation");
    expectRejected(foreign.blendAiOverlap(prepared[0],seam(),firstCompensation,2).status(),foreign,"foreign split blend");
    require(analyzer.frameCount()==0,"Rejected split blend committed caller compensation history");

    std::array<GpuBgra8Frame,2> blended;
    std::array<Image,2> blendSnapshots;
    std::array<DjiAiCompensationRenderFrame,2> compensation;
    for(unsigned frame=0;frame<2;++frame) {
        const int device=frame?1:2;
        candidate=analyzer;
        auto ownedStatistics=std::move(prepared[frame].statistics);
        prepared[frame].statistics={}; // Same ownership boundary as the CPU worker.
        compensation[frame]=take(candidate.processStatisticsForRender(ownedStatistics[0].view(),ownedStatistics[1].view()));
        session.resetTransferCounters();
        blended[frame]=take(session.blendAiOverlap(prepared[frame],seam(),compensation[frame],device));
        noSplitTransfers(session,"split CPU analysis/blend");
        analyzer=std::move(candidate); // Commit only after the output succeeded.
        auto expected=take(reference.renderAiOverlap(referencePairs[frame],flow(frame!=0),seam(),2.f,float(rows)/48.f,legacy,device));
        compareBounds(expected.boundaries,prepared[frame].boundaries);
        compareCompensation(expected.compensation,compensation[frame]);
        blendSnapshots[frame]=take(session.readBgra8Frame(blended[frame]));
        const auto maximum=compare(take(reference.readBgra8Frame(expected.image)),blendSnapshots[frame],0,"split vs synchronous overlap");
        require(analyzer.frameCount()==frame+1 && legacy.frameCount()==frame+1,"Split analyzer frame order differs");
        compareImages(statistics[frame],ownedStatistics,"owned statistics after split CPU analysis");
        std::cout<<"split_frame="<<frame<<" synchronous_max="<<maximum<<" pano_readbacks=0 seam_uploads=0 explicit_readbacks=0\n";
    }
    compare(blendSnapshots[0],take(session.readBgra8Frame(blended[0])),0,"current split blend after next blend");
    auto oneEye=prepared[1].warped[1];prepared[1]={};
    expectRejected(prepare(pairs[1],1).status(),session,"one live warp eye keeps its pair leased");
    compare(snapshots[1][1],take(session.readBgra8Frame(oneEye)),0,"remaining warp eye after rejected reuse");
    oneEye={};session.resetTransferCounters();prepared[1]=take(prepare(pairs[1],1));
    noSplitTransfers(session,"released split warp slot reuse");
    compareImages(snapshots[1],readWarped(session,prepared[1]),"released split warp slot reuse");
    compareImages(snapshots[0],readWarped(session,prepared[0]),"current warp after slot reuse");
    compare(blendSnapshots[0],take(session.readBgra8Frame(blended[0])),0,"live split blend after warp reuse");
    auto stale=prepared[0];session.reset();
    require(!stale.warped[0].valid() && !stale.warped[1].valid(),"Reset left split warp handles valid");
    initialize(session);
    expectRejected(session.blendAiOverlap(stale,seam(),compensation[0],2).status(),session,"stale split blend");
    expectRejected(prepare(pairs[0],0).status(),session,"stale split source Pano");
    const auto fresh=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,masters[0]->image,slaves[0]->image));
    const auto freshPreparation=take(prepare(fresh,0));
    const auto freshBlend=take(session.blendAiOverlap(freshPreparation,seam(),compensation[0],2));
    noSplitTransfers(session,"new epoch split render after stale rejection");
    compare(blendSnapshots[0],take(session.readBgra8Frame(freshBlend)),0,"new epoch split replay");
    std::cout<<"passed=split_overlap_next_prepare_warp_pool_validation_epoch\n";
}

struct EnvironmentScope {
    std::string name,saved;bool existed=false;
    EnvironmentScope(const char* key,const char* value):name(key){
        if(const char* old=std::getenv(key)){saved=old;existed=true;}
        require(setenv(key,value,1)==0,"Cannot configure native input test");
    }
    ~EnvironmentScope(){if(existed)setenv(name.c_str(),saved.c_str(),1);else unsetenv(name.c_str());}
};
void splitEstimation(const std::string& model) {
    EnvironmentScope inputMode("PSK_RKNN_GPU_INPUT","0");
    EnvironmentScope nativeMode("PSK_RKNN_NATIVE_INPUT","0");
    DjiAiOverlapStitcher reference,split;
    for(auto* s:{&reference,&split})
        check(s->initialize(model,DjiCoreMlComputeUnits::all,480,48,width,rows,2,0,DjiAiInferenceBackend::rknn_fp16));
    std::array<DjiAiPreparedImages,3> inputs;
    for(unsigned frame=0;frame<inputs.size();++frame)for(unsigned eye=0;eye<2;++eye){
        auto fill=[&](unsigned w,unsigned h){
            auto image=take(Image::allocate(w,h,PixelFormat::bgra8));
            for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
                auto* pixel=image.pixels.data()+y*image.row_stride+x*4;
                pixel[0]=(x*3+y+frame*17+eye*7)%256;
                pixel[1]=(x+y*2+frame*11)%256;pixel[2]=(y*3+x+eye*13)%256;
                pixel[3]=x<10+frame*3 || x>w-15-eye*3?0:255;
            }
            return image;
        };
        inputs[frame].model[eye]=fill(960,96);
        inputs[frame].motion[eye]=fill(480,48);
        inputs[frame].seam[eye]=fill(480,48);
    }
    std::array<DjiAiFlowFrame,3> expected;
    for(unsigned frame=0;frame<inputs.size();++frame)expected[frame]=take(reference.estimatePrepared(inputs[frame]));
    auto equal=[&](unsigned frame,const DjiAiFlowFrame& actual){
        const auto& e=expected[frame];
        require(actual.flow.width==e.flow.width && actual.flow.height==e.flow.height &&
            actual.flow.row_stride==e.flow.row_stride && actual.flow.values==e.flow.values &&
            actual.render_seam==e.render_seam && actual.seam.seam_y==e.seam.seam_y &&
            actual.seam.cost==e.seam.cost,"Split prediction/postprocessing changed ordered flow or seam");
    };
    using Stages=internal::AiEstimatorStages;
    {
        internal::SerialWorker prediction,post;
        std::promise<void> secondPredictionDone;auto ahead=secondPredictionDone.get_future().share();
        std::vector<internal::Pending<Result<DjiAiFlowFrame>>> completed;
        for(unsigned frame=0;frame<inputs.size();++frame){
            auto predicted=prediction.submit([&,frame]{
                internal::ScopedGpuImageProcessing fast;
                auto result=Stages::predict(split,inputs[frame]);
                if(frame==1)secondPredictionDone.set_value();
                return result;
            });
            completed.push_back(post.submit([&,frame,predicted=std::move(predicted)]() mutable -> Result<DjiAiFlowFrame> {
                internal::ScopedGpuImageProcessing fast;
                auto result=predicted.get();if(!result)return result.status();
                // Prediction must be able to advance before temporal frame 0.
                if(frame==0)require(ahead.wait_for(std::chrono::seconds(10))==std::future_status::ready,
                    "Next inference could not advance independently of postprocessing");
                return Stages::finish(split,inputs[frame],result.value());
            }));
        }
        for(unsigned frame=0;frame<completed.size();++frame)equal(frame,take(completed[frame].get()));
    }
    split.resetTemporalState();
    auto malformed=inputs[0];malformed.seam[0].width=0;
    auto rejected=Stages::predict(split,malformed);
    require(!rejected && rejected.status().code==ErrorCode::invalid_argument,"Split prediction accepted malformed images");
    const auto predicted=take(Stages::predict(split,inputs[0]));
    auto broken=predicted;broken.half_bits[0].pop_back();
    require(!Stages::finish(split,inputs[0],broken),"Split postprocessing accepted malformed model output");
    equal(0,take(Stages::finish(split,inputs[0],predicted)));
    split.resetTemporalState();
    for(unsigned frame=0;frame<inputs.size();++frame)equal(frame,take(split.estimatePrepared(inputs[frame])));
    std::cout<<"passed=split_estimation_three_ordered_frames_exact_ahead_prediction_invalid_inputs_reset_combined_replay\n";
}
void callbackLifecycle(const std::string& model,const DjiEisDualCameraCpuMesh& geometry,const DjiPanoRectMaskPair& mask,
    const std::array<const MappedDma*,2>& masters,const std::array<const MappedDma*,2>& slaves) {
    GpuComputeSession session,reference;initialize(session);initialize(reference);
    DjiAiOverlapStitcher asynchronous,synchronous;
    const char* gpuInput=std::getenv("PSK_RKNN_GPU_INPUT");
    const bool nativeInput=gpuInput && std::strcmp(gpuInput,"1")==0;
    const auto initializeModel=[&](DjiAiOverlapStitcher& stitcher) {
        EnvironmentScope mode("PSK_RKNN_GPU_INPUT",nativeInput && &stitcher==&asynchronous?"1":"0");
        check(stitcher.initialize(model,DjiCoreMlComputeUnits::all,480,48,width,rows,2,0,DjiAiInferenceBackend::rknn_fp16));
        require(stitcher.ready() && stitcher.frameCount()==0,"Callback fixture did not initialize a fresh RKNN stitcher");
    };
    initializeModel(synchronous);
    std::array<DjiPanoRectGpuBgra8Pair,2> pairs;
    std::array<DjiAiPreparedImages,2> inputs,expectedInputs;
    std::array<DjiAiStitchedComputeOverlap,2> expected;
    std::array<Image,2> expectedPixels;
    for(unsigned frame=0;frame<2;++frame) {
        const auto pair=take(reference.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
            masters[frame]->image,slaves[frame]->image));
        const auto original=readPair(reference,pair);
        const auto prepared=take(reference.prepareAiImages(pair,480,48));
        comparePair(original,readPair(reference,pair),"reference Pano preserved during preparation");
        expectedInputs[frame]=prepared;
        const auto estimate=take(synchronous.estimatePrepared(prepared));
        expected[frame]=take(synchronous.renderEstimate(reference,pair,estimate));
        noImplicitTransfers(reference,"synchronous callback reference");
        expectedPixels[frame]=take(reference.readBgra8Frame(expected[frame].image));
    }
    require(synchronous.frameCount()==2,"Synchronous callback reference did not advance twice");
    const auto checkInputs=[&](unsigned frame,const DjiAiPreparedImages& actual) {
        for(unsigned eye=0;eye<2;++eye){
            if(nativeInput)require(actual.native_model.valid() && actual.model[eye].pixels.empty(),"Callback read back a native model input");
            else compare(expectedInputs[frame].model[eye],actual.model[eye],0,"callback model input");
            compare(expectedInputs[frame].seam[eye],actual.seam[eye],0,"callback seam input");
            compare(expectedInputs[frame].motion[eye],actual.motion[eye],0,"callback motion input");
        }
    };
    const auto prepareInput=[&](unsigned frame) -> Result<DjiAiPreparedImages> {
        DjiAiModelDmaInput input;
        if(nativeInput){auto acquired=asynchronous.acquireModelDmaInput();if(!acquired)return acquired.status();input=std::move(acquired).value();}
        return session.prepareAiImages(pairs[frame],480,48,input);
    };
    const auto resetClip=[&] {
        // Every previous API call has returned or unwound. Destroy the model
        // and analyzer immediately to expose a missing join or borrowed state.
        asynchronous.reset();
        require(!asynchronous.ready() && asynchronous.frameCount()==0,"Callback reset retained stitcher state");
        session.reset();
        require(!pairs[0].upper.valid() && !pairs[1].upper.valid(),"Callback reset retained a live GPU epoch");
        pairs={};inputs={};initialize(session);initializeModel(asynchronous);
        for(unsigned frame=0;frame<2;++frame)
            pairs[frame]=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
                masters[frame]->image,slaves[frame]->image));
        inputs[0]=take(prepareInput(0));
        checkInputs(0,inputs[0]);
        noSplitTransfers(session,"callback reset and fresh preparation");
    };
    const auto prepareNext=[&](unsigned frame,unsigned& calls)->Status {
        ++calls;
        // This is deliberately the SAME session used by the render method.
        // Holding the session mutex across this callback would deadlock here.
        auto prepared=prepareInput(1-frame);
        if(!prepared)return prepared.status();
        inputs[1-frame]=std::move(prepared).value();
        checkInputs(1-frame,inputs[1-frame]);
        return Status::success();
    };
    const auto checkOutput=[&](unsigned frame,const DjiAiStitchedComputeOverlap& result) {
        require(result.estimate.render_seam==expected[frame].estimate.render_seam &&
            result.estimate.flow.width==expected[frame].estimate.flow.width &&
            result.estimate.flow.height==expected[frame].estimate.flow.height &&
            result.estimate.flow.row_stride==expected[frame].estimate.flow.row_stride &&
            result.estimate.flow.values==expected[frame].estimate.flow.values,
            "Callback RKNN/temporal estimate differs from the synchronous input sequence");
        compareBounds(expected[frame].boundaries,result.boundaries);
        compareCompensation(expected[frame].compensation,result.compensation);
        noSplitTransfers(session,"successful compensation callback");
        compare(expectedPixels[frame],take(session.readBgra8Frame(result.image)),0,"callback vs synchronous output");
        require(asynchronous.ready() && asynchronous.frameCount()==frame+1,"Successful callback advanced compensation incorrectly");
    };
    const auto successfulFrame=[&](unsigned frame) {
        auto estimate=take(asynchronous.estimatePrepared(inputs[frame]));
        session.resetTransferCounters();unsigned calls=0;
        const auto result=take(asynchronous.renderEstimateWhilePreparing(session,pairs[frame],std::move(estimate),
            [&]{return prepareNext(frame,calls);}));
        require(calls==1,"Successful callback did not run exactly once");
        checkOutput(frame,result);
    };
    struct InjectedCallbackException : std::runtime_error {
        InjectedCallbackException():std::runtime_error("synthetic next-preparation exception"){}
    };
    for(unsigned failure=0;failure<2;++failure) {
        resetClip();successfulFrame(0);
        auto estimate=take(asynchronous.estimatePrepared(inputs[1]));
        session.resetTransferCounters();unsigned calls=0;
        if(!failure) {
            const auto result=asynchronous.renderEstimateWhilePreparing(session,pairs[1],std::move(estimate),[&]() -> Status {
                check(prepareNext(1,calls));
                return Status::error(ErrorCode::io_error,"synthetic next-preparation status");
            });
            require(!result && result.status().code==ErrorCode::io_error &&
                result.status().message=="synthetic next-preparation status","Callback failure status was lost or converted to success");
        } else {
            bool caught=false;
            try {
                asynchronous.renderEstimateWhilePreparing(session,pairs[1],std::move(estimate),[&]() -> Status {
                    check(prepareNext(1,calls));throw InjectedCallbackException{};
                });
            } catch(const InjectedCallbackException&) {caught=true;}
            require(caught,"Callback exception did not propagate after joining analysis");
        }
        require(calls==1,"Failed callback did not perform exactly one same-session preparation");
        require(asynchronous.ready() && asynchronous.frameCount()==1,"Failed callback committed or reset compensation history");
        require(session.state()==GpuComputeSessionState::ready,"CPU callback failure poisoned the GPU session");
        noSplitTransfers(session,"failed compensation callback");
        // No retry in the partially advanced clip: reset immediately, then run
        // two real inference/render frames to detect any late history mutation.
        resetClip();successfulFrame(0);successfulFrame(1);
        require(asynchronous.frameCount()==2,"Callback recovery suffered a late compensation update");
        std::cout<<"passed=callback_"<<(failure?"exception":"status_error")
            <<"_no_commit_reset_two_frame_replay\n";
    }
    asynchronous.reset();session.reset();
    std::cout<<"passed=RKNN_same_session_callback_lifecycle_synchronous_parity native_input="<<nativeInput<<"\n";
}

void pipeline(const DjiEisDualCameraCpuMesh& geometry,const DjiPanoRectMaskPair& mask,
    const std::array<const MappedDma*,2>& masters,const std::array<const MappedDma*,2>& slaves) {
    GpuComputeSession resident,reference;initialize(resident);initialize(reference);
    std::array<DjiPanoRectGpuBgra8Pair,2> pairs;
    std::array<DjiPanoRectBgra8Pair,2> cpu;
    for(unsigned frame=0;frame<2;++frame) {
        cpu[frame]=take(reference.renderPanoRectDmaBufRows(geometry,mask,width,fullHeight,firstRow,rows,
            masters[frame]->image,slaves[frame]->image));
        pairs[frame]=take(resident.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
            masters[frame]->image,slaves[frame]->image));
    }
    require(reference.transferCounters().pano_bgra8_readback_count>0,"Legacy Pano readback counter is inactive");
    noImplicitTransfers(resident,"two live Pano pairs");
    for(unsigned frame=0;frame<2;++frame)comparePair(cpu[frame],readPair(resident,pairs[frame]),"two live Pano pairs");
    require(resident.transferCounters().explicit_bgra8_readback_count==4,"Explicit readback counter is inaccurate");
    require(cpu[0].upper.pixels!=cpu[1].upper.pixels,"Two-frame pattern does not detect overwritten textures");
    require(cpu[0].upper.pixels[1]<cpu[0].upper.pixels[(rows-1)*cpu[0].upper.row_stride+1],"Pano vertical axis is reversed");
    require(cpu[0].upper.pixels[0]!=cpu[0].lower.pixels[0],"Eye/channel pattern is not distinguishable");
    std::array<bool,256> alphas{};
    for(const auto& image:{cpu[0].upper,cpu[0].lower})
        for(std::size_t y=0;y<image.height;++y)for(std::size_t x=0;x<image.width;++x)
            alphas[image.pixels[y*image.row_stride+x*4+3]]=true;
    require(alphas[127] && alphas[128],"Synthetic Pano lacks the alpha 127/128 transition");
    auto thresholds=take(calculateDjiAiWarpThresholds(cpu[0].upper.view(),cpu[0].lower.view()));
    require(std::any_of(thresholds.begin(),thresholds.end(),[](float x){return x==0;}) &&
        std::any_of(thresholds.begin(),thresholds.end(),[](float x){return x>0;}),"Threshold pattern misses either overlap branch");

    DjiAiCompensationAnalyzer analyzer,legacy;check(analyzer.initialize(width,rows));check(legacy.initialize(width,rows));
    MappedDma output(width,fullHeight),referenceOutput(width,fullHeight);
    std::vector<GpuAiOverlap> liveSeams;
    std::vector<Image> seamSnapshots;
    for(unsigned frame=0;frame<2;++frame) {
        resident.resetTransferCounters();
        auto prepared=take(resident.prepareAiImages(pairs[frame],480,48));
        auto expectedPrepared=take(prepareDjiAiImages(cpu[frame].upper.view(),cpu[frame].lower.view(),480,48));
        unsigned prepareDifference=0;
        for(unsigned eye=0;eye<2;++eye) {
            // Same native sampler route, permitting the existing preparation
            // tolerance for driver filtering; orientation errors exceed it.
            prepareDifference=std::max(prepareDifference,compare(expectedPrepared.model[eye],prepared.model[eye],4,"model preparation"));
            prepareDifference=std::max(prepareDifference,compare(expectedPrepared.seam[eye],prepared.seam[eye],4,"seam preparation"));
            prepareDifference=std::max(prepareDifference,compare(expectedPrepared.motion[eye],prepared.motion[eye],4,"motion preparation"));
        }
        auto inputFlow=flow(frame!=0);const auto seamRows=seam();const int device=frame?1:2;
        auto overlap=take(resident.renderAiOverlap(pairs[frame],inputFlow,seamRows,2.f,float(rows)/48.f,analyzer,device,false));
        auto expected=take(internal::renderAiOverlapGpu(cpu[frame].upper.view(),cpu[frame].lower.view(),
            inputFlow,seamRows,2.f,float(rows)/48.f,legacy,device,false));
        compareBounds(expected.boundaries,overlap.boundaries);
        require(analyzer.frameCount()==frame+1 && legacy.frameCount()==frame+1,"Analyzer advanced incorrectly");
        DjiEisCpuCylinderOptions options;options.stitch_width=float(rows)/fullHeight;
        DjiEisGlobalRotation3 rotation;
        const float angle=.31f;rotation.values={std::cos(angle),-std::sin(angle),0,std::sin(angle),std::cos(angle),0,0,0,1};
        check(resident.renderCpstCylinderGlobalDmaBuf(geometry,slaves[frame]->image,masters[frame]->image,
            overlap.image,width,fullHeight,overlap.compensation.cylinder_cpst,rotation,options,output.image));
        noImplicitTransfers(resident,"Pano/prepare/warp/blend/Cylinder");
        require(resident.transferCounters().explicit_bgra8_readback_count==0,"Resident chain hid an explicit readback");
        auto rendered=take(resident.readBgra8Frame(overlap.image));
        const auto overlapDifference=compare(expected.blended.image,rendered,2,"resident warp/compensation/blend");
        if(!frame) {
            // Zero flow makes the independent public warp route insensitive to
            // float-flow interpolation policy; compare its boundary and blend.
            auto warped=take(warpDjiAiImages(cpu[frame].upper.view(),cpu[frame].lower.view(),inputFlow,2.f,float(rows)/48.f));
            auto bounds=take(updateDjiWarpedMaskBoundaries(warped[0].view(),warped[1].view(),.99f));
            compareBounds(bounds,overlap.boundaries);
            auto blended=take(blendDjiAiCompensatedImages(warped[0].view(),warped[1].view(),bounds,seamRows,
                overlap.compensation.parameters,2));
            compare(blended,rendered,1,"public CPU blend");
        }
        check(reference.renderCpstCylinderGlobalDmaBuf(geometry,slaves[frame]->image,masters[frame]->image,
            rendered.view(),width,fullHeight,overlap.compensation.cylinder_cpst,rotation,options,referenceOutput.image));
        const auto cylinderDifference=compare(referenceOutput.read(),output.read(),1,"GPU seam orientation in Cylinder/global");
        const auto synchronous=output.read();
        std::shared_ptr<DmaBufCompletion> completion;
        check(resident.renderCpstCylinderGlobalDmaBuf(geometry,slaves[frame]->image,masters[frame]->image,
            overlap.image,width,fullHeight,overlap.compensation.cylinder_cpst,rotation,options,output.image,&completion));
        require(bool(completion),"Resident DMA submission returned no completion");
        Status waited;std::thread consumer([&]{waited=completion->wait();});consumer.join();check(waited);
        compare(synchronous,output.read(),0,"Resident asynchronous Cylinder/global");
        auto occupied=resident.renderCpstCylinderGlobalDmaBuf(geometry,slaves[frame]->image,masters[frame]->image,
            overlap.image,width,fullHeight,overlap.compensation.cylinder_cpst,rotation,options,output.image,&completion);
        require(!occupied && occupied.code==ErrorCode::invalid_argument,"Occupied completion was overwritten");
        check(completion->wait());
        require(reference.transferCounters().cylinder_seam_bgra8_upload_count>0,"Legacy seam upload counter is inactive");
        if(!frame) {
            const auto before=referenceOutput.read();
            const auto foreignCylinder=reference.renderCpstCylinderGlobalDmaBuf(geometry,slaves[frame]->image,masters[frame]->image,
                overlap.image,width,fullHeight,overlap.compensation.cylinder_cpst,rotation,options,referenceOutput.image);
            expectRejected(foreignCylinder,reference,"foreign Cylinder seam");
            compare(before,referenceOutput.read(),0,"output after foreign Cylinder rejection");
        }
        seamSnapshots.push_back(std::move(rendered));liveSeams.push_back(std::move(overlap));
        std::cout<<"frame="<<frame<<" prepare_max="<<prepareDifference<<" overlap_max="<<overlapDifference
            <<" cylinder_max="<<cylinderDifference<<" pano_readbacks=0 seam_uploads=0\n";
    }
    // Keeping both output leases must not make the second blend overwrite the first.
    compare(seamSnapshots.front(),take(resident.readBgra8Frame(liveSeams.front().image)),0,"two live seams");
    bool exhausted=false;
    for(unsigned attempt=0;attempt<16;++attempt) {
        const auto before=analyzer.frameCount();
        auto result=resident.renderAiOverlap(pairs[0],flow(false),seam(),2.f,float(rows)/48.f,analyzer,2,false);
        if(!result) {
            expectRejected(result.status(),resident,"seam pool exhaustion");
            require(analyzer.frameCount()==before,"Exhausted seam pool advanced analyzer history");
            exhausted=true;break;
        }
        require(liveSeams.size()<16,"Seam pool grew without a bound");
        seamSnapshots.push_back(take(resident.readBgra8Frame(result.value().image)));
        liveSeams.push_back(std::move(result).value());
    }
    require(exhausted,"Seam pool never exhausted within 16 retained outputs");
    for(std::size_t i=0;i<liveSeams.size();++i)
        compare(seamSnapshots[i],take(resident.readBgra8Frame(liveSeams[i].image)),0,"seam after pool failure");
    liveSeams.pop_back();
    take(resident.renderAiOverlap(pairs[0],flow(false),seam(),2.f,float(rows)/48.f,analyzer,2,false));
    noImplicitTransfers(resident,"seam pool reuse");
    auto staleSeam=liveSeams.front().image;
    const auto cpst=liveSeams.front().compensation.cylinder_cpst;
    resident.reset();require(!staleSeam.valid(),"Reset left a blended seam valid");initialize(resident);
    DjiEisCpuCylinderOptions options;options.stitch_width=float(rows)/fullHeight;
    expectRejected(resident.renderCpstCylinderGlobalDmaBuf(geometry,slaves[0]->image,masters[0]->image,
        staleSeam,width,fullHeight,cpst,DjiEisGlobalRotation3{},options,output.image),resident,"stale Cylinder seam");
    std::cout<<"passed=resident_pipeline_and_seam_pool\n";
}

void lifetime(const DjiEisDualCameraCpuMesh& geometry,const DjiPanoRectMaskPair& mask,
    const MappedDma& master,const MappedDma& slave) {
    GpuComputeSession session,foreign;initialize(session);initialize(foreign);
    std::vector<DjiPanoRectGpuBgra8Pair> held;
    std::vector<DjiPanoRectBgra8Pair> snapshots;
    bool exhausted=false;
    for(unsigned attempt=0;attempt<16;++attempt) {
        auto result=session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,master.image,slave.image);
        if(!result){expectRejected(result.status(),session,"Pano pool exhaustion");exhausted=true;break;}
        held.push_back(std::move(result).value());snapshots.push_back(readPair(session,held.back()));
    }
    require(exhausted && held.size()>=2,"Pano pool must retain >=2 pairs and exhaust before 16");
    for(std::size_t i=0;i<held.size();++i)comparePair(snapshots[i],readPair(session,held[i]),"Pano after pool failure");
    auto badRead=foreign.readBgra8Frame(held[0].upper);
    require(!badRead,"Foreign session accepted a GPU frame");expectRejected(badRead.status(),foreign,"foreign readback");
    auto badPrepare=foreign.prepareAiImages(held[0],480,48);
    require(!badPrepare,"Foreign session prepared a GPU pair");expectRejected(badPrepare.status(),foreign,"foreign preparation");
    DjiAiCompensationAnalyzer analyzer;check(analyzer.initialize(width,rows));
    auto badOverlap=foreign.renderAiOverlap(held[0],flow(false),seam(),2.f,float(rows)/48.f,analyzer,2,false);
    require(!badOverlap,"Foreign session rendered a GPU pair");expectRejected(badOverlap.status(),foreign,"foreign overlap");
    require(analyzer.frameCount()==0,"Foreign overlap advanced analyzer history");
    comparePair(snapshots[0],readPair(session,held[0]),"Pano after foreign rejection");
    held.pop_back();
    auto reused=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,master.image,slave.image));
    comparePair(snapshots[0],readPair(session,reused),"released Pano slot reuse");
    noImplicitTransfers(session,"Pano lifecycle");
    auto stale=held[0];session.reset();
    require(!stale.upper.valid() && !stale.lower.valid(),"Reset left old GPU frames valid");
    initialize(session);
    auto staleRead=session.readBgra8Frame(stale.upper);
    require(!staleRead,"Reset/reinitialize accepted an old frame");expectRejected(staleRead.status(),session,"stale readback");
    auto stalePrepare=session.prepareAiImages(stale,480,48);
    require(!stalePrepare,"Reset/reinitialize prepared an old pair");expectRejected(stalePrepare.status(),session,"stale preparation");
    auto staleOverlap=session.renderAiOverlap(stale,flow(false),seam(),2.f,float(rows)/48.f,analyzer,2,false);
    require(!staleOverlap,"Reset/reinitialize rendered an old pair");expectRejected(staleOverlap.status(),session,"stale overlap");
    require(analyzer.frameCount()==0,"Stale overlap advanced analyzer history");
    auto fresh=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,master.image,slave.image));
    comparePair(snapshots[0],readPair(session,fresh),"new epoch render");
    std::cout<<"passed=Pano_pool_foreign_session_stale_epoch\n";
}

void compareRawCrop(const MappedDma& source,const Image& pano,const char* name) {
    auto rgba=source.read();auto expected=pano;
    for(unsigned y=0;y<rows;++y)for(unsigned x=0;x<width;++x)for(unsigned c=0;c<3;++c)
        expected.pixels[y*expected.row_stride+x*4+c]=rgba.pixels[(firstRow+y)*rgba.row_stride+x*4+2-c];
    compare(expected,pano,1,name);
}
DjiPisFlowAiSepCpstPayload identityCpst() {
    DjiPisFlowAiSepCpstPayload result;result.factor_width=width;result.valid=true;
    for(auto* values:{&result.y00,&result.cr00,&result.cb00,&result.y01,&result.cr01,&result.cb01,
                     &result.mean_gray00,&result.mean_gray01})values->assign(width,1.f);
    check(result.validate());return result;
}
void asynchronousDma(const DjiEisDualCameraCpuMesh& geometry) {
    AllocationCacheScope enabled;
    MappedDma master(width,fullHeight),slave(width,fullHeight),reference(width,fullHeight);
    master.pattern(0,0);slave.pattern(1,0);
    auto seamImage=take(Image::allocate(width,rows,PixelFormat::bgra8));
    std::fill(seamImage.pixels.begin(),seamImage.pixels.end(),123);
    const auto cpst=identityCpst();DjiEisCpuCylinderOptions options;options.stitch_width=float(rows)/fullHeight;
    DjiEisGlobalRotation3 rotation;const float angle=.27f;
    rotation.values={std::cos(angle),-std::sin(angle),0,std::sin(angle),std::cos(angle),0,0,0,1};
    GpuComputeSession session;initialize(session);
    check(session.renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seamImage.view(),width,fullHeight,
        cpst,rotation,options,reference.image));
    const auto expected=reference.read();
    // Exceed the completion pool and per-role DMA import cache. Keep all
    // public completions, release frame descriptors immediately after submit.
    std::vector<std::unique_ptr<MappedDma>> outputs;
    std::vector<std::shared_ptr<DmaBufCompletion>> completions;
    std::vector<std::weak_ptr<void>> leases;
    for(unsigned i=0;i<29;++i){
        outputs.push_back(std::make_unique<MappedDma>(width,fullHeight));
        auto m=trackedDma(master.image),s=trackedDma(slave.image),out=trackedDma(outputs.back()->image);
        std::shared_ptr<DmaBufCompletion> done;
        check(session.renderCpstCylinderGlobalDmaBuf(geometry,s.image,m.image,seamImage.view(),width,fullHeight,
            cpst,rotation,options,out.image,&done));
        require(bool(done),"CPU-seam DMA submission returned no completion");
        leases.insert(leases.end(),{m.frame_lease,s.frame_lease,out.frame_lease});
        m.release();s.release();out.release();completions.push_back(std::move(done));
    }
    // Reset must drain submitted work while the independent sync_file handles
    // remain usable by two consumers without a current EGL context.
    session.reset();
    Status first,second;
    std::thread a([&]{for(const auto& c:completions){first=c->wait();if(!first)break;}});
    std::thread b([&]{for(const auto& c:completions){second=c->wait();if(!second)break;}});
    a.join();b.join();check(first);check(second);
    for(const auto& output:outputs)compare(expected,output->read(),0,"asynchronous output after reset/cache pressure");
    for(const auto& lease:leases)require(lease.expired(),"Completed asynchronous frame lease remained retained");
    // Reuse after explicit completion and drop the caller's completion before
    // destruction; the session still owns its bounded in-flight submissions.
    {
        GpuComputeSession scoped;initialize(scoped);
        std::shared_ptr<DmaBufCompletion> dropped;
        check(scoped.renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seamImage.view(),width,fullHeight,
            cpst,rotation,options,outputs.front()->image,&dropped));
        dropped.reset();
    }
    compare(expected,outputs.front()->read(),0,"dropped completion after session destruction");
    std::cout<<"passed=async_fences_29_frames_two_consumers_reset_destruction_exact\n";
}
void directMeshGeometry() {
    struct Mode {
        bool had=false;std::string old;
        Mode(){if(auto* value=std::getenv("PSK_DMA_DIRECT_MESH")){had=true;old=value;}}
        ~Mode(){if(had)setenv("PSK_DMA_DIRECT_MESH",old.c_str(),1);else unsetenv("PSK_DMA_DIRECT_MESH");}
        void set(bool enabled){require(setenv("PSK_DMA_DIRECT_MESH",enabled?"1":"0",1)==0,"Cannot set projection mode");}
    } mode;
    MappedDma master(width,fullHeight),slave(width,fullHeight),oldOutput(width,fullHeight),newOutput(width,fullHeight);
    master.pattern(0,0);slave.pattern(1,1);
    auto geometry=mesh();geometry.width=4;geometry.height=3;
    geometry.master.resize(12);geometry.slave.resize(12);
    for(unsigned y=0;y<3;++y)for(unsigned x=0;x<4;++x){
        const float u=x/3.f,v=y/2.f,bend=.08f*std::sin(u*6.28f)*std::sin(v*3.14f);
        geometry.master[y*4+x]={.08f+.75f*u+bend,.1f+.8f*v};
        geometry.slave[y*4+x]={.9f-.8f*u,.85f-.7f*v+bend*.4f};
    }
    auto seamImage=take(Image::allocate(width,rows,PixelFormat::bgra8));
    std::fill(seamImage.pixels.begin(),seamImage.pixels.end(),123);
    auto cpst=identityCpst();
    cpst.ext_alpha_h=120;cpst.alpha00.assign(120,.7f);cpst.alpha01.assign(120,.4f);
    for(auto* values:{&cpst.y00,&cpst.y01})std::fill(values->begin(),values->end(),.8f);
    cpst.edge_ext_alpha_h=60;cpst.edge_alpha_00.assign(60,.3f);cpst.edge_alpha_01.assign(60,.8f);
    for(auto* values:{&cpst.edge_y_00,&cpst.edge_y_01})values->assign(width,.02f);
    for(auto* values:{&cpst.edge_cr_00,&cpst.edge_cr_01,&cpst.edge_cb_00,&cpst.edge_cb_01})values->assign(width,.01f);
    check(cpst.validate());DjiEisCpuCylinderOptions options;options.stitch_width=float(rows)/fullHeight;
    GpuComputeSession reference,direct;mode.set(false);initialize(reference);mode.set(true);initialize(direct);
    for(unsigned format=0;format<3;++format){
        if(format){
            // Generated NV12/NV15 use the existing DMA heap allocation as raw
            // storage. Pack four 10-bit components into five bytes for NV15;
            // no decoder, private fixture, or recorded image is involved.
            for(auto item:{std::make_pair(&master,0u),std::make_pair(&slave,1u)}){
                auto& raw=*item.first;
                raw.image.format=format==1?DmaBufPixelFormat::nv12:DmaBufPixelFormat::nv15;
                raw.image.stride_bytes=format==1?width:((width*10/8+255)/256)*256;
                check(raw.image.validate());dmaSync(raw.image,true,true);
                std::memset(raw.data,0,raw.image.size_bytes);
                for(unsigned plane=0;plane<2;++plane)for(unsigned y=0;y<(plane?fullHeight/2:fullHeight);++y){
                    auto* row=raw.data+(plane?std::size_t(raw.image.stride_bytes)*fullHeight:0)+y*raw.image.stride_bytes;
                    const auto code=[&](unsigned x)->unsigned {
                        if(!plane)return 80+700*(item.second?width-1-x:x)/(width-1)+40*y/(fullHeight-1);
                        return x%2?600-150*x/(width-1):450+100*y/(fullHeight/2-1);
                    };
                    if(format==1){for(unsigned x=0;x<width;++x)row[x]=code(x)>>2;}
                    else for(unsigned x=0;x<width;x+=4){
                        std::uint64_t bits=0;for(unsigned i=0;i<4;++i)bits|=std::uint64_t(code(x+i))<<(i*10);
                        for(unsigned i=0;i<5;++i)row[x/4*5+i]=std::uint8_t(bits>>(i*8));
                    }
                }
                dmaSync(raw.image,false,true);
            }
        }
        for(auto item:{std::make_pair(&reference,&oldOutput),std::make_pair(&direct,&newOutput)})
            check(item.first->renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seamImage.view(),width,fullHeight,
                cpst,DjiEisGlobalRotation3{},options,item.second->image));
        auto expected=oldOutput.read(),actual=newOutput.read();
        // Direct sampling deliberately removes the old second color interpolation.
        // Exclude four rows at each seam discontinuity; smooth regions still catch
        // eye/axis swaps, bilinear-instead-of-triangle errors, and grid indexing.
        for(unsigned y=0;y<fullHeight;++y){
            const int distance=std::min(std::abs(int(y)-int(firstRow)),std::abs(int(y)-int(firstRow+rows)));
            if(distance<=4)std::memcpy(actual.pixels.data()+y*actual.row_stride,expected.pixels.data()+y*expected.row_stride,width*4);
        }
        const auto difference=compare(expected,actual,3,"Direct nonlinear mesh smooth-region geometry");
        std::cout<<"passed=direct_mesh_nonlinear_grid_smooth_regions format="<<(format==0?"rgba":format==1?"nv12":"nv15")
            <<" max="<<difference<<" seam_boundary_margin=4\n";
    }
}
void rotationGrid() {
    struct Environment {
        const char* name;bool had=false;std::string saved;
        explicit Environment(const char* key):name(key){if(const auto* value=std::getenv(key)){had=true;saved=value;}}
        void set(const char* value){require(setenv(name,value,1)==0,"Cannot set grid test mode");}
        ~Environment(){if(had)setenv(name,saved.c_str(),1);else unsetenv(name);}
    } meshMode("PSK_DMA_DIRECT_MESH"),gridMode("PSK_DMA_ROTATION_GRID");
    meshMode.set("1");gridMode.set("0");
    MappedDma master(width,fullHeight),slave(width,fullHeight);
    master.pattern(0,0);slave.pattern(0,0);
    auto rgba=master.read();auto seam=take(Image::allocate(width,rows,PixelFormat::bgra8));
    for(unsigned y=0;y<rows;++y)for(unsigned x=0;x<width;++x){
        const auto* from=rgba.pixels.data()+(firstRow+y)*rgba.row_stride+x*4;
        auto* to=seam.pixels.data()+y*seam.row_stride+x*4;
        to[0]=from[2];to[1]=from[1];to[2]=from[0];to[3]=255;
    }
    const auto geometry=mesh();const auto cpst=identityCpst();
    DjiEisCpuCylinderOptions options;options.stitch_width=float(rows)/fullHeight;
    GpuComputeSession reference;initialize(reference);
    // Same-width/different-height and non-multiple-of-step outputs catch stale
    // trig/grid sizes, edge cells and reallocation on the very next render.
    const std::array<std::pair<unsigned,unsigned>,5> sizes{{
        {960,480},{974,486},{960,400},{640,360},{960,480}}};
    for(const char* step:{"8","16","32"}){
        gridMode.set(step);GpuComputeSession grid;initialize(grid);
        for(unsigned index=0;index<sizes.size()+1;++index){
            const auto size=sizes[index%sizes.size()];
            MappedDma expected(size.first,size.second),actual(size.first,size.second);
            DjiEisGlobalRotation3 rotation;
            const float yaw=.27f*float(index+1),pitch=.41f*float(index);
            const float cy=std::cos(yaw),sy=std::sin(yaw),cp=std::cos(pitch),sp=std::sin(pitch);
            rotation.values={cy*cp,-sy,cy*sp,sy*cp,cy,sy*sp,-sp,0,cp};
            if(index==sizes.size()){
                rotation.values={};
                for(auto* session:{&reference,&grid}){
                    auto status=session->renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seam.view(),width,fullHeight,
                        cpst,rotation,options,actual.image);
                    require(!status && status.code==ErrorCode::invalid_argument,"Degenerate rotation was accepted");
                }
                rotation=DjiEisGlobalRotation3{}; // Both sessions must still accept a valid render.
            }
            check(reference.renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seam.view(),width,fullHeight,
                cpst,rotation,options,expected.image));
            check(grid.renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seam.view(),width,fullHeight,
                cpst,rotation,options,actual.image));
            const auto first=actual.read();
            compare(expected.read(),first,3,"Adaptive rotation smooth generated colors");
            std::shared_ptr<DmaBufCompletion> completion;
            check(grid.renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,seam.view(),width,fullHeight,
                cpst,rotation,options,actual.image,&completion));
            require(bool(completion),"Grid render omitted asynchronous completion");check(completion->wait());
            compare(first,actual.read(),0,"Grid first allocation versus cached asynchronous repeat");
        }
        grid.reset();
        std::cout<<"passed=rotation_grid_generated step="<<step<<" rotations=6 resized_outputs=5 sync_async_exact=1\n";
    }
    gridMode.set("16");asynchronousDma(geometry);
    // Force invalid flags through the SDK independently of CLI validation.
    gridMode.set("999999999999999999999");GpuComputeSession invalid;
    auto status=invalid.initialize(GpuComputeBackend::opengl_es);
    require(!status && status.code==ErrorCode::invalid_argument,"SDK accepted an invalid grid setting");
    std::cout<<"passed=rotation_grid_invalid_setting\n";
}
void allocationReuse(const DjiEisDualCameraCpuMesh& geometry,const DjiPanoRectMaskPair& mask) {
    AllocationCacheScope enabled;
    MappedDma master(width,fullHeight),slave(width,fullHeight),replacement(width,fullHeight),output(width,fullHeight);
    master.pattern(0,0);slave.pattern(1,0);replacement.pattern(0,0);
    GpuComputeSession session;initialize(session);
    auto masterFrame=trackedDma(master.image),slaveFrame=trackedDma(slave.image);
    auto first=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
        masterFrame.image,slaveFrame.image));
    masterFrame.release();slaveFrame.release();
    require(!masterFrame.frame_lease.expired() && !slaveFrame.frame_lease.expired(),"Asynchronous Pano dropped input frame leases");
    const auto original=readPair(session,first);
    const auto cpst=identityCpst();DjiEisCpuCylinderOptions options;options.stitch_width=float(rows)/fullHeight;
    // This isolated cache test uses an explicit CPU seam only to reach the
    // documented blocking Cylinder boundary; resident transfer assertions are
    // exercised separately in pipeline(). No model or calibration is needed.
    auto complete=[&] {
        auto m=trackedDma(master.image),s=trackedDma(slave.image),out=trackedDma(output.image);
        check(session.renderCpstCylinderGlobalDmaBuf(geometry,s.image,m.image,original.upper.view(),width,fullHeight,
            cpst,DjiEisGlobalRotation3{},options,out.image));
        m.release();s.release();out.release();
        require(m.frame_lease.expired() && s.frame_lease.expired() && out.frame_lease.expired(),
            "Blocking final render retained completed frame leases in its import cache");
    };
    complete();
    require(masterFrame.frame_lease.expired() && slaveFrame.frame_lease.expired(),"Completed Pano leases remained pinned");
    require(first.upper.valid() && first.lower.valid(),"Input lease release invalidated independent Pano textures");
    master.pattern(0,1);slave.pattern(1,1); // Legal only after the completion boundary above.
    {
        auto m=trackedDma(master.image),s=trackedDma(slave.image);
        auto updated=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,m.image,s.image));
        m.release();s.release();
        const auto pixels=readPair(session,updated);
        compareRawCrop(master,pixels.lower,"CPU rewrite through cached master import");
        compareRawCrop(slave,pixels.upper,"CPU rewrite through cached slave import");
        require(pixels.lower.pixels!=original.lower.pixels,"Cached allocation ignored CPU-written new pixels");
        comparePair(original,readPair(session,first),"Old Pano after raw allocation rewrite");
        complete();require(m.frame_lease.expired() && s.frame_lease.expired(),"Reused allocation retained its new frame owner");
    }
    auto duplicate=duplicateDma(master.image);
    require(duplicate.fd!=master.image.fd,"Duplicate fd test did not create an alias");
    const auto beforeAlias=master.read();
    const auto aliasResult=session.renderCpstCylinderGlobalDmaBuf(geometry,slave.image,master.image,original.upper.view(),
        width,fullHeight,cpst,DjiEisGlobalRotation3{},options,duplicate);
    expectRejected(aliasResult,session,"duplicated output/input allocation");
    compare(beforeAlias,master.read(),0,"Input after duplicated output rejection");
    Image oldAliasPixels;
    {
        auto aliasPair=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,duplicate,slave.image));
        oldAliasPixels=readPair(session,aliasPair).lower;
        compareRawCrop(master,oldAliasPixels,"Duplicated input fd");
    }
    complete();
    // Atomically replace a descriptor we still own; do not close it and race
    // an unrelated open() for that number. The cache's own dup retains the old
    // kernel allocation, so matching the original integer would read stale data.
    require(dup2(replacement.image.fd,duplicate.fd)==duplicate.fd,"Could not reuse the owned fd number");
    require(fcntl(duplicate.fd,F_SETFD,FD_CLOEXEC)==0,"Could not restore CLOEXEC on reused fd");
    {
        auto replaced=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,duplicate,slave.image));
        const auto pixels=readPair(session,replaced);
        compareRawCrop(replacement,pixels.lower,"Recycled fd number points at a different allocation");
        require(pixels.lower.pixels!=oldAliasPixels.pixels,"Recycled fd reused the old imported texture");
    }
    complete();session.reset();
    std::cout<<"passed=allocation_frame_release_CPU_rewrite_duplicate_alias_fd_reuse\n";
}

void allocationPressure() {
    AllocationCacheScope enabled;GpuComputeSession session;initialize(session);
    constexpr unsigned w=64,h=32;
    DjiPanoRectMaskPair mask;
    for(auto* image:{&mask.camera_0_master,&mask.camera_1_slave}) {
        image->width=w;image->height=h;image->encoded_red.assign(w*h,255);
    }
    std::vector<std::weak_ptr<void>> leases;DjiPanoRectGpuBgra8Pair last;
    std::size_t peak=0;
    for(unsigned frame=0;frame<29;++frame) {
        {
            MappedDma master(w,h),slave(w,h);master.pattern(0,frame%2);slave.pattern(1,frame%2);
            auto m=trackedDma(master.image),s=trackedDma(slave.image);
            leases.push_back(m.frame_lease);leases.push_back(s.frame_lease);
            last=take(session.renderPanoRectDmaBufGpuRows(mesh(),mask,w,h,0,h,m.image,s.image));
            m.release();s.release();
            require(!leases[leases.size()-2].expired() && !leases.back().expired(),"Latest queued Pano lost frame leases");
        }
        const auto live=std::count_if(leases.begin(),leases.end(),[](const auto& lease){return !lease.expired();});
        peak=std::max(peak,std::size_t(live));require(live<=8,"Pending Pano frame leases grew past the fixed limit of eight");
    }
    require(std::any_of(leases.begin(),leases.end(),[](const auto& lease){return lease.expired();}),"Pano pressure never retired old frame leases");
    session.reset();
    require(std::all_of(leases.begin(),leases.end(),[](const auto& lease){return lease.expired();}),"Reset retained pending or cached frame leases");
    require(!last.upper.valid() && !last.lower.valid(),"Pressure reset left an old Pano output valid");
    std::cout<<"passed=allocation_29_frames_pending_limit peak="<<peak<<'\n';
}

void partialImportFailure(const DjiEisDualCameraCpuMesh& geometry,const DjiPanoRectMaskPair& mask,
    const MappedDma& master,const MappedDma& slave) {
    AllocationCacheScope enabled;GpuComputeSession session;initialize(session);
    auto m=trackedDma(master.image),s=trackedDma(slave.image);
    auto live=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,m.image,s.image));
    m.release();s.release();const auto before=readPair(session,live);
    MappedDma another(width,fullHeight);another.pattern(0,1);
    auto newMaster=trackedDma(another.image),badSlave=trackedDma(slave.image);
    badSlave.image.fd=std::numeric_limits<int>::max();
    auto failed=session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,newMaster.image,badSlave.image);
    require(!failed,"Pano accepted an invalid second DMA fd");
    newMaster.release();badSlave.release();
    require(newMaster.frame_lease.expired() && badSlave.frame_lease.expired(),"Partial import failure retained unsubmitted frame leases");
    require(!m.frame_lease.expired() && !s.frame_lease.expired(),"Partial import failure released preceding queued frame leases");
    comparePair(before,readPair(session,live),"Pano after partial import failure");
    session.reset();require(m.frame_lease.expired() && s.frame_lease.expired(),"Reset after import error retained old frame leases");
    std::cout<<"passed=partial_import_error_retains_only_submitted_frames\n";
}

void nativeModelInput(const std::string& file) {
    EnvironmentScope native("PSK_RKNN_NATIVE_INPUT","0");
    DjiPisFlowAiCoreMlModel reference;
    {EnvironmentScope mode("PSK_RKNN_GPU_INPUT","0");check(reference.initializeRknn(file));}
    require(!reference.acquireDmaInput(),"Ordinary model unexpectedly allocated GPU input");
    EnvironmentScope mode("PSK_RKNN_GPU_INPUT","1");
    DjiPisFlowAiCoreMlModel model;check(model.initializeRknn(file));
    require(!model.predictImages({},{}),"GPU mode allowed host writes to a leased native input");
    require(!model.predictDmaInput({}),"Empty native input accepted");
    {
        auto a=take(model.acquireDmaInput()),b=take(model.acquireDmaInput()),c=take(model.acquireDmaInput());
        require(!model.acquireDmaInput(),"Live input pool overwritten");
        auto copy=a;a={};require(!model.acquireDmaInput(),"Copied input lost its reservation");
        copy={};a=take(model.acquireDmaInput());
        require(!model.predictDmaInput(a),"Unprepared native input accepted");
    }
    unsigned cases=0;
    for(bool cache:{true,false})for(bool packed:{true,false}) {
        EnvironmentScope cacheMode("PSK_DMA_ALLOCATION_CACHE",cache?"1":"0");
        EnvironmentScope readbackMode("PSK_GLES_PACK_READBACK",packed?"1":"0");
        GpuComputeSession session;initialize(session);
        MappedDma master(width,fullHeight),slave(width,fullHeight);
        const auto geometry=mesh();const auto mask=masks();
        std::future<Result<DjiPisFlowAiCoreMlOutput>> pending;
        DjiPisFlowAiCoreMlOutput expectedPrevious;
        DjiAiModelDmaInput previous;
        for(unsigned frame=0;frame<8;++frame) {
            master.pattern(0,frame);slave.pattern(1,frame);
            const auto pair=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
                master.image,slave.image));
            // Includes the unpacked unusual-motion-grid fallback.
            const auto mw=frame%2?1000u:480u,mh=frame%2?100u:48u;
            const auto cpu=take(session.prepareAiImages(pair,mw,mh));
            const auto expected=take(reference.predictImages(cpu.model[0].view(),cpu.model[1].view()));
            auto input=take(model.acquireDmaInput());
            if(!frame){
                require(!session.prepareAiImages(pair,0,mh,input),"Invalid motion geometry accepted");
                require(!model.predictDmaInput(input),"Rejected preparation became ready");
            }
            const auto gpu=take(session.prepareAiImages(pair,mw,mh,input));
            require(gpu.native_model.valid(),"Prepared native input lost its lease");
            for(unsigned eye=0;eye<2;++eye){
                require(gpu.model[eye].pixels.empty() && !gpu.model[eye].width && !gpu.model[eye].height,
                    "Native preparation retained a CPU model image");
                compare(cpu.seam[eye],gpu.seam[eye],0,"native seam pixels");
                compare(cpu.motion[eye],gpu.motion[eye],0,"native motion pixels");
            }
            require(!session.prepareAiImages(pair,mw,mh,input),"Input prepared twice");
            if(pending.valid()){
                require(take(pending.get()).half_bits==expectedPrevious.half_bits,"Overlapped native model output differs");
                require(!model.predictDmaInput(previous),"Native model input consumed twice");
            }
            expectedPrevious=expected;previous=input;
            pending=std::async(std::launch::async,[&model,input]{return model.predictDmaInput(input);});
            ++cases;
        }
        require(take(pending.get()).half_bits==expectedPrevious.half_bits,"Final native model output differs");
        previous={};
        // Completed auxiliary readback is not relied on for lifetime: the
        // handle's native completion must remain usable after GLES teardown.
        const auto pair=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
            master.image,slave.image));
        const auto cpu=take(session.prepareAiImages(pair,480,48));
        const auto expected=take(reference.predictImages(cpu.model[0].view(),cpu.model[1].view()));
        auto input=take(model.acquireDmaInput());
        take(session.prepareAiImages(pair,480,48,input));
        DjiPisFlowAiCoreMlModel foreign;check(foreign.initializeRknn(file));
        require(!foreign.predictDmaInput(input),"Foreign RKNN context consumed a native input");
        session.reset();
        require(take(model.predictDmaInput(input)).half_bits==expected.half_bits,"Native input failed after GLES reset");
        input={};
        initialize(session);
        auto nextPair=take(session.renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
            master.image,slave.image));
        auto old=take(model.acquireDmaInput());take(session.prepareAiImages(nextPair,480,48,old));
        model.reset();check(model.initializeRknn(file));
        require(!model.predictDmaInput(old),"Reset model consumed an old native input");
        old={};nextPair={};session.reset();
        // Old leases/completions must not reserve any slot in the new context.
        auto a=take(model.acquireDmaInput()),b=take(model.acquireDmaInput()),c=take(model.acquireDmaInput());
        require(!model.acquireDmaInput(),"Reset model lost its pool bound");
        std::cout<<"passed=native_model_input cache="<<cache<<" packed="<<packed<<" frames=8 reset=1"<<std::endl;
    }
    {
        std::array<GpuComputeSession,3> sessions;
        std::array<DjiAiModelDmaInput,3> abandoned;
        MappedDma master(width,fullHeight),slave(width,fullHeight);master.pattern(0,0);slave.pattern(1,0);
        const auto geometry=mesh();const auto mask=masks();
        for(unsigned slot=0;slot<3;++slot){
            initialize(sessions[slot]);
            const auto pair=take(sessions[slot].renderPanoRectDmaBufGpuRows(geometry,mask,width,fullHeight,firstRow,rows,
                master.image,slave.image));
            abandoned[slot]=take(model.acquireDmaInput());
            take(sessions[slot].prepareAiImages(pair,480,48,abandoned[slot]));
        }
        require(!model.acquireDmaInput(),"Three live inputs were overwritten");
        abandoned={};
        // Queues in all three sessions still own their completed fences.
        // Last input release must free reservations without a new GPU submit.
        for(auto& input:abandoned)input=take(model.acquireDmaInput());
        require(!model.acquireDmaInput(),"Recovered input pool lost its bound");
        std::cout<<"passed=native_input_abandoned_across_three_sessions\n";
    }
    std::cout<<"passed=native_model_input_lifecycle exact_output_cases="<<cases
        <<" auxiliary_exact=1 input_cpu_read=0 pool_bound=3\n";
}
} // namespace

int main(int argc,char** argv) try {
    std::string model;bool callbackOnly=false,alphaOnly=false,statisticsOnly=false,edgeOnly=false,ordinaryOnly=false,nativeInputOnly=false,rotationOnly=false,estimationOnly=false;
    for(int at=1;at<argc;++at) {
        const std::string option=argv[at];
        if(option=="--split-estimation-only")estimationOnly=true;
        else if(option=="--rotation-grid-only")rotationOnly=true;
        else if(option=="--native-input-only")nativeInputOnly=true;
        else if(option=="--callback-only")callbackOnly=true;
        else if(option=="--alpha-only")alphaOnly=true;
        else if(option=="--statistics-only")statisticsOnly=true;
        else if(option=="--edge-statistics-only")edgeOnly=true;
        else if(option=="--ordinary-statistics-only")ordinaryOnly=true;
        else if(option=="--rknn-model" && at+1<argc)model=argv[++at];
        else throw std::runtime_error("Usage: pano_test_gles_resident_images [--rknn-model file] [--callback-only | --native-input-only | --split-estimation-only] | --alpha-only | --statistics-only | --edge-statistics-only | --ordinary-statistics-only | --rotation-grid-only");
    }
    require(!nativeInputOnly || (!model.empty() && !callbackOnly && !alphaOnly && !statisticsOnly && !edgeOnly && !ordinaryOnly),"--native-input-only requires only --rknn-model");
    require(!callbackOnly || !model.empty(),"--callback-only requires --rknn-model");
    require(!alphaOnly || (!callbackOnly && model.empty()),"--alpha-only cannot be combined with callback/model options");
    require(!statisticsOnly || (!callbackOnly && !alphaOnly && model.empty()),"--statistics-only cannot be combined with other options");
    require(!edgeOnly || (!callbackOnly && !alphaOnly && !statisticsOnly && model.empty()),"--edge-statistics-only cannot be combined with other options");
    require(!ordinaryOnly || (!callbackOnly && !alphaOnly && !statisticsOnly && !edgeOnly && model.empty()),"--ordinary-statistics-only cannot be combined with other options");
    require(!rotationOnly || (!callbackOnly && !alphaOnly && !statisticsOnly && !edgeOnly && !ordinaryOnly && !nativeInputOnly && model.empty()),"--rotation-grid-only cannot be combined with other options");
    require(!estimationOnly || (!model.empty() && !callbackOnly && !alphaOnly && !statisticsOnly && !edgeOnly && !ordinaryOnly && !nativeInputOnly && !rotationOnly),"--split-estimation-only requires only --rknn-model");
    internal::ScopedGpuImageProcessing fast;
    if(estimationOnly){splitEstimation(model);return 0;}
    if(rotationOnly){rotationGrid();return 0;}
    if(nativeInputOnly){nativeModelInput(model);return 0;}
    if(ordinaryOnly){residentOrdinaryStatistics();return 0;}
    if(edgeOnly){residentEdgeStatistics();return 0;}
    if(statisticsOnly){packedStatistics();return 0;}
    if(alphaOnly){parallelAlphaScans();return 0;}
    MappedDma master0(width,fullHeight),slave0(width,fullHeight),master1(width,fullHeight),slave1(width,fullHeight);
    master0.pattern(0,0);slave0.pattern(1,0);master1.pattern(0,1);slave1.pattern(1,1);
    const auto geometry=mesh();const auto mask=masks();
    if(!callbackOnly) {
        pipeline(geometry,mask,{&master0,&master1},{&slave0,&slave1});
        splitOverlap(geometry,mask,{&master0,&master1},{&slave0,&slave1});
        lifetime(geometry,mask,master0,slave0);
        allocationReuse(geometry,mask);
        asynchronousDma(geometry);
        directMeshGeometry();
        allocationPressure();
        partialImportFailure(geometry,mask,master0,slave0);
        parallelAlphaScans();
        packedStatistics();
    }
    if(!model.empty())callbackLifecycle(model,geometry,mask,{&master0,&master1},{&slave0,&slave1});
    std::cout<<"GLES resident images: all synthetic checks passed\n";return 0;
} catch(const std::exception& error) {
    std::cerr<<"GLES resident images failed: "<<error.what()<<'\n';return 1;
}
