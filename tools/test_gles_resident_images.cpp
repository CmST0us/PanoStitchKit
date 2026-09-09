// Manual GLES + Rockchip DMA-heap regression. All images, masks and flows are
// generated here: no OSV, calibration package, NN model or captured fixture.
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/rga_video.hpp"
#include "../src/internal/ai_gpu_overlap.hpp"
#include "../src/internal/gpu_image_processing.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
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
void compareBounds(const DjiWarpedMaskBoundaries& a,const DjiWarpedMaskBoundaries& b) {
    require(a.imageL_last_valid_row.size()==width && a.imageR_first_valid_row.size()==width &&
        b.imageL_last_valid_row.size()==width && b.imageR_first_valid_row.size()==width,"Wrong alpha-boundary width");
    for(unsigned x=0;x<width;++x)
        require(a.imageL_last_valid_row[x]==b.imageL_last_valid_row[x] && a.imageR_first_valid_row[x]==b.imageR_first_valid_row[x],
            "Alpha boundary differs at x="+std::to_string(x)+": expected L/R="+
            std::to_string(a.imageL_last_valid_row[x])+"/"+std::to_string(a.imageR_first_valid_row[x])+
            ", actual="+std::to_string(b.imageL_last_valid_row[x])+"/"+std::to_string(b.imageR_first_valid_row[x]));
}
void expectRejected(const Status& status,const GpuComputeSession& session,const char* name) {
    require(!status && status.code==ErrorCode::invalid_argument,std::string(name)+": expected invalid_argument");
    require(session.state()==GpuComputeSessionState::ready,std::string(name)+": poisoned a usable session");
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
} // namespace

int main() try {
    internal::ScopedGpuImageProcessing fast;
    MappedDma master0(width,fullHeight),slave0(width,fullHeight),master1(width,fullHeight),slave1(width,fullHeight);
    master0.pattern(0,0);slave0.pattern(1,0);master1.pattern(0,1);slave1.pattern(1,1);
    const auto geometry=mesh();const auto mask=masks();
    pipeline(geometry,mask,{&master0,&master1},{&slave0,&slave1});
    lifetime(geometry,mask,master0,slave0);
    allocationReuse(geometry,mask);
    allocationPressure();
    partialImportFailure(geometry,mask,master0,slave0);
    std::cout<<"GLES resident images: all synthetic checks passed\n";return 0;
} catch(const std::exception& error) {
    std::cerr<<"GLES resident images failed: "<<error.what()<<'\n';return 1;
}
