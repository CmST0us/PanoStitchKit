// Generated pixels only. The existing mask + two light passes remain the
// independent reference for the fused collector; no golden data is changed.
#include "../src/internal/edge_light_portable.hpp"
#include "../src/internal/edge_mask_portable.hpp"
#include "../src/internal/gpu_image_processing.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

using namespace panostitchkit;
namespace {
void require(bool value,const std::string& message) {
    if(!value)throw std::runtime_error(message);
}
template<class T>T take(Result<T> result) {
    if(!result)throw std::runtime_error(result.status().message);
    return std::move(result).value();
}
template<class T>void same(const std::vector<T>& expected,const std::vector<T>& actual,const std::string& name) {
    require(expected.size()==actual.size(),name+": size differs");
    if(expected.empty() || !std::memcmp(expected.data(),actual.data(),expected.size()*sizeof(T)))return;
    for(std::size_t i=0;i<expected.size();++i) {
        if(!std::memcmp(&expected[i],&actual[i],sizeof(T)))continue;
        if constexpr(std::is_floating_point_v<T>)if(std::isnan(expected[i]) && std::isnan(actual[i]))continue;
        throw std::runtime_error(name+": differs at element "+std::to_string(i));
    }
}
template<class T,std::size_t N>void same(const std::array<std::vector<T>,N>& a,
    const std::array<std::vector<T>,N>& b,const std::string& name) {
    for(std::size_t i=0;i<N;++i)same(a[i],b[i],name+"["+std::to_string(i)+"]");
}
Image pattern(unsigned width,unsigned height,PixelFormat format,bool padded,unsigned kind,unsigned eye,unsigned frame=0) {
    Image result;result.width=width;result.height=height;result.format=format;
    result.row_stride=width*4+(padded?(eye?29:13):0);
    result.pixels.resize(result.row_stride*height,eye?0x5a:0xa5);
    const unsigned red=format==PixelFormat::bgra8?2:0,blue=2-red;
    for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x) {
        auto* p=result.pixels.data()+y*result.row_stride+x*4;
        const unsigned base=(x*17+y*11+frame*7)%256;
        p[red]=(base+(eye?(x%3==0?20:21):0))%256;
        p[1]=(x*7+y*19+frame*3+(eye && x%5==0?255:0))%256;
        p[blue]=(x*13+y*3+frame*17)%256;
        if(kind==0)p[3]=(x*13+y*17+eye*31+frame)%256; // All alpha bytes, including the validity border.
        else if(kind==1)p[3]=255;
        else if(kind==2)p[3]=(x%3==(eye?0:1))?255:0; // Either eye missing, plus both missing.
        else {
            p[3]=(eye?y>=height/4:y<height-height/4)?255:0;
            if((x+y+frame)%13==0)p[3]=252+(x%4); // 252/253/254/255 around .99.
            if(eye)for(unsigned c=0;c<3;++c)p[c]=255-p[c]; // Mismatched colors despite shared alpha.
        }
    }
    return result;
}
DjiEdgeCompensationFrameInput legacy(ConstImageView first,ConstImageView second,float threshold) {
    const auto mask=take(internal::collectEdgeMaskPortable(first,second,threshold));
    DjiEdgeCompensationFrameInput result;result.columns=mask.columns;
    const ConstImageView images[]={first,second};
    for(unsigned eye=0;eye<2;++eye) {
        auto light=take(internal::collectEdgeLightPortable(images[eye],mask.mask.view(),result.columns[0],result.columns[1],eye));
        result.curves[eye*2]=std::move(light.curves[0]);result.curves[eye*2+1]=std::move(light.curves[1]);
        result.histogram[eye]=std::move(light.histogram);result.light_infos[eye]=std::move(light.infos);
    }
    return result;
}
void sameInput(const DjiEdgeCompensationFrameInput& a,const DjiEdgeCompensationFrameInput& b,const std::string& name) {
    same(a.columns,b.columns,name+" columns");same(a.curves,b.curves,name+" curves");
    same(a.histogram,b.histogram,name+" histogram");same(a.light_infos,b.light_infos,name+" light_infos");
}
void sameHistory(const DjiEdgeCompensationHistory& a,const DjiEdgeCompensationHistory& b,const std::string& name) {
    same(a.y_gains,b.y_gains,name+" y_gains");same(a.histogram,b.histogram,name+" histogram");
    same(a.classes,b.classes,name+" classes");same(a.similarity,b.similarity,name+" similarity");
}
void sameState(const DjiEdgeCompensationFrameState& a,const DjiEdgeCompensationFrameState& b,const std::string& name) {
    same(a.centers,b.centers,name+" centers");same(a.gains,b.gains,name+" gains");
    sameHistory(a.history,b.history,name+" history");require(a.first_frame==b.first_frame,name+" first_frame differs");
}
void sameBlocks(const DjiEdgeCompensationBlocks& a,const DjiEdgeCompensationBlocks& b,const std::string& name) {
    same(a.gains,b.gains,name+" gains");same(a.ends,b.ends,name+" ends");
    same(a.overlap_valid,b.overlap_valid,name+" overlap_valid");same(a.classes,b.classes,name+" classes");
}
void sameFrame(const DjiEdgeCompensationFrame& a,const DjiEdgeCompensationFrame& b) {
    same(a.searched.curves,b.searched.curves,"searched.curves");same(a.searched.peaks,b.searched.peaks,"searched.peaks");
    same(a.searched.boundary.ends,b.searched.boundary.ends,"searched.ends");
    same(a.searched.boundary.centers,b.searched.boundary.centers,"searched.centers");
    same(a.searched.boundary.groups,b.searched.boundary.groups,"searched.groups");
    same(a.searched.areas.overlap_valid,b.searched.areas.overlap_valid,"areas.overlap_valid");
    same(a.searched.areas.classes,b.searched.areas.classes,"areas.classes");
    same(a.searched.areas.previous_classes,b.searched.areas.previous_classes,"areas.previous_classes");
    same(a.searched.areas.mismatch,b.searched.areas.mismatch,"areas.mismatch");
    same(a.gray.histogram,b.gray.histogram,"gray.histogram");same(a.gray.similarity,b.gray.similarity,"gray.similarity");
    same(a.gray.peak_mass,b.gray.peak_mass,"gray.peak_mass");same(a.gray.spread,b.gray.spread,"gray.spread");
    sameBlocks(a.solved.blocks,b.solved.blocks,"solved.blocks");
    same(a.solved.regions.means,b.solved.regions.means,"solved.means");same(a.solved.regions.valid,b.solved.regions.valid,"solved.valid");
    sameBlocks(a.postprocessed.blocks,b.postprocessed.blocks,"postprocessed.blocks");
    sameHistory(a.postprocessed.history,b.postprocessed.history,"postprocessed.history");
    same(a.postprocessed.columns.expanded,b.postprocessed.columns.expanded,"postprocessed.expanded");
    same(a.postprocessed.columns.filtered,b.postprocessed.columns.filtered,"postprocessed.filtered");
    same(a.postprocessed.columns.gains,b.postprocessed.columns.gains,"postprocessed.gains");
    sameState(a.next,b.next,"next");
}
unsigned collectorCases() {
    unsigned count=0;
    for(bool fast:{false,true})for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8})for(bool padded:{false,true})
        for(unsigned width:{32u,65u,128u,1919u,1920u})for(unsigned height:{1u,7u,64u,146u})
        for(unsigned kind=0;kind<4;++kind)for(float threshold:{0.f,.08f,1.f}) {
            internal::useFastGpuImageProcessing=fast;
            auto first=pattern(width,height,format,padded,kind,0),second=pattern(width,height,format,padded,kind,1);
            const auto a=first.pixels,b=second.pixels;
            const auto name="fast="+std::to_string(fast)+" format="+std::to_string(int(format))+
                " width="+std::to_string(width)+" height="+std::to_string(height)+" padded="+std::to_string(padded)+
                " pattern="+std::to_string(kind)+" threshold="+std::to_string(threshold);
            auto expected=legacy(first.view(),second.view(),threshold);
            auto actual=take(internal::collectEdgeFrameInputPortable(first.view(),second.view(),threshold));
            sameInput(expected,actual,name);
            require(a==first.pixels && b==second.pixels,name+": modified input pixels/padding");++count;
        }
    return count;
}
unsigned frameCases() {
    unsigned count=0;
    for(bool fast:{false,true})for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8}) {
        internal::useFastGpuImageProcessing=fast;
        auto initialized=take(initializeDjiEdgeCompensation(1920,146));
        auto referenceState=initialized.state,actualState=initialized.state;
        for(unsigned frame=0;frame<4;++frame) {
            auto first=pattern(1920,146,format,true,frame%2?3:1,0,frame);
            auto second=pattern(1920,146,format,true,frame%2?3:1,1,frame);
            const auto before=actualState;
            auto expected=take(analyzeDjiEdgeCompensationFrame(legacy(first.view(),second.view(),.08f),referenceState,initialized.options));
            auto actual=take(internal::analyzeEdgeImagesPortable(first.view(),second.view(),actualState,initialized.options,.08f));
            sameFrame(expected,actual);sameState(before,actualState,"caller state after valid analysis");
            referenceState=std::move(expected.next);actualState=std::move(actual.next);++count;
        }
        auto first=pattern(1920,146,format,true,1,0),second=pattern(1920,146,format,true,1,1);
        const auto before=actualState;auto invalid=initialized.options;++invalid.height;
        require(!internal::analyzeEdgeImagesPortable(first.view(),second.view(),actualState,invalid,.08f),"Accepted wrong analyzer height");
        sameState(before,actualState,"caller state after invalid analysis");
    }
    return count;
}
unsigned invalidCases() {
    auto first=pattern(32,7,PixelFormat::rgba8,true,1,0),second=pattern(32,7,PixelFormat::rgba8,true,1,1);
    unsigned count=0;
    auto rejected=[&](ConstImageView a,ConstImageView b,float threshold) {
        const auto result=internal::collectEdgeFrameInputPortable(a,b,threshold);
        require(!result && result.status().code==ErrorCode::invalid_argument,"Invalid collector arguments were not rejected");++count;
    };
    rejected({},second.view(),.08f);rejected(first.view(),{},.08f);
    for(float threshold:{-.01f,1.01f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})
        rejected(first.view(),second.view(),threshold);
    auto wrong=second.view();wrong.width=31;rejected(first.view(),wrong,.08f);
    wrong=second.view();wrong.height=6;rejected(first.view(),wrong,.08f);
    wrong=second.view();wrong.row_stride=32*4-1;rejected(first.view(),wrong,.08f);
    wrong=second.view();wrong.format=PixelFormat::bgra8;rejected(first.view(),wrong,.08f);
    auto rgb=take(Image::allocate(32,7,PixelFormat::rgb8));rejected(rgb.view(),rgb.view(),.08f);
    for(unsigned width:{31u,1921u}) {
        auto image=pattern(width,7,PixelFormat::rgba8,false,1,0);rejected(image.view(),image.view(),.08f);
    }
    auto tall=pattern(32,16385,PixelFormat::rgba8,false,1,0);rejected(tall.view(),tall.view(),.08f);
    return count;
}
void benchmark() {
    internal::ScopedGpuImageProcessing fast;
    std::uint64_t checksum=0;
    for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8})for(unsigned kind:{1u,3u}) {
        auto first=pattern(1920,146,format,true,kind,0),second=pattern(1920,146,format,true,kind,1);
        sameInput(legacy(first.view(),second.view(),.08f),
            take(internal::collectEdgeFrameInputPortable(first.view(),second.view(),.08f)),"benchmark preflight");
        std::array<std::vector<double>,2> times;
        for(unsigned round=0;round<12;++round)for(unsigned order=0;order<2;++order) {
            const unsigned fused=(round+order)%2;
            const auto start=std::chrono::steady_clock::now();
            auto result=fused?take(internal::collectEdgeFrameInputPortable(first.view(),second.view(),.08f)):
                legacy(first.view(),second.view(),.08f);
            const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(round>=2)times[fused].push_back(elapsed);
            checksum+=std::uint64_t(result.columns[0][960])+std::uint64_t(result.histogram[1][9]);
        }
        std::array<double,2> medians;
        for(unsigned fused=0;fused<2;++fused) {
            std::sort(times[fused].begin(),times[fused].end());
            medians[fused]=(times[fused][4]+times[fused][5])*.5;
        }
        std::cout<<"format="<<(format==PixelFormat::rgba8?"rgba":"bgra")
            <<" alpha="<<(kind==1?"valid":"boundary")<<" width=1920 height=146 samples=10"
            <<" legacy_median_ms="<<medians[0]<<" fused_median_ms="<<medians[1]
            <<" ratio="<<medians[1]/medians[0]<<'\n';
    }
    std::cout<<"benchmark_checksum="<<checksum<<'\n';
}
} // namespace
int main(int argc,char** argv) try {
    if(argc==2 && std::string(argv[1])=="--benchmark"){benchmark();return 0;}
    require(argc==1,"Usage: test_edge_frame_input_portable [--benchmark]");
    const auto collected=collectorCases(),frames=frameCases(),invalid=invalidCases();
    std::cout<<"edge_frame_input_cases="<<collected<<" temporal_frame_cases="<<frames<<" invalid_cases="<<invalid<<'\n';
    return 0;
} catch(const std::exception& error) {
    std::cerr<<"edge frame input regression failed: "<<error.what()<<'\n';return 1;
}
