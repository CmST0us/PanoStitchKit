#pragma once
#include "compensation_images_fixture.hpp"
#include "edge_compensation_images_fixture.hpp"
namespace ai_compensation_analysis_fixture {
inline constexpr unsigned widths[]={257,960,2048},heights[]={97,129,257},dsp_widths[]={64,257,1920},dsp_heights[]={31,64,128};
struct Input {
 panostitchkit::Image first,second;
 panostitchkit::DjiCompensationImageState ordinary;
 panostitchkit::DjiEdgeCompensationFrameState edge;
 panostitchkit::DjiCompensationImageOptions ordinary_options;
 panostitchkit::DjiEdgeCompensationFrameOptions edge_options;
 unsigned roi,dsp_width;
};
inline Input input(unsigned sequence,unsigned frame){
 using namespace panostitchkit;Input a;unsigned shape=sequence%3,w=widths[shape],h=heights[shape];a.dsp_width=dsp_widths[shape];a.roi=h-unsigned(3+shape*8);auto format=sequence/3?PixelFormat::bgra8:PixelFormat::rgba8;
 a.first=ai_temporal_fixture::image(w,h,0,frame,format);a.second=ai_temporal_fixture::image(w,h,1,frame,format);
 for(unsigned eye=0;eye<2;++eye){auto& im=eye?a.second:a.first;for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){auto p=&im.pixels[y*im.row_stride+x*4];p[3]=(eye?y>=h/10:y<h-h/10)?255:0;for(unsigned c=0;c<3;++c){int v=35+int((x/3+frame*3+c*19)%175);if(eye)v+=int(y*20/h)-10;p[c]=static_cast<unsigned char>(v);}if(frame==3&&(x+y)%13==0)p[3]=252;}}
 auto ordinary=compensation_images_fixture::input(4,0);a.ordinary=ordinary.state;a.ordinary_options=ordinary.options;a.ordinary_options.block_width=a.dsp_width/64;a.ordinary_options.render_width=w;
 a.edge=edge_compensation_images_fixture::initial(0);a.edge_options=edge_compensation_images_fixture::options(0);a.edge_options.height=dsp_heights[shape];a.edge_options.block_width=a.dsp_width/64;a.edge_options.render_width=w;a.edge_options.preceding_overlap=sequence%2;a.edge_options.solver.disable_brightness_boost=sequence%2;
 for(unsigned i=0;i<64;++i)a.ordinary.centers[i]=a.edge.centers[i]=int(i*(a.dsp_width/64)+(a.dsp_width/64)/2);
 return a;
}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiAiCompensationAnalyzedSeams& a){
 auto out=compensation_frame_fixture::words(a.ordinary.frame);for(auto n:a.ordinary.state.centers)out.push_back(std::uint32_t(n));out.push_back(a.ordinary.state.first_frame);
 auto edge=edge_compensation_frame_fixture::words(a.edge);out.insert(out.end(),edge.begin(),edge.end());return out;
}
inline std::uint64_t hash(const panostitchkit::DjiAiCompensationAnalyzedSeams& a){std::uint64_t h=14695981039346656037ULL;for(auto x:words(a))for(unsigned j=0;j<4;++j)h=(h^((x>>(j*8))&255))*1099511628211ULL;return h;}
}
