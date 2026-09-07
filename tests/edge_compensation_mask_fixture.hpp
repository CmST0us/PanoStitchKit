#pragma once
#include "panostitchkit/edge_compensation.hpp"
#include "compensation_histogram_fixture.hpp"
namespace edge_compensation_mask_fixture {
inline constexpr unsigned widths[]={64,65,257,960,1920},heights[]={1,31,96,129,384};
inline panostitchkit::Image input(unsigned shape,unsigned eye,unsigned trial,unsigned format){auto pf=format?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;auto im=ai_temporal_fixture::image(widths[shape],heights[shape],eye,trial,pf);constexpr unsigned char alphas[]={0,127,251,252,253,254,255};
 for(unsigned y=0;y<im.height;++y)for(unsigned x=0;x<im.width;++x){auto* p=&im.pixels[y*im.row_stride+x*4];p[3]=trial==0?255:alphas[(x+y+eye+trial)%7];if(trial==2)for(unsigned c=0;c<3;++c)p[c]=128;}
 return im;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationMaskStatistics& r){std::uint64_t h=14695981039346656037ULL;for(auto b:r.mask.pixels)h=(h^b)*1099511628211ULL;for(const auto& v:r.columns)for(auto u:v)for(unsigned j=0;j<4;++j)h=(h^((std::uint32_t(u)>>(j*8))&255))*1099511628211ULL;return h;}
}
