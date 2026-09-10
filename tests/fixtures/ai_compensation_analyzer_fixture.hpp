#pragma once
#include "ai_compensation_analysis_fixture.hpp"
namespace ai_compensation_analyzer_fixture {
inline constexpr unsigned shapes[][2]={{257,33},{960,128},{2048,257},{3840,384},{7680,768},{8192,1024}};
inline panostitchkit::Image image(unsigned sequence,unsigned frame,unsigned eye){
 using namespace panostitchkit;const auto& shape=shapes[sequence%6];unsigned w=shape[0],h=shape[1];
 auto out=ai_temporal_fixture::image(w,h,eye,frame,sequence/6?PixelFormat::bgra8:PixelFormat::rgba8);
 for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){auto* p=&out.pixels[y*out.row_stride+x*4];p[3]=(eye?y>=h/10:y<h-h/10)?255:0;for(unsigned c=0;c<3;++c){int v=35+int((x/3+frame*3+c*19)%175);if(eye)v+=int(y*20/h)-10;p[c]=static_cast<unsigned char>(v);}if(frame==3&&(x+y)%13==0)p[3]=252;}
 return out;
}
}
