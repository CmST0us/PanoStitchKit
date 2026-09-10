#pragma once
#include "edge_compensation_frame_fixture.hpp"
#include "pis_flow_ai_temporal_fixture.hpp"
namespace edge_compensation_images_fixture {
inline constexpr unsigned widths[]={64,257,960,1920},heights[]={31,129,384,384};
inline panostitchkit::Image image(unsigned sequence,unsigned frame,unsigned eye){using namespace panostitchkit;unsigned shape=sequence%4,w=widths[shape],h=heights[shape];auto im=ai_temporal_fixture::image(w,h,eye,frame,sequence/4?PixelFormat::bgra8:PixelFormat::rgba8);
 for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){auto* p=&im.pixels[y*im.row_stride+x*4];bool valid=eye?y>=h/10:y<h-h/10;p[3]=valid?255:0;for(unsigned c=0;c<3;++c){int b=35+int((x*7+frame*3+c*19)%175);if(eye)b+=int(y*20/h)-10;p[c]=static_cast<unsigned char>(b);}if(frame==3&&(x+y)%13==0)p[3]=252;}
 return im;}
inline panostitchkit::DjiEdgeCompensationFrameOptions options(unsigned sequence){panostitchkit::DjiEdgeCompensationFrameOptions o;o.height=heights[sequence%4];o.block_width=widths[sequence%4]/64;o.render_width=sequence%2?3840:257;o.curve_alpha=.98f;o.preceding_overlap=sequence%2;return o;}
inline panostitchkit::DjiEdgeCompensationFrameState initial(unsigned sequence){panostitchkit::DjiEdgeCompensationFrameState s;unsigned w=widths[sequence%4];s.centers.resize(64);for(unsigned b=0;b<64;++b)s.centers[b]=(b*w/64+(b+1)*w/64)/2;for(auto& g:s.gains)g.assign(64,0);for(auto& g:s.history.y_gains)g.assign(64,0);for(auto& h:s.history.histogram)h.assign(1024,0);s.history.similarity.assign(64,0);s.history.classes.assign(64,1);return s;}
}
