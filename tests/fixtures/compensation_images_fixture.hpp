#pragma once
#include "compensation_color_fixture.hpp"
#include "compensation_frame_fixture.hpp"
namespace compensation_images_fixture {
struct Input {
 panostitchkit::Image first,second;
 panostitchkit::DjiCompensationImageState state;
 panostitchkit::DjiCompensationImageOptions options;
};
inline Input input(unsigned shape,unsigned trial){
 Input in;
 if(shape<4){auto images=compensation_color_fixture::input(4+shape/2,shape%2,trial+2);in.first=std::move(images.first);in.second=std::move(images.second);}
 else{auto format=shape%2?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;in.first=compensation_histogram_fixture::input(1920,128,0,trial+2,format);in.second=compensation_histogram_fixture::input(1920,128,1,trial+2,format);}
 auto width=in.first.width;unsigned n=64,bw=unsigned(width/n);in.options={bw,width*2,0.6f,0.15f,0.98f,2.0f,true};
 in.state.centers.resize(n);in.state.history.gains.classes.assign(n,1);in.state.history.similarity.assign(n,0);
 for(unsigned i=0;i<n;++i)in.state.centers[i]=int(i*bw+bw/2);
 for(auto& v:in.state.history.gains.values)v.assign(n,0);
 for(unsigned eye=0;eye<2;++eye){in.state.current_means[eye].assign(n,0);in.state.history.means[eye].assign(n,0);in.state.history.normalized_histogram[eye].assign(n*24,0);}
 return in;
}
}
