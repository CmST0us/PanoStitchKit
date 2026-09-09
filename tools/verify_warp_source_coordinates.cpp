// Local-only arithmetic check driven by hash-gated intermediate records.
#include "../tests/ai_warp_fixture.hpp"
#include "../src/internal/metal_reciprocal.hpp"
#include <fstream>
#include <iostream>
#include <filesystem>
#include <cmath>
#include <cstring>
#include <stdexcept>
int main(int argc,char** argv)try{
 if(argc!=2)throw std::runtime_error("Pass local coordinate directory");
 std::size_t total=0,differences=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];auto threshold=ai_warp_fixture::threshold(w,trial);
  auto read=[&](const std::string& suffix){std::vector<float> v(w*h*4);std::ifstream f(std::filesystem::path(argv[1])/(std::to_string(shape)+"-"+std::to_string(trial)+suffix+".f32le"),std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),v.size()*4)||f.peek()!=EOF)throw std::runtime_error("Invalid trace");return v;};
  auto raster=read(""),source=read("-source");float iw=panostitchkit::internal::metalFastReciprocal(float(w)),ih=panostitchkit::internal::metalFastReciprocal(float(h));std::size_t diff[4]={};
  for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){unsigned at=(y*w+x)*4;float u=raster[at],v=raster[at+1],fx=raster[at+2],fy=raster[at+3];
   for(unsigned eye=0;eye<2;++eye){float cy=eye?std::fma(float(h),v,std::max(fy,-threshold[x])*(1.f-v)):(float(h)+std::min(-fy,threshold[x]))*v;
    float candidate[2]={-1000,-1000};if(!(cy<0||cy>float(h))){float cx=eye?std::fma(float(w),u,fx*(1.f-v)):std::fma(float(w),u,-fx*v);cx+=cx>float(w)?1.f-float(w):0.f;
     candidate[0]=cx*iw;candidate[1]=std::clamp(cy,0.f,float(h))*ih;}
    for(unsigned c=0;c<2;++c){++total;if(std::memcmp(&candidate[c],&source[at+eye*2+c],4)){++diff[eye*2+c];++differences;}}
   }
  }
  std::cout<<"shape="<<shape<<" trial="<<trial<<" diff="<<diff[0]<<','<<diff[1]<<','<<diff[2]<<','<<diff[3]<<std::endl;
 }
 std::cout<<"components="<<total<<" differences="<<differences<<std::endl;return differences?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
