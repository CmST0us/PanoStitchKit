// Local-only replay of hash-gated source coordinates. Never an SDK backend.
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
#include "../src/internal/metal_float_sampler.hpp"
#include "../src/internal/metal_reciprocal.hpp"
#include <fstream>
#include <filesystem>
#include <iostream>
#include <cmath>
#include <stdexcept>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 if(argc!=3&&argc!=4&&argc!=5)throw std::runtime_error("Pass local coordinate directory and native image directory");
 if(argc>=4&&std::string(argv[3])!="--raster"&&std::string(argv[3])!="--ideal")throw std::runtime_error("Unknown replay mode");
 const bool replayRaster=argc>=4,ideal=argc>=4&&std::string(argv[3])=="--ideal";
 std::size_t differences[2]={},passed[2]={},total=0,boardDifferences=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];std::vector<float> uv(w*h*4);
  std::ifstream trace(std::filesystem::path(argv[1])/(std::to_string(shape)+"-"+std::to_string(trial)+"-source.f32le"),std::ios::binary);
  if(!trace.read(reinterpret_cast<char*>(uv.data()),uv.size()*4)||trace.peek()!=EOF)throw std::runtime_error("Invalid coordinates");
  if(replayRaster){
   std::vector<float> raster(w*h*4);std::ifstream f(std::filesystem::path(argv[1])/(std::to_string(shape)+"-"+std::to_string(trial)+".f32le"),std::ios::binary);
   if(!f.read(reinterpret_cast<char*>(raster.data()),raster.size()*4)||f.peek()!=EOF)throw std::runtime_error("Invalid raster trace");
   auto flow=ai_warp_fixture::flow(trial);auto thresholds=ai_warp_fixture::threshold(w,trial);
   float iw=internal::metalFastReciprocal(float(w)),ih=internal::metalFastReciprocal(float(h));float scales[]={trial==3?-7.f:float(w)/480.f,trial==3?9.f:float(h)/48.f};
   if(ideal)for(unsigned i=0;i<w*h;++i){raster[i*4]=(float(i%w)+.5f)*iw;raster[i*4+1]=(float(i/w)+.5f)*ih;}
   for(unsigned i=0;i<w*h;++i){float u=raster[i*4],v=raster[i*4+1],px=std::fma(u,float(flow.width),-.5f),py=std::fma(v,float(flow.height),-.5f);
    int x=int(std::floor(px)),y=int(std::floor(py));unsigned fx=unsigned(std::floor((px-x)*256.f+.5f)),fy=unsigned(std::floor((py-y)*256.f+.5f));float displacement[2];
    for(unsigned c=0;c<2;++c){auto at=[&](int xx,int yy){return flow.values[std::clamp(yy,0,int(flow.height)-1)*flow.row_stride+std::clamp(xx,0,int(flow.width)-1)*2+c];};
     if(!internal::sampleMetalFloatInteger({at(x,y),at(x+1,y),at(x,y+1),at(x+1,y+1)},fx,fy,displacement[c]))throw std::runtime_error("Flow sampler domain rejected");displacement[c]*=scales[c];}
    float t=thresholds[i%w];
    for(unsigned eye=0;eye<2;++eye){float cy=eye?std::fma(float(h),v,std::max(displacement[1],-t)*(1.f-v)):(float(h)+std::min(-displacement[1],t))*v;
     uv[i*4+eye*2]=uv[i*4+eye*2+1]=-1000;
     if(!(cy<0||cy>h)){float cx=std::fma(float(w),u,eye?displacement[0]*(1.f-v):-displacement[0]*v);cx+=cx>w?1.f-float(w):0.f;uv[i*4+eye*2]=cx*iw;uv[i*4+eye*2+1]=std::clamp(cy,0.f,float(h))*ih;}
    }
   }
  }
  for(unsigned eye=0;eye<2;++eye){auto input=ai_temporal_fixture::image(w,h,eye,trial,fmt?PixelFormat::bgra8:PixelFormat::rgba8);
   Image ref;ref.pixels.resize(w*h*4);auto name=std::to_string(shape)+"-"+std::to_string(fmt)+"-"+std::to_string(trial)+"-"+std::to_string(eye)+".rgba";
   std::ifstream file(std::filesystem::path(argv[2])/name,std::ios::binary);if(!file.read(reinterpret_cast<char*>(ref.pixels.data()),ref.pixels.size())||file.peek()!=EOF||ai_warp_fixture::hash(ref)!=ai_warp_fixture::hashes[shape][fmt][trial][eye])throw std::runtime_error("Invalid native reference");
   std::vector<unsigned char> board;if(argc==5){board.resize(ref.pixels.size());std::ifstream bf(std::filesystem::path(argv[4])/name,std::ios::binary);if(!bf.read(reinterpret_cast<char*>(board.data()),board.size())||bf.peek()!=EOF)throw std::runtime_error("Invalid board output");}
   for(unsigned mode=0;mode<2;++mode){std::size_t diff=0;
    for(unsigned i=0;i<w*h;++i){float u=uv[i*4+eye*2],v=uv[i*4+eye*2+1];unsigned char values[4]={};
     if(u!=-1000){float px=mode?std::fma(u,float(w),-.5f):u*float(w)-.5f,py=mode?std::fma(v,float(h),-.5f):v*float(h)-.5f;
      int x=int(std::floor(px)),y=int(std::floor(py));unsigned fx=unsigned(std::floor((px-float(x))*256.f+.5f)),fy=unsigned(std::floor((py-float(y))*256.f+.5f));
      auto at=[&](int xx,int yy,unsigned c){return unsigned(input.pixels[std::clamp(yy,0,int(h)-1)*input.row_stride+std::clamp(xx,0,int(w)-1)*4+c]);};
      for(unsigned c=0;c<4;++c){unsigned sum=(at(x,y,c)*(256-fx)+at(x+1,y,c)*fx)*(256-fy)+(at(x,y+1,c)*(256-fx)+at(x+1,y+1,c)*fx)*fy;
       float sample=float((sum+2048)>>12)/4080.f;double scaled=double(sample)*255.;unsigned n=unsigned(scaled);double fraction=scaled-n;values[c]=static_cast<unsigned char>(n+(fraction>.5||(fraction==.5&&(n&1))));}
     }
     for(unsigned c=0;c<4;++c){diff+=values[c]!=ref.pixels[i*4+c];if(mode==0&&!board.empty())boardDifferences+=values[c]!=board[i*4+c];}
    }
    differences[mode]+=diff;passed[mode]+=diff==0;if(diff)std::cout<<name<<" mode="<<mode<<" differences="<<diff<<std::endl;
   }
   ++total;
  }
 }
 for(unsigned mode=0;mode<2;++mode)std::cout<<"mode="<<mode<<" matching="<<passed[mode]<<'/'<<total<<" differences="<<differences[mode]<<std::endl;
 if(argc==5)std::cout<<"board_replay_differences="<<boardDifferences<<std::endl;
 return differences[0]&&differences[1]?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
