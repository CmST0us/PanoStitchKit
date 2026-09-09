#include "../src/internal/compensation_correct_portable.hpp"
#include <iostream>
#include <stdexcept>
namespace panostitchkit::internal { std::array<std::vector<float>,2> correctionFloatReference(ConstImageView,ConstImageView,const DjiAiCompensation&,int); }
int main(int argc,char**)try{
 using namespace panostitchkit;unsigned cases=0,failed=0,stageFailures=0;std::size_t differences=0;
 const std::vector<std::array<unsigned,2>> shapes=argc>1?std::vector<std::array<unsigned,2>>{{53,1},{1,2},{17,31},{53,2},{1024,39},{1024,40},{8192,129},{16384,65},{33,16384}}:std::vector<std::array<unsigned,2>>{{32,17},{257,129},{960,197},{1920,384}};
 for(auto& shape:shapes)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<3;++trial){
  Image a;a.width=shape[0];a.height=shape[1];a.row_stride=a.width*4+12;a.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;a.pixels.resize(a.row_stride*a.height,0xa5);Image b=a;
  std::uint32_t random=0x5137bd92u+trial;
  for(auto* im:{&a,&b})for(unsigned y=0;y<im->height;++y)for(unsigned x=0;x<im->width;++x){auto* p=im->pixels.data()+y*im->row_stride+x*4;
   for(unsigned k=0;k<3;++k){random^=random<<13;random^=random>>17;random^=random<<5;p[k]=random&255;}p[3]=trial==0?255:250+(x+y)%6;}
  DjiAiCompensation c;for(unsigned eye=0;eye<2;++eye){c.vertical_alpha[eye].resize(a.height);c.horizontal_factors[eye].resize(a.width*4,1);c.edge_gains[eye].resize(a.width*3);
   for(unsigned y=0;y<a.height;++y)c.vertical_alpha[eye][y]=trial==0?0:float(y)/a.height;
   for(unsigned x=0;x<a.width;++x)for(unsigned k=0;k<3;++k){c.horizontal_factors[eye][x*4+k]=trial==2?.7f+float((x+k)%7)*.1f:1.f;c.edge_gains[eye][x*3+k]=trial?float(int((x+k+eye)%11)-5)*.01f:0;}}
  std::array<std::vector<float>,2> floats;auto metal=internal::correctionFloatReference(a.view(),b.view(),c,0);auto sampled=internal::correctionFloatReference(a.view(),b.view(),c,1);
  auto r=internal::correctCompensationPortable(a.view(),b.view(),c,1,&floats),ref=correctDjiAiSeamImages(a.view(),b.view(),c,1);
  if(!r||!ref)throw std::runtime_error(!r?r.status().message:ref.status().message);
  std::array<std::vector<float>,2> cpuMix;internal::correctCompensationPortable(a.view(),b.view(),c,1,&cpuMix,2);auto gpuMix=internal::correctionFloatReference(a.view(),b.view(),c,2);
  unsigned mixDiff=0,weightDiff=0;for(unsigned eye=0;eye<2;++eye)for(unsigned i=0;i<cpuMix[eye].size();++i)if(cpuMix[eye][i]!=gpuMix[eye][i]){if(i%4==3){if(weightDiff<2)std::cout<<"weight_eye="<<eye<<" row="<<(i/4)/a.width<<" cpu="<<std::hexfloat<<cpuMix[eye][i]<<" gpu="<<gpuMix[eye][i]<<std::defaultfloat<<std::endl;++weightDiff;}else ++mixDiff;}
  std::cout<<"mix_diff="<<mixDiff<<" weight_diff="<<weightDiff<<std::endl;
  std::size_t sampleDiff=0;Image* inputs[]={&a,&b};for(unsigned eye=0;eye<2;++eye)for(unsigned y=0;y<a.height;++y)for(unsigned x=0;x<a.width;++x)for(unsigned k=0;k<4;++k){float cpu=float(inputs[eye]->pixels[y*a.row_stride+x*4+(fmt&&k<3?2-k:k)])/255.f;float gpu=sampled[eye][(y*a.width+x)*4+k];if(cpu!=gpu){if(sampleDiff<1)std::cout<<"sample_cpu="<<std::hexfloat<<cpu<<" sample_gpu="<<gpu<<std::defaultfloat<<std::endl;++sampleDiff;}}
  std::cout<<"sample_differences="<<sampleDiff<<std::endl;
  stageFailures+=sampleDiff!=0||mixDiff!=0||weightDiff!=0;
  std::size_t diff=0;for(unsigned eye=0;eye<2;++eye)for(std::size_t i=0;i<r.value()[eye].pixels.size();++i)if(r.value()[eye].pixels[i]!=ref.value()[eye].pixels[i]){if(diff<3)std::cout<<"eye="<<eye<<" x="<<(i/4)%a.width<<" y="<<(i/4)/a.width<<" c="<<i%4<<" actual="<<unsigned(r.value()[eye].pixels[i])<<" expected="<<unsigned(ref.value()[eye].pixels[i])<<" cpu_float="<<std::hexfloat<<floats[eye][(i/4)*4+(fmt&&i%4<3?2-i%4:i%4)]<<" metal_float="<<metal[eye][(i/4)*4+(fmt&&i%4<3?2-i%4:i%4)]<<std::defaultfloat<<std::endl;++diff;}
  std::cout<<"case="<<cases<<" width="<<a.width<<" trial="<<trial<<" differences="<<diff<<std::endl;differences+=diff;failed+=diff!=0;++cases;
 }
 std::cout<<"cases="<<cases<<" failed="<<failed<<" stage_failures="<<stageFailures<<" byte_differences="<<differences<<std::endl;return failed||stageFailures?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
