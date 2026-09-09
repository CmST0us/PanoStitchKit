// Self-contained mathematical inputs; no native fixtures or reference hashes.
#include "../src/internal/compensated_blend_portable.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char** argv)try{
 using namespace panostitchkit;bool metal=argc==3&&std::string(argv[2])=="--metal";
 if(argc!=2&&!metal)throw std::runtime_error("Pass NEW_OUTPUT [--metal]");
#ifndef __APPLE__
 if(metal)throw std::runtime_error("Metal reference is local-only");
#endif
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");std::ofstream out(argv[1],std::ios::binary);if(!out)throw std::runtime_error("Cannot create output");
 unsigned shapes[][2]={{53,1},{33,17},{257,129},{1920,384},{16384,65},{33,16384}};unsigned cases=0;std::size_t bytes=0;
 for(auto& shape:shapes)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  Image a;a.width=shape[0];a.height=shape[1];a.row_stride=a.width*4+20;a.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;a.pixels.resize(a.row_stride*a.height,0xa5);Image b=a;
  std::uint32_t random=0x5179adf3u+trial;auto next=[&]{random^=random<<13;random^=random>>17;random^=random<<5;return random;};
  for(auto* image:{&a,&b})for(unsigned y=0;y<a.height;++y)for(unsigned x=0;x<a.width*4;++x)image->pixels[y*a.row_stride+x]=next()&255;
  DjiWarpedMaskBoundaries bounds;bounds.imageL_last_valid_row.resize(a.width);bounds.imageR_first_valid_row.resize(a.width);std::vector<std::int32_t> seam(a.width);
  for(unsigned x=0;x<a.width;++x){bounds.imageL_last_valid_row[x]=trial==0?a.height-1:next()%a.height;bounds.imageR_first_valid_row[x]=trial==0?0:trial==1?a.height:next()%(a.height+1);seam[x]=next()%a.height;}
  DjiAiCompensation cp;for(unsigned eye=0;eye<2;++eye){cp.vertical_alpha[eye].resize(a.height);cp.horizontal_factors[eye].resize(a.width*4,1.f);cp.edge_gains[eye].resize(a.width*3);
   for(unsigned y=0;y<a.height;++y)cp.vertical_alpha[eye][y]=float(y)/a.height;
   for(unsigned x=0;x<a.width;++x)for(unsigned k=0;k<3;++k){cp.horizontal_factors[eye][x*4+k]=.7f+float((x+k+trial)%7)*.1f;cp.edge_gains[eye][x*3+k]=float(int((x+k+eye)%11)-5)*.01f;}}
  if(cases==0){auto bad=seam;bad[0]=a.height;auto invalid=internal::blendCompensatedPortable(a.view(),b.view(),bounds,bad,cp,1);if(invalid||invalid.status().code!=ErrorCode::out_of_bounds)throw std::runtime_error("Invalid seam accepted");if(internal::blendCompensatedPortable({},b.view(),bounds,seam,cp,trial%2+1))throw std::runtime_error("Empty image accepted");}
  auto oldA=a.pixels,oldB=b.pixels;
#ifdef __APPLE__
  auto r=internal::blendCompensatedPortable(a.view(),b.view(),bounds,seam,cp,trial%2+1);
#else
  auto r=blendDjiAiCompensatedImages(a.view(),b.view(),bounds,seam,cp,trial%2+1);
#endif
  if(!r)throw std::runtime_error(r.status().message);
#ifdef __APPLE__
  if(metal){auto ref=blendDjiAiCompensatedImages(a.view(),b.view(),bounds,seam,cp,trial%2+1);if(!ref)throw std::runtime_error(ref.status().message);
   if(r.value().pixels!=ref.value().pixels){std::size_t diff=0;for(unsigned i=0;i<r.value().pixels.size();++i)diff+=r.value().pixels[i]!=ref.value().pixels[i];throw std::runtime_error("Metal mismatch case="+std::to_string(cases)+" bytes="+std::to_string(diff));}r=std::move(ref);}
#endif
  if(oldA!=a.pixels||oldB!=b.pixels)throw std::runtime_error("Input/padding changed");out.write(reinterpret_cast<const char*>(r.value().pixels.data()),r.value().pixels.size());bytes+=r.value().pixels.size();++cases;
 }
 out.close();if(!out)throw std::runtime_error("Write failed");std::cout<<"cases="<<cases<<" bytes="<<bytes<<" passed=1"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
