#include "../src/internal/edge_light_portable.hpp"
#include "../tests/edge_compensation_light_fixture.hpp"
#include "../tests/edge_compensation_light_golden.hpp"
#include "../tests/edge_compensation_images_fixture.hpp"
#include "../tests/edge_compensation_images_golden.hpp"
#include <iostream>
#include <stdexcept>
int main()try{
 using namespace panostitchkit;using namespace edge_compensation_light_fixture;
 unsigned passed=0,failed=0;
 for(unsigned seq=0;seq<8;++seq){auto state=edge_compensation_images_fixture::initial(seq);
  for(unsigned frame=0;frame<4;++frame){auto a=edge_compensation_images_fixture::image(seq,frame,0),b=edge_compensation_images_fixture::image(seq,frame,1);
   auto r=internal::analyzeEdgeImagesPortable(a.view(),b.view(),state,edge_compensation_images_fixture::options(seq),.08f);
   if(!r)throw std::runtime_error(r.status().message);
   if(edge_compensation_frame_fixture::hash(r.value())!=edge_compensation_images_fixture::hashes[seq][frame])throw std::runtime_error("Edge image chain mismatch");
   state=std::move(r.value().next);
  }
 }
 std::cout<<"image_chain_frames=32 passed=1"<<std::endl;
 for(unsigned s=0;s<6;++s)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial)for(unsigned eye=0;eye<2;++eye){
  auto a=input(s,eye,trial,fmt);auto original=a;auto r=internal::collectEdgeLightPortable(a.image.view(),a.mask.view(),a.left,a.right,eye);
  if(!r)throw std::runtime_error(r.status().message);
  if(a.image.pixels!=original.image.pixels||a.mask.pixels!=original.mask.pixels||a.left!=original.left||a.right!=original.right)throw std::runtime_error("Input/padding changed");
  if(hash(r.value())==hashes[s][fmt][trial][eye]){++passed;continue;}
  ++failed;std::cout<<"shape="<<s<<" fmt="<<fmt<<" trial="<<trial<<" eye="<<eye<<std::endl;
#ifdef __APPLE__
  auto ref=collectDjiEdgeCompensationLightStatistics(a.image.view(),a.mask.view(),a.left,a.right,eye);
  if(!ref)throw std::runtime_error(ref.status().message);
  unsigned curves=0,infos=0,hist=0;
  for(unsigned x=0;x<a.image.width;++x)curves+=std::memcmp(&r.value().curves[0][x],&ref.value().curves[0][x],4)!=0;
  for(unsigned i=0;i<r.value().infos.size();++i)infos+=r.value().infos[i]!=ref.value().infos[i];
  for(unsigned i=0;i<1024;++i)hist+=r.value().histogram[i]!=ref.value().histogram[i];
  std::cout<<"curves="<<curves<<" infos="<<infos<<" hist="<<hist<<std::endl;
#endif
 }
 {
  auto a=input(2,0,0,0);
  auto reject=[&](ConstImageView image,ConstImageView mask,const std::vector<std::int32_t>& left,int eye){
   auto r=internal::collectEdgeLightPortable(image,mask,left,a.right,eye);
   if(r||r.status().code!=ErrorCode::invalid_argument)throw std::runtime_error("Invalid light input accepted");};
  reject({},a.mask.view(),a.left,0);reject(a.image.view(),{},a.left,0);
  reject(a.image.view(),a.mask.view(),{},0);reject(a.image.view(),a.mask.view(),a.left,2);
  a.left[0]=-1;reject(a.image.view(),a.mask.view(),a.left,0);
  a.left[0]=a.image.height+1;reject(a.image.view(),a.mask.view(),a.left,0);
 }
 std::cout<<"passed="<<passed<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
