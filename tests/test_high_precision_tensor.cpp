#include "fixtures/high_precision_tensor_fixture.hpp"
#include "fixtures/high_precision_tensor_golden.hpp"
#include "fixtures/high_precision_output_fixture.hpp"
#include "fixtures/high_precision_output_golden.hpp"
#include "fixtures/high_precision_pyramid_fixture.hpp"
#include "fixtures/high_precision_pyramid_golden.hpp"
#include "fixtures/high_precision_area_golden.hpp"
#include "fixtures/high_precision_prepare_fixture.hpp"
#include "fixtures/high_precision_prepare_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
int main()try{
 std::size_t index=0;
 for(auto& shape:hp_tensor_fixture::shapes)for(bool bgra:{false,true})for(bool alpha:{false,true}){
  auto in=hp_tensor_fixture::input(shape[0],shape[1],bgra);auto unchanged=in.bytes;
  auto result=panostitchkit::packDjiHighPrecisionTensor(in.view(),alpha);
  require(result.ok()&&result.value().size()==shape[0]*shape[1]*3,"Invalid tensor result");
  require(hp_tensor_fixture::hash(result.value())==hp_tensor_fixture::golden[index++],"Native tensor golden mismatch");
  require(in.bytes==unchanged,"Input or padding modified");
 }
 require(index==sizeof(hp_tensor_fixture::golden)/sizeof(hp_tensor_fixture::golden[0]),"Incomplete golden coverage");
 std::size_t outputIndex=0;
 for(auto& shape:hp_output_fixture::shapes)for(bool bgra:{false,true})for(unsigned trial=0;trial<3;++trial){
  auto values=hp_output_fixture::input(shape[0]*shape[1],trial);auto saved=values;
  auto format=bgra?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto result=panostitchkit::unpackDjiHighPrecisionTensor(values,shape[0],shape[1],format);
  require(result.ok(),"Output conversion failed");
  require(result.value().width==shape[0]&&result.value().height==shape[1]&&result.value().format==format&&result.value().row_stride==shape[0]*4,"Output layout mismatch");
  require(hp_output_fixture::hash(result.value().pixels)==hp_output_fixture::golden[outputIndex++],"Native output golden mismatch");
  require(std::memcmp(saved.data(),values.data(),values.size()*4)==0,"Input tensor modified");
 }
 require(outputIndex==sizeof(hp_output_fixture::golden)/sizeof(hp_output_fixture::golden[0]),"Incomplete output coverage");
 require(!panostitchkit::unpackDjiHighPrecisionTensor({},0,1),"Zero output size accepted");
 require(!panostitchkit::unpackDjiHighPrecisionTensor({},8,1),"Short tensor accepted");
 require(!panostitchkit::unpackDjiHighPrecisionTensor(std::vector<float>(25),8,1),"Oversized tensor accepted");
 require(!panostitchkit::unpackDjiHighPrecisionTensor(std::vector<float>(21),7,1),"Unsafe native tail accepted");
 require(!panostitchkit::unpackDjiHighPrecisionTensor(std::vector<float>(24),8,1,panostitchkit::PixelFormat::rgb8),"Unsupported output format accepted");
 require(!panostitchkit::unpackDjiHighPrecisionTensor({},std::numeric_limits<std::size_t>::max(),2),"Output overflow accepted");
 std::size_t pyramidIndex=0;
 for(auto& shape:hp_pyramid_fixture::shapes)for(bool bgra:{false,true}){
  auto input=hp_tensor_fixture::input(shape[0],shape[1],bgra);auto saved=input.bytes;
  auto result=panostitchkit::downsampleDjiHighPrecisionPyramid(input.view());require(result.ok(),"Pyramid failed");
  require(result.value().width==shape[0]/2&&result.value().height==shape[1]/2&&result.value().format==input.format,"Pyramid layout mismatch");
  require(hp_pyramid_fixture::hash(result.value().pixels)==hp_pyramid_fixture::golden[pyramidIndex++],"Native pyramid golden mismatch");
  require(input.bytes==saved,"Pyramid modified input/padding");
 }
 require(pyramidIndex==sizeof(hp_pyramid_fixture::golden)/sizeof(hp_pyramid_fixture::golden[0]),"Incomplete pyramid coverage");
 require(!panostitchkit::downsampleDjiHighPrecisionPyramid({}),"Empty pyramid input accepted");
 auto tiny=hp_tensor_fixture::input(1,4,true);
 require(!panostitchkit::downsampleDjiHighPrecisionPyramid(tiny.view()),"Zero pyramid output width accepted");
 tiny=hp_tensor_fixture::input(4,1,true);
 require(!panostitchkit::downsampleDjiHighPrecisionPyramid(tiny.view()),"Zero pyramid output height accepted");
 auto badPyramid=hp_tensor_fixture::input(4,4,true);auto badView=badPyramid.view();badView.row_stride=15;
 require(!panostitchkit::downsampleDjiHighPrecisionPyramid(badView),"Invalid pyramid stride accepted");
 badView=badPyramid.view();badView.format=panostitchkit::PixelFormat::gray8;
 require(!panostitchkit::downsampleDjiHighPrecisionPyramid(badView),"Invalid pyramid format accepted");
 std::size_t areaIndex=0;
 for(auto& shape:hp_area_fixture::shapes)for(bool bgra:{false,true})for(unsigned trial=0;trial<3;++trial){
  auto input=hp_area_fixture::input(shape[0],shape[1],bgra,trial);auto saved=input.bytes;
  auto result=panostitchkit::resizeDjiHighPrecisionArea(input.view(),shape[2],shape[3]);require(result.ok(),"Area resize failed");
  require(hp_area_fixture::hash(result.value().pixels)==hp_area_fixture::golden[areaIndex++],"Native area golden mismatch");
  require(input.bytes==saved,"Area resize modified input/padding");
 }
 require(areaIndex==sizeof(hp_area_fixture::golden)/sizeof(hp_area_fixture::golden[0]),"Incomplete area coverage");
 std::size_t prepareIndex=0;
 for(auto& shape:hp_prepare_fixture::shapes)for(bool bgra:{false,true})for(unsigned trial=0;trial<3;++trial){
  auto a=hp_area_fixture::input(shape[0],shape[1],bgra,trial),b=hp_area_fixture::input(shape[0],shape[1],bgra,(trial+1)%3);
  auto localA=panostitchkit::prepareDjiHighPrecisionImage(a.view()),localB=panostitchkit::prepareDjiHighPrecisionImage(b.view());require(localA.ok()&&localB.ok(),"Combined preprocessing failed");
  for(auto* prepared:{&localA.value(),&localB.value()})require(prepared->image.width==768&&prepared->image.height==96&&prepared->image.format==a.format,"Combined image layout mismatch");
  for(const auto* tensor:{&localA.value().color,&localB.value().color,&localA.value().mask,&localB.value().mask})require(hp_tensor_fixture::hash(*tensor)==hp_prepare_fixture::golden[prepareIndex++],"Combined native PreProcess mismatch");
 }
 require(prepareIndex==sizeof(hp_prepare_fixture::golden)/sizeof(hp_prepare_fixture::golden[0]),"Incomplete PreProcess coverage");
 require(!panostitchkit::resizeDjiHighPrecisionArea({},1,1),"Empty area input accepted");
 auto areaInput=hp_tensor_fixture::input(16,16,true);
 require(!panostitchkit::resizeDjiHighPrecisionArea(areaInput.view(),0,1),"Zero area size accepted");
 require(!panostitchkit::resizeDjiHighPrecisionArea(areaInput.view(),32,1),"Unsupported area enlargement accepted");
 require(!panostitchkit::prepareDjiHighPrecisionImage(areaInput.view()),"Unsupported combined input size accepted");
 require(!panostitchkit::packDjiHighPrecisionTensor({}),"Empty input accepted");
 auto input=hp_tensor_fixture::input(7,3,true);auto view=input.view();view.row_stride=27;
 require(!panostitchkit::packDjiHighPrecisionTensor(view),"Short stride accepted");
 view=input.view();view.format=panostitchkit::PixelFormat::rgb8;
 require(!panostitchkit::packDjiHighPrecisionTensor(view),"Unsupported format accepted");
 view=input.view();view.height=std::numeric_limits<std::size_t>::max();
 require(!panostitchkit::packDjiHighPrecisionTensor(view),"Overflow accepted");
#if defined(__APPLE__)
 for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","ml_fis","libdInfer","openmcv2","DualStitcher","libMNN"})require(p.find(name)==std::string::npos,"Private library loaded");}
#endif
 std::cout<<"HighPrecision native tensor goldens, validation and source independence passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
