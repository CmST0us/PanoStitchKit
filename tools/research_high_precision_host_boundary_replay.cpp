// Source-only comparison against the observed full-renderer HP call boundary.
#include "panostitchkit/high_precision_pipeline.hpp"
#include <mach-o/dyld.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit;
void check(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
void audit(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto n:{"DJI Studio.app","DualStitcher","PanoPreview","libdInfer","libMNN","ml_fis.framework"})check(p.find(n)==std::string::npos,"Private image loaded: "+p);}}
int main(int argc,char**argv)try{
 check(argc==3,"Usage: model-root observed-host-capture-prefix");audit();
 std::array<Image,2> input;
 for(unsigned eye=0;eye<2;++eye){auto image=Image::allocate(7680,768,PixelFormat::bgra8);check(image.ok(),"Allocation failed");input[eye]=std::move(image).value();std::ifstream file(std::string(argv[2])+".hp-before"+std::to_string(eye)+".bgra",std::ios::binary);file.read(reinterpret_cast<char*>(input[eye].pixels.data()),input[eye].pixels.size());check(std::size_t(file.gcount())==input[eye].pixels.size()&&file.peek()==EOF,"Input size mismatch");}
 DjiHighPrecisionPipeline pipeline;DjiHighPrecisionPipelineOptions options;options.model_root=argv[1];options.width=7680;options.height=768;
 auto status=pipeline.initialize(options);check(status.ok(),status.message);
 DjiAiCompensationAnalyzer analyzer;check(analyzer.initialize(7680,768,0).ok(),"Analyzer initialization failed");
 auto result=pipeline.stitchWithCompensationParameters(input[0].view(),input[1].view(),analyzer);check(result.ok(),result.status().message);
 const auto& cpst=result.value().compensation.cylinder_cpst;
 auto write=[&](const std::string& name,const void* data,std::size_t size){std::ofstream file(std::string(argv[2])+".source-cpst-"+name,std::ios::binary);file.write(static_cast<const char*>(data),size);check(bool(file),"CPST capture failed");};
 const std::int32_t extents[]={cpst.ext_alpha_h,cpst.edge_ext_alpha_h};write("extents.i32",extents,sizeof(extents));
 const char* names[]={"y00","cr00","cb00","y01","cr01","cb01","alpha00","alpha01","mean_gray00","mean_gray01"};
 const std::vector<float>* values[]={&cpst.y00,&cpst.cr00,&cpst.cb00,&cpst.y01,&cpst.cr01,&cpst.cb01,&cpst.alpha00,&cpst.alpha01,&cpst.mean_gray00,&cpst.mean_gray01};
 for(unsigned i=0;i<10;++i)write(std::string(names[i])+".f32",values[i]->data(),values[i]->size()*sizeof(float));
 auto& pixels=result.value().image.pixels;std::vector<unsigned char> expected(pixels.size());std::ifstream file(std::string(argv[2])+".hp-result.bgra",std::ios::binary);file.read(reinterpret_cast<char*>(expected.data()),expected.size());check(std::size_t(file.gcount())==expected.size()&&file.peek()==EOF,"Reference size mismatch");
 std::size_t differences[4]={};for(std::size_t i=0;i<pixels.size();++i)differences[i%4]+=pixels[i]!=expected[i];
 std::ofstream capture(std::string(argv[2])+".source-hp-result.bgra",std::ios::binary);capture.write(reinterpret_cast<const char*>(pixels.data()),pixels.size());check(bool(capture),"Capture failed");audit();
 std::cout<<"bytes="<<pixels.size()<<" BGRA_mismatches="<<differences[0]<<','<<differences[1]<<','<<differences[2]<<','<<differences[3]<<" private_libraries=0\n";
 return (differences[0]+differences[1]+differences[2]+differences[3])?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
