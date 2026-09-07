// Source-only integration probe: real OQ101 metadata, synthetic raw half images.
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include <mach-o/dyld.h>
#include <iostream>
#include <stdexcept>
#include <cmath>
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void noPrivate(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","DualStitcher.framework","PanoPreview","libdInfer","libMNN","ml_fis.framework","openmcv2.framework"})require(p.find(name)==std::string::npos,"Private runtime loaded");}}
int main(int argc,char** argv)try{using namespace panostitchkit;require(argc==3||argc==4||argc==5,"OSV and absolute 1.2.11 resource root required; optional output width and high_precision");noPrivate();auto metadata=readDjiVideoMetadata(argv[1]);if(!metadata)throw std::runtime_error(metadata.status().message);
 DjiOq101Main10StitcherOptions options;options.input_width=*metadata.value().sensor_width;options.input_height=*metadata.value().sensor_height;options.output_width=argc>=4?std::stoul(argv[3]):960;options.output_height=options.output_width/2;options.resource_root=argv[2];options.high_precision=argc==5&&std::string(argv[4])=="high_precision";options.dji_studio_application.clear();
 DjiOq101Main10Stitcher stitcher;auto status=stitcher.initialize(metadata.value(),options);if(!status)throw std::runtime_error(status.message);
 auto a=Rgba16FloatImage::allocate(options.input_width,options.input_height),b=Rgba16FloatImage::allocate(options.input_width,options.input_height);require(a.ok()&&b.ok(),"Raw allocation failed");
 for(unsigned eye=0;eye<2;++eye){auto& im=eye?b.value():a.value();for(std::size_t y=0;y<im.height;++y)for(std::size_t x=0;x<im.width;++x)for(unsigned c=0;c<4;++c)im.half_bits[(y*im.width+x)*4+c]=encodeIeee754Binary16(c==3?1.f:float(32+(x/17+y/31+c*23+eye*7)%180)/255.f);}
 for(unsigned frame=0;frame<2;++frame){auto result=stitcher.processFrame(frame,a.value().view(),b.value().view());if(!result)throw std::runtime_error(result.status().message);require(result.value().panorama.width==options.output_width&&result.value().panorama.height==options.output_height,"Panorama geometry differs");require(result.value().diagnostics.parallel_stitch_status==0,"Source invented private dispatch flags");require(result.value().diagnostics.cpst_factor_width==stitcher.configuration().seam_width,"Missing source Cylinder factors");std::uint64_t hash=14695981039346656037ULL;for(auto bits:result.value().panorama.half_bits){require(std::isfinite(decodeIeee754Binary16(bits)),"Nonfinite panorama pixel");hash=(hash^(bits&255))*1099511628211ULL;hash=(hash^(bits>>8))*1099511628211ULL;}std::cout<<"frame="<<frame<<" hash="<<std::hex<<hash<<std::dec<<" cpst="<<result.value().diagnostics.cpst_ext_alpha_height<<" global_delta="<<result.value().diagnostics.global_delta_from_first<<'\n';noPrivate();}
 require(stitcher.nextFrameIndex()==2,"Frame history did not advance");stitcher.reset();noPrivate();std::cout<<"Source raw-half / rolling mesh / NN / CPST Cylinder / EIS passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
