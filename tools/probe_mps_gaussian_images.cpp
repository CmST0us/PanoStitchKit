// Self-contained mathematical inputs; no original reference data or fixtures.
#include "../src/internal/mps_gaussian_portable.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 if(argc!=2)throw std::runtime_error("Pass NEW_OUTPUT");
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");
 std::ofstream out(argv[1],std::ios::binary);if(!out)throw std::runtime_error("Cannot create output");
 const unsigned shapes[][2]={{1,1},{1,17},{17,1},{17,19},{33,33},{257,129},{1920,129},{512,257}};
 for(unsigned shape=0;shape<8;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<2;++trial){
  Image input;input.width=shapes[shape][0];input.height=shapes[shape][1];input.row_stride=input.width*4+28;
  input.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;input.pixels.resize(input.row_stride*input.height,0xa5);
  std::uint32_t state=0x7419a2c5u+trial;
  for(unsigned y=0;y<input.height;++y)for(unsigned x=0;x<input.width*4;++x){state^=state<<13;state^=state>>17;state^=state<<5;input.pixels[y*input.row_stride+x]=state&255;}
  auto result=internal::blurMpsGaussian15Portable(input.view());if(!result)throw std::runtime_error(result.status().message);
  out.write(reinterpret_cast<const char*>(result.value().pixels.data()),result.value().pixels.size());
 }
 out.close();if(!out)throw std::runtime_error("Write failed");std::cout<<"mathematical_cases=32 complete=1"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
