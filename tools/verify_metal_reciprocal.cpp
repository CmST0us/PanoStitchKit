#include "../src/internal/metal_reciprocal.hpp"
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char** argv)try{
 if(argc<2)return 2;
 std::size_t total=0,failures=0;
 for(int i=1;i<argc;++i){
  std::ifstream in(argv[i],std::ios::binary|std::ios::ate);if(!in)return 2;
  const auto bytes=in.tellg();if(bytes<=0 || bytes%8)return 2;
  std::vector<std::uint32_t> values(std::size_t(bytes)/4);in.seekg(0);
  if(!in.read(reinterpret_cast<char*>(values.data()),bytes))return 2;
  for(std::size_t j=0;j<values.size();j+=2){float input;std::memcpy(&input,&values[j],4);
   const float result=panostitchkit::internal::metalFastReciprocal(input);std::uint32_t bits;std::memcpy(&bits,&result,4);
   failures+=bits!=values[j+1];++total;
  }
 }
 std::cout<<"reciprocal_checks="<<total<<" failures="<<failures<<'\n';return failures?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
