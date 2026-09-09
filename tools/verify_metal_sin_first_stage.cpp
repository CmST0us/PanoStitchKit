#include "internal/metal_sin_reduction.hpp"
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <vector>
#include <initializer_list>
int main(int argc,char**argv){
    if(argc>2)return 2;
    std::vector<float> inputs;
    for(float center:{0.0f,0x1.921fb4p+0f,0x1.921fb4p+1f,0x1.921fb6p+1f,0x1.921fb4p+2f})for(float toward:{-INFINITY,INFINITY}){
        float x=center;for(unsigned i=0;i<256;++i){inputs.push_back(x);inputs.push_back(-x);x=std::nextafter(x,toward);}
    }
    std::uint32_t state=0x17283941u;
    for(unsigned i=0;i<1048576;++i){state=state*1664525u+1013904223u;inputs.push_back(float(int(state>>8)-8388608)*0x1p-20f);}
    std::ifstream measured;if(argc==2){measured.open(argv[1],std::ios::binary);if(!measured)return 2;}
    std::uint64_t hash=14695981039346656037ull,mismatches=0;
    for(float x:inputs){
        float actual=panostitchkit::internal::metalSinFirstStage(panostitchkit::internal::metalSinPhase(x));
        std::uint32_t bits;std::memcpy(&bits,&actual,4);
        for(unsigned j=0;j<4;++j){hash^=(bits>>(8*j))&255;hash*=1099511628211ull;}
        if(argc==2){float row[6];if(!measured.read(reinterpret_cast<char*>(row),sizeof(row))||std::memcmp(&x,row,4))return 2;mismatches+=std::memcmp(&actual,row+1,4)!=0;}
    }
    if(argc==2&&measured.peek()!=std::char_traits<char>::eof())return 2;
    for(float bad:{-1.0f,4.01f,INFINITY})if(!std::isnan(panostitchkit::internal::metalSinFirstStage(bad)))return 2;
    if(!std::isnan(panostitchkit::internal::metalSinPhase(8.01f)))return 2;
    constexpr std::uint64_t expectedHash=0x1cd0aefb736b6c77ull;
    std::printf("samples=%zu reference=%s direct_mismatches=%llu hash=%016llx hash_match=%d\n",inputs.size(),argc==2?"capture+hash":"math-golden-hash",(unsigned long long)mismatches,(unsigned long long)hash,int(hash==expectedHash));
    return mismatches || hash!=expectedHash?1:0;
}
