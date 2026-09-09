#include "../src/internal/mpp_p010.hpp"
#include <vector>
#include <iostream>
int main(){
    std::vector<std::size_t> widths{1024,3840};
    for(std::size_t width=0;width<=130;width+=2)widths.push_back(width);
    for(auto width:widths)for(unsigned phase=0;phase<16;++phase){
        const auto bytes=(width*10+7)/8;
        // No padding after the row: ASan catches even a read-only overrun.
        std::vector<std::uint8_t> input(bytes+phase,0xa5);std::fill(input.begin()+phase,input.end(),0);
        std::vector<std::uint16_t> output(width+phase+4,0xbeef),expected(width),scalar(width);
        for(std::size_t x=0;x<width;++x){unsigned v=(x*37+phase*251)%1024;expected[x]=std::uint16_t(v<<6);
            for(unsigned bit=0;bit<10;++bit)if(v&(1u<<bit))input[phase+(x*10+bit)/8]|=std::uint8_t(1u<<((x*10+bit)%8));}
        const auto original=input;
        const auto* source=phase?input.data()+phase:input.data();
        panostitchkit::internal::unpackMpp10BitRow(source,output.data()+phase,width);
        panostitchkit::internal::unpackMpp10BitRowScalar(source,scalar.data(),width);
        if(input!=original)return 1;
        for(std::size_t x=0;x<width;++x)if(output[phase+x]!=expected[x] || scalar[x]!=expected[x])return 2;
        for(std::size_t x=0;x<phase;++x)if(output[x]!=0xbeef)return 3;
        for(std::size_t x=phase+width;x<output.size();++x)if(output[x]!=0xbeef)return 3;
    }
    // Every possible component value at every SIMD lane, packed independently.
    for(unsigned value=0;value<1024;++value){
        std::vector<std::uint8_t> input(40,0);
        std::vector<std::uint16_t> output(32);
        for(unsigned x=0;x<32;++x)for(unsigned bit=0;bit<10;++bit)
            if(value&(1u<<bit))input[(x*10+bit)/8]|=std::uint8_t(1u<<((x*10+bit)%8));
        panostitchkit::internal::unpackMpp10BitRow(input.data(),output.data(),32);
        for(auto actual:output)if(actual!=value<<6)return 4;
    }
    std::cout<<"MPP packed 10-bit to P010: all 1024 values in every SIMD lane, unaligned rows, exact spans and tails passed\n";
}
