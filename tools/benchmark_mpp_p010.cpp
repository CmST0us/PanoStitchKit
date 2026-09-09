#include "../src/internal/mpp_p010.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>

using Unpack = void(*)(const std::uint8_t*,std::uint16_t*,std::size_t);
// Keep both implementations callable even with optimization, and retain the
// output for an exact comparison after each measurement.
double run(Unpack unpack,const std::vector<std::uint8_t>& input,std::vector<std::uint16_t>& output,bool fresh=false){
    constexpr std::size_t width=3840,rows=3840*3/2;
    const auto start=std::chrono::steady_clock::now();
    for(unsigned repeat=0;repeat<4;++repeat){
        std::vector<std::uint16_t> allocated;
        if(fresh){allocated.resize(width*rows);allocated.swap(output);}
        for(std::size_t row=0;row<rows;++row)
            unpack(input.data()+row*(width*5/4),output.data()+row*width,width);
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/4;
}
int main(){
    constexpr std::size_t components=3840*3840*3/2;
    std::vector<std::uint8_t> input(components*5/4);
    std::vector<std::uint16_t> scalar(components),selected(components);
    std::uint32_t state=0x17283941;
    for(auto& value:input){state=state*1664525u+1013904223u;value=state>>24;}
    std::vector<double> scalar_times,selected_times,fresh_times;
    for(unsigned trial=0;trial<3;++trial){
        if(trial%2){
            selected_times.push_back(run(panostitchkit::internal::unpackMpp10BitRow,input,selected));
            scalar_times.push_back(run(panostitchkit::internal::unpackMpp10BitRowScalar,input,scalar));
        }else{
            scalar_times.push_back(run(panostitchkit::internal::unpackMpp10BitRowScalar,input,scalar));
            selected_times.push_back(run(panostitchkit::internal::unpackMpp10BitRow,input,selected));
        }
        if(scalar!=selected){std::cerr<<"P010 bit mismatch\n";return 1;}
        fresh_times.push_back(run(panostitchkit::internal::unpackMpp10BitRow,input,selected,true));
        if(scalar!=selected){std::cerr<<"Fresh P010 bit mismatch\n";return 1;}
    }
    std::sort(scalar_times.begin(),scalar_times.end());std::sort(selected_times.begin(),selected_times.end());
    std::sort(fresh_times.begin(),fresh_times.end());
    std::cout<<"components="<<components<<" scalar_seconds="<<scalar_times[1]
             <<" selected_seconds="<<selected_times[1]<<" speedup="<<scalar_times[1]/selected_times[1]
             <<" fresh_selected_seconds="<<fresh_times[1]
             <<" fresh_over_reused="<<fresh_times[1]/selected_times[1]
             <<" bit_exact=1 kernel_only=1\n";
}
