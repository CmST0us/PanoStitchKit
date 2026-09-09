// Generated flow only; no captured frames, models, or reference resources.
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "../src/internal/gpu_image_processing.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main() try {
    using namespace panostitchkit;
    constexpr unsigned width=480,height=48,frames=104;
    FlowField flow;flow.width=width;flow.height=height;flow.row_stride=width*2+8;
    flow.values.resize(flow.row_stride*height,42.f);
    for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width*2;++x)
        flow.values[y*flow.row_stride+x]=float(int((y*151+x*13)%1009)-504)/1024.f;
    internal::ScopedGpuImageProcessing fast;
    std::vector<double> times;
    std::uint64_t hash=14695981039346656037ULL;
    for(unsigned frame=0;frame<frames;++frame) {
        const auto start=std::chrono::steady_clock::now();
        auto result=finishDjiAiFusedFlow(flow);
        const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(!result)throw std::runtime_error(result.status().message);
        if(frame>=4)times.push_back(elapsed);
        if(frame+1==frames)for(float value:result.value().values) {
            if(!std::isfinite(value))throw std::runtime_error("Nonfinite finish output");
            std::uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
            for(unsigned shift=0;shift<32;shift+=8){hash^=(bits>>shift)&255u;hash*=1099511628211ULL;}
        }
    }
    std::sort(times.begin(),times.end());
    double sum=0;for(double time:times)sum+=time;
    std::cout<<"width="<<width<<" height="<<height<<" samples="<<times.size()
        <<" finish_median_ms="<<times[times.size()/2]<<" finish_mean_ms="<<sum/times.size()
        <<" output_hash="<<hash<<'\n';
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
}
