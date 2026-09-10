#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include "fixtures/ai_temporal_golden.hpp"
#include "fixtures/ai_edge_golden.hpp"
#include "../src/gpu_compute_backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
int main(int argc,char**)try{
    using namespace panostitchkit;unsigned failures=0;
    for(unsigned mode=0;mode<2;++mode)for(unsigned shape=0;shape<3;++shape)for(unsigned format=0;format<2;++format){
        const auto w=ai_temporal_fixture::widths[shape],h=ai_temporal_fixture::heights[shape];
        const auto pf=format?PixelFormat::bgra8:PixelFormat::rgba8;DjiAiFusedTemporalFilter filter;
        for(unsigned repeat=0;repeat<2;++repeat){
            if(filter.frameCount())throw std::runtime_error("Reset did not clear history");
            for(unsigned frame=0;frame<4;++frame){
                auto a=ai_temporal_fixture::image(w,h,0,frame,pf),b=ai_temporal_fixture::image(w,h,1,frame,pf);
                auto flow=ai_temporal_fixture::flow(w,h,frame),invalid=flow;
                invalid.values[0]=std::numeric_limits<float>::infinity();
                if(filter.process(a.view(),b.view(),invalid) || filter.frameCount()!=frame)throw std::runtime_error("Invalid call advanced state");
                auto left=ai_temporal_fixture::bidirectional(w,h,frame,0),right=ai_temporal_fixture::bidirectional(w,h,frame,1);
                auto output=mode?filter.processBidirectional(a.view(),b.view(),left,right):filter.process(a.view(),b.view(),flow);
                if(!output)throw std::runtime_error(output.status().message);
                const auto expected=mode?ai_temporal_fixture::bidirectional_hashes[shape][format][frame]:ai_temporal_fixture::hashes[shape][format][frame];
                const auto actual=ai_temporal_fixture::hash(output.value().values);
                if(actual!=expected){++failures;std::cout<<"mode="<<mode<<" shape="<<shape<<" format="<<format<<" frame="<<frame<<" mismatch\n";}
                if(filter.frameCount()!=frame+1)throw std::runtime_error("Wrong frame count");
            }
            filter.reset();
        }
    }
    std::unique_ptr<internal::GpuComputeBackendImpl> gpu;
    if(argc>1){auto created=internal::createGlesComputeBackend();if(!created)throw std::runtime_error(created.status().message);gpu=std::move(created.value());}
    for(unsigned shape=0;shape<3;++shape)for(unsigned frame=0;frame<4;++frame){
        auto input=ai_temporal_fixture::bidirectional(ai_temporal_fixture::widths[shape],ai_temporal_fixture::heights[shape],frame,0);
        const auto original=input.values;
        if(gpu){auto box=gpu->aiFinishFlow(input);if(!box)throw std::runtime_error(box.status().message);
            auto edge=std::move(box);
            if(!edge || ai_temporal_fixture::hash(edge.value().values)!=ai_temporal_fixture::finish_hashes[shape][frame])throw std::runtime_error("GLES box + edge differs from native hash");}

        auto result=finishDjiAiFusedFlow(input);
        if(!result || ai_temporal_fixture::hash(result.value().values)!=ai_temporal_fixture::finish_hashes[shape][frame])
            throw std::runtime_error("Portable box + edge differs from native hash");
        if(input.values!=original)throw std::runtime_error("Postprocessing modified input");
        input.values[0]=std::numeric_limits<float>::quiet_NaN();
        if(finishDjiAiFusedFlow(input))throw std::runtime_error("Accepted nonfinite postprocessing input");
    }
    if(gpu)for(unsigned w:{10u,11u,19u,20u,21u}){
        const unsigned h=3+w%7;
        FlowField input;input.width=w;input.height=h;input.row_stride=w*2+6;input.values.resize(input.row_stride*h,123.0f);
        for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w*2;++x)input.values[y*input.row_stride+x]=float(int((y*131+x*47)%1009)-504)/37.0f;
        FlowField horizontal;horizontal.width=w;horizontal.height=h;horizontal.row_stride=w*2;horizontal.values.resize(w*h*2);
        auto filtered=horizontal;
        for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned c=0;c<2;++c){
            float sum=0;
            for(int dx=-2;dx<=2;++dx)sum=std::fma(input.values[y*input.row_stride+std::clamp(int(x)+dx,0,int(w)-1)*2+c],0x1.99999ap-3f,sum);
            horizontal.values[y*w*2+x*2+c]=sum;
        }
        for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned c=0;c<2;++c){
            float sum=0;
            for(int dy=-2;dy<=2;++dy)sum=std::fma(horizontal.values[std::clamp(int(y)+dy,0,int(h)-1)*w*2+x*2+c],0x1.999998p-3f,sum);
            filtered.values[y*w*2+x*2+c]=sum;
        }
        auto expected=processDjiPisFlowAiWrapEdges(filtered.view()),actual=gpu->aiFinishFlow(input);
        if(!expected || !actual || actual.value().values.size()!=expected.value().values.size() ||
           std::memcmp(actual.value().values.data(),expected.value().values.data(),expected.value().values.size()*sizeof(float)))
            throw std::runtime_error("GLES padded/minimum/overlapping edge mismatch");
        input.values[0]=std::numeric_limits<float>::infinity();
        if(gpu->aiFinishFlow(input))throw std::runtime_error("GLES accepted infinite input");
    }
    if(gpu)std::cout<<"gles_boundary_checks=5\n";
    std::cout<<"finish_checks=12\n";
    std::cout<<"temporal_failures="<<failures<<" checks=96\n";return failures?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
