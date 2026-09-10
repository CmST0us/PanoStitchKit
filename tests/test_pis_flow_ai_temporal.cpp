#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include "fixtures/ai_temporal_golden.hpp"
#include "fixtures/ai_edge_golden.hpp"
#include "fixtures/ai_resize_golden.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "fixtures/pis_flow_ai_pack_fixture.hpp"
#include "fixtures/ai_pack_golden.hpp"
#include <mach-o/dyld.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void noPrivateLibraries() {
    for (std::uint32_t i=0; i<_dyld_image_count(); ++i) {
        const std::string name=_dyld_get_image_name(i);
        for (const char* forbidden : {"DJI Studio.app", "DualStitcher.framework", "libdInfer", "libMNN", "ml_fis.framework", "openmcv2.framework", "PanoPreview"})
            require(name.find(forbidden)==std::string::npos, "Temporal test loaded a private library");
    }
}
}
int main() try {
    using namespace panostitchkit;
    noPrivateLibraries();
    for (unsigned mode=0; mode<2; ++mode)
    for (unsigned shape=0; shape<3; ++shape) for (unsigned format=0; format<2; ++format) {
        const auto w=ai_temporal_fixture::widths[shape], h=ai_temporal_fixture::heights[shape];
        const auto pf=format?PixelFormat::bgra8:PixelFormat::rgba8;
        DjiAiFusedTemporalFilter filter;
        for (unsigned repeat=0; repeat<2; ++repeat) {
            require(filter.frameCount()==0, "Reset failed");
            for (unsigned frame=0; frame<4; ++frame) {
                auto a=ai_temporal_fixture::image(w,h,0,frame,pf), b=ai_temporal_fixture::image(w,h,1,frame,pf);
                auto flow=ai_temporal_fixture::flow(w,h,frame);
                // Failed calls must leave history untouched, including between valid frames.
                auto invalid=flow; invalid.values[0]=std::numeric_limits<float>::infinity();
                require(!filter.process(a.view(),b.view(),invalid), "Nonfinite flow accepted");
                auto wrong=b; wrong.format=pf==PixelFormat::rgba8?PixelFormat::bgra8:PixelFormat::rgba8;
                require(!filter.process(a.view(),wrong.view(),flow), "Mismatched image formats accepted");
                if (frame) {
                    auto changed=ai_temporal_fixture::image(w+1,h,0,frame,pf);
                    auto resized=ai_temporal_fixture::flow(w+1,h,frame);
                    require(!filter.process(changed.view(),changed.view(),resized), "Clip geometry changed without reset");
                    require(!filter.process(wrong.view(),wrong.view(),flow), "Clip format changed without reset");
                }
                require(filter.frameCount()==frame, "Failed call advanced history");
                auto left=ai_temporal_fixture::bidirectional(w,h,frame,0), right=ai_temporal_fixture::bidirectional(w,h,frame,1);
                auto result=mode?filter.processBidirectional(a.view(),b.view(),left,right):filter.process(a.view(),b.view(),flow);
                if (!result) throw std::runtime_error(result.status().message);
                require(ai_temporal_fixture::hash(result.value().values)==(mode?ai_temporal_fixture::bidirectional_hashes[shape][format][frame]:ai_temporal_fixture::hashes[shape][format][frame]), "Native temporal output bits changed");
                if (mode) {
                    auto fused=fuseDjiPisFlowAiFlows(left.view(),right.view(),7);
                    require(fused.ok() && ai_temporal_fixture::hash(fused.value().values)==ai_temporal_fixture::fusion_hashes[shape][frame], "Fusion bits changed");
                    if(!frame) require(result.value().values==fused.value().values, "First frame must bypass EMA");
                } else if(!frame) {
                    for(std::size_t y=0;y<h;++y)
                        require(!std::memcmp(result.value().values.data()+y*w*2,flow.values.data()+y*flow.row_stride,w*2*sizeof(float)), "First frame must preserve input bits");
                }
                require(filter.frameCount()==frame+1, "Successful frame did not advance history");
                require(a.pixels==ai_temporal_fixture::image(w,h,0,frame,pf).pixels && b.pixels==ai_temporal_fixture::image(w,h,1,frame,pf).pixels, "Input image or padding modified");
                require(flow.values==ai_temporal_fixture::flow(w,h,frame).values, "Input flow or padding modified");
            }
            filter.reset();
        }
    }
    for(unsigned shape=0;shape<3;++shape)for(unsigned frame=0;frame<4;++frame){
        const auto w=ai_temporal_fixture::widths[shape],h=ai_temporal_fixture::heights[shape];
        auto input=ai_temporal_fixture::bidirectional(w,h,frame,0);
        auto edge=processDjiPisFlowAiWrapEdges(input.view());
        require(edge.ok() && ai_temporal_fixture::hash(edge.value().values)==ai_temporal_fixture::edge_hashes[shape][frame], "Native edge output bits changed");
        auto finished=finishDjiAiFusedFlow(input);
        require(finished.ok() && ai_temporal_fixture::hash(finished.value().values)==ai_temporal_fixture::finish_hashes[shape][frame], "Native MPS + edge output bits changed");
        require(input.values==ai_temporal_fixture::bidirectional(w,h,frame,0).values,"Postprocessing changed input");
    }
    for(unsigned shape=0;shape<5;++shape)for(unsigned frame=0;frame<4;++frame){
        const auto w=ai_resize_fixture::widths[shape],h=ai_resize_fixture::heights[shape];
        auto flow=ai_temporal_fixture::bidirectional(480,48,frame,0);
        auto result=resizeDjiAiFlow(flow,w,h,float(w)/480.0f,float(h)/48.0f);
        require(result.ok() && ai_temporal_fixture::hash(result.value().values)==ai_resize_fixture::hashes[shape][frame],"Native resize bits changed");
        require(flow.values==ai_temporal_fixture::bidirectional(480,48,frame,0).values,"Resize altered input or padding");
    }
    const auto resize_input=ai_temporal_fixture::flow(480,48,0);
    require(!resizeDjiAiFlow(resize_input,0,48,1,1),"Zero resize width accepted");
    require(!resizeDjiAiFlow(resize_input,480,48,std::numeric_limits<float>::infinity(),1),"Infinite resize scale accepted");
    for(unsigned format=0;format<2;++format)for(unsigned eye=0;eye<2;++eye){
        auto pf=format?PixelFormat::bgra8:PixelFormat::rgba8;auto input=ai_pack_fixture::input(eye,pf);
        auto packed=packDjiAiCoreMlInput(input.view());require(packed.ok() && ai_temporal_fixture::hash(packed.value())==ai_pack_fixture::hashes[format][eye],"Native image packing bits changed");
        require(input.pixels==ai_pack_fixture::input(eye,pf).pixels,"Packing modified input pixels or padding");
        input.width=959;require(!packDjiAiCoreMlInput(input.view()),"Invalid model image dimensions accepted");
    }
    require(!finishDjiAiFusedFlow(ai_temporal_fixture::flow(9,48,0)),"Narrow postprocessing input accepted");
    require(!finishDjiAiFusedFlow(ai_temporal_fixture::flow(480,2,0)),"Unsafe native reflection height accepted");
    auto malformed=ai_temporal_fixture::flow(480,48,0);malformed.values.clear();
    require(!finishDjiAiFusedFlow(malformed),"Undersized postprocessing storage accepted");
    auto nonfinite=ai_temporal_fixture::flow(480,48,0);nonfinite.values[0]=std::numeric_limits<float>::quiet_NaN();
    require(!finishDjiAiFusedFlow(nonfinite),"NaN postprocessing input accepted");
    noPrivateLibraries();
    std::cout << "Temporal filter: 48 native frame goldens + fusion + 24 edge/postprocessing + 20 resize + 4 packing goldens, reset replay, invalid calls, no private libraries\n";
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
