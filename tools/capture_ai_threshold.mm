// Local synthetic capture of the compiled AI threshold kernel.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
#include <filesystem>
#include <iostream>
int main(int argc,char** argv){@autoreleasepool{
    if(argc!=2){std::cerr<<"Usage: capture_ai_threshold new_capture.gputrace\n";return 1;}
    const auto path=std::filesystem::absolute(argv[1]);
    if(std::filesystem::exists(path)){std::cerr<<"Capture destination exists\n";return 1;}
    auto device=MTLCreateSystemDefaultDevice();
    auto manager=[MTLCaptureManager sharedCaptureManager];
    if(!device || ![manager supportsDestination:MTLCaptureDestinationGPUTraceDocument]){
        std::cerr<<"Metal GPU trace capture unavailable; run with MTL_CAPTURE_ENABLED=1\n";[device release];return 1;}
    auto descriptor=[[[MTLCaptureDescriptor alloc] init] autorelease];
    descriptor.captureObject=device;descriptor.destination=MTLCaptureDestinationGPUTraceDocument;
    descriptor.outputURL=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    NSError* error=nil;
    if(![manager startCaptureWithDescriptor:descriptor error:&error]){
        std::cerr<<"Cannot capture: "<<(error?error.localizedDescription.UTF8String:"unknown error")<<'\n';[device release];return 1;}
    auto a=ai_warp_fixture::thresholdImage(960,768,0,2,panostitchkit::PixelFormat::rgba8);
    auto b=ai_warp_fixture::thresholdImage(960,768,1,2,panostitchkit::PixelFormat::rgba8);
    auto result=panostitchkit::calculateDjiAiWarpThresholds(a.view(),b.view());
    [manager stopCapture];[device release];
    if(!result){std::cerr<<result.status().message<<'\n';return 1;}
    const auto hash=ai_temporal_fixture::hash(result.value());
    const bool match=hash==ai_warp_fixture::thresholdHashes[2][0][2];
    std::cout<<"native_hash="<<std::hex<<hash<<std::dec<<" match="<<match<<" capture="<<path<<'\n';
    return match?0:1;
}}
