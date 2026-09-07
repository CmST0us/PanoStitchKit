#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <mach-o/dyld.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include "panostitchkit/metal_gpu.hpp"

// Direct pinned 1.2.11 half global-rotation shader versus source compute.
// 它直接加载产品 pano.metallib，不参与 SDK 正式运行时。
namespace {

struct Vertex {
    float x;
    float y;
    float z;
    float w;
};

struct Uv {
    float u;
    float v;
};

// Metal float3x3 的每一列按 16 字节对齐，总长固定 48 字节。
struct Matrix3x3Metal {
    std::array<float, 4> column0{{1.0F, 0.0F, 0.0F, 0.0F}};
    std::array<float, 4> column1{{0.0F, 1.0F, 0.0F, 0.0F}};
    std::array<float, 4> column2{{0.0F, 0.0F, 1.0F, 0.0F}};
};

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if(argc<2)return 2;
#ifndef PSK_GLOBAL_SOURCE_REPLAY
        std::ifstream f(argv[1],std::ios::binary);std::vector<char> data{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(data.data(),CC_LONG(data.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);if(sha.str()!="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f")return 3;
#endif
        const char* default_path =
            "/Applications/DJI Studio.app/Contents/Resources/Media/"
            "pano.metallib";
        NSString* path = [NSString
            stringWithUTF8String:argc > 1 ? argv[1] : default_path];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        id<MTLLibrary> library = [device
            newLibraryWithURL:[NSURL fileURLWithPath:path]
                         error:&error];
        if (library == nil) {
            std::cerr << "加载 metallib 失败: "
                      << error.localizedDescription.UTF8String << '\n';
            return 1;
        }
        id<MTLFunction> vertex =
            [library newFunctionWithName:
#ifdef PSK_GLOBAL_SOURCE_REPLAY
            @"psk_global_rotation_vertex"
#else
            @"rectEisCylinderRotateVertexShader"
#endif
];
        id<MTLFunction> fragment = [library
            newFunctionWithName:
#ifdef PSK_GLOBAL_SOURCE_REPLAY
            @"psk_global_rotation_fragment"
#else
            @"rectEisCylinderRotateSamplingShader"
#endif
];
        MTLRenderPipelineDescriptor* pipeline_desc =
            [[MTLRenderPipelineDescriptor alloc] init];
        pipeline_desc.vertexFunction = vertex;
        pipeline_desc.fragmentFunction = fragment;
        pipeline_desc.colorAttachments[0].pixelFormat =
            MTLPixelFormatRGBA16Float;
        id<MTLRenderPipelineState> pipeline =
            [device newRenderPipelineStateWithDescriptor:pipeline_desc
                                                   error:&error];
        if (pipeline == nil) {
            std::cerr << "创建 pipeline 失败: "
                      << error.localizedDescription.UTF8String << '\n';
            return 1;
        }

        auto sourceLibrary=[device newLibraryWithURL:[NSURL fileURLWithPath:@"build/psk_global_rotation.metallib"] error:&error];
        if(!sourceLibrary){std::cerr<<error.localizedDescription.UTF8String;return 8;}
        pipeline_desc.vertexFunction=[sourceLibrary newFunctionWithName:@"psk_global_rotation_vertex"];
        pipeline_desc.fragmentFunction=[sourceLibrary newFunctionWithName:@"psk_global_rotation_fragment"];
        auto sourcePipeline=[device newRenderPipelineStateWithDescriptor:pipeline_desc error:&error];
        if(!sourcePipeline){std::cerr<<error.localizedDescription.UTF8String;return 9;}
        const std::size_t width = argc>3?std::stoul(argv[3]):512;
        const std::size_t height = width/2;
        // Recovered initCylinderRotate formulas; size comes from native context.
        // The 240x120 default follows the pinned valid-innate OQ101 host mapping.
        const std::size_t gridWidth=argc>4?std::stoul(argv[4]):240;
        const std::size_t gridHeight=std::max<std::size_t>(2,gridWidth/2);
        if(gridWidth<2)return 7;
        std::vector<Vertex> vertices;
        std::vector<Uv> uvs;
        for (std::size_t y = 0; y < gridHeight; ++y) {
            for (std::size_t x = 0; x < gridWidth; ++x) {
                const double u=double(x)/double(gridWidth-1),v=double(y)/double(gridHeight-1);
                vertices.push_back({float((u-.5)*2),float((v-.5)*2),0.f,1.f});
                uvs.push_back({float(u),float(v)});
            }
        }
        std::vector<std::uint32_t> indices;
        for(unsigned y=0;y<gridHeight-1;++y){if(y){indices.push_back((y+1)*gridWidth-1);indices.push_back(y*gridWidth);}for(unsigned x=0;x<gridWidth;++x){indices.push_back(y*gridWidth+x);indices.push_back((y+1)*gridWidth+x);}}

        std::vector<std::uint16_t> source(width * height * 4U);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t base = 4U * (y * width + x);
                for(unsigned c=0;c<3;++c)source[base+c]=panostitchkit::encodeIeee754Binary16(float((x/7+y/3+c*31)%256)/255.f);
                source[base+3]=0x3c00;
            }
        }

        MTLTextureDescriptor* input_desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        input_desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> input = [device newTextureWithDescriptor:input_desc];
        [input replaceRegion:MTLRegionMake2D(0, 0, width, height)
                 mipmapLevel:0
                   withBytes:source.data()
                 bytesPerRow:width * 8U];

        MTLTextureDescriptor* output_desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        output_desc.usage = MTLTextureUsageRenderTarget;
        output_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> output = [device newTextureWithDescriptor:output_desc];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        std::vector<std::uint16_t> nativeResult;
        std::size_t totalMismatches=0;
        for(unsigned passIndex=0;passIndex<2;++passIndex){
        id<MTLCommandBuffer> command = [queue commandBuffer];
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = output;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder =
            [command renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:passIndex?sourcePipeline:pipeline];
        auto vb=[device newBufferWithBytes:vertices.data() length:vertices.size()*sizeof(Vertex) options:MTLResourceStorageModeShared];
        auto ub=[device newBufferWithBytes:uvs.data() length:uvs.size()*sizeof(Uv) options:MTLResourceStorageModeShared];
        [encoder setVertexBuffer:vb offset:0 atIndex:0];
        [encoder setVertexBuffer:ub offset:0 atIndex:1];
        Matrix3x3Metal matrix{};
        // 第二个参数用于实机 OSV frame 0 的非单位阵差分探针。CPU API 接受
        // row-major；这里按 Metal float3x3 ABI 转成三个 16 字节对齐的列。
        if (argc > 2 && std::string(argv[2]) == "--osv-frame0") {
            matrix.column0 = {{0.995196784359F,
                               0.063764090487F,
                              -0.074279883996F,
                               0.0F}};
            matrix.column1 = {{-0.057576006599F,
                                0.994912907697F,
                                0.082663834673F,
                                0.0F}};
            matrix.column2 = {{ 0.079172999604F,
                               -0.077990043358F,
                                0.993805408151F,
                                0.0F}};
        }
        const bool noAspect=argc>5&&std::string(argv[5])=="--no-aspect";
        const std::array<float, 2> size{{noAspect?0.f:static_cast<float>(width),
                                         noAspect?0.f:static_cast<float>(height)}};
        [encoder setFragmentTexture:input atIndex:0];
        [encoder setFragmentBytes:&matrix length:sizeof(matrix) atIndex:0];
        [encoder setFragmentBytes:size.data() length:sizeof(size) atIndex:1];
        [encoder setFragmentBytes:size.data() length:sizeof(size) atIndex:2];
        id<MTLBuffer> index_buffer = [device
            newBufferWithBytes:indices.data()
                          length:indices.size()*sizeof(std::uint32_t)
                         options:MTLResourceStorageModeShared];
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                            indexCount:indices.size()
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:index_buffer
                     indexBufferOffset:0];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.error != nil) {
            std::cerr << "GPU 执行失败: "
                      << command.error.localizedDescription.UTF8String << '\n';
            return 1;
        }

        std::vector<std::uint16_t> result(width * height * 4U);
        [output getBytes:result.data()
              bytesPerRow:width * 8U
                fromRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0];
        if(passIndex==0){std::uint64_t hash=14695981039346656037ULL;for(auto value:result){hash=(hash^(value&255u))*1099511628211ULL;hash=(hash^(value>>8))*1099511628211ULL;}
#ifdef PSK_GLOBAL_SOURCE_REPLAY
        std::uint64_t expected=0;bool rotated=argc>2&&std::string(argv[2])=="--osv-frame0";
        if(width==3840)expected=rotated?0xb791465ea36e6ba9ULL:0x2b678c12dc046fc8ULL;
        if(width==6000)expected=rotated?0x21d3dbde68da50a6ULL:0xfe1f6120f46a2943ULL;
        if(width==7680)expected=rotated?0xbf44fc0b6ecd94afULL:0x69d4199fe43d9486ULL;
        if(gridWidth!=240||hash!=expected){std::cerr<<"Source replay golden mismatch\n";return 10;}
        for(unsigned image=0;image<_dyld_image_count();++image){std::string path=_dyld_get_image_name(image);if(path.find("DJI Studio.app")!=std::string::npos||path.find("DualStitcher")!=std::string::npos||path.find("ml_fis")!=std::string::npos||path.find("libdInfer")!=std::string::npos)return 11;}
        std::cout<<"Source AIR replay "<<width<<" hash="<<std::hex<<hash<<std::dec<<" private_libraries=0\n";return 0;
#endif
        std::cout<<"native_hash="<<std::hex<<hash<<std::dec<<"\n";nativeResult=std::move(result);continue;}
        for(std::size_t i=0;i<result.size();++i)if(result[i]!=nativeResult[i]){if(totalMismatches<10)std::cerr<<"x="<<(i/4%width)<<" y="<<(i/4/width)<<" c="<<i%4<<" native="<<nativeResult[i]<<" source="<<result[i]<<'\n';++totalMismatches;}
        }
        std::cout<<"Global raster "<<width<<"x"<<height<<" grid="<<gridWidth<<"x"<<gridHeight<<" words="<<nativeResult.size()<<" mismatches="<<totalMismatches<<'\n';return totalMismatches?1:0;
    }
}
