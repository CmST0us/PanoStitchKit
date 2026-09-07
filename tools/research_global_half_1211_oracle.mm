#include "research_temperature_fixture_1211.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/eis_stabilizer.hpp"
#include "panostitchkit/video_metadata.hpp"

// Direct pinned 1.2.11 half global-rotation shader versus the source SDK raster pipeline.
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
        if(argc>2 && std::string(argv[2])=="--real-frame" && argc!=8 && argc!=9)return 2;
        std::ifstream f(argv[1],std::ios::binary);std::vector<char> data{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(data.data(),CC_LONG(data.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);if(sha.str()!="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f")return 3;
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
            [library newFunctionWithName:@"rectEisCylinderRotateVertexShader"];
        id<MTLFunction> fragment = [library
            newFunctionWithName:@"rectEisCylinderRotateSamplingShader"];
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

        const bool adversarial = argc > 5 && std::string(argv[5]) == "--adversarial";
        const bool real_frame = argc >= 8 && std::string(argv[2]) == "--real-frame";
        std::vector<std::uint16_t> source(width * height * 4U);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t base = 4U * (y * width + x);
                for(unsigned c=0;c<3;++c)source[base+c]=panostitchkit::encodeIeee754Binary16(float((x/7+y/3+c*31)%256)/255.f);
                source[base+3]=0x3c00;
                if (adversarial) {
                    source[base] = (123U + y * 30011U + x * 9973U) & 0x7bffU;
                    source[base+1] = 0x3400;
                    source[base+2] = 0x3800;
                }
            }
        }

        if (real_frame) {
            std::ifstream input_file(argv[5], std::ios::binary);
            input_file.read(reinterpret_cast<char*>(source.data()), source.size()*2);
            if (std::size_t(input_file.gcount()) != source.size()*2 || input_file.peek()!=EOF) return 8;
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
        id<MTLCommandBuffer> command = [queue commandBuffer];
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = output;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder =
            [command renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipeline];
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
        if (real_frame) {
            auto metadata=panostitchkit::readDjiVideoMetadata(argv[6]);if(!metadata)return 9;
            if(std::getenv("PSK_ORACLE_TEMPERATURE"))applyTemperatureFixture1211(metadata.value());
            panostitchkit::DjiOq101EisStabilizer stabilizer;if(!stabilizer.initialize(metadata.value()))return 10;
            const unsigned index=std::stoul(argv[7]);
            for(unsigned frame=0;frame<=index;++frame){
                auto matrices=stabilizer.matrices(metadata.value(),frame);if(!matrices)return 11;
                auto rotation=panostitchkit::makeDjiOsmo360GlobalRotation(matrices.value());if(!rotation)return 12;
                if(frame==index)for(unsigned r=0;r<3;++r){matrix.column0[r]=rotation.value().values[r*3];matrix.column1[r]=rotation.value().values[r*3+1];matrix.column2[r]=rotation.value().values[r*3+2];}
            }
        }
        const std::array<float, 2> size{{static_cast<float>(width),
                                         static_cast<float>(height)}};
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
        if (adversarial) { for (auto word : result) std::cout << word << "U, "; std::cout << "\n"; }
        if (real_frame && argc == 9) { std::ofstream capture(argv[8],std::ios::binary);capture.write(reinterpret_cast<const char*>(result.data()),result.size()*2);if(!capture)return 13; }
        panostitchkit::MetalGpuSession sdk;if(!sdk.initialize())return 4;
        panostitchkit::DjiEisGlobalRotation3 rotation;
        for(unsigned r=0;r<3;++r){rotation.values[r*3]=matrix.column0[r];rotation.values[r*3+1]=matrix.column1[r];rotation.values[r*3+2]=matrix.column2[r];}
        auto image=panostitchkit::Rgba16FloatImage::allocate(width,height);if(!image)return 5;image.value().half_bits=source;
        auto actual=sdk.renderDjiOsmo360GlobalRotationRgba16Float(image.value().view(),rotation);if(!actual){std::cerr<<actual.status().message;return 6;}
        std::size_t mismatches=0;for(std::size_t i=0;i<result.size();++i)if(result[i]!=actual.value().half_bits[i]){if(mismatches<10)std::cerr<<"x="<<(i/4%width)<<" y="<<(i/4/width)<<" c="<<i%4<<" native="<<result[i]<<" source="<<actual.value().half_bits[i]<<'\n';++mismatches;}
        std::cout<<"Global "<<width<<"x"<<height<<" grid="<<gridWidth<<"x"<<gridHeight<<" words="<<result.size()<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
    }
}
