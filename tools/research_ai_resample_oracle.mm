// Research-only direct 1.2.11 native render pipelines.
#include "panostitchkit/pis_flow_ai_resample.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
namespace mcv {

template <typename T>
struct Size_ {
    T width;
    T height;
};

using Size = Size_<int>;

class Mat {
public:
    Mat();
    Mat(int rows, int cols, int type, void* data, std::size_t step);
    ~Mat();

private:
    alignas(8) std::uint8_t storage_[96];
};

struct _InputArray {
    int flags = 0x01010000;
    int padding = 0;
    const void* object = nullptr;
    Size size{-1, -1};
};

struct _OutputArray {
    int flags = 0x02010000;
    int padding = 0;
    void* object = nullptr;
    Size size{-1, -1};
};

void extractChannel(const _InputArray&, const _OutputArray&, int);

void resize(const _InputArray& source,
            const _OutputArray& destination,
            Size destination_size,
            double scale_x,
            double scale_y,
            int interpolation);

}  // namespace mcv


namespace panostitchkit {
namespace {
const char* reference_path=nullptr;
// Native shared-context vertex buffer at 1.2.11 VA 0x12c2a0, six 32-byte vertices.
constexpr float vertices[6][8]={
 {1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},
 {1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}
};
Status fail(const char*m){return Status::error(ErrorCode::unsupported,m);}
}
Result<std::array<Image,2>> nativeResample(ConstImageView first,ConstImageView second,std::size_t w,std::size_t h,DjiAiImageResampling operation){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||
   (first.format!=PixelFormat::rgba8&&first.format!=PixelFormat::bgra8)||!w||!h||w>16384||h>16384||first.width>16384||first.height>16384||
   (operation!=DjiAiImageResampling::linear_half&&operation!=DjiAiImageResampling::gaussian_sigma_1_5))
  return Status::error(ErrorCode::invalid_argument,"Invalid dual resampling images, dimensions or operation");
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&error]autorelease];if(!library)return fail("Resampling compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=[[library newFunctionWithName:@"MeshVertexShader"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:operation==DjiAiImageResampling::linear_half?@"DualResampleImageTexture":@"DualGaussianBlur_Sigma1_5_RenderShader"]autorelease];
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];if(!queue||!pipeline)return fail("Resampling pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=[[device newTextureWithDescriptor:td]autorelease];if(!textures[i])return fail("Resampling texture allocation failed");
   if(i<2)[textures[i] replaceRegion:MTLRegionMake2D(0,0,first.width,first.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("Resampling command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:textures[i] atIndex:i];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("Resampling execution failed");
  for(unsigned i=0;i<2;++i){auto&out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[textures[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}return outputs;
 }
}
}

#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{
 require(argc==3,"metallib output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");panostitchkit::reference_path=argv[1];
 std::ifstream mcvFile("/Applications/DJI Studio.app/Contents/Frameworks/openmcv2.framework/openmcv2",std::ios::binary);std::vector<char>mcvBytes{std::istreambuf_iterator<char>(mcvFile),{}};CC_SHA256(mcvBytes.data(),CC_LONG(mcvBytes.size()),digest);std::ostringstream mcvSha;for(auto b:digest)mcvSha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(mcvSha.str()=="0818142f4e161afb316638b638504a56dc4ee5606a3b6b2eb65d0f4801bf0ce2","Unknown native openmcv2");
 const unsigned sw[]={37,960,1920,61},sh[]={49,96,384,7},dw[]={960,480,960,113},dh[]={96,48,96,15};
 std::uint64_t hashes[2][2][4][2]{};std::size_t compared=0;
 for(unsigned op=0;op<2;++op)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned shape=0;shape<4;++shape){
  auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;auto operation=op?panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5:panostitchkit::DjiAiImageResampling::linear_half;
  auto a=ai_temporal_fixture::image(sw[shape],sh[shape],0,1,pf),b=ai_temporal_fixture::image(sw[shape],sh[shape],1,2,pf);
  auto expected=panostitchkit::nativeResample(a.view(),b.view(),dw[shape],dh[shape],operation);require(expected.ok(),"Native render failed");auto actual=panostitchkit::resampleDjiAiImages(a.view(),b.view(),dw[shape],dh[shape],operation);if(!actual)throw std::runtime_error(actual.status().message);
  for(unsigned eye=0;eye<2;++eye){auto&e=expected.value()[eye].pixels;auto&v=actual.value()[eye].pixels;require(e.size()==v.size(),"Output shape mismatch");for(std::size_t i=0;i<e.size();++i)if(e[i]!=v[i]){std::cerr<<"op="<<op<<" fmt="<<fmt<<" shape="<<shape<<" eye="<<eye<<" byte="<<i<<" native="<<unsigned(e[i])<<" local="<<unsigned(v[i])<<'\n';return 1;}std::uint64_t hash=UINT64_C(14695981039346656037);for(auto value:e)hash=(hash^value)*UINT64_C(1099511628211);hashes[op][fmt][shape][eye]=hash;compared+=e.size();}
 }
 const unsigned prepWidths[]={1920,1921,1920},prepHeights[]={384,385,768},levels[]={0,1,2};
 std::uint64_t prepared[3][2][6]{};
 for(unsigned trial=0;trial<3;++trial)for(unsigned fmt=0;fmt<2;++fmt){
  const auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_temporal_fixture::image(prepWidths[trial],prepHeights[trial],0,1,pf),b=ai_temporal_fixture::image(prepWidths[trial],prepHeights[trial],1,2,pf);
  const auto actual=panostitchkit::prepareDjiAiImages(a.view(),b.view(),480,48);require(actual.ok(),"Local preparation failed");
  std::array<panostitchkit::Image,2> previous;
  auto x=a.view(),y=b.view();
  // Independently fixed stage counts at the native 4x boundary: 384/385/768.
  for(unsigned stage=0;stage<levels[trial];++stage){auto pair=panostitchkit::nativeResample(x,y,x.width/2,x.height/2,panostitchkit::DjiAiImageResampling::linear_half);require(pair.ok(),"Native pyramid failed");previous=std::move(pair).value();x=previous[0].view();y=previous[1].view();}
  auto model=panostitchkit::nativeResample(x,y,960,96,panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5);require(model.ok(),"Native model-image preparation failed");
  auto seam=panostitchkit::nativeResample(model.value()[0].view(),model.value()[1].view(),480,48,panostitchkit::DjiAiImageResampling::linear_half);require(seam.ok(),"Native seam preparation failed");
  auto motion=panostitchkit::nativeResample(model.value()[0].view(),model.value()[1].view(),480,48,panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5);require(motion.ok(),"Native motion preparation failed");
  for(unsigned i=0;i<6;++i){auto&e=(i<2?model.value()[i]:i<4?motion.value()[i-2]:seam.value()[i-4]).pixels;auto&v=(i<2?actual.value().model[i]:i<4?actual.value().motion[i-2]:actual.value().seam[i-4]).pixels;require(e==v,"Prepared image bytes differ");std::uint64_t hash=UINT64_C(14695981039346656037);for(auto byte:e)hash=(hash^byte)*UINT64_C(1099511628211);prepared[trial][fmt][i]=hash;compared+=e.size();}
 }
 const unsigned maskWidths[]={480,960,601,113,17,120},maskHeights[]={48,96,60,15,7,36};
 std::uint64_t maskHashes[2][6][2]{};
 for(unsigned fmt=0;fmt<2;++fmt)for(unsigned shape=0;shape<6;++shape){
  auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_temporal_fixture::image(480,48,0,1,pf),b=ai_temporal_fixture::image(480,48,1,2,pf);
  auto actual=panostitchkit::prepareDjiAiSeamMasks(a.view(),b.view(),maskWidths[shape],maskHeights[shape]);require(actual.ok(),"Mask preparation failed");
  for(unsigned eye=0;eye<2;++eye){
   auto& image=eye?b:a;std::vector<std::uint8_t> alpha(480*48),expected(maskWidths[shape]*maskHeights[shape]);
   mcv::Mat source(48,480,24,image.pixels.data(),image.row_stride),channel(48,480,0,alpha.data(),480),destination(maskHeights[shape],maskWidths[shape],0,expected.data(),maskWidths[shape]);
   mcv::extractChannel({0x01010000,0,&source,{-1,-1}},{0x02010000,0,&channel,{-1,-1}},3);
   mcv::resize({0x01010000,0,&channel,{-1,-1}},{0x02010000,0,&destination,{-1,-1}},{int(maskWidths[shape]),int(maskHeights[shape])},0,0,1);
   if(expected!=actual.value()[eye].pixels){unsigned count=0;for(unsigned i=0;i<expected.size();++i)if(expected[i]!=actual.value()[eye].pixels[i]){if(count<3)std::cerr<<"mask fmt="<<fmt<<" shape="<<shape<<" eye="<<eye<<" pixel="<<i<<" native="<<unsigned(expected[i])<<" local="<<unsigned(actual.value()[eye].pixels[i])<<"\n";++count;}std::cerr<<"mask differences="<<count<<"\n";throw std::runtime_error("Native alpha mask differs");}
   std::uint64_t hash=UINT64_C(14695981039346656037);for(auto byte:expected)hash=(hash^byte)*UINT64_C(1099511628211);maskHashes[fmt][shape][eye]=hash;compared+=expected.size();
  }
 }
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 dual render output hashes.\n#pragma once\n#include <cstdint>\nnamespace ai_resample_fixture {\ninline constexpr unsigned sw[]={37,960,1920,61},sh[]={49,96,384,7},dw[]={960,480,960,113},dh[]={96,48,96,15};\ninline constexpr std::uint64_t hashes[2][2][4][2]={\n";
 for(auto&op:hashes){out<<"{";for(auto&fmt:op){out<<"{";for(auto&shape:fmt){out<<"{";for(auto hash:shape)out<<"UINT64_C(0x"<<std::hex<<hash<<"),";out<<"},";}out<<"},";}out<<"},\n";}out<<"};\ninline constexpr unsigned prepWidths[]={1920,1921,1920},prepHeights[]={384,385,768};\ninline constexpr std::uint64_t prepared[3][2][6]={\n";for(auto&trial:prepared){out<<"{";for(auto&fmt:trial){out<<"{";for(auto hash:fmt)out<<"UINT64_C(0x"<<std::hex<<hash<<"),";out<<"},";}out<<"},\n";}out<<"};\ninline constexpr unsigned maskWidths[]={480,960,601,113,17,120},maskHeights[]={48,96,60,15,7,36};\ninline constexpr std::uint64_t maskHashes[2][6][2]={\n";for(auto&fmt:maskHashes){out<<"{";for(auto&shape:fmt){out<<"{";for(auto hash:shape)out<<"UINT64_C(0x"<<std::hex<<hash<<"),";out<<"},";}out<<"},\n";}out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"render_bytes="<<compared<<" mismatches=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
