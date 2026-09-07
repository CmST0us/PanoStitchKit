#include "internal/verified_model_cache.hpp"
#include "panostitchkit/high_precision_coreml.hpp"
#include "panostitchkit/dji_model_resource.hpp"
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
namespace panostitchkit {
namespace {
namespace fs=std::filesystem;
struct Resource {const char* path;const char* hash;};
#include "high_precision_post_resources.inc"
struct Spec {const char* name;std::size_t channels,height,width;};
std::vector<Spec> specs(unsigned stage,bool output,std::size_t w,std::size_t h){
    if(stage==0&&!output)return {{"image_hr_00",3,h,w},{"image_hr_01",3,h,w},{"flow_lr_00",2,96,768},{"flow_lr_01",2,96,768},{"mask_lr_00",3,96,768},{"mask_lr_01",3,96,768}};
    if(stage==1&&output)return {{"stitched",3,h,w}};
    return {{"warped_image_00",3,h,w},{"warped_image_01",3,h,w},{"warped_mask_00",3,96,768},{"warped_mask_01",3,96,768}};
}
NSArray* shape(const Spec& s){return @[@1,@(s.channels),@(s.height),@(s.width)];}
Status error(const char* message,NSError* detail=nil){return Status::error(ErrorCode::invalid_format,std::string(message)+(detail?std::string(": ")+detail.localizedDescription.UTF8String:""));}
Result<std::vector<std::uint8_t>> decode(const fs::path& file,const char* hash){
    std::ifstream f(file,std::ios::binary|std::ios::ate);if(!f)return Status::error(ErrorCode::io_error,"Cannot read HighPrecision post resource: "+file.string());
    const auto size=f.tellg();if(size<=0||size>64*1024*1024)return error("Invalid post model resource size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));f.seekg(0);if(!f.read(reinterpret_cast<char*>(bytes.data()),size))return error("Incomplete post model resource");
    unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream text;for(auto b:digest)text<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
    if(text.str()!=hash)return error("Unknown HighPrecision post model fingerprint");
    return decodeDjiDInferModelResource(bytes.data(),bytes.size());
}
bool matches(NSDictionary<NSString*,MLFeatureDescription*>* dictionary,const std::vector<Spec>& expected){
    if(dictionary.count!=expected.size())return false;
    for(const auto& s:expected){auto d=dictionary[@(s.name)];if(!d||d.type!=MLFeatureTypeMultiArray||d.multiArrayConstraint.dataType!=MLMultiArrayDataTypeFloat32||![d.multiArrayConstraint.shape isEqualToArray:shape(s)])return false;}
    return true;
}
Result<std::vector<std::vector<float>>> predict(MLModel* model,unsigned stage,std::size_t w,std::size_t h,const std::vector<const std::vector<float>*>& inputs){
    const auto contract=specs(stage,false,w,h);
    if(inputs.size()!=contract.size())return error("Invalid post model input count");
    for(std::size_t i=0;i<inputs.size();++i){const auto& s=contract[i];if(!inputs[i]||inputs[i]->size()!=s.channels*s.height*s.width||!std::all_of(inputs[i]->begin(),inputs[i]->end(),[](float f){return std::isfinite(f);}))return Status::error(ErrorCode::invalid_argument,"Invalid post input shape or nonfinite data: "+std::string(s.name));}
    @autoreleasepool {
        NSError* detail=nil;NSMutableDictionary* features=[NSMutableDictionary dictionary];
        for(std::size_t i=0;i<inputs.size();++i){const auto& s=contract[i];
            auto array=[[[MLMultiArray alloc]initWithDataPointer:const_cast<float*>(inputs[i]->data()) shape:shape(s) dataType:MLMultiArrayDataTypeFloat32 strides:@[@(s.channels*s.height*s.width),@(s.height*s.width),@(s.width),@1] deallocator:nil error:&detail]autorelease];
            if(!array)return error("Cannot wrap post input",detail);features[@(s.name)]=[MLFeatureValue featureValueWithMultiArray:array];
        }
        auto provider=[[[MLDictionaryFeatureProvider alloc]initWithDictionary:features error:&detail]autorelease];if(!provider)return error("Cannot create post model provider",detail);
        id<MLFeatureProvider> output=[model predictionFromFeatures:provider error:&detail];if(!output)return error("HighPrecision post prediction failed",detail);
        std::vector<std::vector<float>> result;
        for(const auto& s:specs(stage,true,w,h)){
            auto array=[output featureValueForName:@(s.name)].multiArrayValue;
            if(!array||array.dataType!=MLMultiArrayDataTypeFloat32||![array.shape isEqualToArray:shape(s)]||array.strides.count!=4)return error("Unexpected post model output");
            std::size_t strides[4];for(unsigned k=0;k<4;++k){if(array.strides[k].longLongValue<=0)return error("Invalid post output stride");strides[k]=array.strides[k].unsignedLongValue;}
            const auto* data=static_cast<const float*>(array.dataPointer);result.emplace_back(s.channels*s.height*s.width);auto& values=result.back();
            for(std::size_t c=0;c<s.channels;++c)for(std::size_t y=0;y<s.height;++y)for(std::size_t x=0;x<s.width;++x){float value=data[c*strides[1]+y*strides[2]+x*strides[3]];if(!std::isfinite(value))return error("Nonfinite post model output");values[(c*s.height+y)*s.width+x]=value;}
        }
        return result;
    }
}
}
struct DjiHighPrecisionPostModels::Impl {
    MLModel* models[2]={nil,nil};fs::path scratch;std::size_t width=0,height=0;
    ~Impl(){for(auto model:models)[model release];std::error_code e;if(!scratch.empty())fs::remove_all(scratch,e);}
};
DjiHighPrecisionPostModels::DjiHighPrecisionPostModels()=default;
DjiHighPrecisionPostModels::~DjiHighPrecisionPostModels()=default;
void DjiHighPrecisionPostModels::reset() noexcept {impl_.reset();}
bool DjiHighPrecisionPostModels::ready() const noexcept {return impl_&&impl_->models[0]&&impl_->models[1];}
Status DjiHighPrecisionPostModels::initialize(const std::string& root,std::size_t w,std::size_t h,DjiCoreMlComputeUnits units){
    reset();int index=w==3840&&h==384?0:w==6000&&h==600?1:w==7680&&h==768?2:-1;
    if(!fs::path(root).is_absolute()||int(units)<0||int(units)>3)return Status::error(ErrorCode::invalid_argument,"Absolute post model root and valid compute policy required");
    if(index<0)return Status::error(ErrorCode::unsupported,"Unsupported HighPrecision post model size");
    if(@available(macOS 13.0,*)){@autoreleasepool{try{
        auto next=std::make_unique<Impl>();next->width=w;next->height=h;
        std::string pattern=(fs::temp_directory_path()/"pano-hp-post-XXXXXX").string();std::vector<char> temp(pattern.begin(),pattern.end());temp.push_back(0);if(!mkdtemp(temp.data()))return Status::error(ErrorCode::io_error,"Cannot create post model scratch directory");next->scratch=temp.data();
        for(unsigned stage=0;stage<2;++stage){std::string name=std::string("PostProcesser+")+(stage?"OnlyBlending_":"WithoutBlending_")+std::to_string(h)+"x"+std::to_string(w)+".mlmodelc";fs::path target=next->scratch/name;
            for(const auto& r:resourceSets[index][stage]){auto bytes=decode(fs::path(root)/name/(std::string(r.path)+".eng.enc"),r.hash);if(!bytes)return bytes.status();auto path=target/r.path;fs::create_directories(path.parent_path());std::ofstream file(path,std::ios::binary);file.write(reinterpret_cast<const char*>(bytes.value().data()),bytes.value().size());file.close();if(!file)return Status::error(ErrorCode::io_error,"Cannot write decoded post model");}
            auto config=[[[MLModelConfiguration alloc]init]autorelease];config.computeUnits=static_cast<MLComputeUnits>(units);NSError* detail=nil;
            target=internal::cacheVerifiedModel(target);
            next->models[stage]=[[MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(target.c_str())] configuration:config error:&detail]retain];if(!next->models[stage])return error("Cannot load post model",detail);
            auto desc=next->models[stage].modelDescription;if(!matches(desc.inputDescriptionsByName,specs(stage,false,w,h))||!matches(desc.outputDescriptionsByName,specs(stage,true,w,h)))return error("Unexpected HighPrecision post model contract");
        }
        impl_=std::move(next);return Status::success();
    }catch(const fs::filesystem_error& e){return Status::error(ErrorCode::io_error,e.what());}}}
    return Status::error(ErrorCode::unsupported,"HighPrecision post models require macOS 13 or newer");
}
Result<DjiHighPrecisionWarpOutput> DjiHighPrecisionPostModels::warp(const DjiHighPrecisionImageTensors& images,const DjiHighPrecisionFlows& flows,const DjiHighPrecisionImageTensors& masks){
    if(!ready())return Status::error(ErrorCode::invalid_argument,"Post models not initialized");
    auto out=predict(impl_->models[0],0,impl_->width,impl_->height,{&images[0],&images[1],&flows[0],&flows[1],&masks[0],&masks[1]});if(!out)return out.status();
    auto values=std::move(out).value();return DjiHighPrecisionWarpOutput{{std::move(values[0]),std::move(values[1])},{std::move(values[2]),std::move(values[3])}};
}
Result<std::vector<float>> DjiHighPrecisionPostModels::blend(const DjiHighPrecisionImageTensors& images,const DjiHighPrecisionImageTensors& masks){
    if(!ready())return Status::error(ErrorCode::invalid_argument,"Post models not initialized");
    auto out=predict(impl_->models[1],1,impl_->width,impl_->height,{&images[0],&images[1],&masks[0],&masks[1]});if(!out)return out.status();return std::move(out.value()[0]);
}
}
