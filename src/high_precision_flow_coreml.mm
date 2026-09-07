#include "internal/verified_model_cache.hpp"
#include "panostitchkit/high_precision_coreml.hpp"
#include "panostitchkit/dji_model_resource.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace panostitchkit {
namespace {
namespace fs = std::filesystem;
struct Resource { const char* path; const char* sha256; };
constexpr Resource resources[] = {
    {"analytics/coremldata.bin", "5f5c081b43cc8a6f5c2997e38e6af32969c4bcebd44c73cee884f8ec82808889"},
    {"coremldata.bin", "37b392d73698984d3e889cd7cabfd39dbc18685666c578389832aceb11ec86de"},
    {"metadata.json", "4f9e49811d8a76ffec86ef912844254a45d63027a5bf5aa5e29b841f9eb8a0a5"},
    {"model.mil", "9b0a3f05a28198502c042f615a0160455e2bb5271cbc2025affe51a5f4bac909"},
    {"weights/weight.bin", "2e56f00ea1d3ccdf6266552941f2961e7e1d002fd5f964e8ff5fa39e415fbbd6"}
};
struct InputSpec { const char* name; std::vector<std::size_t> shape; };
const std::vector<InputSpec>& inputSpecs(){static const std::vector<InputSpec> value={
{"image_00",{1,3,96,768}},
{"image_01",{1,3,96,768}},
{"features_s16_00_0",{2,192,6,48}},
{"features_s16_00_1",{2,192,6,48}},
{"features_s16_00_2",{2,192,6,48}},
{"features_s16_01_0",{2,192,6,48}},
{"features_s16_01_1",{2,192,6,48}},
{"features_s16_01_2",{2,192,6,48}},
{"features_s8_00_0",{2,192,12,96}},
{"features_s8_00_1",{2,192,12,96}},
{"features_s8_00_2",{2,192,12,96}},
{"features_s8_01_0",{2,192,12,96}},
{"features_s8_01_1",{2,192,12,96}},
{"features_s8_01_2",{2,192,12,96}},
{"p_flow_00",{1,2,96,768}},
{"p_flow_01",{1,2,96,768}},
{"iter_context_s16",{1,64,6,48}},
{"iter_context_s8",{1,64,12,96}},
{"is_first_frame",{1}}
};return value;}
NSArray* shapeArray(const std::vector<std::size_t>& shape){NSMutableArray* result=[NSMutableArray array];for(auto n:shape)[result addObject:@(n)];return result;}

Status error(const std::string& message, NSError* detail = nil) {
    return Status::error(ErrorCode::invalid_format, message +
        (detail ? std::string(": ") + detail.localizedDescription.UTF8String : ""));
}
Result<std::vector<std::uint8_t>> readResource(const fs::path& path, const char* expected) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return Status::error(ErrorCode::io_error, "Cannot read model resource: " + path.string());
    const auto length = stream.tellg();
    if (length <= 0 || length > 64 * 1024 * 1024) return error("Invalid HighPrecision NNFlow model resource size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), length)) return error("Incomplete model resource");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
    std::ostringstream hex;
    for (auto byte : digest) hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
    if (hex.str() != expected) return error("Unknown HighPrecision NNFlow model resource fingerprint: " + path.string());
    return decodeDjiDInferModelResource(bytes.data(), bytes.size());
}
bool descriptionMatches(NSDictionary<NSString*, MLFeatureDescription*>* descriptions,
                        NSArray<NSString*>* names, NSArray<NSNumber*>* shape, MLMultiArrayDataType type) {
    if (descriptions.count != names.count) return false;
    for (NSString* name in names) {
        MLFeatureDescription* d = descriptions[name];
        if (!d || d.type != MLFeatureTypeMultiArray || d.multiArrayConstraint.dataType != type ||
            ![d.multiArrayConstraint.shape isEqualToArray:shape]) return false;
    }
    return true;
}
}  // namespace

struct DjiHighPrecisionFlowModel::Impl {
    MLModel* model = nil;
    fs::path scratch;
    ~Impl() {
        [model release];
        std::error_code ignored;
        if (!scratch.empty()) fs::remove_all(scratch, ignored);
    }
};
DjiHighPrecisionFlowModel::DjiHighPrecisionFlowModel() = default;
DjiHighPrecisionFlowModel::~DjiHighPrecisionFlowModel() = default;
void DjiHighPrecisionFlowModel::reset() noexcept { impl_.reset(); }
bool DjiHighPrecisionFlowModel::ready() const noexcept { return impl_ && impl_->model; }

Status DjiHighPrecisionFlowModel::initialize(const std::string& directory, DjiCoreMlComputeUnits units) {
    reset();
    if (directory.empty() || !fs::path(directory).is_absolute() || static_cast<int>(units) < 0 || static_cast<int>(units) > 3)
        return Status::error(ErrorCode::invalid_argument, "Model directory and valid compute policy required");
    if (@available(macOS 13.0, *)) {
        @autoreleasepool {
            try {
                auto next = std::make_unique<Impl>();
                std::string pattern = (fs::temp_directory_path() / "panostitchkit-coreml-XXXXXX").string();
                std::vector<char> writable(pattern.begin(), pattern.end()); writable.push_back('\0');
                if (!mkdtemp(writable.data())) return Status::error(ErrorCode::io_error, "Cannot create Core ML model directory");
                next->scratch = writable.data();
                const auto decoded_root = next->scratch / "HighPrecision NNFlow.mlmodelc";
                for (const auto& resource : resources) {
                    auto decoded = readResource(fs::path(directory) / (std::string(resource.path) + ".eng.enc"), resource.sha256);
                    if (!decoded) return decoded.status();
                    const auto destination = decoded_root / resource.path;
                    fs::create_directories(destination.parent_path());
                    std::ofstream output(destination, std::ios::binary);
                    output.write(reinterpret_cast<const char*>(decoded.value().data()), decoded.value().size());
                    output.close();
                    if (!output) return Status::error(ErrorCode::io_error, "Cannot write decoded model data");
                }
                const auto model_root=internal::cacheVerifiedModel(decoded_root);
                MLModelConfiguration* config = [[[MLModelConfiguration alloc] init] autorelease];
                config.computeUnits = static_cast<MLComputeUnits>(units);
                NSError* detail = nil;
                NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:model_root.c_str()]];
                next->model = [[MLModel modelWithContentsOfURL:url configuration:config error:&detail] retain];
                if (!next->model) return error("Core ML could not load HighPrecision NNFlow model", detail);
                auto description = next->model.modelDescription;
                if(description.inputDescriptionsByName.count!=19||description.outputDescriptionsByName.count!=2)return error("Unexpected NNFlow feature count");
                for(const auto& spec:inputSpecs()){auto d=description.inputDescriptionsByName[@(spec.name)];if(!d||d.type!=MLFeatureTypeMultiArray||d.multiArrayConstraint.dataType!=MLMultiArrayDataTypeFloat32||![d.multiArrayConstraint.shape isEqualToArray:shapeArray(spec.shape)])return error("Unexpected NNFlow input contract");}
                if(!descriptionMatches(description.outputDescriptionsByName,@[@"flow_00",@"flow_01"],@[@1,@2,@96,@768],MLMultiArrayDataTypeFloat32))return error("Unexpected NNFlow output contract");
                impl_ = std::move(next);
                return Status::success();
            } catch (const fs::filesystem_error& exception) {
                return Status::error(ErrorCode::io_error, exception.what());
            }
        }
    }
    return Status::error(ErrorCode::unsupported, "HighPrecision NNFlow requires macOS 13 or newer");
}

Result<DjiHighPrecisionFlows> DjiHighPrecisionFlowModel::predict(
    const std::vector<float>& first,const std::vector<float>& second,
    const DjiHighPrecisionFlowInputs& history) {
    if(!ready())return Status::error(ErrorCode::invalid_argument,"NNFlow model is not initialized");
    std::vector<const std::vector<float>*> inputs{&first,&second};
    for(const auto& feature:history.features)for(const auto& slot:feature)inputs.push_back(&slot);
    for(const auto& flow:history.previous_flow)inputs.push_back(&flow);
    for(const auto& context:history.iteration_context)inputs.push_back(&context);
    const std::vector<float> flag{history.is_first_frame};inputs.push_back(&flag);
    const auto& specs=inputSpecs();
    for(std::size_t i=0;i<inputs.size();++i){std::size_t count=1;for(auto size:specs[i].shape)count*=size;
        if(inputs[i]->size()!=count||!std::all_of(inputs[i]->begin(),inputs[i]->end(),[](float f){return std::isfinite(f);}))return Status::error(ErrorCode::invalid_argument,"Invalid NNFlow input shape or nonfinite value: "+std::string(specs[i].name));
        if(i<2&&!std::all_of(inputs[i]->begin(),inputs[i]->end(),[](float f){return f>=-1.f&&f<=std::fma(255.f,float(2.0/255.0),-1.f);}))return Status::error(ErrorCode::invalid_argument,"NNFlow images exceed native normalized byte range");
    }
    if(history.is_first_frame!=0.f&&history.is_first_frame!=1.f)return Status::error(ErrorCode::invalid_argument,"NNFlow first-frame flag must be zero or one");
    @autoreleasepool {
        NSError* detail=nil;NSMutableDictionary* features=[NSMutableDictionary dictionary];
        for(std::size_t i=0;i<inputs.size();++i){NSMutableArray* strides=[NSMutableArray array];std::size_t stride=1;for(auto it=specs[i].shape.rbegin();it!=specs[i].shape.rend();++it){[strides insertObject:@(stride) atIndex:0];stride*=*it;}
            auto array=[[[MLMultiArray alloc]initWithDataPointer:const_cast<float*>(inputs[i]->data()) shape:shapeArray(specs[i].shape) dataType:MLMultiArrayDataTypeFloat32 strides:strides deallocator:nil error:&detail]autorelease];
            if(!array)return error("Cannot wrap NNFlow tensor",detail);features[@(specs[i].name)]=[MLFeatureValue featureValueWithMultiArray:array];
        }
        auto provider=[[[MLDictionaryFeatureProvider alloc]initWithDictionary:features error:&detail]autorelease];if(!provider)return error("Cannot create NNFlow inputs",detail);
        id<MLFeatureProvider> prediction=[impl_->model predictionFromFeatures:provider error:&detail];if(!prediction)return error("NNFlow prediction failed",detail);
        DjiHighPrecisionFlows result;
        for(unsigned i=0;i<2;++i){auto array=[prediction featureValueForName:i==0?@"flow_00":@"flow_01"].multiArrayValue;
            if(!array||array.dataType!=MLMultiArrayDataTypeFloat32||![array.shape isEqualToArray:@[@1,@2,@96,@768]]||array.strides.count!=4)return error("Unexpected NNFlow output array");
            std::size_t strides[4];for(unsigned k=0;k<4;++k){if(array.strides[k].longLongValue<=0)return error("Invalid NNFlow output stride");strides[k]=array.strides[k].unsignedLongValue;}
            const auto* data=static_cast<const float*>(array.dataPointer);result[i].resize(2*96*768);
            for(std::size_t c=0;c<2;++c)for(std::size_t y=0;y<96;++y)for(std::size_t x=0;x<768;++x){float value=data[c*strides[1]+y*strides[2]+x*strides[3]];if(!std::isfinite(value))return error("Nonfinite NNFlow output");result[i][(c*96+y)*768+x]=value;}
        }
        return result;
    }
}
}
