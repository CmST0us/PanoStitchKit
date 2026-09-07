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
constexpr std::size_t kInputCount = 3 * 96 * 768;
struct Resource { const char* path; const char* sha256; };
constexpr Resource resources[] = {
    {"analytics/coremldata.bin", "a1cf0456ac0d8f8080467b2c7f947a024e596caeb2705a02b04d23c5bddb10e5"},
    {"coremldata.bin", "3f4fe06baceaa4fc9d70aaf017378a6680f39e8e93271aca1d5712942f9f1438"},
    {"metadata.json", "5aba85944ebbb6b5571e72d1c7fc9bf867e496f704dfd424f402c4d6058bdb01"},
    {"model.mil", "33692b60c9c4e3d14d28ac0b4939dc2774f8f4fd1cf7d08e1b785c61460b6f2a"},
    {"weights/weight.bin", "f6909f645fe9516cdc4d6af7bb62535d0680efa86284ab84daf2b35263e896b3"}
};

Status error(const std::string& message, NSError* detail = nil) {
    return Status::error(ErrorCode::invalid_format, message +
        (detail ? std::string(": ") + detail.localizedDescription.UTF8String : ""));
}
Result<std::vector<std::uint8_t>> readResource(const fs::path& path, const char* expected) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return Status::error(ErrorCode::io_error, "Cannot read model resource: " + path.string());
    const auto length = stream.tellg();
    if (length <= 0 || length > 64 * 1024 * 1024) return error("Invalid HighPrecision Backbone model resource size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), length)) return error("Incomplete model resource");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
    std::ostringstream hex;
    for (auto byte : digest) hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
    if (hex.str() != expected) return error("Unknown HighPrecision Backbone model resource fingerprint: " + path.string());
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

struct DjiHighPrecisionBackboneModel::Impl {
    MLModel* model = nil;
    fs::path scratch;
    ~Impl() {
        [model release];
        std::error_code ignored;
        if (!scratch.empty()) fs::remove_all(scratch, ignored);
    }
};
DjiHighPrecisionBackboneModel::DjiHighPrecisionBackboneModel() = default;
DjiHighPrecisionBackboneModel::~DjiHighPrecisionBackboneModel() = default;
void DjiHighPrecisionBackboneModel::reset() noexcept { impl_.reset(); }
bool DjiHighPrecisionBackboneModel::ready() const noexcept { return impl_ && impl_->model; }

Status DjiHighPrecisionBackboneModel::initialize(const std::string& directory, DjiCoreMlComputeUnits units) {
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
                const auto decoded_root = next->scratch / "HighPrecision Backbone.mlmodelc";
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
                if (!next->model) return error("Core ML could not load HighPrecision Backbone model", detail);
                auto description = next->model.modelDescription;
                if (!descriptionMatches(description.inputDescriptionsByName, @[@"image_00", @"image_01"],
                                        @[@1, @3, @96, @768], MLMultiArrayDataTypeFloat32))
                    return error("Unexpected Backbone input contract");
                NSArray* names=@[@"features_s16_00",@"features_s16_01",@"features_s8_00",@"features_s8_01"];
                if(description.outputDescriptionsByName.count!=4)return error("Unexpected Backbone output count");
                for(unsigned i=0;i<4;++i){auto d=description.outputDescriptionsByName[names[i]];
                    NSArray* shape=i<2?@[@2,@192,@6,@48]:@[@2,@192,@12,@96];
                    if(!d||d.type!=MLFeatureTypeMultiArray||d.multiArrayConstraint.dataType!=MLMultiArrayDataTypeFloat32||![d.multiArrayConstraint.shape isEqualToArray:shape])return error("Unexpected Backbone output contract");}
                impl_ = std::move(next);
                return Status::success();
            } catch (const fs::filesystem_error& exception) {
                return Status::error(ErrorCode::io_error, exception.what());
            }
        }
    }
    return Status::error(ErrorCode::unsupported, "HighPrecision Backbone requires macOS 13 or newer");
}

Result<DjiHighPrecisionFeatures> DjiHighPrecisionBackboneModel::predict(
    const std::vector<float>& first, const std::vector<float>& second) {
    if (!ready()) return Status::error(ErrorCode::invalid_argument, "Core ML model is not initialized");
    for (const auto* input : {&first, &second}) {
        if (input->size() != kInputCount || !std::all_of(input->begin(), input->end(),
            [](float value) { return std::isfinite(value) && value >= -1.0F && value <= std::fma(255.f,float(2.0/255.0),-1.f); }))
            return Status::error(ErrorCode::invalid_argument, "Expected finite NCHW [1,3,96,768] normalized byte values (including native float rounding)");
    }
    @autoreleasepool {
        NSError* detail = nil;
        NSMutableDictionary* features = [NSMutableDictionary dictionary];
        const std::vector<float>* inputs[] = {&first, &second};
        for (int i = 0; i < 2; ++i) {
            // Synchronous prediction holds the caller-owned contiguous storage alive.
            MLMultiArray* array = [[[MLMultiArray alloc] initWithDataPointer:const_cast<float*>(inputs[i]->data())
                shape:@[@1, @3, @96, @768] dataType:MLMultiArrayDataTypeFloat32
                strides:@[@221184, @73728, @768, @1] deallocator:nil error:&detail] autorelease];
            if (!array) return error("Cannot wrap HighPrecision Backbone model input", detail);
            features[i == 0 ? @"image_00" : @"image_01"] = [MLFeatureValue featureValueWithMultiArray:array];
        }
        MLDictionaryFeatureProvider* provider = [[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:features error:&detail] autorelease];
        if (!provider) return error("Cannot create model input features", detail);
        id<MLFeatureProvider> predicted = [impl_->model predictionFromFeatures:provider error:&detail];
        if (!predicted) return error("Core ML HighPrecision Backbone model prediction failed", detail);
        DjiHighPrecisionFeatures result;
        NSArray* names=@[@"features_s16_00",@"features_s16_01",@"features_s8_00",@"features_s8_01"];
        for(unsigned i=0;i<4;++i){
            auto array=[predicted featureValueForName:names[i]].multiArrayValue;
            const std::size_t h=i<2?6:12,w=i<2?48:96;
            NSArray* shape=@[@2,@192,@(h),@(w)];
            if(!array||array.dataType!=MLMultiArrayDataTypeFloat32||![array.shape isEqualToArray:shape]||array.strides.count!=4)return error("Unexpected Backbone prediction shape");
            const auto* data=static_cast<const float*>(array.dataPointer);
            std::size_t strides[4];for(unsigned k=0;k<4;++k){if(array.strides[k].longLongValue<=0)return error("Invalid Backbone output stride");strides[k]=array.strides[k].unsignedLongValue;}
            result[i].resize(2*192*h*w);
            for(std::size_t n=0;n<2;++n)for(std::size_t c=0;c<192;++c)for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x){
                float value=data[n*strides[0]+c*strides[1]+y*strides[2]+x*strides[3]];
                if(!std::isfinite(value))return error("Nonfinite Backbone output");
                result[i][((n*192+c)*h+y)*w+x]=value;
            }
        }
        return result;
    }
}
}  // namespace panostitchkit
