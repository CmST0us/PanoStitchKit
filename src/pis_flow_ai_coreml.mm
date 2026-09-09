#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/dji_model_resource.hpp"
#include "internal/verified_model_cache.hpp"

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
constexpr std::size_t kInputCount = 3 * 96 * 960;
struct Resource { const char* path; const char* sha256; };
constexpr Resource resources[] = {
    {"analytics/coremldata.bin", "a7dd72cc3d940c243ee2f64c505dca04dd131254cfc0b58fa8132cee98e9029c"},
    {"coremldata.bin", "df1641e45955caea650d04d50c5f8b5ddd8d63cf6599eb5bab9767ff0d77066e"},
    {"metadata.json", "e57021052a77d713a90baa4e9a946e397dcec050c307ff9f542a0781203549fb"},
    {"model.mil", "c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c"},
    {"weights/weight.bin", "d991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652"}
};
Status error(const std::string& message, NSError* detail = nil) {
    return Status::error(ErrorCode::invalid_format, message +
        (detail ? std::string(": ") + detail.localizedDescription.UTF8String : ""));
}
Result<std::vector<std::uint8_t>> readResource(const fs::path& path, const char* expected) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return Status::error(ErrorCode::io_error, "Cannot read model resource: " + path.string());
    const auto length = stream.tellg();
    if (length <= 0 || length > 64 * 1024 * 1024) return error("Invalid ordinary model resource size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), length)) return error("Incomplete model resource");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
    std::ostringstream hex;
    for (auto byte : digest) hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
    if (hex.str() != expected) return error("Unknown ordinary model resource fingerprint: " + path.string());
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

struct DjiPisFlowAiCoreMlModel::Impl {
    MLModel* model = nil;
    fs::path scratch;
    ~Impl() {
        [model release];
        std::error_code ignored;
        if (!scratch.empty()) fs::remove_all(scratch, ignored);
    }
};
DjiPisFlowAiCoreMlModel::DjiPisFlowAiCoreMlModel() = default;
DjiPisFlowAiCoreMlModel::~DjiPisFlowAiCoreMlModel() = default;
void DjiPisFlowAiCoreMlModel::reset() noexcept { impl_.reset(); }
bool DjiPisFlowAiCoreMlModel::ready() const noexcept { return impl_ && impl_->model; }
Result<DjiAiModelDmaInput> DjiPisFlowAiCoreMlModel::acquireDmaInput() {
    return Status::error(ErrorCode::unsupported,"Native DMA model input requires Linux RKNN");
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictDmaInput(const DjiAiModelDmaInput&) {
    return Status::error(ErrorCode::unsupported,"Native DMA model input requires Linux RKNN");
}
Status DjiPisFlowAiCoreMlModel::initializeRknn(const std::string&) {
    return Status::error(ErrorCode::unsupported,"RKNN is available only on the Linux RK3588 backend");
}
Status DjiPisFlowAiCoreMlModel::initializeRknnInt8(const std::string&) {
    reset();return Status::error(ErrorCode::unsupported,"RKNN is available only on the Linux RK3588 backend");
}
Status DjiPisFlowAiCoreMlModel::initializeMnn(const std::string&,bool) {
    reset();return Status::error(ErrorCode::unsupported,"Ordinary MNN inference is available on Linux builds only");
}

Status DjiPisFlowAiCoreMlModel::initializeOpenGlEs(const std::string& directory,bool) {
    reset();
    if(directory.empty())return Status::error(ErrorCode::invalid_argument,"Model directory required");
    return Status::error(ErrorCode::unsupported,"GLES ordinary inference is available on Linux builds only");
}

Status DjiPisFlowAiCoreMlModel::initialize(const std::string& directory, DjiCoreMlComputeUnits units) {
    reset();
    if (directory.empty() || static_cast<int>(units) < 0 || static_cast<int>(units) > 3)
        return Status::error(ErrorCode::invalid_argument, "Model directory and valid compute policy required");
    if (@available(macOS 13.0, *)) {
        @autoreleasepool {
            try {
                auto next = std::make_unique<Impl>();
                std::string pattern = (fs::temp_directory_path() / "panostitchkit-coreml-XXXXXX").string();
                std::vector<char> writable(pattern.begin(), pattern.end()); writable.push_back('\0');
                if (!mkdtemp(writable.data())) return Status::error(ErrorCode::io_error, "Cannot create Core ML model directory");
                next->scratch = writable.data();
                const auto decoded_root = next->scratch / "ordinary.mlmodelc";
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
                if (!next->model) return error("Core ML could not load ordinary model", detail);
                auto description = next->model.modelDescription;
                if (!descriptionMatches(description.inputDescriptionsByName, @[@"in0", @"in1"],
                                        @[@1, @3, @96, @960], MLMultiArrayDataTypeFloat32) ||
                    !descriptionMatches(description.outputDescriptionsByName, @[@"out0", @"out1"],
                                        @[@1, @2, @48, @480], MLMultiArrayDataTypeFloat16))
                    return error("Unexpected ordinary Core ML tensor contract");
                impl_ = std::move(next);
                return Status::success();
            } catch (const fs::filesystem_error& exception) {
                return Status::error(ErrorCode::io_error, exception.what());
            }
        }
    }
    return Status::error(ErrorCode::unsupported, "Ordinary Core ML model requires macOS 13 or newer");
}

Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predict(
    const std::vector<float>& first, const std::vector<float>& second) {
    if (!ready()) return Status::error(ErrorCode::invalid_argument, "Core ML model is not initialized");
    for (const auto* input : {&first, &second}) {
        if (input->size() != kInputCount || !std::all_of(input->begin(), input->end(),
            [](float value) { return std::isfinite(value) && value >= 0.0F && value <= 255.0F; }))
            return Status::error(ErrorCode::invalid_argument, "Expected finite NCHW [1,3,96,960] pixels in [0,255]");
    }
    return predictValidated(first,second);
}
Result<DjiPisFlowAiCoreMlOutput> DjiPisFlowAiCoreMlModel::predictValidated(
    const std::vector<float>& first,const std::vector<float>& second) {
    @autoreleasepool {
        NSError* detail = nil;
        NSMutableDictionary* features = [NSMutableDictionary dictionary];
        const std::vector<float>* inputs[] = {&first, &second};
        for (int i = 0; i < 2; ++i) {
            // Synchronous prediction holds the caller-owned contiguous storage alive.
            MLMultiArray* array = [[[MLMultiArray alloc] initWithDataPointer:const_cast<float*>(inputs[i]->data())
                shape:@[@1, @3, @96, @960] dataType:MLMultiArrayDataTypeFloat32
                strides:@[@276480, @92160, @960, @1] deallocator:nil error:&detail] autorelease];
            if (!array) return error("Cannot wrap ordinary model input", detail);
            features[i == 0 ? @"in0" : @"in1"] = [MLFeatureValue featureValueWithMultiArray:array];
        }
        MLDictionaryFeatureProvider* provider = [[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:features error:&detail] autorelease];
        if (!provider) return error("Cannot create model input features", detail);
        id<MLFeatureProvider> predicted = [impl_->model predictionFromFeatures:provider error:&detail];
        if (!predicted) return error("Core ML ordinary model prediction failed", detail);
        DjiPisFlowAiCoreMlOutput result;
        for (int i = 0; i < 2; ++i) {
            MLMultiArray* array = [predicted featureValueForName:i == 0 ? @"out0" : @"out1"].multiArrayValue;
            if (!array || array.dataType != MLMultiArrayDataTypeFloat16 ||
                ![array.shape isEqualToArray:@[@1, @2, @48, @480]] || array.strides.count != 4)
                return error("Unexpected ordinary model output array");
            const auto* data = static_cast<const std::uint16_t*>(array.dataPointer);
            const auto s1 = array.strides[1].unsignedLongValue, s2 = array.strides[2].unsignedLongValue,
                       s3 = array.strides[3].unsignedLongValue;
            auto& packed = result.half_bits[i]; packed.resize(2 * 48 * 480);
            for (std::size_t c = 0; c < 2; ++c) for (std::size_t y = 0; y < 48; ++y)
                for (std::size_t x = 0; x < 480; ++x) {
                    const auto value = data[c*s1 + y*s2 + x*s3];
                    if ((value & 0x7c00U) == 0x7c00U) return error("Nonfinite ordinary model output");
                    packed[(c*48+y)*480+x] = value;
                }
        }
        return result;
    }
}
}  // namespace panostitchkit
