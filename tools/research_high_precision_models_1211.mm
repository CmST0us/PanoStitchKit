// DJI 1.2.11 HighPrecision resource/model audit, excluded from SDK build.
// Args: model_root report.json [libdInfer.dylib] [--decode-only].
// Omit the library for source-only loading.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include "panostitchkit/dji_model_resource.hpp"
namespace fs = std::filesystem;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
std::vector<uint8_t> read(const fs::path& path) {
    std::ifstream f(path, std::ios::binary); require(bool(f), "Cannot read resource");
    return {std::istreambuf_iterator<char>(f), {}};
}
std::string sha(const std::vector<uint8_t>& bytes) {
    unsigned char digest[32]; CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest);
    std::ostringstream s; for (auto b : digest) s << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    return s.str();
}
struct Scratch { fs::path path; ~Scratch() { std::error_code e; fs::remove_all(path, e); } };
void noPrivate() {
    for (unsigned i = 0; i < _dyld_image_count(); ++i) {
        std::string path = _dyld_get_image_name(i);
        for (auto name : {"DJI Studio.app", "DualStitcher", "libdInfer", "ml_fis", "libMNN", "openmcv2"})
            require(path.find(name) == std::string::npos, "Source-only process loaded private library");
    }
}
NSArray* schema(NSDictionary<NSString*, MLFeatureDescription*>* descriptions) {
    NSMutableArray* result = [NSMutableArray array];
    for (NSString* name in [[descriptions allKeys] sortedArrayUsingSelector:@selector(compare:)]) {
        MLFeatureDescription* d = descriptions[name];
        require(d.type == MLFeatureTypeMultiArray, "Unexpected feature type");
        [result addObject:@{@"name":name, @"shape":d.multiArrayConstraint.shape,
                           @"dtype":@(d.multiArrayConstraint.dataType)}];
    }
    return result;
}
int main(int argc, char** argv) try { @autoreleasepool {
    require(argc >= 3 && argc <= 5, "Usage: model_root report.json [libdInfer.dylib] [--decode-only]");
    const bool decodeOnly = std::string(argv[argc-1]) == "--decode-only";
    const bool hasNative = argc >= 4 && std::string(argv[3]) != "--decode-only";
    require(argc != 5 || (hasNative && decodeOnly), "Unexpected extra argument");
    using Decode = std::string(*)(unsigned char*, std::size_t, const std::string&);
    Decode native = nullptr;
    if (hasNative) {
        require(sha(read(argv[3])) == "41803ee482109bd3c11f4aabc31ce939607a9edf66cc50387331885d455381d3", "Wrong dInfer version");
        void* lib = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL); if (!lib) throw std::runtime_error(dlerror());
        native = reinterpret_cast<Decode>(dlsym(lib, "_ZN6dInfer13DecryptBufferEPhmRKNSt3__112basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEE"));
        require(native, "Missing native decoder");
    } else noPrivate();
    std::string pattern = (fs::temp_directory_path()/"pano-hp-models-XXXXXX").string();
    std::vector<char> temp(pattern.begin(), pattern.end()); temp.push_back(0);
    require(mkdtemp(temp.data()), "Cannot create temporary directory"); Scratch scratch{temp.data()};
    NSMutableArray* models = [NSMutableArray array]; size_t bytes = 0, files = 0;
    for (const char* name : {"NNBackbone", "NNFlow", "PostProcesser+WithoutBlending_384x3840",
                            "PostProcesser+OnlyBlending_384x3840", "PostProcesser+WithoutBlending_600x6000",
                            "PostProcesser+OnlyBlending_600x6000", "PostProcesser+WithoutBlending_768x7680",
                            "PostProcesser+OnlyBlending_768x7680"}) { @autoreleasepool {
        const std::string package = std::string(name) + ".mlmodelc";
        fs::path root = scratch.path/package; NSMutableArray* resources = [NSMutableArray array];
        for (const char* file : {"analytics/coremldata.bin", "coremldata.bin", "metadata.json", "model.mil", "weights/weight.bin"}) {
            auto encoded = read(fs::path(argv[1])/package/(std::string(file)+".eng.enc"));
            auto decoded = panostitchkit::decodeDjiDInferModelResource(encoded.data(), encoded.size());
            require(decoded.ok(), "Source decoder failed");
            if (native) {
                auto expected = native(encoded.data(), encoded.size(), "c$2B!6D?VJp6Hacu");
                require(expected.size() == decoded.value().size() &&
                        memcmp(expected.data(), decoded.value().data(), expected.size()) == 0, "Native decode mismatch");
            }
            fs::path output = root/file; fs::create_directories(output.parent_path());
            std::ofstream out(output, std::ios::binary); out.write(reinterpret_cast<const char*>(decoded.value().data()), decoded.value().size());
            out.close(); require(bool(out), "Cannot write decoded model");
            [resources addObject:@{@"path":@(file), @"bytes":@(decoded.value().size()),
                                   @"encoded_sha256":@(sha(encoded).c_str()), @"decoded_sha256":@(sha(decoded.value()).c_str())}];
            bytes += decoded.value().size(); ++files;
        }
        if (decodeOnly) {
            [models addObject:@{@"name":@(name), @"resources":resources}];
            std::cout << "decoded=" << name << '\n' << std::flush;
            continue;
        }
        NSError* error = nil; MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
        config.computeUnits = MLComputeUnitsAll;
        MLModel* model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(root.c_str())] configuration:config error:&error];
        if (!model) throw std::runtime_error(error.localizedDescription.UTF8String);
        [models addObject:@{@"name":@(name), @"inputs":schema(model.modelDescription.inputDescriptionsByName),
                            @"outputs":schema(model.modelDescription.outputDescriptionsByName), @"resources":resources}];
        std::cout << "loaded=" << name << '\n' << std::flush;
        [config release];
    }}
    if (!native) noPrivate();
    NSDictionary* report = @{@"version":@"1.2.11-build28782", @"native_decode_compared":@(native != nullptr),
                             @"files":@(files), @"decoded_bytes":@(bytes), @"models_loaded":@(!decodeOnly), @"models":models};
    NSError* error = nil; NSData* json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys error:&error];
    require(json && [json writeToFile:@(argv[2]) atomically:YES], "Cannot write report");
    std::cout << "models=8 files=" << files << " decoded_bytes=" << bytes << " native_compared=" << (native != nullptr) << '\n';
    return 0;
}} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
