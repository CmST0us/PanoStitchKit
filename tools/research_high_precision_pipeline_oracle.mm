// Original 1.2.11 full ml_fis StepA/StepB oracle. Research only, excluded SDK.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/high_precision_area_fixture.hpp"
namespace fs = std::filesystem;
void require(bool b, const char* message) { if (!b) throw std::runtime_error(message); }
void verify(const char* path, const char* expected) {
    std::ifstream f(path, std::ios::binary); require(bool(f), "Cannot read library");
    std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(f), {}};
    unsigned char digest[32]; CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest);
    std::ostringstream hash; for (auto b : digest) hash << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    require(hash.str() == expected, "Wrong library version");
}
struct Param { std::int32_t type = 2, reserved = 0; std::uint64_t width = 3840, height = 1920, stride = 15360; };
struct Config { const char* cfg; const char* model; const char* log; };
struct NativeSize { std::uint64_t width = 0, height = 0; };
std::uint64_t hash(const std::vector<std::uint8_t>& v) {
    std::uint64_t h = 14695981039346656037ULL;
    for (auto b : v) h = (h ^ b) * 1099511628211ULL;
    return h;
}
int main(int argc, char** argv) try { @autoreleasepool {
    require(argc == 5, "Usage: libdInfer ml_fis Resources golden.hpp");
    verify(argv[1], "41803ee482109bd3c11f4aabc31ce939607a9edf66cc50387331885d455381d3");
    verify(argv[2], "1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b");
    require(dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), "Cannot load dInfer");
    void* lib = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL); if (!lib) throw std::runtime_error(dlerror());
    auto init = reinterpret_cast<int(*)(Param*, Config*, void**)>(dlsym(lib, "ML_ImageStitcherInit"));
    auto info = reinterpret_cast<int(*)(void*, Param*, NativeSize*)>(dlsym(lib, "ML_GetStitcherImageInfo"));
    auto stepA = reinterpret_cast<int(*)(void*, void*, void*, bool, void*, void*)>(dlsym(lib, "ML_ImageStitcherProcessStepA"));
    auto stepB = reinterpret_cast<int(*)(void*, void*, void*, bool, void*)>(dlsym(lib, "ML_ImageStitcherProcessStepB"));
    auto deinit = reinterpret_cast<int(*)(void*)>(dlsym(lib, "ML_ImageStitcherDeInit"));
    require(init && info && stepA && stepB && deinit, "Missing C ABI");
    std::string pattern = (fs::temp_directory_path() / "hp-pipeline-native-XXXXXX").string();
    std::vector<char> tmp(pattern.begin(), pattern.end()); tmp.push_back(0);
    require(mkdtemp(tmp.data()), "Cannot create scratch");
    struct Scratch { fs::path p; ~Scratch() { std::error_code e; fs::remove_all(p, e); } } scratch{tmp.data()};
    fs::copy(fs::path(argv[3]) / "cfg", scratch.p / "cfg", fs::copy_options::recursive);
    fs::copy(fs::path(argv[3]) / "model", scratch.p / "model", fs::copy_options::recursive);
    fs::create_directories(scratch.p / "log");
    auto cfg = (scratch.p / "cfg").string(), model = (scratch.p / "model").string(), log = (scratch.p / "log").string();
    Config config{cfg.c_str(), model.c_str(), log.c_str()}; Param input, output; NativeSize size;
    void* handle = nullptr;
    std::cerr << "Original full HighPrecision Init starting\n" << std::flush;
    int code = init(&input, &config, &handle);
    if (code || !handle) throw std::runtime_error("Original Init failed: " + std::to_string(code));
    require(info(handle, &output, &size) == 0, "GetInfo failed");
    std::cerr << "Native size " << size.width << 'x' << size.height << " output " << output.width << 'x' << output.height << " stride " << output.stride << '\n';
    require(size.width == 3840 && size.height == 384 && output.width == 3840 && output.height == 384 && output.stride == 15360 && output.type == 2, "Changed image contract");
    std::vector<std::uint64_t> hashes;
    for (unsigned frame = 0; frame < 2; ++frame) {
        auto a = hp_area_fixture::input(3840, 384, true, frame);
        auto b = hp_area_fixture::input(3840, 384, true, frame + 1);
        // C ABI consumes packed images, while the shared fixture has padding.
        std::vector<std::uint8_t> inA(3840*384*4), inB(inA.size()), outA(inA.size()), outB(inA.size()), stitched(inA.size());
        for (unsigned y = 0; y < 384; ++y) {
            std::memcpy(inA.data() + y*15360, a.bytes.data() + y*a.stride, 15360);
            std::memcpy(inB.data() + y*15360, b.bytes.data() + y*b.stride, 15360);
        }
        require(stepA(handle, inA.data(), inB.data(), frame == 0, outA.data(), outB.data()) == 0, "Native StepA failed");
        require(stepB(handle, outA.data(), outB.data(), frame == 0, stitched.data()) == 0, "Native StepB failed");
        hashes.push_back(hash(outA)); hashes.push_back(hash(outB)); hashes.push_back(hash(stitched));
        std::cerr << "Original complete frame=" << frame << " hash=" << std::hex << hashes.back() << std::dec << '\n' << std::flush;
    }
    require(deinit(handle) == 0, "DeInit failed");
    std::ofstream f(argv[4]);
    f << "// Original 1.2.11 full ml_fis StepA/StepB, default config, two frames.\n#pragma once\n#include <cstdint>\nnamespace hp_pipeline_fixture { inline constexpr std::uint64_t golden[]={\n";
    for (auto h : hashes) f << "UINT64_C(0x" << std::hex << h << "),\n";
    f << "};}\n"; f.close(); require(bool(f), "Golden write failed");
}} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
