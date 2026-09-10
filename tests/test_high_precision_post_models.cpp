#include "fixtures/high_precision_post_fixture.hpp"
#include "fixtures/high_precision_post_golden.hpp"
#include <mach-o/dyld.h>
#include <filesystem>
#include <iostream>
#include <limits>

namespace {
void require(bool b, const char* message) {
    if (!b) throw std::runtime_error(message);
}
void noPrivate() {
    for (unsigned i = 0; i < _dyld_image_count(); ++i) {
        std::string path = _dyld_get_image_name(i);
        for (auto name : {"DJI Studio.app", "ml_fis", "libdInfer", "openmcv2", "DualStitcher", "libMNN"})
            require(path.find(name) == std::string::npos, "Private runtime loaded");
    }
}
std::array<std::uint64_t, 6> inputHashes(const hp_post_fixture::Input& in) {
    return {hp_post_fixture::hash(in.images[0]), hp_post_fixture::hash(in.images[1]),
            hp_post_fixture::hash(in.flows[0]), hp_post_fixture::hash(in.flows[1]),
            hp_post_fixture::hash(in.masks[0]), hp_post_fixture::hash(in.masks[1])};
}
}
int main() try {
    using namespace panostitchkit;
    using namespace hp_post_fixture;
    noPrivate();
    const auto root = (std::filesystem::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT) /
                       "ml_fis.framework/Resources/model").string();
    DjiHighPrecisionPostModels model;
    require(!model.ready() && !model.warp({}, {}, {}) && !model.blend({}, {}), "Uninitialized model accepted input");
    std::size_t index = 0;
    for (const auto& size : sizes) {
        auto status = model.initialize(root, size[0], size[1], DjiCoreMlComputeUnits::cpu_and_gpu);
        if (!status) throw std::runtime_error(status.message);
        for (unsigned trial = 0; trial < 2; ++trial) {
            auto in = input(size[0], size[1], trial);
            const auto before = inputHashes(in);
            auto warped = model.warp(in.images, in.flows, in.masks);
            if (!warped) throw std::runtime_error(warped.status().message);
            for (const auto& values : warped.value().images)
                require(hash(values) == golden[index++], "Warp image native golden mismatch");
            for (const auto& values : warped.value().masks)
                require(hash(values) == golden[index++], "Warp mask native golden mismatch");
            require(before == inputHashes(in), "Warp modified inputs");
            auto bytes = quantized(warped.value().images, size[0], size[1]);
            const auto imageHash = std::array<std::uint64_t, 2>{hash(bytes[0]), hash(bytes[1])};
            const auto maskHash = std::array<std::uint64_t, 2>{hash(warped.value().masks[0]), hash(warped.value().masks[1])};
            auto blended = model.blend(bytes, warped.value().masks);
            if (!blended) throw std::runtime_error(blended.status().message);
            require(hash(blended.value()) == golden[index++], "Blend native golden mismatch");
            for (unsigned eye = 0; eye < 2; ++eye) {
                require(hash(bytes[eye]) == imageHash[eye], "Blend modified image");
                require(hash(warped.value().masks[eye]) == maskHash[eye], "Blend modified mask");
            }
            if (trial == 0) {
                in.flows[0].pop_back();
                require(!model.warp(in.images, in.flows, in.masks), "Wrong flow shape accepted");
                in.flows[0].push_back(std::numeric_limits<float>::quiet_NaN());
                require(!model.warp(in.images, in.flows, in.masks), "NaN flow accepted");
                bytes[0].pop_back();
                require(!model.blend(bytes, warped.value().masks), "Wrong image shape accepted");
                bytes[0].push_back(0);
                warped.value().masks[0][0] = std::numeric_limits<float>::infinity();
                require(!model.blend(bytes, warped.value().masks), "Nonfinite mask accepted");
            }
            noPrivate();
        }
    }
    require(index == sizeof(golden) / sizeof(golden[0]), "Golden coverage incomplete");
    require(!model.initialize(root, 100, 100, DjiCoreMlComputeUnits::cpu_and_gpu) && !model.ready(), "Invalid size retained old model");
    require(!model.initialize("relative", 3840, 384, DjiCoreMlComputeUnits::cpu_and_gpu), "Relative root accepted");
    require(!model.initialize(root, 3840, 384, static_cast<DjiCoreMlComputeUnits>(99)), "Invalid policy accepted");
    require(!model.initialize(root + "/missing", 3840, 384, DjiCoreMlComputeUnits::cpu_and_gpu) && !model.ready(), "Missing resources accepted");
    model.reset();
    require(!model.ready() && !model.warp({}, {}, {}) && !model.blend({}, {}), "Reset retained models");
    noPrivate();
    std::cout << "HighPrecision Warp/Blend: all three sizes, six native goldens, byte boundary and validation passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
