// Source-only replay of captured 1.2.11 HP product outputs and CPST buffers.
// Run the version-pinned product oracle first; this executable never loads it.
#include "panostitchkit/high_precision_pipeline.hpp"
#include <mach-o/dyld.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
#include <stdexcept>
namespace fs = std::filesystem;
using namespace panostitchkit;
void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void audit() {
    for (unsigned i = 0; i < _dyld_image_count(); ++i) {
        const std::string path = _dyld_get_image_name(i);
        for (auto name : {"DJI Studio.app", "DualStitcher", "PanoPreview",
                          "libdInfer", "libMNN", "ml_fis.framework", "MltTonalEnhance"})
            require(path.find(name) == std::string::npos, "Private image loaded: " + path);
    }
}
std::vector<std::uint8_t> read(const fs::path& path, std::size_t size) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "Cannot read " + path.string());
    std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file), {}};
    require(bytes.size() == size, "Wrong size: " + path.string());
    return bytes;
}
int main(int argc, char** argv) try {
    require(argc == 4, "Usage: source-model-root input-directory native-capture-directory");
    audit();
    unsigned width=0;
    const auto input_size=fs::file_size(fs::path(argv[2])/"0-eye0.bgra");
    for(unsigned candidate:{3840U,6000U,7680U})
        if(input_size==std::size_t(candidate)*(candidate/10)*4)width=candidate;
    require(width!=0,"Unsupported native strip dimensions");
    const unsigned height=width/10;
    for(unsigned frame=0;frame<2;++frame) {
        for(unsigned eye=0;eye<2;++eye)
            require(fs::file_size(fs::path(argv[2])/(std::to_string(frame)+"-eye"+std::to_string(eye)+".bgra"))==input_size,"Input preflight failed");
        require(fs::file_size(fs::path(argv[3])/(std::to_string(frame)+"-seam.bgra"))==input_size,"Native capture preflight failed");
    }
    DjiHighPrecisionPipeline pipeline;
    DjiHighPrecisionPipelineOptions options;
    options.model_root = argv[1]; options.width = width; options.height = height;
    auto status = pipeline.initialize(options);
    require(status.ok(), status.message);
    DjiAiCompensationAnalyzer analyzer;
    require(analyzer.initialize(width, height, 0).ok(), "Analyzer initialization failed");
    std::size_t image_bytes = 0, cpst_words = 0;
    for (unsigned frame = 0; frame < 2; ++frame) {
        std::array<Image, 2> inputs;
        for (unsigned eye = 0; eye < 2; ++eye) {
            auto allocated = Image::allocate(width, height, PixelFormat::bgra8);
            require(allocated.ok(), "Input allocation failed");
            inputs[eye] = std::move(allocated).value();
            inputs[eye].pixels = read(fs::path(argv[2]) /
                (std::to_string(frame) + "-eye" + std::to_string(eye) + ".bgra"),
                inputs[eye].pixels.size());
        }
        auto actual = pipeline.stitchWithCompensationParameters(
            inputs[0].view(), inputs[1].view(), analyzer);
        require(actual.ok(), actual.status().message);
        const auto prefix = std::to_string(frame) + "-";
        const auto& image = actual.value().image;
        require(image.pixels == read(fs::path(argv[3]) / (prefix + "seam.bgra"),
                                    image.pixels.size()), "Native/source image mismatch");
        image_bytes += image.pixels.size();
        const auto& c = actual.value().compensation.cylinder_cpst;
        const std::int32_t extents[] = {c.ext_alpha_h, c.edge_ext_alpha_h};
        auto expected_extents = read(fs::path(argv[3]) / (prefix + "extents.i32"), sizeof(extents));
        require(std::memcmp(extents, expected_extents.data(), sizeof(extents)) == 0,
                "Native/source extents mismatch");
        const char* keys[] = {"y00", "cr00", "cb00", "y01", "cr01", "cb01",
                             "alpha00", "alpha01", "mean_gray00", "mean_gray01"};
        const std::vector<float>* values[] = {&c.y00, &c.cr00, &c.cb00, &c.y01,
            &c.cr01, &c.cb01, &c.alpha00, &c.alpha01, &c.mean_gray00, &c.mean_gray01};
        for (unsigned k = 0; k < 10; ++k) {
            const auto size = values[k]->size() * sizeof(float);
            auto expected = read(fs::path(argv[3]) / (prefix + keys[k] + ".f32"), size);
            require(std::memcmp(values[k]->data(), expected.data(), size) == 0,
                    std::string("Native/source CPST mismatch: ") + keys[k]);
            cpst_words += values[k]->size();
        }
        audit();
        std::cout << "frame=" << frame << " exact=1 private_libraries=0\n" << std::flush;
    }
    std::cout << "image_bytes=" << image_bytes << " cpst_float_words=" << cpst_words
              << " mismatches=0 private_libraries=0\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
