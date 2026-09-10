#include "panostitchkit/high_precision_pipeline.hpp"
#include "panostitchkit/stitcher.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "fixtures/high_precision_area_fixture.hpp"
#include "fixtures/high_precision_pipeline_golden.hpp"
#include "fixtures/high_precision_product_golden.hpp"
static_assert(hp_product_fixture::hashes[0] == hp_pipeline_fixture::golden[2]);
static_assert(hp_product_fixture::hashes[1] == hp_pipeline_fixture::golden[5]);
#include <mach-o/dyld.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
std::uint64_t hash(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t value = 14695981039346656037ULL;
    for (auto byte : bytes) value = (value ^ byte) * 1099511628211ULL;
    return value;
}
void noPrivate() {
    for (unsigned i = 0; i < _dyld_image_count(); ++i) {
        std::string path = _dyld_get_image_name(i);
        for (auto name : {"DJI Studio.app", "ml_fis", "libdInfer", "openmcv2", "DualStitcher", "libMNN"})
            require(path.find(name) == std::string::npos, "Private runtime loaded");
    }
}

// A flat field has no geometric edge to hide a colour discontinuity. Run the
// real HP models, then join their strip to the two original images in Cylinder.
// Both borders must stay continuous even with unequal exposure/white balance.
void checkCompensatedBoundaries(panostitchkit::DjiHighPrecisionPipeline& pipeline) {
    using namespace panostitchkit;
    constexpr std::size_t width = 3840, height = 384, source_height = width / 2;
    const std::array<std::array<unsigned char, 3>, 2> rgb{{{96, 112, 144}, {128, 104, 120}}};
    std::array<Image, 2> inputs;
    std::array<Rgba16FloatImage, 2> originals;
    for (unsigned eye = 0; eye < 2; ++eye) {
        auto image = Image::allocate(width, height, PixelFormat::bgra8);
        auto original = Rgba16FloatImage::allocate(32, source_height);
        require(image.ok() && original.ok(), "Flat-field allocation failed");
        inputs[eye] = std::move(image).value();
        originals[eye] = std::move(original).value();
        for (std::size_t i = 0; i < width * height; ++i) {
            for (unsigned c = 0; c < 3; ++c)
                inputs[eye].pixels[i * 4 + (2 - c)] = rgb[eye][c];
            inputs[eye].pixels[i * 4 + 3] = 255;
        }
        for (std::size_t i = 0; i < 32 * source_height; ++i) {
            for (unsigned c = 0; c < 3; ++c)
                originals[eye].half_bits[i * 4 + c] = encodeIeee754Binary16(rgb[eye][c] / 255.0f);
            originals[eye].half_bits[i * 4 + 3] = encodeIeee754Binary16(1.0f);
        }
    }
    DjiEisDualCameraCpuMesh mesh;
    mesh.width = mesh.height = 2;
    mesh.master = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    mesh.slave = mesh.master;
    DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.2f;
    options.effect_control = {int(source_height), 0};
    DjiAiCompensationAnalyzer analyzer;
    require(analyzer.initialize(width, height, 0).ok(), "Flat-field analyzer init failed");
    pipeline.resetHistory();
    for (unsigned frame = 0; frame < 2; ++frame) {
        auto result = pipeline.stitchWithCompensationParameters(inputs[0].view(), inputs[1].view(), analyzer);
        if (!result) throw std::runtime_error(result.status().message);
        auto& cpst = result.value().compensation.cylinder_cpst;
        float gain_change = 0;
        for (const auto* values : {&cpst.y00, &cpst.cr00, &cpst.cb00, &cpst.y01, &cpst.cr01, &cpst.cb01})
            for (float value : *values) gain_change = std::max(gain_change, std::abs(value - 1.0f));
        require(gain_change > 0.05f, "Flat-field fixture did not exercise colour compensation");
        auto rendered = renderDjiEisCpuCylinderRgba16Float(mesh, originals[0].view(), originals[1].view(),
            result.value().image.view(), 32, source_height, cpst, options);
        if (!rendered) throw std::runtime_error(rendered.status().message);
        float maximum_jump = 0;
        for (std::size_t row : {source_height * 2 / 5, source_height * 3 / 5})
            for (std::size_t x : {8, 16, 24})
                for (unsigned c = 0; c < 3; ++c) {
                    const auto& pixels = rendered.value().half_bits;
                    const float above = decodeIeee754Binary16(pixels[((row - 1) * 32 + x) * 4 + c]);
                    const float below = decodeIeee754Binary16(pixels[(row * 32 + x) * 4 + c]);
                    maximum_jump = std::max(maximum_jump, std::abs(above - below) * 255.0f);
                }
        std::cout << "HP boundary frame=" << frame << " max_rgb_jump=" << maximum_jump << "/255\n" << std::flush;
        // Warp/tensor packing and the BGRA8 strip each quantize the image;
        // allow three code values, well below the uncorrected border step.
        require(maximum_jump < 3.0f, "HighPrecision strip and Cylinder compensation are discontinuous");
        require(pipeline.frameCount() == frame + 1 && analyzer.frameCount() == frame + 1,
                "Flat-field image and compensation histories diverged");
    }
}
}
int main() try {
    using namespace panostitchkit;
    noPrivate();
    DjiHighPrecisionPipeline pipeline;
    require(!pipeline.ready() && !pipeline.pending() && pipeline.frameCount() == 0, "Initial state incorrect");
    require(!pipeline.stepA({}, {}) && !pipeline.stepB({}, {}), "Uninitialized pipeline executed");
    DjiHighPrecisionPipelineOptions options;
    options.model_root = (std::filesystem::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT) /
                          "ml_fis.framework/Resources/model").string();
    options.width = 3840;
    options.height = 384;
    auto status = pipeline.initialize(options);
    if (!status) throw std::runtime_error(status.message);
    checkCompensatedBoundaries(pipeline);
    std::array<Image, 2> reference;
    // Two successful frames exercise actual temporal inference. Replay after a
    // reset also verifies rejected calls never advance the history.
    for (unsigned replay = 0; replay < 2; ++replay) {
        pipeline.resetHistory();
        require(pipeline.ready() && !pipeline.pending() && pipeline.frameCount() == 0, "History reset incorrect");
        for (unsigned frame = 0; frame < 2; ++frame) {
            auto a = hp_area_fixture::input(3840, 384, true, frame);
            auto b = hp_area_fixture::input(3840, 384, true, frame + 1);
            const auto aBytes = a.bytes, bBytes = b.bytes;
            require(!pipeline.stepB(a.view(), b.view()), "StepB accepted without StepA");
            auto invalid = a.view();
            invalid.width = 1;
            require(!pipeline.stepA(invalid, b.view()) && pipeline.frameCount() == frame, "Invalid StepA advanced state");
            Result<Image> result = Status::error(ErrorCode::invalid_argument, "Not executed");
            if (replay == 0) {
                auto warped = pipeline.stepA(a.view(), b.view());
                if (!warped) throw std::runtime_error(warped.status().message);
                for (unsigned eye = 0; eye < 2; ++eye)
                    require(hash(warped.value()[eye].pixels) == hp_pipeline_fixture::golden[frame*3+eye], "Original complete StepA golden mismatch");
                require(pipeline.pending() && pipeline.frameCount() == frame, "StepA prematurely committed history");
                require(!pipeline.stepA(a.view(), b.view()), "Second StepA replaced pending frame");
                require(!pipeline.stepB(invalid, b.view()) && pipeline.pending(), "Invalid StepB discarded pending frame");
                result = pipeline.stepB(warped.value()[0].view(), warped.value()[1].view());
            } else {
                DjiStudioStitchOptions dispatch;
                dispatch.high_precision = true;
                dispatch.compensate = false;
                dispatch.high_precision_pipeline = &pipeline;
                // HighPrecision takes priority over the ordinary stitch type.
                dispatch.stitch_type = 0;
                auto rejected = dispatch;
                rejected.compensate = true;
                require(!stitchExtractedDjiSeamsWithDjiStudioDispatch(a.view(), b.view(), rejected), "Missing source compensation silently bypassed");
                DjiHighPrecisionHost legacy;
                rejected = dispatch;
                rejected.high_precision_host = &legacy;
                require(!stitchExtractedDjiSeamsWithDjiStudioDispatch(a.view(), b.view(), rejected), "Ambiguous backend accepted");
                require(pipeline.frameCount() == frame && !pipeline.pending(), "Rejected dispatch altered pipeline");
                auto dispatched = stitchExtractedDjiSeamsWithDjiStudioDispatch(a.view(), b.view(), dispatch);
                if (!dispatched) throw std::runtime_error(dispatched.status().message);
                require(dispatched.value().used_high_precision && !dispatched.value().high_precision_compensated, "Incorrect source dispatch flags");
                result = std::move(dispatched.value().seam);
            }
            if (!result) throw std::runtime_error(result.status().message);
            require(hash(result.value().pixels) == hp_pipeline_fixture::golden[frame*3+2], "Original complete StepB golden mismatch");
            require(!pipeline.pending() && pipeline.frameCount() == frame + 1, "Successful StepB did not commit");
            require(result.value().format == PixelFormat::bgra8 && result.value().width == 3840 && result.value().height == 384, "Output contract changed");
            require(a.bytes == aBytes && b.bytes == bBytes, "Pipeline modified caller images");
            if (replay == 0) reference[frame] = std::move(result).value();
            else require(reference[frame].pixels == result.value().pixels, "Reset replay or split/stitch output differs");
            noPrivate();
            std::cout << "HighPrecision pipeline replay=" << replay << " frame=" << frame << " passed\n" << std::flush;
        }
    }
    pipeline.resetHistory();
    DjiAiCompensationAnalyzer analyzer;
    require(bool(analyzer.initialize(3840, 384, 0)), "Analyzer init failed");
    DjiAiCompensationAnalyzer wrongSize;
    require(bool(wrongSize.initialize(6000, 600, 0)), "Wrong-size fixture init failed");
    for (unsigned frame = 0; frame < 2; ++frame) {
        auto first = hp_area_fixture::input(3840, 384, true, frame);
        auto second = hp_area_fixture::input(3840, 384, true, frame + 1);
        if (frame == 0) {
            require(!pipeline.stitchWithCompensationParameters(first.view(), second.view(), wrongSize), "Mismatched analyzer accepted");
            require(!pipeline.pending() && pipeline.frameCount() == 0 && wrongSize.frameCount() == 0, "Failed analysis committed history");
        }
        auto analyzed = pipeline.stitchWithCompensationParameters(first.view(), second.view(), analyzer);
        if (!analyzed) throw std::runtime_error(analyzed.status().message);
        require(hash(analyzed.value().image.pixels) != hp_product_fixture::hashes[frame], "Compensated HP path returned uncorrected StepB output");
        require(analyzed.value().compensation.cylinder_cpst.valid &&
                analyzed.value().compensation.cylinder_cpst.factor_width == 3840,
                "Missing CPST for outer renderer");
        const auto& cpst = analyzed.value().compensation.cylinder_cpst;
        const std::vector<float>* parameters[] = {
            &cpst.y00, &cpst.cr00, &cpst.cb00, &cpst.y01, &cpst.cr01, &cpst.cb01,
            &cpst.alpha00, &cpst.alpha01, &cpst.mean_gray00, &cpst.mean_gray01};
        for (unsigned k = 0; k < 10; ++k) {
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(parameters[k]->data());
            std::uint64_t hash = 14695981039346656037ULL;
            for (std::size_t i = 0; i < parameters[k]->size()*4; ++i)
                hash = (hash ^ bytes[i]) * 1099511628211ULL;
            require(hash == hp_product_fixture::cpst_hashes[frame*10+k], "Original product CPST mismatch");
        }
        require(pipeline.frameCount() == frame + 1 && analyzer.frameCount() == frame + 1,
                "Image and analysis histories diverged");
        noPrivate();
    }
    auto a = hp_area_fixture::input(3840, 384, true, 0);
    auto pending = pipeline.stepA(a.view(), a.view());
    require(pending.ok() && pipeline.pending(), "Cannot prepare reset fixture");
    pipeline.resetHistory();
    require(!pipeline.pending() && pipeline.frameCount() == 0 && !pipeline.stepB(a.view(), a.view()), "Reset retained pending frame");
    options.width = 100;
    require(!pipeline.initialize(options) && !pipeline.ready(), "Failed reinitialization retained model");
    pipeline.reset();
    noPrivate();
    std::cout << "Source HighPrecision native StepA/StepB goldens, compensated boundaries, state and replay passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
