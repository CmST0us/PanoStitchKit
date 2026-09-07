#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "panostitchkit/status.hpp"
#include "panostitchkit/flow.hpp"

namespace panostitchkit {

// 1.2.11 hwc2chw_compute for an already resized 960x96 RGBA8/BGRA8 image.
// Uses system Metal UNORM reads, alpha >0.5, and RGB *255 into planar floats.
// Does not perform resize, Gaussian filtering, or model normalization.
Result<std::vector<float>> packDjiAiCoreMlInput(ConstImageView image);

// Explicit system Core ML compute policy. Changing this can change model bits.
enum class DjiCoreMlComputeUnits { cpu_only = 0, cpu_and_gpu = 1, all = 2, cpu_and_neural_engine = 3 };

struct DjiPisFlowAiCoreMlOutput {
    // out0/out1, each contiguous NCHW [1,2,48,480], original IEEE binary16 bits.
    std::array<std::vector<std::uint16_t>, 2> half_bits;
};

// 1.2.11 chw2hwc_compute_half: preserves binary16 values and interleaves the
// two planar components. Output remains on the 480x48 model grid, without scaling.
Result<DjiPisFlowAiModelOutput> decodeDjiPisFlowAiCoreMlOutput(
    const DjiPisFlowAiCoreMlOutput& output);

// Source implementation of the ordinary AI model execution stage. Uses only
// system Core ML and the locked graph/weights; never loads DJI libraries.
// Inputs are post-resize planar [1,3,96,960] float pixel values in [0,255].
// The model graph performs normalization. No crop, resize, temporal flow,
// compensation, or fusion is implied by this model-only interface.
class DjiPisFlowAiCoreMlModel {
public:
    DjiPisFlowAiCoreMlModel();
    ~DjiPisFlowAiCoreMlModel();
    DjiPisFlowAiCoreMlModel(const DjiPisFlowAiCoreMlModel&) = delete;
    DjiPisFlowAiCoreMlModel& operator=(const DjiPisFlowAiCoreMlModel&) = delete;
    // Directory abc023476389def0.mlmodelc containing the five .eng.enc files.
    // Caller selects policy explicitly until old-version product routing is audited.
    Status initialize(const std::string& encrypted_model_directory, DjiCoreMlComputeUnits units);
    Result<DjiPisFlowAiCoreMlOutput> predict(
        const std::vector<float>& first_nchw, const std::vector<float>& second_nchw);
    // Already resized 960x96 model images. Applies native alpha/UNORM packing
    // before inference; no resize or Gaussian stage is implied.
    Result<DjiPisFlowAiCoreMlOutput> predictImages(ConstImageView first, ConstImageView second);
    void reset() noexcept;
    bool ready() const noexcept;
private:
    Result<DjiPisFlowAiCoreMlOutput> predictValidated(const std::vector<float>& first,const std::vector<float>& second);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
