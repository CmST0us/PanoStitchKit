#pragma once
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "panostitchkit/seam.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/edge_compensation.hpp"
namespace panostitchkit {
struct DjiAiFlowFrame {
    FlowField flow;
    DynamicSeamResult seam;
    std::vector<std::int32_t> render_seam;
};
// Ordinary AI Sep post-inference control flow, DJI Studio 1.2.11.
// One serial instance per clip. Model flow is decoded 480x48 bidirectional flow;
// prepared images come from prepareDjiAiImages for the requested motion grid.
// Validation failures preserve history; a device failure after temporal processing
// clears both histories to prevent a partially advanced clip.
// Render dimensions are explicit until the complete host geometry is connected.
class DjiAiFlowPostprocessor {
public:
    Result<DjiAiFlowFrame> process(const DjiAiPreparedImages& images,
        const DjiPisFlowAiModelOutput& model_flow,
        std::size_t render_width, std::size_t render_height);
    void reset() noexcept;
    std::size_t frameCount() const noexcept { return temporal_.frameCount(); }
private:
    DjiDynamicSeamFinder seam_;
    DjiAiFusedTemporalFilter temporal_;
    std::size_t width_ = 0, height_ = 0;
};
struct DjiAiAlignedFrame {
    DjiAiFlowFrame estimate;
    std::array<Image,2> images;
};

// Complete ordinary AI flow estimation from two projected overlap images.
// Includes default image preparation, Core ML inference, decode and postprocess.
// Does not project raw fisheye frames, warp the panorama, or apply compensation.
class DjiAiFlowEstimator {
public:
    Status initialize(const std::string& encrypted_model_directory,
        DjiCoreMlComputeUnits units, std::size_t flow_width, std::size_t flow_height,
        std::size_t render_width, std::size_t render_height);
    Result<DjiAiFlowFrame> process(ConstImageView first, ConstImageView second);
    // Input overlap images must match initialized render dimensions. Includes
    // per-frame alpha thresholds and native displacement scaling, then warp.
    // A warp failure clears clip history; the loaded model remains usable.
    Result<DjiAiAlignedFrame> processAndWarp(ConstImageView first, ConstImageView second);
    // Retain the loaded model, start a new clip.
    void resetTemporalState() noexcept;
    // Release model resources and all history. Reinitialize before process().
    void reset() noexcept;
    bool ready() const noexcept { return model_.ready(); }
    std::size_t frameCount() const noexcept { return postprocessor_.frameCount(); }
private:
    DjiPisFlowAiCoreMlModel model_;
    DjiAiFlowPostprocessor postprocessor_;
    std::size_t flow_width_ = 0, flow_height_ = 0;
    std::size_t render_width_ = 0, render_height_ = 0;
    std::size_t input_width_ = 0, input_height_ = 0;
    PixelFormat input_format_ = PixelFormat::rgba8;
};

struct DjiAiStitchedOverlap {
    DjiAiFlowFrame estimate;
    DjiWarpedMaskBoundaries boundaries;
    DjiAiCompensatedBlend blended;
};
// 1.2.11 cropped ordinary AI layout: upper[0,H-h), blended[0,h),
// lower[h,H), yielding width x (2*H-h). Byte-preserving, no resampling.
Result<Image> assembleDjiAiProjectedPanorama(ConstImageView upper,ConstImageView lower,ConstImageView blended_overlap);
struct DjiAiProjectedPanorama {
    DjiAiStitchedOverlap overlap;
    Image image;
};
// Ordinary compensated AI Sep route, from already projected RGBA/BGRA8
// overlaps, or full projected eye images via processProjected.
// Does not include NNColor or raw fisheye projection/EIS.
// One serial instance per clip. A failure after flow advancement resets all
// temporal histories, retaining the model and configured geometry.
class DjiAiOverlapStitcher {
public:
    Status initialize(const std::string& encrypted_model_directory,
        DjiCoreMlComputeUnits units, std::size_t flow_width, std::size_t flow_height,
        std::size_t render_width, std::size_t render_height,
        std::int32_t device_type, std::int32_t preceding_overlap=0);
    Result<DjiAiStitchedOverlap> process(ConstImageView first, ConstImageView second, bool use_lsc=false);
    // Full projected eye images of equal width/height. Crops bottom h rows
    // of the upper eye and top h of the lower eye, where h is render_height.
    Result<DjiAiProjectedPanorama> processProjected(ConstImageView upper,ConstImageView lower,bool use_lsc=false);
    void resetTemporalState();
    void reset() noexcept;
    bool ready() const noexcept {return estimator_.ready() && compensation_.ready();}
    std::size_t frameCount() const noexcept {return compensation_.frameCount();}
private:
    DjiAiFlowEstimator estimator_;
    DjiAiCompensationAnalyzer compensation_;
    std::int32_t device_type_=0;
    std::size_t render_width_=0,render_height_=0,projected_height_=0;
};

}
