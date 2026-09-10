#pragma once
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "panostitchkit/seam.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "panostitchkit/edge_compensation.hpp"
#include "panostitchkit/metal_bgra8_frame.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include <functional>
namespace panostitchkit {
namespace internal { struct AiEstimatorStages; }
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
    // GLES uses all-policy arithmetic and the model's serial-call lifetime rules.
    Status initialize(const std::string& encrypted_model_directory,
        DjiCoreMlComputeUnits units, std::size_t flow_width, std::size_t flow_height,
        std::size_t render_width, std::size_t render_height, DjiAiInferenceBackend backend);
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
    friend class DjiAiOverlapStitcher;
    friend struct internal::AiEstimatorStages;
    Result<DjiAiFlowFrame> processPrepared(const DjiAiPreparedImages& images,std::size_t width,std::size_t height,PixelFormat format);
    Result<DjiPisFlowAiCoreMlOutput> predictPrepared(const DjiAiPreparedImages&);
    Result<DjiAiFlowFrame> finishPrepared(const DjiAiPreparedImages&,const DjiPisFlowAiCoreMlOutput&,
        std::size_t width,std::size_t height,PixelFormat format);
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
// The returned texture is independently owned and may outlive the stitcher or
// later calls. No full seam image crosses the CPU boundary on this path.
struct DjiAiStitchedGpuOverlap {
    DjiAiFlowFrame estimate;
    DjiWarpedMaskBoundaries boundaries;
    DjiAiCompensationRenderFrame compensation;
    MetalBgra8UnormFrame image;
};
// Compute-session texture lease. The image is consumed on the session's caller
// thread and follows that session's lifetime/reset contract.
struct DjiAiStitchedComputeOverlap {
    DjiAiFlowFrame estimate;
    DjiWarpedMaskBoundaries boundaries;
    DjiAiCompensationRenderFrame compensation;
    GpuBgra8Frame image;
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
// One instance per clip. Combined process methods are serial; a failure after
// flow advancement resets their histories, retaining the model and geometry.
// The advanced two-stage API below requires explicit joining/error recovery.
class DjiAiOverlapStitcher {
public:
    Status initialize(const std::string& encrypted_model_directory,
        DjiCoreMlComputeUnits units, std::size_t flow_width, std::size_t flow_height,
        std::size_t render_width, std::size_t render_height,
        std::int32_t device_type, std::int32_t preceding_overlap=0);
    Status initialize(const std::string& encrypted_model_directory,
        DjiCoreMlComputeUnits units, std::size_t flow_width, std::size_t flow_height,
        std::size_t render_width, std::size_t render_height, std::int32_t device_type,
        std::int32_t predecessor_enable, DjiAiInferenceBackend backend);
    Result<DjiAiStitchedOverlap> process(ConstImageView first, ConstImageView second, bool use_lsc=false);
    // Equivalent final result, with GPU-resident warp/compensation intermediates
    // on Apple and the enabled Linux rendering path. Does not change the model,
    // seam or temporal update cadence.
    Result<DjiAiStitchedOverlap> processForRenderer(ConstImageView first,ConstImageView second,bool use_lsc=false);
    // Inputs must be complete, readable textures on the same Apple device.
    Result<DjiAiStitchedOverlap> processForRenderer(const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,bool use_lsc=false);
    // Advanced prepared-input pipeline: images must come from
    // prepareDjiAiImages or GpuComputeSession::prepareAiImages using BGRA8
    // overlaps of the initialized render size and the initialized flow grid.
    // They remain immutable through this call.
    // Each stage is serial and receives frames in the same order;
    // estimatePrepared(N+1) may overlap renderEstimate(N). Rendering receives
    // the original overlap views and the estimate belonging to that same frame.
    // Estimation owns model/temporal state; rendering owns compensation state
    // and never resets the estimator, even on failure. Join both stages before
    // querying shared state, calling combined process methods, initialize,
    // reset or destruction. After either stage fails, join and reset temporal
    // state before continuing; never continue a partially advanced clip.
    Result<DjiAiFlowFrame> estimatePrepared(const DjiAiPreparedImages& images);
    // May overlap estimatePrepared, but never initialize/reset/destruction.
    // For the explicit RKNN GPU input mode only; prepare through the GPU session.
    Result<DjiAiModelDmaInput> acquireModelDmaInput();
    Result<DjiAiStitchedOverlap> renderEstimate(ConstImageView first,ConstImageView second,
        DjiAiFlowFrame estimate,bool use_lsc=false);
    // Same two-stage ordering/ownership contract, with projected inputs and
    // stitched output resident in the supplied compute session. Only the
    // rendering thread accesses that session; the prediction worker receives
    // separately owned auxiliary CPU images and model images or a DMA input lease.
    Result<DjiAiStitchedComputeOverlap> renderEstimate(GpuComputeSession& session,
        const DjiPanoRectGpuBgra8Pair& images,DjiAiFlowFrame estimate,bool use_lsc=false);
    // Advanced resident pipeline: after current-frame GPU statistics are ready,
    // run prepare_next on the caller thread while a stable worker analyzes owned
    // CPU statistics and a private compensation copy. The callback may prepare
    // images in this same session; no session lock is held across the callback.
    // It must not render/reset this stitcher or reset the session. All analysis
    // joins before return or exception; compensation commits only after blend
    // succeeds. The two-stage ordering and join-before-reset rules above apply.
    Result<DjiAiStitchedComputeOverlap> renderEstimateWhilePreparing(GpuComputeSession& session,
        const DjiPanoRectGpuBgra8Pair& images,DjiAiFlowFrame estimate,
        std::function<Status()> prepare_next,bool use_lsc=false);
    // Advanced two-stage pipeline: each stage is serial and receives frames in
    // the same order. estimateGpu(N+1) may overlap renderGpuEstimate(N). Join
    // both stages before querying shared state, reset/destruction, or recovery
    // from an error. On either stage failing, join and reset temporal state;
    // never continue a partially advanced clip.
    Result<DjiAiFlowFrame> estimateGpu(const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second);
    Result<DjiAiStitchedGpuOverlap> renderGpuEstimate(const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,DjiAiFlowFrame estimate,bool use_lsc=false);
    Result<DjiAiStitchedGpuOverlap> processGpu(const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,bool use_lsc=false);
    // Full projected eye images of equal width/height. Crops bottom h rows
    // of the upper eye and top h of the lower eye, where h is render_height.
    Result<DjiAiProjectedPanorama> processProjected(ConstImageView upper,ConstImageView lower,bool use_lsc=false);
    void resetTemporalState();
    void reset() noexcept;
    bool ready() const noexcept {return estimator_.ready() && compensation_.ready();}
    std::size_t frameCount() const noexcept {return compensation_.frameCount();}
private:
    friend struct internal::AiEstimatorStages;
    Status validatePrepared(const DjiAiPreparedImages&,bool check_history) const;
    Result<DjiAiStitchedOverlap> processMetal(const MetalBgra8UnormFrame& first,const MetalBgra8UnormFrame& second,bool use_lsc,MetalBgra8UnormFrame* output);
    DjiAiFlowEstimator estimator_;
    DjiAiCompensationAnalyzer compensation_;
    std::int32_t device_type_=0;
    // Immutable between initialize/reset; render stages must not read estimator
    // state while the next frame's prediction/postprocessing is running.
    std::size_t flow_width_=0,flow_height_=0;
    std::size_t render_width_=0,render_height_=0,projected_height_=0;
};

}
