#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
namespace panostitchkit {
// One R32Float texel from 1.2.11 intiRndShader. Coordinates seed the native
// three-round Loki generator; uint32 arithmetic intentionally wraps.
float djiEdgeCompensationRandomTexel(std::uint32_t x,std::uint32_t y) noexcept;

// EdgeCompensator's six block offsets: left Y, right Y, left Cr, right Cr,
// left Cb, right Cb. Unlike regular compensation these are signed offsets.
struct DjiEdgeCompensationBlocks {
 std::array<std::vector<float>,6> gains;
 std::vector<std::int32_t> ends, overlap_valid, classes;
};
struct DjiEdgeCompensationColumns {
 // Interleaved Y/Cr/Cb: left/right forward, left/right reverse.
 std::array<std::vector<float>,4> expanded, filtered;
 // Same six-plane order as block gains; extent <= 1 exports zero offsets.
 std::array<std::vector<float>,6> gains;
};
// Native 1.2.11 extendGains then smoothExtendedGains, including constructor weights.
Result<DjiEdgeCompensationColumns> extendDjiEdgeCompensationGains(
 const DjiEdgeCompensationBlocks& blocks,std::size_t dsp_width,
 std::size_t render_width,float extent);
// These original routines always process exactly 64 blocks.
Result<std::array<std::vector<float>,6>> removeDjiEdgeCompensationOutliers(
 const DjiEdgeCompensationBlocks& blocks);
struct DjiEdgeCompensationSpatialStatistics {
 std::array<std::vector<float>,2> histogram; // 64 blocks × 16 normalized bins.
 std::vector<std::int32_t> groups;
};
Result<std::array<std::vector<float>,6>> smoothDjiEdgeCompensationBlocks(
 const std::array<std::vector<float>,6>& gains,
 const DjiEdgeCompensationSpatialStatistics& statistics,
 float y_strength=0.8f,float chroma_strength=0.35f);

struct DjiEdgeCompensationHistory {
 std::array<std::vector<float>,2> y_gains, histogram;
 std::vector<float> similarity;
 std::vector<std::int32_t> classes;
};
struct DjiEdgeCompensationScratch {
 std::vector<float> similarity;
 std::array<std::vector<std::uint32_t>,2> histogram; // Only first 64 × 16 words cleared.
 std::array<std::vector<std::uint32_t>,3> columns;
};
// Native refreshBuffers: save history, then reset per-frame statistics. Does not
// advance the caller's first-frame flag. No input is modified on validation failure.
Status refreshDjiEdgeCompensationHistory(DjiEdgeCompensationBlocks& blocks,
 DjiEdgeCompensationSpatialStatistics& statistics,DjiEdgeCompensationScratch& scratch,
 DjiEdgeCompensationHistory& history,bool first_frame);

struct DjiEdgeCompensationTemporalOptions {
 bool first_frame=false;
 float strength=0.8f;
 // Native reads overlap_valid[-1] before wrapping the candidate histogram index.
 // Explicit guard value makes that otherwise undefined read reproducible.
 std::int32_t preceding_overlap=0;
};
struct DjiEdgeCompensationTemporalGains {
 std::array<std::vector<float>,6> gains;
 DjiEdgeCompensationHistory history;
};
Result<DjiEdgeCompensationTemporalGains> smoothDjiEdgeCompensationTemporalGains(
 const DjiEdgeCompensationBlocks& blocks,const DjiEdgeCompensationSpatialStatistics& statistics,
 const DjiEdgeCompensationHistory& history,const std::vector<float>& peak_mass,
 DjiEdgeCompensationTemporalOptions options={});

Result<std::array<std::vector<float>,6>> interpolateDjiEdgeCompensationGains(
 const DjiEdgeCompensationBlocks& blocks,const DjiEdgeCompensationSpatialStatistics& statistics,
 const std::vector<std::int32_t>& previous_classes,const std::vector<std::int32_t>& centers,
 std::size_t dsp_width);

struct DjiEdgeCompensationPostprocessed {
 DjiEdgeCompensationBlocks blocks;
 DjiEdgeCompensationHistory history;
 DjiEdgeCompensationColumns columns;
};
Result<DjiEdgeCompensationPostprocessed> postprocessDjiEdgeCompensationGains(
 const DjiEdgeCompensationBlocks& blocks,const DjiEdgeCompensationSpatialStatistics& statistics,
 const DjiEdgeCompensationHistory& history,const std::vector<std::int32_t>& centers,
 const std::vector<float>& peak_mass,std::size_t dsp_width,std::size_t render_width,
 float extent,DjiEdgeCompensationTemporalOptions options={});

struct DjiEdgeCompensationAreas {
 std::vector<std::int32_t> overlap_valid,classes,previous_classes;
 std::vector<float> mismatch;
};
// Original searchValidArea: 64 block ends, three signed column-count buffers.
// Degenerate native divisions can produce NaN in mismatch; it is preserved.
Result<DjiEdgeCompensationAreas> classifyDjiEdgeCompensationAreas(
 const std::array<std::vector<std::int32_t>,3>& columns,
 const std::vector<std::int32_t>& ends,std::size_t dsp_height,
 float masked_threshold=0.3f);

struct DjiEdgeCompensationGrayStatistics {
 std::array<std::vector<float>,2> histogram;
 std::vector<float> similarity,peak_mass,spread;
};
Result<DjiEdgeCompensationGrayStatistics> calculateDjiEdgeCompensationGrayStatistics(
 const std::array<std::vector<std::int32_t>,2>& histogram);

struct DjiEdgeCompensationBoundary {
 std::vector<std::int32_t> ends,centers,groups;
};
Result<DjiEdgeCompensationBoundary> updateDjiEdgeCompensationBoundary(
 const std::vector<std::int32_t>& peaks,const std::vector<std::int32_t>& previous_centers,
 std::size_t dsp_width,std::size_t block_width);

struct DjiEdgeCompensationSearchedBoundary {
 std::array<std::vector<float>,4> curves; // Left forward/reverse, right forward/reverse.
 std::vector<std::int32_t> peaks;
 DjiEdgeCompensationBoundary boundary;
 DjiEdgeCompensationAreas areas;
};
Result<DjiEdgeCompensationSearchedBoundary> searchDjiEdgeCompensationBoundary(
 const std::array<std::vector<float>,4>& curves,
 const std::array<std::vector<std::int32_t>,3>& columns,
 const std::vector<std::int32_t>& previous_centers,std::size_t height,
 std::size_t block_width,float alpha,float masked_threshold=0.3f);

struct DjiEdgeCompensationMaskStatistics {
 Image mask; // RGBA8: left valid, right valid, matched, zero.
 std::array<std::vector<std::int32_t>,3> columns;
};
// Width must be >= 32; native dispatch exceeds its group limit below that size.
Result<DjiEdgeCompensationMaskStatistics> collectDjiEdgeCompensationMaskStatistics(
 ConstImageView first,ConstImageView second,float difference_threshold=0.08f);

struct DjiEdgeCompensationLightStatistics {
 std::array<std::vector<float>,2> curves; // Forward and reversed column luminance.
 std::vector<std::int32_t> histogram; // 64 blocks x 16 bins.
 std::vector<float> infos; // Y, Cr, Cb, count; each 8 regions x 1920 columns.
};
// Width <= 1920, counts in [0,height]; mask is RGBA8 and only red is sampled.
// Adds initialization synchronization absent in native multi-SIMD dispatch;
// parity is validated against the original kernel with one SIMD group.
Result<DjiEdgeCompensationLightStatistics> collectDjiEdgeCompensationLightStatistics(
 ConstImageView image,ConstImageView mask,const std::vector<std::int32_t>& left_count,
 const std::vector<std::int32_t>& right_count,std::int32_t eye);

struct DjiEdgeCompensationRegionStatistics {
 // Six planes: left Y, right Y, left Cr, right Cr, left Cb, right Cb.
 // Each plane is 64 blocks x 8 regions; values are in the native 0..255 scale.
 std::array<std::vector<float>,6> means;
 std::array<std::vector<std::int32_t>,2> valid;
};
// Reduction phase of native calcGains. Does not yet select or solve offsets.
Result<DjiEdgeCompensationRegionStatistics> reduceDjiEdgeCompensationLightStatistics(
 const std::array<std::vector<float>,2>& light_infos,
 const std::vector<std::int32_t>& ends,const std::vector<std::int32_t>& overlap_valid,
 const std::vector<std::int32_t>& classes,std::size_t height,std::size_t block_width);

struct DjiEdgeCompensationSolverOptions {
 float difference_threshold=10.0f,interior_threshold=2.0f;
 // Native host flag +0xa2 (second calc boolean), not the temporal first-frame flag.
 bool disable_brightness_boost=false;
};
struct DjiEdgeCompensationSolved {
 DjiEdgeCompensationBlocks blocks; // Includes gain and class mutations.
 DjiEdgeCompensationRegionStatistics regions;
};
Result<DjiEdgeCompensationSolved> solveDjiEdgeCompensationGains(
 const std::array<std::vector<float>,2>& light_infos,
 const DjiEdgeCompensationBlocks& previous,const DjiEdgeCompensationGrayStatistics& gray,
 const std::vector<float>& mismatch,std::size_t height,std::size_t block_width,
 DjiEdgeCompensationSolverOptions options={});

struct DjiEdgeCompensationFrameInput {
 std::array<std::vector<float>,4> curves;
 std::array<std::vector<std::int32_t>,3> columns;
 std::array<std::vector<std::int32_t>,2> histogram;
 std::array<std::vector<float>,2> light_infos;
};
// Optional statistics collected from the same prepared image pair. The caller
// owns the values; geometry and threshold must match the consuming analyzer.
struct DjiPreparedEdgeStatistics {
 std::size_t width=0,height=0;
 float difference_threshold=0;
 DjiEdgeCompensationFrameInput input;
};
struct DjiEdgeCompensationFrameState {
 std::vector<std::int32_t> centers;
 std::array<std::vector<float>,6> gains;
 DjiEdgeCompensationHistory history;
 bool first_frame=true;
};
struct DjiEdgeCompensationFrameOptions {
 std::size_t height=0,block_width=30,render_width=0;
 float curve_alpha=0,masked_threshold=.3f,extent=2,temporal_strength=.8f;
 std::int32_t preceding_overlap=0; // Explicit native out-of-bounds predecessor.
 DjiEdgeCompensationSolverOptions solver;
};
struct DjiEdgeCompensationInitialization {
 DjiEdgeCompensationFrameState state;
 DjiEdgeCompensationFrameOptions options;
 std::size_t dsp_width=1920;
 float image_difference_threshold=.08f;
};
// CPU state and analysis defaults from the 1.2.11 constructor, for render-sized
// seam images. History is zero-initialized; native leaves its first histogram
// unspecified, skips temporal filtering on the first frame, then replaces it.
// GPU resources and input image preparation are separate operations.
Result<DjiEdgeCompensationInitialization> initializeDjiEdgeCompensation(
 std::size_t render_width,std::size_t render_height);

struct DjiEdgeCompensationFrame {
 DjiEdgeCompensationSearchedBoundary searched;
 DjiEdgeCompensationGrayStatistics gray;
 DjiEdgeCompensationSolved solved;
 DjiEdgeCompensationPostprocessed postprocessed;
 DjiEdgeCompensationFrameState next;
};
// Native CPU frame sequence after GPU statistics, with immutable caller inputs.
Result<DjiEdgeCompensationFrame> analyzeDjiEdgeCompensationFrame(
 const DjiEdgeCompensationFrameInput& input,const DjiEdgeCompensationFrameState& state,
 DjiEdgeCompensationFrameOptions options);

// DSP images already prepared for edge statistics; options.height must match.
Result<DjiEdgeCompensationFrame> analyzeDjiEdgeCompensationImages(
 ConstImageView first,ConstImageView second,const DjiEdgeCompensationFrameState& state,
 DjiEdgeCompensationFrameOptions options,float difference_threshold=.08f);

struct DjiAiCompensationAnalyzedSeams {
 DjiCompensationAnalyzedImages ordinary;
 DjiEdgeCompensationFrame edge;
};
// AI compensation preparation/analysis path: center-crop the warped overlap,
// resize and blur once, then analyze the same uncorrected DSP images with both
// compensators. Explicit state/options until full host geometry is integrated.
// Both input states remain unchanged on success or failure; advance both from
// ordinary.state and edge.next only after the whole operation succeeds.
Result<DjiAiCompensationAnalyzedSeams> analyzeDjiAiCompensationSeams(
 ConstImageView first,ConstImageView second,std::uint32_t roi_height,std::size_t dsp_width,
 const DjiCompensationImageState& ordinary_state,const DjiCompensationImageOptions& ordinary_options,
 const DjiEdgeCompensationFrameState& edge_state,const DjiEdgeCompensationFrameOptions& edge_options,
 float edge_image_difference_threshold=.08f);

struct DjiAiCompensationRenderFrame {
 DjiAiCompensationAnalyzedSeams analysis;
 DjiAiCompensation parameters;
 // 1.2.11 ordinary AI getCpstFactorsResult, for the downstream Cylinder.
 // Edge exports are absent in this route even when overlap edge gains exist.
 DjiPisFlowAiSepCpstPayload cylinder_cpst;
};
struct DjiAiCorrectedSeams {
 DjiAiCompensationRenderFrame compensation;
 std::array<Image,2> images;
};
struct DjiAiCompensatedBlend {
 DjiAiCompensationRenderFrame compensation;
 Image image;
};
// One serial AI compensation analyzer per clip, from warped full-height overlap
// images. Uses the 1.2.11 center ROI and both constructor configurations.
class DjiAiCompensationAnalyzer {
public:
 Status initialize(std::size_t width,std::size_t height,std::int32_t preceding_overlap=0);
 Result<DjiAiCompensationAnalyzedSeams> process(ConstImageView first,ConstImageView second,bool use_lsc=false);
 // Includes the full-height native vertical weights and interleaved render
 // buffers. Failures preserve both histories, as with process().
 Result<DjiAiCompensationRenderFrame> processForRender(ConstImageView first,ConstImageView second,bool use_lsc=false);
 // Advanced GPU integration: inputs must be the native cropped + Gaussian
 // statistics images at statisticsWidth()/statisticsHeight(), not full seams.
 // Both image views may be empty only when both precomputed inputs are supplied.
 Result<DjiAiCompensationRenderFrame> processStatisticsForRender(ConstImageView first,ConstImageView second,bool use_lsc=false,
  const DjiPreparedEdgeStatistics* edge_statistics=nullptr,const DjiPreparedOrdinaryStatistics* ordinary_statistics=nullptr);
 float edgeDifferenceThreshold() const noexcept {return edge_initial_.image_difference_threshold;}
 std::array<float,2> ordinaryDifferenceThresholds() const noexcept {
  return {ordinary_initial_.options.masked_threshold,ordinary_initial_.options.valid_threshold};
 }
 std::size_t statisticsWidth() const noexcept {return ordinary_initial_.dsp_width;}
 std::size_t statisticsHeight() const noexcept {return edge_initial_.options.height;}
 // Applies the native two-output AI correction shader before seam blending.
 // A correction failure also preserves both histories and frame count.
 Result<DjiAiCorrectedSeams> processAndCorrect(ConstImageView first,ConstImageView second,std::int32_t device_type,bool use_lsc=false);
 // Uses the fused 1.2.11 compensation/blend kernel with explicit seam geometry.
 // Commit histories only after the output image succeeds.
 Result<DjiAiCompensatedBlend> processAndBlend(ConstImageView first,ConstImageView second,
  const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,
  std::int32_t device_type,bool use_lsc=false);
 void resetTemporalState();
 void reset() noexcept;
 bool ready() const noexcept {return width_!=0;}
 std::size_t frameCount() const noexcept {return frames_;}
 std::size_t roiHeight() const noexcept {return roi_height_;}
private:
 Result<DjiAiCompensationRenderFrame> buildRenderFrame(DjiAiCompensationAnalyzedSeams analysis);
 std::size_t width_=0,height_=0,roi_height_=0,frames_=0;
 DjiCompensationInitialization ordinary_initial_;
 DjiEdgeCompensationInitialization edge_initial_;
 DjiCompensationImageState ordinary_state_;
 DjiEdgeCompensationFrameState edge_state_;
};

}
