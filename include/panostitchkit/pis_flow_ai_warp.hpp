#pragma once
#include <array>
#include "panostitchkit/flow.hpp"
namespace panostitchkit {
// 1.2.11 ordinary AI Sep FlowResizeWithRGBAWarpAiFragment, RGBA8/BGRA8.
// Images are projected overlap strips. Threshold contains one float per output
// column; displacement scales and output dimensions come from host geometry.
Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first, ConstImageView second,
    const FlowField& flow, const std::vector<float>& threshold,
    std::size_t width, std::size_t height, float scale_x, float scale_y);
// Native calFlowThreShader from projected images, using alpha < 0.5.
Result<std::vector<float>> calculateDjiAiWarpThresholds(ConstImageView first, ConstImageView second);

// Same-size image warp with per-frame threshold generation from these images.
Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first, ConstImageView second,
    const FlowField& flow, float scale_x, float scale_y);

// Native SeamBlendShader branch, without color compensation. Bounds and seam
// must correspond to the same warped frame. Output alpha is always one.
Result<Image> blendDjiAiSeamImages(ConstImageView first, ConstImageView second,
    const DjiWarpedMaskBoundaries& boundaries, const std::vector<std::int32_t>& seam);

// Explicit per-frame compensation inputs. Each eye has height vertical weights,
// width * 4 horizontal factors (Y, Cr, Cb, unused gray), and width * 3 edge gains.
// Parameter estimation is a separate stage; this API does not load a DJI host.
struct DjiAiCompensation {
 std::array<std::vector<float>,2> vertical_alpha, horizontal_factors, edge_gains;
};
// 1.2.11 AiCompensateAndSeamBlendShader. device_type 1 suppresses samples with
// alpha < 0.99; device_type 2 preserves their RGB. Output is RGBA8/BGRA8, alpha 255.
Result<Image> blendDjiAiCompensatedImages(ConstImageView first, ConstImageView second,
    const DjiWarpedMaskBoundaries& boundaries, const std::vector<std::int32_t>& seam,
    const DjiAiCompensation& compensation, std::int32_t device_type);

// 1.2.11 cropAndResizeToDsp followed by calc's system MPS Gaussian blur.
// Inputs are projected seam images. Both intermediate and statistics images are exposed.
// Linux uses the portable CPU translation; Apple uses Metal/MPS.
struct DjiCompensationPreparedImages {
 std::array<Image,2> cropped;
 std::array<Image,2> statistics;
};
Result<DjiCompensationPreparedImages> prepareDjiCompensationImages(
 ConstImageView first, ConstImageView second, std::uint32_t source_top,
 std::uint32_t source_roi_height, std::size_t dsp_width, std::size_t dsp_height);

struct DjiCompensationHistogram {
 Image comparison;
 std::vector<std::int32_t> valid_left, valid_right, matches;
 // Per column: left gray sum/count, right gray sum/count; then two 24-bin histograms.
 std::vector<float> gray;
 std::vector<std::int32_t> histogram;
};
Result<DjiCompensationHistogram> collectDjiCompensationHistogram(ConstImageView first,
    ConstImageView second,float masked_threshold,float valid_threshold);

struct DjiCompensationHistogramSummary {
 // Left/right column averages in byte scale and their reversed copies.
 std::array<std::vector<float>,2> gray, reversed_gray;
 // Left/right histograms, each 64 blocks of 24 bins.
 std::array<std::vector<std::int32_t>,2> histogram;
};
Result<DjiCompensationHistogramSummary> reduceDjiCompensationHistogram(
    const DjiCompensationHistogram& input);

// Native filterCurve on both summary curves. Updates forward curves with the
// bidirectional mean, and leaves reversed curves at their recursive-pass state.
Status filterDjiCompensationGrayCurves(DjiCompensationHistogramSummary& summary,float alpha);

struct DjiCompensationBlocks {
 std::vector<std::int32_t> ends, centers, peak_groups, column_blocks;
};
// 1.2.11 updateIdxEndBuf: centers carry initialized/prior state; the last center
// is preserved, and with no peaks all centers are preserved.
Result<DjiCompensationBlocks> adjustDjiCompensationBlocks(std::size_t width,
    std::size_t block_width,const std::vector<std::int32_t>& centers,
    const std::vector<std::int32_t>& sorted_peaks);

struct DjiCompensationAreas {
 // initial_flags also carries previous classifications (0..4) after refreshBuffers.
 std::vector<std::int32_t> overlap_valid, usable, initial_flags;
 std::vector<float> mismatch, coverage;
};
Result<DjiCompensationAreas> evaluateDjiCompensationAreas(std::size_t height,
    const std::vector<std::int32_t>& valid_left,const std::vector<std::int32_t>& valid_right,
    const std::vector<std::int32_t>& matches,const std::vector<std::int32_t>& block_ends);

struct DjiCompensationBoundary {
 DjiCompensationHistogramSummary filtered;
 std::vector<std::int32_t> peaks;
 DjiCompensationBlocks blocks;
 DjiCompensationAreas areas;
};
// Native searchBoundary sequence, with explicit per-frame statistics and initialized
// block centers. The returned filtered curves include native reverse-buffer state.
Result<DjiCompensationBoundary> searchDjiCompensationBoundary(
    const DjiCompensationHistogramSummary& summary,const DjiCompensationHistogram& partial,
    std::size_t height,std::size_t block_width,const std::vector<std::int32_t>& centers,float alpha);

// statGrayInfo retains the previous block mean as the initial accumulator.
struct DjiCompensationGrayStatistics {
 std::array<std::vector<float>,2> means, normalized_histogram;
 std::vector<float> similarity, peak_mass, spread;
 std::vector<std::int32_t> classes;
 // Native 64-block buffer: bounds, similarity, peak mass, two means, classes.
 std::array<std::uint32_t,448> metadata{};
};
Result<DjiCompensationGrayStatistics> calculateDjiCompensationGrayStatistics(
    const DjiCompensationHistogramSummary& summary,const DjiCompensationBlocks& blocks,
    const DjiCompensationAreas& areas,std::size_t block_width,
    const std::array<std::vector<float>,2>& previous_means,float spread_threshold);

struct DjiCompensationColorStatistics {
 // Width * 4 planes: left all, left interior, right interior, right all.
 std::vector<std::int32_t> counts;
 // Native half accumulators exported as float, in the same plane order.
 std::vector<float> y, cr, cb;
};
// Compact ordinary statistics from the same cropped/blurred image pair.
// Color candidate 0 uses the comparison mask; candidate 1 also accepts columns
// with overlap > .95. The CPU gray/block state chooses one candidate per column.
struct DjiPreparedOrdinaryStatistics {
 std::size_t width=0,height=0;
 std::array<float,2> thresholds{}; // masked, valid
 std::array<std::vector<std::int32_t>,3> columns; // left, right, matches
 std::vector<float> gray; // per-column sum/count for both eyes
 std::array<std::vector<std::int32_t>,2> histogram; // 64 * 24 bins per eye
 std::array<DjiCompensationColorStatistics,2> colors;
};
Result<DjiCompensationColorStatistics> collectDjiCompensationColorStatistics(
    ConstImageView first,ConstImageView second,const DjiCompensationHistogram& histogram,
    const DjiCompensationGrayStatistics& gray,const DjiCompensationBlocks& blocks);

// Parameter pairs consumed by calcGains, in native Y/Cr/Cb order. They are
// solver factors, not the final per-column image gains.
struct DjiCompensationGainFactorChannel {
 std::array<float,2> baseline, peak, spread;
};
struct DjiCompensationGainFactorOptions {
 // Verified 1.2.11 Compensator constructor constants at 0xf8b40..0xf8b8c.
 std::array<DjiCompensationGainFactorChannel,3> channels{{
  {{0.1f,120.0f},{12.5f,80.0f},{0.01f,150.0f}},
  {{0.1f,120.0f},{1.2f,100.0f},{0.1f,130.0f}},
  {{0.1f,120.0f},{1.5f,100.0f},{0.1f,130.0f}}
 }};
 float peak_threshold=0.6f,spread_threshold=0.35f;
};
struct DjiCompensationGainFactors {
 // Y pair, Cr pair, Cb pair; one value per block in each vector.
 std::array<std::vector<float>,6> values;
 std::vector<std::int32_t> classes;
};
// Classification is read from gray.metadata, matching native adjustGainFactors.
Result<DjiCompensationGainFactors> adjustDjiCompensationGainFactors(
    const DjiCompensationGrayStatistics& gray,const DjiCompensationAreas& areas,
    const DjiCompensationGainFactorOptions& options={});

struct DjiCompensationGainOptions {
 float peak_threshold=0.6f,spread_threshold=0.35f;
 // Each range is minimum, maximum; native config stores maximum first.
 std::array<float,2> invalid_y{0.75f,1.2f},weak_valid_y{0.97f,1.025f};
 std::array<float,2> invalid_chroma{0.975f,1.025f},weak_valid_chroma{0.985f,1.015f};
};
struct DjiCompensationBlockGains {
 // Left Y/Cr/Cb, then right Y/Cr/Cb. Previous values are explicit input state.
 std::array<std::vector<float>,6> values;
 std::vector<std::int32_t> classes;
};
Result<DjiCompensationBlockGains> calculateDjiCompensationGains(
    const DjiCompensationColorStatistics& color,const DjiCompensationGrayStatistics& gray,
    const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,
    const DjiCompensationGainFactors& factors,const DjiCompensationBlockGains& previous,
    const DjiCompensationGainOptions& options={});

struct DjiCompensationGainInterpolation {
 DjiCompensationBlockGains gains;
 std::array<std::vector<float>,2> means;
};
// Native interpolateInvalidGains; reliable anchors are class 1 with initial_flags
// set. Requires at least two blocks because native endpoint repair reads block 1.
Result<DjiCompensationGainInterpolation> interpolateDjiCompensationInvalidGains(
    const DjiCompensationBlockGains& gains,const DjiCompensationGrayStatistics& gray,
    const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,std::size_t width);

// Native deleteOutliers, using an immutable snapshot for all neighborhood reads.
// Needs at least 4 blocks for valid overlap, or 6 when any overlap flag is zero.
Result<DjiCompensationBlockGains> removeDjiCompensationGainOutliers(
    const DjiCompensationBlockGains& gains,const DjiCompensationAreas& areas);

struct DjiCompensationTemporalOptions {
 bool first_frame=false;
 float y_scale=0.7f,chroma_scale=0.4f;
};
// Native smoothTemporalYchannel. History is an explicit immutable input; this
// stage does not refresh it. first_frame bypasses history and statistics reads.
Result<DjiCompensationBlockGains> smoothDjiCompensationTemporalGains(
    const DjiCompensationBlockGains& gains,const DjiCompensationGrayStatistics& gray,
    const DjiCompensationAreas& areas,const DjiCompensationBlockGains& previous,
    const std::array<std::vector<float>,2>& previous_histogram,
    const DjiCompensationTemporalOptions& options={});

struct DjiCompensationHistory {
 DjiCompensationBlockGains gains;
 std::array<std::vector<float>,2> means,normalized_histogram;
 std::vector<float> similarity;
};
// Native refreshBuffers. Copies gains/classes/similarity, filters history, then
// clears the used current histogram bins. Does not change the first-frame flag.
// Invalid inputs leave all arguments unchanged. First frame initializes history.
Status refreshDjiCompensationHistory(
    const DjiCompensationBlockGains& gains,DjiCompensationGrayStatistics& gray,
    DjiCompensationHistogramSummary& summary,DjiCompensationHistory& history,bool first_frame);

struct DjiCompensationSpatialGains {
 DjiCompensationBlockGains gains;
 std::array<std::vector<float>,2> means;
};
// Native smoothBlockYchannel, including endpoint Y/mean repair and unit chroma.
// Requires at least two blocks because endpoint repair reads block 1 and n-2.
Result<DjiCompensationSpatialGains> smoothDjiCompensationSpatialGains(
    const DjiCompensationBlockGains& gains,const std::array<std::vector<float>,2>& means,
    const DjiCompensationBlocks& blocks);

struct DjiCompensationColumnGains {
 // Four RGBA-float buffers: left, right, left copy, right copy. Each column
 // contains Y gain, Cr gain, Cb gain, gray. Copies feed subsequent two-way filtering.
 std::array<std::vector<float>,4> render,dsp;
};
// Native extendGains. DSP output is optional; render and DSP use different
// edge-block widths and gray mixing weights. Coordinates use native float math.
Result<DjiCompensationColumnGains> extendDjiCompensationGains(
    const DjiCompensationBlockGains& gains,const std::array<std::vector<float>,2>& means,
    const DjiCompensationBlocks& blocks,const std::array<std::vector<float>,2>& column_gray,
    std::size_t render_width,bool include_dsp);

struct DjiCompensationSmoothedColumns {
 DjiCompensationColumnGains columns;
 // Render-width planar exports: left Y/Cr/Cb, then right Y/Cr/Cb, and two grays.
 // Native extent <= 1 exports unit gains here without changing interleaved gains.
 std::array<std::vector<float>,6> gains;
 std::array<std::vector<float>,2> gray;
};
// Native smoothExtendedGains; constructor weights are derived from each width.
Result<DjiCompensationSmoothedColumns> smoothDjiCompensationColumnGains(
    const DjiCompensationColumnGains& columns,const DjiCompensationBlocks& blocks,
    const DjiCompensationAreas& areas,const std::vector<std::int32_t>& classes,
    std::size_t dsp_width,float extent);

struct DjiCompensationPostprocessedGains {
 DjiCompensationBlockGains gains;
 std::array<std::vector<float>,2> means;
 DjiCompensationSmoothedColumns columns;
};
// Complete native postProcessGains sequence, without history refresh (which is
// called afterwards by calc). Inputs are immutable; updated means are returned.
Result<DjiCompensationPostprocessedGains> postprocessDjiCompensationGains(
    const DjiCompensationBlockGains& gains,const DjiCompensationGrayStatistics& gray,
    const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,
    const DjiCompensationHistory& history,const std::array<std::vector<float>,2>& column_gray,
    std::size_t render_width,bool include_dsp,float extent,
    const DjiCompensationTemporalOptions& temporal={});

struct DjiCompensationSolvedFrame {
 DjiCompensationGainFactors factors;
 DjiCompensationPostprocessedGains output;
 DjiCompensationHistory history;
 DjiCompensationGrayStatistics gray;
 DjiCompensationHistogramSummary summary;
};
// Native CPU phase after color statistics: adjust factors, solve gains, complete
// postprocessing, refresh history. Uses 1.2.11 constructor defaults. The caller
// supplies initialized prior gains even on the first frame, as native calc does.
Result<DjiCompensationSolvedFrame> solveDjiCompensationFrame(
    const DjiCompensationColorStatistics& color,const DjiCompensationGrayStatistics& gray,
    const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,
    const DjiCompensationHistory& history,const DjiCompensationHistogramSummary& summary,
    std::size_t render_width,bool include_dsp,float extent,bool first_frame);

struct DjiCompensationImageState {
 std::vector<std::int32_t> centers;
 // Native +0x498/+0x4b0, distinct from filtered history.means (+0x4c8/+0x4e0).
 std::array<std::vector<float>,2> current_means;
 DjiCompensationHistory history;
 bool first_frame=true;
};
struct DjiCompensationImageOptions {
 std::size_t block_width,render_width;
 float masked_threshold,valid_threshold,curve_alpha,extent;
 bool include_dsp;
};
struct DjiCompensationInitialization {
 DjiCompensationImageState state;
 DjiCompensationImageOptions options{};
 std::size_t dsp_width=1920,dsp_height=0;
};
// 1.2.11 ordinary constructor's CPU state and analysis configuration.
// extent_height=0 uses render_height in the extent calculation. A nonzero
// override changes extent only, not the DSP geometry. Extent must exceed one
// for the native constructor's cap buffers. include_dsp starts false
// as in the constructor; set it true for the AI analysis path.
// Initial native history histogram storage is unspecified and is unused by
// first-frame temporal filtering. The source initializes that storage to zero.
Result<DjiCompensationInitialization> initializeDjiCompensation(
 std::size_t render_width,std::size_t render_height,std::size_t extent_height=0);

struct DjiCompensationAnalyzedImages {
 DjiCompensationImageState state;
 DjiCompensationBoundary boundary;
 DjiCompensationSolvedFrame frame;
};
// Inputs are already prepared DSP statistics images, not raw fisheye images.
// State/configuration are explicit; failures leave caller state unchanged.
Result<DjiCompensationAnalyzedImages> analyzeDjiCompensationImages(
    ConstImageView first,ConstImageView second,const DjiCompensationImageState& state,
    const DjiCompensationImageOptions& options);

// Native AiCompensateSeamsWithEdgeRenderShader: two corrected images, before blending.
Result<std::array<Image,2>> correctDjiAiSeamImages(ConstImageView first,ConstImageView second,
 const DjiAiCompensation& compensation,std::int32_t device_type);

}
