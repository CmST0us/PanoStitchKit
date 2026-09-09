#include "panostitchkit/edge_compensation.hpp"
#include <cmath>
#include "internal/stage_profile.hpp"
#include "internal/serial_worker.hpp"
#include "internal/ai_prepare_gles.hpp"
#include "internal/gpu_image_processing.hpp"
#include "internal/ordinary_statistics_analysis.hpp"
#include "panostitchkit/compensation_alpha.hpp"
namespace panostitchkit {
Result<DjiCompensationInitialization> initializeDjiCompensation(
 std::size_t width,std::size_t height,std::size_t extent_height){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 if(!width||!height||width>16384||height>16384||extent_height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid ordinary compensation dimensions");
 DjiCompensationInitialization out;
 const float dsp_height=std::ceil((float(height)*float(out.dsp_width))/float(width));
 if(dsp_height>16384)return Status::error(ErrorCode::invalid_argument,"Compensation DSP height exceeds texture limit");
 out.dsp_height=std::size_t(dsp_height);
 const float extent=((float(width)*.038f)/float(extent_height?extent_height:height))*4.0f;
 // Native initPublicBuffers converts a nonpositive cap length to an allocation
 // size, then writes through its unchecked contents pointer. Reject that host
 // geometry instead of exposing a constructor that cannot initialize safely.
 if(extent<=1)return Status::error(ErrorCode::invalid_argument,"Ordinary compensation requires extent greater than one");
 const float span=(float(out.dsp_width)*50.0f)/7680.0f;
 const float alpha=std::exp(-2.995732307434082f/float(std::fmax(double(span),5.0)));
 out.options={out.dsp_width/64,width,.18f,.22f,alpha,extent,false};
 out.state.centers.resize(64);for(unsigned i=0;i<64;++i)
  out.state.centers[i]=std::int32_t(i*out.options.block_width+out.options.block_width/2);
 for(auto& v:out.state.history.gains.values)v.assign(64,0);
 out.state.history.gains.classes.assign(64,1);out.state.history.similarity.assign(64,0);
 for(unsigned eye=0;eye<2;++eye){out.state.current_means[eye].assign(64,0);
  out.state.history.means[eye].assign(64,0);out.state.history.normalized_histogram[eye].assign(64*24,0);}
 return out;
}

Result<DjiCompensationAnalyzedImages> analyzeDjiCompensationImages(
 ConstImageView first,ConstImageView second,const DjiCompensationImageState& state,
 const DjiCompensationImageOptions& options){
 internal::StageProfile profile;
 auto partial=collectDjiCompensationHistogram(first,second,options.masked_threshold,options.valid_threshold);if(!partial)return partial.status();
 profile.mark("cpst_histogram");
 auto summary=reduceDjiCompensationHistogram(partial.value());if(!summary)return summary.status();
 auto boundary=searchDjiCompensationBoundary(summary.value(),partial.value(),first.height,options.block_width,state.centers,options.curve_alpha);if(!boundary)return boundary.status();
 auto gray=calculateDjiCompensationGrayStatistics(boundary.value().filtered,boundary.value().blocks,boundary.value().areas,options.block_width,state.current_means,0.35f);if(!gray)return gray.status();
 profile.mark("cpst_boundary_gray");
 auto color=collectDjiCompensationColorStatistics(first,second,partial.value(),gray.value(),boundary.value().blocks);if(!color)return color.status();
 profile.mark("cpst_color");
 auto frame=solveDjiCompensationFrame(color.value(),gray.value(),boundary.value().blocks,boundary.value().areas,state.history,boundary.value().filtered,options.render_width,options.include_dsp,options.extent,state.first_frame);if(!frame)return frame.status();
 profile.mark("cpst_solve");
 DjiCompensationAnalyzedImages result;result.state.centers=boundary.value().blocks.centers;result.state.current_means=frame.value().output.means;
 result.state.history=frame.value().history;result.state.first_frame=false;
 result.boundary=std::move(boundary.value());result.frame=std::move(frame.value());return result;
}
Result<DjiAiCompensationAnalyzedSeams> analyzeDjiAiCompensationSeams(
 ConstImageView first,ConstImageView second,std::uint32_t roi_height,std::size_t dsp_width,
 const DjiCompensationImageState& ordinary_state,const DjiCompensationImageOptions& ordinary_options,
 const DjiEdgeCompensationFrameState& edge_state,const DjiEdgeCompensationFrameOptions& edge_options,
 float threshold){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||
    first.format!=second.format||!hasAlpha(first.format)||first.width>16384||first.height>16384||
    !roi_height||roi_height>first.height||dsp_width<64||dsp_width>1920||
    !edge_options.height||edge_options.height>16384||
    ordinary_options.render_width!=first.width||edge_options.render_width!=first.width||
    !ordinary_options.include_dsp||ordinary_state.first_frame!=edge_state.first_frame||
    !std::isfinite(threshold)||threshold<0||threshold>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI compensation seam geometry or paired state");
 const auto top=std::uint32_t((first.height-roi_height)/2);
 internal::StageProfile profile;
 auto prepare=[&]() -> Result<DjiCompensationPreparedImages> {
#if !defined(__APPLE__)
  if(internal::useFastGpuImageProcessing){
   auto a=first,b=second;
   a.data+=std::size_t(top)*a.row_stride;b.data+=std::size_t(top)*b.row_stride;
   a.height=b.height=roi_height;
   return internal::prepareCompensationImagesGles(a,b,dsp_width,edge_options.height,false);
  }
#endif
  return prepareDjiCompensationImages(first,second,top,roi_height,dsp_width,edge_options.height);
 };
 auto prepared=prepare();
 if(!prepared)return prepared.status();
 profile.mark("cpst_prepare");
 const auto left=prepared.value().statistics[0].view(),right=prepared.value().statistics[1].view();
 if(internal::useFastGpuImageProcessing){
  // Histories are independent and inputs immutable; commit only after both
  // analyses succeed. The rendering opt-in is explicitly scoped on the worker.
  static thread_local internal::SerialWorker edge_worker;
  auto pending=edge_worker.submit([&]{
   internal::ScopedGpuImageProcessing fast;
   return analyzeDjiEdgeCompensationImages(left,right,edge_state,edge_options,threshold);
  });
  auto ordinary=analyzeDjiCompensationImages(left,right,ordinary_state,ordinary_options);
  profile.mark("cpst_ordinary");
  auto edge=pending.get();profile.mark("cpst_edge");
  if(!ordinary)return ordinary.status();if(!edge)return edge.status();
  return DjiAiCompensationAnalyzedSeams{std::move(ordinary.value()),std::move(edge.value())};
 }
 auto ordinary=analyzeDjiCompensationImages(left,right,ordinary_state,ordinary_options);
 if(!ordinary)return ordinary.status();
 profile.mark("cpst_ordinary");
 auto edge=analyzeDjiEdgeCompensationImages(left,right,edge_state,edge_options,threshold);
 profile.mark("cpst_edge");
 if(!edge)return edge.status();
 return DjiAiCompensationAnalyzedSeams{std::move(ordinary.value()),std::move(edge.value())};
}

Status DjiAiCompensationAnalyzer::initialize(std::size_t width,std::size_t height,std::int32_t predecessor){
 if(!width||!height||width>16384||height>16384||predecessor<0||predecessor>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI compensation dimensions or temporal predecessor");
 const auto roi=std::uint32_t(float(height)*0.3802083432674408f)&~std::uint32_t(1);
 if(!roi)return Status::error(ErrorCode::invalid_argument,"AI compensation crop is empty");
 auto ordinary=initializeDjiCompensation(width,roi,height);if(!ordinary)return ordinary.status();
 auto edge=initializeDjiEdgeCompensation(width,roi);if(!edge)return edge.status();
 ordinary.value().options.include_dsp=true;edge.value().options.preceding_overlap=predecessor;
 auto ordinary_state=ordinary.value().state;auto edge_state=edge.value().state;
 ordinary_initial_=std::move(ordinary.value());edge_initial_=std::move(edge.value());
 ordinary_state_=std::move(ordinary_state);edge_state_=std::move(edge_state);
 width_=width;height_=height;roi_height_=roi;frames_=0;return Status::success();
}
Result<DjiAiCompensationAnalyzedSeams> DjiAiCompensationAnalyzer::process(
 ConstImageView first,ConstImageView second,bool use_lsc){
 if(!ready())return Status::error(ErrorCode::invalid_argument,"AI compensation analyzer is not initialized");
 if(first.width!=width_||first.height!=height_||second.width!=width_||second.height!=height_)
  return Status::error(ErrorCode::invalid_argument,"AI compensation image size changed");
 auto options=edge_initial_.options;options.solver.disable_brightness_boost=use_lsc;
 auto result=analyzeDjiAiCompensationSeams(first,second,std::uint32_t(roi_height_),ordinary_initial_.dsp_width,
  ordinary_state_,ordinary_initial_.options,edge_state_,options,edge_initial_.image_difference_threshold);
 if(!result)return result.status();
 auto ordinary=result.value().ordinary.state;auto edge=result.value().edge.next;
 ordinary_state_=std::move(ordinary);edge_state_=std::move(edge);++frames_;return result;
}
Result<DjiAiCompensationRenderFrame> DjiAiCompensationAnalyzer::buildRenderFrame(
 DjiAiCompensationAnalyzedSeams analysis){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 DjiCompensationAlphaOptions options;options.height=height_;options.extent_scale=ordinary_initial_.options.extent;
 auto alpha=createDjiCompensationAlphaLayout(options);if(!alpha)return alpha.status();
 DjiAiCompensationRenderFrame out;out.parameters.vertical_alpha=std::move(alpha.value().main);
 for(unsigned eye=0;eye<2;++eye){
  out.parameters.horizontal_factors[eye]=analysis.ordinary.frame.output.columns.columns.render[eye];
  out.parameters.edge_gains[eye]=analysis.edge.postprocessed.columns.filtered[eye];
 }
 // Getter uses separate subtract/multiply, unlike initMask's fused cap size.
 // Keep the two calculations distinct and reject an inconsistent buffer length.
 const float extra_scale=ordinary_initial_.options.extent-1.0f;
 const auto extra=static_cast<std::size_t>(std::max(0.0f,std::ceil(extra_scale*float(height_))));
 if(alpha.value().caps[0].size()!=extra||alpha.value().caps[1].size()!=extra)
  return Status::error(ErrorCode::unsupported,"Native Cylinder alpha getter disagrees with cap buffer length");
 auto& cpst=out.cylinder_cpst;cpst.factor_width=width_;cpst.ext_alpha_h=static_cast<std::int32_t>(extra);
 const auto& columns=analysis.ordinary.frame.output.columns;
 cpst.y00=columns.gains[0];cpst.cr00=columns.gains[1];cpst.cb00=columns.gains[2];
 cpst.y01=columns.gains[3];cpst.cr01=columns.gains[4];cpst.cb01=columns.gains[5];
 cpst.mean_gray00=columns.gray[0];cpst.mean_gray01=columns.gray[1];
 cpst.alpha00=std::move(alpha.value().caps[0]);cpst.alpha01=std::move(alpha.value().caps[1]);
 // ai_compensateWarpedSeams 0x4ed98..0x4ed9c stores a loaded s0 as d0:
 // the upper 32 bits clear Stitcher +0x14c, so its getter omits all edge keys.
 cpst.valid=true;auto status=cpst.validate();if(!status)return status;
 out.analysis=std::move(analysis);return out;
}
Result<DjiAiCompensationRenderFrame> DjiAiCompensationAnalyzer::processForRender(
 ConstImageView first,ConstImageView second,bool use_lsc){
 auto candidate=*this;
 auto analysis=candidate.process(first,second,use_lsc);if(!analysis)return analysis.status();
 auto result=candidate.buildRenderFrame(std::move(analysis).value());
 if(result)*this=std::move(candidate);return result;
}
Result<DjiAiCompensationRenderFrame> DjiAiCompensationAnalyzer::processStatisticsForRender(
 ConstImageView first,ConstImageView second,bool use_lsc,const DjiPreparedEdgeStatistics* edge_statistics,
 const DjiPreparedOrdinaryStatistics* ordinary_statistics){
 const bool no_images=!first.data && !second.data && !first.width && !second.width &&
  !first.height && !second.height && !first.row_stride && !second.row_stride;
 if(!ready() || (!(no_images && edge_statistics && ordinary_statistics) &&
   (!first.validate()||!second.validate()||!hasAlpha(first.format)||first.format!=second.format||
    first.width!=statisticsWidth()||second.width!=statisticsWidth()||
    first.height!=statisticsHeight()||second.height!=statisticsHeight())))
  return Status::error(ErrorCode::invalid_argument,"Invalid prepared compensation statistics geometry");
 if(ordinary_statistics && (ordinary_statistics->width!=statisticsWidth() || ordinary_statistics->height!=statisticsHeight() ||
    ordinary_statistics->thresholds!=ordinaryDifferenceThresholds()))
  return Status::error(ErrorCode::invalid_argument,"Prepared ordinary statistics geometry or threshold mismatch");
 if(edge_statistics && (edge_statistics->width!=statisticsWidth() || edge_statistics->height!=statisticsHeight() ||
    edge_statistics->difference_threshold!=edgeDifferenceThreshold()))
  return Status::error(ErrorCode::invalid_argument,"Prepared edge statistics geometry or threshold mismatch");
 if(edge_statistics){
  const auto& input=edge_statistics->input;
  for(const auto& column:input.columns)if(column.size()!=statisticsWidth())
   return Status::error(ErrorCode::invalid_argument,"Prepared edge column size mismatch");
  for(const auto& curve:input.curves)if(curve.size()!=statisticsWidth())
   return Status::error(ErrorCode::invalid_argument,"Prepared edge curve size mismatch");
  for(unsigned eye=0;eye<2;++eye)if(input.histogram[eye].size()!=1024 || input.light_infos[eye].size()!=32*1920)
   return Status::error(ErrorCode::invalid_argument,"Prepared edge light statistics size mismatch");
 }
 auto candidate=*this;
 auto options=edge_initial_.options;options.solver.disable_brightness_boost=use_lsc;
 const bool fast=internal::useFastGpuImageProcessing;
 const auto edge_analysis=[&]{
  auto run=[&]{
   if(edge_statistics){internal::StageProfile profile;
    auto result=analyzeDjiEdgeCompensationFrame(edge_statistics->input,edge_state_,options);
    profile.mark("cpst_edge_solve");return result;
   }
   return analyzeDjiEdgeCompensationImages(first,second,edge_state_,options,edge_initial_.image_difference_threshold);
  };
  if(fast){internal::ScopedGpuImageProcessing scope;return run();}return run();
 };
 const auto ordinary_analysis=[&]{
  return ordinary_statistics?internal::analyzePreparedOrdinaryStatistics(*ordinary_statistics,ordinary_state_,ordinary_initial_.options):
   analyzeDjiCompensationImages(first,second,ordinary_state_,ordinary_initial_.options);
 };
 const auto pair_results=[](Result<DjiCompensationAnalyzedImages> ordinary,Result<DjiEdgeCompensationFrame> edge)
  -> Result<DjiAiCompensationAnalyzedSeams> {
   if(!ordinary)return ordinary.status();if(!edge)return edge.status();
   return DjiAiCompensationAnalyzedSeams{std::move(ordinary).value(),std::move(edge).value()};
 };
 const auto analyze=[&]() -> Result<DjiAiCompensationAnalyzedSeams> {
  if(edge_statistics && ordinary_statistics){
   // Compact GPU statistics leave short CPU solvers. Running them on the caller
   // avoids the worker handoff that slows this path on heterogeneous CPUs.
   auto ordinary=ordinary_analysis();auto edge=edge_analysis();
   return pair_results(std::move(ordinary),std::move(edge));
  }
  // Image collectors still benefit from overlap. Join both analyses before
  // committing either history, including errors and exceptions.
  static thread_local internal::SerialWorker edge_worker;
  auto pending=edge_worker.submit(edge_analysis);auto ordinary=ordinary_analysis();
  return pair_results(std::move(ordinary),pending.get());
 };
 auto analyzed=analyze();if(!analyzed)return analyzed.status();
 candidate.ordinary_state_=analyzed.value().ordinary.state;candidate.edge_state_=analyzed.value().edge.next;++candidate.frames_;
 auto result=candidate.buildRenderFrame(std::move(analyzed).value());
 if(result)*this=std::move(candidate);return result;
}
Result<DjiAiCorrectedSeams> DjiAiCompensationAnalyzer::processAndCorrect(
 ConstImageView first,ConstImageView second,std::int32_t device_type,bool use_lsc){
 if(device_type!=1&&device_type!=2)return Status::error(ErrorCode::invalid_argument,"Invalid AI correction device type");
 auto candidate=*this;auto frame=candidate.processForRender(first,second,use_lsc);if(!frame)return frame.status();
 auto images=correctDjiAiSeamImages(first,second,frame.value().parameters,device_type);if(!images)return images.status();
 DjiAiCorrectedSeams out{std::move(frame.value()),std::move(images.value())};*this=std::move(candidate);return out;
}
Result<DjiAiCompensatedBlend> DjiAiCompensationAnalyzer::processAndBlend(
 ConstImageView first,ConstImageView second,const DjiWarpedMaskBoundaries& bounds,
 const std::vector<std::int32_t>& seam,std::int32_t device_type,bool use_lsc){
 if(device_type!=1&&device_type!=2)return Status::error(ErrorCode::invalid_argument,"Invalid AI blend device type");
 auto candidate=*this;auto frame=candidate.processForRender(first,second,use_lsc);if(!frame)return frame.status();
 auto image=blendDjiAiCompensatedImages(first,second,bounds,seam,frame.value().parameters,device_type);if(!image)return image.status();
 DjiAiCompensatedBlend out{std::move(frame.value()),std::move(image.value())};*this=std::move(candidate);return out;
}
void DjiAiCompensationAnalyzer::resetTemporalState(){
 auto ordinary=ordinary_initial_.state;auto edge=edge_initial_.state;
 ordinary_state_=std::move(ordinary);edge_state_=std::move(edge);frames_=0;
}
void DjiAiCompensationAnalyzer::reset() noexcept {
 ordinary_state_={};edge_state_={};ordinary_initial_={};edge_initial_={};
 width_=height_=roi_height_=frames_=0;
}

}
