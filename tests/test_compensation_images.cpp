#include "fixtures/compensation_images_fixture.hpp"
#include "fixtures/compensation_images_golden.hpp"
#include "fixtures/compensation_prepare_fixture.hpp"
#include "fixtures/compensation_prepare_golden.hpp"
#include "fixtures/edge_compensation_mask_fixture.hpp"
#include "fixtures/edge_compensation_mask_golden.hpp"
#include "fixtures/edge_compensation_light_fixture.hpp"
#include "fixtures/edge_compensation_light_golden.hpp"
#include "fixtures/edge_compensation_images_fixture.hpp"
#include "fixtures/edge_compensation_images_golden.hpp"
#include "fixtures/ai_compensation_analysis_fixture.hpp"
#include "fixtures/ai_compensation_analysis_golden.hpp"
#include "fixtures/compensation_initialization_fixture.hpp"
#include "fixtures/compensation_initialization_golden.hpp"
#include "fixtures/ai_compensation_analyzer_fixture.hpp"
#include "fixtures/ai_compensation_analyzer_golden.hpp"
#include "fixtures/ai_compensation_corrected_fixture.hpp"
#include "fixtures/ai_compensation_corrected_golden.hpp"
#include "fixtures/ai_compensation_blended_golden.hpp"
#include "fixtures/ai_cylinder_cpst_fixture.hpp"
#include "fixtures/ai_cylinder_cpst_golden.hpp"
#include "fixtures/ai_warp_fixture.hpp"
#include <iostream>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}}
int main()try{
 {
  panostitchkit::DjiAiCompensationAnalyzer analyzer;panostitchkit::ConstImageView empty;
  require(!analyzer.processForRender(empty,empty)&&!analyzer.processAndCorrect(empty,empty,1)&&analyzer.frameCount()==0,"Uninitialized render analyzer accepted input");
 }

 for(unsigned seq=0;seq<12;++seq){using namespace panostitchkit;const auto& dims=ai_compensation_analyzer_fixture::shapes[seq%6];DjiAiCompensationAnalyzer analyzer;
  require(bool(analyzer.initialize(dims[0],dims[1],seq%2)),"Blend analyzer initialization failed");
  for(unsigned frame=0;frame<4;++frame){auto a=ai_compensation_analyzer_fixture::image(seq,frame,0),b=ai_compensation_analyzer_fixture::image(seq,frame,1);
   auto bounds=ai_warp_fixture::blendBounds(dims[0],dims[1],frame);auto seam=ai_warp_fixture::blendSeam(dims[0],dims[1],frame);
   require(!analyzer.processAndBlend(a.view(),b.view(),bounds,seam,0)&&analyzer.frameCount()==frame,"Invalid blend device advanced state");
   // Fail after the candidate's analysis; the next valid frame must still match native history.
   if(seq==0){auto invalid=seam;invalid[0]=dims[1];require(!analyzer.processAndBlend(a.view(),b.view(),bounds,invalid,1,frame%2)&&analyzer.frameCount()==frame,"Failed blend advanced history");}
   auto r=analyzer.processAndBlend(a.view(),b.view(),bounds,seam,seq%2+1,frame%2);if(!r)throw std::runtime_error(r.status().message);
   const auto& hashes=ai_compensation_blended_fixture::hashes[seq][frame];
   require(ai_compensation_analysis_fixture::hash(r.value().compensation.analysis)==hashes[0],"Blended frame analysis changed");
   require(ai_compensation_corrected_fixture::parameterHash(r.value().compensation.parameters)==hashes[1],"Blended frame parameters changed");
   require(ai_warp_fixture::hash(r.value().image)==hashes[2],"Native computed-parameter blend pixels changed");
   const auto& cpst=r.value().compensation.cylinder_cpst;
   require(cpst.validate().ok()&&ai_cylinder_cpst_fixture::hash(cpst)==ai_cylinder_cpst_fixture::hashes[seq][frame][3],"Original Cylinder export changed");
   require(cpst.edge_ext_alpha_h==0&&cpst.edge_y_00.empty()&&cpst.edge_alpha_00.empty(),"AI Cylinder unexpectedly exposes overlap edge gains");
   const auto& image=r.value().image;require(image.width==dims[0]&&image.height==dims[1]&&image.row_stride==dims[0]*4&&image.format==a.format,"Blended geometry changed");
   require(analyzer.frameCount()==frame+1,"Blend count differs");
  }
 }

 for(unsigned seq=0;seq<12;++seq){using namespace panostitchkit;const auto& dims=ai_compensation_analyzer_fixture::shapes[seq%6];DjiAiCompensationAnalyzer analyzer;
  require(bool(analyzer.initialize(dims[0],dims[1],seq%2)),"Correction analyzer initialization failed");
  for(unsigned frame=0;frame<4;++frame){auto a=ai_compensation_analyzer_fixture::image(seq,frame,0),b=ai_compensation_analyzer_fixture::image(seq,frame,1);
   require(!analyzer.processAndCorrect(a.view(),b.view(),0)&&analyzer.frameCount()==frame,"Invalid correction device advanced state");
   auto r=analyzer.processAndCorrect(a.view(),b.view(),seq%2+1,frame%2);if(!r)throw std::runtime_error(r.status().message);
   const auto& hashes=ai_compensation_corrected_fixture::hashes[seq][frame];
   require(ai_compensation_analysis_fixture::hash(r.value().compensation.analysis)==hashes[0],"Corrected frame analysis changed");
   require(ai_compensation_corrected_fixture::parameterHash(r.value().compensation.parameters)==hashes[1],"Native render buffer mapping changed");
   require(ai_compensation_corrected_fixture::imageHash(r.value().images)==hashes[2],"Native computed-parameter correction pixels changed");
   for(const auto& image:r.value().images)require(image.width==dims[0]&&image.height==dims[1]&&image.row_stride==dims[0]*4&&image.format==a.format,"Corrected geometry changed");
   require(analyzer.frameCount()==frame+1,"Correction count differs");
  }
  analyzer.resetTemporalState();auto a=ai_compensation_analyzer_fixture::image(seq,0,0),b=ai_compensation_analyzer_fixture::image(seq,0,1);auto params=analyzer.processForRender(a.view(),b.view());
  require(bool(params)&&ai_compensation_corrected_fixture::parameterHash(params.value().parameters)==ai_compensation_corrected_fixture::hashes[seq][0][1],"Render parameters after reset differ");
 }
 {
  // Native alpha-vector and cap-length rounding disagree for this geometry.
  // Analysis succeeds, but exporting render parameters must reject the OOB case
  // and roll back the candidate histories.
  using namespace panostitchkit;DjiAiCompensationAnalyzer analyzer,control;
  require(bool(analyzer.initialize(125,12))&&bool(control.initialize(125,12)),"Rounding-boundary analysis initialization failed");
  auto a=ai_temporal_fixture::image(125,12,0,0,PixelFormat::rgba8),b=ai_temporal_fixture::image(125,12,1,0,PixelFormat::rgba8);
  auto params=analyzer.processForRender(a.view(),b.view());require(!params&&params.status().code==ErrorCode::unsupported&&analyzer.frameCount()==0,"Failed alpha export advanced history");
  auto corrected=analyzer.processAndCorrect(a.view(),b.view(),1);require(!corrected&&corrected.status().code==ErrorCode::unsupported&&analyzer.frameCount()==0,"Failed correction advanced history");
  auto after=analyzer.process(a.view(),b.view()),first=control.process(a.view(),b.view());require(bool(after)&&bool(first)&&ai_compensation_analysis_fixture::hash(after.value())==ai_compensation_analysis_fixture::hash(first.value()),"Failed render path altered analysis history");
 }

 for(unsigned seq=0;seq<12;++seq){using namespace panostitchkit;const auto& dims=ai_compensation_analyzer_fixture::shapes[seq%6];DjiAiCompensationAnalyzer analyzer;
  require(!analyzer.ready()&&analyzer.frameCount()==0,"Analyzer starts ready");analyzer.resetTemporalState();
  require(bool(analyzer.initialize(dims[0],dims[1],seq%2)),"Analyzer initialization failed");
  require(analyzer.roiHeight()==ai_compensation_analyzer_fixture::roi_heights[seq%6],"Native ROI rounding changed");
  for(unsigned frame=0;frame<4;++frame){auto a=ai_compensation_analyzer_fixture::image(seq,frame,0),b=ai_compensation_analyzer_fixture::image(seq,frame,1);auto before=a.pixels;
   auto invalid=a.view();--invalid.width;auto rejected=analyzer.process(invalid,b.view());require(!rejected&&analyzer.frameCount()==frame,"Rejected frame advanced history");
   require(!analyzer.initialize(0,dims[1])&&analyzer.ready()&&analyzer.frameCount()==frame,"Failed reinitialization lost clip state");
   auto r=analyzer.process(a.view(),b.view(),frame%2);if(!r)throw std::runtime_error(r.status().message);
   require(ai_compensation_analysis_fixture::hash(r.value())==ai_compensation_analyzer_fixture::hashes[seq][frame],"Native initialized AI analyzer changed");
   require(analyzer.frameCount()==frame+1&&a.pixels==before,"Analyzer count or input mutation differs");
  }
  analyzer.resetTemporalState();require(analyzer.ready()&&analyzer.frameCount()==0,"Temporal reset lost configuration");
  auto a=ai_compensation_analyzer_fixture::image(seq,0,0),b=ai_compensation_analyzer_fixture::image(seq,0,1);auto first=analyzer.process(a.view(),b.view());
  require(bool(first)&&ai_compensation_analysis_fixture::hash(first.value())==ai_compensation_analyzer_fixture::hashes[seq][0],"Temporal reset failed to reproduce first frame");
  analyzer.reset();require(!analyzer.ready()&&analyzer.frameCount()==0&&analyzer.roiHeight()==0&&!analyzer.process(a.view(),b.view()),"Analyzer reset retained active state");
 }
 {
  panostitchkit::DjiAiCompensationAnalyzer analyzer;
  for(const auto& dims:std::array<std::array<std::size_t,2>,5>{{{8192,1},{8192,4},{0,100},{16385,100},{257,257}}})require(!analyzer.initialize(dims[0],dims[1])&&!analyzer.ready(),"Invalid analyzer geometry accepted");
  require(!analyzer.initialize(8192,512,-1)&&!analyzer.initialize(8192,512,2),"Invalid temporal predecessor accepted");
 }

 for(unsigned shape=0;shape<6;++shape)for(unsigned variant=0;variant<2;++variant){const auto& dims=compensation_initialization_fixture::shapes[shape];
  auto initial=panostitchkit::initializeDjiCompensation(dims[0],dims[1],variant?dims[1]+17:0);
  require(bool(initial),"Ordinary initialization failed");
  require(compensation_initialization_fixture::hash(initial.value())==compensation_initialization_fixture::hashes[shape][variant][0],"Native ordinary constructor defaults changed");
  for(unsigned mode=0;mode<2;++mode){auto in=compensation_initialization_fixture::image(initial.value(),mode);in.options.include_dsp=mode;
   auto r=panostitchkit::analyzeDjiCompensationImages(in.first.view(),in.second.view(),in.state,in.options);if(!r)throw std::runtime_error(r.status().message);
   require(compensation_frame_fixture::hash(r.value().frame)==compensation_initialization_fixture::hashes[shape][variant][mode+1],"First image frame from ordinary constructor changed");
   require(in.state.first_frame&&!r.value().state.first_frame,"Ordinary initial state mutated or not advanced");
  }
 }
 for(const auto& dims:std::array<std::array<std::size_t,3>,7>{{{0,128,0},{128,0,0},{16385,128,0},{128,16385,0},{2048,128,16385},{257,47,0},{2048,128,1000}}}){
  auto r=panostitchkit::initializeDjiCompensation(dims[0],dims[1],dims[2]);require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Invalid ordinary constructor geometry accepted");
 }

 for(unsigned seq=0;seq<6;++seq){auto initial=ai_compensation_analysis_fixture::input(seq,0);auto ordinary=initial.ordinary;auto edge=initial.edge;
  for(unsigned frame=0;frame<4;++frame){auto a=ai_compensation_analysis_fixture::input(seq,frame);auto first=a.first.pixels,second=a.second.pixels;auto oldOrdinary=ordinary;auto oldEdge=edge;
   auto r=panostitchkit::analyzeDjiAiCompensationSeams(a.first.view(),a.second.view(),a.roi,a.dsp_width,ordinary,a.ordinary_options,edge,a.edge_options);
   if(!r)throw std::runtime_error(r.status().message);
   require(ai_compensation_analysis_fixture::hash(r.value())==ai_compensation_analysis_fixture::hashes[seq][frame],"Native combined AI compensation analysis changed");
   require(a.first.pixels==first&&a.second.pixels==second,"AI compensation changed input images");
   require(ordinary.centers==oldOrdinary.centers&&ordinary.current_means==oldOrdinary.current_means&&ordinary.history.gains.values==oldOrdinary.history.gains.values&&ordinary.history.normalized_histogram==oldOrdinary.history.normalized_histogram&&ordinary.first_frame==oldOrdinary.first_frame,"AI compensation changed ordinary input state");
   require(edge.centers==oldEdge.centers&&edge.gains==oldEdge.gains&&edge.history.histogram==oldEdge.history.histogram&&edge.history.y_gains==oldEdge.history.y_gains&&edge.first_frame==oldEdge.first_frame,"AI compensation changed edge input state");
   require(!r.value().ordinary.state.first_frame&&!r.value().edge.next.first_frame,"Paired compensation did not advance both states");
   ordinary=std::move(r.value().ordinary.state);edge=std::move(r.value().edge.next);
  }
 }
 for(unsigned trial=0;trial<8;++trial){auto a=ai_compensation_analysis_fixture::input(0,0);
  switch(trial){case 0:a.roi=a.first.height+1;break;case 1:a.dsp_width=1921;break;case 2:a.ordinary_options.render_width++;break;case 3:a.edge_options.render_width++;break;case 4:a.ordinary_options.include_dsp=false;break;case 5:a.edge.first_frame=false;break;case 6:a.edge_options.height=0;break;case 7:a.edge.gains[0].pop_back();break;}
  auto beforeOrdinary=a.ordinary;auto beforeEdge=a.edge;
  auto r=panostitchkit::analyzeDjiAiCompensationSeams(a.first.view(),a.second.view(),a.roi,a.dsp_width,a.ordinary,a.ordinary_options,a.edge,a.edge_options);
  require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Invalid paired compensation accepted");
  require(a.ordinary.current_means==beforeOrdinary.current_means&&a.ordinary.history.gains.values==beforeOrdinary.history.gains.values&&a.ordinary.history.normalized_histogram==beforeOrdinary.history.normalized_histogram&&a.edge.gains==beforeEdge.gains&&a.edge.history.histogram==beforeEdge.history.histogram,"Failed paired analysis advanced input history");
 }

 for(unsigned seq=0;seq<8;++seq){auto state=edge_compensation_images_fixture::initial(seq);for(unsigned frame=0;frame<4;++frame){auto a=edge_compensation_images_fixture::image(seq,frame,0),b=edge_compensation_images_fixture::image(seq,frame,1);auto originalA=a.pixels,originalB=b.pixels;auto before=state;auto r=panostitchkit::analyzeDjiEdgeCompensationImages(a.view(),b.view(),state,edge_compensation_images_fixture::options(seq));if(!r)throw std::runtime_error(r.status().message);require(edge_compensation_frame_fixture::hash(r.value())==edge_compensation_images_fixture::hashes[seq][frame],"Native edge image chain changed");require(a.pixels==originalA&&b.pixels==originalB&&state.gains==before.gains&&state.history.histogram==before.history.histogram&&state.history.classes==before.history.classes,"Image analysis changed caller inputs/state");require(!r.value().next.first_frame,"Image first-frame flag did not advance");state=std::move(r.value().next);}}
 {
  auto a=edge_compensation_images_fixture::image(0,0,0);auto o=edge_compensation_images_fixture::options(0);o.height++;auto r=panostitchkit::analyzeDjiEdgeCompensationImages(a.view(),a.view(),edge_compensation_images_fixture::initial(0),o);require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Mismatched edge DSP height accepted");
 }

 for(unsigned shape=0;shape<6;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial)for(unsigned eye=0;eye<2;++eye){
  using namespace edge_compensation_light_fixture;
  auto a=input(shape,eye,trial,fmt);auto r=panostitchkit::collectDjiEdgeCompensationLightStatistics(a.image.view(),a.mask.view(),a.left,a.right,eye);
  if(!r)throw std::runtime_error(r.status().message);
  if(hash(r.value())!=hashes[shape][fmt][trial][eye]){std::cerr<<"light shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" eye="<<eye<<" hash="<<std::hex<<hash(r.value())<<" expected="<<hashes[shape][fmt][trial][eye]<<std::dec<<"\n";throw std::runtime_error("Native edge light statistics changed");}
  for(unsigned x=0;x<a.image.width;++x)require(r.value().curves[0][x]==r.value().curves[1][a.image.width-1-x],"Light curve reversal changed");
 }
 {
  using namespace panostitchkit;auto a=edge_compensation_light_fixture::input(2,0,0,0);
  auto check=[&](const std::vector<std::int32_t>& l,int eye){auto r=collectDjiEdgeCompensationLightStatistics(a.image.view(),a.mask.view(),l,a.right,eye);require(!r&&r.status().code==ErrorCode::invalid_argument,"Invalid light inputs accepted");};
  check({},0);check(a.left,2);a.left[0]=-1;check(a.left,0);a.left[0]=a.image.height+1;check(a.left,0);
  a.image=ai_temporal_fixture::image(1921,1,0,0,PixelFormat::rgba8);a.mask=a.image;a.left.assign(1921,1);a.right=a.left;check(a.left,0);
 }

 {
  auto a=ai_temporal_fixture::image(17,31,0,0,panostitchkit::PixelFormat::rgba8);
  auto r=panostitchkit::collectDjiEdgeCompensationMaskStatistics(a.view(),a.view());
  require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Unsafe narrow native mask geometry accepted");
 }
 for(unsigned shape=0;shape<5;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial){
  auto a=edge_compensation_mask_fixture::input(shape,0,trial,fmt),b=edge_compensation_mask_fixture::input(shape,1,trial,fmt);
  auto result=panostitchkit::collectDjiEdgeCompensationMaskStatistics(a.view(),b.view(),trial==0?0:trial==1?1:.08f);
  if(!result)throw std::runtime_error(result.status().message);
  require(edge_compensation_mask_fixture::hash(result.value())==edge_compensation_mask_fixture::hashes[shape][fmt][trial],"Native edge mask/column output changed");
  require(result.value().mask.format==panostitchkit::PixelFormat::rgba8,"Edge mask format changed");
 }
 for(unsigned shape=0;shape<6;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  using namespace compensation_prepare_fixture;using namespace panostitchkit;
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=compensation_prepare_fixture::input(widths[shape],heights[shape],0,trial,pf),b=compensation_prepare_fixture::input(widths[shape],heights[shape],1,trial,pf);
  auto original=a.pixels;
  unsigned top=trial==0?0:(heights[shape]-1)*trial/4,roi=heights[shape]-top;if(trial==3)roi=1;
  auto r=prepareDjiCompensationImages(a.view(),b.view(),top,roi,outputWidths[shape],outputHeights[shape]);
  if(!r)throw std::runtime_error(r.status().message);
  require(hash(r.value())==hashes[shape][fmt][trial],"Native preparation output changed");
  require(a.pixels==original,"Preparation changed input image");
  for(const auto* pair:{&r.value().cropped,&r.value().statistics})for(const auto& im:*pair)
   require(im.width==outputWidths[shape]&&im.height==outputHeights[shape]&&im.format==pf&&im.row_stride==im.width*4,"Preparation output layout changed");
 }
 {
  using namespace panostitchkit;
  auto a=compensation_histogram_fixture::input(17,31,0,0,PixelFormat::rgba8);
  for(auto params:{std::array<unsigned,4>{31,1,1,1},{0,32,1,1},{0,0,1,1},{0,31,0,1},{0,31,1,16385},{0xffffffffu,1,1,1}}){
   auto r=prepareDjiCompensationImages(a.view(),a.view(),params[0],params[1],params[2],params[3]);
   require(!r&&r.status().code==ErrorCode::invalid_argument,"Invalid crop accepted");
  }
 }
 for(unsigned shape=0;shape<6;++shape){panostitchkit::DjiCompensationImageState last;
  for(unsigned trial=0;trial<4;++trial){auto in=compensation_images_fixture::input(shape,trial);if(trial)in.state=last;auto before=in.state;
   auto r=panostitchkit::analyzeDjiCompensationImages(in.first.view(),in.second.view(),in.state,in.options);
   if(!r)throw std::runtime_error(r.status().message);
   require(compensation_frame_fixture::hash(r.value().frame)==compensation_images_fixture::hashes[shape][trial],"Image-derived native CPU output changed");
   require(in.state.current_means==before.current_means&&in.state.history.means==before.history.means&&in.state.history.gains.values==before.history.gains.values&&in.state.centers==before.centers,"Image analysis changed input state");
   require(!r.value().state.first_frame,"Image state remains on first frame");last=std::move(r.value().state);
  }
 }
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"8 four-frame native edge image sequences, 144 native edge light fixtures, 60 native edge mask/column fixtures, 48 native crop/MPS preparation fixtures, 6 image sequences of 4 frames, native GPU statistics and CPU outputs; immutable state and no private runtime passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
