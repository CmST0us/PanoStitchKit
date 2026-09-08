// Version-pinned research bridge into native MetaCollector, excluded from SDK.
#include "research_eis_oracle_abi.hpp"
#include "research_sequence_digest.hpp"
#include "research_pano_context_geometry_1211.hpp"
#include "panostitchkit/eis_stabilizer.hpp"
#include "panostitchkit/p010_bt709.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <cstring>
#include <fstream>
#include <sstream>
#include <algorithm>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <GLKit/GLKMatrix3.h>
#include <filesystem>
@interface NSObject (PSKNativeHostResearch)
- (id)initWithPanoContext:(void*)context;
- (id)stitcher;
- (int)getStitchStatus;
- (void*)setup_info;
- (id)initEisCpuMaskWithPanoContext:(void*)context;
- (id)initEisCpuCylinderWithPanoContext:(void*)context;
- (id)initEisCylinderRotateWithPanoContext:(void*)context;
- (id)pipelineState;
- (id)pipelineStateProxy;
- (id<MTLBuffer>)vertices;
- (id)renderPipeline;
- (id)seamRectPass;
- (id)eisCylinderPass;
- (id)eisCylinderRotatePass;
- (id<MTLTexture>)upSeamTexture;
- (id<MTLTexture>)downSeamTexture;
- (id<MTLTexture>)cylinderTextureBuffer;
- (NSDictionary*)getCpstBuffers;
- (void)fetchRollingShutterCalibrationMeshForCamera;
@end
using namespace eis_oracle_abi;
// Observation only: invoke the original method with every argument unchanged.
// The scoped replacement is research-only and restored even if capture fails.
struct StitchObservation {
 using Function=id(*)(id,SEL,id,id,BOOL,id*);
 static inline Function original=nullptr;
 static inline id<MTLCommandQueue> queue=nil;
 static inline std::string prefix;
 static inline unsigned calls=0;
 Method method=nullptr;
 static void capture(id<MTLTexture> texture,const std::string& suffix){
  auto fence=[queue commandBuffer];[fence commit];[fence waitUntilCompleted];
  if(fence.status!=MTLCommandBufferStatusCompleted)
   throw std::runtime_error("Observation fence failed");
  if(!texture||texture.pixelFormat!=MTLPixelFormatBGRA8Unorm)
   throw std::runtime_error("Unexpected stitch observation texture");
  std::vector<unsigned char> bytes(texture.width*texture.height*4);
  [texture getBytes:bytes.data() bytesPerRow:texture.width*4
   fromRegion:MTLRegionMake2D(0,0,texture.width,texture.height) mipmapLevel:0];
  std::ofstream file(prefix+suffix,std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
  if(!file)throw std::runtime_error("Stitch observation write failed");
 }
 static id observe(id self,SEL selector,id up,id down,BOOL compensate,id* error){
  ++calls;
  capture(up,".hp-before0.bgra");capture(down,".hp-before1.bgra");
  id result=original(self,selector,up,down,compensate,error);
  capture(up,".hp-after0.bgra");capture(down,".hp-after1.bgra");
  capture(result,".hp-result.bgra");
  std::cout<<"native_hp_observation calls="<<calls<<" compensate="<<int(compensate)<<'\n'<<std::flush;
  return result;
 }
 StitchObservation(id<MTLCommandQueue> q,const char* destination){
  if(!std::getenv("PSK_NATIVE_OBSERVE_HP"))return;
  method=class_getInstanceMethod(NSClassFromString(@"DualStitcher"),
   sel_registerName("highPrecisionStitchSeamUp:down:isCompensate:error:"));
  if(!method||method_getNumberOfArguments(method)!=6)
   throw std::runtime_error("Missing high precision observation method");
  queue=q;prefix=destination;calls=0;
  std::cout<<"native_hp_observation_encoding="<<method_getTypeEncoding(method)<<'\n';
  original=reinterpret_cast<Function>(method_setImplementation(method,reinterpret_cast<IMP>(observe)));
 }
 ~StitchObservation(){if(method)method_setImplementation(method,reinterpret_cast<IMP>(original));}
};
// Native FrameMeta returned at 0x10021adf0 and copied at 0x100256f90.
// Keep the native vector alive for the subsequent Objective-C by-value call.
struct NativeGlobalFrame {
 int index=0;
 std::vector<Quaternion> attitudes;
 struct Temperature {bool valid=false;float value=0;} slave,master;
 long timestamp=0,exposure0=0,exposure1=0,auxiliaryTime=0;
 int auxiliaryIndex=0;
 double offset=0;
};
static_assert(sizeof(NativeGlobalFrame)==0x60);
static_assert(offsetof(NativeGlobalFrame,attitudes)==8);
static_assert(offsetof(NativeGlobalFrame,timestamp)==0x30);
static_assert(offsetof(NativeGlobalFrame,offset)==0x58);
@interface NSObject (PSKGlobalFrameResearch)
- (id)initWithDevice:(id)device commandQueue:(id)queue innateMeta:(const void*)innate
 videoInfo:(const void*)video staticInnate:(int)staticInnate lensType:(int)lensType resourcePath:(id)path;
- (void)getMatrixWithFrameMeta:(NativeGlobalFrame)frame;
- (void)getEisMatrixWithFrameMeta:(NativeGlobalFrame)frame;
- (void)setIntraFrameStabilize:(int)value;
- (void)setInterFrameStabilize:(int)value;
- (void)setStitcherType:(int)value;
- (void)setStitcherColorAdjust:(int)value;
- (void)setFrameIndex:(int)value;
- (void)setFrameIndexCurrent:(int)value;
- (void)setEisDeRollingLevel:(int)value;
- (void)renderToTexture:(id)output inTexture0:(id)first inTexture1:(id)second;
@end
template<class T> void set(void* lib,void* object,const char* name,T value) {
 loadFunction<void(*)(void*,T)>(lib,name)(object,value);
}
struct alignas(8) NativeInnate { unsigned char bytes[0x248]; };
struct NativeVideoInfo {
 std::string product,proto;
 float fps;
 int resource,mode,reserved,dbpa;
};
static_assert(sizeof(NativeVideoInfo)==0x48);
static_assert(offsetof(NativeVideoInfo,dbpa)==0x40);
struct NativeEisFrame {
 int index;
 const FrameMetaOfIMU *front,*current,*back;
 const void *temperatureSlave,*temperatureMaster;
 long exposure0,exposure1,timestamp;
};
static_assert(sizeof(NativeEisFrame)==72);
static_assert(offsetof(NativeEisFrame,temperatureSlave)==32);
@interface NSObject (PSKCurrentFrameResearch)
- (void)setEisFrameMeta:(const NativeEisFrame*)frame;
- (GLKMatrix3)getMatrixForCylinderEisAndHorizontal;
- (void)setDeRollingLevel:(int)level;
- (float*)EisGetCpuMeshForPanoAndRollingShutterCalibrationCamera00_ptr;
- (float*)EisGetCpuMeshForPanoAndRollingShutterCalibrationCamera01_ptr;
@end
// Pinned extractor destructor (0x1002fae68) owns nested vectors at 8/48/88.
// Pair move constructor (0x1002203a0) confirms 0x88 stride and scalar offsets.
struct ExtractedAttitude {
 std::uint64_t timestamp=0;
 // Extractor 0x1002fac80 constructs vector<float>(4); collector 0x10021883c
 // reads packed w/x/y/z floats and widens them into EIS x/y/z/w doubles.
 std::vector<std::vector<float>> quaternions;
 float offset=0;
};
struct ExtractedFrame {
 ExtractedAttitude current,previous,next;
 std::uint32_t vsync=0;
};
static_assert(sizeof(ExtractedAttitude)==0x28);
static_assert(sizeof(ExtractedFrame)==0x80);
static_assert(offsetof(ExtractedFrame,vsync)==0x78);
// Pinned SimplifiedMetaCollector setters, parser, and getters address these
// four libc++ vectors and flags directly (0x1002082d0..0x1002089cc).
// Own actual C++ objects here so native vector/string operations have lifetimes.
struct SimplifiedCollectorLayout {
 std::vector<std::pair<unsigned long long,std::vector<unsigned>>> exposures;
 std::vector<std::pair<unsigned long long,float>> temperatures;
 std::vector<long> offsets;
 std::vector<float> values;
 bool parsed=false,temperatureValid=false;
 std::string error;
};
static_assert(offsetof(SimplifiedCollectorLayout,temperatures)==0x18);
static_assert(offsetof(SimplifiedCollectorLayout,offsets)==0x30);
static_assert(offsetof(SimplifiedCollectorLayout,values)==0x48);
static_assert(offsetof(SimplifiedCollectorLayout,parsed)==0x60);
static_assert(offsetof(SimplifiedCollectorLayout,error)==0x68);
static_assert(sizeof(SimplifiedCollectorLayout)==0x80);
ExtractedAttitude extract(const std::optional<panostitchkit::TimedVideoAttitude>& value){
 ExtractedAttitude out;if(!value)return out;
 out.timestamp=value->timestamp;out.offset=value->offset;
 for(const auto& q:value->imu_to_world)out.quaternions.push_back({float(q.w),float(q.x),float(q.y),float(q.z)});
 return out;
}
int main(int argc,char**argv)try {
 if(argc!=6)throw std::runtime_error("Usage: pinned-bundle OSV video-resource dbpm dbpa (explicit research host inputs)");
 std::ifstream input(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(input),{}};
 unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
 if(sha.str()!="c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f")throw std::runtime_error("Wrong bundle");
 auto parsed=panostitchkit::readDjiVideoMetadata(argv[2]);if(!parsed)throw std::runtime_error(parsed.status().message);const auto& md=parsed.value();
 if(!md.calibration||!md.readout_time||!md.imu_sampling_rate||!md.sensor_frame_rate||!md.itd_value||!md.lro_value||!md.sensor_width||!md.sensor_height)throw std::runtime_error("Missing metadata");
 for(auto path:{"/System/Library/Frameworks/GLKit.framework/GLKit","/System/Library/Frameworks/Accelerate.framework/Accelerate","/System/Library/Frameworks/AppKit.framework/AppKit"})dlopen(path,RTLD_NOW|RTLD_GLOBAL);
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto ctor=loadFunction<void(*)(void*,bool)>(lib,"_ZN13MetaCollectorC1Eb");
 // Bounds from the pinned C2 constructor; guard tail detects unexpected writes.
 alignas(16) unsigned char storage[0xc10]{};std::memset(storage+0xb10,0xa5,0x100);void* object=storage;ctor(object,true);
 const auto slide=reinterpret_cast<std::uintptr_t>(ctor)-UINT64_C(0x100214f00);
 struct Cleanup {void* object;std::uintptr_t slide;~Cleanup(){reinterpret_cast<void(*)(void*)>(slide+UINT64_C(0x100198f04))(object);}} cleanup{object,slide};
 const auto& c=*md.calibration;
 std::cout<<"temperature_compensation master="<<c.master.temperature_compensation_enabled<<" slave="<<c.slave.temperature_compensation_enabled<<'\n';
 if(c.slave.image_width!=c.master.image_width||c.slave.image_height!=c.master.image_height||!c.slave.image_width||!c.slave.image_height)throw std::runtime_error("Invalid calibration dimensions");
 loadFunction<void(*)(void*,int,int)>(lib,"_ZN13MetaCollector18setCalibrationSizeEii")(object,c.slave.image_width,c.slave.image_height);
 set<const Intrinsic&>(lib,object,"_ZN13MetaCollector17setIntrinsicSlaveERKN19DUALFISHEYEVIDEOEIS9IntrinsicE",makeIntrinsic(c.slave));
 set<const Intrinsic&>(lib,object,"_ZN13MetaCollector18setIntrinsicMasterERKN19DUALFISHEYEVIDEOEIS9IntrinsicE",makeIntrinsic(c.master));
 set<const Extrinsic&>(lib,object,"_ZN13MetaCollector17setExtrinsicSlaveERKN19DUALFISHEYEVIDEOEIS9ExtrinsicE",makeExtrinsic(c.slave));
 set<const Extrinsic&>(lib,object,"_ZN13MetaCollector18setExtrinsicMasterERKN19DUALFISHEYEVIDEOEIS9ExtrinsicE",makeExtrinsic(c.master));
 set<unsigned long long>(lib,object,"_ZN13MetaCollector14setReadOutTimeEy",*md.readout_time);
 set<float>(lib,object,"_ZN13MetaCollector18setSensorFrameRateEf",*md.sensor_frame_rate);
 set<unsigned>(lib,object,"_ZN13MetaCollector19setImuSampleingRateEj",*md.imu_sampling_rate);
 set<int>(lib,object,"_ZN13MetaCollector11setITDValueEi",*md.itd_value);
 set<unsigned>(lib,object,"_ZN13MetaCollector11setLROValueEj",*md.lro_value);
 const std::pair<unsigned,unsigned> size{*md.sensor_width,*md.sensor_height};
 set<const std::pair<unsigned,unsigned>&>(lib,object,"_ZN13MetaCollector13setSensorSizeERKNSt3__14pairIjjEE",size);
 set<const std::string&>(lib,object,"_ZN13MetaCollector14setProductNameERKNSt3__112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE",md.product_name);
 set<const std::string&>(lib,object,"_ZN13MetaCollector16setProtoFileNameERKNSt3__112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE",md.proto_file_name);
 set<float>(lib,object,"_ZN13MetaCollector9setOsvFpsEf",*md.sensor_frame_rate);
 set<int>(lib,object,"_ZN13MetaCollector16setVideoResourceEi",std::stoi(argv[3]));
 set<int>(lib,object,"_ZN13MetaCollector7setDbpmEi",std::stoi(argv[4]));
 set<int>(lib,object,"_ZN13MetaCollector7setDbpaEi",std::stoi(argv[5]));
 // Diagnostic override until the extractor's lens-model source is recovered.
 if(md.calibration_lens_model){
  const float model=*md.calibration_lens_model;
  if(model<0||model>255)throw std::runtime_error("Unsupported native lens model range");
  set<int>(lib,object,"_ZN13MetaCollector12setLensModelEi",int(model));
  std::cout<<"native_lens_model_from_metadata="<<model<<'\n';
 }
 if(const char* lens=std::getenv("PSK_NATIVE_LENS_MODEL"))
  set<int>(lib,object,"_ZN13MetaCollector12setLensModelEi",std::stoi(lens));
 using Groups=std::vector<std::pair<unsigned long long,std::pair<float,std::vector<std::vector<double>>>>>;
 Groups groups;
 for(const auto& frame:md.imu_frames){const auto* group=frame.preferredAttitude();if(!group)continue;std::vector<std::vector<double>> q;for(const auto& v:group->imu_to_world)q.push_back({v.w,v.x,v.y,v.z});groups.push_back({frame.frame_timestamp,{group->offset,std::move(q)}});}
 set<const Groups&>(lib,object,"_ZN13MetaCollector28setImuAfterFusionQuaternionsERKNSt3__16vectorINS0_4pairIyNS2_IfNS1_INS1_IdNS0_9allocatorIdEEEENS3_IS5_EEEEEEEENS3_IS9_EEEE",groups);
 using Exposures=std::vector<std::pair<unsigned long long,std::vector<unsigned>>>;
 using Vsyncs=std::vector<std::pair<unsigned long long,unsigned>>;
 Exposures exposures;Vsyncs vsyncs;
 for(const auto& frame:md.imu_frames){
  exposures.push_back({frame.frame_timestamp,{frame.exposure_time.begin(),frame.exposure_time.end()}});
  if(frame.vsync_position)vsyncs.push_back({frame.frame_timestamp,*frame.vsync_position});
 }
 set<const Exposures&>(lib,object,"_ZN13MetaCollector13setExposeTimeERKNSt3__16vectorINS0_4pairIyNS1_IjNS0_9allocatorIjEEEEEENS3_IS6_EEEE",exposures);
 set<const Vsyncs&>(lib,object,"_ZN13MetaCollector14setImuVsyncPosERKNSt3__16vectorINS0_4pairIyjEENS0_9allocatorIS3_EEEE",vsyncs);
 using ExtractedFrames=std::vector<std::pair<unsigned long long,ExtractedFrame>>;
 ExtractedFrames frames;
 for(const auto& f:md.imu_frames)frames.push_back({f.frame_timestamp,{extract(f.multi_current),extract(f.multi_previous),extract(f.multi_next),f.vsync_position.value_or(0)}});
 set<const ExtractedFrames&>(lib,object,"_ZN13MetaCollector18setFrameMetaOfIMUsERKNSt3__16vectorINS0_4pairIyN33VideoMetadataInformationExtractor14FrameMetaOfIMUEEENS0_9allocatorIS5_EEEE",frames);
 using Temperatures=std::vector<std::pair<unsigned long long,float>>;
 Temperatures temperatures;
 for(const auto& f:md.imu_frames)if(f.sensor_temperature)temperatures.push_back({f.frame_timestamp,*f.sensor_temperature});
 std::cout<<"sensor_temperature_frames="<<temperatures.size()<<'\n';
 set<Temperatures&>(lib,object,"_ZN13MetaCollector20setSensorTemperatureERNSt3__16vectorINS0_4pairIyfEENS0_9allocatorIS3_EEEE",temperatures);
 auto parse=loadFunction<bool(*)(void*,bool)>(lib,"_ZN13MetaCollector13parseMetadataEb");bool valid=parse(object,false);
 unsigned mask;std::memcpy(&mask,storage+0x9e0,4);
 std::cout<<"native_parse="<<valid<<" raw_mask="<<std::hex<<mask<<std::dec
          <<" error="<<*reinterpret_cast<const std::string*>(storage+0x9f0)<<'\n';
 std::size_t quaternionWords=0;
 if(valid){
  auto getFrame=loadFunction<const FrameMetaOfIMU*(*)(void*,long)>(lib,"_ZN13MetaCollector28_getEisFrameMetaOfIMUAtIndexEl");
  auto getExposure=loadFunction<std::pair<long,long>(*)(void*,long)>(lib,"_ZN13MetaCollector21_getExposeTimeAtIndexEl");
  auto getTimestamp=loadFunction<long(*)(void*,long)>(lib,"_ZN13MetaCollector25_getFrameTimeStampAtIndexEl");
  auto getTemperature=loadFunction<float(*)(void*,long)>(lib,"_ZN13MetaCollector27getSensorTemperatureAtIndexEl");
  auto getTemperatureAtTime=loadFunction<float(*)(void*,long long)>(lib,"_ZN13MetaCollector20getSensorTemperatureEx");
  auto getTime=loadFunction<long(*)(void*,long)>(lib,"_ZN13MetaCollector17getTimeOffAtIndexEl");
  auto getIndexAtTime=loadFunction<long(*)(void*,long long)>(lib,"_ZN13MetaCollector19_getTimeOffsetIndexEx");
  auto getEisFrame=loadFunction<NativeEisFrame(*)(void*,long)>(lib,"_ZN13MetaCollector22getEisFrameMetaAtIndexEl");
  auto getGlobalFrame=loadFunction<NativeGlobalFrame(*)(void*,long)>(lib,"_ZN13MetaCollector20_getFrameMetaAtIndexEl");
  std::size_t globalQuaternionWords=0;
  auto checkGroup=[&](const ExtractedAttitude& raw,std::uint64_t timestamp,float offset,const std::vector<Quaternion>& values){
   if(timestamp!=raw.timestamp||std::memcmp(&offset,&raw.offset,4)||values.size()!=raw.quaternions.size())throw std::runtime_error("Native processed attitude header differs");
   for(std::size_t j=0;j<values.size();++j){const auto& q=raw.quaternions[j];Quaternion expected{double(q[1]),double(q[2]),double(q[3]),double(q[0])};if(std::memcmp(&values[j],&expected,sizeof(expected)))throw std::runtime_error("Native processed quaternion differs");quaternionWords+=4;}
  };
  for(std::size_t i=0;i<frames.size();++i){const auto& expected=frames[i].second;const auto& actual=*getFrame(object,long(i));
   checkGroup(expected.current,actual.current_timestamp,actual.current_offset,actual.current_attitudes);
   checkGroup(expected.previous,actual.previous_timestamp,actual.previous_offset,actual.previous_attitudes);
   checkGroup(expected.next,actual.next_timestamp,actual.next_offset,actual.next_attitudes);
   if(actual.vsync_position!=expected.vsync)throw std::runtime_error("Native processed vsync differs");
   const auto exposure=getExposure(object,long(i));const auto& input=md.imu_frames[i];
   if(input.exposure_time.size()<2||exposure.first!=input.exposure_time[0]||exposure.second!=input.exposure_time[1])throw std::runtime_error("Native processed exposure differs");
   if(getTimestamp(object,long(i))!=input.frame_timestamp)throw std::runtime_error("Native processed frame timestamp differs");
   if(input.sensor_temperature){const float actualTemp=getTemperature(object,long(i));if(std::memcmp(&actualTemp,&*input.sensor_temperature,4))throw std::runtime_error("Native processed sensor temperature differs");}
   const auto wrapper=getEisFrame(object,long(i));
   if(wrapper.index!=i||wrapper.current!=&actual||wrapper.timestamp!=input.frame_timestamp||wrapper.exposure0!=exposure.first||wrapper.exposure1!=exposure.second)throw std::runtime_error("Native frame wrapper differs");
   if(wrapper.temperatureSlave||wrapper.temperatureMaster)throw std::runtime_error("Unexpected collector-owned temperature pointers");
   if(i&&wrapper.front!=getFrame(object,long(i-1)))throw std::runtime_error("Native previous frame pointer differs");
   if(i+1<frames.size()&&wrapper.back!=getFrame(object,long(i+1)))throw std::runtime_error("Native next frame pointer differs");
   if(!i&&(!wrapper.front||!wrapper.front->current_attitudes.empty()))throw std::runtime_error("Native leading boundary is not empty");
   if(i+1==frames.size()&&(!wrapper.back||!wrapper.back->current_attitudes.empty()))throw std::runtime_error("Native trailing boundary is not empty");
   const auto global=getGlobalFrame(object,long(i));
   const auto& fused=groups.at(i).second.second;
   if(global.index!=i||global.attitudes.size()!=fused.size()||global.exposure0!=exposure.first||global.exposure1!=exposure.second)
    throw std::runtime_error("Native global frame header differs");
   for(std::size_t j=0;j<fused.size();++j){
    const auto& q=fused[j];const Quaternion expectedGlobal{q[1],q[2],q[3],q[0]};
    if(std::memcmp(&global.attitudes[j],&expectedGlobal,sizeof(expectedGlobal)))throw std::runtime_error("Native global quaternion differs");
    globalQuaternionWords+=4;
   }
  }
  std::cout<<"native_global_frames="<<frames.size()<<" exact_quaternion_double_words="<<globalQuaternionWords<<'\n';
  std::cout<<"processed_frames="<<frames.size()<<" exact_quaternion_double_words="<<quaternionWords<<'\n';
  if(getEisFrame(object,-1).index!=0||getEisFrame(object,long(frames.size())).index!=long(frames.size()-1))throw std::runtime_error("Native frame index clamping differs");
  std::cout<<"native_eis_frame_wrappers="<<frames.size()<<" boundary_clamping=exact temperature_route=separate\n";
  if(getTemperature(object,-1)!=-1.0F||getTemperature(object,long(frames.size()))!=-1.0F)
   throw std::runtime_error("Native temperature index sentinel differs");
  std::vector<long> offsets;
  for(std::size_t i=0;i<frames.size();++i){
   const long offset=long((md.imu_frames[i].frame_timestamp-md.imu_frames.front().frame_timestamp)/1000);
   if(getTime(object,long(i))!=offset)throw std::runtime_error("Native millisecond offset differs");
   offsets.push_back(offset);
  }
  if(offsets.empty()||!std::is_sorted(offsets.begin(),offsets.end()))throw std::runtime_error("Invalid time-query fixture");
  std::size_t timeQueries=0,midpointTies=0;
  auto checkTime=[&](long time){
   auto it=std::lower_bound(offsets.begin(),offsets.end(),time);
   std::size_t index=it==offsets.end()?offsets.size()-1:std::size_t(it-offsets.begin());
   if(index&&std::llabs(offsets[index-1]-time)<std::llabs(offsets[index]-time))--index;
   if(getIndexAtTime(object,time)!=long(index))throw std::runtime_error("Native nearest time index differs");
   const float expected=getTemperature(object,long(index)),actual=getTemperatureAtTime(object,time);
   if(std::memcmp(&expected,&actual,4))throw std::runtime_error("Native time temperature differs");
   ++timeQueries;
  };
  checkTime(-1);checkTime(offsets.back()+1);
  for(std::size_t i=0;i<offsets.size();++i){
   checkTime(offsets[i]);
   if(i){const long mid=offsets[i-1]+(offsets[i]-offsets[i-1])/2;
    checkTime(mid-1);checkTime(mid);checkTime(mid+1);
    if(offsets[i]>offsets[i-1]&&(offsets[i]-offsets[i-1])%2==0)++midpointTies;
   }
  }
  std::cout<<"native_temperature_time_queries="<<timeQueries<<" midpoint_ties="<<midpointTies
           <<" tie=later index_out_of_range=-1 offset_unit=milliseconds\n";
  auto parseSecond=loadFunction<bool(*)(void*)>(lib,"_ZN23SimplifiedMetaCollector13parseMetadataEv");
  auto secondAtIndex=loadFunction<float(*)(void*,long)>(lib,"_ZN23SimplifiedMetaCollector27getSensorTemperatureAtIndexEl");
  auto secondAtTime=loadFunction<float(*)(void*,long long)>(lib,"_ZN23SimplifiedMetaCollector20getSensorTemperatureEx");
  // Synthetic inputs deliberately use unrelated temperature timestamps. The
  // native collector aligns values by ordinal and times from exposures.
  for(bool missing:{false,true}){
   SimplifiedCollectorLayout second;
   second.exposures={{1000000,{1,100}},{1020000,{1,100}},{1040000,{1,100}}};
   second.temperatures={{99,11.0F},{7,22.0F},{500,33.0F}};
   if(missing)second.temperatures.pop_back();
   if(!parseSecond(&second)||!second.parsed||second.temperatureValid==missing)
    throw std::runtime_error("Secondary native validity differs");
   if(second.offsets!=std::vector<long>({0,20,40}))throw std::runtime_error("Secondary exposure timeline differs");
   if(missing){
    if(!second.values.empty()||second.error.empty()||secondAtIndex(&second,0)!=-1.0F)
     throw std::runtime_error("Secondary mismatched count handling differs");
   }else{
    if(second.values!=std::vector<float>({11,22,33})||secondAtIndex(&second,-1)!=-1.0F||secondAtIndex(&second,3)!=-1.0F)
     throw std::runtime_error("Secondary ordinal temperature lookup differs");
    for(const auto& query:std::vector<std::pair<long,float>>{{-1,11},{0,11},{9,11},{10,22},{11,22},{20,22},{29,22},{30,33},{40,33},{41,33}})
     if(secondAtTime(&second,query.first)!=query.second)throw std::runtime_error("Secondary nearest temperature lookup differs");
   }
  }
  std::cout<<"native_secondary_temperature=ordinal exposure_timeline=milliseconds timestamp_join=none count_mismatch=invalid synthetic_cases=2\n";
  std::vector<std::size_t> trackIds;
  for(const auto& e:md.exposure_frames)
   if(std::find(trackIds.begin(),trackIds.end(),e.metadata_track)==trackIds.end())trackIds.push_back(e.metadata_track);
  if(trackIds.empty())throw std::runtime_error("Expected a real exposure track");
  std::cout<<"real_exposure_track_count="<<trackIds.size()<<'\n';
  for(auto track:trackIds){
   SimplifiedCollectorLayout second;
   for(const auto& e:md.exposure_frames)if(e.metadata_track==track)
    second.exposures.push_back({e.frame_timestamp,{e.exposure_time.begin(),e.exposure_time.end()}});
   for(const auto& t:md.sensor_temperature_frames)if(t.metadata_track==track)
    second.temperatures.push_back({t.frame_timestamp,t.value});
   const auto source=panostitchkit::VideoTemperatureTimeline::fromMetadata(md,track);
   if(!source||!parseSecond(&second)||source.value().valid()!=second.temperatureValid)
    throw std::runtime_error("Real temperature timeline validity differs");
   if(!second.temperatureValid){
    if(source.value().atIndex(0)!=-1.0F||secondAtIndex(&second,0)!=-1.0F)
     throw std::runtime_error("Missing temperature fallback differs");
    std::cout<<"real_temperature_track="<<track<<" unavailable=1 fallback=-1\n";
    continue;
   }
   std::size_t queries=0;
   auto compare=[&](long query,bool time){
    const float actual=time?source.value().atTimeMilliseconds(query):source.value().atIndex(query);
    const float expected=time?secondAtTime(&second,query):secondAtIndex(&second,query);
    if(std::memcmp(&actual,&expected,4))throw std::runtime_error("Source/native real temperature timeline differs");
    ++queries;
   };
   compare(-1,false);compare(long(second.values.size()),false);
   compare(-1,true);compare(second.offsets.back()+1,true);
   for(std::size_t i=0;i<second.values.size();++i){
    compare(long(i),false);compare(second.offsets[i],true);
    if(i){const long mid=second.offsets[i-1]+(second.offsets[i]-second.offsets[i-1])/2;
     compare(mid-1,true);compare(mid,true);compare(mid+1,true);}
   }
   std::cout<<"real_temperature_track="<<track<<" source_native_exact_queries="<<queries<<'\n';
  }
 }
 auto video=loadFunction<NativeVideoInfo(*)(void*)>(lib,"_ZN13MetaCollector12getVideoInfoEv")(object);
 std::cout<<"video product="<<video.product<<" proto="<<video.proto<<" fps="<<video.fps<<" resource="<<video.resource<<" mode="<<video.mode<<" dbpa="<<video.dbpa<<'\n';
 auto innate=loadFunction<NativeInnate(*)(void*,int)>(lib,"_ZN13MetaCollector13getInnateMetaEi")(object,240);
 for(unsigned offset:{0x208U,0x218U,0x21cU,0x220U,0x224U,0x228U,0x22cU,0x230U,0x234U,0x238U,0x23cU,0x240U,0x244U}){int value;std::memcpy(&value,innate.bytes+offset,4);std::cout<<"innate offset="<<std::hex<<offset<<std::dec<<" value="<<value<<'\n';}
 // Exercise native ownership and copying before attempting renderer setup.
 // C2 0x10014f788 bounds the context at 0x738; D2 0x100127ab8 releases it.
 if(valid){
  alignas(16) unsigned char context[0x838]{};std::memset(context+0x738,0xa5,0x100);
  // Seed only known scalar fields, never pointers or C++ objects. This reveals
  // producer-owned fields that the native constructor leaves untouched.
  const std::vector<std::pair<unsigned,unsigned>> scalarFields={
   {0x64,4},{0x68,4},{0x90,4},{0x138,4},{0x3f8,4},{0x3fc,4},{0x458,4},
   {0x430,4},{0x440,4},{0x444,4},{0x448,4},{0x470,4},
   {0x98,8},{0xa0,8},{0x718,8},
   {0x3d1,1},{0x414,1},{0x488,1},{0x49d,1},{0x49e,1},{0x6f9,1},{0x710,1}};
  for(auto [offset,size]:scalarFields)std::memset(context+offset,0xa5,size);
  reinterpret_cast<void(*)(void*)>(slide+UINT64_C(0x10014f788))(context);
  struct ContextCleanup {void* p;std::uintptr_t slide;~ContextCleanup(){reinterpret_cast<void(*)(void*)>(slide+UINT64_C(0x100127ab8))(p);}} contextCleanup{context,slide};
  // Defaults consumed by DualStitcher and the type-4 rendering passes. Record
  // their real constructor values before choosing explicit producer overrides.
  for(unsigned offset:{0x64U,0x68U,0x90U,0x138U,0x3f8U,0x3fcU,0x458U}){
   int value;std::memcpy(&value,context+offset,4);
   std::cout<<"context.snapshot.int offset="<<std::hex<<offset<<std::dec<<" value="<<value<<'\n';
  }
  for(unsigned offset:{0x430U,0x440U,0x444U,0x448U,0x470U}){
   float value;std::memcpy(&value,context+offset,4);
   std::cout<<"context.snapshot.float offset="<<std::hex<<offset<<std::dec<<" value="<<value<<'\n';
  }
  for(unsigned offset:{0x98U,0xa0U,0x718U}){
   double value;std::memcpy(&value,context+offset,8);
   std::cout<<"context.snapshot.double offset="<<std::hex<<offset<<std::dec<<" value="<<value<<'\n';
  }
  for(unsigned offset:{0x3d1U,0x414U,0x488U,0x49dU,0x49eU,0x6f9U,0x710U})
   std::cout<<"context.snapshot.byte offset="<<std::hex<<offset<<std::dec<<" value="<<unsigned(context[offset])<<'\n';
  for(auto [offset,size]:scalarFields){
   const bool untouched=std::all_of(context+offset,context+offset+size,[](unsigned char v){return v==0xa5;});
   std::cout<<"context.scalar offset="<<std::hex<<offset<<std::dec<<" constructor_wrote="<<!untouched<<'\n';
   if(untouched)std::memset(context+offset,0,size);
  }
  reinterpret_cast<void(*)(void*,const void*)>(slide+UINT64_C(0x10014f348))(context+0x140,&innate);
  auto& contextVideo=*reinterpret_cast<NativeVideoInfo*>(context+0x388);
  contextVideo.product=video.product;contextVideo.proto=video.proto;contextVideo.fps=video.fps;
  contextVideo.resource=video.resource;contextVideo.mode=video.mode;contextVideo.dbpa=video.dbpa;
  if(std::memcmp(context+0x340,innate.bytes+0x200,0x48))throw std::runtime_error("Native context timing/grid copy differs");
  const unsigned nativeOutputWidth=std::getenv("PSK_NATIVE_OUTPUT_WIDTH")?std::stoul(std::getenv("PSK_NATIVE_OUTPUT_WIDTH")):*md.sensor_width*2;
  if(nativeOutputWidth!=3840&&nativeOutputWidth!=6000&&nativeOutputWidth!=7680)throw std::runtime_error("Unsupported probe output width");
  const unsigned nativeOutputHeight=nativeOutputWidth/2;
  setPanoContextGeometry1211(context,*md.sensor_width,*md.sensor_height,
                            nativeOutputWidth,nativeOutputHeight,true,3);
  double eyeWidth,eyeHeight,outputWidth,outputHeight;
  std::memcpy(&eyeWidth,context+0x98,8);std::memcpy(&eyeHeight,context+0xa0,8);
  std::memcpy(&outputWidth,context+0xb8,8);std::memcpy(&outputHeight,context+0xc0,8);
  std::cout<<"native_context_explicit_geometry eye="<<eyeWidth<<'x'<<eyeHeight
           <<" output="<<outputWidth<<'x'<<outputHeight<<" method=3 type=4 renderer_setup=not_run\n";
  if(const char* capture=std::getenv("PSK_NATIVE_GLOBAL_FRAME_SETUP")){@autoreleasepool{
   id<MTLDevice> device=MTLCreateSystemDefaultDevice();
   id<MTLCommandQueue> queue=[device newCommandQueue];
   id eis=[[NSClassFromString(@"EisWrapper") alloc]initWithDevice:device commandQueue:queue
        innateMeta:&innate videoInfo:&video staticInnate:0 lensType:0 resourcePath:nil];
   if(!eis)throw std::runtime_error("Native EIS wrapper is nil");
   auto frame=loadFunction<NativeGlobalFrame(*)(void*,long long)>(lib,"_ZN13MetaCollector12getFrameMetaEx")(object,0);
   if(frame.attitudes.empty())throw std::runtime_error("Native direction anchor is empty");
   [eis getMatrixWithFrameMeta:frame];
   float matrix[16];std::memcpy(matrix,reinterpret_cast<const unsigned char*>(eis)+0x480,sizeof(matrix));
   for(float value:matrix)if(!std::isfinite(value))throw std::runtime_error("Native direction matrix is nonfinite");
   if(matrix[3]!=0||matrix[7]!=0||matrix[11]!=0||matrix[12]!=0||matrix[13]!=0||matrix[14]!=0||matrix[15]!=1)
    throw std::runtime_error("Native direction matrix affine layout differs");
   panostitchkit::DjiOq101EisStabilizer source;
   const auto initialized=source.initialize(md);
   if(!initialized)throw std::runtime_error(initialized.message);
   const auto sourceFrame=source.matrices(md,0);
   if(!sourceFrame)throw std::runtime_error(sourceFrame.status().message);
   float expectedMatrix[16]{};expectedMatrix[15]=1;
   for(int row=0;row<3;++row)for(int column=0;column<3;++column)
    expectedMatrix[column*4+row]=float(sourceFrame.value().direction_lock(row,column));
   if(std::memcmp(matrix,expectedMatrix,sizeof(matrix)))throw std::runtime_error("Source/native wrapper direction matrix differs");
   std::cout<<"native_global_direction_source_exact_float_words=16\n";
   std::ofstream output(capture,std::ios::binary);output.write(reinterpret_cast<const char*>(matrix),sizeof(matrix));
   if(!output)throw std::runtime_error("Cannot write native direction matrix");
   std::cout<<"native_global_direction anchor="<<frame.index<<" quaternion_count="<<frame.attitudes.size()<<" matrix=";
   for(float value:matrix)std::cout<<std::hexfloat<<value<<',';
   std::cout<<std::defaultfloat<<" render=not_run\n";
   auto getCurrent=loadFunction<NativeEisFrame(*)(void*,long)>(lib,"_ZN13MetaCollector22getEisFrameMetaAtIndexEl");
   std::size_t currentWords=0;
   std::size_t wrapperMeshWords=0;
   id meshPipeline=nil;
   if(std::getenv("PSK_NATIVE_PIPELINE_MESH")){
    id ownedEis=[eis retain];std::memcpy(context+0x3e8,&ownedEis,sizeof(ownedEis));
    meshPipeline=[[NSClassFromString(@"PanoPipeline") alloc]initWithPanoContext:context];
    if(!meshPipeline)throw std::runtime_error("Native mesh pipeline is nil");
    [meshPipeline setDeRollingLevel:0];
   }
   [eis setDeRollingLevel:0];
   for(std::size_t i=0;i<std::min<std::size_t>(32,md.imu_frames.size());++i){
    const auto current=getCurrent(object,long(i));
    [eis setEisFrameMeta:&current];
    if(meshPipeline)[meshPipeline fetchRollingShutterCalibrationMeshForCamera];
    const GLKMatrix3 actual=[eis getMatrixForCylinderEisAndHorizontal];
    if(const char* dump=std::getenv("PSK_NATIVE_WRAPPER_MESH_DUMP")){
     std::filesystem::create_directories(dump);
     for(int eye=0;eye<2;++eye){
      const float* native=nullptr;
      if(meshPipeline)std::memcpy(&native,reinterpret_cast<const unsigned char*>(meshPipeline)+(eye?0x2a0:0x2b0),sizeof(native));
      else native=eye?[eis EisGetCpuMeshForPanoAndRollingShutterCalibrationCamera00_ptr]:[eis EisGetCpuMeshForPanoAndRollingShutterCalibrationCamera01_ptr];
      if(!native)throw std::runtime_error("Missing native mesh");
      std::ofstream file(std::filesystem::path(dump)/(std::to_string(i)+(eye?"-master.uv":"-slave.uv")),std::ios::binary);
      file.write(reinterpret_cast<const char*>(native),240*120*2*sizeof(float));
      if(!file)throw std::runtime_error("Native mesh write failed");
     }
    }

    if(const char* reference=std::getenv("PSK_NATIVE_WRAPPER_MESH_REFERENCE")){
     for(int eye=0;eye<2;++eye){
      const auto path=std::filesystem::path(reference)/(std::to_string(i)+(eye?"-master.uv":"-slave.uv"));
      std::ifstream input(path,std::ios::binary);
      std::vector<char> expectedBytes((std::istreambuf_iterator<char>(input)),{});
      constexpr std::size_t meshBytes=240*120*2*sizeof(float);
      if(expectedBytes.size()!=meshBytes)throw std::runtime_error("Missing or invalid wrapper mesh reference");
      const float* native=nullptr;
      if(meshPipeline){
       // Native pair stores camera00/master first, camera01/slave second.
       std::memcpy(&native,reinterpret_cast<const unsigned char*>(meshPipeline)+(eye?0x2a0:0x2b0),sizeof(native));
      }else native=eye?[eis EisGetCpuMeshForPanoAndRollingShutterCalibrationCamera00_ptr]
                             :[eis EisGetCpuMeshForPanoAndRollingShutterCalibrationCamera01_ptr];
      if(!native||std::memcmp(native,expectedBytes.data(),meshBytes)){
       std::cerr<<"native_wrapper_mesh_difference frame="<<i<<" eye="<<eye<<'\n';
       throw std::runtime_error("Native wrapper mesh differs from source-verified reference");
      }
      wrapperMeshWords+=meshBytes/sizeof(float);
     }
    }
    const auto expected=i?source.matrices(md,i):sourceFrame;
    if(!expected)throw std::runtime_error(expected.status().message);
    for(unsigned j=0;j<9;++j){
     // GLKMatrix3.m stores columns; SDK studio_view explicitly stores rows.
     const unsigned sourceIndex=(j%3)*3+j/3;
     const float value=float(expected.value().studio_view.row_major[sourceIndex]);
     if(std::memcmp(&actual.m[j],&value,4)){
      for(unsigned k=0;k<9;++k)std::cerr<<"matrix_pair "<<k<<' '<<std::hexfloat<<actual.m[k]<<' '<<float(expected.value().studio_view.row_major[k])<<std::defaultfloat<<'\n';
      std::cerr<<"native_current_matrix_difference frame="<<i<<" element="<<j
               <<" actual="<<std::hexfloat<<actual.m[j]<<" expected="<<value<<std::defaultfloat<<'\n';
      throw std::runtime_error("Source/native current-frame cylinder matrix differs");
     }
     ++currentWords;
    }
   }
   std::cout<<"native_current_frame_source_exact_float_words="<<currentWords<<'\n';
   if(wrapperMeshWords)std::cout<<"native_wrapper_mesh_reference_exact_float_words="<<wrapperMeshWords<<'\n';
   if(meshPipeline)std::cout<<"native_pipeline_mesh_mode=synchronous_fallback frame_count=32\n";
   [meshPipeline release];
   [eis release];[queue release];[device release];
  }}
  const char* rendererRoot=std::getenv("PSK_NATIVE_RENDERER_SETUP");
  const char* dualRoot=std::getenv("PSK_NATIVE_DUAL_SETUP");
  if(const char* root=rendererRoot?rendererRoot:dualRoot){@autoreleasepool{
   namespace fs=std::filesystem;
   const fs::path resources=fs::absolute(root);
   const auto model=(resources/"ml_fis.framework/Resources/model").string();
   const auto cfg=(resources/"ml_fis.framework/Resources/cfg").string();
   const auto log=fs::absolute("build/native_dual_host_logs").string();
   if(!fs::is_directory(model)||!fs::is_directory(cfg))throw std::runtime_error("Missing explicit host model/cfg");
   fs::create_directories(log);
   auto put=[&](unsigned offset,auto value){std::memcpy(context+offset,&value,sizeof(value));};
   id<MTLDevice> device=MTLCreateSystemDefaultDevice();
   if(!device)throw std::runtime_error("No Metal device");
   put(0xd0,device);put(0xd8,[device newCommandQueue]);
   put(0xf0,[[NSString alloc]initWithUTF8String:resources.c_str()]);
   if(std::getenv("PSK_NATIVE_INTEGER_OUTPUT"))throw std::runtime_error("16UI is a DNG path requiring auxiliary sRGB inputs and dimensions; OSV-only probe cannot supply its contract");
   put(0xe0,std::uint64_t(MTLPixelFormatRGBA16Float));
   put(0x6f9,std::uint8_t(0));
   put(0x418,log.c_str());put(0x420,model.c_str());put(0x428,cfg.c_str());
   put(0x470,0.1F);
   // Context stitcher.type=3 selects generic AI (inner method 1); the
   // producer's ML-enable byte selects inner high precision method 3.
   const bool ordinaryAi=std::getenv("PSK_ORDINARY_AI")!=nullptr;
   put(0x414,std::uint8_t(!ordinaryAi));
   put(0x468,[[NSString alloc]initWithUTF8String:video.product.c_str()]);
   // Producer 0x1001553e4..43c compares ProductName::kProductName_10_1_0;
   // +0x460 is a product-derived eye-order flag, not a generic user option.
   put(0x460,std::int32_t(video.product=="10.1.0"));
   id renderer=nil,pipeline=nil;
   if(rendererRoot){
    const char* shader=std::getenv("PSK_NATIVE_RENDERER_SHADER");
    if(!shader||!fs::is_regular_file(shader))throw std::runtime_error("Missing renderer shader");
    put(0xe8,[[NSString alloc]initWithUTF8String:shader]);
    if(std::getenv("PSK_NATIVE_RENDER_FRAME0")){
     for(unsigned eye=0;eye<2;++eye){
      // updateMask prefixes resource root/Stitcher-Mac.bundle/case_00.
      const std::string mask=video.product=="10.2.0"
          ? (eye?"102_mask_00.png":"102_mask_01.png")
          : (eye?"masks/default/mask_01.png":"masks/default/mask_00.png");
      put(0x118+eye*8,[[NSString alloc]initWithUTF8String:mask.c_str()]);
     }
    }
    put(0x3d0,std::uint8_t(1));put(0x3d1,std::uint8_t(1));
    // Extractor producer zeroes the context before construction and does not
    // set +0x710. 0x100159418 is the separate DNG producer.
    put(0x710,std::uint8_t(std::getenv("PSK_NATIVE_DNG_MATRIX")!=nullptr));
    std::cout<<"native_renderer_initialization=starting\n"<<std::flush;
    renderer=[[NSClassFromString(@"PanoRendererImpl") alloc]initWithPanoContext:context];
    pipeline=[renderer renderPipeline];
    id eis=nil;std::memcpy(&eis,context+0x3e8,sizeof(eis));
    bool passes=true;
    for(id pass:{[pipeline seamRectPass],[pipeline eisCylinderPass],[pipeline eisCylinderRotatePass]})
     passes=passes&&[pass pipelineState]&&[pass pipelineStateProxy]&&[[pass vertices] length];
    const bool textures=[pipeline upSeamTexture]&&[pipeline downSeamTexture]&&[pipeline cylinderTextureBuffer];
    std::cout<<"native_renderer pipeline="<<[NSStringFromClass([pipeline class]) UTF8String]
             <<" eis="<<(eis!=nil)<<" passes="<<passes<<" textures="<<textures<<'\n'<<std::flush;
    if(![pipeline isKindOfClass:NSClassFromString(@"FisheyeToCylinderEisPipeline")]||!eis||!passes||!textures)
     throw std::runtime_error("Native renderer setup incomplete");
   }
   std::cout<<"native_dual_host_initialization=starting\n"<<std::flush;
   id wrapper=rendererRoot?[[pipeline stitcher] retain]:[[NSClassFromString(@"DualStitcher") alloc]initWithPanoContext:context];
   if(!wrapper)throw std::runtime_error("Native DualStitcher wrapper is nil");
   id inner=[wrapper stitcher];const int status=inner?[inner getStitchStatus]:0;
   auto* setup=static_cast<unsigned char*>([wrapper setup_info]);
   long method=-1;int width=0,height=0;
   if(setup){std::memcpy(&method,setup+0x18,8);std::memcpy(&width,setup+0x4c,4);std::memcpy(&height,setup+0x48,4);}
   std::cout<<"native_dual_host method="<<method<<" seam="<<width<<'x'<<height
            <<" status="<<std::hex<<status<<std::dec<<" inner="<<(inner!=nil)<<'\n'<<std::flush;
   const int readyBit=ordinaryAi?0x10:0x100,failedBit=ordinaryAi?0x20:0x200;
   const bool ok=inner&&(status&readyBit)&&!(status&failedBit)&&method==(ordinaryAi?1:3)&&width>0&&height>0;
   if(renderer&&ok){if(const char* captureBase=std::getenv("PSK_NATIVE_RENDER_FRAME0")){
    if(std::getenv("PSK_NATIVE_DIGEST_ONLY")&&!std::getenv("PSK_SEQUENCE_DIGEST"))throw std::runtime_error("Digest-only requires manifest");
    const unsigned frameCount=std::getenv("PSK_NATIVE_RENDER_FRAME_COUNT")?std::stoul(std::getenv("PSK_NATIVE_RENDER_FRAME_COUNT")):1;
    if(frameCount<1||frameCount>100000)throw std::runtime_error("Expected 1..100000 decoded frames");
    std::ofstream digests;if(const char* path=std::getenv("PSK_SEQUENCE_DIGEST")){digests.open(path);if(!digests)throw std::runtime_error("Cannot open digest manifest");}
    const std::string inputRoot=std::getenv("PSK_NATIVE_P010_ROOT")?std::getenv("PSK_NATIVE_P010_ROOT"):"build/real_p010";
    std::array<std::ifstream,2> streams;for(unsigned eye=0;eye<2;++eye){streams[eye].open(inputRoot+"/eye"+std::to_string(eye)+".p010",std::ios::binary);if(!streams[eye])throw std::runtime_error("Cannot open P010 stream");}
    for(unsigned frameIndex=0;frameIndex<frameCount;++frameIndex){@autoreleasepool{
    const std::string capturePath=std::string(captureBase)+(frameIndex?".frame"+std::to_string(frameIndex):"");
    const char* destination=capturePath.c_str();
    std::cout<<"native_renderer_frame_index="<<frameIndex<<'\n'<<std::flush;
    using namespace panostitchkit;
    auto current=loadFunction<NativeEisFrame(*)(void*,long)>(lib,"_ZN13MetaCollector22getEisFrameMetaAtIndexEl")(object,frameIndex);
    auto anchor=loadFunction<NativeGlobalFrame(*)(void*,long long)>(lib,"_ZN13MetaCollector12getFrameMetaEx")(object,0);
    [renderer setEisFrameMeta:&current];[renderer setFrameIndex:frameIndex];[renderer setFrameIndexCurrent:frameIndex];
    [renderer setEisDeRollingLevel:0];[renderer getEisMatrixWithFrameMeta:anchor];
    [renderer setIntraFrameStabilize:1];[renderer setInterFrameStabilize:1];[renderer setStitcherType:3];
    // Default property set to 1 at 0x10000ac80..8c, forwarded at
    // 0x1001572b8..2d0 (ordinary, non-sun-glare path).
    [renderer setStitcherColorAdjust:1];
    const std::size_t w=*md.sensor_width,h=*md.sensor_height,n=w*h;
    id<MTLTexture> inputs[2];
    for(unsigned eye=0;eye<2;++eye){
     std::vector<std::uint16_t> raw(n*3/2),half(n*4);
     auto& input=streams[eye];
     input.read(reinterpret_cast<char*>(raw.data()),raw.size()*2);
     if(std::size_t(input.gcount())!=raw.size()*2)throw std::runtime_error("Missing decoded P010 frame");
     sequenceDigest(digests,"input",frameIndex,eye,raw.data(),raw.size()*2);
     ConstP010Bt709LimitedView view{w,h,{raw.data(),w*2,n*2},{raw.data()+n,w*2,n}};
     Rgba16FloatBufferView out{half.data(),w,h,w*8,n*8};
     if(!convertP010Bt709LimitedToRgba16Float(view,out))throw std::runtime_error("Input conversion failed");
     auto descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
     descriptor.storageMode=MTLStorageModeShared;descriptor.usage=MTLTextureUsageShaderRead;
     inputs[eye]=[device newTextureWithDescriptor:descriptor];
     [inputs[eye] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:half.data() bytesPerRow:w*8];
    }
    auto descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:nativeOutputWidth height:nativeOutputHeight mipmapped:NO];
    descriptor.storageMode=MTLStorageModeShared;descriptor.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    id<MTLTexture> output=[device newTextureWithDescriptor:descriptor];
    id<MTLCommandQueue> queue=nil;std::memcpy(&queue,context+0xd8,sizeof(queue));
    StitchObservation observation(queue,destination);
    std::cout<<"native_renderer_input="<<"P010-to-half"<<" output_format="<<[output pixelFormat]<<"\n";
    std::cout<<"native_renderer_frame0=starting\n"<<std::flush;
    [renderer renderToTexture:output inTexture0:inputs[0] inTexture1:inputs[1]];
    if(std::getenv("PSK_NATIVE_OBSERVE_HP")&&StitchObservation::calls!=1)
     throw std::runtime_error("Expected one original high precision call");
    id<MTLCommandBuffer> fence=[queue commandBuffer];[fence commit];[fence waitUntilCompleted];
    if(std::getenv("PSK_NATIVE_CAPTURE_CPST")&&sequenceCaptureFrame(frameIndex)){
     NSDictionary* cpst=[[pipeline stitcher]getCpstBuffers];
     if(!cpst)throw std::runtime_error("Missing native CPST dictionary");
     const std::int32_t extents[]={[cpst[@"ext_alpha_h"] intValue],[cpst[@"edge_ext_alpha_h"] intValue]};
     auto write=[&](const std::string& key,const void* data,std::size_t size){
      std::ofstream file(std::string(destination)+".cpst-"+key,std::ios::binary);
      file.write(static_cast<const char*>(data),size);
      if(!file)throw std::runtime_error("CPST capture write failed");
     };
     write("extents.i32",extents,sizeof(extents));
     for(NSString* key in @[@"y00",@"cr00",@"cb00",@"y01",@"cr01",@"cb01",@"alpha00",@"alpha01",@"mean_gray00",@"mean_gray01"]){
      id<MTLBuffer> buffer=cpst[key];
      if(!buffer||!buffer.contents)throw std::runtime_error("Missing readable native CPST buffer");
      write(std::string(key.UTF8String)+".f32",buffer.contents,buffer.length);
      std::cout<<"native_cpst key="<<key.UTF8String<<" bytes="<<buffer.length<<'\n';
     }
    }
    if(!std::getenv("PSK_NATIVE_FINAL_ONLY")&&sequenceCaptureFrame(frameIndex)){
    unsigned stageIndex=0;
    for(id<MTLTexture> stage:{[pipeline upSeamTexture],[pipeline downSeamTexture],[pipeline cylinderTextureBuffer]}){
     const auto format=[stage pixelFormat];
     const std::size_t bpp=(format==MTLPixelFormatRGBA16Float||format==MTLPixelFormatRGBA16Uint)?8:(format==MTLPixelFormatBGRA8Unorm?4:0);
     if(!stage||!bpp)throw std::runtime_error("Unsupported native stage capture format");
     const std::size_t stride=[stage width]*bpp;
     std::vector<unsigned char> bytes(stride*[stage height]);
     [stage getBytes:bytes.data() bytesPerRow:stride fromRegion:MTLRegionMake2D(0,0,[stage width],[stage height]) mipmapLevel:0];
     std::ofstream stageFile(std::string(destination)+".stage"+std::to_string(stageIndex),std::ios::binary);
     stageFile.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
     if(!stageFile)throw std::runtime_error("Native stage capture failed");
     std::cout<<"native_stage="<<stageIndex++<<" size="<<[stage width]<<'x'<<[stage height]<<" format="<<format<<'\n';
    }
    }
    std::vector<std::uint16_t> pixels(std::size_t(nativeOutputWidth)*nativeOutputHeight*4);
    [output getBytes:pixels.data() bytesPerRow:nativeOutputWidth*8 fromRegion:MTLRegionMake2D(0,0,nativeOutputWidth,nativeOutputHeight) mipmapLevel:0];
    sequenceDigest(digests,"output",frameIndex,-1,pixels.data(),pixels.size()*2);
    if(!std::getenv("PSK_NATIVE_DIGEST_ONLY")&&sequenceCaptureFrame(frameIndex)){std::ofstream capture(destination,std::ios::binary);capture.write(reinterpret_cast<const char*>(pixels.data()),pixels.size()*2);
    if(!capture)throw std::runtime_error("Output capture failed");}
    const auto nonzero=std::count_if(pixels.begin(),pixels.end(),[](auto v){return v!=0;});
    std::cout<<"native_renderer_frame0=captured words16="<<pixels.size()<<" nonzero="<<nonzero<<" parity=not_checked\n"<<std::flush;
    [output release];for(id input:inputs)[input release];
    if(!nonzero)throw std::runtime_error("Native frame output is empty");
   }}
   if(std::getenv("PSK_STREAM_INPUT"))for(auto& file:streams)if(file.peek()!=EOF)throw std::runtime_error("Unexpected extra streamed frames");
   }}
   [wrapper release];
   [renderer release];
   if(!ok)throw std::runtime_error("Native DualStitcher setup contract failed");
  }}
  if(const char* shader=std::getenv("PSK_NATIVE_PASSES_SETUP")){@autoreleasepool{
   auto put=[&](unsigned offset,auto value){std::memcpy(context+offset,&value,sizeof(value));};
   if(std::getenv("PSK_NATIVE_DUAL_SETUP"))throw std::runtime_error("Run pass setup independently of dual setup");
   if(!std::filesystem::is_regular_file(shader))throw std::runtime_error("Missing explicit native shader library");
   std::ifstream shaderFile(shader,std::ios::binary);
   const std::vector<char> shaderBytes((std::istreambuf_iterator<char>(shaderFile)),{});
   unsigned char shaderDigest[32];CC_SHA256(shaderBytes.data(),CC_LONG(shaderBytes.size()),shaderDigest);
   std::ostringstream shaderSha;
   for(auto b:shaderDigest)shaderSha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
   if(shaderSha.str()!="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f")
    throw std::runtime_error("Unrecognized native shader library");
   id<MTLDevice> device=MTLCreateSystemDefaultDevice();
   if(!device)throw std::runtime_error("No Metal device");
   put(0xd0,device);put(0xd8,[device newCommandQueue]);
   put(0xe0,std::uint64_t(MTLPixelFormatRGBA16Float));
   put(0xe8,[[NSString alloc]initWithUTF8String:shader]);
   for(int stage=0;stage<3;++stage){
    std::cout<<"native_pass_initialization stage="<<stage<<" starting\n"<<std::flush;
    id pass=[NSClassFromString(@"PanoRectPass") alloc];
    if(stage==0)pass=[pass initEisCpuMaskWithPanoContext:context];
    if(stage==1)pass=[pass initEisCpuCylinderWithPanoContext:context];
    if(stage==2)pass=[pass initEisCylinderRotateWithPanoContext:context];
    const bool state=[pass pipelineState]!=nil,proxy=[pass pipelineStateProxy]!=nil;
    const auto vertexBytes=[[pass vertices] length];
    std::cout<<"native_pass stage="<<stage<<" state="<<state<<" proxy="<<proxy
             <<" vertex_bytes="<<vertexBytes<<" render=not_run\n"<<std::flush;
    [pass release];
    if(!state||!proxy||!vertexBytes)throw std::runtime_error("Native pass GPU pipeline or vertices missing");
   }
  }}
  for(unsigned i=0x738;i<sizeof(context);++i)if(context[i]!=0xa5)throw std::runtime_error("Context storage guard changed");
  std::cout<<"native_context_metadata_copy=exact renderer_setup="<<(rendererRoot?"passed":"not_run")
           <<" render="<<((rendererRoot&&std::getenv("PSK_NATIVE_RENDER_FRAME0"))?"captured":"not_run")<<'\n';
 }
 reinterpret_cast<void(*)(void*)>(slide+UINT64_C(0x100127ba0))(&innate);
 for(unsigned i=0xb10;i<sizeof(storage);++i)if(storage[i]!=0xa5)throw std::runtime_error("Collector storage guard changed");
 return valid?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
