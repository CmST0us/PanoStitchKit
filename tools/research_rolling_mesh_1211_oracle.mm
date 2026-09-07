// Version-pinned native EIS rolling mesh generation versus source, real metadata.
#include "research_eis_oracle_abi.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <cstring>
using namespace eis_oracle_abi;
struct SensorTemperature { bool valid=false; unsigned char pad[3]{}; float value=0; };
static_assert(sizeof(SensorTemperature)==8);
using GetMesh=float*(*)(void*,int,const FrameMetaOfIMU&,const FrameMetaOfIMU&,const FrameMetaOfIMU&,long,long,long,int,SensorTemperature,int);
using GetSlices=int(*)(void*,float*,int,long,int,int,int,int,int,const FrameMetaOfIMU&,const FrameMetaOfIMU&,const FrameMetaOfIMU&,long,long,long,Quaternion,Quaternion,int);
void check(bool b,const std::string& s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv)try{
 check(argc>=4&&argc<=6,"Usage: pinned PanoPreview bundle OSV capture-directory [frames [level]]");
 std::ifstream f(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);check(sha.str()=="c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f","Wrong pinned bundle");
 auto parsed=panostitchkit::readDjiVideoMetadata(argv[2]);check(parsed.ok(),parsed.status().message);const auto& m=parsed.value();check(m.calibration&&m.sensor_width&&m.sensor_height&&m.readout_time&&m.imu_sampling_rate&&m.sensor_frame_rate&&m.eis_itd_value&&m.lro_value,"Missing metadata");
 const int level=argc==6?std::stoi(argv[5]):0;
 const unsigned count=argc>=5?std::stoul(argv[4]):2;check(count>0&&count<m.imu_frames.size(),"Frame count invalid");
 for(auto framework:{"/System/Library/Frameworks/GLKit.framework/GLKit","/System/Library/Frameworks/Accelerate.framework/Accelerate","/System/Library/Frameworks/Foundation.framework/Foundation","/System/Library/Frameworks/AppKit.framework/AppKit"})dlopen(framework,RTLD_NOW|RTLD_GLOBAL);
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto init=loadFunction<EisInit>(lib,kEisInitSymbol);auto release=loadFunction<EisRelease>(lib,kEisReleaseSymbol);
 auto nativeSlave=loadFunction<GetMesh>(lib,"_ZN19DUALFISHEYEVIDEOEIS59EisGetCpuMeshForPanoAndRollingShutterCalibrationCameraSlaveEPviRKNS_14FrameMetaOfIMUES3_S3_lllNS_14DeRollingLevelENS_17SensorTemperatureEi");
 auto nativeMaster=loadFunction<GetMesh>(lib,"_ZN19DUALFISHEYEVIDEOEIS60EisGetCpuMeshForPanoAndRollingShutterCalibrationCameraMasterEPviRKNS_14FrameMetaOfIMUES3_S3_lllNS_14DeRollingLevelENS_17SensorTemperatureEi");
 auto nativeSlices=loadFunction<GetSlices>(lib,"_ZN19DUALFISHEYEVIDEOEIS7EisBase17getSliceRotationsEPfiliiiiiRKNS_14FrameMetaOfIMUES4_S4_lllNS_10QuaternionES5_i");
 auto c=*m.calibration;
 const bool temperatureTest=std::getenv("PSK_ORACLE_TEMPERATURE")!=nullptr;
 if(temperatureTest){c.master.calibration_temperature=25;c.slave.calibration_temperature=25;c.master.temperature_compensation_enabled=true;c.slave.temperature_compensation_enabled=true;c.master.temperature_compensation_k=0.0001;c.slave.temperature_compensation_k=0.0002;}
 if(std::getenv("PSK_ORACLE_TEMPERATURE_FLAGS_OFF")){c.master.temperature_compensation_enabled=false;c.slave.temperature_compensation_enabled=false;}
 panostitchkit::DjiEisCpuTemperatureState temperatureState;
 void* handle=nullptr;int code=init(&handle,"10.1.0",m.proto_file_name,0,0,*m.sensor_frame_rate,0,makeIntrinsic(c.slave),makeIntrinsic(c.master),makeExtrinsic(c.slave),makeExtrinsic(c.master),*m.readout_time,*m.imu_sampling_rate,*m.sensor_frame_rate,*m.eis_itd_value,*m.lro_value,*m.sensor_width,*m.sensor_height,240,120,3840,3840,0,"/Applications/DJI Studio.app/Contents/Resources",8,0,0);check(code==0&&handle,"Native EIS init failed");
 std::cerr<<"native.temperature_enabled="<<unsigned(*(static_cast<unsigned char*>(handle)+0xd99))<<" synthetic="<<temperatureTest<<'\n';
 for(unsigned offset:{0x638U,0x63cU,0x644U,0x6fcU,0x8b0U,0x8b4U,0x1c8U,0x1ccU,0x1d0U,0x1d4U,0x1d8U,0x1dcU,0x1e0U,0x874U,0x878U}){int value;std::memcpy(&value,static_cast<char*>(handle)+offset,4);std::cerr<<"init.offset="<<std::hex<<offset<<std::dec<<" value="<<value<<'\n';}
 for(unsigned offset:{0x7f0U,0x810U,0x830U,0x850U}){double q[4];std::memcpy(q,static_cast<char*>(handle)+offset,sizeof(q));std::cerr<<"post_quaternion offset="<<std::hex<<offset<<std::dec;for(double v:q)std::cerr<<" "<<std::setprecision(17)<<v;std::cerr<<'\n';}
 for(const auto* lens:{&c.slave,&c.master}){std::cerr<<"calibration angles="<<lens->pitch<<","<<lens->yaw<<","<<lens->roll<<" temperature="<<lens->calibration_temperature<<" imu="<<lens->camera_imu_extrinsic.x<<","<<lens->camera_imu_extrinsic.y<<","<<lens->camera_imu_extrinsic.z<<","<<lens->camera_imu_extrinsic.w<<'\n';}
 for(unsigned offset:{0U,0x48U,0x718U,0x760U,0x7a8U}){double mat[9];std::memcpy(mat,static_cast<char*>(handle)+offset,sizeof(mat));std::cerr<<"init.matrix="<<std::hex<<offset<<std::dec;for(double v:mat)std::cerr<<" "<<v;std::cerr<<'\n';}
 int components=0;std::memcpy(&components,static_cast<char*>(handle)+0x1d8,4);check(components==2,"Unexpected native UV component count");
 auto cameras=panostitchkit::makeDjiEisDualCameraParameters(c);check(cameras.ok(),"Source cameras failed");panostitchkit::DjiEisPanoRollingCpuMeshState state;panostitchkit::DjiEisCpuMeshOptions mo;mo.grid_width=240;mo.grid_height=120;mo.sensor_width=*m.sensor_width;mo.sensor_height=*m.sensor_height;mo.camera_lens_type=panostitchkit::DjiEisCameraLensType::ftheta_8;mo.pano_lens_type=0;
 auto source_options=panostitchkit::makeDjiOq101PanoRollingOptions(c);check(source_options.ok(),"Source post initialization failed");auto rolling_options=source_options.value();
 for(const auto* q:{&rolling_options.slave_post_rotation_0,&rolling_options.master_post_rotation_0,&rolling_options.slave_post_rotation_1,&rolling_options.master_post_rotation_1})std::cerr<<"source.post="<<q->x<<" "<<q->y<<" "<<q->z<<" "<<q->w<<'\n';
 if(std::getenv("PSK_ORACLE_NATIVE_POST_ROTATIONS")){
  auto copy=[&](unsigned offset,panostitchkit::Quaternion& q){double v[4];std::memcpy(v,static_cast<char*>(handle)+offset,sizeof(v));q={v[0],v[1],v[2],v[3]};};
  copy(0x7f0,rolling_options.slave_post_rotation_0);copy(0x830,rolling_options.slave_post_rotation_1);copy(0x810,rolling_options.master_post_rotation_0);copy(0x850,rolling_options.master_post_rotation_1);
  std::cerr<<"Diagnostic uses native post rotations; not independent source parameter proof\n";
 }
 std::filesystem::create_directories(argv[3]);std::size_t total=0,mismatches=0;
 for(unsigned frame=0;frame<count;++frame){const auto& current=m.imu_frames[frame];check(current.exposure_time.size()>=2,"Exposure missing");auto front=makeFrameMeta(m.imu_frames[frame?frame-1:0]),now=makeFrameMeta(current),back=makeFrameMeta(m.imu_frames[frame+1]);
  std::cerr<<"groups frame="<<frame<<" prev="<<bool(current.multi_previous)<<" next="<<bool(current.multi_next)<<'\n';
  if(!current.multi_previous)now.previous_attitudes.clear();
  if(!current.multi_next)now.next_attitudes.clear();
  auto rotations=panostitchkit::buildDjiEisVideoPanoRollingRotations(m,current,rolling_options,frame?&m.imu_frames[frame-1]:nullptr,&m.imu_frames[frame+1]);check(rotations.ok(),"Source rotations failed");auto master=cameras.value().master,slave=cameras.value().slave;master.rotations=std::move(rotations.value().master);slave.rotations=std::move(rotations.value().slave);
  const SensorTemperature masterInput{temperatureTest,{},float(40+frame%7)},slaveInput{temperatureTest,{},float(35+frame%11)};
  if(temperatureTest){
   long last;std::memcpy(&last,static_cast<char*>(handle)+0x750,sizeof(last));check(last==0,"Unlocked native direction last-frame changed");
   panostitchkit::DjiEisCpuTemperatureFrame tf;tf.frame_index=frame;tf.direction_lock_last_frame_index=0;tf.both_temperature_compensation_enabled=true;
   tf.master={true,masterInput.value};tf.slave={true,slaveInput.value};
   auto effective=panostitchkit::updateDjiEisCpuTemperatures(temperatureState,master.intrinsic,slave.intrinsic,tf);
   master.effective_sensor_temperature=effective.master;slave.effective_sensor_temperature=effective.slave;
  }
  auto mesh=panostitchkit::updateDjiEisPanoRollingCpuMesh(state,mo,master,slave,level,0);check(mesh.ok(),"Source rolling mesh failed");
  for(unsigned eye=0;eye<2;++eye){
   auto integer=[&](unsigned offset){int v;std::memcpy(&v,static_cast<char*>(handle)+offset,4);return v;};
   auto quat=[&](unsigned offset){Quaternion q;std::memcpy(&q,static_cast<char*>(handle)+offset,sizeof(q));return q;};
   std::vector<float> slices(2400*16);
   check(nativeSlices(handle,slices.data(),0,0,integer(0x638),integer(0x63c),0,integer(0x644),0,front,now,back,current.exposure_time[0],current.exposure_time[1],current.frame_timestamp,quat(eye?0x810:0x7f0),quat(eye?0x850:0x830),integer(0x6fc))==0,"Native slices failed");
   const auto& sr=eye?master.rotations:slave.rotations;check(sr.size()*16==slices.size(),"Slice count differs");
   auto sampled=panostitchkit::sampleVideoSliceAttitudes(m,current,panostitchkit::djiPanoRollingSliceTiming(),frame?&m.imu_frames[frame-1]:nullptr,&m.imu_frames[frame+1]);check(sampled.ok(),"Sample failed");
   Quaternion* ns=nullptr;std::memcpy(&ns,static_cast<char*>(handle)+0x1e8,sizeof(ns));std::ofstream attitudeout(std::filesystem::path(argv[3])/(std::to_string(frame)+"-"+(eye?"master":"slave")+".attitudes"),std::ios::binary);attitudeout.write(reinterpret_cast<const char*>(ns),2400*sizeof(Quaternion));check(bool(attitudeout),"Attitude capture failed");std::size_t qd=0;for(std::size_t i=0;i<sampled.value().size();++i){const auto& q=sampled.value()[i];const double sq[4]{q.x,q.y,q.z,q.w};if(std::memcmp(ns+i,sq,32)){if(qd<2)std::cerr<<"sample i="<<i<<" native="<<ns[i].x<<","<<ns[i].y<<","<<ns[i].z<<","<<ns[i].w<<" source="<<q.x<<","<<q.y<<","<<q.z<<","<<q.w<<'\n';++qd;}}std::cout<<"sample mismatches="<<qd<<'\n';
   std::size_t sd=0;for(std::size_t i=0;i<slices.size();++i)if(std::memcmp(&slices[i],&sr[i/16].values[i%16],4)){if(sd<4)std::cerr<<"slice frame="<<frame<<" eye="<<eye<<" i="<<i<<" native="<<std::setprecision(10)<<slices[i]<<" source="<<sr[i/16].values[i%16]<<'\n';++sd;}
   std::cout<<"slice frame="<<frame<<" eye="<<eye<<" mismatches="<<sd<<"/"<<slices.size()<<'\n';
   std::ofstream sliceout(std::filesystem::path(argv[3])/(std::to_string(frame)+"-"+(eye?"master":"slave")+".rotations"),std::ios::binary);sliceout.write(reinterpret_cast<const char*>(slices.data()),slices.size()*4);check(bool(sliceout),"Slice capture failed");
   float* ptr=(eye?nativeMaster:nativeSlave)(handle,frame,front,now,back,current.exposure_time[0],current.exposure_time[1],current.frame_timestamp,level,eye?masterInput:slaveInput,0);check(ptr,"Native returned null");const auto& actual=eye?mesh.value().master:mesh.value().slave;std::vector<float> native(ptr,ptr+actual.size()*2);const float* source=reinterpret_cast<const float*>(actual.data());std::size_t n=0,active_n=0;for(std::size_t i=0;i<native.size();++i)if(std::memcmp(&native[i],source+i,4)){if(n<4)std::cerr<<"frame="<<frame<<" eye="<<eye<<" i="<<i<<" native="<<std::setprecision(10)<<native[i]<<" source="<<source[i]<<'\n';++n;const auto row=i/2/240;if(row>=(eye?mesh.value().master_row_begin:mesh.value().slave_row_begin)&&row<(eye?mesh.value().master_row_end:mesh.value().slave_row_end))++active_n;}total+=native.size();mismatches+=n;std::ofstream out(std::filesystem::path(argv[3])/(std::to_string(frame)+"-"+(eye?"master":"slave")+".uv"),std::ios::binary);out.write(reinterpret_cast<const char*>(native.data()),native.size()*4);check(bool(out),"Capture failed");std::cout<<"frame="<<frame<<" eye="<<eye<<" float_words="<<native.size()<<" mismatches="<<n<<" active_mismatches="<<active_n<<'\n'<<std::flush;}
 }
 release(handle);std::cout<<"total_float_words="<<total<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
