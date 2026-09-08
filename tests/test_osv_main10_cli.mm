#define main pano_osv_tool_main_for_test
#include "../tools/pano_stitch_dji_osv_main10.mm"
#undef main
#include <limits>
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main()try{
 panostitchkit::OsvDemuxInfo info;panostitchkit::DjiVideoMetadata metadata;metadata.imu_frames.resize(6);metadata.product_schema="oq101";metadata.product_name="Osmo 360";metadata.proto_file_name="dvtm_oq101.proto";
 for(unsigned eye=0;eye<2;++eye){auto& stream=info.camera_streams[eye];stream.camera=eye?OsvCamera::camera00_master:OsvCamera::camera01_slave;stream.width=3840;stream.height=3840;}
 for(auto fps:{panostitchkit::OsvRational{30000,1001},panostitchkit::OsvRational{50,1},panostitchkit::OsvRational{60,1}}){
  for(auto& stream:info.camera_streams){stream.time_base={1,fps.numerator==30000?30000:fps.numerator*1000};stream.r_frame_rate=stream.average_frame_rate=fps;}
  metadata.sensor_frame_rate=float(double(fps.numerator)/fps.denominator);check(validateInputContracts(info,metadata,6).ok(),"Supported constant rate rejected");
  check(!validateInputContracts(info,metadata,7),"Insufficient IMU frames accepted");
  auto invalid=info;invalid.camera_streams[1].r_frame_rate.denominator++;check(!validateInputContracts(invalid,metadata,6),"Mismatched streams accepted");
  invalid=info;for(auto& stream:invalid.camera_streams)stream.time_base={1,1};check(!validateInputContracts(invalid,metadata,6),"Fractional frame ticks accepted");
 }
 for(auto& stream:info.camera_streams){stream.time_base={1,50000};stream.r_frame_rate=stream.average_frame_rate={50,1};}
 metadata.sensor_frame_rate=49.99959945678711f;
 auto supported102=metadata;supported102.product_schema="oq102";supported102.product_name="Osmo 360 II";supported102.proto_file_name="dvtm_OQ102.proto";
 check(validateInputContracts(info,supported102,6).ok(),"OQ102 contracts rejected");
 auto oq102=metadata;oq102.product_schema.clear();oq102.product_name="Osmo 360 II";oq102.proto_file_name="dvtm_OQ102.proto";oq102.sensor_frame_rate.reset();
 auto unsupported=validateInputContracts(info,oq102,6);
 check(!unsupported&&unsupported.code==ErrorCode::unsupported&&unsupported.message.find("dvtm_OQ102.proto")!=std::string::npos&&unsupported.message.find("Osmo 360 II")!=std::string::npos,"Unknown product misreported as a frame-rate mismatch");
 auto missing=metadata;missing.sensor_frame_rate.reset();auto missing_status=validateInputContracts(info,missing,6);
 check(!missing_status&&missing_status.message.find("sensorFrameRate")!=std::string::npos,"Missing timing not diagnosed");
 metadata.sensor_frame_rate=50.0f;auto short_imu=validateInputContracts(info,metadata,7);
 check(!short_imu&&short_imu.message.find("requested=7")!=std::string::npos&&short_imu.message.find("imuFrames=6")!=std::string::npos,"IMU range diagnostic lacks counts");
 metadata.sensor_frame_rate=49.9985008239746f;check(validateInputContracts(info,metadata,6).ok(),"Measured 50 Hz sensor drift rejected");
 metadata.sensor_frame_rate=49.99f;check(!validateInputContracts(info,metadata,6),"Excessive sensor-rate mismatch accepted");
 metadata.sensor_frame_rate=std::numeric_limits<float>::quiet_NaN();check(!validateInputContracts(info,metadata,6),"Nonfinite sensor rate accepted");
 char a0[]="tool",a1[]="input.OSV",a2[]="output.mp4",a3[]="--resources",a4[]="snapshot";char* args[]={a0,a1,a2,a3,a4};CommandLineOptions options;
 check(parseCommandLine(5,args,&options)&&options.ai_backend==DjiOq101Main10AiBackend::source&&options.resource_root=="snapshot","Source CLI defaults/resources changed");
 char hp[]="--high-precision",backend[]="--backend",studio[]="studio";
 char* hpArgs[]={a0,a1,a2,hp};CommandLineOptions hpOptions;
 check(parseCommandLine(4,hpArgs,&hpOptions)&&hpOptions.high_precision,"HighPrecision CLI flag ignored");
 char* privateArgs[]={a0,a1,a2,hp,backend,studio};CommandLineOptions privateOptions;
 check(!parseCommandLine(6,privateArgs,&privateOptions),"HighPrecision CLI selected private backend");
 char all[]="--all-frames",every[]="--progress-every",one[]="1",frames[]="--frames",zero[]="0";
 char* allArgs[]={a0,a1,a2,all,every,one};CommandLineOptions allOptions;
 check(parseCommandLine(6,allArgs,&allOptions)&&allOptions.all_frames&&allOptions.progress_every==1,"Full video/progress flags ignored");
 char* conflictArgs[]={a0,a1,a2,all,frames,one};CommandLineOptions conflictOptions;
 check(!parseCommandLine(6,conflictArgs,&conflictOptions),"Conflicting frame ranges accepted");
 char* zeroArgs[]={a0,a1,a2,every,zero};CommandLineOptions zeroOptions;
 check(!parseCommandLine(5,zeroArgs,&zeroOptions),"Zero progress divisor accepted");
 std::cout<<"OSV CLI source selection, rate and timestamp contracts passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
