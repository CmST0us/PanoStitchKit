// Source-only frame-zero cylinder comparison with complete native host capture.
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/p010_bt709.hpp"
#include "panostitchkit/eis_rotation.hpp"
#include "panostitchkit/eis_stabilizer.hpp"
#include "panostitchkit/video_metadata.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit;
void check(bool b,const std::string& m){if(!b)throw std::runtime_error(m);}
void read(const std::string& p,void* data,std::size_t n){std::ifstream f(p,std::ios::binary);f.read(static_cast<char*>(data),n);check(std::size_t(f.gcount())==n&&f.peek()==EOF,"Capture size mismatch: "+p);}
int main(int argc,char**argv)try{
 check(argc==4,"Usage: OSV P010-directory native-capture-prefix");
 auto md=readDjiVideoMetadata(argv[1]);check(md.ok()&&md.value().calibration.has_value(),"Metadata missing");
 auto options=makeDjiOq101PanoRollingOptions(*md.value().calibration);check(options.ok(),"Rolling options failed");auto cameras=makeDjiEisDualCameraParameters(*md.value().calibration);check(cameras.ok(),"Camera parameters failed");
 auto rotations=buildDjiEisVideoPanoRollingRotations(md.value(),md.value().imu_frames[0],options.value(),nullptr,&md.value().imu_frames[1]);check(rotations.ok(),"Rotations failed");
 auto master=cameras.value().master,slave=cameras.value().slave;master.rotations=std::move(rotations.value().master);slave.rotations=std::move(rotations.value().slave);
 DjiEisCpuMeshOptions mo;mo.grid_width=240;mo.grid_height=120;mo.sensor_width=3840;mo.sensor_height=3840;mo.camera_lens_type=DjiEisCameraLensType::ftheta_8;mo.pano_lens_type=0;DjiEisPanoRollingCpuMeshState state;
 auto mesh=updateDjiEisPanoRollingCpuMesh(state,mo,master,slave,0,0);check(mesh.ok(),"Mesh failed");
 std::array<Rgba16FloatImage,2> inputs;
 for(unsigned eye=0;eye<2;++eye){const std::size_t w=3840,n=w*w;auto image=Rgba16FloatImage::allocate(w,w);check(image.ok(),"Allocation failed");inputs[eye]=std::move(image).value();std::vector<std::uint16_t> p010(n*3/2);std::ifstream f(std::string(argv[2])+"/eye"+std::to_string(eye)+".p010",std::ios::binary);f.read(reinterpret_cast<char*>(p010.data()),p010.size()*2);check(std::size_t(f.gcount())==p010.size()*2,"P010 truncated");ConstP010Bt709LimitedView view{w,w,{p010.data(),w*2,n*2},{p010.data()+n,w*2,n}};Rgba16FloatBufferView out{inputs[eye].half_bits.data(),w,w,w*8,n*8};check(convertP010Bt709LimitedToRgba16Float(view,out).ok(),"Conversion failed");}
 auto seam=Image::allocate(7680,768,PixelFormat::bgra8);check(seam.ok(),"Seam allocation failed");
 // The independently verified HP result is captured at this boundary.
 read(std::string(argv[3])+".hp-result.bgra",seam.value().pixels.data(),seam.value().pixels.size());
 DjiPisFlowAiSepCpstPayload cpst;cpst.factor_width=7680;cpst.valid=true;std::int32_t extents[2];read(std::string(argv[3])+".cpst-extents.i32",extents,sizeof(extents));cpst.ext_alpha_h=extents[0];cpst.edge_ext_alpha_h=extents[1];check(extents[1]==0,"Unexpected edge CPST");
 const char* names[]={"y00","cr00","cb00","y01","cr01","cb01","alpha00","alpha01","mean_gray00","mean_gray01"};std::vector<float>* values[]={&cpst.y00,&cpst.cr00,&cpst.cb00,&cpst.y01,&cpst.cr01,&cpst.cb01,&cpst.alpha00,&cpst.alpha01,&cpst.mean_gray00,&cpst.mean_gray01};for(unsigned i=0;i<10;++i){values[i]->resize(i==6||i==7?extents[0]:7680);read(std::string(argv[3])+".cpst-"+names[i]+".f32",values[i]->data(),values[i]->size()*4);}
 MetalGpuSession gpu;check(gpu.initialize().ok(),"GPU initialization failed");DjiEisCpuCylinderOptions co;co.stitch_width=.2F;co.effect_control={3840,0};auto result=gpu.renderDjiEisCpstCylinderRgba16Float(mesh.value(),inputs[0].view(),inputs[1].view(),seam.value().view(),3840,2160,cpst,co);check(result.ok(),result.status().message);
 auto& bits=result.value().half_bits;std::vector<std::uint16_t> expected(bits.size());read(std::string(argv[3])+".stage2",expected.data(),expected.size()*2);std::size_t differences[4]={};for(std::size_t i=0;i<bits.size();++i)differences[i%4]+=bits[i]!=expected[i];std::ofstream f(std::string(argv[3])+".source-cylinder.rgba16f",std::ios::binary);f.write(reinterpret_cast<const char*>(bits.data()),bits.size()*2);check(bool(f),"Write failed");std::cout<<"words="<<bits.size()<<" RGBA_mismatches="<<differences[0]<<','<<differences[1]<<','<<differences[2]<<','<<differences[3]<<'\n';if(differences[0]+differences[1]+differences[2]+differences[3])return 1;
 DjiOq101EisStabilizer stabilizer;auto initialized=stabilizer.initialize(md.value());check(initialized.ok(),initialized.message);auto matrices=stabilizer.matrices(md.value(),0);check(matrices.ok(),matrices.status().message);auto rotation=makeDjiOsmo360GlobalRotation(matrices.value());check(rotation.ok(),rotation.status().message);
 auto final=gpu.renderDjiOsmo360GlobalRotationRgba16Float(result.value().view(),rotation.value(),7680,3840);check(final.ok(),final.status().message);auto& finalBits=final.value().half_bits;expected.resize(finalBits.size());read(argv[3],expected.data(),expected.size()*2);for(auto& count:differences)count=0;for(std::size_t i=0;i<finalBits.size();++i)differences[i%4]+=finalBits[i]!=expected[i];std::cout<<"final_words="<<finalBits.size()<<" RGBA_mismatches="<<differences[0]<<','<<differences[1]<<','<<differences[2]<<','<<differences[3]<<'\n';
 return differences[0]+differences[1]+differences[2]+differences[3]?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
