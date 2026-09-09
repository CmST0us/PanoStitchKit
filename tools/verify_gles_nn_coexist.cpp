#include "panostitchkit/gpu_compute.hpp"
#include "../src/internal/egl_display_lease.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../tests/pis_flow_ai_coreml_fixture.hpp"
#include "../tests/pis_flow_ai_coreml_golden.hpp"
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 if(argc!=2)throw std::runtime_error("Pass encrypted model directory");
 auto require=[](Status s){if(!s)throw std::runtime_error(s.message);};
 auto convert=[](GpuComputeSession& gpu){
  std::vector<std::uint16_t> y(16,64<<6),uv(8,512<<6);
  ConstP010Bt709LimitedView input{4,4,{y.data(),8,32},{uv.data(),8,16}};
  auto reference=Rgba16FloatImage::allocate(4,4);if(!reference)throw std::runtime_error("Allocation failed");
  auto status=convertP010Bt709LimitedToRgba16Float(input,{reference.value().half_bits.data(),4,4,reference.value().row_stride,reference.value().half_bits.size()*2});if(!status)throw std::runtime_error(status.message);
  auto result=gpu.convertP010Bt709Limited(input);if(!result || result.value().half_bits!=reference.value().half_bits)throw std::runtime_error("Surviving render context failed");
 };
 auto predict=[](DjiPisFlowAiCoreMlModel& nn){auto result=nn.predict(ordinary_coreml_fixture::input(0,0),ordinary_coreml_fixture::input(1,0));if(!result)throw std::runtime_error(result.status().message);
  for(unsigned eye=0;eye<2;++eye)if(ordinary_coreml_fixture::hash(result.value().half_bits[eye])!=ordinary_coreml_fixture::output_hashes[0][eye])throw std::runtime_error("Surviving NN context hash differs");};
 for(unsigned order=0;order<2;++order){
  GpuComputeSession gpu;DjiPisFlowAiCoreMlModel nn;
  if(order==0){require(gpu.initialize(GpuComputeBackend::opengl_es));require(nn.initializeOpenGlEs(argv[1]));}
  else {require(nn.initializeOpenGlEs(argv[1]));require(gpu.initialize(GpuComputeBackend::opengl_es));}
  convert(gpu);predict(nn);
  // Destroy the rendering context while NN remains alive, then reuse NN.
  gpu.reset();predict(nn);
  require(gpu.initialize(GpuComputeBackend::opengl_es));convert(gpu);
  // Destroy NN while rendering resources remain alive, then reuse rendering.
  nn.reset();convert(gpu);gpu.reset();
  if(!internal::eglDisplayLeases().empty())throw std::runtime_error("Display leases leaked after reset");
  std::cout<<"creation_order="<<order<<" both_destruction_orders=passed"<<std::endl;
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
