#include "../src/internal/ordinary_gles_graph.hpp"
#include "../src/internal/ai_portable.hpp"
#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "../tests/pis_flow_ai_pack_fixture.hpp"
#include <iostream>
#include <chrono>
#include <limits>
#include <cstring>
#include "../src/internal/serial_worker.hpp"
#include "panostitchkit/pis_flow_ai_pipeline.hpp"
int main(int argc,char** argv)try{
 using namespace panostitchkit;using namespace panostitchkit::internal;
 bool binary32=false,onWorker=false;
 if(argc<2)throw std::runtime_error("Pass encrypted ordinary model directory [--binary32] [--worker]");
 for(int i=2;i<argc;++i){
  if(std::string(argv[i])=="--binary32")binary32=true;
  else if(std::string(argv[i])=="--worker")onWorker=true;
  else throw std::runtime_error("Unknown diagnostic option");
 }
 OrdinaryGlesSession caller;auto status=caller.initialize();if(!status)throw std::runtime_error(status.message);
 auto context=caller.api.eglGetCurrentContext();
 if(OrdinaryGlesGraph::create("/nonexistent-panostitchkit-model"))throw std::runtime_error("Accepted missing model");
 OrdinaryModel cpu;status=cpu.initialize(argv[1]);if(!status)throw std::runtime_error(status.message);
 std::unique_ptr<OrdinaryGlesGraph> gpu;
 std::unique_ptr<SerialWorker> worker;
 if(onWorker)worker=std::make_unique<SerialWorker>([&]{gpu.reset();});
 auto initialize=[&]{return OrdinaryGlesGraph::create(argv[1],binary32);};
 auto created=worker?worker->submit(initialize).get():initialize();
 if(!created)throw std::runtime_error(created.status().message);
 gpu=std::move(created.value());
 auto predict=[&](const std::vector<float>& a,const std::vector<float>& b){
  return worker?worker->submit([&]{return gpu->predict(a,b);}).get():gpu->predict(a,b);
 };
 std::size_t total=0;
 for(unsigned trial=0;trial<3;++trial){
  DjiAiPreparedImages preparedImages;
  DjiAiFlowPostprocessor cpuPost,gpuPost;
  std::vector<float> first(3*96*960),second(first.size());std::uint32_t state=0x91827341u+trial;
  auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
  for(std::size_t i=0;i<first.size();++i){first[i]=trial?float(random()%65281)/256.f:0;second[i]=trial?float(random()%65281)/256.f:255;}
  if(trial==2){
   auto a=ai_pack_fixture::input(0,PixelFormat::bgra8),b=ai_pack_fixture::input(1,PixelFormat::bgra8);
   auto prepared=prepareDjiAiImages(a.view(),b.view(),480,48);
   if(!prepared)throw std::runtime_error(prepared.status().message);
   auto packedA=packDjiAiInputPortable(prepared.value().model[0].view());
   auto packedB=packDjiAiInputPortable(prepared.value().model[1].view());
   if(!packedA || !packedB)throw std::runtime_error("Prepared model input packing failed");
   first=std::move(packedA.value());second=std::move(packedB.value());
   preparedImages=std::move(prepared.value());
  }
  if(predict({},second).status().code!=ErrorCode::invalid_argument)throw std::runtime_error("Invalid shape not rejected");
  auto invalid=first;invalid[0]=std::numeric_limits<float>::quiet_NaN();
  if(predict(invalid,second).status().code!=ErrorCode::invalid_argument)throw std::runtime_error("NaN not rejected");
  invalid[0]=256;
  if(predict(invalid,second).status().code!=ErrorCode::invalid_argument)throw std::runtime_error("Range not rejected");
  bool wrongThreadRejected=false;
  std::thread wrong([&](){wrongThreadRejected=gpu->predict(first,second).status().code==ErrorCode::invalid_argument;});wrong.join();
  if(!wrongThreadRejected)throw std::runtime_error("Wrong thread not rejected");
  auto reference=cpu.predict(first,second);if(!reference)throw std::runtime_error(reference.status().message);
  for(unsigned repeat=0;repeat<3;++repeat){
  const auto contextBeforePredict=caller.api.eglGetCurrentContext();
  auto begin=std::chrono::steady_clock::now();auto result=predict(first,second);auto end=std::chrono::steady_clock::now();
  if(worker && caller.api.eglGetCurrentContext()!=contextBeforePredict)
   throw std::runtime_error("Worker prediction changed caller context");
  if(!result)throw std::runtime_error(result.status().message);
  if(result.value().half_bits!=reference.value().half_bits){
   for(unsigned eye=0;eye<2;++eye)for(std::size_t i=0;i<reference.value().half_bits[eye].size();++i)
    if(result.value().half_bits[eye][i]!=reference.value().half_bits[eye][i]){
     std::cerr<<"trial="<<trial<<" repeat="<<repeat<<" eye="<<eye<<" index="<<i
              <<" expected="<<reference.value().half_bits[eye][i]<<" actual="<<result.value().half_bits[eye][i]<<std::endl;
     throw std::runtime_error("Model output differs");
    }
  }
  if(trial==2){
   auto a=ai_pack_fixture::input(0,PixelFormat::bgra8),b=ai_pack_fixture::input(1,PixelFormat::bgra8);
   auto again=prepareDjiAiImages(a.view(),b.view(),480,48);
   if(!again)throw std::runtime_error(again.status().message);
   for(unsigned eye=0;eye<2;++eye){
    if(again.value().model[eye].pixels!=preparedImages.model[eye].pixels ||
       again.value().motion[eye].pixels!=preparedImages.motion[eye].pixels ||
       again.value().seam[eye].pixels!=preparedImages.seam[eye].pixels)
     throw std::runtime_error("Repeated image preparation differs");
   }
   auto expectedFlow=decodeDjiPisFlowAiCoreMlOutput(reference.value());
   auto actualFlow=decodeDjiPisFlowAiCoreMlOutput(result.value());
   if(!expectedFlow || !actualFlow)throw std::runtime_error("Flow decode failed");
   auto expected=cpuPost.process(preparedImages,expectedFlow.value(),960,96);
   auto actual=gpuPost.process(again.value(),actualFlow.value(),960,96);
   if(!expected || !actual)throw std::runtime_error("Postprocessing failed");
   auto bits=[](const std::vector<float>& x,const std::vector<float>& y){
    return x.size()==y.size() && std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0;
   };
   if(!bits(expected.value().flow.values,actual.value().flow.values)){
    for(std::size_t i=0;i<expected.value().flow.values.size();++i){
     std::uint32_t x,y;std::memcpy(&x,&expected.value().flow.values[i],4);std::memcpy(&y,&actual.value().flow.values[i],4);
     if(x!=y){std::cerr<<"repeat="<<repeat<<" flow_index="<<i<<" expected_bits="<<x<<" actual_bits="<<y<<std::endl;break;}
    }
    throw std::runtime_error("Repeated postprocessing flow differs despite equal NN output");
   }
   if(!bits(expected.value().seam.cost,actual.value().seam.cost) ||
      expected.value().seam.seam_y!=actual.value().seam.seam_y ||
      expected.value().render_seam!=actual.value().render_seam)
    throw std::runtime_error("Repeated postprocessing seam differs");
   std::cout<<"repeat="<<repeat<<" prepared_images_equal=1 postprocess_bits_equal=1"<<std::endl;
  }
  for(auto& values:result.value().half_bits)total+=values.size();
  std::cout<<"trial="<<trial<<" repeat="<<repeat<<" binary32="<<binary32<<" worker="<<onWorker<<" output_bits_equal=1 input_guard_recovery=1 gpu_ms="<<std::chrono::duration<double,std::milli>(end-begin).count()<<std::endl;
  }
 }
 // Direct graph teardown restores its creation context. Worker graph teardown
 // must leave the caller's current context untouched; preprocessing/postprocessing
 // may have legitimately selected a different caller-thread GLES context meanwhile.
 const auto expectedContext=worker?caller.api.eglGetCurrentContext():context;
 if(worker)worker.reset();else gpu.reset();
 if(caller.api.eglGetCurrentContext()!=expectedContext)throw std::runtime_error("Model destruction did not restore caller context");
 std::cout<<"half_values="<<total<<" model_destruction_restore=1 passed"<<std::endl;
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
