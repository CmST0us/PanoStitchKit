#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../src/internal/ordinary_gles_session.hpp"
#include "../tests/pis_flow_ai_coreml_fixture.hpp"
#include "../tests/pis_flow_ai_coreml_golden.hpp"
#include <iostream>
#include <thread>
#include <stdexcept>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 if(argc!=2)throw std::runtime_error("Pass encrypted model directory");
 internal::OrdinaryGlesSession caller;auto status=caller.initialize();if(!status)throw std::runtime_error(status.message);
 auto context=caller.api.eglGetCurrentContext();
 DjiPisFlowAiCoreMlModel model;
 std::thread initialize([&]{status=model.initializeOpenGlEs(argv[1]);});initialize.join();
 if(!status || !model.ready())throw std::runtime_error("Worker initialization failed");
 auto verify=[&](unsigned trial){auto output=model.predict(ordinary_coreml_fixture::input(0,trial),ordinary_coreml_fixture::input(1,trial));
  if(!output)return output.status();
  for(unsigned eye=0;eye<2;++eye)if(ordinary_coreml_fixture::hash(output.value().half_bits[eye])!=ordinary_coreml_fixture::output_hashes[trial][eye])return Status::error(ErrorCode::invalid_format,"Native hash differs");
  return Status::success();};
 status=verify(0);if(!status)throw std::runtime_error(status.message);
 std::thread predict([&]{status=verify(1);});predict.join();if(!status)throw std::runtime_error(status.message);
 if(caller.api.eglGetCurrentContext()!=context)throw std::runtime_error("Prediction changed caller context");
 std::thread reset([&]{model.reset();});reset.join();if(model.ready())throw std::runtime_error("Cross-thread reset failed");
 if(caller.api.eglGetCurrentContext()!=context)throw std::runtime_error("Reset changed caller context");
 // Recreate after worker shutdown, then release through destructor on another thread.
 auto next=std::make_unique<DjiPisFlowAiCoreMlModel>();status=next->initializeOpenGlEs(argv[1]);if(!status)throw std::runtime_error(status.message);
 std::thread destroy([owned=std::move(next)]() mutable {owned.reset();});destroy.join();
 if(caller.api.eglGetCurrentContext()!=context)throw std::runtime_error("Destruction changed caller context");
 std::cout<<"serialized_cross_thread_init_predict_reset_destroy=passed native_hashes=4 caller_context_preserved=1\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
