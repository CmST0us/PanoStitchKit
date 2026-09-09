// Standalone board test: generate pure-math cases locally; compare shader bits
// with the independently validated integer reference (no model/image inputs).
#include "../src/internal/nn_fixed16.hpp"
#include "../src/internal/ordinary_model.hpp"
#include "../src/internal/ordinary_graph.hpp"
#include "../src/internal/ordinary_buffer_plan.hpp"
#include "../src/internal/ordinary_gles_session.hpp"
#include <cstring>
#include <EGL/egl.h>
#include <GLES3/gl31.h>
#include <vector>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <chrono>
#include <string>

int main(int argc,char** argv)try{
 if(argc!=2)throw std::runtime_error("Pass the existing encrypted ordinary model directory");
 panostitchkit::internal::OrdinaryGlesSession session;
 auto sessionStatus=session.initialize();if(!sessionStatus)throw std::runtime_error(sessionStatus.message);
 std::cout<<"renderer="<<session.api.glGetString(GL_RENDERER)<<'\n';
 using namespace panostitchkit::internal;
 const auto callerContext=session.api.eglGetCurrentContext();
 for(bool fail:{false,true}){
  try{OrdinaryGlesSession nested;auto status=nested.initialize();if(!status)throw std::runtime_error(status.message);
   if(nested.api.eglGetCurrentContext()==callerContext)throw std::runtime_error("Nested session did not create its own context");
   if(nested.initialize())throw std::runtime_error("Session accepted second initialization");
   if(fail)throw 19;
  }catch(int value){if(value!=19)throw;}
  if(session.api.eglGetCurrentContext()!=callerContext)throw std::runtime_error("Caller context not restored");
 }
 std::cout<<"session_restore_checks=2 passed"<<std::endl;
 const char* arithmetic=
#include "../src/internal/nn_fixed16_glsl.inc"
 ;
 const char* conv=
#include "../src/internal/nn_conv_fixed16_glsl.inc"
 ;
 const char* element=
#include "../src/internal/nn_elementwise_glsl.inc"
 ;
 const char* upsample=
#include "../src/internal/nn_upsample_fixed16_glsl.inc"
 ;
 const char* validator=
#include "../src/internal/nn_validate_half_glsl.inc"
 ;
 auto compile=[&](const std::string& body){
  std::string source="#version 310 es\nprecision highp float;\nprecision highp int;\n"+body;
  GLuint shader=session.api.glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();session.api.glShaderSource(shader,1,&text,nullptr);session.api.glCompileShader(shader);
  GLint ok=0;char log[8192]{};session.api.glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
  if(!ok){session.api.glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
  GLuint program=session.api.glCreateProgram();session.api.glAttachShader(program,shader);session.api.glLinkProgram(program);session.api.glDeleteShader(shader);session.api.glGetProgramiv(program,GL_LINK_STATUS,&ok);
  if(!ok){session.api.glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}return program;
 };
 const auto cp=compile(std::string(arithmetic)+conv),ep=compile(element),up=compile(std::string(arithmetic)+upsample),vp=compile(validator);
 OrdinaryModel model;auto initialized=model.initialize(argv[1]);if(!initialized)throw std::runtime_error(initialized.message);
 auto packed=[](const std::vector<std::uint16_t>& v){std::vector<std::uint32_t> result((v.size()+1)/2);for(std::size_t i=0;i<v.size();++i)result[i/2]|=std::uint32_t(v[i])<<((i%2)*16);return result;};
 auto buffer=[&](std::size_t bytes,const void* data){GLuint id;session.api.glGenBuffers(1,&id);session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,id);session.api.glBufferData(GL_SHADER_STORAGE_BUFFER,bytes,data,data?GL_STATIC_DRAW:GL_DYNAMIC_READ);if(session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("SSBO allocation failed");return id;};
 auto bind=[&](unsigned slot,GLuint id){session.api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,slot,id);};
 auto dispatch=[&](std::size_t halfCount){session.api.glDispatchCompute(((halfCount+1)/2+63)/64,1,1);session.api.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);if(session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("NN dispatch failed");};
 std::vector<GLuint> constants(ordinaryTensorCount);
 std::vector<std::size_t> sizes(ordinaryTensorCount);
 for(std::size_t i=0;i<constants.size();++i)if(!model.constantTensors()[i].empty()){
  auto data=packed(model.constantTensors()[i]);constants[i]=buffer(data.size()*4,data.data());sizes[i]=model.constantTensors()[i].size();
 }
 // Geometry-only axes are cached once; weights stay resident across predictions.
 std::vector<std::pair<std::size_t,GLuint>> axes;
 auto axis=[&](std::size_t size){for(auto a:axes)if(a.first==size)return a.second;
  std::vector<std::uint32_t> data;for(auto a:ordinaryInterpolationAxis(size)){data.push_back(a.low);data.push_back(std::uint32_t(a.near_weight)|(std::uint32_t(a.far_weight)<<16));}
  auto id=buffer(data.size()*4,data.data());axes.push_back({size,id});return id;
 };
 for(const auto& n:ordinaryNodes)if(n.op==Op::upsample_bilinear){axis(n.geometry.width);axis(n.geometry.height);}
 const auto plan=ordinaryBufferPlan();std::vector<GLuint> slots;
 std::size_t arenaBytes=plan.upsample_bytes;
 for(auto bytes:plan.slot_bytes){slots.push_back(buffer(bytes,nullptr));arenaBytes+=bytes;}
 const auto temporary=buffer(plan.upsample_bytes,nullptr);
 const std::uint32_t noFailure=0xffffffffu;
 const auto failure=buffer(4,&noFailure);
 auto validate=[&](GLuint tensor,std::size_t count,unsigned node){session.api.glUseProgram(vp);bind(0,tensor);bind(1,failure);
  session.api.glUniform2ui(session.api.glGetUniformLocation(vp,"validation"),count,node);dispatch(count);};
 // Fault injection checks the detector, odd padding and explicit reset.
 auto checkValidator=[&](const std::vector<std::uint32_t>& words,unsigned count,unsigned expected){
  auto values=buffer(words.size()*4,words.data());session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,failure);session.api.glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,4,&noFailure);
  validate(values,count,19);session.api.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);session.api.glFinish();session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,failure);
  auto result=static_cast<const std::uint32_t*>(session.api.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,4,GL_MAP_READ_BIT));
  if(!result || session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("Validation flag read failed");auto value=*result;session.api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);session.api.glDeleteBuffers(1,&values);
  if(value!=expected)throw std::runtime_error("Half validator fault-injection mismatch");
 };
 checkValidator({0x7c003c00u},1,noFailure); // Ignore unused high half.
 checkValidator({0x7c003c00u},2,19);
 checkValidator({0x00007e00u},1,19);
 checkValidator({0x0000fc00u},1,19);
 checkValidator({0x80000001u},2,noFailure);
 std::cout<<"half_validator_fault_checks=5 passed"<<std::endl;
 std::cout<<"resident_slots="<<slots.size()<<" intermediate_bytes="<<arenaBytes<<std::endl;
 std::size_t total=0,mismatches=0;
 for(unsigned trial=0;trial<2;++trial){
  std::vector<float> first(3*96*960),second(first.size());std::uint32_t state=0x91827341u+trial;
  auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
  for(std::size_t i=0;i<first.size();++i){first[i]=trial?float(random()%65281)/256.f:0.f;second[i]=trial?float(random()%65281)/256.f:255.f;}
  const auto cpuBegin=std::chrono::steady_clock::now();auto reference=model.predict(first,second);
  if(!reference)throw std::runtime_error(reference.status().message);
  const auto cpuEnd=std::chrono::steady_clock::now();
  std::vector<GLuint> tensors=constants;
  for(std::size_t i=0;i<tensors.size();++i)if(plan.tensor_slots[i]>=0)tensors[i]=slots[plan.tensor_slots[i]];
  const auto gpuBegin=std::chrono::steady_clock::now();
  session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,failure);session.api.glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,4,&noFailure);
  session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,tensors[0]);session.api.glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,first.size()*4,first.data());
  session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,tensors[1]);session.api.glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,second.size()*4,second.data());sizes[0]=first.size();sizes[1]=second.size();
  for(const auto& n:ordinaryNodes){
   sizes[n.id]=n.count;
   const auto& g=n.geometry;
   if(n.op==Op::conv){
    session.api.glUseProgram(cp);bind(0,tensors[n.a]);bind(1,tensors[n.b]);bind(2,tensors[n.c]);bind(3,tensors[n.id]);
    session.api.glUniform4i(session.api.glGetUniformLocation(cp,"inputShape"),g.width,g.height,g.channels,g.outputs);
    session.api.glUniform4i(session.api.glGetUniformLocation(cp,"kernelShape"),g.kernel,g.stride,g.padding,g.groups);
    session.api.glUniform3i(session.api.glGetUniformLocation(cp,"outputShape"),(g.width+2*g.padding-g.kernel)/g.stride+1,(g.height+2*g.padding-g.kernel)/g.stride+1,n.count);dispatch(n.count);
   }else if(n.op==Op::upsample_bilinear){
    session.api.glUseProgram(up);
    bind(0,tensors[n.a]);bind(1,axis(g.width));bind(2,temporary);session.api.glUniform4i(session.api.glGetUniformLocation(up,"shape"),g.width,g.height,g.channels,0);dispatch(n.count/2);validate(temporary,n.count/2,n.id);session.api.glUseProgram(up);
    bind(0,temporary);bind(1,axis(g.height));bind(2,tensors[n.id]);session.api.glUniform4i(session.api.glGetUniformLocation(up,"shape"),g.width*2,g.height,g.channels,1);dispatch(n.count);
   }else{
    unsigned op=0;switch(n.op){case Op::add:op=1;break;case Op::sub:op=2;break;case Op::mul:op=3;break;case Op::relu:op=4;break;case Op::concat:op=5;break;default:break;}
    session.api.glUseProgram(ep);bind(0,tensors[n.a]);bind(1,n.b>=0?tensors[n.b]:tensors[n.a]);bind(2,tensors[n.id]);
    session.api.glUniform4ui(session.api.glGetUniformLocation(ep,"counts"),sizes[n.a],n.b>=0?sizes[n.b]:0,n.count,op);
    session.api.glUniform2ui(session.api.glGetUniformLocation(ep,"formats"),n.a<2, n.b>=0 && n.b<2);dispatch(n.count);
   }
   validate(tensors[n.id],n.count,n.id);
  }
  session.api.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);session.api.glFinish();
  session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,failure);
  auto failed=static_cast<const std::uint32_t*>(session.api.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,4,GL_MAP_READ_BIT));
  if(!failed || session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("Graph validation readback failed");
  auto failedNode=*failed;session.api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
  if(failedNode!=noFailure)throw std::runtime_error("Nonfinite half at graph node "+std::to_string(failedNode));
  std::size_t differences=0;
  for(unsigned eye=0;eye<2;++eye){auto expected=packed(reference.value().half_bits[eye]);auto id=ordinaryOutputs[eye];session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,tensors[id]);
   auto output=static_cast<const std::uint32_t*>(session.api.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,expected.size()*4,GL_MAP_READ_BIT));if(!output || session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("Graph readback failed");
   for(std::size_t i=0;i<expected.size();++i)if(output[i]!=expected[i]){if(differences<3)std::cerr<<"eye="<<eye<<" word="<<i<<" expected="<<expected[i]<<" actual="<<output[i]<<'\n';++differences;}
   total+=expected.size();session.api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
  }
  const auto gpuEnd=std::chrono::steady_clock::now();
  mismatches+=differences;
  std::cout<<"trial="<<trial<<" nodes="<<std::size(ordinaryNodes)<<" differences="<<differences<<" cpu_ms="<<std::chrono::duration<double,std::milli>(cpuEnd-cpuBegin).count()<<" gpu_input_to_readback_ms="<<std::chrono::duration<double,std::milli>(gpuEnd-gpuBegin).count()<<std::endl;
 }
 for(auto id:slots)session.api.glDeleteBuffers(1,&id);session.api.glDeleteBuffers(1,&temporary);session.api.glDeleteBuffers(1,&failure);
 for(auto id:constants)if(id)session.api.glDeleteBuffers(1,&id);for(auto a:axes)session.api.glDeleteBuffers(1,&a.second);
 for(auto p:{cp,ep,up,vp})session.api.glDeleteProgram(p);

 std::cout<<"compared_words="<<total<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
