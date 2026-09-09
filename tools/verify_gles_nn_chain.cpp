// Standalone board test: generate pure-math cases locally; compare shader bits
// with the independently validated integer reference (no model/image inputs).
#include "../src/internal/nn_fixed16.hpp"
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

int main()try{
 EGLDisplay display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
 if(display==EGL_NO_DISPLAY || !eglInitialize(display,nullptr,nullptr))throw std::runtime_error("EGL initialize failed");
 eglBindAPI(EGL_OPENGL_ES_API);
 EGLint attributes[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_NONE};
 EGLConfig config;EGLint count=0;
 if(!eglChooseConfig(display,attributes,&config,1,&count) || !count)throw std::runtime_error("EGL config failed");
 EGLint contextAttributes[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE};
 EGLContext context=eglCreateContext(display,config,EGL_NO_CONTEXT,contextAttributes);
 EGLint surfaceAttributes[]={EGL_WIDTH,1,EGL_HEIGHT,1,EGL_NONE};
 EGLSurface surface=eglCreatePbufferSurface(display,config,surfaceAttributes);
 if(!eglMakeCurrent(display,surface,surface,context))throw std::runtime_error("EGL context failed");
 std::cout<<"renderer="<<glGetString(GL_RENDERER)<<'\n';
 const char* arithmetic=
#include "../src/internal/nn_fixed16_glsl.inc"
 ;
 const char* convolution=
#include "../src/internal/nn_conv_fixed16_glsl.inc"
 ;
 std::string source=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n")+arithmetic+convolution;
 GLuint shader=glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();glShaderSource(shader,1,&text,nullptr);glCompileShader(shader);
 GLint success=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&success);
 char log[8192]{};if(!success){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glGetProgramiv(program,GL_LINK_STATUS,&success);
 if(!success){glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 const char* elementwise=
#include "../src/internal/nn_elementwise_glsl.inc"
 ;
 std::string reluSource=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n")+elementwise;
 GLuint reluShader=glCreateShader(GL_COMPUTE_SHADER);const char* reluText=reluSource.c_str();glShaderSource(reluShader,1,&reluText,nullptr);glCompileShader(reluShader);
 glGetShaderiv(reluShader,GL_COMPILE_STATUS,&success);
 if(!success){glGetShaderInfoLog(reluShader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint reluProgram=glCreateProgram();glAttachShader(reluProgram,reluShader);glLinkProgram(reluProgram);glGetProgramiv(reluProgram,GL_LINK_STATUS,&success);
 if(!success){glGetProgramInfoLog(reluProgram,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 using namespace panostitchkit::internal;
 std::uint32_t state=0xa413974bu;
 auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
 auto values=[&](std::size_t count){std::vector<std::uint16_t> result(count);
  for(auto& v:result){auto r=random();v=std::uint16_t((r&0x83ffu)|((random()%16)<<10));}return result;};
 auto packed=[](const std::vector<std::uint16_t>& v){std::vector<std::uint32_t> result((v.size()+1)/2);
  for(std::size_t i=0;i<v.size();++i)result[i/2]|=std::uint32_t(v[i])<<((i%2)*16);return result;};
 std::vector<OrdinaryFixed16Geometry> cases;
 for(unsigned kernel:{1u,3u,5u})for(unsigned stride:{1u,2u})for(unsigned groups:{1u,3u})
  cases.push_back({17,9,3,groups==1?5u:3u,kernel,stride,kernel/2,groups});
 cases.push_back({1,1,1,1,3,1,1,1});
 cases.push_back({7,5,2,3,3,2,0,1});
 cases.push_back({960,96,6,32,3,2,1,1});
 cases.push_back({480,48,32,32,1,1,0,1});
 cases.push_back({480,48,32,32,3,1,1,1});
 cases.push_back({240,24,64,64,5,1,2,64});
 std::size_t total=0,mismatches=0;
 for(const auto& g:cases){
  const auto ow=(g.width+2*g.padding-g.kernel)/g.stride+1,oh=(g.height+2*g.padding-g.kernel)/g.stride+1;
  auto input=values(g.width*g.height*g.channels),weights=values(g.outputs*(g.channels/g.groups)*g.kernel*g.kernel),bias=values(g.outputs);
  const auto begin=std::chrono::steady_clock::now();
  auto reference=ordinaryConvFixed16(input,weights,bias,g);
  if(!reference.ok())throw std::runtime_error("CPU convolution rejected fixture");
  const auto cpuEnd=std::chrono::steady_clock::now();
  auto activated=reference.value();
  for(auto& value:activated)if(value&0x8000u)value=0;
  auto nextWeights=values(g.outputs*g.outputs),nextBias=values(g.outputs);
  auto finalReference=ordinaryConvFixed16(activated,nextWeights,nextBias,{ow,oh,g.outputs,g.outputs,1,1,0,1});
  if(!finalReference)throw std::runtime_error("CPU second convolution rejected fixture");
  const auto expected=packed(finalReference.value());
  GLuint buffers[8];glGenBuffers(8,buffers);
  std::array<std::vector<std::uint32_t>,3> uploads={packed(input),packed(weights),packed(bias)};
  for(unsigned i=0;i<4;++i){glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[i]);
   glBufferData(GL_SHADER_STORAGE_BUFFER,(i<3?uploads[i].size():expected.size())*4,i<3?uploads[i].data():nullptr,i<3?GL_STATIC_DRAW:GL_DYNAMIC_READ);
   glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,buffers[i]);}
  const auto packedNextWeights=packed(nextWeights),packedNextBias=packed(nextBias);
  for(unsigned i=4;i<8;++i){glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[i]);
   const void* data=i==6?packedNextWeights.data():i==7?packedNextBias.data():nullptr;
   const auto size=i==6?packedNextWeights.size():i==7?packedNextBias.size():expected.size();
   glBufferData(GL_SHADER_STORAGE_BUFFER,size*4,data,i>=6?GL_STATIC_DRAW:GL_DYNAMIC_READ);}
  glUseProgram(program);
  glUniform4i(glGetUniformLocation(program,"inputShape"),g.width,g.height,g.channels,g.outputs);
  glUniform4i(glGetUniformLocation(program,"kernelShape"),g.kernel,g.stride,g.padding,g.groups);
  glUniform3i(glGetUniformLocation(program,"outputShape"),ow,oh,ow*oh*g.outputs);
  glFinish();const auto gpuBegin=std::chrono::steady_clock::now();
  glDispatchCompute((expected.size()+63)/64,1,1);glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  glUseProgram(reluProgram);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[3]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[2]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,buffers[4]);
  glUniform4ui(glGetUniformLocation(reluProgram,"counts"),ow*oh*g.outputs,0,ow*oh*g.outputs,4);
  glUniform2ui(glGetUniformLocation(reluProgram,"formats"),0,0);
  glDispatchCompute((expected.size()+63)/64,1,1);glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  glUseProgram(program);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[4]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[6]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,buffers[7]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,buffers[5]);
  glUniform4i(glGetUniformLocation(program,"inputShape"),ow,oh,g.outputs,g.outputs);
  glUniform4i(glGetUniformLocation(program,"kernelShape"),1,1,0,1);
  glDispatchCompute((expected.size()+63)/64,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);glFinish();
  glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[5]);
  const auto gpuEnd=std::chrono::steady_clock::now();
  auto* output=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,expected.size()*4,GL_MAP_READ_BIT));
  if(!output || glGetError()!=GL_NO_ERROR)throw std::runtime_error("GLES convolution readback failed");
  std::size_t differences=0;
  for(std::size_t i=0;i<expected.size();++i)if(output[i]!=expected[i]){if(differences<3)std::cerr<<"word="<<i<<" actual="<<output[i]<<" expected="<<expected[i]<<'\n';++differences;}
  glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);glDeleteBuffers(8,buffers);
  std::cout<<"shape="<<g.width<<'x'<<g.height<<'x'<<g.channels<<" outputs="<<g.outputs<<" kernel="<<g.kernel<<" stride="<<g.stride<<" groups="<<g.groups
           <<" words="<<expected.size()<<" differences="<<differences
           <<" cpu_first_conv_ms="<<std::chrono::duration<double,std::milli>(cpuEnd-begin).count()
           <<" gpu_chain_dispatch_ms="<<std::chrono::duration<double,std::milli>(gpuEnd-gpuBegin).count()<<std::endl;
  total+=expected.size();mismatches+=differences;
 }
 glDeleteProgram(reluProgram);glDeleteShader(reluShader);
 glDeleteProgram(program);glDeleteShader(shader);
 eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);eglDestroySurface(display,surface);eglDestroyContext(display,context);eglTerminate(display);
 std::cout<<"resident_chains="<<cases.size()<<" compared_words="<<total<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
