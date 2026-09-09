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
#include <string>
struct Input {std::array<std::uint32_t,16> pairs;};
int main(int argc,char** argv)try{
 const bool floatProduct=argc==2 && std::string(argv[1])=="--float-product";
 if(argc!=1 && !floatProduct)throw std::runtime_error("Usage: verify_gles_nn_fixed16 [--float-product]");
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
 std::string source=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n")+
  (floatProduct?"#define NN_PRODUCT_BINARY32 1\n":"")+arithmetic+R"GLSL(
layout(local_size_x=64) in;
struct Input {uint pairs[16];};
layout(std430,binding=0) readonly buffer Inputs {Input inputs[];};
layout(std430,binding=1) writeonly buffer Outputs {uint outputs[];};
uniform uint count;
uniform uint productCount;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=count)return;
 uvec2 sum=uvec2(0u);
 if(i<productCount){for(uint k=0u;k<16u;++k){uint pair=inputs[i].pairs[k];sum=nnAdd64(sum,nnFixed16Product(pair&65535u,pair>>16u));}}
 else sum=uvec2(inputs[i].pairs[0],inputs[i].pairs[1]);
 outputs[i*3u]=sum.x;outputs[i*3u+1u]=sum.y;outputs[i*3u+2u]=nnFixed16Half(sum);
}
)GLSL";
 GLuint shader=glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();glShaderSource(shader,1,&text,nullptr);glCompileShader(shader);
 GLint success=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&success);
 char log[8192]{};if(!success){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glGetProgramiv(program,GL_LINK_STATUS,&success);
 if(!success){glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 std::uint32_t state=0x9173da41u;
 auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
 std::vector<Input> inputs;std::vector<std::uint32_t> expected;
 for(unsigned i=0;i<262144;++i){
  Input input{};std::int64_t sum=0;
  for(unsigned k=0;k<16;++k){
   auto finite=[&](){auto v=std::uint16_t(random());if((v&0x7c00)==0x7c00)v^=0x0400;return v;};
   std::uint16_t a=finite(),b=finite();
   // Exercise both exponent gate sides, subnormals and cancellation.
   if(i%4==0){a=std::uint16_t((a&0x83ff)|((k%15)<<10));b=std::uint16_t((b&0x83ff)|((13-k%14)<<10));}
   if(i%4==1 && k%2){a=std::uint16_t(input.pairs[k-1])^0x8000;b=std::uint16_t(input.pairs[k-1]>>16);}
   input.pairs[k]=std::uint32_t(a)|(std::uint32_t(b)<<16);
   sum+=panostitchkit::internal::ordinaryFirstFixed16Product(a,b);
  }
  const auto raw=std::uint64_t(sum);
  expected.push_back(std::uint32_t(raw));expected.push_back(std::uint32_t(raw>>32));
  expected.push_back(panostitchkit::internal::ordinaryFixed16ToHalf(sum));inputs.push_back(input);
 }
 const auto productCount=inputs.size();
 auto direct=[&](std::int64_t sum){Input input{};const auto raw=std::uint64_t(sum);
  input.pairs[0]=std::uint32_t(raw);input.pairs[1]=std::uint32_t(raw>>32);inputs.push_back(input);
  expected.push_back(input.pairs[0]);expected.push_back(input.pairs[1]);
  expected.push_back(panostitchkit::internal::ordinaryFixed16ToHalf(sum));};
 for(std::int64_t v=-4096;v<=4096;++v)direct(v);
 for(unsigned leading=11;leading<32;++leading)for(unsigned significand=1024;significand<2048;++significand){
  const auto midpoint=(std::int64_t(significand)<<(leading-10))+(INT64_C(1)<<(leading-11));
  for(int delta=-1;delta<=1;++delta){direct(midpoint+delta);direct(-midpoint-delta);}
 }
 GLuint buffers[2];glGenBuffers(2,buffers);
 glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[0]);glBufferData(GL_SHADER_STORAGE_BUFFER,inputs.size()*sizeof(Input),inputs.data(),GL_STATIC_DRAW);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[0]);
 glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[1]);glBufferData(GL_SHADER_STORAGE_BUFFER,expected.size()*4,nullptr,GL_DYNAMIC_READ);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[1]);
 glUseProgram(program);glUniform1ui(glGetUniformLocation(program,"productCount"),productCount);glUniform1ui(glGetUniformLocation(program,"count"),inputs.size());glDispatchCompute((inputs.size()+63)/64,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);glFinish();
 auto* output=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,expected.size()*4,GL_MAP_READ_BIT));
 if(!output || glGetError()!=GL_NO_ERROR)throw std::runtime_error("GLES readback failed");
 unsigned mismatches=0;for(unsigned i=0;i<expected.size();++i)if(output[i]!=expected[i]){if(mismatches<5)std::cerr<<"case="<<i<<" expected="<<expected[i]<<" actual="<<output[i]<<'\n';++mismatches;}
 glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);glDeleteBuffers(2,buffers);glDeleteProgram(program);glDeleteShader(shader);
 eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);eglDestroySurface(display,surface);eglDestroyContext(display,context);eglTerminate(display);
 std::cout<<"accumulations="<<productCount<<" direct_rounding="<<(inputs.size()-productCount)<<" compared_words="<<expected.size()<<" mismatches="<<mismatches
          <<" float_product="<<floatProduct<<'\n';return mismatches?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
