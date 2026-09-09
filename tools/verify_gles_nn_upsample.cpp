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
#include "../src/internal/nn_upsample_fixed16_glsl.inc"
 ;
 std::string source=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n")+arithmetic+convolution;
 GLuint shader=glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();glShaderSource(shader,1,&text,nullptr);glCompileShader(shader);
 GLint success=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&success);
 char log[8192]{};if(!success){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glGetProgramiv(program,GL_LINK_STATUS,&success);
 if(!success){glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}

 using namespace panostitchkit::internal;
 std::uint32_t state=0x3718a7b9u;
 auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
 auto packed=[](const std::vector<std::uint16_t>& v){std::vector<std::uint32_t> result((v.size()+1)/2);for(std::size_t i=0;i<v.size();++i)result[i/2]|=std::uint32_t(v[i])<<((i%2)*16);return result;};
 auto axis=[](std::size_t size){std::vector<std::uint32_t> result;for(auto a:ordinaryInterpolationAxis(size)){result.push_back(a.low);result.push_back(std::uint32_t(a.near_weight)|(std::uint32_t(a.far_weight)<<16));}return result;};
 std::vector<std::array<unsigned,3>> cases={{1,1,1},{1,17,3},{17,1,3},{3,5,1},{17,9,3},{113,15,2},{15,113,2},{120,12,96},{240,24,2},{480,48,2}};
 std::size_t total=0,mismatches=0;
 for(auto g:cases){auto w=g[0],h=g[1],c=g[2];
  std::vector<std::uint16_t> input(w*h*c);for(auto& v:input)v=std::uint16_t((random()&0x83ffu)|((random()%20)<<10));
  auto reference=ordinaryUpsampleFixed16(input,w,h,c);if(!reference)throw std::runtime_error("CPU upsample rejected fixture");
  auto expected=packed(reference.value()),data=packed(input),xs=axis(w),ys=axis(h);
  GLuint buffers[5];glGenBuffers(5,buffers);
  for(unsigned i=0;i<5;++i){glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[i]);
   const auto size=i==0?data.size():i==1?xs.size():i==2?ys.size():i==3?std::size_t(w)*h*c:expected.size();
   const void* values=i==0?data.data():i==1?xs.data():i==2?ys.data():nullptr;
   glBufferData(GL_SHADER_STORAGE_BUFFER,size*4,values,i<3?GL_STATIC_DRAW:GL_DYNAMIC_READ);}
  glUseProgram(program);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[0]);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[1]);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,buffers[3]);
  glUniform4i(glGetUniformLocation(program,"shape"),w,h,c,0);
  glDispatchCompute((w*h*c+63)/64,1,1);glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[3]);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[2]);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,buffers[4]);
  glUniform4i(glGetUniformLocation(program,"shape"),w*2,h,c,1);
  glDispatchCompute((expected.size()+63)/64,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);glFinish();
  glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[4]);
  auto output=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,expected.size()*4,GL_MAP_READ_BIT));
  if(!output || glGetError()!=GL_NO_ERROR)throw std::runtime_error("Readback failed");
  std::size_t diff=0;for(std::size_t i=0;i<expected.size();++i)if(output[i]!=expected[i]){if(diff<3)std::cerr<<"word="<<i<<" expected="<<expected[i]<<" actual="<<output[i]<<'\n';++diff;}
  glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);glDeleteBuffers(5,buffers);
  std::cout<<"shape="<<w<<'x'<<h<<'x'<<c<<" words="<<expected.size()<<" differences="<<diff<<'\n';total+=expected.size();mismatches+=diff;
 }
 glDeleteProgram(program);glDeleteShader(shader);
 eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);eglDestroySurface(display,surface);eglDestroyContext(display,context);eglTerminate(display);
 std::cout<<"cases="<<cases.size()<<" compared_words="<<total<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
