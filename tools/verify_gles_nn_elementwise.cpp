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
#include <cstring>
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
 const char* elementwise=
#include "../src/internal/nn_elementwise_glsl.inc"
 ;
 std::string source=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n")+elementwise;
 GLuint shader=glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();glShaderSource(shader,1,&text,nullptr);glCompileShader(shader);
 GLint success=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&success);
 char log[8192]{};if(!success){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glGetProgramiv(program,GL_LINK_STATUS,&success);
 if(!success){glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}

 using namespace panostitchkit::internal;
 auto expand=[](std::uint16_t h){int e=(h>>10)&31;float v=e?std::ldexp(float(1024+(h&1023)),e-25):std::ldexp(float(h&1023),-24);return h&0x8000?-v:v;};
 auto pack=[](const std::vector<std::uint16_t>& v){std::vector<std::uint32_t> r((v.size()+1)/2);for(std::size_t i=0;i<v.size();++i)r[i/2]|=std::uint32_t(v[i])<<((i%2)*16);return r;};
 auto upload=[&](const std::vector<float>& v,bool fp){
  std::vector<std::uint32_t> words;
  if(fp){words.resize(v.size());for(std::size_t i=0;i<v.size();++i)std::memcpy(&words[i],&v[i],4);}
  else if(!v.empty()){auto half=ordinaryElementwiseHalf(v,{},OrdinaryElementwise::cast);if(!half)throw std::runtime_error("Half conversion failed");words=pack(half.value());}
  if(words.empty())words.push_back(0);return words;
 };
 std::size_t cases=0,total=0,mismatches=0;
 auto run=[&](const std::vector<float>& x,const std::vector<float>& y,unsigned op,bool xf,bool yf){
  const OrdinaryElementwise operations[]={OrdinaryElementwise::cast,OrdinaryElementwise::add,OrdinaryElementwise::subtract,OrdinaryElementwise::multiply,OrdinaryElementwise::relu,OrdinaryElementwise::concatenate};
  auto reference=ordinaryElementwiseHalf(x,y,operations[op]);if(!reference)throw std::runtime_error("CPU elementwise rejected fixture");
  auto expected=pack(reference.value());auto lhs=upload(x,xf),rhs=upload(y,yf);
  GLuint buffers[3];glGenBuffers(3,buffers);
  for(unsigned i=0;i<3;++i){glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[i]);
   const auto& data=i==0?lhs:i==1?rhs:expected;
   glBufferData(GL_SHADER_STORAGE_BUFFER,data.size()*4,i<2?data.data():nullptr,i<2?GL_STATIC_DRAW:GL_DYNAMIC_READ);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,buffers[i]);}
  glUseProgram(program);glUniform4ui(glGetUniformLocation(program,"counts"),x.size(),y.size(),reference.value().size(),op);
  glUniform2ui(glGetUniformLocation(program,"formats"),xf,yf);
  glDispatchCompute((expected.size()+63)/64,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);glFinish();
  auto output=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,expected.size()*4,GL_MAP_READ_BIT));
  if(!output || glGetError()!=GL_NO_ERROR)throw std::runtime_error("Readback failed");
  std::size_t diff=0;for(std::size_t i=0;i<expected.size();++i)if(output[i]!=expected[i]){if(diff<3)std::cerr<<"word="<<i<<" expected="<<expected[i]<<" actual="<<output[i]<<'\n';++diff;}
  glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);glDeleteBuffers(3,buffers);
  std::cout<<"op="<<op<<" formats="<<xf<<yf<<" lhs="<<x.size()<<" rhs="<<y.size()<<" differences="<<diff<<'\n';
  ++cases;total+=expected.size();mismatches+=diff;
 };
 std::vector<float> finite;
 for(unsigned h=0;h<65536;++h)if((h&0x7c00)!=0x7c00)finite.push_back(expand(h));
 for(bool fp:{false,true})for(unsigned op:{0u,4u})run(finite,{},op,fp,false);
 std::vector<float> boundaries;
 for(unsigned h=0;h<0x7bff;++h){float mid=(expand(h)+expand(h+1))*0.5f;
  for(float v:{std::nextafter(mid,0.f),mid,std::nextafter(mid,INFINITY)}){boundaries.push_back(v);boundaries.push_back(-v);}}
 run(boundaries,{},0,true,false);
 std::uint32_t state=0x64781ab3u;
 auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
 for(unsigned length:{1u,17u,4097u}){
  std::vector<float> x(length),y(length),tail(13);
  for(auto* v:{&x,&y,&tail})for(auto& f:*v)f=expand(std::uint16_t((random()&0x83ffu)|((random()%16)<<10)));
  for(bool xf:{false,true})for(bool yf:{false,true}){
   for(unsigned op:{1u,2u,3u}){run(x,y,op,xf,yf);run(x,{0.5f},op,xf,yf);}
   run(x,tail,5,xf,yf);
  }
 }
 glDeleteProgram(program);glDeleteShader(shader);
 eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);eglDestroySurface(display,surface);eglDestroyContext(display,context);eglTerminate(display);
 std::cout<<"cases="<<cases<<" compared_words="<<total<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
