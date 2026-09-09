// Standalone board test: generate pure-math cases locally; compare shader bits
// with the independently validated integer reference (no model/image inputs).
#include "../src/internal/metal_float_sampler.hpp"
#include <EGL/egl.h>
#include <GLES3/gl31.h>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <string>
struct Input {std::array<float,4> values;std::array<unsigned,4> fractions;};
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
#include "../src/internal/metal_float_sampler_glsl.inc"
 ;
 std::string source=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n")+arithmetic+R"GLSL(
layout(local_size_x=64) in;
struct Input {vec4 values;uvec4 fractions;};
layout(std430,binding=0) readonly buffer Inputs {Input inputs[];};
layout(std430,binding=1) writeonly buffer Outputs {uint outputs[];};
uniform uint count;
void main(){uint i=gl_GlobalInvocationID.x;if(i<count)outputs[i]=floatBitsToUint(sampleMetalFloatInteger(inputs[i].values,inputs[i].fractions.xy));}
)GLSL";
 GLuint shader=glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();glShaderSource(shader,1,&text,nullptr);glCompileShader(shader);
 GLint success=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&success);
 char log[8192]{};if(!success){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glGetProgramiv(program,GL_LINK_STATUS,&success);
 if(!success){glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 std::uint32_t state=0x9173da41u;
 auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
 auto value=[&](){float mantissa=1.f+float(random()&0x7fffffu)*0x1p-23f;int exponent=int(random()%161)-90;return std::ldexp(random()&1?mantissa:-mantissa,exponent);};
 std::vector<Input> inputs;std::vector<std::uint32_t> expected;
 for(unsigned i=0;i<262144;++i){
  Input input;for(float& v:input.values)v=value();
  input.fractions={random()%257,random()%257,0,0};
  auto& v=input.values;
  if(i%4==1){v[2]=-v[1];v[3]=-v[0];input.fractions[0]=192;input.fractions[1]=64;}
  if(i%4==2){v[1]=std::nextafter(-v[0],0.f);v[3]=std::nextafter(-v[2],0.f);input.fractions[0]=128;}
  if(i%4==3){v[0]=std::ldexp(v[0],20);v[1]=-v[0];v[3]=-v[2];input.fractions[1]=128;}
  float result;
  if(!panostitchkit::internal::sampleMetalFloatInteger(v,input.fractions[0],input.fractions[1],result))throw std::runtime_error("Reference rejected synthetic case");
  std::uint32_t bits;std::memcpy(&bits,&result,4);expected.push_back(bits);inputs.push_back(input);
 }
 GLuint buffers[2];glGenBuffers(2,buffers);
 glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[0]);glBufferData(GL_SHADER_STORAGE_BUFFER,inputs.size()*sizeof(Input),inputs.data(),GL_STATIC_DRAW);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[0]);
 glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[1]);glBufferData(GL_SHADER_STORAGE_BUFFER,expected.size()*4,nullptr,GL_DYNAMIC_READ);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[1]);
 glUseProgram(program);glUniform1ui(glGetUniformLocation(program,"count"),inputs.size());glDispatchCompute((inputs.size()+63)/64,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);glFinish();
 auto* output=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,expected.size()*4,GL_MAP_READ_BIT));
 if(!output || glGetError()!=GL_NO_ERROR)throw std::runtime_error("GLES readback failed");
 unsigned mismatches=0;for(unsigned i=0;i<expected.size();++i)if(output[i]!=expected[i]){if(mismatches<5)std::cerr<<"case="<<i<<" expected="<<expected[i]<<" actual="<<output[i]<<'\n';++mismatches;}
 glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);glDeleteBuffers(2,buffers);glDeleteProgram(program);glDeleteShader(shader);
 eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);eglDestroySurface(display,surface);eglDestroyContext(display,context);eglTerminate(display);
 std::cout<<"samples="<<expected.size()<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
