// Instrument the project GLES shader using locally generated geometry only.
#include "../src/internal/ordinary_gles_session.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <array>
#include <cstring>
#include <cmath>
#include <limits>
int main(int argc,char**argv)try{
 if(argc!=3||std::filesystem::exists(argv[2]))throw std::runtime_error("Usage: probe gpu_compute_gles.cpp NEW-directory");
 std::ifstream input(argv[1]);std::string file{std::istreambuf_iterator<char>(input),{}};
 const std::string marker="constexpr const char* kGlobalRotationCompute = R\"GLSL(";
 auto start=file.find(marker);if(start==std::string::npos)throw std::runtime_error("Shader not found");start+=marker.size();
 auto end=file.find(")GLSL\";",start);if(end==std::string::npos)throw std::runtime_error("Shader delimiter missing");
 std::string source=file.substr(start,end-start);
 const std::string guard="    if (any(isinf(source_uv))";
 auto cut=source.find(guard);if(cut==std::string::npos)throw std::runtime_error("Stage boundary missing");
 source.resize(cut);
 auto pos=source.find("void main()");source.insert(pos,"layout(std430,binding=0) writeonly buffer Trace {vec4 values[];};\n");
 const std::string black="imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));";
 pos=source.find(black);if(pos==std::string::npos)throw std::runtime_error("Invalid-vector guard missing");source.replace(pos,black.size(),";");
 source+=R"GLSL(
 uint i=(gid.y*output_size.x+gid.x)*5u;
 values[i]=vec4(u,raster_v,longitude,sin(longitude));
 values[i+1u]=vec4(theta,sin_theta,direction.z,length_squared);
 values[i+2u]=vec4(rotated,angle);
 values[i+3u]=vec4(shifted,wrapped,source_uv);
 values[i+4u]=vec4(direction,cos(longitude));
}
)GLSL";
 panostitchkit::internal::OrdinaryGlesSession session;
 auto status=session.initialize();if(!status)throw std::runtime_error(status.message);
 std::cout<<"renderer="<<glGetString(GL_RENDERER)<<'\n';
 GLuint shader=glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();glShaderSource(shader,1,&text,nullptr);glCompileShader(shader);
 GLint ok=0;char log[8192]{};glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
 if(!ok){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 GLuint program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glGetProgramiv(program,GL_LINK_STATUS,&ok);
 if(!ok){glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
 glUseProgram(program);
 glUniform3f(glGetUniformLocation(program,"row0"),1,0,0);glUniform3f(glGetUniformLocation(program,"row1"),0,1,0);glUniform3f(glGetUniformLocation(program,"row2"),0,0,1);
 std::filesystem::create_directory(argv[2]);
 GLuint buffer;glGenBuffers(1,&buffer);glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffer);
 for(auto size:std::array<std::array<unsigned,2>,5>{{{1,1},{16,8},{31,17},{64,32},{113,15}}}){
  unsigned w=size[0],h=size[1];std::vector<float> output(w*h*20,std::numeric_limits<float>::quiet_NaN());
  glBufferData(GL_SHADER_STORAGE_BUFFER,output.size()*4,output.data(),GL_DYNAMIC_READ);
  glUniform2ui(glGetUniformLocation(program,"output_size"),w,h);glDispatchCompute((w+7)/8,(h+7)/8,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);glFinish();
  auto mapped=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,output.size()*4,GL_MAP_READ_BIT);if(!mapped)throw std::runtime_error("Map failed");std::memcpy(output.data(),mapped,output.size()*4);if(!glUnmapBuffer(GL_SHADER_STORAGE_BUFFER)||glGetError()!=GL_NO_ERROR)throw std::runtime_error("GL error");
  for(float v:output)if(!std::isfinite(v))throw std::runtime_error("Incomplete/nonfinite trace");
  std::ofstream f(std::filesystem::path(argv[2])/(std::to_string(w)+"x"+std::to_string(h)+".f32le"),std::ios::binary);if(!f.write(reinterpret_cast<const char*>(output.data()),output.size()*4))throw std::runtime_error("Write failed");
  std::cout<<w<<'x'<<h<<" center="<<std::hexfloat;for(unsigned j=0;j<20;++j)std::cout<<output[((h/2)*w+w/2)*20+j]<<' ';std::cout<<std::defaultfloat<<'\n';
 }
 glDeleteBuffers(1,&buffer);glDeleteProgram(program);glDeleteShader(shader);return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
