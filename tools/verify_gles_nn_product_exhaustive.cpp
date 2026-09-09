// All finite binary16 magnitudes, paired exhaustively, generated on the device.
// Positive products are checked against the independent CPU integer reference;
// all three other sign combinations must obey exact two's-complement symmetry.
#include "../src/internal/nn_fixed16.hpp"
#include "../src/internal/ordinary_gles_session.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

int main()try{
    using namespace panostitchkit::internal;
    OrdinaryGlesSession session;
    auto status=session.initialize();if(!status)throw std::runtime_error(status.message);
    auto& gl=session.api;
    const char* arithmetic=
#include "../src/internal/nn_fixed16_glsl.inc"
    ;
    std::string source=std::string("#version 310 es\nprecision highp float;\nprecision highp int;\n#define NN_PRODUCT_BINARY32 1\n")+arithmetic+R"GLSL(
layout(local_size_x=64) in;
layout(std430,binding=0) writeonly buffer Output {uint words[];};
uniform uvec2 range;
void main(){
 uint i=gl_GlobalInvocationID.x;if(i>=range.y)return;
 uint index=range.x+i,a=index/31744u,b=index%31744u;
 uvec2 positive=nnFixed16Product(a,b);
 uvec2 negative=nnNeg64(positive);
 bool signs=all(equal(nnFixed16Product(a|0x8000u,b),negative)) &&
            all(equal(nnFixed16Product(a,b|0x8000u),negative)) &&
            all(equal(nnFixed16Product(a|0x8000u,b|0x8000u),positive));
 words[i*3u]=positive.x;words[i*3u+1u]=positive.y;words[i*3u+2u]=signs?0u:1u;
}
)GLSL";
    GLuint shader=gl.glCreateShader(GL_COMPUTE_SHADER);
    const char* text=source.c_str();gl.glShaderSource(shader,1,&text,nullptr);gl.glCompileShader(shader);
    GLint ok=0;char log[8192]{};gl.glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if(!ok){gl.glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
    GLuint program=gl.glCreateProgram();gl.glAttachShader(program,shader);gl.glLinkProgram(program);gl.glDeleteShader(shader);
    gl.glGetProgramiv(program,GL_LINK_STATUS,&ok);
    if(!ok){gl.glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
    constexpr std::uint32_t chunk=1u<<20,total=31744u*31744u;
    GLuint buffer=0;gl.glGenBuffers(1,&buffer);gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);
    gl.glBufferData(GL_SHADER_STORAGE_BUFFER,std::size_t(chunk)*12,nullptr,GL_DYNAMIC_READ);
    gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffer);gl.glUseProgram(program);
    const auto uniform=gl.glGetUniformLocation(program,"range");
    if(gl.glGetError()!=GL_NO_ERROR || uniform<0)throw std::runtime_error("Exhaustive probe setup failed");
    const auto start=std::chrono::steady_clock::now();
    std::cout<<"renderer="<<gl.glGetString(GL_RENDERER)<<" magnitude_pairs="<<total<<std::endl;
    for(std::uint32_t base=0;base<total;base+=chunk){
        const auto count=std::min(chunk,total-base);
        gl.glUniform2ui(uniform,base,count);gl.glDispatchCompute((count+63)/64,1,1);
        gl.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);gl.glFinish();
        const auto* output=static_cast<const std::uint32_t*>(gl.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,std::size_t(count)*12,GL_MAP_READ_BIT));
        if(!output || gl.glGetError()!=GL_NO_ERROR)throw std::runtime_error("Exhaustive probe readback failed");
        for(std::uint32_t i=0;i<count;++i){
            const auto index=base+i;
            const auto a=std::uint16_t(index/31744u),b=std::uint16_t(index%31744u);
            const auto expected=std::uint64_t(ordinaryFirstFixed16Product(a,b));
            if(output[i*3]!=std::uint32_t(expected) || output[i*3+1]!=std::uint32_t(expected>>32) || output[i*3+2]){
                std::cerr<<"a="<<a<<" b="<<b<<" expected="<<expected
                         <<" actual_low="<<output[i*3]<<" actual_high="<<output[i*3+1]
                         <<" sign_mismatch="<<output[i*3+2]<<std::endl;
                gl.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);return 1;
            }
        }
        if(!gl.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER))throw std::runtime_error("Exhaustive mapping corrupted");
        if((base/chunk)%64==63 || base+count==total)
            std::cout<<"checked="<<base+count<<" elapsed_seconds="
                     <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
    }
    gl.glDeleteBuffers(1,&buffer);gl.glDeleteProgram(program);
    std::cout<<"magnitude_pairs="<<total<<" signed_pairs="<<std::uint64_t(total)*4<<" mismatches=0\n";
    return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
