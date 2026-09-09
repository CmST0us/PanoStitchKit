#pragma once
#include "ordinary_gles_session.hpp"
#include "ordinary_model.hpp"
#include "ordinary_buffer_plan.hpp"
#include <memory>
#include <thread>
#include <cmath>
namespace panostitchkit::internal {
// Internal scoped single-thread executor. Create/use/destroy on the same thread.
// No CPU fallback. Public SDK routing remains separate until reference parity.
class OrdinaryGlesGraph {
public:
    // Experimental arithmetic is available only to internal diagnostics. SDK
    // callers omit this argument and retain the validated integer path.
    static Result<std::unique_ptr<OrdinaryGlesGraph>> create(const std::string& directory,bool probeBinary32=false,bool nativeFloat=false){
        auto result=std::unique_ptr<OrdinaryGlesGraph>(new OrdinaryGlesGraph);
        try{result->initialize(directory,probeBinary32,nativeFloat);return result;}
        catch(const std::exception& error){return Status::error(ErrorCode::io_error,error.what());}
    }
    bool ready() const noexcept {return active && !failed;}
    ~OrdinaryGlesGraph(){
        if(active && session.makeCurrent()){
            for(auto b:ownedBuffers)if(b)session.api.glDeleteBuffers(1,&b);
            for(auto p:ownedPrograms)if(p)session.api.glDeleteProgram(p);
        }
    }
    OrdinaryGlesGraph(const OrdinaryGlesGraph&)=delete;
    OrdinaryGlesGraph& operator=(const OrdinaryGlesGraph&)=delete;
    Result<DjiPisFlowAiCoreMlOutput> predict(const std::vector<float>& first,const std::vector<float>& second){
        if(std::this_thread::get_id()!=owner)return Status::error(ErrorCode::invalid_argument,"Ordinary GLES graph requires its creating thread");
        if(failed)return Status::error(ErrorCode::io_error,"Ordinary GLES graph failed; recreate it");
        for(auto values:{&first,&second})if(values->size()!=3*96*960 || std::any_of(values->begin(),values->end(),[](float x){return !std::isfinite(x)||x<0||x>255;}))
            return Status::error(ErrorCode::invalid_argument,"Expected finite NCHW pixels in [0,255]");
        try{
            auto status=session.makeCurrent();if(!status)throw std::runtime_error(status.message);
  std::vector<GLuint> tensors=constants;
  for(std::size_t i=0;i<tensors.size();++i)if(plan.tensor_slots[i]>=0)tensors[i]=slots[plan.tensor_slots[i]];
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

            DjiPisFlowAiCoreMlOutput result;
            for(unsigned eye=0;eye<2;++eye){
                auto id=ordinaryOutputs[eye];auto count=sizes[id];result.half_bits[eye].resize(count);
                session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,tensors[id]);
                auto output=static_cast<const std::uint32_t*>(session.api.glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,((count+1)/2)*4,GL_MAP_READ_BIT));
                if(!output || session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("Graph output read failed");
                for(std::size_t i=0;i<count;++i)result.half_bits[eye][i]=std::uint16_t(output[i/2]>>((i%2)*16));
                if(!session.api.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER))throw std::runtime_error("Graph output mapping corrupted");
            }
            return result;
        }catch(const std::exception& error){failed=true;return Status::error(ErrorCode::io_error,error.what());}
    }
private:
    OrdinaryGlesGraph()=default;
    OrdinaryGlesSession session;
    const std::thread::id owner=std::this_thread::get_id();
    bool active=false,failed=false;
    OrdinaryBufferPlan plan;
    std::vector<GLuint> constants,slots,ownedBuffers,ownedPrograms;
    std::vector<std::size_t> sizes;
    std::vector<std::pair<std::size_t,GLuint>> axes;
    GLuint cp=0,ep=0,up=0,vp=0,temporary=0,failure=0;
    const std::uint32_t noFailure=0xffffffffu;
    GLuint compile(const std::string& body){
        std::string source="#version 310 es\n#extension GL_EXT_gpu_shader5 : enable\nprecision highp float;\nprecision highp int;\n"+body;
        GLuint shader=session.api.glCreateShader(GL_COMPUTE_SHADER);const char* text=source.c_str();session.api.glShaderSource(shader,1,&text,nullptr);session.api.glCompileShader(shader);
        GLint ok=0;char log[8192]{};session.api.glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        if(!ok){session.api.glGetShaderInfoLog(shader,sizeof(log),nullptr,log);session.api.glDeleteShader(shader);throw std::runtime_error(log);}
        GLuint p=session.api.glCreateProgram();ownedPrograms.push_back(p);session.api.glAttachShader(p,shader);session.api.glLinkProgram(p);session.api.glDeleteShader(shader);session.api.glGetProgramiv(p,GL_LINK_STATUS,&ok);
        if(!ok){session.api.glGetProgramInfoLog(p,sizeof(log),nullptr,log);throw std::runtime_error(log);}return p;
    }
    GLuint buffer(std::size_t bytes,const void* data){
        GLuint id=0;session.api.glGenBuffers(1,&id);ownedBuffers.push_back(id);session.api.glBindBuffer(GL_SHADER_STORAGE_BUFFER,id);session.api.glBufferData(GL_SHADER_STORAGE_BUFFER,bytes,data,data?GL_STATIC_DRAW:GL_DYNAMIC_READ);
        if(!id || session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("NN buffer allocation failed");return id;
    }
    void bind(unsigned slot,GLuint id){session.api.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,slot,id);}
    void dispatch(std::size_t count){session.api.glDispatchCompute(((count+1)/2+63)/64,1,1);session.api.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);if(session.api.glGetError()!=GL_NO_ERROR)throw std::runtime_error("NN dispatch failed");}
    void validate(GLuint tensor,std::size_t count,unsigned node){session.api.glUseProgram(vp);bind(0,tensor);bind(1,failure);session.api.glUniform2ui(session.api.glGetUniformLocation(vp,"validation"),count,node);dispatch(count);}
    GLuint axis(std::size_t size){
        for(auto a:axes)if(a.first==size)return a.second;
        std::vector<std::uint32_t> data;for(auto a:ordinaryInterpolationAxis(size)){data.push_back(a.low);data.push_back(std::uint32_t(a.near_weight)|(std::uint32_t(a.far_weight)<<16));}
        auto id=buffer(data.size()*4,data.data());axes.push_back({size,id});return id;
    }
    void initialize(const std::string& directory,bool probeBinary32,bool nativeFloat){
        OrdinaryModel model;auto loaded=model.initialize(directory);if(!loaded)throw std::runtime_error(loaded.message);
        auto status=session.initialize();if(!status)throw std::runtime_error(status.message);active=true;
 const char* arithmetic=
#include "nn_fixed16_glsl.inc"
 ;
 const char* conv=
#include "nn_conv_fixed16_glsl.inc"
 ;
 const char* element=
#include "nn_elementwise_glsl.inc"
 ;
 const char* upsample=
#include "nn_upsample_fixed16_glsl.inc"
 ;
 const char* validator=
#include "nn_validate_half_glsl.inc"
 ;

 const char* nativeConv=
#include "nn_conv_native_float_glsl.inc"
 ;
        cp=compile(nativeFloat?std::string(nativeConv):std::string(probeBinary32?"#define NN_PRODUCT_BINARY32 1\n":"")+arithmetic+conv);
        ep=compile(element);up=compile(std::string(arithmetic)+upsample);vp=compile(validator);
        constants.resize(ordinaryTensorCount);sizes.resize(ordinaryTensorCount);
        for(std::size_t i=0;i<constants.size();++i){const auto& values=model.constantTensors()[i];if(values.empty())continue;
            std::vector<std::uint32_t> data((values.size()+1)/2);
            for(std::size_t j=0;j<values.size();++j)data[j/2]|=std::uint32_t(values[j])<<((j%2)*16);
            constants[i]=buffer(data.size()*4,data.data());sizes[i]=values.size();
        }
        for(auto n:ordinaryNodes)if(n.op==Op::upsample_bilinear){axis(n.geometry.width);axis(n.geometry.height);}
        plan=ordinaryBufferPlan();for(auto bytes:plan.slot_bytes)slots.push_back(buffer(bytes,nullptr));
        temporary=buffer(plan.upsample_bytes,nullptr);failure=buffer(4,&noFailure);
    }
};
}
