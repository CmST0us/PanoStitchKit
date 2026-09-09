// Standalone, generated-input GPU port probe. No OSV, model or captured fixture.
// Compare every returned field against the independent CPU mask/light kernels.
#include "../src/internal/edge_light_portable.hpp"
#include "../src/internal/edge_mask_portable.hpp"
#include "../src/internal/gles_edge_statistics.hpp"
#include "../src/internal/metal_reciprocal.hpp"
#include "../src/internal/gpu_image_processing.hpp"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace panostitchkit;
namespace {
void require(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
template<class T>T take(Result<T> result){if(!result)throw std::runtime_error(result.status().message);return std::move(result).value();}
struct Context {
    EGLDisplay display=EGL_NO_DISPLAY;EGLContext context=EGL_NO_CONTEXT;
    ~Context(){if(display!=EGL_NO_DISPLAY){
        eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
        if(context!=EGL_NO_CONTEXT)eglDestroyContext(display,context);eglTerminate(display);
    }}
    void initialize(){
        auto platform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
        require(platform,"Missing EGL platform entry point");
        display=platform(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,nullptr);
        require(display!=EGL_NO_DISPLAY && eglInitialize(display,nullptr,nullptr),"EGL initialization failed");
        require(eglBindAPI(EGL_OPENGL_ES_API),"Cannot select GLES");
        const EGLint attributes[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_NONE};
        EGLConfig config;EGLint count=0;
        require(eglChooseConfig(display,attributes,&config,1,&count)&&count==1,"No GLES config");
        const EGLint version[]={EGL_CONTEXT_MAJOR_VERSION_KHR,3,EGL_CONTEXT_MINOR_VERSION_KHR,1,EGL_NONE};
        context=eglCreateContext(display,config,EGL_NO_CONTEXT,version);
        require(context!=EGL_NO_CONTEXT && eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,context),"Cannot create GLES context");
        const auto renderer=std::string(reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
        require(renderer.find("llvmpipe")==std::string::npos && renderer.find("softpipe")==std::string::npos,"Hardware renderer required");
        std::cout<<"renderer="<<renderer<<'\n';
    }
};
struct Collector {
    GLuint program=0,textures[2]{},buffers[2]{};unsigned width=0,height=0;
    std::size_t output_bytes=0;std::uint64_t checksum=0;
    std::array<double,2> last_ms{};
    ~Collector(){glDeleteBuffers(2,buffers);glDeleteTextures(2,textures);if(program)glDeleteProgram(program);}
    void initialize(){
        auto shader=glCreateShader(GL_COMPUTE_SHADER);glShaderSource(shader,1,&internal::glesEdgeStatisticsShader,nullptr);glCompileShader(shader);
        GLint ok=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        if(!ok){char log[8192]{};glGetShaderInfoLog(shader,sizeof(log),nullptr,log);glDeleteShader(shader);throw std::runtime_error(log);}
        program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glDeleteShader(shader);
        glGetProgramiv(program,GL_LINK_STATUS,&ok);
        if(!ok){char log[8192]{};glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
        glGenTextures(2,textures);glGenBuffers(2,buffers);
        glUseProgram(program);glUniform1i(glGetUniformLocation(program,"first_image"),0);glUniform1i(glGetUniformLocation(program,"second_image"),1);
    }
    void prepare(const Image& first,const Image& second,float threshold,bool flipped=false){
        width=first.width;height=first.height;
        require(width>=32 && width<=1920 && height && height<=384,"Probe geometry out of bounds");
        require(first.view().validate() && second.view().validate() && second.width==width && second.height==height &&
            first.format==second.format && (first.format==PixelFormat::rgba8 || first.format==PixelFormat::bgra8),"Invalid generated image pair");
        auto packed=internal::makeGlesEdgeStatisticsTables(height,threshold);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[0]);
        glBufferData(GL_SHADER_STORAGE_BUFFER,packed.size()*4,packed.data(),GL_STATIC_DRAW);
        output_bytes=width*103*4;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[1]);glBufferData(GL_SHADER_STORAGE_BUFFER,output_bytes,nullptr,GL_STREAM_READ);
        const Image* images[]={&first,&second};
        for(unsigned eye=0;eye<2;++eye){
            // Exercise padded source rows without requiring four-byte strides.
            std::vector<std::uint8_t> pixels(width*height*4);
            for(unsigned y=0;y<height;++y)std::memcpy(pixels.data()+y*width*4,images[eye]->pixels.data()+(flipped?height-1-y:y)*images[eye]->row_stride,width*4);
            glActiveTexture(GL_TEXTURE0+eye);glBindTexture(GL_TEXTURE_2D,textures[eye]);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,width,height,0,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        }
        glUseProgram(program);glUniform1ui(glGetUniformLocation(program,"width"),width);glUniform1i(glGetUniformLocation(program,"height"),height);
        glUniform1i(glGetUniformLocation(program,"red_channel"),first.format==PixelFormat::bgra8?2:0);
        glUniform1f(glGetUniformLocation(program,"alpha_threshold"),internal::halfRound(.99f));
        glUniform1i(glGetUniformLocation(program,"source_flipped"),flipped);
        glFinish();require(glGetError()==GL_NO_ERROR,"Collector setup GL error");
    }
    DjiEdgeCompensationFrameInput collect(){
        const auto start=std::chrono::steady_clock::now();
        glUseProgram(program);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[0]);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[1]);
        glUniform1i(glGetUniformLocation(program,"phase"),0);
        glDispatchCompute((width+63)/64,1,1);glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glUniform1i(glGetUniformLocation(program,"phase"),1);
        glDispatchCompute((width+63)/64,18,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[1]);
        const auto* data=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,output_bytes,GL_MAP_READ_BIT));
        require(data && glGetError()==GL_NO_ERROR,"Collector map/dispatch failed");
        struct Mapping {bool active=true;~Mapping(){if(active)glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);}} mapping;
        const auto mapped=std::chrono::steady_clock::now();
        std::vector<std::uint32_t> bins;
        auto out=internal::unpackGlesEdgeStatistics(data,width,bins);
        const auto intact=glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);mapping.active=false;
        require(intact && glGetError()==GL_NO_ERROR,"Collector unmap failed");
        const auto end=std::chrono::steady_clock::now();
        last_ms={std::chrono::duration<double,std::milli>(mapped-start).count(),std::chrono::duration<double,std::milli>(end-mapped).count()};
        checksum+=out.columns[0][width/2];return out;
    }
};
Image pattern(unsigned w,unsigned h,PixelFormat format,unsigned kind,unsigned eye){
    auto result=take(Image::allocate(w,h,format));result.row_stride=w*4+13+eye*16;result.pixels.resize(result.row_stride*h,0xCD);
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
        auto* p=result.pixels.data()+y*result.row_stride+x*4;
        p[0]=(x*17+y*11+eye*19)%256;p[1]=(x*7+y*19+eye*23)%256;p[2]=(x*13+y*3)%256;
        p[3]=kind==0?255:kind==1?(x*13+y*17+eye*31)%256:kind==2?((x%3==eye)?255:0):(eye?y>=h/4:y<h-h/4)?255:0;
        if(kind==3 && (x+y)%13==0)p[3]=252+x%4;
    }
    return result;
}
DjiEdgeCompensationFrameInput reference(const Image& a,const Image& b,float threshold){
    auto mask=take(internal::collectEdgeMaskPortable(a.view(),b.view(),threshold));
    DjiEdgeCompensationFrameInput result;result.columns=std::move(mask.columns);
    const Image* images[]={&a,&b};
    for(unsigned eye=0;eye<2;++eye){
        auto light=take(internal::collectEdgeLightPortable(images[eye]->view(),mask.mask.view(),result.columns[0],result.columns[1],eye));
        result.curves[eye*2]=std::move(light.curves[0]);result.curves[eye*2+1]=std::move(light.curves[1]);
        result.histogram[eye]=std::move(light.histogram);result.light_infos[eye]=std::move(light.infos);
    }
    return result;
}
template<class Array>void exact(const Array& a,const Array& b,const char* label){
    for(unsigned i=0;i<a.size();++i){require(a[i].size()==b[i].size(),std::string(label)+" size differs");
        for(unsigned j=0;j<a[i].size();++j)if(std::memcmp(&a[i][j],&b[i][j],sizeof(a[i][j])))
            throw std::runtime_error(std::string(label)+" plane="+std::to_string(i)+" element="+std::to_string(j)+
                " expected="+std::to_string(a[i][j])+" actual="+std::to_string(b[i][j]));
    }
}
void exact(const DjiEdgeCompensationFrameInput& a,const DjiEdgeCompensationFrameInput& b){
    exact(a.columns,b.columns,"columns");exact(a.curves,b.curves,"curves");exact(a.histogram,b.histogram,"histogram");exact(a.light_infos,b.light_infos,"light_infos");
}
double median(std::vector<double> values){std::sort(values.begin(),values.end());return (values[4]+values[5])*.5;}
}
int main()try{
    Context context;context.initialize();Collector collector;collector.initialize();internal::ScopedGpuImageProcessing fast;
    unsigned count=0;
    for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8})for(auto size:std::array<std::array<unsigned,2>,5>{{{32,1},{65,7},{1919,64},{1920,146},{128,384}}})
        for(unsigned kind=0;kind<4;++kind)for(float threshold:{0.f,.08f,1.f}){
            auto a=pattern(size[0],size[1],format,kind,0),b=pattern(size[0],size[1],format,kind,1);
            collector.prepare(a,b,threshold,count%2);
            try{exact(reference(a,b,threshold),collector.collect());}
            catch(const std::exception& e){throw std::runtime_error("case="+std::to_string(count)+" width="+std::to_string(size[0])+" height="+std::to_string(size[1])+" kind="+std::to_string(kind)+": "+e.what());}
            ++count;
        }
    // Sweep every overlap count, with either eye supplying the variable alpha
    // span. This exercises all exact integer LUT borders, including zero/one.
    for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8})for(unsigned h:{146u,384u})
        for(unsigned variableEye=0;variableEye<2;++variableEye)for(float threshold:{0.f,.08f,1.f}){
            const unsigned w=h*2+1;auto a=pattern(w,h,format,0,0),b=pattern(w,h,format,0,1);
            auto& input=variableEye?b:a;
            for(unsigned x=0;x<w;++x)for(unsigned y=0;y<h;++y){
                const unsigned valid=x%(h+1);
                input.pixels[y*input.row_stride+x*4+3]=(variableEye?y>=h-valid:y<valid)?255:0;
            }
            collector.prepare(a,b,threshold,count%2);exact(reference(a,b,threshold),collector.collect());++count;
        }
    std::cout<<"generated_cases_exact="<<count<<'\n';
    for(unsigned kind:{0u,3u}){
        auto a=pattern(1920,146,PixelFormat::bgra8,kind,0),b=pattern(1920,146,PixelFormat::bgra8,kind,1);
        collector.prepare(a,b,.08f,true);std::array<std::vector<double>,2> times,stages;
        for(unsigned round=0;round<12;++round)for(unsigned order=0;order<2;++order){
            const auto gpu=(round+order)%2;auto start=std::chrono::steady_clock::now();
            auto result=gpu?collector.collect():take(internal::collectEdgeFrameInputPortable(a.view(),b.view(),.08f));
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(round>=2){times[gpu].push_back(ms);if(gpu)for(unsigned i=0;i<2;++i)stages[i].push_back(collector.last_ms[i]);}
            exact(reference(a,b,.08f),result);
        }
        std::cout<<"width=1920 height=146 pattern="<<kind<<" cpu_fused_ms="<<median(times[0])<<" gpu_collect_readback_ms="<<median(times[1])
            <<" dispatch_map_ms="<<median(stages[0])<<" unpack_ms="<<median(stages[1])<<" readback_bytes="<<collector.output_bytes<<" excludes_texture_upload=1 excludes_table_setup=1\n";
    }
    std::cout<<"checksum="<<collector.checksum<<'\n';return 0;
}catch(const std::exception& error){std::cerr<<"GPU edge statistics probe failed: "<<error.what()<<'\n';return 1;}
