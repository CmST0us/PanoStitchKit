// Standalone, generated-input GPU port probe. No OSV, model or captured fixture.
// Compare every returned field against the independent ordinary CPU kernels.
#include "../src/internal/compensation_histogram_portable.hpp"
#include "../src/internal/compensation_color_portable.hpp"
#include "../src/internal/gles_ordinary_statistics.hpp"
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
struct Collected {
    DjiCompensationHistogram histogram;
    std::array<DjiCompensationColorStatistics,2> colors;
    std::array<std::vector<std::int32_t>,2> reduced_histogram;
};
struct Collector {
    GLuint program=0,textures[2]{},buffers[3]{};unsigned width=0,height=0;
    PixelFormat format=PixelFormat::rgba8;std::size_t output_bytes=0;
    std::array<double,2> last_ms{};std::array<float,2> thresholds_{};
    std::array<double,4> phase_ms{};
    ~Collector(){glDeleteBuffers(3,buffers);glDeleteTextures(2,textures);if(program)glDeleteProgram(program);}
    void initialize(){
        auto shader=glCreateShader(GL_COMPUTE_SHADER);glShaderSource(shader,1,&internal::glesOrdinaryStatisticsShader,nullptr);glCompileShader(shader);
        GLint ok=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        if(!ok){char log[8192]{};glGetShaderInfoLog(shader,sizeof(log),nullptr,log);glDeleteShader(shader);throw std::runtime_error(log);}
        program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glDeleteShader(shader);
        glGetProgramiv(program,GL_LINK_STATUS,&ok);
        if(!ok){char log[8192]{};glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
        glGenTextures(2,textures);glGenBuffers(3,buffers);
        glUseProgram(program);glUniform1i(glGetUniformLocation(program,"first_image"),0);glUniform1i(glGetUniformLocation(program,"second_image"),1);
        const auto a=internal::ordinaryRatioBoundary(2.2f),b=internal::ordinaryRatioBoundary(internal::halfRound(1.3f)),c=internal::ordinaryRatioBoundary(internal::halfRound(.3f));
        glUniform3f(glGetUniformLocation(program,"ratio_midpoints"),a.midpoint,b.midpoint,c.midpoint);
        glUniform3i(glGetUniformLocation(program,"ratio_ties_up"),a.ties_up,b.ties_up,c.ties_up);
    }
    void prepare(const Image& a,const Image& b,float masked,float valid,bool flipped){
        width=a.width;height=a.height;format=a.format;
        require(width && width<=1920 && height && height<=384,"Probe geometry out of bounds");
        require(a.view().validate() && b.view().validate() && b.width==width && b.height==height && b.format==format &&
            (format==PixelFormat::rgba8 || format==PixelFormat::bgra8),"Invalid probe images");
        const auto table=internal::makeGlesOrdinaryStatisticsTable(height,{masked,valid});
        thresholds_={masked,valid};
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[0]);glBufferData(GL_SHADER_STORAGE_BUFFER,table.size()*4,table.data(),GL_STATIC_DRAW);
        output_bytes=width*(87+height)*4;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[1]);glBufferData(GL_SHADER_STORAGE_BUFFER,output_bytes,nullptr,GL_STREAM_READ);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[2]);glBufferData(GL_SHADER_STORAGE_BUFFER,(width*39+3072)*4,nullptr,GL_STREAM_READ);
        const Image* images[]={&a,&b};
        for(unsigned eye=0;eye<2;++eye){
            std::vector<std::uint8_t> pixels(width*height*4);
            for(unsigned y=0;y<height;++y)std::memcpy(pixels.data()+y*width*4,images[eye]->pixels.data()+(flipped?height-1-y:y)*images[eye]->row_stride,width*4);
            glActiveTexture(GL_TEXTURE0+eye);glBindTexture(GL_TEXTURE_2D,textures[eye]);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,width,height,0,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        }
        glUseProgram(program);glUniform1ui(glGetUniformLocation(program,"width"),width);glUniform1i(glGetUniformLocation(program,"height"),height);
        glUniform1i(glGetUniformLocation(program,"red_channel"),format==PixelFormat::bgra8?2:0);
        glUniform1i(glGetUniformLocation(program,"source_flipped"),flipped);
        glFinish();require(glGetError()==GL_NO_ERROR,"Collector setup GL error");
    }
    void validateNormalization(){
        auto a=take(Image::allocate(256,1,PixelFormat::rgba8)),b=a;
        for(unsigned x=0;x<256;++x)for(unsigned c=0;c<4;++c){
            a.pixels[x*4+c]=(x+c*31)%256;b.pixels[x*4+c]=(255-x+c*17)%256;}
        prepare(a,b,.18f,.22f,false);glUseProgram(program);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[1]);
        glUniform1i(glGetUniformLocation(program,"phase"),4);glDispatchCompute(4,1,1);glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[1]);
        const auto* data=static_cast<const float*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,256*8*4,GL_MAP_READ_BIT));
        require(data && glGetError()==GL_NO_ERROR,"Normalization validation map failed");
        std::vector<float> copy(256*8);std::memcpy(copy.data(),data,copy.size()*4);
        require(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) && glGetError()==GL_NO_ERROR,"Normalization validation unmap failed");
        for(unsigned eye=0;eye<2;++eye)for(unsigned c=0;c<4;++c)for(unsigned x=0;x<256;++x){
            const float expected=float((eye?b:a).pixels[x*4+c])/255.f;
            require(std::memcmp(&expected,&copy[(eye*4+c)*256+x],4)==0,"Driver UNORM8 float normalization differs from CPU byte/255");
        }
        std::cout<<"unorm8_float_values_exact=2048\n";
    }
    Collected collect(bool read_mask=true,bool profile=false){
        const auto start=std::chrono::steady_clock::now();glUseProgram(program);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,buffers[0]);glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,buffers[1]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,buffers[2]);
        const int phases=read_mask?3:4;
        for(int phase=0;phase<phases;++phase){
            if(profile)glFinish();const auto phase_start=profile?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
            glUniform1i(glGetUniformLocation(program,"phase"),phase);
            glDispatchCompute((std::max(width,64u)+63)/64,phase==2?8:phase==3?49:1,1);
            glMemoryBarrier(phase+1==phases?GL_BUFFER_UPDATE_BARRIER_BIT:GL_SHADER_STORAGE_BARRIER_BIT);
            if(profile){glFinish();phase_ms[phase]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-phase_start).count();}
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffers[read_mask?1:2]);
        const auto bytes=read_mask?output_bytes:(width*39+3072)*4;
        const auto* data=static_cast<const std::uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,bytes,GL_MAP_READ_BIT));
        require(data && glGetError()==GL_NO_ERROR,"Collector map/dispatch failed");
        struct Mapping {bool active=true;~Mapping(){if(active)glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);}} mapping;
        const auto mapped=std::chrono::steady_clock::now();
        Collected out;
        if(!read_mask){
            std::vector<std::uint32_t> words;
            auto prepared=internal::unpackGlesOrdinaryStatistics(data,width,height,thresholds_,words);
            out.histogram.valid_left=std::move(prepared.columns[0]);out.histogram.valid_right=std::move(prepared.columns[1]);
            out.histogram.matches=std::move(prepared.columns[2]);out.histogram.gray=std::move(prepared.gray);
            out.reduced_histogram=std::move(prepared.histogram);out.colors=std::move(prepared.colors);
        }else{
        // Transposition below must not issue scalar loads from uncached mappings.
        std::vector<std::uint32_t> words(width*87);std::memcpy(words.data(),data,words.size()*4);
        auto& hist=out.histogram;
        for(auto* v:{&hist.valid_left,&hist.valid_right,&hist.matches})v->resize(width);
        std::memcpy(hist.valid_left.data(),words.data(),width*4);std::memcpy(hist.valid_right.data(),words.data()+width,width*4);
        std::memcpy(hist.matches.data(),words.data()+width*2,width*4);
        hist.gray.resize(width*4);hist.histogram.resize(width*48);
        for(unsigned x=0;x<width;++x){
            for(unsigned c=0;c<4;++c)std::memcpy(&hist.gray[x*4+c],words.data()+(3+c)*width+x,4);
            for(unsigned b=0;b<48;++b)hist.histogram[x*48+b]=words[(7+b)*width+x];
        }
        for(unsigned mode=0;mode<2;++mode){auto& color=out.colors[mode];
            color.counts.resize(width*4);color.y.resize(width*4);color.cr.resize(width*4);color.cb.resize(width*4);
            for(unsigned plane=0;plane<4;++plane){const auto* p=words.data()+(55+mode*16+plane*4)*width;
                std::memcpy(color.counts.data()+plane*width,p,width*4);std::memcpy(color.y.data()+plane*width,p+width,width*4);
                std::memcpy(color.cr.data()+plane*width,p+width*2,width*4);std::memcpy(color.cb.data()+plane*width,p+width*3,width*4);
            }
        }
        {hist.comparison=take(Image::allocate(width,height,format));
            for(unsigned y=0;y<height;++y)std::memcpy(hist.comparison.pixels.data()+y*hist.comparison.row_stride,data+87*width+y*width,width*4);}
        }
        const auto intact=glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);mapping.active=false;
        require(intact && glGetError()==GL_NO_ERROR,"Collector unmap failed");
        last_ms={std::chrono::duration<double,std::milli>(mapped-start).count(),
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-mapped).count()};
        return out;
    }
};
DjiCompensationGrayStatistics grayMetadata(bool accept){
    DjiCompensationGrayStatistics gray;
    for(unsigned block=0;block<64;++block){const float values[]={accept?.9f:0.f,1.f,.5f,.5f};
        for(unsigned plane=0;plane<4;++plane)std::memcpy(&gray.metadata[128+plane*64+block],&values[plane],4);}
    return gray;
}
DjiCompensationBlocks colorBlocks(unsigned width){
    DjiCompensationBlocks blocks;blocks.column_blocks.resize(width);
    for(unsigned x=0;x<width;++x)blocks.column_blocks[x]=x%64;
    return blocks;
}
Collected reference(const Image& a,const Image& b,float masked,float valid){
    Collected result;result.histogram=take(internal::collectCompensationHistogramPortable(a.view(),b.view(),masked,valid));
    for(unsigned mode=0;mode<2;++mode)
        result.colors[mode]=take(internal::collectCompensationColorPortable(a.view(),b.view(),result.histogram,grayMetadata(mode),colorBlocks(a.width)));
    return result;
}
template<class V>void exact(const V& expected,const V& actual,const char* label){
    require(expected.size()==actual.size(),std::string(label)+" size differs");
    for(unsigned i=0;i<expected.size();++i)if(std::memcmp(&expected[i],&actual[i],sizeof(expected[i])))
        throw std::runtime_error(std::string(label)+" element="+std::to_string(i)+" expected="+std::to_string(expected[i])+" actual="+std::to_string(actual[i]));
}
void exact(const Collected& expected,const Collected& actual,bool mask=true){
    const auto& a=expected.histogram;const auto& b=actual.histogram;
    exact(a.valid_left,b.valid_left,"valid_left");exact(a.valid_right,b.valid_right,"valid_right");exact(a.matches,b.matches,"matches");
    exact(a.gray,b.gray,"gray");
    if(mask)exact(a.histogram,b.histogram,"histogram");
    else {auto summary=take(reduceDjiCompensationHistogram(a));
        for(unsigned eye=0;eye<2;++eye)exact(summary.histogram[eye],actual.reduced_histogram[eye],"reduced histogram");}
    if(mask)exact(a.comparison.pixels,b.comparison.pixels,"comparison");
    for(unsigned mode=0;mode<2;++mode){const auto& c=expected.colors[mode];const auto& d=actual.colors[mode];
        exact(c.counts,d.counts,"color counts");exact(c.y,d.y,"color Y");exact(c.cr,d.cr,"color Cr");exact(c.cb,d.cb,"color Cb");}
}
Image pattern(unsigned w,unsigned h,PixelFormat format,unsigned kind,unsigned eye){
    auto image=take(Image::allocate(w,h,format));image.row_stride=w*4+13+eye*16;image.pixels.resize(image.row_stride*h,0xCD);
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){auto* p=image.pixels.data()+y*image.row_stride+x*4;
        p[0]=(x*17+y*11+eye*19)%256;p[1]=(x*7+y*19+eye*23)%256;p[2]=(x*13+y*3)%256;
        p[3]=kind==0?255:kind==1?(x*13+y*17+eye*31)%256:kind==2?(eye?y>=h/4:y<h-h/4)?255:0:255;
        if(kind==2 && (x+y)%13==0)p[3]=252+x%4;
        if(kind==3){p[0]=p[1]=p[2]=(x+y+(x%3?eye:127*eye))%256;p[3]=(x+y)%11?255:252+x%4;}
    }
    return image;
}
void validateRatioBoundaries(){
    // For every positive finite binary16 denominator, check the half numerators
    // bracketing each exact midpoint plus both extrema. Both predicates are
    // monotone in the numerator, so only this decision boundary can disagree.
    unsigned checks=0;
    for(float threshold:{2.2f,internal::halfRound(1.3f),internal::halfRound(.3f)}){
        auto bound=internal::ordinaryRatioBoundary(threshold);
        for(unsigned denominator=1;denominator<0x7c00;++denominator){
            const float d=internal::halfBitsToFloat(denominator),cut=d*bound.midpoint;
            const int center=std::min(int(internal::floatToHalfBits(cut)),0x7bff);
            for(int candidate:{0,0x7bff,center-2,center-1,center,center+1,center+2}){
                if(candidate<0 || candidate>=0x7c00)continue;
                const float n=internal::halfBitsToFloat(candidate);
                const bool reference=internal::halfRound(n/d)>threshold;
                const bool actual=bound.ties_up?n>=cut:n>cut;
                require(reference==actual,"Exact half-ratio boundary disagrees with CPU division");++checks;
            }
        }
    }
    std::cout<<"half_ratio_boundary_checks_exact="<<checks<<'\n';
}
double median(std::vector<double> values){std::sort(values.begin(),values.end());return (values[4]+values[5])*.5;}
} // namespace
int main()try{
    validateRatioBoundaries();Context context;context.initialize();Collector collector;collector.initialize();collector.validateNormalization();internal::ScopedGpuImageProcessing fast;
    unsigned count=0;
    for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8})
        for(auto size:std::array<std::array<unsigned,2>,5>{{{1,1},{33,7},{1919,64},{1920,146},{65,384}}})
            for(unsigned kind=0;kind<4;++kind)for(auto thresholds:std::array<std::array<float,2>,4>{{{0,0},{.18f,.22f},{1,1},{1,0}}}){
                auto a=pattern(size[0],size[1],format,kind,0),b=pattern(size[0],size[1],format,kind,1);
                collector.prepare(a,b,thresholds[0],thresholds[1],count%2);
                try{const auto expected=reference(a,b,thresholds[0],thresholds[1]);
                    exact(expected,collector.collect());exact(expected,collector.collect(false),false);}
                catch(const std::exception& e){throw std::runtime_error("case="+std::to_string(count)+" size="+std::to_string(size[0])+"x"+std::to_string(size[1])+" kind="+std::to_string(kind)+": "+e.what());}
                ++count;
            }
    for(auto format:{PixelFormat::rgba8,PixelFormat::bgra8})for(unsigned h:{146u,384u})
        for(unsigned variableEye=0;variableEye<2;++variableEye){
            const unsigned w=h*2+1;auto a=pattern(w,h,format,0,0),b=pattern(w,h,format,0,1);auto& input=variableEye?b:a;
            for(unsigned x=0;x<w;++x)for(unsigned y=0;y<h;++y){const unsigned valid=x%(h+1);
                input.pixels[y*input.row_stride+x*4+3]=(variableEye?y>=h-valid:y<valid)?255:0;}
            collector.prepare(a,b,.18f,.22f,count%2);const auto expected=reference(a,b,.18f,.22f);
            exact(expected,collector.collect());exact(expected,collector.collect(false),false);++count;
        }
    std::cout<<"generated_cases_exact="<<count<<'\n';
    for(unsigned kind:{0u,2u}){
        auto a=pattern(1920,146,PixelFormat::bgra8,kind,0),b=pattern(1920,146,PixelFormat::bgra8,kind,1);
        collector.prepare(a,b,.18f,.22f,true);const auto expected=reference(a,b,.18f,.22f);
        std::array<std::vector<double>,2> times,stages;
        for(unsigned round=0;round<12;++round)for(unsigned order=0;order<2;++order){
            const bool gpu=(round+order)%2;const auto start=std::chrono::steady_clock::now();
            if(gpu){auto actual=collector.collect(false);const auto end=std::chrono::steady_clock::now();
                if(round>=2){times[1].push_back(std::chrono::duration<double,std::milli>(end-start).count());
                    for(unsigned i=0;i<2;++i)stages[i].push_back(collector.last_ms[i]);}
                exact(expected,actual,false);
            }else{
                auto histogram=take(internal::collectCompensationHistogramPortable(a.view(),b.view(),.18f,.22f));
                auto color=take(internal::collectCompensationColorPortable(a.view(),b.view(),histogram,grayMetadata(false),colorBlocks(a.width)));
                const auto end=std::chrono::steady_clock::now();
                if(round>=2)times[0].push_back(std::chrono::duration<double,std::milli>(end-start).count());
                exact(expected.histogram.gray,histogram.gray,"benchmark CPU histogram");exact(expected.colors[0].y,color.y,"benchmark CPU color");
            }
        }
        std::cout<<"width=1920 height=146 pattern="<<kind<<" cpu_histogram_one_color_ms="<<median(times[0])
            <<" gpu_histogram_two_colors_ms="<<median(times[1])<<" dispatch_map_ms="<<median(stages[0])<<" unpack_ms="<<median(stages[1])
            <<" readback_bytes="<<(1920*39+3072)*4<<" comparison_readback=0 excludes_texture_upload=1 excludes_table_setup=1\n";
        for(unsigned i=0;i<3;++i)exact(expected,collector.collect(false,true),false);
        std::cout<<"serialized_stage_ms alpha="<<collector.phase_ms[0]<<" histogram="<<collector.phase_ms[1]<<" colors="<<collector.phase_ms[2]<<" pack_reduce="<<collector.phase_ms[3]<<'\n';
    }
    return 0;
}catch(const std::exception& error){std::cerr<<"GPU ordinary statistics probe failed: "<<error.what()<<'\n';return 1;}
