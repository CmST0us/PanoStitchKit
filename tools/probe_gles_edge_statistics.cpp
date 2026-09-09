// Standalone, generated-input GPU port probe. No OSV, model or captured fixture.
// Compare every returned field against the independent CPU mask/light kernels.
#include "../src/internal/edge_light_portable.hpp"
#include "../src/internal/edge_mask_portable.hpp"
#include "../src/internal/edge_mask_byte_tables.hpp"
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
const char* source=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D first_image;
uniform highp sampler2D second_image;
uniform int source_flipped;
uniform uint width;
uniform int height;
uniform int phase;
uniform int red_channel;
uniform float alpha_threshold;
struct Geometry { vec4 values; ivec4 ranges[5]; };
layout(std430,binding=0) readonly buffer Tables {
    float normalized[256];
    uvec2 difference_bounds[256];
    Geometry geometry[]; // exact reciprocal values and integer row ranges
};
layout(std430,binding=1) buffer Output { uint words[]; };
vec3 half3(vec3 value){
    return vec3(unpackHalf2x16(packHalf2x16(value.xy)),
                unpackHalf2x16(packHalf2x16(vec2(value.z,0.0))).x);
}
bool matchByte(uint a,uint b){return a>=difference_bounds[b].x && a<=difference_bounds[b].y;}
uvec4 readPixel(highp sampler2D input_image,ivec2 at){
    if(source_flipped!=0)at.y=height-1-at.y;
    return uvec4(round(texelFetch(input_image,at,0)*255.0));
}
vec4 readNormalized(highp sampler2D input_image,ivec2 at){
    if(source_flipped!=0)at.y=height-1-at.y;
    vec4 value=texelFetch(input_image,at,0);
    return vec4(unpackHalf2x16(packHalf2x16(value.xy)),unpackHalf2x16(packHalf2x16(value.zw)));
}
void main(){
    uint x=gl_GlobalInvocationID.x;if(x>=width)return;
    if(phase==0){
        int left=0,right=0,matches=0;
        for(int y=0;y<height;++y){
            uvec4 p=readPixel(first_image,ivec2(x,y)),q=readPixel(second_image,ivec2(x,y));
            bool a=p.a>=253u,b=q.a>=253u;
            left+=int(a);right+=int(b);
            matches+=int(a && b && matchByte(p.r,q.r) && matchByte(p.g,q.g) && matchByte(p.b,q.b));
        }
        words[x]=uint(left);words[width+x]=uint(right);words[2u*width+x]=uint(matches);return;
    }
    uint lane=gl_GlobalInvocationID.y,eye=lane/9u,region=lane%9u;
    int left=int(words[x]),right=int(words[width+x]);
    int overlap=max(left-height+right,0),start=height-right;
    vec4 params=geometry[overlap].values;
    int lo=start,hi=left;
    if(eye==0u && params.x>0.3)lo=clamp(start-int(ceil(float(height)*0.05)),0,height);
    else if(eye!=0u && params.x>0.3)hi=clamp(left+int(ceil(float(height)*0.05)),0,height);
    if(params.x>1e-4){lo=clamp(start+4,0,height);hi=clamp(left-4,0,height);}
    precise vec3 sum=vec3(0.0);int count=0;precise float luminance=0.0;
    uint bin_base=(7u+eye*16u)*width+x;
    if(region==8u)for(uint b=0u;b<16u;++b)words[bin_base+b*width]=0u;
    // The table evaluates the same clamped float product for every integer
    // y-start and uses lower_bound, so no approximate division changes borders.
    ivec4 ranges=geometry[overlap].ranges[region/2u];
    ivec2 range=region%2u==0u?ranges.xy:ranges.zw;
    lo=max(lo,start+range.x);hi=min(hi,start+range.y);
    // Regions/eyes are independent; each invocation keeps the original y order
    // for its own three half accumulators. No parallel half reduction occurs.
    for(int y=lo;y<hi;++y){
        precise float t=overlap>1?clamp((float(y)-float(start))*params.y,0.0,1.0):0.0;
        vec4 first=readNormalized(first_image,ivec2(x,y));
        vec4 pixel=eye==0u?first:readNormalized(second_image,ivec2(x,y));
        if(pixel.a<0.99)continue;
        bool valid=first.a>alpha_threshold;
        if((params.x<0.3 || (t>0.1 && t<0.9)) && !valid)continue;
        float r=pixel[red_channel],g=pixel.g,b=pixel[2-red_channel];
        precise float Y=fma(b,0.114,fma(g,0.587,r*0.299));
        if(region==8u){
            luminance+=unpackHalf2x16(packHalf2x16(vec2(Y,0.0))).x;
            int bin=clamp(int(fma(Y,15.0,0.5)),0,15);words[bin_base+uint(bin)*width]+=1u;
        }else{
            precise vec3 color=half3(vec3(Y,fma(r-Y,0.713,0.5),fma(b-Y,0.564,0.5)));
            precise vec3 added=sum+color;sum=half3(added);++count;
        }
    }
    if(region==8u){
        precise float curve=luminance*255.0*params.w;
        words[(3u+eye*2u)*width+x]=floatBitsToUint(curve);
        words[(4u+eye*2u)*width+(width-1u-x)]=floatBitsToUint(curve);
    }else{
        uint info_base=(39u+eye*32u+region)*width+x;
        words[info_base]=floatBitsToUint(sum.x);words[info_base+8u*width]=floatBitsToUint(sum.y);
        words[info_base+16u*width]=floatBitsToUint(sum.z);words[info_base+24u*width]=floatBitsToUint(float(count));
    }
}
)GLSL";
struct Collector {
    GLuint program=0,textures[2]{},buffers[2]{};unsigned width=0,height=0;
    std::size_t output_bytes=0;std::uint64_t checksum=0;
    std::array<double,2> last_ms{};
    ~Collector(){glDeleteBuffers(2,buffers);glDeleteTextures(2,textures);if(program)glDeleteProgram(program);}
    void initialize(){
        auto shader=glCreateShader(GL_COMPUTE_SHADER);glShaderSource(shader,1,&source,nullptr);glCompileShader(shader);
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
        internal::EdgeMaskByteTables table(threshold);
        std::vector<std::uint32_t> packed(768+(height+1)*24);
        std::memcpy(packed.data(),table.normalized,sizeof(table.normalized));
        for(unsigned i=0;i<256;++i){packed[256+i*2]=table.lower[i];packed[257+i*2]=table.upper[i];}
        for(unsigned overlap=0;overlap<=height;++overlap){
            float values[]={std::fma(-float(overlap),internal::metalFastReciprocal(float(height)),1.f),
                overlap>1?internal::metalFastReciprocal(float(overlap)-1.f):0.f,
                overlap?std::max(.1f,4.f*internal::metalFastReciprocal(float(overlap))):.1f,
                internal::metalFastReciprocal(std::fma(float(overlap),.4f,1e-5f))};
            const auto base=768+overlap*24;
            std::memcpy(packed.data()+base,values,sizeof(values));
            const float low[]={-1.f,-1.f,.05f,.2f,.4f,.65f,.7f,1.f-values[2],.3f};
            const float high[]={values[2],.3f,.35f,.6f,.8f,.95f,2.f,2.f,.7f};
            const auto lowerBound=[&](float threshold){
                int lo=-int(height),hi=int(height)+1;
                while(lo<hi){const int mid=lo+(hi-lo)/2;
                    const float t=overlap>1?std::clamp(float(mid)*values[1],0.f,1.f):0.f;
                    if(t>=threshold)hi=mid;else lo=mid+1;
                }
                return lo;
            };
            for(unsigned region=0;region<9;++region){
                packed[base+4+region*2]=std::uint32_t(lowerBound(low[region]));
                packed[base+5+region*2]=std::uint32_t(lowerBound(high[region]));
            }
        }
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
        glUniform1f(glGetUniformLocation(program,"alpha_threshold"),table.alpha);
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
        // Buffer mappings may be uncached on this device. Bulk-copy bins before
        // the CPU reduction, rather than issuing scalar mapped-memory loads.
        std::vector<std::uint32_t> bins(width*32);
        std::memcpy(bins.data(),data+7*width,bins.size()*4);
        DjiEdgeCompensationFrameInput out;
        for(unsigned i=0;i<3;++i){out.columns[i].resize(width);std::memcpy(out.columns[i].data(),data+i*width,width*4);}
        for(unsigned i=0;i<4;++i){out.curves[i].resize(width);std::memcpy(out.curves[i].data(),data+(3+i)*width,width*4);}
        for(unsigned eye=0;eye<2;++eye){
            out.histogram[eye].resize(1024);out.light_infos[eye].resize(32*1920);
            const auto blockWidth=std::max(width/64,1u);
            for(unsigned block=0;block<64;++block){
                const auto first=std::min(block*blockWidth,width),last=block==63?width:std::min((block+1)*blockWidth,width);
                for(unsigned bin=0;bin<16;++bin){
                    std::uint32_t sum=0;const auto* row=bins.data()+(eye*16+bin)*width;
                    for(unsigned x=first;x<last;++x)sum+=row[x];
                    out.histogram[eye][block*16+bin]=std::int32_t(sum);
                }
            }
            for(unsigned row=0;row<32;++row)std::memcpy(out.light_infos[eye].data()+row*1920,data+(39+eye*32+row)*width,width*4);
        }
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
