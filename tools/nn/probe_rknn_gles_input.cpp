// Generated RGBA/BGRA -> GLES -> RKNN-owned DMA input -> ordinary FP16 model.
// Transport two half values as RGBA8 bytes, avoiding float DMA format support.
// This is an interop/parity probe, not a complete exporter throughput benchmark.
#include "internal/ordinary_rknn.hpp"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <drm_fourcc.h>
#include <iostream>
#include <stdexcept>

using namespace panostitchkit;
namespace {
constexpr unsigned width=960,height=96,components=width*height*3;
constexpr unsigned packed_width=width*3/2,output_components=480*48*2;
void require(bool value,const std::string& message){if(!value)throw std::runtime_error(message);}
void check(int code,const char* operation){require(code==RKNN_SUCC,std::string(operation)+": "+std::to_string(code));}
void checkGl(const char* operation){const auto code=glGetError();require(code==GL_NO_ERROR,std::string(operation)+": "+std::to_string(code));}
template<class T>T take(Result<T> value){require(bool(value),value.status().message);return std::move(value).value();}
bool extension(const char* list,const char* name){return (std::string(" ")+(list?list:"")+" ").find(std::string(" ")+name+" ")!=std::string::npos;}

struct Npu {
    std::vector<unsigned char> model;
    rknn_context context=0;bool initialized=false;
    std::array<rknn_tensor_mem*,2> memory{};
    std::array<rknn_tensor_attr,2> input{};
    std::array<unsigned,2> output_index{};
    ~Npu(){if(initialized){for(auto* m:memory)if(m)rknn_destroy_mem(context,m);rknn_destroy(context);}}
    void initialize(const char* path){
        const auto size=std::filesystem::file_size(path);
        require(size && size<=256U*1024*1024,"Model size out of bounds");model.resize(size);
        std::ifstream file(path,std::ios::binary);
        require(bool(file.read(reinterpret_cast<char*>(model.data()),model.size())) && file.peek()==EOF,"Cannot read complete model");
        check(rknn_init(&context,model.data(),model.size(),0,nullptr),"RKNN init");initialized=true;
        check(rknn_set_core_mask(context,RKNN_NPU_CORE_0_1_2),"RKNN cores");
        rknn_input_output_num counts{};check(rknn_query(context,RKNN_QUERY_IN_OUT_NUM,&counts,sizeof(counts)),"Tensor count");
        require(counts.n_input==2 && counts.n_output==2,"Expected two ordinary inputs/outputs");
        for(bool output:{false,true}){
            std::array<bool,2> found{};
            for(unsigned index=0;index<2;++index){
                rknn_tensor_attr a{};a.index=index;
                check(rknn_query(context,output?RKNN_QUERY_OUTPUT_ATTR:RKNN_QUERY_NATIVE_INPUT_ATTR,&a,sizeof(a)),"Tensor attributes");
                require(a.index==index && std::memchr(a.name,0,sizeof(a.name)),"Invalid tensor identity");
                const int slot=!std::strcmp(a.name,output?"out0":"in0")?0:!std::strcmp(a.name,output?"out1":"in1")?1:-1;
                require(slot>=0 && !found[slot],"Unexpected tensor name");found[slot]=true;
                const std::array<unsigned,4> shape=output?std::array<unsigned,4>{1,2,48,480}:std::array<unsigned,4>{1,height,width,3};
                const auto elements=output?output_components:components;
                const bool identity=a.qnt_type==RKNN_TENSOR_QNT_NONE || (a.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a.zp==0 && a.scale==1.f);
                require(a.type==RKNN_TENSOR_FLOAT16 && identity && a.n_dims==4 && std::equal(shape.begin(),shape.end(),a.dims) &&
                    a.n_elems==elements && a.size==elements*2 && a.fmt==(output?RKNN_TENSOR_NCHW:RKNN_TENSOR_NHWC),"Unsupported ordinary FP16 layout");
                if(output){output_index[slot]=index;continue;}
                require(a.size_with_stride==components*2 && (!a.w_stride || a.w_stride==width) && (!a.h_stride || a.h_stride==height),"Dense native input required");
                a.pass_through=1;input[slot]=a;auto*& m=memory[slot];m=rknn_create_mem(context,a.size_with_stride);
                require(m && m->virt_addr && m->fd>=0 && m->offset>=0 && m->size>=components*2,"RKNN DMA allocation failed");
                std::cout<<"native_input="<<slot<<" size="<<m->size<<" offset="<<m->offset<<" packed_width="<<packed_width<<" pitch="<<packed_width*4<<'\n';
            }
        }
    }
    DjiPisFlowAiCoreMlOutput infer(){
        for(unsigned eye=0;eye<2;++eye)check(rknn_set_io_mem(context,memory[eye],&input[eye]),"Bind GPU-written input");
        check(rknn_run(context,nullptr),"Run GPU-written input");
        DjiPisFlowAiCoreMlOutput result;std::array<rknn_output,2> outputs{};
        for(unsigned eye=0;eye<2;++eye){auto& values=result.half_bits[eye];values.resize(output_components);
            auto& out=outputs[output_index[eye]];out.index=output_index[eye];out.want_float=0;out.is_prealloc=1;out.buf=values.data();out.size=values.size()*2;}
        check(rknn_outputs_get(context,outputs.size(),outputs.data(),nullptr),"Read model outputs");
        struct Lease {rknn_context context;std::array<rknn_output,2>& outputs;~Lease(){rknn_outputs_release(context,outputs.size(),outputs.data());}} lease{context,outputs};
        for(unsigned eye=0;eye<2;++eye){const auto& out=outputs[output_index[eye]];
            require(out.buf==result.half_bits[eye].data() && out.size==output_components*2,"Output storage changed");}
        return result;
    }
};

struct Gles {
    EGLDisplay display=EGL_NO_DISPLAY;EGLContext context=EGL_NO_CONTEXT;
    bool current=false;
    PFNEGLCREATEIMAGEKHRPROC create_image=nullptr;PFNEGLDESTROYIMAGEKHRPROC destroy_image=nullptr;
    std::array<EGLImageKHR,2> images{EGL_NO_IMAGE_KHR,EGL_NO_IMAGE_KHR};
    GLuint program=0,source[2]{},destination[2]{};
    ~Gles(){
        if(current){glFinish();glDeleteTextures(2,source);glDeleteTextures(2,destination);if(program)glDeleteProgram(program);}
        if(destroy_image)for(auto image:images)if(image!=EGL_NO_IMAGE_KHR)destroy_image(display,image);
        if(display!=EGL_NO_DISPLAY){eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
            if(context!=EGL_NO_CONTEXT)eglDestroyContext(display,context);eglTerminate(display);}
    }
    void initialize(const Npu& npu){
        auto platform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
        require(platform,"EGL platform entry point missing");display=platform(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,nullptr);
        require(display!=EGL_NO_DISPLAY && eglInitialize(display,nullptr,nullptr),"EGL initialization failed");
        require(extension(eglQueryString(display,EGL_EXTENSIONS),"EGL_EXT_image_dma_buf_import"),"EGL DMA import unavailable");
        require(eglBindAPI(EGL_OPENGL_ES_API),"Cannot select GLES");
        const EGLint attributes[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_NONE};
        EGLConfig config;EGLint count=0;require(eglChooseConfig(display,attributes,&config,1,&count) && count==1,"No GLES configuration");
        const EGLint version[]={EGL_CONTEXT_MAJOR_VERSION_KHR,3,EGL_CONTEXT_MINOR_VERSION_KHR,1,EGL_NONE};
        context=eglCreateContext(display,config,EGL_NO_CONTEXT,version);
        require(context!=EGL_NO_CONTEXT && eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,context),"Cannot create GLES 3.1 context");
        current=true;
        const std::string renderer=reinterpret_cast<const char*>(glGetString(GL_RENDERER));
        require(renderer.find("llvmpipe")==std::string::npos && renderer.find("softpipe")==std::string::npos,"Hardware GLES required");
        std::cout<<"renderer="<<renderer<<'\n';
        create_image=reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
        destroy_image=reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
        auto bind_image=reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(eglGetProcAddress("glEGLImageTargetTexture2DOES"));
        require(create_image && destroy_image && bind_image,"EGL image entry points missing");
        glGenTextures(2,source);glGenTextures(2,destination);
        for(unsigned eye=0;eye<2;++eye){
            const auto* mem=npu.memory[eye];
            const EGLint attrs[]={EGL_WIDTH,packed_width,EGL_HEIGHT,height,EGL_LINUX_DRM_FOURCC_EXT,DRM_FORMAT_ABGR8888,
                EGL_DMA_BUF_PLANE0_FD_EXT,mem->fd,EGL_DMA_BUF_PLANE0_OFFSET_EXT,mem->offset,EGL_DMA_BUF_PLANE0_PITCH_EXT,packed_width*4,EGL_NONE};
            images[eye]=create_image(display,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,nullptr,attrs);
            require(images[eye]!=EGL_NO_IMAGE_KHR,"Cannot import RKNN DMA allocation, EGL error "+std::to_string(eglGetError()));
            glBindTexture(GL_TEXTURE_2D,destination[eye]);bind_image(GL_TEXTURE_2D,images[eye]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            glBindTexture(GL_TEXTURE_2D,source[eye]);glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,width,height);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        }
        checkGl("Import native input textures");
        const char* code=R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=4) in;
uniform highp sampler2D src;
uniform int red_channel;
layout(rgba8,binding=0) writeonly uniform highp image2D dst;
float component(int at,int row){
    vec4 color=texelFetch(src,ivec2(at/3,row),0);
    int channel=at%3;
    if(channel!=1)channel=channel==0?red_channel:2-red_channel;
    return color.a>0.5?color[channel]*255.0:0.0;
}
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(p.x>=1440 || p.y>=96)return;
    uint bits=packHalf2x16(vec2(component(p.x*2,p.y),component(p.x*2+1,p.y)));
    uvec4 bytes=uvec4(bits,bits>>8,bits>>16,bits>>24)&255u;
    imageStore(dst,p,vec4(bytes)/255.0);
}
)GLSL";
        GLuint shader=glCreateShader(GL_COMPUTE_SHADER);glShaderSource(shader,1,&code,nullptr);glCompileShader(shader);
        GLint ok=0;glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        if(!ok){char log[8192]{};glGetShaderInfoLog(shader,sizeof(log),nullptr,log);glDeleteShader(shader);throw std::runtime_error(log);}
        program=glCreateProgram();glAttachShader(program,shader);glLinkProgram(program);glDeleteShader(shader);glGetProgramiv(program,GL_LINK_STATUS,&ok);
        if(!ok){char log[8192]{};glGetProgramInfoLog(program,sizeof(log),nullptr,log);throw std::runtime_error(log);}
        glUseProgram(program);glUniform1i(glGetUniformLocation(program,"src"),0);checkGl("Input pack program");
    }
    void write(const std::array<Image,2>& input){
        glUseProgram(program);glActiveTexture(GL_TEXTURE0);glPixelStorei(GL_UNPACK_ALIGNMENT,4);
        for(unsigned eye=0;eye<2;++eye){const auto& image=input[eye];
            glBindTexture(GL_TEXTURE_2D,source[eye]);glPixelStorei(GL_UNPACK_ROW_LENGTH,image.row_stride/4);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,width,height,GL_RGBA,GL_UNSIGNED_BYTE,image.pixels.data());
            glUniform1i(glGetUniformLocation(program,"red_channel"),image.format==PixelFormat::bgra8?2:0);
            glBindImageTexture(0,destination[eye],0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
            glDispatchCompute((packed_width+15)/16,(height+3)/4,1);
        }
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);glMemoryBarrier(GL_ALL_BARRIER_BITS);glFinish();checkGl("Write RKNN DMA input");
    }
};

std::array<Image,2> samples(unsigned trial){
    std::array<Image,2> images;
    for(unsigned eye=0;eye<2;++eye){auto& image=images[eye];image.width=width;image.height=height;image.row_stride=width*4+16;
        image.format=trial%2?PixelFormat::bgra8:PixelFormat::rgba8;image.pixels.assign(image.row_stride*height,0x9d);
        std::uint32_t random=0x9e3779b9U+trial*31+eye;
        for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x){auto* p=image.pixels.data()+y*image.row_stride+x*4;
            for(unsigned c=0;c<3;++c){random=random*1664525U+1013904223U;
                p[logicalChannelIndex(image.format,c)]=trial==0?0:trial==1?255:trial==2?(x+y+c*37+eye*91)%256:(random>>16)%256;}
            const std::uint8_t alpha[]={0,127,128,255};p[3]=trial<4?255:trial==6?127:alpha[(x+y+eye)%4];
        }
    }
    return images;
}
void verifyMemory(Npu& npu,const std::array<Image,2>& images){
    for(unsigned eye=0;eye<2;++eye){
        check(rknn_mem_sync(npu.context,npu.memory[eye],RKNN_MEMORY_SYNC_FROM_DEVICE),"Invalidate CPU view after GPU write");
        const auto* bits=static_cast<const std::uint16_t*>(npu.memory[eye]->virt_addr);const auto& image=images[eye];
        for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x)for(unsigned c=0;c<3;++c){
            const auto* p=image.pixels.data()+y*image.row_stride+x*4;const auto value=p[3]>127?p[logicalChannelIndex(image.format,c)]:0;
            const auto expected=encodeIeee754Binary16((float(value)/255.f)*255.f);const auto at=(y*width+x)*3+c;
            if(bits[at]!=expected)throw std::runtime_error("GPU native input bits differ, eye="+std::to_string(eye)+" component="+std::to_string(at)+" actual="+std::to_string(bits[at])+" expected="+std::to_string(expected));
        }
    }
}
}
int main(int argc,char** argv)try {
    require(argc==2,"Usage: pano_probe_rknn_gles_input ordinary-fp16.rknn");
    // NPU memory outlives every EGL image and texture referring to its fd.
    Npu npu;npu.initialize(argv[1]);
    internal::OrdinaryRknnModel reference;auto initialized=reference.initialize(argv[1]);require(bool(initialized),initialized.message);
    for(unsigned pass=0;pass<2;++pass){
        // Recreate EGL and reimport the same NPU allocations between passes.
        Gles gpu;gpu.initialize(npu);
        for(unsigned trial=0;trial<8;++trial){
            const auto input=samples((trial+pass*3)%8);const auto expected=take(reference.predictImages(input[0].view(),input[1].view()));
            gpu.write(input);
            // The second pass goes straight from glFinish to RKNN, without a
            // CPU cache invalidation or input read that could conceal a sync bug.
            if(!pass)verifyMemory(npu,input);
            const auto actual=npu.infer();
            require(actual.half_bits==expected.half_bits,"GPU-written model output differs at pass/trial "+std::to_string(pass)+"/"+std::to_string(trial));
            std::cout<<"passed=gles_rknn_dma_output_exact pass="<<pass<<" trial="<<trial<<" input_cpu_read="<<!pass
                <<" input_half_components="<<components*2<<" output_half_components="<<output_components*2<<std::endl;
        }
    }
    std::cout<<"passed=gles_rknn_native_input_interop cases=16 memory_cases=8 egl_restarts=1 model_unchanged=1 full_export_tested=0\n";
    return 0;
}catch(const std::exception& error){std::cerr<<"GLES/RKNN input probe failed: "<<error.what()<<'\n';return 1;}
