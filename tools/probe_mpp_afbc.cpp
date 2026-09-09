// Manual MPP -> EGL AFBC capability check using caller-provided OSV packets.
// No private runtime, image fixture or output file. Full eye RGBA readback is
// only for comparison here, never part of the production zero-copy path.
#include "panostitchkit/osv_demuxer.hpp"
#include <rk_mpi.h>
#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_packet.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <drm_fourcc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace panostitchkit;
namespace {
void require(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
template<class T>T take(Result<T> r){if(!r)throw std::runtime_error(r.status().message);return std::move(r).value();}
using Clock=std::chrono::steady_clock;
struct Decoder {
    MppCtx ctx=nullptr;MppApi* api=nullptr;MppBufferGroup group=nullptr;
    std::vector<MppFrame> frames;bool eos=false,afbc=false;
    ~Decoder(){for(auto& frame:frames)mpp_frame_deinit(&frame);if(ctx)mpp_destroy(ctx);if(group)mpp_buffer_group_put(group);}
    void initialize(bool compressed){
        afbc=compressed;require(mpp_create(&ctx,&api)==MPP_OK,"MPP create failed");
        RK_U32 split=0;
        require(api->control(ctx,MPP_DEC_SET_PARSER_SPLIT_MODE,&split)==MPP_OK,"MPP parser mode failed");
        require(mpp_init(ctx,MPP_CTX_DEC,MPP_VIDEO_CodingHEVC)==MPP_OK,"MPP HEVC init failed");
        if(afbc){auto format=static_cast<MppFrameFormat>(MPP_FRAME_FBC_AFBC_V2);
            require(api->control(ctx,MPP_DEC_SET_OUTPUT_FORMAT,&format)==MPP_OK,"MPP AFBC request failed");}
    }
    bool receive(){
        MppFrame frame=nullptr;auto code=api->decode_get_frame(ctx,&frame);
        require(code==MPP_OK || code==MPP_ERR_TIMEOUT,"MPP frame retrieval failed");
        if(!frame)return false;
        struct Guard{MppFrame& frame;~Guard(){if(frame)mpp_frame_deinit(&frame);}} guard{frame};
        if(mpp_frame_get_info_change(frame)){
            require(!group,"Probe does not accept midstream geometry changes");
            require(mpp_buffer_group_get_internal(&group,static_cast<MppBufferType>(MPP_BUFFER_TYPE_DRM|MPP_BUFFER_FLAGS_CACHABLE))==MPP_OK,"MPP group failed");
            require(mpp_buffer_group_limit_config(group,mpp_frame_get_buf_size(frame),24)==MPP_OK,"MPP group limit failed");
            require(api->control(ctx,MPP_DEC_SET_EXT_BUF_GROUP,group)==MPP_OK,"MPP group binding failed");
            require(api->control(ctx,MPP_DEC_SET_INFO_CHANGE_READY,nullptr)==MPP_OK,"MPP info change failed");
            return true;
        }
        eos=mpp_frame_get_eos(frame)!=0;
        if(!mpp_frame_get_buffer(frame)){require(eos,"Empty non-EOS frame");return true;}
        require(!mpp_frame_get_errinfo(frame) && !mpp_frame_get_discard(frame),"Corrupt/discarded decoded frame");
        const auto format=mpp_frame_get_fmt(frame);
        require((format&MPP_FRAME_FMT_MASK)==MPP_FMT_YUV420SP_10BIT,"Expected 10-bit 420 output");
        require(bool(format&MPP_FRAME_FBC_MASK)==afbc,"MPP silently changed requested compression mode");
        if(afbc)require((format&MPP_FRAME_FBC_MASK)==MPP_FRAME_FBC_AFBC_V2,"Unexpected FBC layout");
        frames.push_back(frame);frame=nullptr;return true;
    }
    void send(const std::vector<std::uint8_t>& bytes,std::int64_t pts,bool last){
        MppPacket packet=nullptr;
        require(mpp_packet_init(&packet,const_cast<std::uint8_t*>(bytes.data()),bytes.size())==MPP_OK,"MPP packet init failed");
        struct Guard{MppPacket& p;~Guard(){mpp_packet_deinit(&p);}} guard{packet};
        mpp_packet_set_pts(packet,pts);if(last)mpp_packet_set_eos(packet);
        const auto deadline=Clock::now()+std::chrono::seconds(10);
        while(api->decode_put_packet(ctx,packet)!=MPP_OK){
            while(receive()){}
            require(Clock::now()<deadline,"MPP submit timeout");std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        while(receive()){}
        if(last)while(!eos){require(Clock::now()<deadline,"MPP EOS timeout");
            if(!receive())std::this_thread::sleep_for(std::chrono::milliseconds(1));}
    }
};
std::vector<std::uint8_t> annexb(const EncodedVideoSample& sample,const HevcParameterSets& parameters){
    std::vector<std::uint8_t> bytes;
    for(const auto* nal:{&parameters.vps,&parameters.sps,&parameters.pps}){
        bytes.insert(bytes.end(),{0,0,0,1});bytes.insert(bytes.end(),nal->begin(),nal->end());
    }
    for(std::size_t at=0;at<sample.data.size();){
        require(sample.data.size()-at>=4,"Truncated NAL length");std::uint32_t n=0;
        for(unsigned i=0;i<4;++i)n=(n<<8)|sample.data[at++];
        require(n>=2 && n<=sample.data.size()-at,"Invalid NAL payload");
        bytes.insert(bytes.end(),{0,0,0,1});bytes.insert(bytes.end(),sample.data.begin()+at,sample.data.begin()+at+n);at+=n;
    }
    return bytes;
}
struct Context {
    EGLDisplay display=EGL_NO_DISPLAY;EGLContext context=EGL_NO_CONTEXT;
    GLuint program=0,vao=0,target=0,fbo=0;
    ~Context(){if(context!=EGL_NO_CONTEXT){glFinish();
        glDeleteFramebuffers(1,&fbo);glDeleteTextures(1,&target);glDeleteVertexArrays(1,&vao);glDeleteProgram(program);
        eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);eglDestroyContext(display,context);}
        if(display!=EGL_NO_DISPLAY)eglTerminate(display);}
    static GLuint shader(GLenum type,const char* source){
        auto id=glCreateShader(type);glShaderSource(id,1,&source,nullptr);glCompileShader(id);
        GLint ok=0;glGetShaderiv(id,GL_COMPILE_STATUS,&ok);
        if(!ok){char log[4096]{};glGetShaderInfoLog(id,sizeof(log),nullptr,log);glDeleteShader(id);throw std::runtime_error(log);}return id;
    }
    void initialize(unsigned w,unsigned h){
        auto platform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
        require(platform,"No EGL platform function");display=platform(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,nullptr);
        require(display!=EGL_NO_DISPLAY && eglInitialize(display,nullptr,nullptr),"EGL initialization failed");
        require(eglBindAPI(EGL_OPENGL_ES_API),"EGL GLES binding failed");
        const EGLint attrs[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_NONE};
        EGLConfig config;EGLint count=0;require(eglChooseConfig(display,attrs,&config,1,&count)&&count==1,"No GLES config");
        const EGLint version[]={EGL_CONTEXT_MAJOR_VERSION_KHR,3,EGL_CONTEXT_MINOR_VERSION_KHR,1,EGL_NONE};
        context=eglCreateContext(display,config,EGL_NO_CONTEXT,version);
        require(context!=EGL_NO_CONTEXT && eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,context),"GLES context failed");
        std::cout<<"renderer="<<glGetString(GL_RENDERER)<<'\n';
        const char* vertex=R"(#version 310 es
void main(){const vec2 p[3]=vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));gl_Position=vec4(p[gl_VertexID],0,1);})";
        const char* fragment=R"(#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform highp samplerExternalOES source;uniform vec2 size;uniform vec2 source_offset;
layout(location=0) out vec4 color;
void main(){color=texture(source,(gl_FragCoord.xy+source_offset)/size);})";
        auto vs=shader(GL_VERTEX_SHADER,vertex),fs=shader(GL_FRAGMENT_SHADER,fragment);
        program=glCreateProgram();glAttachShader(program,vs);glAttachShader(program,fs);glLinkProgram(program);glDeleteShader(vs);glDeleteShader(fs);
        GLint ok=0;glGetProgramiv(program,GL_LINK_STATUS,&ok);require(ok,"Program linking failed");
        glUseProgram(program);glUniform1i(glGetUniformLocation(program,"source"),0);glUniform2f(glGetUniformLocation(program,"size"),w,h);
        glGenVertexArrays(1,&vao);glBindVertexArray(vao);
        glGenTextures(1,&target);glBindTexture(GL_TEXTURE_2D,target);glTexStorage2D(GL_TEXTURE_2D,1,GL_RGBA8,w,h);
        glGenFramebuffers(1,&fbo);glBindFramebuffer(GL_FRAMEBUFFER,fbo);glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,target,0);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"Target incomplete");
        glViewport(0,0,w,h);glDisable(GL_DITHER);glDisable(GL_BLEND);glDisable(GL_DEPTH_TEST);
        require(glGetError()==GL_NO_ERROR,"GL initialization error");
    }
    std::vector<std::uint8_t> sample(MppFrame frame,bool afbc){
        const unsigned w=mpp_frame_get_width(frame),h=mpp_frame_get_height(frame);
        const unsigned stride=mpp_frame_get_hor_stride(frame),vs=mpp_frame_get_ver_stride(frame);
        const auto buffer=mpp_frame_get_buffer(frame);const int fd=mpp_buffer_get_fd(buffer);
        std::cout<<"afbc="<<afbc<<" pts="<<mpp_frame_get_pts(frame)<<" size="<<w<<'x'<<h<<" stride="<<stride<<'x'<<vs
            <<" header_stride="<<mpp_frame_get_fbc_hdr_stride(frame)<<" pixel_stride="<<mpp_frame_get_hor_stride_pixel(frame)
            <<" offset="<<mpp_frame_get_offset_x(frame)<<','<<mpp_frame_get_offset_y(frame)<<" bytes="<<mpp_buffer_get_size(buffer)<<'\n';
        const unsigned top=mpp_frame_get_offset_y(frame);
        require(!mpp_frame_get_offset_x(frame) && vs>=h && top<=vs-h && (afbc || !top),"Unsupported MPP crop geometry");
        require(fd>=0 && w && h && stride && vs>=h,"Invalid decoded surface");
        auto create=reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
        auto destroy=reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
        auto bind=reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(eglGetProcAddress("glEGLImageTargetTexture2DOES"));
        require(create&&destroy&&bind,"EGL image entry points unavailable");
        const auto modifier=afbc?DRM_FORMAT_MOD_ARM_AFBC(AFBC_FORMAT_MOD_SPARSE|AFBC_FORMAT_MOD_BLOCK_SIZE_16x16):DRM_FORMAT_MOD_LINEAR;
        // MPP AFBC has one compressed plane. YUV420 pitch includes all components;
        // see ffmpeg-rockchip/libavcodec/rkmppdec.c:get_afbc_byte_stride/export_frame.
        const unsigned imported_height=afbc?vs:h;
        std::vector<EGLint> attrs={EGL_WIDTH,EGLint(w),EGL_HEIGHT,EGLint(imported_height),EGL_LINUX_DRM_FOURCC_EXT,EGLint(afbc?DRM_FORMAT_YUV420_10BIT:DRM_FORMAT_NV15),
            EGL_DMA_BUF_PLANE0_FD_EXT,fd,EGL_DMA_BUF_PLANE0_OFFSET_EXT,0,EGL_DMA_BUF_PLANE0_PITCH_EXT,EGLint(afbc?stride*3/2:stride),
            EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,EGLint(modifier&0xffffffff),EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,EGLint(modifier>>32),
            EGL_YUV_COLOR_SPACE_HINT_EXT,EGL_ITU_REC709_EXT,EGL_SAMPLE_RANGE_HINT_EXT,EGL_YUV_NARROW_RANGE_EXT};
        if(!afbc)attrs.insert(attrs.end(),{EGL_DMA_BUF_PLANE1_FD_EXT,fd,EGL_DMA_BUF_PLANE1_OFFSET_EXT,EGLint(stride*vs),EGL_DMA_BUF_PLANE1_PITCH_EXT,EGLint(stride),
            EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT,0,EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT,0});
        attrs.push_back(EGL_NONE);
        struct ImageGuard{EGLDisplay display;PFNEGLDESTROYIMAGEKHRPROC destroy;EGLImageKHR image=EGL_NO_IMAGE_KHR;GLuint texture=0;
            ~ImageGuard(){if(texture)glDeleteTextures(1,&texture);if(image!=EGL_NO_IMAGE_KHR)destroy(display,image);}} imported{display,destroy};
        imported.image=create(display,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,nullptr,attrs.data());
        require(imported.image!=EGL_NO_IMAGE_KHR,"EGL image import failed: "+std::to_string(eglGetError()));
        glGenTextures(1,&imported.texture);glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_EXTERNAL_OES,imported.texture);bind(GL_TEXTURE_EXTERNAL_OES,imported.image);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);glTexParameteri(GL_TEXTURE_EXTERNAL_OES,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        require(glGetError()==GL_NO_ERROR,"External texture binding failed");
        // MPP HEVC AFBC includes four leading lines on RK3588. Import storage
        // height and address the visible rectangle without a decompression copy.
        glUniform2f(glGetUniformLocation(program,"size"),w,imported_height);
        glUniform2f(glGetUniformLocation(program,"source_offset"),0,top);
        glDrawArrays(GL_TRIANGLES,0,3);glFinish();require(glGetError()==GL_NO_ERROR,"External texture drawing failed");
        // Warm the shader variant, then measure completed sampling draws only.
        // Excludes decode/import/readback and does not measure stitching speed.
        constexpr unsigned repetitions=10;const auto started=Clock::now();
        for(unsigned i=0;i<repetitions;++i){glDrawArrays(GL_TRIANGLES,0,3);glFinish();}
        require(glGetError()==GL_NO_ERROR,"Repeated external sampling failed");
        std::cout<<"sampling_ms="<<std::chrono::duration<double,std::milli>(Clock::now()-started).count()/repetitions
            <<" afbc="<<afbc<<" repetitions="<<repetitions<<'\n';
        std::vector<std::uint8_t> pixels(std::size_t(w)*h*4);glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        require(glGetError()==GL_NO_ERROR,"Comparison readback failed");return pixels;
    }
};
}
int main(int argc,char** argv)try{
    require(argc==4 || (argc==5 && std::string(argv[4])=="--require-exact"),
        "Usage: pano_probe_mpp_afbc input.OSV camera-order frames(1..8) [--require-exact]");
    for(unsigned argument:{2u,3u}){const std::string value=argv[argument];
        require(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,"Camera/count must be unsigned integers");}
    const auto camera=std::stoul(argv[2]),count=std::stoul(argv[3]);require(camera<2 && count>=1 && count<=8,"Invalid camera/count");
    auto demux=take(OsvDemuxer::open(argv[1]));const auto stream=demux->info().camera_streams[camera];
    require(stream.width<=4096 && stream.height<=4096,"Probe limits full-eye comparison allocations to 4096x4096");
    require(stream.color.matrix==VideoYCbCrMatrix::bt709 && stream.pixel_format==VideoToolboxPixelFormat::p010_video_range,"Probe requires BT.709 limited input");
    std::vector<std::vector<std::uint8_t>> packets;
    while(packets.size()<count){auto packet=take(demux->readPacket());require(bool(packet),"Not enough video packets");
        if(const auto* video=std::get_if<OsvCameraVideoPacket>(&*packet);video && video->camera==stream.camera)
            packets.push_back(annexb(video->sample,stream.parameter_sets));}
    Decoder linear,compressed;linear.initialize(false);compressed.initialize(true);
    for(auto* decoder:{&linear,&compressed}){
        for(std::size_t i=0;i<packets.size();++i)decoder->send(packets[i],i+1,false);
        decoder->send({},0,true);require(decoder->frames.size()==count,"Decoded frame count differs from input packets");
    }
    Context context;context.initialize(stream.width,stream.height);
    unsigned maximum=0;std::uint64_t squared=0,components=0,changed=0;
    for(std::size_t i=0;i<count;++i){
        require(mpp_frame_get_pts(linear.frames[i])==mpp_frame_get_pts(compressed.frames[i]),"Decode order differs");
        for(auto frame:{linear.frames[i],compressed.frames[i]})require(mpp_frame_get_width(frame)==stream.width && mpp_frame_get_height(frame)==stream.height,"Decoded geometry differs from container");
        auto expected=context.sample(linear.frames[i],false),actual=context.sample(compressed.frames[i],true);
        for(std::size_t p=0;p<expected.size();++p){
            if(p%4==3){require(expected[p]==255 && actual[p]==255,"External YUV sampling must be opaque");continue;}
            unsigned delta=unsigned(std::abs(int(expected[p])-int(actual[p])));maximum=std::max(maximum,delta);squared+=delta*delta;changed+=delta!=0;++components;}
    }
    const double psnr=squared?10*std::log10(255.*255.*double(components)/double(squared)):std::numeric_limits<double>::infinity();
    std::cout<<"afbc_sampling=completed camera="<<camera<<" frames="<<count<<" rgb_max_difference="<<maximum<<" changed_components="<<changed<<" rgb_psnr="<<psnr<<'\n';
    // Capability success is separate from byte equivalence. The explicit gate
    // remains available for future sampler alignment; no tolerance is hidden.
    std::cout<<"byte_equivalent="<<!changed<<" validation=decode_import_and_full_eye_sampling_not_stitching\n";
    if(argc==5)require(!changed,"AFBC/linear sampling differs; exact comparison failed");return 0;
}catch(const std::exception& e){std::cerr<<"MPP AFBC probe: "<<e.what()<<'\n';return 1;}
