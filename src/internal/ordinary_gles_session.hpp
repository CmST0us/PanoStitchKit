#pragma once
// Internal single-thread GLES session. Loads entry points at runtime and restores
// the caller's current EGL context/API when the session is destroyed.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <dlfcn.h>
#include <string>
#include <stdexcept>
#include "panostitchkit/status.hpp"
#include "egl_display_lease.hpp"
namespace panostitchkit::internal {
struct OrdinaryGlesApi {
    decltype(&::eglGetDisplay) eglGetDisplay=nullptr;
    decltype(&::eglInitialize) eglInitialize=nullptr;
    decltype(&::eglTerminate) eglTerminate=nullptr;
    decltype(&::eglBindAPI) eglBindAPI=nullptr;
    decltype(&::eglChooseConfig) eglChooseConfig=nullptr;
    decltype(&::eglCreateContext) eglCreateContext=nullptr;
    decltype(&::eglDestroyContext) eglDestroyContext=nullptr;
    decltype(&::eglMakeCurrent) eglMakeCurrent=nullptr;
    decltype(&::eglGetProcAddress) eglGetProcAddress=nullptr;
    decltype(&::eglGetCurrentDisplay) eglGetCurrentDisplay=nullptr;
    decltype(&::eglGetCurrentContext) eglGetCurrentContext=nullptr;
    decltype(&::eglGetCurrentSurface) eglGetCurrentSurface=nullptr;
    decltype(&::eglQueryAPI) eglQueryAPI=nullptr;
    decltype(&::glAttachShader) glAttachShader=nullptr;
    decltype(&::glBindBuffer) glBindBuffer=nullptr;
    decltype(&::glBindBufferBase) glBindBufferBase=nullptr;
    decltype(&::glBufferData) glBufferData=nullptr;
    decltype(&::glBufferSubData) glBufferSubData=nullptr;
    decltype(&::glCompileShader) glCompileShader=nullptr;
    decltype(&::glCreateProgram) glCreateProgram=nullptr;
    decltype(&::glCreateShader) glCreateShader=nullptr;
    decltype(&::glDeleteBuffers) glDeleteBuffers=nullptr;
    decltype(&::glDeleteProgram) glDeleteProgram=nullptr;
    decltype(&::glDeleteShader) glDeleteShader=nullptr;
    decltype(&::glDispatchCompute) glDispatchCompute=nullptr;
    decltype(&::glFinish) glFinish=nullptr;
    decltype(&::glGenBuffers) glGenBuffers=nullptr;
    decltype(&::glGetError) glGetError=nullptr;
    decltype(&::glGetProgramInfoLog) glGetProgramInfoLog=nullptr;
    decltype(&::glGetProgramiv) glGetProgramiv=nullptr;
    decltype(&::glGetShaderInfoLog) glGetShaderInfoLog=nullptr;
    decltype(&::glGetShaderiv) glGetShaderiv=nullptr;
    decltype(&::glGetString) glGetString=nullptr;
    decltype(&::glGetUniformLocation) glGetUniformLocation=nullptr;
    decltype(&::glLinkProgram) glLinkProgram=nullptr;
    decltype(&::glMapBufferRange) glMapBufferRange=nullptr;
    decltype(&::glMemoryBarrier) glMemoryBarrier=nullptr;
    decltype(&::glShaderSource) glShaderSource=nullptr;
    decltype(&::glUniform2ui) glUniform2ui=nullptr;
    decltype(&::glUniform3i) glUniform3i=nullptr;
    decltype(&::glUniform4i) glUniform4i=nullptr;
    decltype(&::glUniform4ui) glUniform4ui=nullptr;
    decltype(&::glUnmapBuffer) glUnmapBuffer=nullptr;
    decltype(&::glUseProgram) glUseProgram=nullptr;
};
class OrdinaryGlesSession {
public:
    OrdinaryGlesApi api;
    OrdinaryGlesSession()=default;
    OrdinaryGlesSession(const OrdinaryGlesSession&)=delete;
    OrdinaryGlesSession& operator=(const OrdinaryGlesSession&)=delete;
    ~OrdinaryGlesSession(){
        if(context_!=EGL_NO_CONTEXT){
            if(previous_display_==EGL_NO_DISPLAY ||
               !api.eglMakeCurrent(previous_display_,previous_draw_,previous_read_,previous_context_))
                api.eglMakeCurrent(display_,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
            api.eglDestroyContext(display_,context_);
        }
        if(saved_api_)api.eglBindAPI(previous_api_);
        if(display_!=EGL_NO_DISPLAY)releaseEglDisplay(api,display_);
        if(gles_)dlclose(gles_);
        if(egl_)dlclose(egl_);
    }
    Status makeCurrent(){
        if(context_==EGL_NO_CONTEXT || !api.eglMakeCurrent(display_,EGL_NO_SURFACE,EGL_NO_SURFACE,context_))
            return Status::error(ErrorCode::io_error,"Cannot activate ordinary GLES session");
        return Status::success();
    }
    Status initialize(){
        if(egl_ || gles_)return Status::error(ErrorCode::invalid_argument,"GLES session initialization is single-use");
        try {
            egl_=dlopen("libEGL.so.1",RTLD_NOW|RTLD_LOCAL);
            if(!egl_)egl_=dlopen("libEGL.so",RTLD_NOW|RTLD_LOCAL);
            gles_=dlopen("libGLESv2.so.2",RTLD_NOW|RTLD_LOCAL);
            if(!gles_)gles_=dlopen("libGLESv2.so",RTLD_NOW|RTLD_LOCAL);
            if(!egl_ || !gles_)throw std::runtime_error("EGL/GLES runtime unavailable");
            api.eglGetDisplay=reinterpret_cast<decltype(api.eglGetDisplay)>(dlsym(egl_,"eglGetDisplay"));
            if(!api.eglGetDisplay)throw std::runtime_error("Missing eglGetDisplay");
            api.eglInitialize=reinterpret_cast<decltype(api.eglInitialize)>(dlsym(egl_,"eglInitialize"));
            if(!api.eglInitialize)throw std::runtime_error("Missing eglInitialize");
            api.eglTerminate=reinterpret_cast<decltype(api.eglTerminate)>(dlsym(egl_,"eglTerminate"));
            if(!api.eglTerminate)throw std::runtime_error("Missing eglTerminate");
            api.eglBindAPI=reinterpret_cast<decltype(api.eglBindAPI)>(dlsym(egl_,"eglBindAPI"));
            if(!api.eglBindAPI)throw std::runtime_error("Missing eglBindAPI");
            api.eglChooseConfig=reinterpret_cast<decltype(api.eglChooseConfig)>(dlsym(egl_,"eglChooseConfig"));
            if(!api.eglChooseConfig)throw std::runtime_error("Missing eglChooseConfig");
            api.eglCreateContext=reinterpret_cast<decltype(api.eglCreateContext)>(dlsym(egl_,"eglCreateContext"));
            if(!api.eglCreateContext)throw std::runtime_error("Missing eglCreateContext");
            api.eglDestroyContext=reinterpret_cast<decltype(api.eglDestroyContext)>(dlsym(egl_,"eglDestroyContext"));
            if(!api.eglDestroyContext)throw std::runtime_error("Missing eglDestroyContext");
            api.eglMakeCurrent=reinterpret_cast<decltype(api.eglMakeCurrent)>(dlsym(egl_,"eglMakeCurrent"));
            if(!api.eglMakeCurrent)throw std::runtime_error("Missing eglMakeCurrent");
            api.eglGetProcAddress=reinterpret_cast<decltype(api.eglGetProcAddress)>(dlsym(egl_,"eglGetProcAddress"));
            if(!api.eglGetProcAddress)throw std::runtime_error("Missing eglGetProcAddress");
            api.eglGetCurrentDisplay=reinterpret_cast<decltype(api.eglGetCurrentDisplay)>(dlsym(egl_,"eglGetCurrentDisplay"));
            if(!api.eglGetCurrentDisplay)throw std::runtime_error("Missing eglGetCurrentDisplay");
            api.eglGetCurrentContext=reinterpret_cast<decltype(api.eglGetCurrentContext)>(dlsym(egl_,"eglGetCurrentContext"));
            if(!api.eglGetCurrentContext)throw std::runtime_error("Missing eglGetCurrentContext");
            api.eglGetCurrentSurface=reinterpret_cast<decltype(api.eglGetCurrentSurface)>(dlsym(egl_,"eglGetCurrentSurface"));
            if(!api.eglGetCurrentSurface)throw std::runtime_error("Missing eglGetCurrentSurface");
            api.eglQueryAPI=reinterpret_cast<decltype(api.eglQueryAPI)>(dlsym(egl_,"eglQueryAPI"));
            if(!api.eglQueryAPI)throw std::runtime_error("Missing eglQueryAPI");
            api.glAttachShader=reinterpret_cast<decltype(api.glAttachShader)>(dlsym(gles_,"glAttachShader"));
            if(!api.glAttachShader)throw std::runtime_error("Missing glAttachShader");
            api.glBindBuffer=reinterpret_cast<decltype(api.glBindBuffer)>(dlsym(gles_,"glBindBuffer"));
            if(!api.glBindBuffer)throw std::runtime_error("Missing glBindBuffer");
            api.glBindBufferBase=reinterpret_cast<decltype(api.glBindBufferBase)>(dlsym(gles_,"glBindBufferBase"));
            if(!api.glBindBufferBase)throw std::runtime_error("Missing glBindBufferBase");
            api.glBufferData=reinterpret_cast<decltype(api.glBufferData)>(dlsym(gles_,"glBufferData"));
            if(!api.glBufferData)throw std::runtime_error("Missing glBufferData");
            api.glBufferSubData=reinterpret_cast<decltype(api.glBufferSubData)>(dlsym(gles_,"glBufferSubData"));
            if(!api.glBufferSubData)throw std::runtime_error("Missing glBufferSubData");
            api.glCompileShader=reinterpret_cast<decltype(api.glCompileShader)>(dlsym(gles_,"glCompileShader"));
            if(!api.glCompileShader)throw std::runtime_error("Missing glCompileShader");
            api.glCreateProgram=reinterpret_cast<decltype(api.glCreateProgram)>(dlsym(gles_,"glCreateProgram"));
            if(!api.glCreateProgram)throw std::runtime_error("Missing glCreateProgram");
            api.glCreateShader=reinterpret_cast<decltype(api.glCreateShader)>(dlsym(gles_,"glCreateShader"));
            if(!api.glCreateShader)throw std::runtime_error("Missing glCreateShader");
            api.glDeleteBuffers=reinterpret_cast<decltype(api.glDeleteBuffers)>(dlsym(gles_,"glDeleteBuffers"));
            if(!api.glDeleteBuffers)throw std::runtime_error("Missing glDeleteBuffers");
            api.glDeleteProgram=reinterpret_cast<decltype(api.glDeleteProgram)>(dlsym(gles_,"glDeleteProgram"));
            if(!api.glDeleteProgram)throw std::runtime_error("Missing glDeleteProgram");
            api.glDeleteShader=reinterpret_cast<decltype(api.glDeleteShader)>(dlsym(gles_,"glDeleteShader"));
            if(!api.glDeleteShader)throw std::runtime_error("Missing glDeleteShader");
            api.glDispatchCompute=reinterpret_cast<decltype(api.glDispatchCompute)>(dlsym(gles_,"glDispatchCompute"));
            if(!api.glDispatchCompute)throw std::runtime_error("Missing glDispatchCompute");
            api.glFinish=reinterpret_cast<decltype(api.glFinish)>(dlsym(gles_,"glFinish"));
            if(!api.glFinish)throw std::runtime_error("Missing glFinish");
            api.glGenBuffers=reinterpret_cast<decltype(api.glGenBuffers)>(dlsym(gles_,"glGenBuffers"));
            if(!api.glGenBuffers)throw std::runtime_error("Missing glGenBuffers");
            api.glGetError=reinterpret_cast<decltype(api.glGetError)>(dlsym(gles_,"glGetError"));
            if(!api.glGetError)throw std::runtime_error("Missing glGetError");
            api.glGetProgramInfoLog=reinterpret_cast<decltype(api.glGetProgramInfoLog)>(dlsym(gles_,"glGetProgramInfoLog"));
            if(!api.glGetProgramInfoLog)throw std::runtime_error("Missing glGetProgramInfoLog");
            api.glGetProgramiv=reinterpret_cast<decltype(api.glGetProgramiv)>(dlsym(gles_,"glGetProgramiv"));
            if(!api.glGetProgramiv)throw std::runtime_error("Missing glGetProgramiv");
            api.glGetShaderInfoLog=reinterpret_cast<decltype(api.glGetShaderInfoLog)>(dlsym(gles_,"glGetShaderInfoLog"));
            if(!api.glGetShaderInfoLog)throw std::runtime_error("Missing glGetShaderInfoLog");
            api.glGetShaderiv=reinterpret_cast<decltype(api.glGetShaderiv)>(dlsym(gles_,"glGetShaderiv"));
            if(!api.glGetShaderiv)throw std::runtime_error("Missing glGetShaderiv");
            api.glGetString=reinterpret_cast<decltype(api.glGetString)>(dlsym(gles_,"glGetString"));
            if(!api.glGetString)throw std::runtime_error("Missing glGetString");
            api.glGetUniformLocation=reinterpret_cast<decltype(api.glGetUniformLocation)>(dlsym(gles_,"glGetUniformLocation"));
            if(!api.glGetUniformLocation)throw std::runtime_error("Missing glGetUniformLocation");
            api.glLinkProgram=reinterpret_cast<decltype(api.glLinkProgram)>(dlsym(gles_,"glLinkProgram"));
            if(!api.glLinkProgram)throw std::runtime_error("Missing glLinkProgram");
            api.glMapBufferRange=reinterpret_cast<decltype(api.glMapBufferRange)>(dlsym(gles_,"glMapBufferRange"));
            if(!api.glMapBufferRange)throw std::runtime_error("Missing glMapBufferRange");
            api.glMemoryBarrier=reinterpret_cast<decltype(api.glMemoryBarrier)>(dlsym(gles_,"glMemoryBarrier"));
            if(!api.glMemoryBarrier)throw std::runtime_error("Missing glMemoryBarrier");
            api.glShaderSource=reinterpret_cast<decltype(api.glShaderSource)>(dlsym(gles_,"glShaderSource"));
            if(!api.glShaderSource)throw std::runtime_error("Missing glShaderSource");
            api.glUniform2ui=reinterpret_cast<decltype(api.glUniform2ui)>(dlsym(gles_,"glUniform2ui"));
            if(!api.glUniform2ui)throw std::runtime_error("Missing glUniform2ui");
            api.glUniform3i=reinterpret_cast<decltype(api.glUniform3i)>(dlsym(gles_,"glUniform3i"));
            if(!api.glUniform3i)throw std::runtime_error("Missing glUniform3i");
            api.glUniform4i=reinterpret_cast<decltype(api.glUniform4i)>(dlsym(gles_,"glUniform4i"));
            if(!api.glUniform4i)throw std::runtime_error("Missing glUniform4i");
            api.glUniform4ui=reinterpret_cast<decltype(api.glUniform4ui)>(dlsym(gles_,"glUniform4ui"));
            if(!api.glUniform4ui)throw std::runtime_error("Missing glUniform4ui");
            api.glUnmapBuffer=reinterpret_cast<decltype(api.glUnmapBuffer)>(dlsym(gles_,"glUnmapBuffer"));
            if(!api.glUnmapBuffer)throw std::runtime_error("Missing glUnmapBuffer");
            api.glUseProgram=reinterpret_cast<decltype(api.glUseProgram)>(dlsym(gles_,"glUseProgram"));
            if(!api.glUseProgram)throw std::runtime_error("Missing glUseProgram");
            previous_display_=api.eglGetCurrentDisplay();previous_context_=api.eglGetCurrentContext();
            previous_draw_=api.eglGetCurrentSurface(EGL_DRAW);previous_read_=api.eglGetCurrentSurface(EGL_READ);
            previous_api_=api.eglQueryAPI();saved_api_=true;
            auto tryDisplay=[&](EGLDisplay d){if(!retainEglDisplay(api,d,d==previous_display_))return false;display_=d;return true;};
            auto platform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(api.eglGetProcAddress("eglGetPlatformDisplayEXT"));
            if(platform)tryDisplay(platform(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,nullptr));
            if(display_==EGL_NO_DISPLAY)tryDisplay(api.eglGetDisplay(EGL_DEFAULT_DISPLAY));
            if(display_==EGL_NO_DISPLAY)throw std::runtime_error("No EGL display available");
            if(!api.eglBindAPI(EGL_OPENGL_ES_API))throw std::runtime_error("Cannot bind GLES API");
            EGLint attributes[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_NONE};
            EGLConfig config;EGLint count=0;
            if(!api.eglChooseConfig(display_,attributes,&config,1,&count) || !count)throw std::runtime_error("No GLES config");
            EGLint contextAttributes[]={EGL_CONTEXT_MAJOR_VERSION,3,EGL_CONTEXT_MINOR_VERSION,1,EGL_NONE};
            context_=api.eglCreateContext(display_,config,EGL_NO_CONTEXT,contextAttributes);
            if(context_==EGL_NO_CONTEXT || !api.eglMakeCurrent(display_,EGL_NO_SURFACE,EGL_NO_SURFACE,context_))throw std::runtime_error("Cannot create/current GLES 3.1 context");
            return Status::success();
        }catch(const std::exception& error){return Status::error(ErrorCode::unsupported,error.what());}
    }
private:
    void* egl_=nullptr;void* gles_=nullptr;
    EGLDisplay display_=EGL_NO_DISPLAY,previous_display_=EGL_NO_DISPLAY;
    EGLContext context_=EGL_NO_CONTEXT,previous_context_=EGL_NO_CONTEXT;
    EGLSurface previous_draw_=EGL_NO_SURFACE,previous_read_=EGL_NO_SURFACE;
    EGLenum previous_api_=EGL_OPENGL_ES_API;bool saved_api_=false;
};
}
