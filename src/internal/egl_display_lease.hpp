#pragma once
#include <EGL/egl.h>
#include <map>
#include <mutex>
namespace panostitchkit::internal {
struct EglDisplayLease {std::size_t users=0;bool owned=false;};
// Shared across SDK GLES implementations, independent of their API table type.
inline std::mutex& eglDisplayLeaseMutex(){static std::mutex mutex;return mutex;}
inline std::map<EGLDisplay,EglDisplayLease>& eglDisplayLeases(){static std::map<EGLDisplay,EglDisplayLease> entries;return entries;}
template<class Api> bool retainEglDisplay(Api& api,EGLDisplay display,bool externally_current=false){
    if(display==EGL_NO_DISPLAY)return false;
    std::lock_guard<std::mutex> lock(eglDisplayLeaseMutex());
    auto& entries=eglDisplayLeases();auto found=entries.find(display);
    if(found!=entries.end()){++found->second.users;return true;}
    if(!externally_current && api.eglInitialize(display,nullptr,nullptr)!=EGL_TRUE)return false;
    entries.emplace(display,EglDisplayLease{1,!externally_current});return true;
}
template<class Api> void releaseEglDisplay(Api& api,EGLDisplay display){
    std::lock_guard<std::mutex> lock(eglDisplayLeaseMutex());
    auto& entries=eglDisplayLeases();auto found=entries.find(display);
    if(found==entries.end())return;
    if(--found->second.users==0){if(found->second.owned)api.eglTerminate(display);entries.erase(found);}
}
}
