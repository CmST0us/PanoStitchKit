#pragma once
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace panostitchkit::internal {
// Optional diagnostics on the caller's current context. Timestamp results are
// collected after an existing whole-context completion, then check AVAILABLE.
// Panfrost 25.2.8 ignores the Gallium query wait=false hint, so polling after a
// texture-specific readback could stall unrelated jobs. Never poll there and
// never add a finish/flush just to make measurements available.
// PSK_GPU_PROFILE_SYNC is a separate, explicitly serializing diagnostic. It
// measures wall time between glFinish boundaries, including submission and
// driver overhead; it is not a production throughput or pure shader timer.
// https://registry.khronos.org/OpenGL/extensions/EXT/EXT_disjoint_timer_query.txt
class GlesTimerProfile {
    static constexpr std::size_t capacity=128;
    struct Slot {bool used=false,ended=false,discard=false;std::string stage;};
    std::array<Slot,capacity> slots_{};
    std::array<GLuint,capacity*2> queries_{};
    PFNGLGENQUERIESEXTPROC gen_=nullptr;
    PFNGLDELETEQUERIESEXTPROC delete_=nullptr;
    PFNGLQUERYCOUNTEREXTPROC timestamp_=nullptr;
    PFNGLGETQUERYIVEXTPROC query_info_=nullptr;
    PFNGLGETQUERYOBJECTUIVEXTPROC available_=nullptr;
    PFNGLGETQUERYOBJECTUI64VEXTPROC result_=nullptr;
    decltype(&::glGetIntegerv) integer_=nullptr;
    decltype(&::glFinish) isolate_finish_=nullptr;
    bool enabled_=false;
    unsigned long long dropped_=0,discarded_=0,reported_=0;
    std::size_t next_=0;

    std::size_t begin(const char* stage) {
        if(!enabled_)return capacity;
        for(std::size_t step=0;step<capacity;++step) {
            const auto index=(next_+step)%capacity;auto& slot=slots_[index];
            if(slot.used)continue;
            try {slot.stage=stage;}catch(...){++dropped_;return capacity;}
            slot.used=true;slot.ended=false;slot.discard=false;
            timestamp_(queries_[index*2],GL_TIMESTAMP_EXT);
            next_=(index+1)%capacity;return index;
        }
        ++dropped_;return capacity;
    }
    void end(std::size_t index) noexcept {
        if(index==capacity)return;
        timestamp_(queries_[index*2+1],GL_TIMESTAMP_EXT);
        slots_[index].ended=true;
    }
public:
    // Scope lifetime is bounded by its dispatch function; no GPU call occurs
    // in GlesTimerProfile's destructor after the backend context is destroyed.
    class Scope {
        GlesTimerProfile& owner_;std::size_t index_;
        const char* stage_;
        std::chrono::steady_clock::time_point start_;
    public:
        Scope(GlesTimerProfile& owner,const char* stage):owner_(owner),stage_(stage){
            if(owner_.isolate_finish_){
                owner_.isolate_finish_();
                start_=std::chrono::steady_clock::now();
            }
            index_=owner.begin(stage);
        }
        Scope(const Scope&)=delete;Scope& operator=(const Scope&)=delete;
        ~Scope(){
            owner_.end(index_);
            if(owner_.isolate_finish_){
                owner_.isolate_finish_();
                const auto ms=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start_).count();
                std::fprintf(stderr,"gpu_profile_sync stage=%s wall_ms=%.6f\n",stage_,ms);
            }
        }
    };
    template<class Api> void initialize(Api& api) {
        const char* isolate=std::getenv("PSK_GPU_PROFILE_SYNC");
        if(isolate && !std::strcmp(isolate,"1")){
            isolate_finish_=api.glFinish;
            std::fprintf(stderr,"gpu_profile_sync enabled=1 serializes_stages=1 includes_driver_overhead=1\n");
        }
        const char* requested=std::getenv("PSK_GPU_PROFILE");
        if(!requested || std::strcmp(requested,"1"))return;
        GLint count=0;api.glGetIntegerv(GL_NUM_EXTENSIONS,&count);bool supported=false;
        for(GLint i=0;i<count;++i) {
            const auto* name=api.glGetStringi(GL_EXTENSIONS,GLuint(i));
            if(name && !std::strcmp(reinterpret_cast<const char*>(name),"GL_EXT_disjoint_timer_query"))supported=true;
        }
        if(!supported){std::fprintf(stderr,"gpu_profile enabled=0 reason=extension_unavailable\n");return;}
#define PSK_TIMER_PROC(member,name) member=reinterpret_cast<decltype(member)>(api.eglGetProcAddress(name))
        PSK_TIMER_PROC(gen_,"glGenQueriesEXT");PSK_TIMER_PROC(delete_,"glDeleteQueriesEXT");
        PSK_TIMER_PROC(timestamp_,"glQueryCounterEXT");PSK_TIMER_PROC(query_info_,"glGetQueryivEXT");
        PSK_TIMER_PROC(available_,"glGetQueryObjectuivEXT");PSK_TIMER_PROC(result_,"glGetQueryObjectui64vEXT");
#undef PSK_TIMER_PROC
        if(!gen_ || !delete_ || !timestamp_ || !query_info_ || !available_ || !result_) {
            std::fprintf(stderr,"gpu_profile enabled=0 reason=entrypoint_unavailable\n");return;
        }
        GLint bits=0;query_info_(GL_TIMESTAMP_EXT,GL_QUERY_COUNTER_BITS_EXT,&bits);
        if(bits!=64){std::fprintf(stderr,"gpu_profile enabled=0 reason=requires_64bit_timestamp bits=%d\n",bits);return;}
        integer_=api.glGetIntegerv;
        gen_(queries_.size(),queries_.data());
        if(api.glGetError()!=GL_NO_ERROR) {
            delete_(queries_.size(),queries_.data());queries_={};
            std::fprintf(stderr,"gpu_profile enabled=0 reason=query_allocation_failed\n");return;
        }
        GLint disjoint=0;integer_(GL_GPU_DISJOINT_EXT,&disjoint);
        enabled_=true;
        std::fprintf(stderr,"gpu_profile enabled=1 capacity=%zu timestamps=64 existing_finish_only=1\n",capacity);
    }
    // Call only after an existing glFinish with this context current. A readback
    // of one texture is not sufficient to complete every pending query.
    void poll() noexcept {
        if(!enabled_)return;
        GLint disjoint=0;integer_(GL_GPU_DISJOINT_EXT,&disjoint);
        if(disjoint)for(auto& slot:slots_)if(slot.used)slot.discard=true;
        for(std::size_t i=0;i<capacity;++i) {
            auto& slot=slots_[i];if(!slot.used || !slot.ended)continue;
            GLuint start_ready=0,end_ready=0;
            available_(queries_[i*2+1],GL_QUERY_RESULT_AVAILABLE_EXT,&end_ready);
            if(!end_ready)continue;
            available_(queries_[i*2],GL_QUERY_RESULT_AVAILABLE_EXT,&start_ready);
            if(!start_ready)continue;
            if(slot.discard)++discarded_;
            else {
                GLuint64 start=0,end=0;result_(queries_[i*2],GL_QUERY_RESULT_EXT,&start);
                result_(queries_[i*2+1],GL_QUERY_RESULT_EXT,&end);
                // A disjoint event may happen during retrieval as well.
                integer_(GL_GPU_DISJOINT_EXT,&disjoint);
                if(disjoint)for(auto& pending:slots_)if(pending.used)pending.discard=true;
                if(slot.discard || end<start)++discarded_;
                else {++reported_;std::fprintf(stderr,"gpu_profile stage=%s ms=%.6f\n",slot.stage.c_str(),double(end-start)*1.e-6);}
            }
            slot.used=false;
        }
    }
    void shutdown() noexcept {
        isolate_finish_=nullptr;
        if(!enabled_)return;
        poll();
        for(auto& slot:slots_)if(slot.used){++discarded_;slot.used=false;}
        delete_(queries_.size(),queries_.data());queries_={};enabled_=false;
        std::fprintf(stderr,"gpu_profile summary reported=%llu dropped=%llu discarded=%llu\n",reported_,dropped_,discarded_);
    }
};
} // namespace panostitchkit::internal
