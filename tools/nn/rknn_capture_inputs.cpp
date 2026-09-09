// Opt-in calibration helper for PanoStitchKit's own FP32 RKNN input calls.
// Preload only into the export being calibrated. Never changes tensor data.
// The caller owns the output directory and must remove it after calibration.
#include <rknn_api.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr unsigned plane=96*960,elements=plane*3;
void save(const std::filesystem::path& path,const std::vector<float>& values){
    int fd=open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
    if(fd<0)throw std::runtime_error("Cannot exclusively create calibration input");
    const auto* data=reinterpret_cast<const char*>(values.data());std::size_t left=values.size()*sizeof(float);
    while(left){
        const auto n=write(fd,data,left);
        if(n<0 && errno==EINTR)continue;
        if(n<=0){close(fd);unlink(path.c_str());throw std::runtime_error("Calibration input write failed");}
        data+=n;left-=n;
    }
    if(close(fd)!=0){unlink(path.c_str());throw std::runtime_error("Calibration input close failed");}
}
void capture(rknn_context context,unsigned count,rknn_input* inputs,const char* directory){
    // Export inference calls are serial. Protect numbering if another caller
    // violates that assumption, and reject a second model context explicitly.
    static std::mutex mutex;std::lock_guard<std::mutex> lock(mutex);
    static bool started=false;static rknn_context owner=0;static unsigned frame=0;
    if(!started){owner=context;started=true;}
    if(context!=owner)throw std::runtime_error("Capture requires a single RKNN model context");
    const unsigned current=frame++;
    // At most 16 pairs (35.4 MB); span the supplied 455-frame sample.
    if(current%30 || current/30>=16)return;
    if(count!=2 || !inputs || !std::filesystem::is_directory(directory))
        throw std::runtime_error("Capture requires two ordinary inputs and an existing directory");
    std::array<const rknn_input*,2> ordered{};
    for(unsigned i=0;i<count;++i){
        const auto& input=inputs[i];rknn_tensor_attr attr{};attr.index=input.index;
        if(rknn_query(context,RKNN_QUERY_INPUT_ATTR,&attr,sizeof(attr))!=RKNN_SUCC ||
           !std::memchr(attr.name,0,sizeof(attr.name)))throw std::runtime_error("Cannot identify calibration tensor");
        const int slot=!std::strcmp(attr.name,"in0")?0:!std::strcmp(attr.name,"in1")?1:-1;
        if(slot<0 || ordered[slot] || !input.buf || input.type!=RKNN_TENSOR_FLOAT32 ||
           input.pass_through || input.size!=elements*sizeof(float) ||
           (input.fmt!=RKNN_TENSOR_NHWC && input.fmt!=RKNN_TENSOR_NCHW))
            throw std::runtime_error("Capture requires named ordinary FP32 pixel tensors");
        ordered[slot]=&input;
    }
    for(unsigned eye=0;eye<2;++eye){
        const auto& input=*ordered[eye];const auto* pixels=static_cast<const float*>(input.buf);
        std::vector<float> nchw(elements);
        for(unsigned c=0;c<3;++c)for(unsigned p=0;p<plane;++p){
            const float value=pixels[input.fmt==RKNN_TENSOR_NHWC?p*3+c:c*plane+p];
            if(!std::isfinite(value) || value<0 || value>255)throw std::runtime_error("Calibration pixels out of range");
            nchw[c*plane+p]=value;
        }
        char name[64];std::snprintf(name,sizeof(name),"%06u-in%u.f32",current,eye);
        save(std::filesystem::path(directory)/name,nchw);
    }
    std::fprintf(stderr,"calibration_frame=%u layout=NCHW shape=1,3,96,960 type=float32\n",current);
}
}

extern "C" int rknn_inputs_set(rknn_context context,uint32_t count,rknn_input* inputs){
    using Function=int(*)(rknn_context,uint32_t,rknn_input*);
    static const auto next=reinterpret_cast<Function>(dlsym(RTLD_NEXT,"rknn_inputs_set"));
    if(!next){std::fprintf(stderr,"Calibration helper cannot resolve public rknn_inputs_set\n");return RKNN_ERR_FAIL;}
    try{
        if(const auto* directory=std::getenv("PSK_RKNN_CAPTURE_DIR"))capture(context,count,inputs,directory);
    }catch(const std::exception& e){std::fprintf(stderr,"Calibration capture failed: %s\n",e.what());return RKNN_ERR_FAIL;}
    return next(context,count,inputs);
}
