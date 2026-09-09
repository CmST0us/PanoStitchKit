// Generated RGBA only: compare transient FD mapping with persistent RGA imports.
#include "panostitchkit/rga_video.hpp"
#include <im2d.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace panostitchkit;
namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
void check(Status s){if(!s)throw std::runtime_error(s.message);}
template<class T>T take(Result<T> r){if(!r)throw std::runtime_error(r.status().message);return std::move(r).value();}
struct Mapped {
    DmaBufImage image;void* bytes=MAP_FAILED;
    explicit Mapped(DmaBufPixelFormat format):image(take(allocateDmaBufImage(3840,1920,format))){
        bytes=mmap(nullptr,image.size_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,image.fd,0);
        require(bytes!=MAP_FAILED,"Cannot map generated image");
    }
    ~Mapped(){if(bytes!=MAP_FAILED)munmap(bytes,image.size_bytes);}
    void sync(std::uint64_t flags){dma_buf_sync s{};s.flags=flags;require(ioctl(image.fd,DMA_BUF_IOCTL_SYNC,&s)==0,"DMA sync failed");}
};
struct Imported {
    rga_buffer_handle_t handle=0;
    explicit Imported(const DmaBufImage& image):handle(importbuffer_fd(image.fd,int(image.size_bytes))){
        require(handle!=0,"RGA buffer import failed");
    }
    ~Imported(){if(handle)releasebuffer_handle(handle);}
};
}
int main()try{
    Mapped source(DmaBufPixelFormat::rgba8),importedSource(DmaBufPixelFormat::rgba8);
    Mapped reference(DmaBufPixelFormat::nv12),candidate(DmaBufPixelFormat::nv12);
    // Keep the FD control's allocation distinct: a persistent import of the
    // same source could make the driver's mapping cache help both modes.
    for(auto* input:{&source,&importedSource}){
        input->sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
        auto* bytes=static_cast<unsigned char*>(input->bytes);
        for(unsigned y=0;y<input->image.height;++y)for(unsigned x=0;x<input->image.width;++x){
            auto* pixel=bytes+y*input->image.stride_bytes+x*4;
            pixel[0]=(x*13+y*3)&255;pixel[1]=(x*7+y*11)&255;pixel[2]=(x+y*17)&255;pixel[3]=255;
        }
        input->sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
    }
    for(auto* output:{&reference,&candidate}){
        output->sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
        std::memset(output->bytes,0,output->image.size_bytes);
        output->sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
    }
    const auto start=std::chrono::steady_clock::now();
    Imported input(importedSource.image),output(candidate.image);
    std::cout<<"import_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';
    auto src=wrapbuffer_handle(input.handle,3840,1920,RK_FORMAT_RGBA_8888,
        int(importedSource.image.stride_bytes/4),int(importedSource.image.storage_height));
    auto dst=wrapbuffer_handle(output.handle,3840,1920,RK_FORMAT_YCbCr_420_SP,
        int(candidate.image.stride_bytes),int(candidate.image.storage_height));
    dst.color_space_mode=IM_RGB_TO_YUV_BT709_LIMIT;
    auto convert=[&](bool persistent){
        if(!persistent)check(convertRgaDmaBuf(source.image,reference.image));
        else {
            auto status=improcess(src,dst,{}, {},{}, {}, IM_SYNC);
            if(status!=IM_STATUS_SUCCESS)throw std::runtime_error(imStrError(status));
        }
    };
    convert(false);convert(true);
    reference.sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);candidate.sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);
    require(reference.image.size_bytes==candidate.image.size_bytes &&
        std::memcmp(reference.bytes,candidate.bytes,reference.image.size_bytes)==0,"Imported RGA pixels differ from FD conversion");
    reference.sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);candidate.sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);
    std::cout<<"pixels=exact width=3840 height=1920 bt709=limited\n";
    constexpr unsigned iterations=24;
    for(bool persistent:{false,true,true,false}){
        const auto tick=std::chrono::steady_clock::now();
        for(unsigned i=0;i<iterations;++i)convert(persistent);
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();
        std::cout<<"persistent="<<persistent<<" iterations="<<iterations<<" average_ms="<<ms/iterations<<'\n';
    }
    return 0;
}catch(const std::exception& error){std::cerr<<"RGA buffer benchmark failed: "<<error.what()<<'\n';return 1;}
