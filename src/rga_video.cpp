#include "panostitchkit/rga_video.hpp"
#include <cerrno>
#include <cstring>
#ifdef PANOSTITCHKIT_HAS_RGA
#include <im2d.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <fcntl.h>
#endif
namespace panostitchkit {
Result<DmaBufImage> allocateDmaBufImage(std::uint32_t w,std::uint32_t h,DmaBufPixelFormat format){
#ifdef PANOSTITCHKIT_HAS_RGA
    if(!w || !h || w>8192 || h>8192 || (w|h)&1 ||
       (format!=DmaBufPixelFormat::rgba8 && format!=DmaBufPixelFormat::nv12))
        return Status::error(ErrorCode::invalid_argument,"RGA allocation requires even RGBA/NV12 dimensions up to 8192");
    int heap=open("/dev/dma_heap/system-uncached",O_RDONLY|O_CLOEXEC);
    if(heap<0)return Status::error(ErrorCode::io_error,"Cannot open uncached DMA heap");
    DmaBufImage out;out.width=w;out.height=h;out.format=format;
    out.stride_bytes=((w*(format==DmaBufPixelFormat::rgba8?4:1)+63)/64)*64;
    out.storage_height=(h+15)&~15u;
    out.size_bytes=std::size_t(out.stride_bytes)*out.storage_height*(format==DmaBufPixelFormat::rgba8?2:3)/2;
    dma_heap_allocation_data request{};request.len=(out.size_bytes+4095)&~std::uint64_t(4095);request.fd_flags=O_RDWR|O_CLOEXEC;
    int ret=ioctl(heap,DMA_HEAP_IOCTL_ALLOC,&request);close(heap);
    if(ret<0)return Status::error(ErrorCode::io_error,std::string("DMA heap allocation: ")+std::strerror(errno));
    out.fd=request.fd;out.lease=std::shared_ptr<void>(new int(out.fd),[](void* p){auto fd=static_cast<int*>(p);close(*fd);delete fd;});
    return out;
#else
    (void)w;(void)h;(void)format;
    return Status::error(ErrorCode::unsupported,"RGA was not available at build time");
#endif
}
Status convertRgaDmaBuf(const DmaBufImage& source,const DmaBufImage& destination){
    auto s=source.validate();if(!s)return s;s=destination.validate();if(!s)return s;
    if(source.fd==destination.fd)return Status::error(ErrorCode::invalid_argument,"RGA conversion requires distinct buffers");
    if(source.format==DmaBufPixelFormat::afbc_yuv420_10bit || destination.format==DmaBufPixelFormat::afbc_yuv420_10bit)
        return Status::error(ErrorCode::unsupported,"AFBC surfaces require direct GLES import; RGA AFBC conversion is not implemented");
#ifdef PANOSTITCHKIT_HAS_RGA
    auto format=[](DmaBufPixelFormat f){switch(f){
        case DmaBufPixelFormat::rgba8:return RK_FORMAT_RGBA_8888;
        case DmaBufPixelFormat::nv12:return RK_FORMAT_YCbCr_420_SP;
        case DmaBufPixelFormat::nv15:return RK_FORMAT_YCbCr_420_SP_10B;
        case DmaBufPixelFormat::afbc_yuv420_10bit:return RK_FORMAT_UNKNOWN;
    }return RK_FORMAT_UNKNOWN;};
    auto wrap=[&](const DmaBufImage& f){
        unsigned stride=f.stride_bytes;
        if(f.format==DmaBufPixelFormat::rgba8)stride/=4;
        // RGA's semi-planar compact 10-bit interface consumes the luma byte
        // stride, including MPP's 256-byte alignment (e.g. 4864 for 3840 px).
        return wrapbuffer_fd(f.fd,int(f.width),int(f.height),format(f.format),int(stride),int(f.storage_height));
    };
    auto src=wrap(source),dst=wrap(destination);
    // The colour-space field belongs to the **destination** channel; writing it on
    // the source is silently ignored and the conversion falls back to BT.601.
    // Fixed 2026-09-12 (ROADMAP D-6) together with the new provider — the two
    // paths must agree, and the end-to-end digest changes as a result.
    if(source.format!=DmaBufPixelFormat::rgba8 && destination.format==DmaBufPixelFormat::rgba8)
        dst.color_space_mode=IM_YUV_TO_RGB_BT709_LIMIT;
    if(source.format==DmaBufPixelFormat::rgba8 && destination.format!=DmaBufPixelFormat::rgba8)
        dst.color_space_mode=IM_RGB_TO_YUV_BT709_LIMIT;
    auto result=improcess(src,dst,{}, {},{}, {}, IM_SYNC);
    if(result!=IM_STATUS_SUCCESS)return Status::error(ErrorCode::io_error,std::string("RGA conversion: ")+imStrError(result));
    return Status::success();
#else
    return Status::error(ErrorCode::unsupported,"RGA was not available at build time");
#endif
}
}
