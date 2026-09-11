#include "pano/interop/dmabuf/image.hpp"

namespace pano::interop::dmabuf {

Status Image::validate() const {
    if(fd<0 || !lease || lease.use_count()==0 || !width || !height || width>16384 || height>16384 || storageHeight<height || storageHeight>32768)
        return makeError(domain::platform, ErrorCode::invalidArgument,"Invalid DMA-BUF image lease/geometry");
    if(format==PixelFormat::afbcYuv420_10bit) {
        if(storageWidth<width || storageWidth>32768 ||
           ((storageWidth|storageHeight)&15) || ((width|height|cropLeft|cropTop)&1) ||
           cropLeft>storageWidth-width || cropTop>storageHeight-height ||
           strideBytes!=std::size_t(storageWidth)*10/8)
            return makeError(domain::platform, ErrorCode::invalidArgument,"Invalid sparse 16x16 AFBC geometry/crop");
        // Sparse 15-bpp YUV420: 16-byte header and a 480-byte body rounded
        // to 128 bytes per block; the complete header is 64-byte aligned.
        const auto blocks=std::size_t(storageWidth/16)*(storageHeight/16);
        const auto minimum=((blocks*16+63)&~std::size_t(63))+blocks*512;
        if(sizeBytes<minimum)
            return makeError(domain::platform, ErrorCode::invalidArgument,"Truncated sparse AFBC storage");
        return success();
    }
    if(storageWidth || cropLeft || cropTop)
        return makeError(domain::platform, ErrorCode::invalidArgument,"Linear DMA-BUF cannot carry AFBC crop metadata");
    std::size_t row=0,rows=storageHeight;
    switch(format) {
    case PixelFormat::rgba8: row=std::size_t(width)*4;break;
    case PixelFormat::nv12: row=width;rows+=storageHeight/2;break;
    case PixelFormat::nv15: row=(std::size_t(width)*10+7)/8;rows+=storageHeight/2;break;
    default:return makeError(domain::platform, ErrorCode::invalidArgument,"Invalid DMA-BUF format");
    }
    if(format!=PixelFormat::rgba8 && ((width|height|storageHeight)&1))
        return makeError(domain::platform, ErrorCode::invalidArgument,"YUV420 DMA-BUF requires even dimensions");
    if(strideBytes<row || strideBytes>131072 || sizeBytes<std::size_t(strideBytes)*rows)
        return makeError(domain::platform, ErrorCode::invalidArgument,"Truncated DMA-BUF storage");
    return success();
}

bool sameIdentity(const Image& a, const Image& b) noexcept {
    return a.lease && b.lease && a.lease.use_count()>0 && b.lease.use_count()>0 &&
        a.lease.get()==b.lease.get() &&
        !a.lease.owner_before(b.lease) && !b.lease.owner_before(a.lease) &&
        a.fd==b.fd && a.width==b.width && a.height==b.height &&
        a.strideBytes==b.strideBytes && a.storageHeight==b.storageHeight &&
        a.sizeBytes==b.sizeBytes && a.format==b.format &&
        a.storageWidth==b.storageWidth && a.cropLeft==b.cropLeft && a.cropTop==b.cropTop;
}

}  // namespace pano::interop::dmabuf
