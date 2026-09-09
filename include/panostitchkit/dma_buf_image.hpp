#pragma once
#include "panostitchkit/status.hpp"
#include <cstdint>
#include <memory>
namespace panostitchkit {
enum class DmaBufPixelFormat { rgba8, nv12, nv15, afbc_yuv420_10bit };
// Completion returned by explicit asynchronous GPU submissions. wait() is
// thread-safe and needs no GPU context. Its last owner waits before releasing
// frame leases. Consumers must wait successfully before reading/recycling the
// output or reusing the input allocations; retaining this object alone does
// not order another device's accesses.
class DmaBufCompletion {
public:
    virtual ~DmaBufCompletion() = default;
    virtual Status wait() const = 0;
};
// Single DMA-BUF. NV15 packs four 10-bit components into five bytes. AFBC uses
// DRM YU10 with sparse 16x16 blocks (modifier 0x0800000000000041), one plane at
// offset zero, and an EGL pitch of stride_bytes*3/2. It is not linear NV15.
// The lease keeps the allocator/decoder buffer alive; fd is borrowed. A caller
// must finish all device work before modifying/recycling the same allocation.
struct DmaBufImage {
    int fd=-1;
    std::uint32_t width=0,height=0,stride_bytes=0,storage_height=0;
    std::size_t size_bytes=0;
    DmaBufPixelFormat format=DmaBufPixelFormat::rgba8;
    std::shared_ptr<void> lease;
    // AFBC only: aligned storage width and visible rectangle origin in pixels.
    // stride_bytes is the MPP luma-equivalent byte stride, storage_width*10/8.
    // Linear formats require these fields to remain zero.
    std::uint32_t storage_width=0,crop_left=0,crop_top=0;
    Status validate() const {
        if(fd<0 || !lease || lease.use_count()==0 || !width || !height || width>16384 || height>16384 || storage_height<height || storage_height>32768)
            return Status::error(ErrorCode::invalid_argument,"Invalid DMA-BUF image lease/geometry");
        if(format==DmaBufPixelFormat::afbc_yuv420_10bit) {
            if(storage_width<width || storage_width>32768 ||
               ((storage_width|storage_height)&15) || ((width|height|crop_left|crop_top)&1) ||
               crop_left>storage_width-width || crop_top>storage_height-height ||
               stride_bytes!=std::size_t(storage_width)*10/8)
                return Status::error(ErrorCode::invalid_argument,"Invalid sparse 16x16 AFBC geometry/crop");
            // Sparse 15-bpp YUV420: 16-byte header and a 480-byte body rounded
            // to 128 bytes per block; the complete header is 64-byte aligned.
            const auto blocks=std::size_t(storage_width/16)*(storage_height/16);
            const auto minimum=((blocks*16+63)&~std::size_t(63))+blocks*512;
            if(size_bytes<minimum)
                return Status::error(ErrorCode::invalid_argument,"Truncated sparse AFBC storage");
            return Status::success();
        }
        if(storage_width || crop_left || crop_top)
            return Status::error(ErrorCode::invalid_argument,"Linear DMA-BUF cannot carry AFBC crop metadata");
        std::size_t row=0,rows=storage_height;
        switch(format) {
        case DmaBufPixelFormat::rgba8: row=std::size_t(width)*4;break;
        case DmaBufPixelFormat::nv12: row=width;rows+=storage_height/2;break;
        case DmaBufPixelFormat::nv15: row=(std::size_t(width)*10+7)/8;rows+=storage_height/2;break;
        default:return Status::error(ErrorCode::invalid_argument,"Invalid DMA-BUF format");
        }
        if(format!=DmaBufPixelFormat::rgba8 && ((width|height|storage_height)&1))
            return Status::error(ErrorCode::invalid_argument,"YUV420 DMA-BUF requires even dimensions");
        if(stride_bytes<row || stride_bytes>131072 || size_bytes<std::size_t(stride_bytes)*rows)
            return Status::error(ErrorCode::invalid_argument,"Truncated DMA-BUF storage");
        return Status::success();
    }
};
} // namespace panostitchkit
