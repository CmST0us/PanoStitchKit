#include "pano/platforms/metal/transfer.hpp"

#include "pano/platforms/metal/objc_runtime.hpp"

namespace pano::platforms::metal {

#if defined(__APPLE__)

Status readBackRgba16Float(MetalContext& context, void* texture,
                           std::size_t width, std::size_t height,
                           std::span<std::uint16_t> destination,
                           std::size_t destinationRowStrideBytes) {
    if (texture == nullptr || width == 0U || height == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "读回需要非空纹理与非零尺寸");
    }
    const std::size_t rowBytes = width * 4U * sizeof(std::uint16_t);
    if (destinationRowStrideBytes < rowBytes ||
        destination.size_bytes() <
            destinationRowStrideBytes * (height - 1U) + rowBytes) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "读回的目标缓冲装不下这张纹理");
    }
    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    runtime.send<void>(texture, "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(destination.data()),
                       destinationRowStrideBytes, region2d(width, height),
                       std::size_t(0));
    return success();
}

#else

Status readBackRgba16Float(MetalContext&, void*, std::size_t, std::size_t,
                           std::span<std::uint16_t>, std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

}  // namespace pano::platforms::metal
