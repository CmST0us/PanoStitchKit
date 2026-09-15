#include "pano/platforms/metal/compute_pass.hpp"

#include <algorithm>

namespace pano::platforms::metal {

#if defined(__APPLE__)

Status encodeCompute(const ObjcRuntime& runtime, void* commandBuffer,
                     const ComputeDispatch& dispatch) {
    if (commandBuffer == nullptr || dispatch.pipeline == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "compute dispatch 需要 command buffer 与 pipeline");
    }
    if (dispatch.width == 0U || dispatch.height == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "compute dispatch 的派发尺寸为零");
    }
    void* encoder = runtime.send<void*>(commandBuffer, "computeCommandEncoder");
    if (encoder == nullptr) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 compute encoder");
    }
    runtime.send<void>(encoder, "setComputePipelineState:", dispatch.pipeline);
    for (std::size_t index = 0; index < dispatch.textures.size(); ++index) {
        runtime.send<void>(encoder, "setTexture:atIndex:", dispatch.textures[index],
                           index);
    }
    if (dispatch.constants != nullptr && dispatch.constantsSize != 0U) {
        runtime.send<void>(encoder, "setBytes:length:atIndex:", dispatch.constants,
                           dispatch.constantsSize, std::size_t(0));
    }

    for (std::size_t i = 0; i < dispatch.buffers.size(); ++i) {
        runtime.send<void>(encoder, "setBuffer:offset:atIndex:", dispatch.buffers[i],
                           std::size_t(0), i + 1U);
    }

    // Keep full SIMD rows, but do not equate the pipeline's legal maximum
    // with its best scheduling granularity. Bound independent pixel kernels to
    // 256 threads while respecting each pipeline's smaller hardware limit.
    const auto maximum =
        runtime.send<std::size_t>(dispatch.pipeline, "maxTotalThreadsPerThreadgroup");
    const auto executionWidth =
        runtime.send<std::size_t>(dispatch.pipeline, "threadExecutionWidth");
    const std::size_t groupWidth = std::max<std::size_t>(1U, executionWidth);
    const std::size_t groupHeight =
        std::max<std::size_t>(1U, std::min<std::size_t>(256U, std::max<std::size_t>(1U, maximum)) / groupWidth);
    const MtlSize threadsPerGroup{groupWidth, groupHeight, 1U};
    const MtlSize grid{dispatch.width, dispatch.height, 1U};
    runtime.send<void>(encoder, "dispatchThreads:threadsPerThreadgroup:", grid,
                       threadsPerGroup);
    runtime.send<void>(encoder, "endEncoding");
    return success();
}

#else

Status encodeCompute(const ObjcRuntime&, void*, const ComputeDispatch&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

}  // namespace pano::platforms::metal
