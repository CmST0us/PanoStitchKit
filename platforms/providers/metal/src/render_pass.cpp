#include "pano/core/timeline.hpp"
#include "pano/core/profile.hpp"
#include "pano/platforms/metal/render_pass.hpp"

namespace pano::platforms::metal {

#if defined(__APPLE__)

Result<void*> makeColorRenderPass(const ObjcRuntime& runtime,
                                  std::span<void* const> colorTextures) {
    if (colorTextures.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "渲染通道没有 color attachment");
    }
    void* descriptorClass = runtime.objectClass("MTLRenderPassDescriptor");
    if (descriptorClass == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "Metal 运行期缺少 MTLRenderPassDescriptor");
    }
    void* descriptor = runtime.send<void*>(descriptorClass, "renderPassDescriptor");
    if (descriptor == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建渲染通道描述符");
    }
    void* attachments = runtime.send<void*>(descriptor, "colorAttachments");
    for (std::size_t index = 0; index < colorTextures.size(); ++index) {
        if (colorTextures[index] == nullptr) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "color attachment 为空");
        }
        void* attachment =
            runtime.send<void*>(attachments, "objectAtIndexedSubscript:", index);
        if (attachment == nullptr) {
            return makeError(domain::platform, ErrorCode::internalError,
                             "取不到 color attachment");
        }
        runtime.send<void>(attachment, "setTexture:", colorTextures[index]);
        runtime.send<void>(attachment, "setLoadAction:", kLoadActionDontCare);
        runtime.send<void>(attachment, "setStoreAction:", kStoreActionStore);
    }
    return descriptor;
}

Status commitAndWait(const ObjcRuntime& runtime, void* commandBuffer,
                     const char* label) {
    if (commandBuffer == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         std::string(label) + "：没有 command buffer");
    }
    TimelineScope timeline(label, Timeline::current(), reinterpret_cast<std::uintptr_t>(commandBuffer));
    ProfileScope profile(label);
    runtime.send<void>(commandBuffer, "commit");
    runtime.send<void>(commandBuffer, "waitUntilCompleted");
    if (ProfileScope::enabled() || Timeline::enabled()) {
        const double began = runtime.send<double>(commandBuffer, "GPUStartTime");
        const double ended = runtime.send<double>(commandBuffer, "GPUEndTime");
        if (began > 0 && ended >= began)
            Timeline::event("gpu.duration_us", Timeline::current(), reinterpret_cast<std::uintptr_t>(commandBuffer), static_cast<std::int64_t>((ended-began)*1e6));
        if (ProfileScope::enabled() && began > 0 && ended >= began)
            std::fprintf(stderr, "PANO_GPU\t%s\t%.6f\n", label, (ended - began) * 1000.0);
    }
    void* error = runtime.send<void*>(commandBuffer, "error");
    if (error != nullptr) {
        // GPU 侧的失败只能在这里发现。丢掉它的描述就只剩"结果不对"。
        return makeError(domain::platform, ErrorCode::deviceLost,
                         std::string(label) + " 执行失败：" +
                             errorDescription(runtime, error));
    }
    return success();
}

#else

Result<void*> makeColorRenderPass(const ObjcRuntime&, std::span<void* const>) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Status commitAndWait(const ObjcRuntime&, void*, const char*) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

}  // namespace pano::platforms::metal
