#include "pano/platforms/gles/kernels/rgba8.hpp"
#include "pano/platforms/gles/transfer.hpp"

namespace pano::platforms::gles::kernels {
Status encodeRgba8Into(GlesContext& context, GlUint source, GlUint target,
                      std::uint32_t width, std::uint32_t height) {
    if (!source || !target || source == target || !width || !height || width > 16384 || height > 16384)
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid RGBA8 quantization target");
    if (auto ok = context.makeCurrent(); !ok) return ok;
    static constexpr const char* shader = R"GLSL(#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(local_size_x=16, local_size_y=16) in;
uniform sampler2D source_image;
uniform uvec2 size;
layout(rgba8, binding=0) writeonly uniform highp image2D target_image;
void main() {
    uvec2 p=gl_GlobalInvocationID.xy;
    if(any(greaterThanEqual(p,size))) return;
    vec4 v=texelFetch(source_image,ivec2(p),0);
    for(int c=0;c<4;++c) if(isnan(v[c])) v[c]=0.0;
    v=roundEven(clamp(v,0.0,1.0)*255.0)/255.0;
    imageStore(target_image,ivec2(p),v);
}
)GLSL";
    auto program = context.computeProgram("rgba8.quantize", shader);
    if (!program) return program.error();
    const auto& api = context.api();
    api.glUseProgram(program.value());
    api.glActiveTexture(kGlTexture0);
    api.glBindTexture(kGlTexture2d, source);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "source_image"), 0);
    api.glUniform2ui(api.glGetUniformLocation(program.value(), "size"), width, height);
    api.glBindImageTexture(0, target, 0, kGlFalse, 0, kGlWriteOnly, kGlRgba8);
    if (auto ok = checkGlError(api, "RGBA8 target binding"); !ok) return ok;
    api.glDispatchCompute((width + 15) / 16, (height + 15) / 16, 1);
    api.glMemoryBarrier(kGlShaderImageAccessBarrierBit | kGlTextureFetchBarrierBit);
    return checkGlError(api, "RGBA8 quantization");
}
}
