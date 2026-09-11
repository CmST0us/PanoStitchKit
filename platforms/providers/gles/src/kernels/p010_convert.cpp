#include "pano/platforms/gles/kernels/p010_convert.hpp"

#include <cstring>
#include <utility>
#include <vector>

#include "pano/contracts/bt709.hpp"
#include "pano/platforms/gles/transfer.hpp"

namespace pano::platforms::gles::kernels {
namespace {

constexpr const char* kProgramName = "p010.bt709";

// 源码逐字取自旧实现的 kP010Compute，不重打。
constexpr const char* kP010Compute = R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp usampler2D y_texture;
uniform highp usampler2D uv_texture;
layout(rgba16f,binding=0) writeonly uniform highp image2D destination;
layout(std430,binding=3) readonly buffer Parameters {
 vec4 ycbcr_to_r;vec4 ycbcr_to_g;vec4 ycbcr_to_b;
 vec4 rgb_to_y;vec4 rgb_to_cb;vec4 rgb_to_cr;
 vec4 decode_code;vec4 encode_code;vec4 code_limits;uvec4 storage;
};
float dot3(vec3 a,vec3 b){return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x));}
void main(){
 ivec2 p=ivec2(gl_GlobalInvocationID.xy);
 if(any(greaterThanEqual(p,imageSize(destination))))return;
 uint y=(texelFetch(y_texture,p,0).r>>storage.x)&storage.y;
 uvec2 uv=(texelFetch(uv_texture,p/2,0).rg>>storage.x)&uvec2(storage.y);
 vec3 v=vec3((clamp(float(y),code_limits.x,code_limits.y)-decode_code.x)*decode_code.y,
 (clamp(float(uv.x),code_limits.z,code_limits.w)-decode_code.z)*decode_code.w,
 (clamp(float(uv.y),code_limits.z,code_limits.w)-decode_code.z)*decode_code.w);
 vec3 rgb=clamp(vec3(dot3(ycbcr_to_r.xyz,v),dot3(ycbcr_to_g.xyz,v),dot3(ycbcr_to_b.xyz,v)),0.0,1.0);
 imageStore(destination,p,vec4(rgb,1.0));
}
)GLSL";

// 把一个 plane 上传到整数纹理。bytesPerTexel 是**纹理**一个 texel 的字节数：
// luma 是 R16UI（2），chroma 是 RG16UI（4）。
Status uploadPlane(const GlApi& api, GlUint texture, const ConstPlaneView& plane,
                   std::size_t width, std::size_t height,
                   std::size_t bytesPerTexel, GlEnum format) {
    const void* source = plane.data.data();
    std::size_t stride = plane.rowStrideBytes;
    std::vector<std::uint8_t> packed;
    // GL_UNPACK_ROW_LENGTH 以像素计。跨度不是 texel 大小的整数倍时换算不出
    // 整数行长，只能先打包成紧密布局。
    if (stride % bytesPerTexel != 0) {
        packed.resize(width * height * bytesPerTexel);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(plane.data.data());
        for (std::size_t row = 0; row < height; ++row) {
            std::memcpy(packed.data() + row * width * bytesPerTexel,
                        bytes + row * stride, width * bytesPerTexel);
        }
        source = packed.data();
        stride = width * bytesPerTexel;
    }
    api.glBindTexture(kGlTexture2d, texture);
    api.glPixelStorei(kGlUnpackAlignment, 1);
    api.glPixelStorei(kGlUnpackRowLength,
                      static_cast<GlInt>(stride / bytesPerTexel));
    api.glTexSubImage2D(kGlTexture2d, 0, 0, 0, static_cast<GlSizei>(width),
                        static_cast<GlSizei>(height), format, kGlUnsignedShort,
                        source);
    // 恢复默认，否则后面任何一次上传都会沿用这个行长。
    api.glPixelStorei(kGlUnpackRowLength, 0);
    return checkGlError(api, "P010 plane 上传");
}

}  // namespace

Result<GlUint> uploadP010(GlesContext& context, GlesResourceCache& cache,
                          const std::string& slot, const ConstP010Image& input) {
    if (Status valid = input.validate(); !valid) return std::move(valid).error();
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    auto program = context.computeProgram(kProgramName, kP010Compute);
    if (!program) return std::move(program).error();

    const std::size_t width = input.width;
    const std::size_t height = input.height;
    auto luma = cache.texture(slot + ".y",
                              TextureDescriptor{kGlR16ui, width, height, false});
    if (!luma) return std::move(luma).error();
    auto chroma = cache.texture(
        slot + ".uv", TextureDescriptor{kGlRg16ui, width / 2, height / 2, false});
    if (!chroma) return std::move(chroma).error();
    auto output = cache.texture(slot + ".rgb",
                                TextureDescriptor{kGlRgba16f, width, height, true});
    if (!output) return std::move(output).error();

    const GlApi& api = context.api();
    if (Status ok = uploadPlane(api, luma.value().object, input.luma, width, height,
                                2U, kGlRedInteger);
        !ok) {
        return std::move(ok).error();
    }
    // chroma 是交错 CbCr：每行 width 个 uint16，作为 RG16UI 就是 width/2 个
    // texel，每个 texel 4 字节。
    if (Status ok = uploadPlane(api, chroma.value().object, input.chroma, width / 2,
                                height / 2, 4U, kGlRgInteger);
        !ok) {
        return std::move(ok).error();
    }

    // 参数块按容量复用，取值与 CPU 路径同一份。
    const Bt709LimitedParameters& parameters = bt709LimitedParameters();
    if (Status ok = cache.uploadBuffer(slot + ".parameters", kGlShaderStorageBuffer,
                                       &parameters, sizeof(parameters));
        !ok) {
        return std::move(ok).error();
    }
    auto buffer = cache.buffer(slot + ".parameters", kGlShaderStorageBuffer,
                               sizeof(parameters));
    if (!buffer) return std::move(buffer).error();

    api.glUseProgram(program.value());
    api.glUniform1i(api.glGetUniformLocation(program.value(), "y_texture"), 0);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "uv_texture"), 1);
    api.glBindBufferBase(kGlShaderStorageBuffer, 3, buffer.value());
    api.glActiveTexture(kGlTexture0);
    api.glBindTexture(kGlTexture2d, luma.value().object);
    api.glActiveTexture(kGlTexture0 + 1U);
    api.glBindTexture(kGlTexture2d, chroma.value().object);
    api.glBindImageTexture(0, output.value().object, 0, kGlFalse, 0, kGlWriteOnly,
                           kGlRgba16f);
    api.glDispatchCompute(static_cast<GlUint>((width + 15U) / 16U),
                          static_cast<GlUint>((height + 15U) / 16U), 1U);
    api.glMemoryBarrier(kGlShaderImageAccessBarrierBit | kGlTextureFetchBarrierBit |
                        kGlFramebufferBarrierBit);
    if (Status ok = checkGlError(api, "P010 转换"); !ok) {
        return std::move(ok).error();
    }
    return output.value().object;
}

Result<Rgba16FloatBuffer> convertP010(GlesContext& context,
                                     GlesResourceCache& cache,
                                     const ConstP010Image& input) {
    auto texture = uploadP010(context, cache, "p010.reference", input);
    if (!texture) return std::move(texture).error();
    auto framebuffer = cache.framebuffer("p010.reference.readback");
    if (!framebuffer) return std::move(framebuffer).error();
    // compute 写出的纹理首行在顶部，不翻转。
    return readBackRgba16Float(context.api(), framebuffer.value(), texture.value(),
                               input.width, input.height, false);
}

}  // namespace pano::platforms::gles::kernels
