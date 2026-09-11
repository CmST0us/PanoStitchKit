#include "pano/platforms/gles/kernels/ai_resample.hpp"

#include <cmath>
#include <utility>

#include "pano/platforms/gles/transfer.hpp"

namespace pano::platforms::gles::kernels {
namespace {

// 源码逐字取自旧实现 dispatchAiResample 里的那段，不重打。native 路径靠在
// 第一行之后插一个 #define 切换——与旧实现同样的做法，因为两条路径除了采样
// 函数之外完全一样，拆成两份源码反而容易漂移。
constexpr const char* kAiResampleShader = R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D source_image;
uniform int gaussian;
uniform int source_flipped;
uniform vec2 crop_y;
layout(rgba8,binding=0) writeonly uniform highp image2D target_image;
const float weights[25]=float[25](
0.0144195556640625,0.0280914306640625,0.035064697265625,0.0280914306640625,0.0144195556640625,
0.0280914306640625,0.0546875,0.06829833984375,0.0546875,0.0280914306640625,
0.035064697265625,0.06829833984375,0.0853271484375,0.06829833984375,0.035064697265625,
0.0280914306640625,0.0546875,0.06829833984375,0.0546875,0.0280914306640625,
0.0144195556640625,0.0280914306640625,0.035064697265625,0.0280914306640625,0.0144195556640625);
vec4 sampleFixed(vec2 uv){
    if(crop_y.x!=0.0 || crop_y.y!=1.0){
        float radius=0.5/float(textureSize(source_image,0).y);
        uv.y=clamp(crop_y.x+uv.y*crop_y.y,crop_y.x+radius,crop_y.x+crop_y.y-radius);
    }
    if(source_flipped!=0)uv.y=1.0-uv.y;
#ifdef NATIVE_SAMPLING
    return texture(source_image,uv);
#else
    ivec2 size=textureSize(source_image,0);
    precise vec2 position=uv*vec2(size)-0.5;
    ivec2 low=ivec2(floor(position));
    uvec2 f=uvec2(floor((position-vec2(low))*256.0+0.5));
    ivec2 hi=low+1;
    ivec2 a=clamp(low,ivec2(0),size-1),b=clamp(hi,ivec2(0),size-1);
    uvec4 tl=uvec4(round(texelFetch(source_image,a,0)*255.0));
    uvec4 tr=uvec4(round(texelFetch(source_image,ivec2(b.x,a.y),0)*255.0));
    uvec4 bl=uvec4(round(texelFetch(source_image,ivec2(a.x,b.y),0)*255.0));
    uvec4 br=uvec4(round(texelFetch(source_image,b,0)*255.0));
    uvec4 sum=(tl*(256u-f.x)+tr*f.x)*(256u-f.y)+(bl*(256u-f.x)+br*f.x)*f.y;
    // Sample result has four fractional bits in byte units, ties upward.
    vec4 numerator=vec4((sum+2048u)>>12u);
    precise vec4 estimate=numerator*(1.0/4080.0);
    precise vec4 remainder=fma(-estimate,vec4(4080.0),numerator);
    precise vec4 normalized=fma(remainder,vec4(1.0/4080.0),estimate);
    return normalized;
#endif
}
void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy),size=imageSize(target_image);
    if(any(greaterThanEqual(at,size)))return;
    vec2 uv=(vec2(at)+0.5)/vec2(size);
    vec4 value=sampleFixed(uv);
    if(gaussian==0){value=vec4(unpackHalf2x16(packHalf2x16(value.xy)),unpackHalf2x16(packHalf2x16(value.zw)));}
    else {
        vec3 sum=vec3(0.0);vec2 input_size=vec2(textureSize(source_image,0));
        for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x){
            vec2 p=vec2(x,y)/input_size+uv;
            sum=fma(sampleFixed(p).rgb,vec3(weights[(y+2)*5+x+2]),sum);
        }
        value.rgb=sum;
    }
    // Resolve UNORM8 midpoint decisions before imageStore: multiplying in
    // float32 alone loses which side of a byte midpoint the source float lies.
    precise vec4 scaled=value*255.0;
    precise vec4 residual=fma(value,vec4(255.0),-scaled);
    vec4 base=floor(scaled),fraction=scaled-base;
    for(int c=0;c<4;++c){
        if(fraction[c]>0.5 || (fraction[c]==0.5 && (residual[c]>0.0 || (residual[c]==0.0 && mod(base[c],2.0)!=0.0))))base[c]+=1.0;
    }
    imageStore(target_image,ivec2(at.x,size.y-1-at.y),base/255.0);
}
)GLSL";

}  // namespace

std::string resampleShaderSource(ResampleSampling sampling) {
    std::string code = kAiResampleShader;
    if (sampling == ResampleSampling::native) {
        // 插在 #version 之后：GLSL 要求 #version 必须是第一条非注释指令。
        code.insert(code.find('\n') + 1, "#define NATIVE_SAMPLING\n");
    }
    return code;
}

Status ResampleOptions::validate() const {
    if (!std::isfinite(cropOffset) || !std::isfinite(cropScale)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "AI 重采样的纵向裁剪含非有限值");
    }
    // scale 为零会把整张图压成一行；负值会让 uv 反向且落在纹理外。
    if (cropScale <= 0.0F || cropOffset < 0.0F || cropOffset + cropScale > 1.0F) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "AI 重采样的纵向裁剪必须落在 [0,1] 内且宽度为正");
    }
    return {};
}

Result<GlUint> encodeAiResample(GlesContext& context, GlesResourceCache& cache,
                                GlUint sourceTexture, std::size_t width,
                                std::size_t height, const ResampleOptions& options,
                                const std::string& slot) {
    if (sourceTexture == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "AI 重采样缺少输入纹理");
    }
    if (width == 0 || height == 0 || width > 16384 || height > 16384) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "AI 重采样的输出尺寸不合法");
    }
    if (Status ok = options.validate(); !ok) return std::move(ok).error();
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    // 两条采样路径各自一个 program：源码不同，名字也必须不同，否则 program
    // 缓存会因为"同名不同源"而拒绝——那正是它该做的。
    const std::string programName =
        options.sampling == ResampleSampling::native ? "ai_resample.native"
                                                     : "ai_resample.fixed";
    const std::string code = resampleShaderSource(options.sampling);
    auto program = context.computeProgram(programName, code.c_str());
    if (!program) return std::move(program).error();

    auto target = cache.texture(slot, TextureDescriptor{kGlRgba8, width, height,
                                                        false});
    if (!target) return std::move(target).error();

    const GlApi& api = context.api();
    api.glUseProgram(program.value());
    api.glActiveTexture(kGlTexture0);
    api.glBindTexture(kGlTexture2d, sourceTexture);
    // 输入必须线性过滤：定点路径自己 texelFetch，但 native 路径靠驱动采样。
    api.glTexParameteri(kGlTexture2d, kGlTextureMinFilter, kGlLinear);
    api.glTexParameteri(kGlTexture2d, kGlTextureMagFilter, kGlLinear);
    const auto uniform = [&](const char* name) {
        return api.glGetUniformLocation(program.value(), name);
    };
    api.glUniform1i(uniform("source_image"), 0);
    api.glUniform1i(uniform("source_flipped"), options.sourceFlipped ? 1 : 0);
    api.glUniform2f(uniform("crop_y"), options.cropOffset, options.cropScale);
    api.glUniform1i(uniform("gaussian"),
                    options.filter == ResampleFilter::gaussianSigma15 ? 1 : 0);
    api.glBindImageTexture(0, target.value().object, 0, kGlFalse, 0, kGlWriteOnly,
                           kGlRgba8);
    api.glDispatchCompute(static_cast<GlUint>((width + 15U) / 16U),
                          static_cast<GlUint>((height + 15U) / 16U), 1U);
    api.glMemoryBarrier(kGlShaderImageAccessBarrierBit | kGlFramebufferBarrierBit |
                        kGlTextureFetchBarrierBit);
    if (Status ok = checkGlError(api, "AI 重采样派发"); !ok) {
        return std::move(ok).error();
    }
    return target.value().object;
}

Status aiResample(GlesContext& context, GlesResourceCache& cache,
                  std::span<const std::uint8_t> source, std::size_t sourceWidth,
                  std::size_t sourceHeight, std::size_t sourceRowStride,
                  std::size_t width, std::size_t height,
                  const ResampleOptions& options,
                  std::span<std::uint8_t> destination,
                  std::size_t destinationRowStride) {
    if (Status current = context.makeCurrent(); !current) return current;
    const GlApi& api = context.api();
    auto texture = uploadBgra8(api, cache, "ai_resample.input", source, sourceWidth,
                               sourceHeight, sourceRowStride);
    if (!texture) return std::move(texture).error();
    auto target = encodeAiResample(context, cache, texture.value(), width, height,
                                   options, "ai_resample.output");
    if (!target) return std::move(target).error();
    auto framebuffer = cache.framebuffer("ai_resample.readback");
    if (!framebuffer) return std::move(framebuffer).error();
    // 翻**两次**：着色器在 imageStore 里按 `size.y-1-y` 写（模型输入的行序与
    // 光栅方向相反），读回时 GL 的 framebuffer 首行又在底部。两次翻转合起来
    // 才回到自上而下。只翻一次会得到一张上下颠倒的图，而那在棋盘图案上看着
    // "差不多"——所以这条必须靠逐位对照钉住，不能靠眼睛。
    return readBackBgra8(api, framebuffer.value(), target.value(), width, height,
                         true, destination, destinationRowStride);
}

}  // namespace pano::platforms::gles::kernels
