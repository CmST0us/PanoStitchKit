#include "pano/recipes/traditional/gles_blend.hpp"
#include "pano/core/profile.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/recipes/studio1211/multiband.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <mutex>

namespace pano::recipes::traditional {
namespace {
namespace g = platforms::gles;
namespace h = platforms::host;
namespace s = studio1211;
constexpr const char* shader = R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=8) in;
uniform highp sampler2D sourceA;
uniform highp sampler2D sourceB;
layout(rgba8,binding=0) writeonly uniform highp image2D outputImage;
layout(std430,binding=3) readonly buffer Bounds { ivec2 bounds[]; };
uniform uvec2 size;
uniform int bandStep;
const float kernel[25]=float[25](
.002969,.013306,.021938,.013306,.002969,
.013306,.059634,.098320,.059634,.013306,
.021938,.098320,.162103,.098320,.021938,
.013306,.059634,.098320,.059634,.013306,
.002969,.013306,.021938,.013306,.002969);
vec4 decode(uint p) {
 vec4 n=vec4(uvec4(p,p>>8,p>>16,p>>24)&uvec4(255));
 precise vec4 estimate=n*(1.0/255.0);
 precise vec4 residual=fma(-estimate,vec4(255.0),n);
 return fma(residual,vec4(1.0/255.0),estimate);
}
vec4 quantize(vec4 v) {
 // floor(x+0.5) double-rounds values immediately below a half-integer.
 // Compare the fraction instead, matching host round/lround for positive x.
 precise vec4 scaled=clamp(v,0.0,1.0)*255.0;
 vec4 base=floor(scaled);
 return base+step(vec4(0.5),scaled-base);
}
vec4 renormalize(vec4 v) {
 uvec4 q=uvec4(quantize(v));
 return decode(q.x|(q.y<<8)|(q.z<<16)|(q.w<<24));
}
float divide(float n,float d) {
 precise float q=n/d;
 precise float r=fma(-q,d,n);
 return fma(r,1.0/d,q);
}
float weight(float y,float begin,float end) {
 if(y<begin)return 0.0;
 if(y>end)return 1.0;
 return divide(clamp(y,begin,end)-begin,end-begin);
}
void main() {
 uvec2 p=gl_GlobalInvocationID.xy;
 if(any(greaterThanEqual(p,size)))return;
 vec4 l=vec4(0),r=vec4(0);
 for(int ky=-2;ky<=2;++ky)for(int kx=-2;kx<=2;++kx) {
  ivec2 q=clamp(ivec2(p)+ivec2(kx,ky),ivec2(0),ivec2(size)-1);
  l=fma(texelFetch(sourceA,q,0),vec4(kernel[(ky+2)*5+kx+2]),l);
  r=fma(texelFetch(sourceB,q,0),vec4(kernel[(ky+2)*5+kx+2]),r);
 }
 l=renormalize(l);r=renormalize(r);
 precise float height=float(size.y),last=float(size.y-1u),y=float(p.y);
 precise float il=float(bounds[p.x].x),ir=float(bounds[p.x].y);
 precise float delta=il-ir,halfFloor=floor(delta*0.5);
 precise float lm=(delta-min(halfFloor,110.0))*0.5;
 precise float hm=(delta-min(halfFloor,float(bandStep)))*0.5;
 precise float lb=clamp(ir+lm,0.0,last),le=clamp(il-lm,0.0,last);
 precise float hb=clamp(ir+hm,0.0,last),he=clamp(il-hm,0.0,last);
 if(!(le>lb))le=lb+1.0;
 if(!(he>hb))he=hb+1.0;
 float lw=weight(y,lb,le),hw=weight(y,hb,he);
 precise float center=height*0.5;
 precise float pole=divide(y<center?y:height-y,center);
 precise float scale=1.0+pole*0.5;
 precise vec4 hl=texelFetch(sourceA,ivec2(p),0)-l,hr=texelFetch(sourceB,ivec2(p),0)-r;
 precise vec4 low=fma(l,vec4(1.0-lw),r*lw);
 precise vec4 high=fma(hl,vec4(1.0-hw),hr*hw);
 uvec4 q=uvec4(quantize(fma(high,vec4(scale),low)));
 imageStore(outputImage,ivec2(p),vec4(q)/255.0);
}
)GLSL";

class GlesBlend final : public s::FlowSeamBlending {
    struct RestoreCurrent {
        const g::GlApi& api;
        g::GlesContext& context;
        g::EglDisplay display = nullptr;
        g::EglContext previous = nullptr;
        g::EglSurface draw = nullptr, read = nullptr;
        bool valid = false;
        RestoreCurrent(const g::GlApi& entry, g::GlesContext& owner)
            : api(entry), context(owner) {
            auto getDisplay =
                reinterpret_cast<g::EglDisplay (*)()>(api.procAddress("eglGetCurrentDisplay"));
            auto getContext =
                reinterpret_cast<g::EglContext (*)()>(api.procAddress("eglGetCurrentContext"));
            auto getSurface = reinterpret_cast<g::EglSurface (*)(g::EglInt)>(
                api.procAddress("eglGetCurrentSurface"));
            valid = getDisplay && getContext && getSurface;
            if (valid) {
                display = getDisplay();
                previous = getContext();
                draw = getSurface(0x3059);
                read = getSurface(0x305A);
            }
        }
        ~RestoreCurrent() {
            if (!valid)
                return;
            if (display)
                api.eglMakeCurrent(display, draw, read, previous);
            else if (context.display())
                api.eglMakeCurrent(context.display(), nullptr, nullptr, nullptr);
        }
    };
    // Keep EGL entry points alive while the owned context is destroyed and the
    // caller's context restored (context_.reset() unloads its own API table).
    g::GlApi entry_;
    g::GlesContext context_;
    std::unique_ptr<g::GlesResourceCache> cache_;
    std::mutex mutex_;
    g::GlUint program_ = 0;

  public:
    ~GlesBlend() override {
        if (context_.state() == g::ContextState::ready) {
            RestoreCurrent restore{entry_, context_};
            (void)context_.makeCurrent();
            cache_.reset();
            context_.reset();
        }
    }
    Status initialize() {
        if (auto ok = entry_.load(); !ok)
            return ok;
        RestoreCurrent restore{entry_, context_};
        if (!restore.valid)
            return makeError(domain::platform, ErrorCode::unsupported,
                             "EGL current-context queries unavailable");
        if (auto ok = context_.initialize(); !ok)
            return ok;
        if (context_.deviceInfo().softwareRasterizer ||
            std::endian::native != std::endian::little)
            return makeError(domain::platform, ErrorCode::unsupported,
                             "GLES multiband needs little-endian hardware GLES");
        auto program = context_.computeProgram("traditional.multiband", shader);
        if (!program)
            return std::move(program).error();
        program_ = program.value();
        cache_ = std::make_unique<g::GlesResourceCache>(context_.api());
        return success();
    }
    Result<h::ImageBuffer> multiband(h::ImageSpan a, h::ImageSpan b,
                                     const h::WarpedMaskBoundaries& bounds,
                                     std::int32_t step) override {
        if (auto ok = a.validate(); !ok)
            return std::move(ok).error();
        if (auto ok = b.validate(); !ok)
            return std::move(ok).error();
        const auto& d = a.descriptor;
        if (d.width != b.descriptor.width || d.height != b.descriptor.height ||
            d.channels != b.descriptor.channels || d.sample != SampleType::unorm8 ||
            b.descriptor.sample != SampleType::unorm8 ||
            (d.channels != ChannelOrder::rgba && d.channels != ChannelOrder::bgra) ||
            d.width > 16384 || d.height > 4096 || step <= 0 ||
            bounds.firstImageLastValidRow.size() != d.width ||
            bounds.secondImageFirstValidRow.size() != d.width)
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "Invalid GLES multiband inputs");
        std::lock_guard lock(mutex_);
        RestoreCurrent restore{context_.api(), context_};
        if (auto ok = context_.makeCurrent(); !ok)
            return std::move(ok).error();
        ProfileScope profile{"PISFlowAB GLES multiband"};
        const auto& gl = context_.api();
        const std::size_t bytes = std::size_t(d.width) * d.height * 4;
        if (d.width > context_.deviceInfo().maxTextureSize ||
            d.height > context_.deviceInfo().maxTextureSize)
            return makeError(domain::platform, ErrorCode::unsupported,
                             "GLES multiband texture limit");
        std::vector<std::uint8_t> packed;
        std::array<g::GlUint, 2> textures{};
        ProfileScope uploadProfile{"PISFlowAB GLES upload"};
        for (unsigned eye = 0; eye < 2; ++eye) {
            const auto& input = eye ? b : a;
            const std::uint8_t* source = input.data;
            if (input.rowStride != std::size_t(d.width) * 4) {
                packed.resize(bytes);
                for (unsigned y = 0; y < d.height; ++y)
                    std::memcpy(packed.data() + std::size_t(y) * d.width * 4, input.row(y),
                                std::size_t(d.width) * 4);
                source = packed.data();
            }
            const auto slot = eye ? "lower" : "upper";
            auto texture = cache_->texture(slot, {g::kGlRgba8, d.width, d.height, false});
            if (!texture)
                return std::move(texture).error();
            textures[eye] = texture.value().object;
            gl.glBindTexture(g::kGlTexture2d, textures[eye]);
            gl.glPixelStorei(g::kGlUnpackAlignment, 1);
            gl.glTexSubImage2D(g::kGlTexture2d, 0, 0, 0, d.width, d.height, g::kGlRgba,
                               g::kGlUnsignedByte, source);
        }
        auto out = cache_->texture("out", {g::kGlRgba8, d.width, d.height, false});
        if (!out)
            return std::move(out).error();
        std::vector<std::array<std::int32_t, 2>> columns(d.width);
        for (unsigned x = 0; x < d.width; ++x)
            columns[x] = {bounds.firstImageLastValidRow[x],
                          bounds.secondImageFirstValidRow[x]};
        const auto columnBytes = columns.size() * sizeof(columns[0]);
        if (auto ok = cache_->uploadBuffer("bounds", g::kGlShaderStorageBuffer, columns.data(),
                                           columnBytes);
            !ok)
            return std::move(ok).error();
        auto columnBuffer = cache_->buffer("bounds", g::kGlShaderStorageBuffer, columnBytes);
        if (!columnBuffer)
            return std::move(columnBuffer).error();
        uploadProfile.finish();
        ProfileScope dispatchProfile{"PISFlowAB GLES dispatch"};
        gl.glUseProgram(program_);
        gl.glBindImageTexture(0, out.value().object, 0, 0, 0, g::kGlWriteOnly, g::kGlRgba8);
        for (unsigned i = 0; i < 2; ++i) {
            gl.glActiveTexture(g::kGlTexture0 + i);
            gl.glBindTexture(g::kGlTexture2d, textures[i]);
            gl.glUniform1i(gl.glGetUniformLocation(program_, i ? "sourceB" : "sourceA"), i);
        }
        gl.glBindBufferBase(g::kGlShaderStorageBuffer, 3, columnBuffer.value());
        gl.glUniform2ui(gl.glGetUniformLocation(program_, "size"), d.width, d.height);
        gl.glUniform1i(gl.glGetUniformLocation(program_, "bandStep"), step);
        gl.glDispatchCompute((d.width + 15) / 16, (d.height + 7) / 8, 1);
        gl.glMemoryBarrier(g::kGlShaderImageAccessBarrierBit | g::kGlFramebufferBarrierBit);
        if (gl.glGetError() != g::kGlNoError)
            return makeError(domain::platform, ErrorCode::internalError,
                             "GLES multiband dispatch failed");
        dispatchProfile.finish();
        ProfileScope readProfile{"PISFlowAB GLES readback wait"};
        auto output = h::ImageBuffer::allocate(d);
        if (!output)
            return std::move(output).error();
        auto framebuffer = cache_->framebuffer("read");
        if (!framebuffer)
            return std::move(framebuffer).error();
        gl.glBindFramebuffer(g::kGlFramebuffer, framebuffer.value());
        gl.glFramebufferTexture2D(g::kGlFramebuffer, g::kGlColorAttachment0, g::kGlTexture2d,
                                  out.value().object, 0);
        if (gl.glCheckFramebufferStatus(g::kGlFramebuffer) != g::kGlFramebufferComplete)
            return makeError(domain::platform, ErrorCode::internalError,
                             "GLES multiband framebuffer incomplete");
        gl.glPixelStorei(g::kGlPackAlignment, 1);
        gl.glReadPixels(0, 0, d.width, d.height, g::kGlRgba, g::kGlUnsignedByte,
                        output.value().pixels.data());
        readProfile.finish();
        if (gl.glGetError() != g::kGlNoError)
            return makeError(domain::platform, ErrorCode::internalError,
                             "GLES multiband readback failed");
        return std::move(output).value();
    }
    Result<s::FlowSeamComposition> compose(h::ImageSpan a, h::ImageSpan b,
                                           const s::ExposureGainField* gains, float threshold,
                                           std::int32_t step) override {
        std::optional<s::CompensatedPair> corrected;
        if (gains) {
            auto result = s::applyExposureCompensation(a, b, *gains);
            if (!result)
                return std::move(result).error();
            corrected = std::move(result).value();
            a = corrected->upper.span();
            b = corrected->lower.span();
        }
        auto bounds = s::updateWarpedMaskBoundaries(a, b, threshold);
        if (!bounds)
            return std::move(bounds).error();
        auto image = multiband(a, b, bounds.value(), step);
        if (!image)
            return std::move(image).error();
        return s::FlowSeamComposition{std::move(image).value(), std::move(bounds).value()};
    }
};
} // namespace
Result<std::shared_ptr<studio1211::FlowSeamBlending>> makeGlesFlowSeamBlending() {
    auto helper = std::make_shared<GlesBlend>();
    if (auto ok = helper->initialize(); !ok)
        return std::move(ok).error();
    return std::static_pointer_cast<s::FlowSeamBlending>(helper);
}
} // namespace pano::recipes::traditional
