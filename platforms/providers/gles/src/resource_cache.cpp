#include "pano/platforms/gles/resource_cache.hpp"

#include <algorithm>
#include <unordered_map>
#include <vector>
#include <utility>

namespace pano::platforms::gles {

struct GlesResourceCache::State {
    const GlApi* api = nullptr;

    struct TextureEntry {
        GlUint object = 0;
        TextureDescriptor descriptor;
        std::uint64_t generation = 0;
    };
    struct BufferEntry {
        GlUint object = 0;
        std::size_t capacity = 0;
    };

    std::unordered_map<std::string, TextureEntry> textures;
    // 遮罩槽的内容快照：上一次上传的样本，以及当时那张纹理的世代号。
    struct MaskContent {
        std::vector<std::uint8_t> samples;
        std::uint64_t generation = 0;
    };
    std::unordered_map<std::string, MaskContent> maskContents;
    std::size_t maskUploads = 0;
    std::unordered_map<std::string, GlUint> framebuffers;
    std::unordered_map<std::string, BufferEntry> buffers;

    void release() noexcept {
        if (api == nullptr || !api->loaded()) {
            textures.clear();
            framebuffers.clear();
            buffers.clear();
            maskContents.clear();
            return;
        }
        for (const auto& entry : textures) {
            if (entry.second.object != 0) api->glDeleteTextures(1, &entry.second.object);
        }
        for (const auto& entry : framebuffers) {
            if (entry.second != 0) api->glDeleteFramebuffers(1, &entry.second);
        }
        for (const auto& entry : buffers) {
            if (entry.second.object != 0) api->glDeleteBuffers(1, &entry.second.object);
        }
        textures.clear();
        framebuffers.clear();
        buffers.clear();
        maskContents.clear();
    }
};

GlesResourceCache::GlesResourceCache(const GlApi& api) noexcept
    : state_(std::make_unique<State>()) {
    state_->api = &api;
}

GlesResourceCache::~GlesResourceCache() {
    if (state_ != nullptr) state_->release();
}

GlesResourceCache::GlesResourceCache(GlesResourceCache&&) noexcept = default;
GlesResourceCache& GlesResourceCache::operator=(GlesResourceCache&&) noexcept = default;

void GlesResourceCache::clear() noexcept { state_->release(); }

std::size_t GlesResourceCache::textureCount() const noexcept {
    return state_->textures.size();
}
std::size_t GlesResourceCache::maskUploadCount() const noexcept {
    return state_->maskUploads;
}
std::size_t GlesResourceCache::framebufferCount() const noexcept {
    return state_->framebuffers.size();
}
std::size_t GlesResourceCache::bufferCount() const noexcept {
    return state_->buffers.size();
}

Result<TextureLease> GlesResourceCache::texture(
    const std::string& slot, const TextureDescriptor& descriptor) {
    const GlApi& api = *state_->api;
    if (!api.loaded()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表尚未加载");
    }
    if (descriptor.width == 0 || descriptor.height == 0 ||
        descriptor.internalFormat == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "纹理 " + slot + " 的描述符为空");
    }

    auto& entry = state_->textures[slot];
    // 描述符必须**完全一致**才复用。glTexStorage2D 建立的是不可变存储，
    // 尺寸和格式都改不了；更大的纹理也不能当小纹理用，采样坐标会错。
    if (entry.object != 0 && entry.descriptor == descriptor) {
        return TextureLease{entry.object, entry.generation, false};
    }
    if (entry.object != 0) {
        api.glDeleteTextures(1, &entry.object);
        entry.object = 0;
    }

    GlUint object = 0;
    api.glGenTextures(1, &object);
    if (object == 0) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建纹理 " + slot);
    }
    api.glBindTexture(kGlTexture2d, object);
    api.glTexStorage2D(kGlTexture2d, 1, descriptor.internalFormat,
                       static_cast<GlSizei>(descriptor.width),
                       static_cast<GlSizei>(descriptor.height));
    const GlInt filter = descriptor.linearFilter ? kGlLinear : kGlNearest;
    api.glTexParameteri(kGlTexture2d, kGlTextureMinFilter, filter);
    api.glTexParameteri(kGlTexture2d, kGlTextureMagFilter, filter);
    api.glTexParameteri(kGlTexture2d, kGlTextureWrapS, kGlClampToEdge);
    api.glTexParameteri(kGlTexture2d, kGlTextureWrapT, kGlClampToEdge);
    if (Status ok = checkGlError(api, slot.c_str()); !ok) {
        api.glDeleteTextures(1, &object);
        return std::move(ok).error();
    }

    // 世代号在重建时加一，从 1 开始。0 保留给"从来没有过"，这样调用方比较
    // 世代号时不需要额外记一个"有没有拿过"的布尔。
    entry.object = object;
    entry.descriptor = descriptor;
    ++entry.generation;
    return TextureLease{object, entry.generation, true};
}

Result<GlUint> GlesResourceCache::maskTexture(const std::string& slot,
                                             const CoverageMaskView& mask) {
    if (Status valid = mask.validate(); !valid) return std::move(valid).error();
    const GlEnum format = mask.srgbEncoded ? kGlSrgb8Alpha8 : kGlRgba8;
    auto lease = texture(slot, TextureDescriptor{format, mask.width, mask.height,
                                                 true});
    if (!lease) return std::move(lease).error();
    const GlUint object = lease.value().object;

    auto& content = state_->maskContents[slot];
    // 两个条件都要满足才跳过：纹理还是上次那张（世代号没变），而且内容一样。
    // 只看世代号会漏掉"同形状不同内容"，只看内容会漏掉"名字被回收后重建"。
    const bool sameTexture = content.generation == lease.value().generation;
    const bool sameContent =
        content.samples.size() == mask.samples.size() &&
        std::equal(content.samples.begin(), content.samples.end(),
                   mask.samples.begin());
    if (sameTexture && sameContent) return object;

    // 上传前先失效：中途失败时不能把半份内容当成有效快照留下来。
    content.samples.clear();
    const GlApi& api = *state_->api;
    // 产品遮罩只用红通道，但三色通道都写同一个码值、alpha 置满：内部格式是
    // SRGB8_ALPHA8 时采样会对 RGB 做 EOTF，alpha 不做。
    std::vector<std::uint8_t> rgba(mask.width * mask.height * 4U);
    for (std::size_t index = 0; index < mask.samples.size(); ++index) {
        const std::uint8_t value = mask.samples[index];
        rgba[index * 4U + 0U] = value;
        rgba[index * 4U + 1U] = value;
        rgba[index * 4U + 2U] = value;
        rgba[index * 4U + 3U] = 255U;
    }
    api.glBindTexture(kGlTexture2d, object);
    api.glPixelStorei(kGlUnpackAlignment, 1);
    api.glTexSubImage2D(kGlTexture2d, 0, 0, 0, static_cast<GlSizei>(mask.width),
                        static_cast<GlSizei>(mask.height), kGlRgba,
                        kGlUnsignedByte, rgba.data());
    if (Status ok = checkGlError(api, "上传覆盖遮罩"); !ok) {
        return std::move(ok).error();
    }
    content.samples.assign(mask.samples.begin(), mask.samples.end());
    content.generation = lease.value().generation;
    ++state_->maskUploads;
    return object;
}

Result<GlUint> GlesResourceCache::framebuffer(const std::string& slot) {
    const GlApi& api = *state_->api;
    if (!api.loaded()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表尚未加载");
    }
    GlUint& cached = state_->framebuffers[slot];
    if (cached != 0) return cached;
    api.glGenFramebuffers(1, &cached);
    if (cached == 0) {
        state_->framebuffers.erase(slot);
        return makeError(domain::platform, ErrorCode::ioError,
                         "无法创建 framebuffer " + slot);
    }
    return cached;
}

Result<GlUint> GlesResourceCache::buffer(const std::string& slot, GlEnum target,
                                         std::size_t requiredBytes) {
    const GlApi& api = *state_->api;
    if (!api.loaded()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表尚未加载");
    }
    if (requiredBytes == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲 " + slot + " 的请求长度为零");
    }
    auto& entry = state_->buffers[slot];
    // 缓冲的复用规则与纹理**不同**：它没有几何，只有容量，够大就直接用。
    if (entry.object != 0 && entry.capacity >= requiredBytes) return entry.object;

    if (entry.object == 0) {
        api.glGenBuffers(1, &entry.object);
        if (entry.object == 0) {
            state_->buffers.erase(slot);
            return makeError(domain::platform, ErrorCode::ioError,
                             "无法创建缓冲 " + slot);
        }
    }
    api.glBindBuffer(target, entry.object);
    api.glBufferData(target, static_cast<GlSizeiptr>(requiredBytes), nullptr,
                     kGlDynamicDraw);
    if (Status ok = checkGlError(api, slot.c_str()); !ok) {
        api.glDeleteBuffers(1, &entry.object);
        state_->buffers.erase(slot);
        return std::move(ok).error();
    }
    entry.capacity = requiredBytes;
    return entry.object;
}

Status GlesResourceCache::uploadBuffer(const std::string& slot, GlEnum target,
                                       const void* data, std::size_t bytes) {
    if (data == nullptr || bytes == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "缓冲 " + slot + " 的上传数据为空");
    }
    auto object = buffer(slot, target, bytes);
    if (!object) return std::move(object).error();
    const GlApi& api = *state_->api;
    api.glBindBuffer(target, object.value());
    // 用 glBufferSubData 而不是再 glBufferData：后者会重新分配，前一次
    // buffer() 保证的容量就白留了。
    api.glBufferSubData(target, 0, static_cast<GlSizeiptr>(bytes), data);
    return checkGlError(api, slot.c_str());
}

}  // namespace pano::platforms::gles
