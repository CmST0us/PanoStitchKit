#include "pano/platforms/gles/resource_cache.hpp"

#include <unordered_map>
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
    std::unordered_map<std::string, GlUint> framebuffers;
    std::unordered_map<std::string, BufferEntry> buffers;

    void release() noexcept {
        if (api == nullptr || !api->loaded()) {
            textures.clear();
            framebuffers.clear();
            buffers.clear();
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
