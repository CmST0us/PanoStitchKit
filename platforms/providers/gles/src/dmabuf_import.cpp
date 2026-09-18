#include "pano/platforms/gles/dmabuf_import.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pano/interop/dmabuf/allocation.hpp"

namespace pano::platforms::gles {
namespace {

using interop::dmabuf::Image;
using interop::dmabuf::PixelFormat;
using interop::dmabuf::RetainedAllocation;

// DRM fourcc。小端 ARM 上 DRM_FORMAT_ABGR8888 描述的正是 R,G,B,A 的字节序。
constexpr EglInt fourcc(char a, char b, char c, char d) {
    return EglInt(a) | (EglInt(b) << 8) | (EglInt(c) << 16) | (EglInt(d) << 24);
}
constexpr EglInt kAbgr8888 = fourcc('A', 'B', '2', '4');
constexpr EglInt kNv12 = fourcc('N', 'V', '1', '2');
constexpr EglInt kNv15 = fourcc('N', 'V', '1', '5');
constexpr EglInt kYu10 = fourcc('Y', 'U', '1', '0');

// ARM AFBC：稀疏、16×16 超级块、单 YU10 平面。
constexpr EglInt kAfbcModifierLow = 0x41;
constexpr EglInt kAfbcModifierHigh = 0x08000000;

using CreateImage = EglImage (*)(EglDisplay, EglContext, EglEnum, EglClientBuffer,
                                 const EglInt*);
using DestroyImage = EglBoolean (*)(EglDisplay, EglImage);
using BindImage = void (*)(GlEnum, EglImage);
using BindImageStorage = void (*)(GlEnum, EglImage, const GlInt*);

struct Entries {
    CreateImage create = nullptr;
    DestroyImage destroy = nullptr;
    BindImage bind = nullptr;
    BindImageStorage bindStorage = nullptr;

    bool complete() const noexcept {
        return create != nullptr && destroy != nullptr && bind != nullptr;
    }
};

Entries resolveEntries(const GlApi& api, bool queryStorage = false) {
    Entries entries;
    entries.create = reinterpret_cast<CreateImage>(api.procAddress("eglCreateImageKHR"));
    entries.destroy =
        reinterpret_cast<DestroyImage>(api.procAddress("eglDestroyImageKHR"));
    entries.bind = reinterpret_cast<BindImage>(
        api.procAddress("glEGLImageTargetTexture2DOES"));
    // imageStore requires immutable texture storage on proprietary Mali.
    // The OES binding remains necessary for external YUV textures.
    using GetStringAt = const GlUbyte* (*)(GlEnum, GlUint);
    auto extensionAt = reinterpret_cast<GetStringAt>(api.procAddress("glGetStringi"));
    if (queryStorage && extensionAt) {
        GlInt count = 0;
        api.glGetIntegerv(0x821D, &count); // GL_NUM_EXTENSIONS
        for (GlInt i = 0; i < count; ++i) {
            const auto* name = extensionAt(0x1F03, static_cast<GlUint>(i)); // GL_EXTENSIONS
            if (name && std::strcmp(reinterpret_cast<const char*>(name),
                                    "GL_EXT_EGL_image_storage") == 0) {
                entries.bindStorage = reinterpret_cast<BindImageStorage>(
                    api.procAddress("glEGLImageTargetTexStorageEXT"));
                break;
            }
        }
    }
    return entries;
}

GlEnum targetFor(PixelFormat format) noexcept {
    // 只有 RGBA8 是普通的 2D 纹理。YUV 与压缩格式必须走外部纹理目标——绑错
    // 目标的采样结果是未定义的，而且不会报错。
    return format == PixelFormat::rgba8 ? kGlTexture2d : kGlTextureExternalOes;
}

EglInt fourccFor(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::rgba8: return kAbgr8888;
        case PixelFormat::nv12: return kNv12;
        case PixelFormat::nv15: return kNv15;
        case PixelFormat::afbcYuv420_10bit: return kYu10;
    }
    return 0;
}

const char* formatName(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::rgba8: return "RGBA8";
        case PixelFormat::nv12: return "NV12";
        case PixelFormat::nv15: return "NV15";
        case PixelFormat::afbcYuv420_10bit: return "YU10 稀疏 AFBC";
    }
    return "未知格式";
}

// 构造 eglCreateImageKHR 的属性表。
Result<std::vector<EglInt>> makeAttributes(const Image& image, int importFd) {
    const bool afbc = image.format == PixelFormat::afbcYuv420_10bit;
    const GlEnum target = targetFor(image.format);
    // AFBC 用**存储**尺寸，不是可见尺寸：可见矩形由 crop 字段单独描述。
    // 填可见尺寸会让驱动按错误的块布局解码，得到一张错位的图。
    std::vector<EglInt> attributes = {
        kEglWidth, EglInt(afbc ? image.storageWidth : image.width),
        kEglHeight, EglInt(afbc ? image.storageHeight : image.height),
        kEglLinuxDrmFourccExt, fourccFor(image.format),
        kEglDmaBufPlane0FdExt, EglInt(importFd),
        kEglDmaBufPlane0OffsetExt, 0,
        kEglDmaBufPlane0PitchExt,
        EglInt(afbc ? std::size_t(image.strideBytes) * 3U / 2U : image.strideBytes),
    };
    if (afbc) {
        attributes.insert(attributes.end(),
                          {kEglDmaBufPlane0ModifierLoExt, kAfbcModifierLow,
                           kEglDmaBufPlane0ModifierHiExt, kAfbcModifierHigh});
    } else if (target == kGlTextureExternalOes) {
        // 单 fd 双平面：色度平面紧跟在亮度平面之后。
        const std::size_t chromaOffset =
            std::size_t(image.strideBytes) * image.storageHeight;
        if (chromaOffset >
            static_cast<std::size_t>(std::numeric_limits<EglInt>::max())) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "DMA-BUF 的色度平面偏移超出 EGL 的 int32 范围");
        }
        // NV15 是紧凑的 10 bit 半平面：两个平面的 pitch **都**仍是 MPP 的字节
        // 跨度（例如 width 3840 时是 4864），不做任何像素换算。
        attributes.insert(attributes.end(),
                          {kEglDmaBufPlane1FdExt, EglInt(importFd),
                           kEglDmaBufPlane1OffsetExt, EglInt(chromaOffset),
                           kEglDmaBufPlane1PitchExt, EglInt(image.strideBytes)});
    }
    if (target == kGlTextureExternalOes) {
        // 产品约定：BT.709 limited。不是可调项，所以不在参数里。
        attributes.insert(attributes.end(),
                          {kEglYuvColorSpaceHintExt, kEglItuRec709Ext,
                           kEglSampleRangeHintExt, kEglYuvNarrowRangeExt});
    }
    attributes.push_back(kEglNone);
    return attributes;
}

}  // namespace

DmaBufImportSupport queryDmaBufImportSupport(const GlesContext& context) {
    DmaBufImportSupport support;
    if (context.state() != ContextState::ready) return support;
    const GlApi& api = context.api();
    if (!resolveEntries(api).complete()) return support;
    // display 为 EGL_NO_DISPLAY 时查询的是客户端扩展；这里要的是 display
    // 扩展，所以必须用真实的 display。
    const char* extensions = api.eglQueryString(context.display(), kEglExtensionsQuery);
    if (extensions == nullptr) return support;
    support.basicImport =
        std::strstr(extensions, "EGL_EXT_image_dma_buf_import") != nullptr;
    // AFBC 需要 modifier 扩展。缺它时**不能**退化成线性——那会得到一张错位的
    // 图，所以单独报告，让调用方明确拒绝而不是静默降级。
    support.modifiers =
        std::strstr(extensions, "EGL_EXT_image_dma_buf_import_modifiers") != nullptr;
    return support;
}

struct DmaBufImportCache::State {
    GlesContext* context = nullptr;
    Entries entries;
    bool storageResolved = false;

    struct Cached {
        GlUint texture = 0;
        EglImage image = nullptr;
        Image descriptor;
        GlEnum target = 0;
        // retainAllocation 时缓存自己持有的那份 fd。
        std::shared_ptr<RetainedAllocation> allocation;
    };
    // 每个槽是一个有界的 LRU：命中的挪到前面，满了淘汰最后一个。
    std::unordered_map<std::string, std::deque<Cached>> slots;
    std::size_t imports = 0;
    std::size_t hits = 0;
    std::size_t evictions = 0;

    void release() noexcept {
        if (context == nullptr || context->state() != ContextState::ready ||
            !entries.complete()) {
            slots.clear();
            return;
        }
        const GlApi& api = context->api();
        for (auto& slot : slots) {
            for (auto& cached : slot.second) {
                if (cached.texture != 0) api.glDeleteTextures(1, &cached.texture);
                if (cached.image != nullptr) {
                    entries.destroy(context->display(), cached.image);
                }
            }
        }
        slots.clear();
    }
};

DmaBufImportCache::DmaBufImportCache(GlesContext& context) noexcept
    : state_(std::make_unique<State>()) {
    state_->context = &context;
    if (context.state() == ContextState::ready) {
        state_->entries = resolveEntries(context.api());
    }
}

DmaBufImportCache::~DmaBufImportCache() {
    if (state_ != nullptr) state_->release();
}

DmaBufImportCache::DmaBufImportCache(DmaBufImportCache&&) noexcept = default;
DmaBufImportCache& DmaBufImportCache::operator=(DmaBufImportCache&&) noexcept =
    default;

void DmaBufImportCache::clear() noexcept { state_->release(); }

std::size_t DmaBufImportCache::slotCount() const noexcept {
    return state_->slots.size();
}
std::size_t DmaBufImportCache::importCount() const noexcept {
    return state_->imports;
}
std::size_t DmaBufImportCache::hitCount() const noexcept { return state_->hits; }
std::size_t DmaBufImportCache::evictionCount() const noexcept {
    return state_->evictions;
}

Result<ImportedTexture> DmaBufImportCache::import(const std::string& slot,
                                                  const Image& image) {
    return import(slot, image, Options{});
}

Result<ImportedTexture> DmaBufImportCache::import(const std::string& slot,
                                                  const Image& image,
                                                  const Options& options) {
    if (state_->context == nullptr ||
        state_->context->state() != ContextState::ready) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 上下文尚未就绪");
    }
    if (Status valid = image.validate(); !valid) return std::move(valid).error();
    if (options.capacity == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "DMA-BUF 导入缓存的容量为零");
    }
    if (!state_->entries.complete()) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这台机器缺少 EGL 的 DMA-BUF 导入入口");
    }
    const bool afbc = image.format == PixelFormat::afbcYuv420_10bit;
    if (afbc && !queryDmaBufImportSupport(*state_->context).modifiers) {
        // 不退化成线性：那会得到一张错位的图，而且不报错。
        return makeError(domain::platform, ErrorCode::unsupported,
                         "AFBC 需要 EGL 的 DMA-BUF modifier 导入扩展");
    }

    GlesContext& context = *state_->context;
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    const GlApi& api = context.api();
    // GL extension queries require this cache's context to be current. Merely
    // resolving EGL entry points in the constructor must not query another one.
    if (!state_->storageResolved) {
        state_->entries = resolveEntries(api, true);
        state_->storageResolved = true;
    }
    const GlEnum target = targetFor(image.format);

    struct stat identity{};
    if (options.retainAllocation) {
        auto inspected = interop::dmabuf::allocationIdentity(image.fd);
        if (!inspected) return std::move(inspected).error();
        identity = inspected.value();
    }

    auto& entries = state_->slots[slot];
    for (auto candidate = entries.begin(); candidate != entries.end(); ++candidate) {
        if (candidate->texture == 0 || candidate->target != target) continue;
        // 两种匹配方式对应两种生存期约定，不能混：
        //   retainAllocation —— 按**分配身份**匹配，纹理可以跨帧留住；
        //   否则             —— 按**借用身份**匹配，纹理只在同一次借用内有效。
        const bool matched =
            options.retainAllocation
                ? (candidate->allocation != nullptr &&
                   interop::dmabuf::sameAllocation(candidate->allocation->identity(),
                                                   identity) &&
                   interop::dmabuf::sameLayout(candidate->descriptor, image))
                : interop::dmabuf::sameIdentity(candidate->descriptor, image);
        if (!matched) continue;
        const ImportedTexture found{candidate->texture, candidate->target, false};
        ++state_->hits;
        // 命中的挪到最前面：有界 LRU。
        std::rotate(entries.begin(), candidate, candidate + 1);
        return found;
    }

    if (entries.size() >= options.capacity) {
        // 淘汰最久未用的那个。删除纹理前必须等设备用完——GL 的名字被回收后，
        // 一张仍在被采样的纹理会变成另一张的内容。
        api.glFinish();
        State::Cached& evicted = entries.back();
        if (evicted.texture != 0) api.glDeleteTextures(1, &evicted.texture);
        if (evicted.image != nullptr) {
            state_->entries.destroy(context.display(), evicted.image);
        }
        entries.pop_back();
        ++state_->evictions;
    }

    std::shared_ptr<RetainedAllocation> allocation;
    int importFd = image.fd;
    if (options.retainAllocation) {
        auto retained = RetainedAllocation::retain(image.fd, identity);
        if (!retained) return std::move(retained).error();
        allocation =
            std::make_shared<RetainedAllocation>(std::move(retained).value());
        importFd = allocation->fd();
    }

    auto attributes = makeAttributes(image, importFd);
    if (!attributes) return std::move(attributes).error();
    EglImage eglImage = state_->entries.create(context.display(), nullptr,
                                               kEglLinuxDmaBufExt, nullptr,
                                               attributes.value().data());
    if (eglImage == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         std::string("EGL 无法导入 ") + formatName(image.format) +
                             " 的 DMA-BUF");
    }

    GlUint texture = 0;
    api.glGenTextures(1, &texture);
    api.glBindTexture(target, texture);
    if (target == kGlTexture2d && state_->entries.bindStorage)
        state_->entries.bindStorage(target, eglImage, nullptr);
    else
        state_->entries.bind(target, eglImage);
    api.glTexParameteri(target, kGlTextureMinFilter, kGlLinear);
    api.glTexParameteri(target, kGlTextureMagFilter, kGlLinear);
    api.glTexParameteri(target, kGlTextureWrapS, kGlClampToEdge);
    api.glTexParameteri(target, kGlTextureWrapT, kGlClampToEdge);
    if (Status ok = checkGlError(api, "DMA-BUF 的 EGL 图像绑定"); !ok) {
        api.glDeleteTextures(1, &texture);
        state_->entries.destroy(context.display(), eglImage);
        return std::move(ok).error();
    }

    State::Cached cached;
    cached.texture = texture;
    cached.image = eglImage;
    cached.descriptor = image;
    cached.target = target;
    cached.allocation = allocation;
    if (options.retainAllocation) {
        // 记下自己那份 fd，并**放掉 lease**：缓存留住的是分配，不是分配器的
        // 缓冲对象。留着 lease 会让池一直满。
        cached.descriptor.fd = importFd;
        cached.descriptor.lease.reset();
    }
    entries.push_front(std::move(cached));
    ++state_->imports;
    return ImportedTexture{texture, target, true};
}

}  // namespace pano::platforms::gles
