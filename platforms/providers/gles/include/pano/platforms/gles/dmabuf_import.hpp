#pragma once

// 把一块 DMA-BUF 导入成 GL 纹理。
//
// 这条路径的价值是**零拷贝**：解码器或分配器的缓冲直接变成一张可采样的纹理，
// 不经过 host 内存。代价是每一项描述都必须与内核里那块分配完全对上——对不上时
// EGL 通常不会报错，而是给出一张错位或错色的图。
//
// ## 三件必须分开的事
//
//   格式        RGBA8 绑 `GL_TEXTURE_2D`；NV12 / NV15 / AFBC 绑
//               `GL_TEXTURE_EXTERNAL_OES`。绑错目标的采样结果是未定义的。
//   平面        NV12 / NV15 是**单 fd 双平面**：色度平面的偏移是
//               `strideBytes * storageHeight`。NV15 两个平面的 EGL pitch 都
//               仍是 MPP 的字节跨度，**不做像素换算**。
//   压缩        AFBC 走 DRM YU10 + modifier `0x0800000000000041`，单平面、
//               偏移零、EGL pitch 是 `strideBytes * 3 / 2`，而且宽高要用
//               **存储**尺寸而非可见尺寸。按线性解读会得到一张错位的图。
//
//               modifier 与 pitch 由驱动校验：填错就被拒绝。**宽高不是**——
//               Mali 照收可见尺寸，只是采样出来错位。这一条靠
//               `tests/test_afbc_import_alignment.cpp` 钉住：拿 MPP 解出来的
//               真实 AFBC 帧与同一帧的 host P010 比，用对存储尺寸时平均误差
//               0.5，改成可见尺寸后变成 38。
//
//               另注意：EGL 图像覆盖的是**整块存储**，`cropLeft` / `cropTop`
//               没有告诉驱动。采样方必须自己把可见矩形的原点加进 uv——
//               这份素材的 cropTop 是 4，忽略它就整体错 4 行。
//
// YUV 的颜色与范围提示固定为 BT.709 limited——这是产品的约定，不是可调项，
// 所以它不出现在参数里。
//
// ## 缓存
//
// 导入很贵，所以按槽名缓存。匹配用**分配身份**（见
// `pano/interop/dmabuf/allocation.hpp`），不是 fd，也不是 lease：fd 的数值会被
// 回收，而按 lease 匹配会让缓存把分配器的缓冲一直钉住不放。
//
// `retainAllocation` 为 true 时缓存自己 `dup` 一份 fd 并按分配身份匹配，
// 于是它能跨帧留住纹理而不拖住分配器；为 false 时按借用身份匹配，纹理只在
// 同一次借用内有效。**原生张量池必须用后者**——让 EGL 缓存留住预留的所有者
// 会把池耗干。

#include <cstddef>
#include <memory>
#include <string>

#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"
#include "pano/platforms/gles/context.hpp"

namespace pano::platforms::gles {

// 这台机器是否支持把 DMA-BUF 导入成 EGL 图像。
//
// 分两级：基础导入，以及 AFBC 需要的 modifier 扩展。AFBC 用的缓冲在只有基础
// 导入的机器上**不能**退化成线性——那会得到一张错位的图，所以要单独查询。
struct DmaBufImportSupport {
    bool basicImport = false;
    bool modifiers = false;
};

DmaBufImportSupport queryDmaBufImportSupport(const GlesContext& context);

// 导入得到的纹理与它的绑定目标。
struct ImportedTexture {
    GlUint texture = 0;
    // kGlTexture2d 或 kGlTextureExternalOes。采样时必须绑到这个目标。
    GlEnum target = 0;
    // 这次调用是否真的做了一次导入（而不是命中缓存）。
    bool imported = false;
};

class DmaBufImportCache {
public:
    // 不持有上下文，只引用它。上下文的生存期覆盖缓存。
    explicit DmaBufImportCache(GlesContext& context) noexcept;
    ~DmaBufImportCache();
    DmaBufImportCache(DmaBufImportCache&&) noexcept;
    DmaBufImportCache& operator=(DmaBufImportCache&&) noexcept;
    DmaBufImportCache(const DmaBufImportCache&) = delete;
    DmaBufImportCache& operator=(const DmaBufImportCache&) = delete;

    struct Options {
        // 缓存是否自己 dup 一份 fd 并按分配身份匹配。见头部说明。
        bool retainAllocation = false;
        // 每个槽保留多少张导入好的纹理。
        std::size_t capacity = 3;
    };

    // 默认参数不能直接写 `= {}`：Options 是嵌套类型，默认成员初始化器在类定义
    // 完成之前还不可用。两个重载把这件事挡在外面。
    Result<ImportedTexture> import(const std::string& slot,
                                   const interop::dmabuf::Image& image,
                                   const Options& options);
    Result<ImportedTexture> import(const std::string& slot,
                                   const interop::dmabuf::Image& image);

    // 释放全部导入的图像与纹理。上下文必须仍然 current。
    void clear() noexcept;

    std::size_t slotCount() const noexcept;
    std::size_t importCount() const noexcept;
    std::size_t hitCount() const noexcept;
    std::size_t evictionCount() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::gles
