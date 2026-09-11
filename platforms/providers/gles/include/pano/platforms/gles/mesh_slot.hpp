#pragma once

// 网格的顶点数组对象与它的五个缓冲。
//
// 拆出来的理由与资源缓存相同：**每个用网格的 kernel 都需要它，但没有一个
// kernel 应该拥有它**。顶点位置与索引只随网格尺寸变，两眼 UV 每帧都变，
// model UV 只有柱面路径要——把这三种更新频率混在一个类里，就是旧实现那个
// 一动就牵连十几个 operation 的形状。
//
// 重建的判据是**几何变了**：尺寸变或 model UV 的需求变。只有 UV 内容变时
// 走 glBufferSubData，不重建 VAO。

#include <cstddef>
#include <memory>

#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/gl_api.hpp"

namespace pano::platforms::gles {

class GlesMeshSlot {
public:
    // 不持有 GlApi，只引用它；上下文的生存期覆盖本对象。
    explicit GlesMeshSlot(const GlApi& api) noexcept;
    ~GlesMeshSlot();
    GlesMeshSlot(GlesMeshSlot&&) noexcept;
    GlesMeshSlot& operator=(GlesMeshSlot&&) noexcept;
    GlesMeshSlot(const GlesMeshSlot&) = delete;
    GlesMeshSlot& operator=(const GlesMeshSlot&) = delete;

    // 上传网格并把 VAO 绑成当前。withModelUv 为 true 时额外提供 attribute 3
    // ——柱面路径要它，矩形路径不要。
    //
    // attribute 布局固定：0=位置(float4)、1=master UV(float2)、
    // 2=slave UV(float2)、3=model UV(float2)。着色器里的 layout(location=)
    // 必须与此一致。
    Status upload(const WarpMeshView& mesh, bool withModelUv);

    // 已上传网格的索引数量。upload 之前是 0。
    GlSizei indexCount() const noexcept;
    // VAO 重建过几次。测试用它确认"只有 UV 变时不重建"。
    std::uint64_t generation() const noexcept;

    void clear() noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::gles
