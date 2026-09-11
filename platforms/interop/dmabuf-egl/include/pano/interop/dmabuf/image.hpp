#pragma once

// DMA-BUF 图像：跨设备共享一块分配的描述。
//
// 这一层只描述**布局与所有权**，不导入、不映射、不执行任何 GPU 操作。导入由
// 各 provider 的 adapter 做——能不能导入必须由两端逐边协商，不能凭"都是 GPU"
// 推断（见 `pano/platform/device.hpp` 里三层设备身份的说明）。
//
// ## 所有权
//
// `lease` 让分配器或解码器的缓冲保持存活，`fd` 是**借来的**：它的生存期由
// lease 决定，不由这个结构体决定。调用方必须在修改或回收同一块分配之前完成
// 所有设备端的工作——持有 lease 不代表设备已经读完。
//
// ## 格式
//
// NV15 把四个 10 bit 分量打包进五个字节。AFBC 用 DRM YU10 的稀疏 16×16 块
// （modifier `0x0800000000000041`），单平面、偏移为零、EGL pitch 是
// `strideBytes * 3 / 2`——**它不是线性 NV15**，按线性解读会得到一张错位的图。

#include <cstddef>
#include <cstdint>
#include <memory>

#include "pano/core/result.hpp"

namespace pano::interop::dmabuf {

enum class PixelFormat : std::uint8_t {
    rgba8,
    nv12,
    nv15,
    afbcYuv420_10bit,
};

// 显式异步提交返回的完成对象。
//
// `wait()` 是线程安全的，且**不需要 GPU 上下文**——最后一个持有者会在释放帧
// lease 之前等待。消费者必须先等待成功，才能读取或回收输出、或复用输入的分配。
// 只持有这个对象**不**为另一个设备的访问定序。
class Completion {
public:
    virtual ~Completion() = default;
    virtual Status wait() const = 0;
};

struct Image {
    int fd = -1;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t strideBytes = 0;
    std::uint32_t storageHeight = 0;
    std::size_t sizeBytes = 0;
    PixelFormat format = PixelFormat::rgba8;
    // 保持分配器/解码器的缓冲存活。fd 的生存期由它决定。
    std::shared_ptr<void> lease;
    // **仅 AFBC**：对齐后的存储宽度与可见矩形原点（像素）。
    // 此时 strideBytes 是 MPP 的 luma 等效字节跨度，即 storageWidth * 10 / 8。
    // 线性格式要求这三项保持为零——非零意味着调用方把两种布局搞混了。
    std::uint32_t storageWidth = 0;
    std::uint32_t cropLeft = 0;
    std::uint32_t cropTop = 0;

    Status validate() const;
};

// 两个 DMA-BUF 是否**同一块分配**。
//
// fd 的数值会被回收，所以只比 fd 会把两块不同的缓冲认成同一块。这里要求分配
// 地址与共享所有权都一致，再加上每一个参与 EGL/RGA 导入的描述字段——包括压缩
// 存储与裁剪字段，以及隐含的平面布局。少比一项，缓存就可能交出一张装着别人
// 内容的纹理，而且不报错。
bool sameIdentity(const Image& a, const Image& b) noexcept;

}  // namespace pano::interop::dmabuf
