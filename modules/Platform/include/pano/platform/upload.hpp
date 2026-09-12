#pragma once

// 把主机字节搬进某台设备的域。**一份，中立的。**
//
// ## 它为什么必须存在
//
// 在这之前这件事没有中立的做法：`ResourceAccess` 只声明了到主机的方向，上行是
// 每个 provider 自己的入口。于是每个需要"把一张表送上 GPU"的地方都自己写一遍——
// `test_metal_cylinder_compute.cpp`、`test_gles_cylinder_compute.cpp`、
// `test_native_decode_chain.cpp` 各一份，三份都要自己记得：
//
//   * 先在主机域分配、映射、逐行写、`publish()`，才有一张能当源的面；
//   * 目标域的分配要请求它**真的授予**的权限（Metal 纹理给不了 `hostMappable`，
//     GLES 缓冲也给不了）；
//   * 图像与缓冲的可映射性是**两件事**，不能合成一个布尔。
//
// 三份里任意一份记错一条，都不会报错——只会让某一张表是旧内容或者全零。而
// `Oq101BindingResources`（两块网格、两张遮罩、两块 texcoord、七张补偿表）需要
// 做十一次这件事，所以它至今只能在用例里装起来。
//
// ## 它不做的事
//
// 不选择机制：具体走 `replaceRegion:`、`glTexSubImage2D` 还是映射后逐行拷，由
// 目标域的 `uploadFromHost` 自己决定。调用方一旦开始选，就等于认识每个域的可
// 映射性，而那正是这一层要隐藏的东西。

#include <cstddef>
#include <span>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/image.hpp"
#include "pano/platform/device_services.hpp"

namespace pano {

class DomainUploader {
public:
    // 两台设备都必须登记了 access。缺任何一边都是**可解释的失败**，因为回退到
    // 另一台设备的 access 会把字节写进别的域，而那不报错。
    static Result<DomainUploader> create(const DeviceServicesSet& services,
                                         BackendDeviceID hostDevice,
                                         BackendDeviceID targetDevice);

    // 上传一张图。`sourceRowStride` 是**调用方那块内存**的行跨度，可以带 padding；
    // 紧密排列时传 0 表示按 `width × bytesPerPixel` 算。
    //
    // 返回的是已发布的只读面：上传完成前它的内容未定义，所以"何时可读"由这一端
    // 给出，与 `copyToHost` 同理。
    Result<ImageSurface> image(const ImageDescriptor& descriptor,
                               std::span<const std::byte> bytes,
                               std::size_t sourceRowStride = 0) const;

    // 上传一块缓冲。字节数必须与描述一致——传一块更小的会让租约记的大小与实际
    // 不符，之后的越界检查随之失效。
    Result<BufferSurface> buffer(const BufferDescriptor& descriptor,
                                 std::span<const std::byte> bytes) const;

    // 同一台机器上的目标域。诊断用。
    BackendDeviceID targetDevice() const noexcept { return target_; }

private:
    DomainUploader(DeviceResourceServices& hostServices,
                   ResourceAccess& hostAccess,
                   DeviceResourceServices& targetServices,
                   ResourceAccess& targetAccess, BackendDeviceID target)
        : hostServices_(&hostServices),
          hostAccess_(&hostAccess),
          targetServices_(&targetServices),
          targetAccess_(&targetAccess),
          target_(target) {}

    // 主机那一侧的中转面。上传源必须在 host 域，所以这一步不能省。
    Result<ImageSurface> stageImage(const ImageDescriptor& descriptor,
                                    std::span<const std::byte> bytes,
                                    std::size_t sourceRowStride) const;
    Result<BufferSurface> stageBuffer(const BufferDescriptor& descriptor,
                                      std::span<const std::byte> bytes) const;

    DeviceResourceServices* hostServices_ = nullptr;
    ResourceAccess* hostAccess_ = nullptr;
    DeviceResourceServices* targetServices_ = nullptr;
    ResourceAccess* targetAccess_ = nullptr;
    BackendDeviceID target_{};
};

}  // namespace pano
