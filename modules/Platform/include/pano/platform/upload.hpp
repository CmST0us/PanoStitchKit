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
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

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

// 把一张**已发布**的面搬进另一台设备的域。
//
// ## 它为什么必须存在
//
// 计划编译会算出"这条边要经主机"，把它记进 `ExecutionPlan::transfers()` 并计入
// 预算——但在此之前**没有谁真的搬**。执行器把上一步的输出原样递给下一步的绑定，
// 于是 GPU 适配如实拒绝（"输入图像无效或不在 Metal 资源域上"），而那条拒绝是对的：
// 适配层不该偷偷做跨域搬运。结果是**混合域的计划从来跑不起来**，而产品的计划恰恰
// 是混合域的：P010 转换与 AI 那四步在 host，PanoRect 与 Cylinder 在 GPU。
//
// 这件事一直没显形，因为链路用例全是单域的：`recipe.studio1211.oq101_chain` 整条
// 在 host，两个 GPU 用例各自只跑一步。第一次跑真素材才撞上。
//
// ## 三条路径，代价不同
//
//   同域        原样返回，不复制。
//   host → 设备 一次上传（`uploadFromHost`）。
//   设备 → host 一次回读（`copyToHost`）。
//   设备 → 设备 两步，经主机。**没有原生共享那条**：谁能与谁原生共享由
//               `ResourceInterop` 回答，而那是编译期的判断，不该在这里第二次做。
//
// 搬了多少字节记在 `movedBytes()` 里：跨域的代价是这条链最大的单项开销，
// 看不见它就没法决定下一个该把哪一步搬上设备。
class DomainTransfer {
public:
    // `services` 必须活得比它久——执行器持有两者，所以这一条在那里是成立的。
    static Result<DomainTransfer> create(const DeviceServicesSet& services,
                                         BackendDeviceID hostDevice);

    // 登记"这个域由这台设备服务"。
    //
    // **面只带域，不带设备号**（`ResourceLease::domain()`），而回读要用源那台设备的
    // 映射口。这张表的唯一正确来源是**计划**：里面每个 stage 都带着 (device, domain)
    // 一对，执行器逐条填进来。在这里去猜（比如"拿第一台登记了 access 的设备"）会把
    // 一块 GPU 内存当主机内存读，而那不报错。
    Status mapDomain(ResourceDomainID domain, BackendDeviceID device);

    Result<ImageSurface> image(const ImageSurface& source,
                               BackendDeviceID targetDevice,
                               ResourceDomainID targetDomain);
    Result<BufferSurface> buffer(const BufferSurface& source,
                                 BackendDeviceID targetDevice,
                                 ResourceDomainID targetDomain);

    std::uint64_t movedBytes() const noexcept { return movedBytes_; }
    void resetCounters() noexcept { movedBytes_ = 0; }

private:
    DomainTransfer(const DeviceServicesSet& services, BackendDeviceID hostDevice)
        : services_(&services), hostDevice_(hostDevice) {}

    // 先落到主机域的一张面。设备 → 设备那条走两次。
    Result<ImageSurface> toHost(const ImageSurface& source);

    // 源那台设备的映射口。登记过才有。
    Result<ResourceAccess*> accessForDomain(ResourceDomainID domain) const;

    const DeviceServicesSet* services_ = nullptr;
    BackendDeviceID hostDevice_{};
    std::vector<std::pair<ResourceDomainID, BackendDeviceID>> domains_;
    std::uint64_t movedBytes_ = 0;
};

}  // namespace pano
