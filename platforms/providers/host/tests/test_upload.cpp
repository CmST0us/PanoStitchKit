// `DomainUploader`：把主机字节搬进某台设备的域，一份中立的实现。
//
// 这里用主机域当目标。看起来退化，其实正好：主机域是唯一**两端都能映射**的域，
// 所以上传的结果可以逐字节读回来对。GPU 与 DMA-BUF 那两条路由各自的用例覆盖
// （`recipe.studio1211.metal_cylinder` / `gles_cylinder` / `sdk.native_decode_chain`），
// 而它们走的是同一个 `uploadFromHost` 协议口。
//
// 钉住四件事：
//   1. 上传完的面逐字节等于源；
//   2. **源的行跨度可以带 padding**，padding 不进目标；
//   3. 缺 access 的设备如实失败，而不是回退到另一台设备的 access——回退会把字节
//      写进别的域，而那不报错；
//   4. 字节不够、跨度小于一行、缓冲字节数不符都被拒绝。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/platform/upload.hpp"
#include "pano/platforms/host/device_services.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"

namespace {

using namespace pano;
using pano::platforms::host::HostDeviceServices;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr BackendDeviceID kHost{1};
constexpr BackendDeviceID kTarget{2};
constexpr BackendDeviceID kNoAccess{3};

ImageDescriptor rgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

}  // namespace

int main() {
    std::printf("DomainUploader：主机字节 → 设备域\n");

    // **一个域只能有一个池。** `resource.hpp` 说 `AllocationID` 只在域内唯一，
    // 所以同一个域里开两个池会发出重叠的 allocation id——第一版就是那么写的，
    // 于是暂存面的租约在另一个池里**匹配上了别人的块**，报出来是"这块已经被复用"。
    // 那不是代码的缺陷，是夹具违反了契约。这里两台设备共用同一个主机池。
    auto pool = HostResourcePool::create();
    check(pool != nullptr, "主机池建起来");
    if (pool == nullptr) return 1;

    auto access = std::make_shared<HostResourceAccess>(pool);
    auto hostServices = std::make_shared<HostDeviceServices>(pool, 0U);
    auto targetServices = std::make_shared<HostDeviceServices>(pool, 0U);
    auto orphanServices = std::make_shared<HostDeviceServices>(pool, 0U);
    const std::shared_ptr<HostResourceAccess>& hostAccess = access;
    const std::shared_ptr<HostResourceAccess>& targetAccess = access;

    DeviceServicesSet services;
    check(services.add(kHost, hostServices, hostAccess).operator bool(),
          "登记主机设备");
    check(services.add(kTarget, targetServices, targetAccess).operator bool(),
          "登记目标设备");
    // **故意不给它 access。** 这台设备有服务、没有映射口。
    check(services.add(kNoAccess, orphanServices).operator bool(),
          "登记一台没有映射口的设备");

    auto uploader = DomainUploader::create(services, kHost, kTarget);
    check(uploader.hasValue(),
          "建 uploader" +
              (uploader ? std::string() : "：" + uploader.error().message()));
    if (!uploader) return 1;
    check(uploader.value().targetDevice() == kTarget, "目标设备号");

    // ---- 紧密排列的一张图 ----
    constexpr std::uint32_t kWidth = 37U;  // 故意不是 4 的倍数
    constexpr std::uint32_t kHeight = 9U;
    const ImageDescriptor descriptor = rgba8(kWidth, kHeight);
    std::vector<std::byte> tight(static_cast<std::size_t>(kWidth) * kHeight * 4U);
    for (std::size_t index = 0; index < tight.size(); ++index) {
        // 逐字节都不同（模 251，与 4 互素，所以通道之间也不重复）。
        tight[index] = static_cast<std::byte>((index * 7U + 13U) % 251U);
    }
    auto uploaded = uploader.value().image(descriptor, tight);
    check(uploaded.hasValue(),
          "上传紧密排列的图" +
              (uploaded ? std::string() : "：" + uploaded.error().message()));
    if (uploaded) {
        check(uploaded.value().domain() == domains::host, "结果在目标域");
        auto view = targetAccess->mapRead(uploaded.value());
        check(view.hasValue(), "读回上传结果");
        if (view) {
            auto plane = view.value()->plane(0U);
            check(plane.hasValue(), "取平面");
            if (plane) {
                bool same = true;
                const std::size_t rowBytes =
                    static_cast<std::size_t>(kWidth) * 4U;
                for (std::uint32_t row = 0; row < kHeight; ++row) {
                    if (std::memcmp(plane.value().data +
                                        row * plane.value().rowStride,
                                    tight.data() + row * rowBytes,
                                    rowBytes) != 0) {
                        same = false;
                    }
                }
                check(same, "上传结果逐字节等于源");
                // 非空性：源不是全零，否则"相同"可能只说明两边都没写。
                bool nonZero = false;
                for (std::byte value : tight) {
                    if (value != std::byte{0}) nonZero = true;
                }
                check(nonZero, "源不是全零");
            }
        }
    }

    // ---- 带 padding 的源 ----
    //
    // **padding 不能进目标。** 一次整块 memcpy 会把它当像素搬过去，而那在画面上
    // 是每一行越来越偏的斜移，不是一个错误。
    {
        const std::size_t rowBytes = static_cast<std::size_t>(kWidth) * 4U;
        const std::size_t stride = rowBytes + 23U;  // 故意不是 4 的倍数
        std::vector<std::byte> padded(stride * kHeight, std::byte{0xEE});
        for (std::uint32_t row = 0; row < kHeight; ++row) {
            std::memcpy(padded.data() + row * stride,
                        tight.data() + row * rowBytes, rowBytes);
        }
        auto result = uploader.value().image(descriptor, padded, stride);
        check(result.hasValue(),
              "上传带 padding 的源" +
                  (result ? std::string() : "：" + result.error().message()));
        if (result) {
            auto view = targetAccess->mapRead(result.value());
            if (view) {
                auto plane = view.value()->plane(0U);
                if (plane) {
                    bool same = true;
                    for (std::uint32_t row = 0; row < kHeight; ++row) {
                        if (std::memcmp(plane.value().data +
                                            row * plane.value().rowStride,
                                        tight.data() + row * rowBytes,
                                        rowBytes) != 0) {
                            same = false;
                        }
                    }
                    check(same, "带 padding 的源上传后仍等于紧密内容");
                }
            }
        }
        // 最后一行不带 padding 的缓冲要能接受：要求 stride × height 会把一块
        // 刚好装得下像素的缓冲判成太小，而那是最常见的情形。
        std::vector<std::byte> trimmed(stride * (kHeight - 1U) + rowBytes);
        std::memcpy(trimmed.data(), padded.data(), trimmed.size());
        auto trimmedResult = uploader.value().image(descriptor, trimmed, stride);
        check(trimmedResult.hasValue(), "最后一行不带 padding 也接受");
    }

    // ---- 缓冲 ----
    {
        BufferDescriptor descriptor;
        descriptor.elementStride = 8U;
        descriptor.byteSize = 8U * 41U;
        std::vector<std::byte> bytes(descriptor.byteSize);
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            bytes[index] = static_cast<std::byte>((index * 5U + 3U) % 251U);
        }
        auto result = uploader.value().buffer(descriptor, bytes);
        check(result.hasValue(),
              "上传缓冲" +
                  (result ? std::string() : "：" + result.error().message()));
        if (result) {
            auto view = targetAccess->mapReadBuffer(result.value());
            check(view.hasValue(), "读回缓冲");
            if (view) {
                check(std::memcmp(view.value()->data(), bytes.data(),
                                  bytes.size()) == 0,
                      "缓冲逐字节等于源");
            }
        }
        // 字节数不符要拒绝：传一块更小的会让租约记的大小与实际不符。
        auto shortBytes = bytes;
        shortBytes.pop_back();
        check(!uploader.value().buffer(descriptor, shortBytes),
              "缓冲字节数不符被拒绝");
    }

    // ---- 缺 access 的设备 ----
    {
        auto orphan = DomainUploader::create(services, kHost, kNoAccess);
        check(!orphan, "目标没有映射口时建不出 uploader");
        auto reversed = DomainUploader::create(services, kNoAccess, kTarget);
        check(!reversed, "主机侧没有映射口时也建不出");
        auto missing = DomainUploader::create(services, kHost, BackendDeviceID{9});
        check(!missing, "根本没登记的设备建不出");
        // 正向对照：同一个 set 上合法的一对仍然建得出。否则上面三条可能只说明
        // `create` 恒为失败。
        auto fine = DomainUploader::create(services, kHost, kTarget);
        check(fine.hasValue(), "合法的一对仍然建得出");
    }

    // ---- 尺寸拒绝 ----
    {
        std::vector<std::byte> tooSmall(tight.size() - 1U);
        check(!uploader.value().image(descriptor, tooSmall),
              "源字节不够一整张图被拒绝");
        const std::size_t rowBytes = static_cast<std::size_t>(kWidth) * 4U;
        check(!uploader.value().image(descriptor, tight, rowBytes - 1U),
              "行跨度小于一行像素被拒绝");
    }

    if (failures == 0) {
        std::printf("  上传结果逐字节一致，padding 不进目标，缺映射口如实失败\n");
    }
    return failures == 0 ? 0 : 1;
}
