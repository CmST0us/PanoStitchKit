// 迁移等价性对照：新的 provider 设备发现与旧的 queryGpuComputeBackends()。
//
// 对照的是**探测结果本身**——设备名、API 版本、最大纹理尺寸、是否软件光栅化。
// 那是旧接口报告的全部内容，两边必须一致。
//
// 新增的部分（`DeviceDescriptor` 的三层身份、资源域）旧实现里没有对应物，
// 由 provider 各自的契约测试验证，不在这条对照里。
//
// 没有可用后端时两边都应给出"没有"——那不是错误，是这台机器的事实。

#include <cstdio>
#include <string>
#include <vector>

#include "panostitchkit/gpu_compute.hpp"

#if defined(PANO_TEST_HAS_GLES)
#include "pano/platforms/gles/discovery.hpp"
#endif
#if defined(PANO_TEST_HAS_METAL)
#include "pano/platforms/metal/discovery.hpp"
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

}  // namespace

int main() {
    auto legacy = panostitchkit::queryGpuComputeBackends();
    check(legacy.ok(), "旧接口的探测本身不返回错误");
    if (!legacy.ok()) return 1;

    const panostitchkit::GpuComputeDeviceInfo* legacyGles = nullptr;
    for (const auto& info : legacy.value()) {
        if (info.backend == panostitchkit::GpuComputeBackend::opengl_es) {
            legacyGles = &info;
        }
    }

#if defined(PANO_TEST_HAS_GLES)
    const auto migrated = pano::platforms::gles::probeDevice();
    check((legacyGles != nullptr) == migrated.has_value(),
          "GLES 是否可用的判断一致");
    if (legacyGles != nullptr && migrated.has_value()) {
        check(legacyGles->device_name == migrated->renderer, "renderer 名一致");
        check(legacyGles->api_version == migrated->apiVersion, "API 版本一致");
        check(legacyGles->max_texture_size == migrated->maxTextureSize,
              "最大纹理尺寸一致");
        check(legacyGles->software_rasterizer == migrated->softwareRasterizer,
              "软件光栅化判断一致");
        // 新增部分：三层身份与资源域。旧实现没有对应物，这里只检查自洽。
        const pano::DeviceDescriptor descriptor = migrated->descriptor();
        check(descriptor.valid(), "设备描述符合法");
        check(descriptor.name == migrated->renderer, "描述符的名字取自 renderer");
        check(descriptor.hasDomain(pano::domains::host), "声明了 host 资源域");
        // 同一台机器重复探测必须给出同一个身份令牌，否则跨会话的目录对不上。
        const auto again = pano::platforms::gles::probeDevice();
        check(again.has_value() &&
                  again->descriptor().physical == descriptor.physical &&
                  again->descriptor().backend == descriptor.backend,
              "重复探测给出同一个身份令牌");
        std::printf("    GLES: %s / %s\n", migrated->renderer.c_str(),
                    migrated->apiVersion.c_str());
    } else if (legacyGles == nullptr) {
        std::printf("    这台机器没有 GLES 后端，两边一致地报告了「没有」。\n");
    }
#else
    check(legacyGles == nullptr,
          "这个构建没有 GLES provider，旧接口也不该报告 GLES 后端");
#endif

#if defined(PANO_TEST_HAS_METAL)
    // 旧的 queryGpuComputeBackends() **刻意不枚举 Metal**——Apple 上的正式链路
    // 是独立的 MetalGpuSession。所以这里只验证新 provider 的探测自洽，没有
    // 可对照的旧结果。
    const auto metal = pano::platforms::metal::probeDevice();
    for (const auto& info : legacy.value()) {
        check(info.backend != panostitchkit::GpuComputeBackend::automatic,
              "旧接口不会报告 automatic");
    }
    if (metal.has_value()) {
        const pano::DeviceDescriptor descriptor = metal->descriptor();
        check(descriptor.valid(), "Metal 设备描述符合法");
        check(!descriptor.name.empty(), "Metal 报告了设备名");
        check(descriptor.hasDomain(pano::domains::host), "Metal 声明了 host 资源域");
        const auto again = pano::platforms::metal::probeDevice();
        check(again.has_value() &&
                  again->descriptor().backend == descriptor.backend,
              "Metal 重复探测给出同一个身份令牌");
        std::printf("    Metal: %s\n", metal->deviceName.c_str());
    }
#endif

#if defined(PANO_TEST_HAS_GLES) && defined(PANO_TEST_HAS_METAL)
    // 两个 backend 的身份必须不同：同一块硬件通过两套 API 看到的是**两个**
    // backend device，混为一谈会得出"都是 GPU 所以能共享内存"。
    //
    // 这条**不经过探测**。最初写成"两边都探到时才比"，结果哪台机器都跑不到：
    // 板子有 GLES 没 Metal，Mac 有 Metal 没 GLES。直接构造两个 probe 就没有
    // 这个依赖——描述符的身份只由名字决定，不需要真的有硬件。
    {
        pano::platforms::gles::DeviceProbe glesProbe;
        glesProbe.renderer = "同一块卡";
        pano::platforms::metal::DeviceProbe metalProbe;
        metalProbe.deviceName = "同一块卡";
        const pano::DeviceDescriptor a = glesProbe.descriptor();
        const pano::DeviceDescriptor b = metalProbe.descriptor();
        check(a.backend != b.backend,
              "即使设备名相同，GLES 与 Metal 也是两个不同的 backend device");
        // 名字相同则物理身份相同——这是刻意的：物理身份取自名字。但它只是
        // 令牌，不是指纹，所以不能反过来当作"确实是同一块卡"的证据。
        check(a.physical == b.physical, "同名设备的物理身份令牌相同");
    }
#endif

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
