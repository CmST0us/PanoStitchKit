// 把 OQ101 一帧的绑定资源装起来。
//
// 这是三样东西的合流点：遮罩来自资源根、网格来自每帧几何驱动、七张补偿表来自
// `compensation_tables.hpp`。在这之前它们各自都有了，但**没有任何一层能把它们拼成
// `Oq101BindingResources`**——那正是"三个件都好了，件与件之间那条缝没人穿过"。
//
// 用主机域当目标：它是唯一两端都能映射的域，所以上传结果可以逐字节读回来对。
// GPU 那条路由 `assembly.machine` 覆盖（它真的把七张表送上这台机器的 GPU）。
//
// 钉住的事：
//   * 遮罩的 R→RGBA 展开与两路不接反；
//   * `transfer` 承载 `srgb_sampling`——1.2.11 的两张是 linear，写成 sRgb 会让
//     遮罩整体变亮而不报错；
//   * 网格与 texcoord 是**同一对面**（OQ101 产品路径上旧实现就是这么做的）；
//   * 补偿表给了才上传，张数与槽位顺序由配方那一份决定；
//   * 逐帧上传失败时 `resources` 不留半份。

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pano/assembly/studio1211_bindings.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/resources.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

std::string resourceRoot() {
#if defined(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)
    return PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT;
#else
    return {};
#endif
}

// 把一张已上传的主机域面读回来，与期望的 R 码值逐字节比。
bool maskMatches(ResourceAccess& access, const ImageSurface& surface,
                 const recipe::PanoRectSrgbMask& expected) {
    auto view = access.mapRead(surface);
    if (!view) return false;
    auto plane = view.value()->plane(0U);
    if (!plane) return false;
    for (std::uint32_t row = 0; row < surface.descriptor().height; ++row) {
        const std::uint8_t* source =
            plane.value().data + row * plane.value().rowStride;
        const std::uint8_t* want = expected.encoded_red.data() +
            static_cast<std::size_t>(row) * expected.width;
        for (std::uint32_t x = 0; x < surface.descriptor().width; ++x) {
            // 三色通道同码值，alpha 不透明。着色器读的是 `.r`。
            if (source[x * 4U + 0U] != want[x] ||
                source[x * 4U + 1U] != want[x] ||
                source[x * 4U + 2U] != want[x] ||
                source[x * 4U + 3U] != 255U) {
                return false;
            }
        }
    }
    return true;
}

recipe::EisDualCameraCpuMesh makeMesh(std::size_t width, std::size_t height,
                                      float bias) {
    recipe::EisDualCameraCpuMesh mesh;
    mesh.width = width;
    mesh.height = height;
    mesh.master.resize(width * height);
    mesh.slave.resize(width * height);
    for (std::size_t index = 0; index < mesh.master.size(); ++index) {
        // 逐点不同，而且两路不同：常数网格会让"两路接反"不可观测。
        mesh.master[index].u = bias + 0.001F * static_cast<float>(index);
        mesh.master[index].v = bias + 0.002F * static_cast<float>(index);
        mesh.slave[index].u = -bias - 0.003F * static_cast<float>(index);
        mesh.slave[index].v = -bias - 0.004F * static_cast<float>(index);
    }
    mesh.masterRowBegin = height * 35U / 100U;
    mesh.masterRowEnd = height;
    mesh.slaveRowBegin = 0;
    mesh.slaveRowEnd = height * 65U / 100U;
    return mesh;
}

ColumnCompensationView makeCompensation(std::vector<float>& storage,
                                        std::size_t width) {
    storage.resize(width * 8U);
    for (std::size_t index = 0; index < storage.size(); ++index) {
        storage[index] = 0.5F + 0.0001F * static_cast<float>(index);
    }
    const auto row = [&](std::size_t slot) {
        return std::span<const float>{storage.data() + slot * width, width};
    };
    ColumnCompensationView compensation;
    compensation.factorWidth = width;
    compensation.master = {row(0), row(1), row(2)};
    compensation.slave = {row(3), row(4), row(5)};
    compensation.meanGray = {row(6), row(7)};
    return compensation;
}

}  // namespace

int main() {
    std::printf("OQ101 绑定资源的装配\n");

    const std::string root = resourceRoot();
    if (root.empty() || !std::filesystem::is_directory(root)) {
        std::printf("\n这台机器上没有 1.2.11 资源根，跳过\n");
        return 77;
    }

    auto probed = Machine::probe();
    check(probed.hasValue(), "探测这台机器");
    if (!probed) return 1;
    Machine& machine = *probed.value();
    const BackendDeviceID host = machine.hostDevice();
    ResourceAccess& hostAccess = *machine.hostAccess();

    // ---- 片段级：两张遮罩 ----
    auto clip = uploadOq101ClipResources(machine, host, root, "oq101");
    check(clip.hasValue(),
          "OQ101 遮罩装起来" +
              (clip ? std::string() : "：" + clip.error().message()));
    if (!clip) return 1;

    {
        const ImageDescriptor& master = clip.value().masterMask.descriptor();
        check(master.width == 3840U && master.height == 3840U,
              "OQ101 遮罩是 3840×3840");
        check(master.sample == SampleType::unorm8 &&
                  master.channels == ChannelOrder::rgba &&
                  master.bitsPerSample == 8U,
              "遮罩是 RGBA8");
        // **`transfer` 承载 `srgb_sampling`。** 1.2.11 的两张不过 EOTF。
        check(master.color.transfer == ColorSpec::Transfer::linear,
              "OQ101 遮罩按 linear 采样（不过 sRGB EOTF）");
        check(clip.value().slaveMask.descriptor().color.transfer ==
                  ColorSpec::Transfer::linear,
              "slave 遮罩也一样");
        check(clip.value().masterCamera == CameraID{1} &&
                  clip.value().slaveCamera == CameraID{2},
              "两路相机号");
        // 只有遮罩时还不算齐——网格那几样由逐帧入口补。
        check(!clip.value().valid(), "只有遮罩时资源还不算齐");

        auto expected = recipe::loadOq101PanoRectMasks(root);
        check(expected.hasValue(), "直接读一遍遮罩");
        if (expected) {
            check(maskMatches(hostAccess, clip.value().masterMask,
                              expected.value().camera_0_master),
                  "master 遮罩逐字节一致");
            check(maskMatches(hostAccess, clip.value().slaveMask,
                              expected.value().camera_1_slave),
                  "slave 遮罩逐字节一致");
            // 非空性：两路内容不同，否则"接反了"不可观测。
            check(expected.value().camera_0_master.encoded_red !=
                      expected.value().camera_1_slave.encoded_red,
                  "两路遮罩内容不同（接反可观测）");
            // 反向：把 slave 的面拿去与 master 的码值比必须不通过。
            check(!maskMatches(hostAccess, clip.value().slaveMask,
                               expected.value().camera_0_master),
                  "slave 的面不等于 master 的码值");
        }
    }

    // ---- OQ102 的尺寸不同 ----
    {
        auto other = uploadOq101ClipResources(machine, host, root, "oq102");
        check(other.hasValue(), "OQ102 遮罩也装得起来");
        if (other) {
            check(other.value().masterMask.descriptor().width == 1920U,
                  "OQ102 遮罩是 1920×1920");
        }
    }

    // ---- 拒绝 ----
    {
        check(!uploadOq101ClipResources(machine, host, root, "oq103"),
              "认不出的 schema 被拒绝");
        check(!uploadOq101ClipResources(machine, host, root, "oq101",
                                        CameraID{2}, CameraID{2}),
              "两只眼同号被拒绝");
        check(!uploadOq101ClipResources(machine, host, "", "oq101"),
              "空资源根被拒绝");
        check(!uploadOq101ClipResources(machine, BackendDeviceID{99}, root,
                                        "oq101"),
              "不存在的设备被拒绝");
    }

    // ---- 逐帧：网格与七张表 ----
    constexpr std::size_t kMeshWidth = 33U;
    constexpr std::size_t kMeshHeight = 17U;
    const recipe::EisDualCameraCpuMesh mesh =
        makeMesh(kMeshWidth, kMeshHeight, 0.25F);
    {
        recipe::Oq101BindingResources resources = clip.value();
        const Status ok = uploadOq101FrameResources(machine, host, mesh, {},
                                                    resources);
        check(ok.operator bool(),
              "不带补偿表的逐帧上传" +
                  (ok ? std::string() : "：" + ok.error().message()));
        if (ok) {
            check(resources.valid(), "补齐之后资源算齐了");
            check(resources.compensationTables.empty(),
                  "没给补偿视图就不上传表");
            const std::uint64_t expectedBytes =
                static_cast<std::uint64_t>(sizeof(recipe::PanoMeshTexCoord)) *
                kMeshWidth * kMeshHeight;
            check(resources.masterMesh.descriptor().byteSize == expectedBytes,
                  "网格缓冲的字节数");
            // **网格与 texcoord 是同一对面。**
            check(resources.masterMesh.descriptor().byteSize ==
                      resources.masterTexcoord.descriptor().byteSize &&
                      resources.slaveMesh.descriptor().byteSize ==
                          resources.slaveTexcoord.descriptor().byteSize,
                  "texcoord 与网格同尺寸");
            auto masterView = hostAccess.mapReadBuffer(resources.masterMesh);
            auto texcoordView =
                hostAccess.mapReadBuffer(resources.masterTexcoord);
            check(masterView.hasValue() && texcoordView.hasValue(),
                  "读回网格与 texcoord");
            if (masterView && texcoordView) {
                check(std::memcmp(masterView.value()->data(),
                                  mesh.master.data(), expectedBytes) == 0,
                      "master 网格逐字节一致");
                check(masterView.value()->data() ==
                          texcoordView.value()->data(),
                      "texcoord 指向的就是同一块（同一对面）");
            }
            auto slaveView = hostAccess.mapReadBuffer(resources.slaveMesh);
            check(slaveView.hasValue(), "读回 slave 网格");
            if (slaveView) {
                check(std::memcmp(slaveView.value()->data(), mesh.slave.data(),
                                  expectedBytes) == 0,
                      "slave 网格逐字节一致");
                // 反向：两路不接反。
                check(std::memcmp(slaveView.value()->data(),
                                  mesh.master.data(), expectedBytes) != 0,
                      "slave 的缓冲不是 master 的内容");
            }
        }
    }

    // ---- 带补偿表 ----
    {
        recipe::Oq101BindingResources resources = clip.value();
        std::vector<float> storage;
        const ColumnCompensationView compensation =
            makeCompensation(storage, 64U);
        const Status ok = uploadOq101FrameResources(machine, host, mesh,
                                                    compensation, resources);
        check(ok.operator bool(),
              "带补偿表的逐帧上传" +
                  (ok ? std::string() : "：" + ok.error().message()));
        if (ok) {
            check(resources.compensationTables.size() ==
                      recipe::kCompensationTableCount,
                  "七张表都上传了");
            // 槽位顺序由配方那一份决定，这里核对形状：mean_gray 是第 4 张、
            // 宽度等于因子宽度；三张边缘表是 1 宽占位。
            auto packed = recipe::packCompensationTables(compensation);
            check(packed.hasValue(), "手工打包一遍比形状");
            if (packed) {
                bool sameShapes = true;
                for (unsigned slot = 0;
                     slot < recipe::kCompensationTableCount; ++slot) {
                    if (resources.compensationTables[slot]
                            .descriptor()
                            .width != packed.value().descriptors[slot].width ||
                        resources.compensationTables[slot]
                                .descriptor()
                                .channels !=
                            packed.value().descriptors[slot].channels) {
                        sameShapes = false;
                    }
                }
                check(sameShapes, "七张表的形状与打包那一份一致");
            }
        }
    }

    // ---- 逐帧失败不留半份 ----
    {
        recipe::Oq101BindingResources resources = clip.value();
        recipe::EisDualCameraCpuMesh broken = mesh;
        broken.slave.pop_back();
        check(!uploadOq101FrameResources(machine, host, broken, {}, resources),
              "两路长度不等被拒绝");
        check(!resources.valid(), "被拒之后资源里没有半份网格");

        recipe::EisDualCameraCpuMesh mismatched = mesh;
        mismatched.width = kMeshWidth + 1U;
        check(!uploadOq101FrameResources(machine, host, mismatched, {},
                                        resources),
              "点数与宽高不符被拒绝");

        recipe::EisDualCameraCpuMesh empty;
        check(!uploadOq101FrameResources(machine, host, empty, {}, resources),
              "空网格被拒绝");

        // 正向对照：同一份 resources 仍然能被正确的输入补齐。
        check(uploadOq101FrameResources(machine, host, mesh, {}, resources)
                  .operator bool(),
              "换成合法输入之后补齐成功");
        check(resources.valid(), "补齐之后算齐了");
    }

    if (failures == 0) {
        std::printf("  遮罩、网格与七张表都装对了\n");
    }
    return failures == 0 ? 0 : 1;
}
