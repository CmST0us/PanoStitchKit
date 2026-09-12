// 迁移等价性对照：算法资源根的解析，以及两张 PanoRect 遮罩。
//
// 这一层只有路径与字节，没有运算。但它是**唯一一处新链还在靠旧实现读素材的地方**
// ——在它之前，`Oq101BindingResources` 的两张遮罩只能由用例手工造。
//
// 两处故意的差别，都在这里断言：
//
//   1. **新的解析器不回退到构建期常量。** 旧实现在资源根为空时用
//      `PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT`；新架构里资源根是配置的一部分，
//      回退会把"用哪份素材"藏进编译。所以空根在两边的**成败判断不同**，而那是
//      有意的，必须被写下来。
//   2. **新的加载器只有 1.2.11 那一套结果。** 旧实现留着"先按 1.1.45 读、再交换
//      两路并清掉 sRGB 采样"的两步写法；新的直接写最终映射。逐字节相同即等价。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdio>
#include <system_error>
#include <unistd.h>
#include <filesystem>
#include <string>

#include "panostitchkit/dji_studio_resources.hpp"
#include "panostitchkit/pano_rect.hpp"

#include "pano/recipes/studio1211/resources.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

bool sameMask(const panostitchkit::DjiPanoRectSrgbMask& a,
              const recipe::PanoRectSrgbMask& b) {
    return a.width == b.width && a.height == b.height &&
           a.srgb_sampling == b.srgb_sampling && a.encoded_red == b.encoded_red;
}

std::string resourceRoot() {
#if defined(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)
    return PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT;
#else
    return {};
#endif
}

}  // namespace

int main() {
    std::printf("算法资源根与 PanoRect 遮罩的迁移对照\n");

    const std::string root = resourceRoot();
    if (root.empty() || !std::filesystem::is_directory(root)) {
        std::printf("\n这台机器上没有 1.2.11 资源根，跳过\n");
        return 77;
    }

    // ---- 路径解析 ----
    {
        auto want = panostitchkit::resolveDjiStudio1145Resources(root);
        auto got = recipe::resolveStudio1211Resources(root);
        check(want.ok() == got.operator bool(), "解析的成败判断一致");
        if (want.ok() && got) {
            check(want.value().root == got.value().root, "资源根一致");
            check(want.value().stitcher_case_root == got.value().stitcherCaseRoot,
                  "case_00 一致");
            check(want.value().ai_model_root == got.value().aiModelRoot,
                  "AI 模型根一致");
            check(want.value().remap_0 == got.value().remap0, "remap_0 一致");
            check(want.value().remap_1 == got.value().remap1, "remap_1 一致");
            check(want.value().legacy_mnn_model == got.value().legacyMnnModel,
                  "旧 MNN 模型一致");
            check(want.value().high_precision_model_root ==
                      got.value().highPrecisionModelRoot,
                  "HighPrecision 模型根一致");
            check(want.value().high_precision_config_root ==
                      got.value().highPrecisionConfigRoot,
                  "HighPrecision 配置根一致");
            // 非空性：解析出来的路径不能是空串，否则上面八条会在"两边都空"上过。
            check(!got.value().root.empty() &&
                      !got.value().stitcherCaseRoot.empty() &&
                      !got.value().remap0.empty(),
                  "解析出来的路径不是空串");
            // canonical：必须是绝对路径。
            check(std::filesystem::path(got.value().root).is_absolute(),
                  "资源根是绝对路径");
        }
    }

    // ---- 空根：这是**故意的差别** ----
    {
        auto got = recipe::resolveStudio1211Resources({});
        check(!got, "新解析器拒绝空的资源根");
        // 旧实现这里会去看构建期常量。它在这个构建里配的是 1.1.45 的根（默认空），
        // 所以通常也失败——但**失败的理由不同**，而且一旦有人配上那个常量，两边
        // 就会分叉。这一条断言的是"新的那条路与那个常量无关"。
        auto legacy = panostitchkit::resolveDjiStudio1145Resources({});
        check(!legacy.ok() || legacy.value().root != root,
              "旧实现的空根回退与这次给的根无关");
    }

    // ---- 不存在的根、以及拿文件当目录 ----
    {
        check(!recipe::resolveStudio1211Resources(root + "/does-not-exist"),
              "不存在的根被拒绝");
        const std::string aFile =
            (std::filesystem::path(root) / "SHA256SUMS").string();
        if (std::filesystem::is_regular_file(aFile)) {
            check(!recipe::resolveStudio1211Resources(aFile),
                  "拿一个普通文件当资源根被拒绝");
        }
        check(!recipe::resolveStudio1211Resources("relative/path"),
              "不存在的相对路径被拒绝");
    }

    // ---- 布局检查：用一棵**合成的**空树，让每一条检查都单独可观测 ----
    //
    // 拿真树去试不行：把真树的根换成一个文件之后，后面每一级路径都解析不出来，
    // 于是"是不是目录"这条检查怎么改都还是拒。只有在一棵别的地方都合法、只有
    // 一处类型不对的树上，那一条检查才是唯一能拦住它的。第一版就是拿真树试的，
    // 四条拒绝路径的变异一个都没红。
    {
        namespace fs = std::filesystem;
        std::error_code ignored;
        const fs::path base =
            fs::temp_directory_path() /
            ("psk-mask-layout-" + std::to_string(::getpid()));
        fs::remove_all(base, ignored);

        const auto build = [&]() {
            fs::create_directories(base / "Stitcher-Mac.bundle/case_00/ai_stitcher_model", ignored);
            fs::create_directories(base / "ml_fis.framework/Resources/model", ignored);
            fs::create_directories(base / "ml_fis.framework/Resources/cfg", ignored);
            for (const char* name : {"remap_0.bin", "remap_1.bin",
                                     "model_v1.0.1_96x960.bin"}) {
                std::FILE* file = std::fopen(
                    (base / "Stitcher-Mac.bundle/case_00" / name).c_str(), "wb");
                if (file != nullptr) std::fclose(file);
            }
        };
        build();
        // 只查类型不查内容，所以一棵空树也该通过——**正向对照**。
        check(recipe::resolveStudio1211Resources(base.string()).hasValue(),
              "布局齐备的空树被接受");

        // ai_stitcher_model 换成普通文件：只有"是不是目录"拦得住。
        fs::remove_all(base / "Stitcher-Mac.bundle/case_00/ai_stitcher_model",
                       ignored);
        {
            std::FILE* file = std::fopen(
                (base / "Stitcher-Mac.bundle/case_00/ai_stitcher_model").c_str(),
                "wb");
            if (file != nullptr) std::fclose(file);
        }
        check(!recipe::resolveStudio1211Resources(base.string()),
              "AI 模型根是普通文件时被拒绝");
        fs::remove(base / "Stitcher-Mac.bundle/case_00/ai_stitcher_model",
                   ignored);
        fs::create_directories(
            base / "Stitcher-Mac.bundle/case_00/ai_stitcher_model", ignored);

        // remap_0.bin 换成目录：只有"是不是普通文件"拦得住。
        fs::remove(base / "Stitcher-Mac.bundle/case_00/remap_0.bin", ignored);
        fs::create_directories(base / "Stitcher-Mac.bundle/case_00/remap_0.bin",
                               ignored);
        check(!recipe::resolveStudio1211Resources(base.string()),
              "remap_0.bin 是目录时被拒绝");
        fs::remove_all(base / "Stitcher-Mac.bundle/case_00/remap_0.bin", ignored);
        {
            std::FILE* file = std::fopen(
                (base / "Stitcher-Mac.bundle/case_00/remap_0.bin").c_str(), "wb");
            if (file != nullptr) std::fclose(file);
        }
        check(recipe::resolveStudio1211Resources(base.string()).hasValue(),
              "改回来之后又被接受（两条拒绝都不是恒假）");

        // **相对路径**：切到父目录再用最后一段。这时那条路径是解析得出来的，
        // 所以只有 `is_absolute` 这一条拦得住——不拦就会相对当前工作目录解析，
        // 而那取决于谁在什么目录下跑。
        const fs::path previous = fs::current_path(ignored);
        fs::current_path(base.parent_path(), ignored);
        check(!recipe::resolveStudio1211Resources(base.filename().string()),
              "能解析出来的相对路径也被拒绝");
        fs::current_path(previous, ignored);

        // 空根：`canonicalDirectory` 的非空检查也会拒，所以这条显式检查换来的是
        // **说得清的理由**。断言那句理由，它才不是死代码。
        auto empty = recipe::resolveStudio1211Resources({});
        check(!empty, "空根被拒绝");
        if (!empty) {
            check(empty.error().message().find("显式") != std::string::npos,
                  "空根的理由说的是『必须显式给出』，不是『不是绝对路径』");
        }

        fs::remove_all(base, ignored);
    }

    // ---- 两张遮罩逐字节 ----
    {
        auto want = panostitchkit::loadDjiStudio101PanoRectMasks1211(root);
        auto got = recipe::loadOq101PanoRectMasks(root);
        check(want.ok() == got.operator bool(), "OQ101 遮罩的成败判断一致");
        if (want.ok() && got) {
            check(sameMask(want.value().camera_0_master,
                           got.value().camera_0_master),
                  "OQ101 master 遮罩逐字节一致");
            check(sameMask(want.value().camera_1_slave,
                           got.value().camera_1_slave),
                  "OQ101 slave 遮罩逐字节一致");
            // 非空性与"两路真的不同"：两路相同的话"绑反了"不可观测。
            check(got.value().camera_0_master.encoded_red.size() ==
                      3840U * 3840U,
                  "OQ101 遮罩是 3840×3840");
            check(got.value().camera_0_master.encoded_red !=
                      got.value().camera_1_slave.encoded_red,
                  "OQ101 两路遮罩的内容不同（绑反可观测）");
            check(!got.value().camera_0_master.srgb_sampling &&
                      !got.value().camera_1_slave.srgb_sampling,
                  "OQ101 两路都不过 sRGB EOTF");
            // 反向：**新的那一路真的是 r→master**。直接读文件比一遍。
            auto direct = recipe::loadPanoRectSrgbMaskGzip(
                (std::filesystem::path(got.value().camera_0_master.encoded_red
                                           .empty()
                                           ? root
                                           : root) /
                 "Stitcher-Mac.bundle/case_00/"
                 "101_mask_fisheye_91_8_r.mtk-bgra8-srgb-r.bin.gz")
                    .string(),
                3840U, 3840U);
            check(direct.hasValue(), "直接读 r 那一张");
            if (direct) {
                check(direct.value().encoded_red ==
                          got.value().camera_0_master.encoded_red,
                      "master 绑的是 ..._r 那一张");
                check(direct.value().encoded_red !=
                          got.value().camera_1_slave.encoded_red,
                      "slave 绑的不是 ..._r 那一张");
            }
        }
    }
    {
        auto want = panostitchkit::loadDjiStudio102PanoRectMasks1211(root);
        auto got = recipe::loadOq102PanoRectMasks(root);
        check(want.ok() == got.operator bool(), "OQ102 遮罩的成败判断一致");
        if (want.ok() && got) {
            check(sameMask(want.value().camera_0_master,
                           got.value().camera_0_master),
                  "OQ102 master 遮罩逐字节一致");
            check(sameMask(want.value().camera_1_slave,
                           got.value().camera_1_slave),
                  "OQ102 slave 遮罩逐字节一致");
            check(got.value().camera_0_master.encoded_red.size() ==
                      1920U * 1920U,
                  "OQ102 遮罩是 1920×1920（不是 OQ101 的 3840）");
            check(got.value().camera_0_master.encoded_red !=
                      got.value().camera_1_slave.encoded_red,
                  "OQ102 两路遮罩的内容不同");
        }
    }

    if (failures == 0) {
        std::printf("  路径与两组遮罩都与旧实现一致\n");
    }
    return failures == 0 ? 0 : 1;
}
