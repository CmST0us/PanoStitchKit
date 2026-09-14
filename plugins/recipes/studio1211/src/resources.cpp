#include "pano/recipes/studio1211/resources.hpp"

#include <filesystem>
#include <system_error>
#include <utility>

namespace pano::recipes::studio1211 {
namespace {

namespace fs = std::filesystem;

// OQ101 的两张遮罩是 3840×3840，OQ102 的是 1920×1920。**不是同一个常量**：
// 用错一个不会报错，解压长度校验会先失败，但失败信息会指向"文件坏了"而不是
// "机型选错了"。
constexpr std::size_t kOq101MaskDimension = 3840U;
constexpr std::size_t kOq102MaskDimension = 1920U;

constexpr const char* kOq101MasterMask =
    "101_mask_fisheye_91_8_r.mtk-bgra8-srgb-r.bin.gz";
constexpr const char* kOq101SlaveMask =
    "101_mask_fisheye_91_8_l.mtk-bgra8-srgb-r.bin.gz";
constexpr const char* kOq102MasterMask = "102_mask_00.mtk-r8.bin.gz";
constexpr const char* kOq102SlaveMask = "102_mask_01.mtk-r8.bin.gz";

Result<std::string> canonicalDirectory(const fs::path& path, const char* label) {
    if (path.empty() || !path.is_absolute()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         std::string(label) + " 必须是非空绝对路径")
            .with("path", path.string());
    }
    std::error_code error;
    const fs::path canonical = fs::canonical(path, error);
    if (error) {
        return makeError(domain::contracts, ErrorCode::ioError,
                         std::string("无法解析 ") + label + " 的实际路径")
            .with("path", path.string())
            .with("reason", error.message());
    }
    if (!fs::is_directory(canonical, error)) {
        return makeError(domain::contracts,
                         error ? ErrorCode::ioError : ErrorCode::invalidArgument,
                         std::string(label) + " 不存在或不是目录")
            .with("path", canonical.string());
    }
    return canonical.string();
}

Result<std::string> canonicalFile(const fs::path& path, const char* label) {
    std::error_code error;
    const fs::path canonical = fs::canonical(path, error);
    if (error) {
        return makeError(domain::contracts, ErrorCode::ioError,
                         std::string("无法解析 ") + label + " 的实际路径")
            .with("path", path.string())
            .with("reason", error.message());
    }
    if (!fs::is_regular_file(canonical, error)) {
        return makeError(domain::contracts,
                         error ? ErrorCode::ioError : ErrorCode::invalidArgument,
                         std::string(label) + " 不存在或不是普通文件")
            .with("path", canonical.string());
    }
    return canonical.string();
}

Result<PanoRectMaskPair> loadMaskPair(const std::string& resourceRoot,
                                      const char* masterName,
                                      const char* slaveName,
                                      std::size_t dimension) {
    auto resources = resolveStudio1211Resources(resourceRoot);
    if (!resources) return std::move(resources).error();
    const fs::path caseRoot(resources.value().stitcherCaseRoot);
    auto master = loadPanoRectSrgbMaskGzip((caseRoot / masterName).string(),
                                           dimension, dimension);
    if (!master) return std::move(master).error();
    auto slave = loadPanoRectSrgbMaskGzip((caseRoot / slaveName).string(),
                                          dimension, dimension);
    if (!slave) return std::move(slave).error();
    PanoRectMaskPair pair;
    pair.camera_0_master = std::move(master).value();
    pair.camera_1_slave = std::move(slave).value();
    // 1.2.11 的两路都按 UNORM 采样：**不过 sRGB EOTF**。派生文件里存的是
    // MTKTextureLoader 实际上传的码值，再过一次 EOTF 会让遮罩整体变亮。
    pair.camera_0_master.srgb_sampling = false;
    pair.camera_1_slave.srgb_sampling = false;
    return pair;
}

}  // namespace

Result<std::string> resolveStudio1211OrdinaryModel(const std::string& resourceRoot) {
    auto paths = resolveStudio1211Resources(resourceRoot);
    if (!paths) return std::move(paths).error();
    return canonicalDirectory(fs::path(paths.value().aiModelRoot) /
        "abc023476389def0.mlmodelc", "普通 Core ML 模型");
}

Result<Studio1211ResourcePaths> resolveStudio1211Resources(
    const std::string& resourceRoot) {
    if (resourceRoot.empty()) {
        // **不回退到构建期常量。** 见头文件那一段：回退会把"用哪份素材"藏进编译。
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "算法资源根必须显式给出，没有默认搜索路径");
    }
    auto root = canonicalDirectory(resourceRoot, "算法资源根");
    if (!root) return std::move(root).error();
    const fs::path canonicalRoot(root.value());
    const fs::path caseRoot = canonicalRoot / "Stitcher-Mac.bundle/case_00";
    const fs::path highPrecisionRoot =
        canonicalRoot / "ml_fis.framework/Resources";

    auto stitcherCase = canonicalDirectory(caseRoot, "Stitcher case_00");
    if (!stitcherCase) return std::move(stitcherCase).error();
    auto aiModel =
        canonicalDirectory(caseRoot / "ai_stitcher_model", "AI 模型根目录");
    if (!aiModel) return std::move(aiModel).error();
    auto remap0 = canonicalFile(caseRoot / "remap_0.bin", "remap_0.bin");
    if (!remap0) return std::move(remap0).error();
    auto remap1 = canonicalFile(caseRoot / "remap_1.bin", "remap_1.bin");
    if (!remap1) return std::move(remap1).error();
    auto legacyModel = canonicalFile(caseRoot / "model_v1.0.1_96x960.bin",
                                     "model_v1.0.1_96x960.bin");
    if (!legacyModel) return std::move(legacyModel).error();
    auto highPrecisionModel = canonicalDirectory(highPrecisionRoot / "model",
                                                 "HighPrecision 模型根目录");
    if (!highPrecisionModel) return std::move(highPrecisionModel).error();
    auto highPrecisionConfig = canonicalDirectory(highPrecisionRoot / "cfg",
                                                  "HighPrecision 配置根目录");
    if (!highPrecisionConfig) return std::move(highPrecisionConfig).error();

    Studio1211ResourcePaths paths;
    paths.root = std::move(root).value();
    paths.stitcherCaseRoot = std::move(stitcherCase).value();
    paths.aiModelRoot = std::move(aiModel).value();
    paths.remap0 = std::move(remap0).value();
    paths.remap1 = std::move(remap1).value();
    paths.legacyMnnModel = std::move(legacyModel).value();
    paths.highPrecisionModelRoot = std::move(highPrecisionModel).value();
    paths.highPrecisionConfigRoot = std::move(highPrecisionConfig).value();
    return paths;
}

Result<PanoRectMaskPair> loadOq101PanoRectMasks(
    const std::string& resourceRoot) {
    return loadMaskPair(resourceRoot, kOq101MasterMask, kOq101SlaveMask,
                        kOq101MaskDimension);
}

Result<PanoRectMaskPair> loadOq102PanoRectMasks(
    const std::string& resourceRoot) {
    return loadMaskPair(resourceRoot, kOq102MasterMask, kOq102SlaveMask,
                        kOq102MaskDimension);
}

}  // namespace pano::recipes::studio1211
