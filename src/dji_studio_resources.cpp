#include "panostitchkit/dji_studio_resources.hpp"

#include <filesystem>
#include <system_error>
#include <utility>

namespace panostitchkit {
namespace {

namespace fs = std::filesystem;

Result<std::string> canonicalDirectory(const fs::path& path,
                                       const char* label) {
    if (path.empty() || !path.is_absolute()) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 必须是非空绝对路径: " + path.string());
    }
    std::error_code error;
    const fs::path canonical = fs::canonical(path, error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            std::string("无法解析 ") + label + " 的实际路径: " +
                error.message());
    }
    if (!fs::is_directory(canonical, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            std::string(label) + " 不存在或不是目录: " +
                canonical.string());
    }
    return canonical.string();
}

Result<std::string> canonicalFile(const fs::path& path,
                                  const char* label) {
    std::error_code error;
    const fs::path canonical = fs::canonical(path, error);
    if (error) {
        return Status::error(
            ErrorCode::io_error,
            std::string("无法解析 ") + label + " 的实际路径: " +
                error.message());
    }
    if (!fs::is_regular_file(canonical, error)) {
        return Status::error(
            error ? ErrorCode::io_error : ErrorCode::invalid_argument,
            std::string(label) + " 不存在或不是普通文件: " +
                canonical.string());
    }
    return canonical.string();
}

Result<std::string> compiledResourceRoot() {
#if defined(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)
    constexpr const char* kConfiguredRoot =
        PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT;
    if (kConfiguredRoot[0] != '\0') {
        return std::string(kConfiguredRoot);
    }
#endif
    return Status::error(
        ErrorCode::unsupported,
        "构建时未配置 PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT；请显式提供资源根");
}

Result<std::string> resolveDirectoryOverride(
    const std::string& explicit_path,
    const char* label,
    const std::string DjiStudio1145ResourcePaths::*member) {
    if (!explicit_path.empty()) {
        return canonicalDirectory(explicit_path, label);
    }
    auto resources = resolveDjiStudio1145Resources();
    if (!resources) {
        return resources.status();
    }
    return resources.value().*member;
}

}  // namespace

Result<DjiStudio1145ResourcePaths> resolveDjiStudio1145Resources(
    const std::string& resource_root) {
    std::string selected_root = resource_root;
    if (selected_root.empty()) {
        auto configured = compiledResourceRoot();
        if (!configured) {
            return configured.status();
        }
        selected_root = std::move(configured).value();
    }

    auto root = canonicalDirectory(selected_root, "DJI 1.1.45 资源根");
    if (!root) {
        return root.status();
    }
    const fs::path canonical_root(root.value());
    const fs::path case_root =
        canonical_root / "Stitcher-Mac.bundle/case_00";
    const fs::path hp_root = canonical_root / "ml_fis.framework/Resources";

    auto canonical_case = canonicalDirectory(case_root, "Stitcher case_00");
    if (!canonical_case) return canonical_case.status();
    auto ai_model = canonicalDirectory(
        case_root / "ai_stitcher_model", "AI 模型根目录");
    if (!ai_model) return ai_model.status();
    auto remap_0 = canonicalFile(case_root / "remap_0.bin", "remap_0.bin");
    if (!remap_0) return remap_0.status();
    auto remap_1 = canonicalFile(case_root / "remap_1.bin", "remap_1.bin");
    if (!remap_1) return remap_1.status();
    auto legacy_model = canonicalFile(
        case_root / "model_v1.0.1_96x960.bin",
        "model_v1.0.1_96x960.bin");
    if (!legacy_model) return legacy_model.status();
    auto hp_model = canonicalDirectory(
        hp_root / "model", "HighPrecision 模型根目录");
    if (!hp_model) return hp_model.status();
    auto hp_config = canonicalDirectory(
        hp_root / "cfg", "HighPrecision 配置根目录");
    if (!hp_config) return hp_config.status();
    // 私有 EIS 只供旧研究 Host 使用；纯算法资源包不必携带它。
    std::string eis_runtime;
    std::error_code runtime_error;
    const fs::path runtime_path = canonical_root / "runtime/PanoPreview.full.bundle";
    const bool has_runtime = fs::exists(runtime_path, runtime_error);
    if (runtime_error) {
        return Status::error(ErrorCode::io_error,
                             "无法检查可选 EIS oracle bundle: " + runtime_error.message());
    }
    if (has_runtime) {
        auto canonical_runtime = canonicalFile(runtime_path, "PanoPreview EIS oracle bundle");
        if (!canonical_runtime) return canonical_runtime.status();
        eis_runtime = std::move(canonical_runtime).value();
    }

    DjiStudio1145ResourcePaths paths;
    paths.root = std::move(root).value();
    paths.stitcher_case_root = std::move(canonical_case).value();
    paths.ai_model_root = std::move(ai_model).value();
    paths.remap_0 = std::move(remap_0).value();
    paths.remap_1 = std::move(remap_1).value();
    paths.legacy_mnn_model = std::move(legacy_model).value();
    paths.high_precision_model_root = std::move(hp_model).value();
    paths.high_precision_config_root = std::move(hp_config).value();
    paths.eis_runtime_bundle = std::move(eis_runtime);
    return paths;
}

Result<std::string> resolveDjiStudio1145AiModelRoot(
    const std::string& explicit_model_root) {
    return resolveDirectoryOverride(
        explicit_model_root,
        "DJI 1.1.45 AI 模型根目录",
        &DjiStudio1145ResourcePaths::ai_model_root);
}

Result<std::string> resolveDjiStudio1145HighPrecisionModelRoot(
    const std::string& explicit_model_root) {
    return resolveDirectoryOverride(
        explicit_model_root,
        "DJI 1.1.45 HighPrecision 模型根目录",
        &DjiStudio1145ResourcePaths::high_precision_model_root);
}

Result<std::string> resolveDjiStudio1145HighPrecisionConfigRoot(
    const std::string& explicit_config_root) {
    return resolveDirectoryOverride(
        explicit_config_root,
        "DJI 1.1.45 HighPrecision 配置根目录",
        &DjiStudio1145ResourcePaths::high_precision_config_root);
}

}  // namespace panostitchkit
