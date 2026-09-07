#pragma once

#include <string>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 外部 DJI Studio 1.1.45（build 26798）研究资源的固定目录布局。
// 这里只描述可安全重定位的数据文件；framework、dylib 与实际由
// DualStitcher 自行加载的 default.metallib 不属于该资源包。
struct DjiStudio1145ResourcePaths {
    std::string root;
    std::string stitcher_case_root;
    std::string ai_model_root;
    std::string remap_0;
    std::string remap_1;
    std::string legacy_mnn_model;
    std::string high_precision_model_root;
    std::string high_precision_config_root;
    // 从同版本 PanoPreview arm64 slice 派生的可 dlopen MH_BUNDLE，仅供
    // fail-closed EIS Runtime Host 调用正式 D/E 数值 ABI；纯数据资源包可省略，
    // 不存在时返回空字符串。正式 OQ101 增稳不再使用该 bundle。
    std::string eis_runtime_bundle;
};

// resource_root 非空时优先使用调用方给出的版本资源根；为空时使用构建期
// PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT（默认空；旧版资源已不随仓库提供）。
// 未提供资源时返回 unsupported。解析结果全部是已存在对象的 canonical
// 绝对路径。本函数只校验固定目录布局与文件类型，不把“同名文件存在”冒充
// 版本指纹校验；外部旧版快照应先运行 verify-dji-resources-1145，具体 Host 还会校验其
// 实际依赖的 SHA-256。校验完成到 Host/loader 使用结束之间，调用方不得替换或
// 修改资源树。本函数不搜索 /Applications、当前工作目录或环境变量，也不把
// 其他版本当作回退。
Result<DjiStudio1145ResourcePaths> resolveDjiStudio1145Resources(
    const std::string& resource_root = {});

// 以下三个便捷解析器允许调用方显式覆盖到对应子目录；显式路径为空时才使用
// 上述版本锁定资源包。这里只解析并检查目录类型，具体 Host 仍会逐文件校验
// DJI Studio 1.1.45 的 SHA-256 指纹。
Result<std::string> resolveDjiStudio1145AiModelRoot(
    const std::string& explicit_model_root = {});
Result<std::string> resolveDjiStudio1145HighPrecisionModelRoot(
    const std::string& explicit_model_root = {});
Result<std::string> resolveDjiStudio1145HighPrecisionConfigRoot(
    const std::string& explicit_config_root = {});

}  // namespace panostitchkit
