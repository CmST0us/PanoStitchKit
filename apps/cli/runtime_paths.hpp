#pragma once
#include "runtime_config.hpp"
#include "panostitchkit/dji_studio_resources.hpp"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace psk_cli {
inline std::filesystem::path executableDirectory() {
#if defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size);
    if (_NSGetExecutablePath(buffer.data(), &size) != 0)
        throw std::runtime_error("Cannot locate the running executable");
    return std::filesystem::canonical(buffer.data()).parent_path();
#else
    return std::filesystem::canonical("/proc/self/exe").parent_path();
#endif
}
inline std::string defaultDirectory(const char* environment, const char* installed,
                                    const char* source) {
    if (const char* value = std::getenv(environment); value && *value)
        return std::filesystem::absolute(value).string();
    const auto directory = executableDirectory() / installed;
    if (std::filesystem::is_directory(directory))
        return std::filesystem::canonical(directory).string();
    return source;
}
inline std::string resourceRoot() {
    return defaultDirectory("PANOSTITCHKIT_RESOURCE_ROOT", PSK_INSTALL_RESOURCE_REL,
                            PSK_BUILD_RESOURCE_ROOT);
}
inline std::string modelRoot() {
    return defaultDirectory("PANOSTITCHKIT_MODEL_ROOT", PSK_INSTALL_MODEL_REL,
                            PSK_BUILD_MODEL_ROOT);
}
inline std::string rknnModel() {
    return (std::filesystem::path(modelRoot()) / "ordinary-fp16.rknn").string();
}
inline int checkResources() {
    auto result = panostitchkit::resolveDjiStudio1145Resources(resourceRoot());
    if (!result) throw std::runtime_error(result.status().message);
    std::cout << "resources=" << result.value().root << '\n';
#if defined(__APPLE__)
    const auto coreml_model = std::filesystem::path(result.value().ai_model_root) /
                              "abc023476389def0.mlmodelc";
    if (!std::filesystem::is_directory(coreml_model))
        throw std::runtime_error("Missing Core ML model: " + coreml_model.string());
    std::cout << "coreml_model=" << coreml_model.string() << '\n';
#else
    if (!std::filesystem::is_regular_file(rknnModel()))
        throw std::runtime_error("Missing RKNN model: " + rknnModel());
    std::cout << "rknn_model=" << rknnModel() << '\n';
#endif
    std::cout << "PanoStitchKit " << PSK_VERSION << " platform=" << PSK_PLATFORM << '\n';
    return 0;
}
} // namespace psk_cli
