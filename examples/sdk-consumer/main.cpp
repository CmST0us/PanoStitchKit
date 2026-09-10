#include "panostitchkit/dji_studio_resources.hpp"
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "resource_config.hpp"
#include <filesystem>
#include <iostream>

int main() {
    panostitchkit::DjiOq101Main10StitcherOptions options;
    options.resource_root = SDK_RESOURCE_ROOT;
    // The resolver retains its original API name; the explicit path selects
    // the packaged 1.2.11 layout, as it does inside the source stitcher.
    auto resources = panostitchkit::resolveDjiStudio1145Resources(options.resource_root);
    if (!resources) {
        std::cerr << resources.status().message << '\n';
        return 1;
    }
    std::cout << "resources=" << resources.value().root << '\n';
#ifdef __APPLE__
    if (!std::filesystem::is_directory(SDK_COREML_MODEL)) {
        std::cerr << "Missing packaged Core ML model: " << SDK_COREML_MODEL << '\n';
        return 1;
    }
    std::cout << "coreml_model=" << SDK_COREML_MODEL << '\n';
#else
    std::cout << "models=" << SDK_MODEL_ROOT << '\n';
#endif
}
