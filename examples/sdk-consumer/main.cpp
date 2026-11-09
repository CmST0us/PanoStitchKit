// 安装出来的 SDK 能不能被外部工程用起来。
//
// 它覆盖包里最容易错的三件事：导出的 target 名、头文件路径、以及配置文件里
// 那几条算出来的资源路径。
//
// 入口是两个：`PanoStitchKit::Assembly`（组合根，把一条链装起来）与
// `PanoStitchKit::Kit`（会话 API）。其余 target 是它们的实现细节，装出去只是因为
// 静态库的传递依赖必须在同一个 export set 里。
#include <filesystem>
#include <iostream>

#include "pano/assembly/machine.hpp"
#include "pano/assembly/studio1211.hpp"
#include "pano/recipes/studio1211/resources.hpp"
#include "resource_config.hpp"

int main() {
    // 资源根来自配置文件算出来的那条路径：包搬走之后它必须跟着搬。
    auto resources =
        pano::recipes::studio1211::resolveStudio1211Resources(SDK_RESOURCE_ROOT);
    if (!resources) {
        std::cerr << resources.error().message() << '\n';
        return 1;
    }
    std::cout << "resources=" << resources.value().root << '\n';

    // 探一次这台机器。**它不需要素材**，所以在任何机器上都跑得完；失败说明装出来的
    // 库连不上或者头文件不匹配，而那正是这个程序要抓的。
    auto machine = pano::assembly::Machine::probe();
    if (!machine) {
        std::cerr << machine.error().message() << '\n';
        return 1;
    }
    std::cout << "machine_backends=" << machine.value()->report().size() << '\n';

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
