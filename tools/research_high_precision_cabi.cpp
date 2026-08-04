// DJI Studio 1.1.45 arm64 ml_fis C ABI 独立验证工具。
//
// 本工具不经过 DualStitcher/Metal，用调用方显式给出的动态库和资源目录直接
// 执行 StepA 与 StepB。它用于证明正式 HighPrecision Host 模块采用的结构布局、
// 首帧标志和紧密 BGRA8 字节语义，而不是正式 SDK 的默认资源发现机制。

#include <dlfcn.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// set_src_image_param 会复制完整 32 字节；ParamInit 和 GetInfo 对下列偏移的
// 访问已经由 arm64 指令流确认。
struct MlImageParam {
    std::int32_t pixel_type = 2;
    std::int32_t reserved = 0;
    std::uint64_t width = 0;
    std::uint64_t height = 0;
    std::uint64_t row_stride = 0;
};

// PISFlowHp 传入 ml_fis 时的实际成员顺序是配置、模型、日志。
struct MlConfigParam {
    const char* config_root = nullptr;
    const char* model_root = nullptr;
    const char* log_root = nullptr;
};

struct MlImageSize {
    std::uint64_t width = 0;
    std::uint64_t height = 0;
};

static_assert(sizeof(MlImageParam) == 32);
static_assert(offsetof(MlImageParam, width) == 8);
static_assert(offsetof(MlImageParam, height) == 16);
static_assert(offsetof(MlImageParam, row_stride) == 24);
static_assert(sizeof(MlConfigParam) == 24);
static_assert(sizeof(MlImageSize) == 16);

using InitFunction = int (*)(MlImageParam*, MlConfigParam*, void**);
using GetInfoFunction = int (*)(void*, MlImageParam*, MlImageSize*);
using StepAFunction = int (*)(void*, void*, void*, bool, void*, void*);
using StepBFunction = int (*)(void*, void*, void*, bool, void*);
using DeinitFunction = int (*)(void*);

struct Options {
    std::string library;
    std::string dependency;
    std::string model_root;
    std::string config_root;
    std::string log_root;
    int width = 3840;
    int height = 384;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parsePositive(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        fail(std::string("无效的 ") + name + ": " + text);
    }
    return static_cast<int>(value);
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc;) {
        const std::string argument = argv[index++];
        auto next = [&](const char* name) -> const char* {
            if (index >= argc) {
                fail(std::string(name) + " 缺少参数");
            }
            return argv[index++];
        };
        if (argument == "--library") {
            options.library = next("--library");
        } else if (argument == "--dependency") {
            options.dependency = next("--dependency");
        } else if (argument == "--model-root") {
            options.model_root = next("--model-root");
        } else if (argument == "--config-root") {
            options.config_root = next("--config-root");
        } else if (argument == "--log-root") {
            options.log_root = next("--log-root");
        } else if (argument == "--width") {
            options.width = parsePositive(next("--width"), "width");
        } else if (argument == "--height") {
            options.height = parsePositive(next("--height"), "height");
        } else {
            fail("未知参数: " + argument);
        }
    }
    if (options.library.empty() || options.dependency.empty() ||
        options.model_root.empty() || options.config_root.empty() ||
        options.log_root.empty()) {
        fail("必须显式提供 --library、--dependency、--model-root、"
             "--config-root 和 --log-root");
    }
    return options;
}

template <typename Function>
Function loadSymbol(void* image, const char* name) {
    dlerror();
    void* symbol = dlsym(image, name);
    const char* error = dlerror();
    if (error != nullptr || symbol == nullptr) {
        fail(std::string("缺少 C ABI 符号 ") + name + ": " +
             (error == nullptr ? "未知错误" : error));
    }
    return reinterpret_cast<Function>(symbol);
}

std::vector<std::uint8_t> makeInput(int width, int height, bool second) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int sx = second ? (x + 7) % width : x;
            const int sy = second ? (y + 3) % height : y;
            const int checker = ((sx / 17) ^ (sy / 13)) & 1;
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            bytes[offset + 0] = static_cast<std::uint8_t>(
                (sx * 5 + sy * 3 + checker * 71 + (second ? 11 : 0)) & 255);
            bytes[offset + 1] = static_cast<std::uint8_t>(
                (sx * 2 + sy * 7 + checker * 43 + (second ? 19 : 0)) & 255);
            bytes[offset + 2] = static_cast<std::uint8_t>(
                (sx * 11 + sy + checker * 29 + (second ? 23 : 0)) & 255);
            bytes[offset + 3] = 255;
        }
    }
    return bytes;
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        std::filesystem::create_directories(options.log_root);

        // ml_fis 的 arm64 slice 依赖 @rpath/libdInfer.dylib。先按调用方显式
        // 路径全局加载，避免研究工具依赖 DYLD_LIBRARY_PATH 或应用安装位置。
        void* dependency = dlopen(options.dependency.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (dependency == nullptr) {
            fail(std::string("无法加载显式依赖库: ") + dlerror());
        }
        void* image = dlopen(options.library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (image == nullptr) {
            fail(std::string("无法加载 ml_fis: ") + dlerror());
        }

        const auto initialize =
            loadSymbol<InitFunction>(image, "ML_ImageStitcherInit");
        const auto get_info =
            loadSymbol<GetInfoFunction>(image, "ML_GetStitcherImageInfo");
        const auto step_a =
            loadSymbol<StepAFunction>(image, "ML_ImageStitcherProcessStepA");
        const auto step_b =
            loadSymbol<StepBFunction>(image, "ML_ImageStitcherProcessStepB");
        const auto deinitialize =
            loadSymbol<DeinitFunction>(image, "ML_ImageStitcherDeInit");

        MlImageParam source;
        // 产品向 C ABI 描述的是双鱼眼完整画布：宽为双鱼眼宽，高为单鱼眼
        // 边长。fis_cfg 的 slice_ratio=0.2 再把它变成实际 seam 高。
        source.width = static_cast<std::uint64_t>(options.width);
        source.height = source.width / 2U;
        source.row_stride = source.width * 4U;
        MlConfigParam config{
            options.config_root.c_str(),
            options.model_root.c_str(),
            options.log_root.c_str(),
        };
        void* handle = nullptr;
        const int init_result = initialize(&source, &config, &handle);
        std::cout << "init=" << init_result << " handle=" << handle << '\n';
        if (init_result != 0 || handle == nullptr) {
            fail("ML_ImageStitcherInit 失败");
        }

        MlImageParam destination;
        MlImageSize expected;
        const int info_result = get_info(handle, &destination, &expected);
        std::cout << "get_info=" << info_result
                  << " dst_type=" << destination.pixel_type
                  << " dst=" << destination.width << 'x' << destination.height
                  << " dst_stride=" << destination.row_stride
                  << " expected=" << expected.width << 'x' << expected.height
                  << '\n';
        if (info_result != 0 || destination.pixel_type != 2 ||
            destination.width == 0 || destination.height == 0 ||
            destination.row_stride != destination.width * 4U ||
            expected.width != static_cast<std::uint64_t>(options.width) ||
            expected.height != static_cast<std::uint64_t>(options.height)) {
            deinitialize(handle);
            fail("ML_GetStitcherImageInfo 返回了不符合已恢复 ABI 的布局");
        }

        auto first = makeInput(options.width, options.height, false);
        auto second = makeInput(options.width, options.height, true);
        const std::size_t output_size =
            static_cast<std::size_t>(destination.row_stride) *
            static_cast<std::size_t>(destination.height);
        std::vector<std::uint8_t> warped_first(output_size);
        std::vector<std::uint8_t> warped_second(output_size);
        std::vector<std::uint8_t> stitched(output_size);

        const bool first_frame = true;
        const int step_a_result = step_a(
            handle, first.data(), second.data(), first_frame,
            warped_first.data(), warped_second.data());
        std::cout << "step_a=" << step_a_result << '\n';
        if (step_a_result != 0) {
            deinitialize(handle);
            fail("ML_ImageStitcherProcessStepA 失败");
        }
        const int step_b_result = step_b(
            handle, warped_first.data(), warped_second.data(), first_frame,
            stitched.data());
        std::cout << "step_b=" << step_b_result << '\n';
        const int deinit_result = deinitialize(handle);
        std::cout << "deinit=" << deinit_result << '\n';
        if (step_b_result != 0) {
            fail("ML_ImageStitcherProcessStepB 失败");
        }

        std::cout << "output=" << destination.width << 'x'
                  << destination.height << " fnv1a64=0x"
                  << std::hex << std::setw(16) << std::setfill('0')
                  << fnv1a64(stitched) << std::dec << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "错误: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
