// 研究工具：直接调用 DJI Studio 1.1.45 PanoPreview 中的
// PanoUtils::convertPanoramaEulerAngleToQuaternion，锁定零欧拉角与
// PanoRenderer 用户视图四元数之间的非标准坐标约定。

#include <dlfcn.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

struct Vector3 {
    float x;
    float y;
    float z;
};

struct Quaternion {
    float x;
    float y;
    float z;
    float w;
};

using ConvertFunction = Quaternion (*)(Vector3);

}  // 命名空间

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "用法: research_pano_euler_probe PanoPreview.full.bundle\n";
        return 2;
    }
    void* image = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (image == nullptr) {
        std::cerr << "dlopen 失败: " << dlerror() << '\n';
        return 1;
    }
    constexpr const char* kSymbol =
        "_ZN9PanoUtils37convertPanoramaEulerAngleToQuaternionE10_MKVector3";
    auto convert = reinterpret_cast<ConvertFunction>(dlsym(image, kSymbol));
    if (convert == nullptr) {
        std::cerr << "dlsym 失败: " << dlerror() << '\n';
        dlclose(image);
        return 1;
    }
    std::cout << std::setprecision(9);
    for (const Vector3 value : {
             Vector3{0.0F, 0.0F, 0.0F},
             Vector3{-1.57079632679F, 0.0F, 0.0F},
             Vector3{1.57079632679F, 0.0F, 0.0F},
             Vector3{0.0F, -1.57079632679F, 0.0F},
             Vector3{0.0F, 1.57079632679F, 0.0F},
             Vector3{0.0F, 0.0F, -1.57079632679F},
             Vector3{0.0F, 0.0F, 1.57079632679F},
         }) {
        const Quaternion result = convert(value);
        std::cout << "euler=[" << value.x << ',' << value.y << ','
                  << value.z << "] q=[" << result.x << ',' << result.y
                  << ',' << result.z << ',' << result.w << "]\n";
    }
    dlclose(image);
    return 0;
}
