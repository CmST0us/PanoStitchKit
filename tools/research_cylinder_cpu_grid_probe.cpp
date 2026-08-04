// 研究工具：调用 DJI Studio 1.1.45 导出的 CPU cylinder 网格构造器，
// 输出顶点、三套纹理坐标和索引。它不参与 SDK 正式构建。

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {

using InitCylinderWithCpuGrid = void (*)(
    int, int, float**, float**, float**, float**,
    std::uint32_t**, int*, int*);

void printPair(const char* label, const float* values, int index) {
    std::cout << ' ' << label << '[' << index << "]=("
              << values[index * 2] << ',' << values[index * 2 + 1] << ')';
}

}  // 命名空间

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1]
        : "resources/dji-studio/1.1.45-build26798/runtime/"
          "PanoPreview.full.bundle";
    void* image = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (image == nullptr) {
        std::cerr << "dlopen 失败: " << dlerror() << '\n';
        return 1;
    }
    constexpr const char* symbol =
        "_Z23initCylinderWithCpuGridiiPPfS0_S0_S0_PPjPiS3_";
    auto function = reinterpret_cast<InitCylinderWithCpuGrid>(
        dlsym(image, symbol));
    if (function == nullptr) {
        std::cerr << "dlsym 失败: " << dlerror() << '\n';
        dlclose(image);
        return 1;
    }

    float* vertices = nullptr;
    float* texcoord_0 = nullptr;
    float* texcoord_1 = nullptr;
    float* texcoord_2 = nullptr;
    std::uint32_t* indices = nullptr;
    int vertex_count = 0;
    int index_count = 0;
    function(240, 120, &vertices, &texcoord_0, &texcoord_1, &texcoord_2,
             &indices, &vertex_count, &index_count);
    if (vertices == nullptr || texcoord_2 == nullptr || indices == nullptr ||
        index_count <= 0 ||
        vertex_count <= 0) {
        std::cerr << "产品函数没有返回完整网格: vertices=" << vertices
                  << " t0=" << texcoord_0 << " t1=" << texcoord_1
                  << " t2=" << texcoord_2 << " indices=" << indices
                  << " index_count=" << index_count
                  << " vertex_count=" << vertex_count << '\n';
        dlclose(image);
        return 1;
    }

    std::cout << std::setprecision(9)
              << "vertices=" << vertex_count
              << " indices=" << index_count << '\n';
    const int candidates[]{0, 1, 239, 240, 241, vertex_count / 2,
                           vertex_count - 2, vertex_count - 1};
    for (const int index : candidates) {
        if (index < 0 || index >= vertex_count) continue;
        std::cout << "i=" << index << " vertex=("
                  << vertices[index * 4] << ',' << vertices[index * 4 + 1]
                  << ',' << vertices[index * 4 + 2] << ','
                  << vertices[index * 4 + 3] << ')';
        if (texcoord_0 != nullptr) printPair("t0", texcoord_0, index);
        if (texcoord_1 != nullptr) printPair("t1", texcoord_1, index);
        printPair("t2", texcoord_2, index);
        std::cout << '\n';
    }
    std::cout << "index_head=";
    for (int index = 0; index < std::min(index_count, 32); ++index) {
        if (index != 0) std::cout << ',';
        std::cout << indices[index];
    }
    std::cout << '\n';

    std::free(vertices);
    std::free(texcoord_0);
    std::free(texcoord_1);
    std::free(texcoord_2);
    std::free(indices);
    dlclose(image);
    return 0;
}
