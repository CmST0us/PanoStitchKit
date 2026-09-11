// 缓冲契约：它与图像是两种面，共用同一套租约；描述里不带后端的用途枚举；
// 元素跨度与字节数必须整除。

#include <iostream>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/image.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

void testDescriptorRejectsHalfElements() {
    BufferDescriptor opaque;
    opaque.byteSize = 1024;
    // 跨度为 0 表示这段字节不按元素寻址——合法。
    CHECK(opaque.valid());
    CHECK(opaque.elementCount() == 0U);

    BufferDescriptor grid;
    grid.byteSize = 240U * 120U * 2U * sizeof(float);
    grid.elementStride = 2U * sizeof(float);
    CHECK(grid.valid());
    CHECK(grid.elementCount() == 240U * 120U);

    // **末尾留半个元素必须被拒。** 着色器读那半个元素读出来的是垃圾，
    // 不是错误——所以要在描述这一层挡住。
    BufferDescriptor ragged = grid;
    ragged.byteSize += 1U;
    CHECK(!ragged.valid());

    BufferDescriptor empty;
    CHECK(!empty.valid());
}

void testSurfaceNeedsBothDescriptorAndLease() {
    BufferDescriptor descriptor;
    descriptor.byteSize = 64;

    // 只有描述、没有租约：不成立。持有一个"描述得很清楚但没有存储"的面，
    // 比拿不到面更难查。
    BufferSurface withoutLease{descriptor, ResourceLease{}};
    CHECK(!withoutLease.valid());

    BufferSurface empty;
    CHECK(!empty.valid());
    CHECK(!empty.descriptor().valid());
}

void testBufferAndImageAreDistinctTypes() {
    // 这一条是编译期的：BufferSurface 与 ImageSurface 之间没有隐式转换，
    // 也没有共同基类。写在这里是为了让"它们是两种面"这句话有一处可执行的记录。
    static_assert(!std::is_convertible_v<BufferSurface, ImageSurface>);
    static_assert(!std::is_convertible_v<ImageSurface, BufferSurface>);
    // 但它们共用同一套资源机制——域与就绪性来自同一个租约类型。
    static_assert(std::is_same_v<decltype(std::declval<BufferSurface>().domain()),
                                 decltype(std::declval<ImageSurface>().domain())>);
    static_assert(
        std::is_same_v<decltype(std::declval<BufferSurface>().ready()),
                       decltype(std::declval<ImageSurface>().ready())>);
}

void testDescribeNamesTheShape() {
    BufferDescriptor grid;
    grid.byteSize = 96;
    grid.elementStride = 8;
    const std::string text = grid.describe();
    // 诊断要能看出元素数与跨度，而不是只有一个字节数。
    CHECK(text.find("96") != std::string::npos);
    CHECK(text.find("12") != std::string::npos);
    CHECK(text.find("8") != std::string::npos);
}

}  // namespace

int main() {
    testDescriptorRejectsHalfElements();
    testSurfaceNeedsBothDescriptorAndLease();
    testBufferAndImageAreDistinctTypes();
    testDescribeNamesTheShape();

    if (failures != 0) {
        std::cerr << failures << " buffer contract assertion(s) failed\n";
        return 1;
    }
    std::cout << "buffer contracts passed\n";
    return 0;
}
