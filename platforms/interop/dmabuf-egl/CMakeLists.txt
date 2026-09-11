# DMA-BUF / EGL 互操作。
#
# 描述布局与所有权，并从内核的 DMA heap 分配。**不导入、不执行 GPU 操作**——
# 导入是各 provider 的 adapter 的事，而能不能导入必须由两端逐边协商。
#
# 因此这个 target 不链接 EGL，也不链接 librga：分配一块 DMA-BUF 只需要
# <linux/dma-heap.h>。legacy 把分配门在 PANOSTITCHKIT_HAS_RGA 后面是个耦合
# 错误——少了 RGA 仍然可以分配、映射、导入。

add_library(pano_interop_dmabuf STATIC
    src/allocation.cpp
    src/heap.cpp
    src/image.cpp
)
add_library(Pano::InteropDmaBuf ALIAS pano_interop_dmabuf)

target_include_directories(pano_interop_dmabuf
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_interop_dmabuf PUBLIC Pano::Core)
target_compile_features(pano_interop_dmabuf PUBLIC cxx_std_20)
set_target_properties(pano_interop_dmabuf PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_interop_dmabuf tests/test_image.cpp)
    target_link_libraries(pano_test_interop_dmabuf PRIVATE Pano::InteropDmaBuf)
    set_target_properties(pano_test_interop_dmabuf PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME interop.dmabuf.image COMMAND pano_test_interop_dmabuf)
    set_tests_properties(interop.dmabuf.image PROPERTIES
        TIMEOUT 60 LABELS "modules;interop")
endif()
