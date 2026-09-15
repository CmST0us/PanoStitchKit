# DMA-BUF / EGL 互操作。
#
# 描述布局与所有权，并从内核的 DMA heap 分配。**不导入、不执行 GPU 操作**——
# 导入是各 provider 的 adapter 的事，而能不能导入必须由两端逐边协商。
#
# 因此这个 target 不链接 EGL，也不链接 librga：分配一块 DMA-BUF 只需要
# <linux/dma-heap.h>。legacy 把分配门在 PANOSTITCHKIT_HAS_RGA 后面是个耦合
# 错误——少了 RGA 仍然可以分配、映射、导入。

add_library(pano_interop_dmabuf STATIC
    src/adopted.cpp
    src/allocation.cpp
    src/heap.cpp
    src/image.cpp
    src/resource_access.cpp
    src/resource_pool.cpp
    src/domain_interop.cpp
)
add_library(Pano::InteropDmaBuf ALIAS pano_interop_dmabuf)

target_include_directories(pano_interop_dmabuf
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# 资源池要 Contracts 的租约与图像描述——DMA-BUF 域是一个资源域，
# 不只是一个分配器。
target_link_libraries(pano_interop_dmabuf PUBLIC Pano::Core Pano::Contracts Pano::InteropNegotiator)
target_compile_features(pano_interop_dmabuf PUBLIC cxx_std_20)
set_target_properties(pano_interop_dmabuf PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    find_package(Threads REQUIRED)
    add_executable(pano_test_dmabuf_resource_pool tests/test_resource_pool.cpp)
    target_link_libraries(pano_test_dmabuf_resource_pool
        PRIVATE Pano::InteropDmaBuf Pano::HostProvider Threads::Threads)
    set_target_properties(pano_test_dmabuf_resource_pool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME interop.dmabuf.resource_pool
        COMMAND pano_test_dmabuf_resource_pool)
    set_tests_properties(interop.dmabuf.resource_pool PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;interop")

    add_executable(pano_test_interop_dmabuf tests/test_image.cpp)
    target_link_libraries(pano_test_interop_dmabuf PRIVATE Pano::InteropDmaBuf)
    set_target_properties(pano_test_interop_dmabuf PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME interop.dmabuf.image COMMAND pano_test_interop_dmabuf)
    set_tests_properties(interop.dmabuf.image PROPERTIES
        TIMEOUT 60 LABELS "modules;interop")
endif()
