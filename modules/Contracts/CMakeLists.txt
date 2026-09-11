# PanoContracts：时间、空间、图像、资源与完成语义的约定。
# 只依赖 Core。不包含线程池、驱动对象和任何原生类型。

add_library(pano_contracts STATIC
    src/buffer.cpp
    src/camera.cpp
    src/column_compensation.cpp
    src/capability.cpp
    src/completion.cpp
    src/describe.cpp
    src/global_rotation.cpp
    src/image.cpp
    src/p010.cpp
    src/resource.cpp
    src/warp_mesh.cpp
)
add_library(Pano::Contracts ALIAS pano_contracts)

target_include_directories(pano_contracts
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(pano_contracts PUBLIC Pano::Core)
target_compile_features(pano_contracts PUBLIC cxx_std_20)
set_target_properties(pano_contracts PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(PANOSTITCHKIT_BUILD_TESTS)
    pano_module_test(contracts resource)
    pano_module_test(contracts buffer)
    pano_module_test(contracts image)
    pano_module_test(contracts completion)
    pano_module_test(contracts geometry)
endif()
