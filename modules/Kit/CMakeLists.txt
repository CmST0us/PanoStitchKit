# PanoKit：表达用户用例，控制任务生命周期。
# 不含着色器、码流解析与模型选择分支。

add_library(pano_kit STATIC
    src/kit.cpp
)
add_library(Pano::Kit ALIAS pano_kit)

target_include_directories(pano_kit
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
find_package(Threads REQUIRED)
target_link_libraries(pano_kit PUBLIC Pano::Runtime PRIVATE Threads::Threads)
target_compile_features(pano_kit PUBLIC cxx_std_20)
set_target_properties(pano_kit PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    pano_module_test(kit session Pano::Testing)
endif()
