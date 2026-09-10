# 契约测试用的替身实现。只在启用测试时构建，绝不进入交付闭包。

add_library(pano_testing STATIC
    src/fake_providers.cpp
)
add_library(Pano::Testing ALIAS pano_testing)

target_include_directories(pano_testing
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_testing PUBLIC Pano::Platform)
target_compile_features(pano_testing PUBLIC cxx_std_20)
set_target_properties(pano_testing PROPERTIES CXX_EXTENSIONS OFF)
