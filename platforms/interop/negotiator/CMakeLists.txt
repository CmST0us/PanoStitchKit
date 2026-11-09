# 跨资源域连接的真实协商方。
#
# 它不认识任何域的名字：判断完全来自两端 adapter 的回答（见头文件）。因此它
# 不链接任何 provider——各域的 adapter 由各自的 provider 提供，由组合层登记。

add_library(pano_interop_negotiator STATIC src/negotiator.cpp)
add_library(Pano::InteropNegotiator ALIAS pano_interop_negotiator)

target_include_directories(pano_interop_negotiator
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_interop_negotiator PUBLIC Pano::Core Pano::Contracts)
target_compile_features(pano_interop_negotiator PUBLIC cxx_std_20)
set_target_properties(pano_interop_negotiator PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
