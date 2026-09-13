# Core ML provider。
#
# 只有模型执行，没有任何厂商的资源格式知识——解码器由调用方注入，理由见头文件。
# 非 Apple 平台编"诚实报告不可用"的那一份，所以它在 Linux 上也编译、也被测到。

if(APPLE)
    set(PANO_COREML_SOURCE src/coreml.mm)
else()
    set(PANO_COREML_SOURCE src/coreml_unavailable.cpp)
endif()

add_library(pano_provider_apple_coreml STATIC ${PANO_COREML_SOURCE} src/tensor_read.cpp)
add_library(Pano::ProviderAppleCoreMl ALIAS pano_provider_apple_coreml)

target_include_directories(pano_provider_apple_coreml
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_apple_coreml PUBLIC Pano::Core)
if(APPLE)
    target_link_libraries(pano_provider_apple_coreml PRIVATE
        "-framework CoreML" "-framework Foundation")
    set_source_files_properties(src/coreml.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc")
endif()
target_compile_features(pano_provider_apple_coreml PUBLIC cxx_std_20)
set_target_properties(pano_provider_apple_coreml PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_apple_coreml tests/test_coreml.cpp)
    target_link_libraries(pano_test_apple_coreml
        PRIVATE Pano::ProviderAppleCoreMl)
    set_target_properties(pano_test_apple_coreml PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.apple.coreml COMMAND pano_test_apple_coreml)
    set_tests_properties(provider.apple.coreml PROPERTIES
        TIMEOUT 300 LABELS "modules;providers")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_coreml_tensor_read tests/test_tensor_read.cpp)
    target_link_libraries(pano_test_coreml_tensor_read PRIVATE Pano::ProviderAppleCoreMl)
    target_include_directories(pano_test_coreml_tensor_read PRIVATE src)
    set_target_properties(pano_test_coreml_tensor_read PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.apple.coreml_tensor_read COMMAND pano_test_coreml_tensor_read)
    set_tests_properties(provider.apple.coreml_tensor_read PROPERTIES
        TIMEOUT 30 LABELS "modules;providers")
endif()
