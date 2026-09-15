# Rockchip MPP provider。
#
# 紧凑 10 bit 解包与解码器的配置校验都是**纯函数**，不需要 librockchip_mpp，因此
# 在任何机器上都编译、都测试——"这份参数集是不是 4:2:0 Main10"的答案不该因为换了
# 台机器而不同。aarch64 上解包还同时覆盖 NEON 与标量两条路径，所以 Apple Silicon
# 的 Mac 也是有效测试机。
#
# 解码器本身按探测结果二选一（cmake/Rockchip.cmake，**必须**在 platforms 之前跑完，
# 否则这里永远选到 unavailable 而且不报错）。

if(PANOSTITCHKIT_HAS_MPP)
    set(PANO_MPP_DECODER src/hevc_decoder_mpp.cpp)
    set(PANO_MPP_ENCODER src/hevc_encoder_mpp.cpp)
else()
    set(PANO_MPP_DECODER src/hevc_decoder_unavailable.cpp)
    set(PANO_MPP_ENCODER src/hevc_encoder_unavailable.cpp)
endif()

find_package(Threads REQUIRED)

add_library(pano_provider_rockchip_mpp STATIC
    src/hevc_decoder_validate.cpp
    src/hevc_encoder_validate.cpp
    src/p010_unpack.cpp
    src/video_decoding.cpp
    src/video_encoding.cpp
    ${PANO_MPP_DECODER}
    ${PANO_MPP_ENCODER}
)
add_library(Pano::ProviderRockchipMpp ALIAS pano_provider_rockchip_mpp)

target_include_directories(pano_provider_rockchip_mpp
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_rockchip_mpp
    PUBLIC Pano::Core Pano::Contracts Pano::ContainerHevc Pano::InteropDmaBuf
           Pano::HostProvider Pano::VideoProtocol
    PRIVATE Threads::Threads)
if(PANOSTITCHKIT_HAS_MPP)
    target_include_directories(pano_provider_rockchip_mpp
        PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}")
    target_link_libraries(pano_provider_rockchip_mpp PRIVATE PanoStitchKit::MPP)
endif()
target_compile_features(pano_provider_rockchip_mpp PUBLIC cxx_std_20)
set_target_properties(pano_provider_rockchip_mpp PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_rockchip_video_decoding
        tests/test_video_decoding.cpp)
    target_link_libraries(pano_test_rockchip_video_decoding
        PRIVATE Pano::ProviderRockchipMpp Pano::HostProvider Pano::VideoTesting)
    set_target_properties(pano_test_rockchip_video_decoding PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.video_decoding
        COMMAND pano_test_rockchip_video_decoding)
    set_tests_properties(provider.rockchip.video_decoding PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_rockchip_video_encoding
        tests/test_encoder_config.cpp)
    target_link_libraries(pano_test_rockchip_video_encoding
        PRIVATE Pano::ProviderRockchipMpp Pano::HostProvider Pano::InteropDmaBuf)
    set_target_properties(pano_test_rockchip_video_encoding PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.video_encoding
        COMMAND pano_test_rockchip_video_encoding)
    set_tests_properties(provider.rockchip.video_encoding PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_provider_rockchip_mpp tests/test_p010_unpack.cpp)
    target_link_libraries(pano_test_provider_rockchip_mpp
        PRIVATE Pano::ProviderRockchipMpp)
    set_target_properties(pano_test_provider_rockchip_mpp PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.mpp_p010 COMMAND pano_test_provider_rockchip_mpp)
    set_tests_properties(provider.rockchip.mpp_p010 PROPERTIES
        TIMEOUT 60 LABELS "modules;providers")

    add_executable(pano_test_provider_rockchip_mpp_decoder
        tests/test_decoder_config.cpp)
    target_link_libraries(pano_test_provider_rockchip_mpp_decoder
        PRIVATE Pano::ProviderRockchipMpp Pano::VideoTesting)
    set_target_properties(pano_test_provider_rockchip_mpp_decoder PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.mpp_decoder
        COMMAND pano_test_provider_rockchip_mpp_decoder)
    set_tests_properties(provider.rockchip.mpp_decoder PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")
endif()
