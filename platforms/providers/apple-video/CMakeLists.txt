# Apple VideoToolbox provider。
#
# 配置校验是**与设备无关**的纯函数，因此在任何平台都编译、都测试——"这份参数集
# 不是 4:2:0 Main10"的答案不该因为换了台机器而不同。解码器本身按平台二选一。

if(APPLE)
    set(PANO_APPLE_VIDEO_BACKEND
        src/cf_support.mm src/hevc_decoder.mm src/hevc_encoder.mm)
else()
    set(PANO_APPLE_VIDEO_BACKEND
        src/hevc_decoder_unavailable.cpp src/hevc_encoder_unavailable.cpp)
endif()

add_library(pano_provider_apple_video STATIC
    src/hevc_decoder_validate.cpp
    src/hevc_encoder_validate.cpp
    # 协议适配与"这台机器上有没有 VideoToolbox"无关：它调的是上面那两份纯函数
    # 校验与具体的解/编码器，而两种平台都提供了后者。没有 VideoToolbox 时
    # `open()` 如实失败——那本身就是这一层要验的契约之一。
    src/video_codec.cpp
    ${PANO_APPLE_VIDEO_BACKEND}
)
add_library(Pano::ProviderAppleVideo ALIAS pano_provider_apple_video)

find_package(Threads REQUIRED)
target_link_libraries(pano_provider_apple_video PRIVATE Threads::Threads)

target_include_directories(pano_provider_apple_video
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_apple_video
    PUBLIC Pano::Core Pano::Contracts Pano::ContainerHevc
           Pano::HostProvider Pano::VideoProtocol)
if(APPLE)
    target_link_libraries(pano_provider_apple_video PRIVATE
        "-framework CoreMedia" "-framework CoreVideo" "-framework VideoToolbox"
        "-framework CoreFoundation")
    set_source_files_properties(src/cf_support.mm src/hevc_decoder.mm
        src/hevc_encoder.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()
target_compile_features(pano_provider_apple_video PUBLIC cxx_std_20)
set_target_properties(pano_provider_apple_video PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
