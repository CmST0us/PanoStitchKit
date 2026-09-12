# 与编解码协议有关、但与任何一家硬件无关的那一部分。
#
# 它不链接 MPP、不链接 VideoToolbox，因此在任何机器上都编译、都测试——
# 队列语义（背压、formatChanged 的时机、flush 之后重新宣告）本来就与谁解的码
# 无关，而只有把它拿出来之后，这些语义在没有硬件的机器上才跑得到。

add_library(pano_video_protocol STATIC src/decoded_frame_queue.cpp)
add_library(Pano::VideoProtocol ALIAS pano_video_protocol)

target_include_directories(pano_video_protocol
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_video_protocol
    PUBLIC Pano::Core Pano::Contracts Pano::HostProvider Pano::InteropDmaBuf)
target_compile_features(pano_video_protocol PUBLIC cxx_std_20)
set_target_properties(pano_video_protocol PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

# 各家 provider 的测试共用的 HEVC 夹具。造一份能过解析的 hvcC 比每个测试目录
# 各复制一份 BitWriter 便宜得多，而且"工厂拒绝了这份请求"这类断言**必须**用一份
# 合法的配置字节才有意义——否则解析那一关就把它拦了，后面每条检查的变异都是惰性的。
add_library(pano_video_testing INTERFACE)
add_library(Pano::VideoTesting ALIAS pano_video_testing)
target_include_directories(pano_video_testing
    INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/testing>)
target_link_libraries(pano_video_testing INTERFACE Pano::ContainerHevc)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_decoded_frame_queue tests/test_decoded_frame_queue.cpp)
    target_link_libraries(pano_test_decoded_frame_queue PRIVATE Pano::VideoProtocol)
    set_target_properties(pano_test_decoded_frame_queue PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME platform.video.decoded_frame_queue
        COMMAND pano_test_decoded_frame_queue)
    set_tests_properties(platform.video.decoded_frame_queue PROPERTIES
        TIMEOUT 60 LABELS "modules;providers")
endif()
