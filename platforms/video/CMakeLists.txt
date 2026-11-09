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
