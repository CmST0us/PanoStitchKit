# DJI OQ 系列相机 profile 与 djmd 元数据的机型 schema。
# 机型语义的唯一转换点：字段号的含义按机型不同，这里转换一次，
# 之后整条链路只见字段的含义，不见机型。
#
# 不解析容器、不读文件、不引入旧 SDK 类型：容器层在
# plugins/containers/isobmff，线格式在 pano::wire。

add_library(pano_camera_dji STATIC
    src/camera_profile.cpp
    src/factory_calibration.cpp
    src/metadata_frames.cpp
    src/metadata_schema.cpp
    src/model_resource.cpp
    src/temperature_timeline.cpp
    src/video_metadata.cpp
)
add_library(Pano::CameraDji ALIAS pano_camera_dji)

target_include_directories(pano_camera_dji
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# 依赖容器读取：读 DJI 的文件当然要走容器。isobmff 是共享的基础设施
# 而不是同级的能力插件——它不认识任何机型，只会走盒子树。
target_link_libraries(pano_camera_dji
    PUBLIC Pano::Contracts Pano::Core Pano::ContainerIsoBmff)
target_compile_features(pano_camera_dji PUBLIC cxx_std_20)
set_target_properties(pano_camera_dji PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_camera_dji tests/test_camera_profile.cpp)
    target_link_libraries(pano_test_camera_dji PRIVATE Pano::CameraDji)
    set_target_properties(pano_test_camera_dji PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME plugin.camera.dji COMMAND pano_test_camera_dji)
    set_tests_properties(plugin.camera.dji PROPERTIES
        TIMEOUT 120 LABELS "modules;plugins")

    add_executable(pano_test_camera_dji_schema tests/test_metadata_schema.cpp)
    target_link_libraries(pano_test_camera_dji_schema PRIVATE Pano::CameraDji)
    set_target_properties(pano_test_camera_dji_schema PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME plugin.camera.dji.schema
        COMMAND pano_test_camera_dji_schema)
    set_tests_properties(plugin.camera.dji.schema PROPERTIES
        TIMEOUT 120 LABELS "modules;plugins")
endif()
