# 组合根。**唯一允许同时依赖 `platforms/` 与 `plugins/` 的地方。**
#
# 架构的每一层都刻意不认识别的层，那意味着没有任何一层能把它们装起来；在这一层
# 之前，唯一装得起来的地方是测试文件——于是"新架构能跑"这句话只对测试成立。

add_library(pano_assembly STATIC
    src/clip_transport.cpp
    src/high_precision.cpp
    src/studio1211_bindings.cpp
    src/studio1211_geometry.cpp
    src/machine.cpp
    src/rga_output.cpp
    src/studio1211.cpp
    src/traditional.cpp
)
add_library(Pano::Assembly ALIAS pano_assembly)

target_include_directories(pano_assembly
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# The public MachineOptions contains a portable Apple policy value. Declare
# its provider dependency on every platform; non-Apple builds use its stubs,
# and only the APPLE branch below links Apple frameworks.
target_link_libraries(pano_assembly
    PUBLIC Pano::Kit Pano::Platform Pano::Runtime
           Pano::HostProvider Pano::ProviderMetal Pano::ProviderGles
           Pano::ProviderAppleVideo
           Pano::InteropDmaBuf Pano::InteropNegotiator
           Pano::ProviderRockchipRga Pano::ProviderRockchipMpp
           Pano::ProviderRockchipRknn
           Pano::RecipeStudio1211 Pano::RecipeStudio1211Metal
           Pano::RecipeStudio1211Gles Pano::RecipeHighPrecision
           Pano::RecipeTraditional Pano::RecipeTraditionalMetal Pano::RecipeTraditionalGles
           Pano::ContainerOsv Pano::ContainerMp4 Pano::CameraDji)
if(APPLE)
    target_sources(pano_assembly PRIVATE src/apple_video_bridge.mm)
    set_source_files_properties(src/apple_video_bridge.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(pano_assembly PUBLIC
        "-framework Metal" "-framework CoreVideo" "-framework Foundation")
endif()
target_compile_features(pano_assembly PUBLIC cxx_std_20)
set_target_properties(pano_assembly PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_assembly_traditional tests/test_traditional.cpp)
    target_link_libraries(pano_test_assembly_traditional PRIVATE Pano::Assembly)
    set_target_properties(pano_test_assembly_traditional PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.traditional COMMAND pano_test_assembly_traditional)
    set_tests_properties(assembly.traditional PROPERTIES
        TIMEOUT 120 LABELS "modules;assembly")

    add_executable(pano_test_assembly_machine tests/test_machine.cpp)
    target_link_libraries(pano_test_assembly_machine PRIVATE Pano::Assembly)
    set_target_properties(pano_test_assembly_machine PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.machine COMMAND pano_test_assembly_machine)
    set_tests_properties(assembly.machine PROPERTIES
        TIMEOUT 300 LABELS "modules;assembly")

    add_executable(pano_test_assembly_clip_transport
        tests/test_clip_transport.cpp)
    target_link_libraries(pano_test_assembly_clip_transport
        PRIVATE Pano::Assembly)
    set_target_properties(pano_test_assembly_clip_transport PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.clip_transport
        COMMAND pano_test_assembly_clip_transport)
    set_tests_properties(assembly.clip_transport PROPERTIES
        TIMEOUT 120 LABELS "modules;assembly")

    add_executable(pano_test_assembly_studio1211_bindings
        tests/test_studio1211_bindings.cpp)
    target_link_libraries(pano_test_assembly_studio1211_bindings
        PRIVATE Pano::Assembly)
    target_compile_definitions(pano_test_assembly_studio1211_bindings
        PRIVATE PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
    set_target_properties(pano_test_assembly_studio1211_bindings PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.studio1211_bindings
        COMMAND pano_test_assembly_studio1211_bindings)
    set_tests_properties(assembly.studio1211_bindings PROPERTIES
        TIMEOUT 600 SKIP_RETURN_CODE 77 LABELS "modules;assembly")

    add_executable(pano_test_assembly_studio1211_geometry
        tests/test_studio1211_geometry.cpp)
    target_link_libraries(pano_test_assembly_studio1211_geometry
        PRIVATE Pano::Assembly)
    set_target_properties(pano_test_assembly_studio1211_geometry PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.studio1211_geometry
        COMMAND pano_test_assembly_studio1211_geometry)
    set_tests_properties(assembly.studio1211_geometry PROPERTIES
        TIMEOUT 600 LABELS "modules;assembly")

    add_executable(pano_test_assembly_oq101_end_to_end
        tests/test_oq101_end_to_end.cpp)
    target_link_libraries(pano_test_assembly_oq101_end_to_end
        PRIVATE Pano::Assembly)
    target_compile_definitions(pano_test_assembly_oq101_end_to_end
        PRIVATE PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
    set_target_properties(pano_test_assembly_oq101_end_to_end PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.oq101_end_to_end
        COMMAND pano_test_assembly_oq101_end_to_end)
    set_tests_properties(assembly.oq101_end_to_end PROPERTIES
        TIMEOUT 900 SKIP_RETURN_CODE 77 LABELS "modules;assembly")

    # 真码流那一趟要 VideoToolbox 编出夹具，所以只在 Apple 上建。
    if(APPLE)
        add_executable(pano_test_assembly_oq101_transcode
            tests/test_oq101_transcode.cpp)
        target_link_libraries(pano_test_assembly_oq101_transcode
            PRIVATE Pano::Assembly Pano::ProviderAppleVideo)
        target_compile_definitions(pano_test_assembly_oq101_transcode
            PRIVATE PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        set_target_properties(pano_test_assembly_oq101_transcode PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
        add_test(NAME assembly.oq101_transcode
            COMMAND pano_test_assembly_oq101_transcode)
        set_tests_properties(assembly.oq101_transcode PROPERTIES
            TIMEOUT 900 SKIP_RETURN_CODE 77 LABELS "modules;assembly")
    endif()
endif()

if(APPLE AND PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_apple_video_bridge tests/test_apple_video_bridge.cpp)
    target_include_directories(pano_test_apple_video_bridge PRIVATE src)
    target_link_libraries(pano_test_apple_video_bridge PRIVATE Pano::Assembly)
    set_target_properties(pano_test_apple_video_bridge PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.apple_video_bridge COMMAND pano_test_apple_video_bridge)
    set_tests_properties(assembly.apple_video_bridge PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;assembly")
endif()

if(APPLE AND PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_metal_post_fusion tests/test_metal_post_fusion.cpp)
    target_link_libraries(pano_test_metal_post_fusion PRIVATE Pano::Assembly)
    set_target_properties(pano_test_metal_post_fusion PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.metal_post_fusion COMMAND pano_test_metal_post_fusion)
    set_tests_properties(assembly.metal_post_fusion PROPERTIES TIMEOUT 120 LABELS "modules;assembly")
endif()

# Diagnostic only: never installed or run automatically by CTest. Apple APIs
# remain behind the existing native provider/bridge; OSV needs FFmpeg demuxing.
if(APPLE AND PANOSTITCHKIT_BUILD_TESTS AND PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX)
    add_executable(pano-bench-apple-codec tools/apple_codec_benchmark.cpp)
    target_include_directories(pano-bench-apple-codec PRIVATE src)
    target_link_libraries(pano-bench-apple-codec PRIVATE Pano::Assembly)
    set_target_properties(pano-bench-apple-codec PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/tools")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_rga_output tests/test_rga_output.cpp)
    target_link_libraries(pano_test_rga_output PRIVATE Pano::Assembly)
    set_target_properties(pano_test_rga_output PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME assembly.rga_output COMMAND pano_test_rga_output)
    set_tests_properties(assembly.rga_output PROPERTIES
        TIMEOUT 60 SKIP_RETURN_CODE 77 LABELS "modules;assembly")
endif()
