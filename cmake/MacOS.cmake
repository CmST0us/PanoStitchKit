# Native Apple dependencies and the source-built Metal library.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(PANOSTITCHKIT_XCRUN_EXECUTABLE xcrun REQUIRED)
foreach(tool air-as metallib)
    execute_process(COMMAND "${PANOSTITCHKIT_XCRUN_EXECUTABLE}" --sdk macosx --find ${tool}
        RESULT_VARIABLE result OUTPUT_VARIABLE tool_path
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT result EQUAL 0 OR NOT EXISTS "${tool_path}")
        message(FATAL_ERROR "Missing Apple Metal tool ${tool}. Install Xcode and its Metal Toolchain component; see docs/build.md")
    endif()
    set(PSK_${tool}_EXECUTABLE "${tool_path}")
endforeach()

set(PSK_GLOBAL_AIR_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation_metallib.hpp")
set(PSK_GLOBAL_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation.metallib")
set(PSK_GLOBAL_AIR_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/global_rotation_vertex.air.ll"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/global_rotation_fragment.air.ll")
add_custom_command(OUTPUT "${PSK_GLOBAL_AIR_HEADER}"
    BYPRODUCTS "${PSK_GLOBAL_METALLIB}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_global_rotation_air.py"
        "${PSK_GLOBAL_METALLIB}" --header "${PSK_GLOBAL_AIR_HEADER}"
        --air-as "${PSK_air-as_EXECUTABLE}" --metallib "${PSK_metallib_EXECUTABLE}"
    DEPENDS scripts/build_global_rotation_air.py ${PSK_GLOBAL_AIR_SOURCES}
    COMMENT "Building embedded Metal shaders from AIR sources"
    VERBATIM)
set_source_files_properties(${PSK_GLOBAL_AIR_SOURCES} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(panostitchkit PRIVATE src/global_rotation_library.mm
    "${PSK_GLOBAL_AIR_HEADER}" ${PSK_GLOBAL_AIR_SOURCES})
source_group("Metal shaders" FILES ${PSK_GLOBAL_AIR_SOURCES})
target_include_directories(panostitchkit PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

foreach(framework MetalPerformanceShaders CoreML CoreFoundation CoreMedia CoreVideo Foundation Metal VideoToolbox)
    find_library(PANOSTITCHKIT_${framework}_FRAMEWORK NAMES ${framework} REQUIRED)
    target_link_libraries(panostitchkit PUBLIC
        "$<BUILD_INTERFACE:${PANOSTITCHKIT_${framework}_FRAMEWORK}>"
        "$<INSTALL_INTERFACE:-framework ${framework}>")
endforeach()
message(STATUS "Apple backends: Core ML, Metal, MetalPerformanceShaders, VideoToolbox")
message(STATUS "Apple Metal tools: ${PSK_air-as_EXECUTABLE}; ${PSK_metallib_EXECUTABLE}")
