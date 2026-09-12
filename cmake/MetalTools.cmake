# Metal 的离线工具（air-as / metallib）。
#
# **必须在 `add_subdirectory(platforms)` 之前探测。** Metal provider 在构建期把
# 两份 `.air.ll` 汇成 metallib 再嵌成头文件（全局旋转那条着色器的常量是按位型从
# 提取出来的 AIR 里取的，重写成 MSL 会让它们经过一次十进制往返）。而旧库那一份
# 同样的生成写在 `cmake/MacOS.cmake` 里，那个文件是在 platforms **之后**才 include
# 的——放在那里会让 provider 拿不到工具路径。
#
# **找不到不失败。** `PSK_METAL_TOOLS_FOUND` 为假时 provider 不生成嵌入式 AIR，
# 那条入口如实返回不可用，而"调用方自己给 AIR"那条仍然可用（迁移对照用它）。
# 这条宽容只针对模块层：旧库那一份仍然把缺工具当配置错误，见 MacOS.cmake。
if(APPLE AND NOT DEFINED PSK_METAL_TOOLS_FOUND)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    find_program(PANOSTITCHKIT_XCRUN_EXECUTABLE xcrun)
    set(PSK_METAL_TOOLS_FOUND TRUE)
    if(NOT Python3_Interpreter_FOUND OR NOT PANOSTITCHKIT_XCRUN_EXECUTABLE)
        set(PSK_METAL_TOOLS_FOUND FALSE)
    else()
        foreach(tool air-as metallib)
            execute_process(COMMAND "${PANOSTITCHKIT_XCRUN_EXECUTABLE}"
                --sdk macosx --find ${tool}
                RESULT_VARIABLE result OUTPUT_VARIABLE tool_path
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(NOT result EQUAL 0 OR NOT EXISTS "${tool_path}")
                set(PSK_METAL_TOOLS_FOUND FALSE)
            else()
                set(PSK_${tool}_EXECUTABLE "${tool_path}")
            endif()
        endforeach()
    endif()
    if(PSK_METAL_TOOLS_FOUND)
        message(STATUS "Apple Metal tools: ${PSK_air-as_EXECUTABLE}; ${PSK_metallib_EXECUTABLE}")
    else()
        message(STATUS "Apple Metal tools not found: the Metal provider will not embed its AIR")
    endif()
endif()
