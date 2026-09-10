# 新架构的模块层。依赖方向严格向内：Core ← Contracts ← PluginSDK ←
# Platform ← Runtime ← Kit。任何反向依赖都是设计错误，不是可以临时绕过的
# 构建问题。
#
# 这些模块与旧的 panostitchkit target 并存到 P5。旧 target 在迁移期只作为
# 数值对照实现保留，新代码不调用它。

# 模块自带的单元测试。与被测模块同目录，不进入平铺的 tests/。
function(pano_module_test module name)
    add_executable(pano_test_${module}_${name} tests/test_${name}.cpp)
    # 额外参数是这个用例需要的其他 target，例如契约替身库。
    target_link_libraries(pano_test_${module}_${name}
        PRIVATE pano_${module} ${ARGN})
    set_target_properties(pano_test_${module}_${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME module.${module}.${name}
        COMMAND pano_test_${module}_${name})
    set_tests_properties(module.${module}.${name} PROPERTIES
        TIMEOUT 120 LABELS "modules")
endfunction()

add_subdirectory(Core)
add_subdirectory(Contracts)
add_subdirectory(Platform)
if(PANOSTITCHKIT_BUILD_TESTS)
    # 替身库要先于使用它的模块测试配置。
    add_subdirectory(Testing)
endif()
add_subdirectory(Runtime)
add_subdirectory(Kit)
if(PANOSTITCHKIT_BUILD_TESTS)
    add_subdirectory(conformance)
endif()
