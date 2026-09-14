# PanoRuntime：把意图变成合法计划并执行。
# 拥有配对、调度、状态提交、取消与预算；不含机型参数和算法数学。

add_library(pano_runtime STATIC
    src/execution_plan.cpp
    src/decode_scheduler.cpp
    src/frame_joiner.cpp
    src/plan_compiler.cpp
    src/stage_executor.cpp
    src/session.cpp
)
add_library(Pano::Runtime ALIAS pano_runtime)

target_include_directories(pano_runtime
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(pano_runtime PUBLIC Pano::Platform)
target_compile_features(pano_runtime PUBLIC cxx_std_20)
set_target_properties(pano_runtime PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(PANOSTITCHKIT_BUILD_TESTS)
    pano_module_test(runtime frame_joiner)
    pano_module_test(runtime session)
    pano_module_test(runtime plan_compiler Pano::Testing)
    pano_module_test(runtime channel)
    pano_module_test(runtime stage_devices Pano::Testing)
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_runtime_prefetch tests/test_prefetch.cpp)
    target_link_libraries(pano_test_runtime_prefetch PRIVATE Pano::Runtime Pano::Testing)
    add_test(NAME runtime.prefetch COMMAND pano_test_runtime_prefetch)
    set_tests_properties(runtime.prefetch PROPERTIES TIMEOUT 30)
endif()
