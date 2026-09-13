# 安装包的验证，外加三条**不以旧实现为预言器**的 SDK 级用例。
#
# 旧实现退场之前这个目录有一百三十九条用例，其中七十八条是迁移期的等价性对照：
# 它们的预言器就是旧实现，所以它们随旧实现一起退场——那不是覆盖被削减，是它们
# **证明的那件事已经结束**（"新模块与被替换的那一份逐位相同"）。留下来的是：
#
#   * `package.relocation`：把整个包搬到另一个前缀下再编再跑 sdk-consumer。
#   * 两条跨层集成：真实 AFBC 帧的 GLES 导入对齐、零拷贝的解码 → DMA-BUF → GLES 链。
#     它们跨 MPP / OSV / GLES / 配方四方，放在任何单层下面都不合适。
#   * 一条新实现之间的逐位对照：`studio1211.cylinder_cpst` 的 host 后端对 host 适配
#     （两侧都是新架构，见那个文件的抬头）。
#
# 端到端那条证据现在由 `tools/dev/export-parity-rk3588.sh` 承担：它拿 git 历史里的
# 旧实现二进制与当前的新链比逐帧 PSNR。**旧实现离开了工作树，没有离开证据链。**
function(psk_test name)
    add_executable(psk_test_${name} test_${name}.cpp)
    target_link_libraries(psk_test_${name} PRIVATE ${ARGN})
    # 夹具头（`gles_flip_parity.hpp` 那一类）按这个目录找。
    target_include_directories(psk_test_${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_definitions(psk_test_${name} PRIVATE
        PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
    set_target_properties(psk_test_${name} PROPERTIES
        CXX_EXTENSIONS OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
    add_test(NAME sdk.${name} COMMAND psk_test_${name})
    # **77 是跳过，不是通过**：要素材或要设备的那几条在缺它们时如实报跳过。
    set_tests_properties(sdk.${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endfunction()

if(PANOSTITCHKIT_INSTALL_RESOURCES)
    add_test(NAME package.relocation COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_ROOT=${PROJECT_SOURCE_DIR}" "-DBINARY_ROOT=${PROJECT_BINARY_DIR}"
        "-DCONFIG=$<CONFIG>" "-DGENERATOR=${CMAKE_GENERATOR}"
        "-DOSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}"
        "-DOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}"
        "-DINSTALL_BINDIR=${CMAKE_INSTALL_BINDIR}" "-DINSTALL_DATADIR=${CMAKE_INSTALL_DATADIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test_install_package.cmake")
endif()

# `studio1211.cylinder_cpst` 的 host 后端。两侧都是新架构，所以它留下来了。
psk_test(migration_cylinder_cpst_kernel Pano::RecipeStudio1211 Pano::HostProvider)
set_tests_properties(sdk.migration_cylinder_cpst_kernel PROPERTIES LABELS "migration")

if(PANOSTITCHKIT_HAS_GLES_GPU)
    # AI 那两步在 GLES 域与主机域上差多少。**它填的是退场留下的洞**：那条与旧实现
    # 逐位对照的用例随预言器走了，而这两步的跨域数值关系此前没有别的东西钉着。
    psk_test(gles_host_parity Pano::ProviderGles Pano::HostProvider
        Pano::RecipeStudio1211 Pano::RecipeStudio1211Gles)
    set_tests_properties(sdk.gles_host_parity PROPERTIES LABELS "migration")
endif()

if(PANOSTITCHKIT_HAS_GLES_GPU AND PANOSTITCHKIT_HAS_MPP)
    # 真实 AFBC 帧的 GLES 导入对齐：补的是 `dmabuf_import` 里那条"AFBC 必须用存储
    # 尺寸"此前无法验证的主张。
    psk_test(afbc_import_alignment
        Pano::ProviderRockchipMpp Pano::ContainerOsv Pano::ProviderGles)
    set_tests_properties(sdk.afbc_import_alignment PROPERTIES LABELS "integration")
    # 端到端零拷贝：解码 → DMA-BUF → GLES 的 ComputeProviding。它要配方那一层。
    psk_test(native_decode_chain
        Pano::RecipeStudio1211Gles Pano::ProviderRockchipMpp
        Pano::ContainerOsv Pano::InteropDmaBuf Pano::Platform)
    set_tests_properties(sdk.native_decode_chain PROPERTIES LABELS "integration")
    if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
        set_tests_properties(sdk.afbc_import_alignment sdk.native_decode_chain
            PROPERTIES ENVIRONMENT
            "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
    endif()
endif()
