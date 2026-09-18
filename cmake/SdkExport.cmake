# 新架构的 SDK 出口。
#
# 在这之前，`install(EXPORT)` 里只有旧库一个 target：新架构的那些 target 一个都
# 没装出去，于是"外部工程用新架构"这句话在安装出来的包上不成立。旧实现退场之后它
# 更不成立——包里会一个可链接的库都没有。
#
# ## 为什么是整个闭包（macOS 上量到 28 个），而不是"收敛出四个"
#
# **技术上没有选择**：静态库的传递依赖必须都在同一个 export set 里，否则
# `install(EXPORT)` 直接失败（"target X is not in any export set"）。所以装出去的是
# 整个闭包。**文档上的入口仍然是两个**：`PanoStitchKit::Assembly`（组合根，把一条链
# 装起来）与 `PanoStitchKit::Kit`（会话 API）。其余是它们的实现细节，列在这里是因为
# CMake 要求，不是因为它们是公开接口。
#
# 测试支持库（`Pano::Testing`、`Pano::VideoTesting`）**不装**：`install-closure`
# 那条边界检查要的就是"安装清单只含产品制品"。
#
# ## 约定
#
# 每个 target 都是 `pano_<snake>`，源码目录下有一个 `include/`，并且有一个
# `Pano::<Name>` 别名。这里按 `<target>:<导出名>` 成对给出：导出名要好写
# （`PanoStitchKit::Assembly`），而不是 `PanoStitchKit::pano_assembly`。
set(PANOSTITCHKIT_SDK_TARGETS
    pano_core:Core
    pano_contracts:Contracts
    pano_platform:Platform
    pano_runtime:Runtime
    pano_kit:Kit
    pano_video_protocol:VideoProtocol
    pano_host_provider:HostProvider
    pano_interop_negotiator:InteropNegotiator
    pano_camera_dji:CameraDji
    pano_container_isobmff:ContainerIsoBmff
    pano_container_hevc:ContainerHevc
    pano_container_osv:ContainerOsv
    pano_container_mp4:ContainerMp4
    pano_container_dng:ContainerDng
    pano_recipe_studio1211:RecipeStudio1211
    pano_recipe_highprecision:RecipeHighPrecision
    pano_recipe_traditional:RecipeTraditional
    pano_recipe_traditional_metal:RecipeTraditionalMetal
    pano_recipe_traditional_gles:RecipeTraditionalGles
    pano_assembly:Assembly
)
# 平台相关的那些按探测结果追加：装一个在这台机器上根本没编出来的 target 会让
# 配置失败，而那句失败指向 export set，不指向缺的系统包。
foreach(candidate
        pano_provider_metal:ProviderMetal
        pano_provider_gles:ProviderGles
        pano_provider_apple_video:ProviderAppleVideo
        pano_provider_apple_coreml:ProviderAppleCoreMl
        pano_provider_rockchip_mpp:ProviderRockchipMpp
        pano_provider_rockchip_rga:ProviderRockchipRga
        pano_provider_rockchip_rknn:ProviderRockchipRknn
        pano_interop_dmabuf:InteropDmaBuf
        pano_recipe_studio1211_metal:RecipeStudio1211Metal
        pano_recipe_studio1211_gles:RecipeStudio1211Gles)
    string(REPLACE ":" ";" parts "${candidate}")
    list(GET parts 0 target)
    if(TARGET ${target})
        list(APPEND PANOSTITCHKIT_SDK_TARGETS "${candidate}")
    endif()
endforeach()

foreach(entry ${PANOSTITCHKIT_SDK_TARGETS})
    string(REPLACE ":" ";" parts "${entry}")
    list(GET parts 0 target)
    list(GET parts 1 exported)
    if(NOT TARGET ${target})
        message(FATAL_ERROR "SDK 出口里列了一个不存在的 target：${target}")
    endif()
    get_target_property(source_dir ${target} SOURCE_DIR)
    # 安装之后头文件在一个公共前缀下，所以每个 target 的 INTERFACE 里要多一条
    # `INSTALL_INTERFACE`——只有 `BUILD_INTERFACE` 时装出去的包里没有头文件路径，
    # 而消费者那边的报错是"找不到 pano/kit/session.hpp"，指不出原因。
    target_include_directories(${target}
        INTERFACE $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    set_target_properties(${target} PROPERTIES EXPORT_NAME ${exported})
    install(TARGETS ${target} EXPORT PanoStitchKitTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    if(IS_DIRECTORY "${source_dir}/include")
        install(DIRECTORY "${source_dir}/include/"
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    endif()
endforeach()
