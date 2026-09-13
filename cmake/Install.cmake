install(TARGETS panostitchkit EXPORT PanoStitchKitTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/panostitchkit DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# 新架构的那三十个 target。见那个文件的抬头：此前它们一个都没装出去。
include(cmake/SdkExport.cmake)
install(EXPORT PanoStitchKitTargets NAMESPACE PanoStitchKit:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PanoStitchKit)
if(PANOSTITCHKIT_INSTALL_RESOURCES)
    install(DIRECTORY "${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}/" DESTINATION ${CMAKE_INSTALL_DATADIR}/PanoStitchKit/1.2.11-build28782
        PATTERN ".DS_Store" EXCLUDE PATTERN ".gitattributes" EXCLUDE)
    if(PANOSTITCHKIT_HAS_CONVERTED_MODELS)
        install(DIRECTORY "${PANOSTITCHKIT_MODEL_ROOT}/" DESTINATION ${CMAKE_INSTALL_DATADIR}/PanoStitchKit/models)
    endif()
endif()
if(PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP)
    install(DIRECTORY third_party/rockchip/linux-aarch64/ DESTINATION ${CMAKE_INSTALL_LIBDIR}/PanoStitchKit)
    install(DIRECTORY third_party/rockchip/licenses/ DESTINATION ${CMAKE_INSTALL_DATADIR}/PanoStitchKit/licenses/rockchip)
endif()
foreach(name MPP RGA RKNN MNN)
    if(NOT PANOSTITCHKIT_HAS_${name})
        set(PANOSTITCHKIT_HAS_${name} OFF)
    endif()
endforeach()
configure_package_config_file(cmake/PanoStitchKitConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PanoStitchKit
    PATH_VARS CMAKE_INSTALL_DATADIR CMAKE_INSTALL_LIBDIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PanoStitchKit)
