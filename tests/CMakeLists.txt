# Fixture-only SDK regressions. Opt in with PANOSTITCHKIT_BUILD_TESTS=ON.
function(psk_test name extension)
    add_executable(psk_test_${name} test_${name}.${extension})
    # 额外参数是该用例需要的其他 target；迁移期的等价性对照用它同时链接
    # 旧库与新模块。
    target_link_libraries(psk_test_${name}
        PRIVATE PanoStitchKit::panostitchkit ${ARGN})
    target_include_directories(psk_test_${name} PRIVATE "${PROJECT_SOURCE_DIR}/src" "${PROJECT_BINARY_DIR}/apps/cli")
    target_compile_definitions(psk_test_${name} PRIVATE PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
    set_target_properties(psk_test_${name} PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    add_test(NAME sdk.${name} COMMAND psk_test_${name})
    set_tests_properties(sdk.${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endfunction()
foreach(name
    ai_temporal_portable
    bounded_channel
    cylinder_cpst
    dji_model_resource
    dma_buf_identity
    edge_frame_input_portable
    eis_cpu_cylinder
    eis_global_render
    eis_half_angle_math
    eis_heading_atan2
    eis_rotation
    eis_stabilizer
    gpu_compute
    gpu_p010
    hevc_configuration
    hevc_mp4_muxer
    high_capacity_cpu_scope
    high_precision_temporal
    high_precision_tensor
    hw_video_codec
    main
    metal_sin_first_stage
    mpp_p010
    mpp_p010_pool
    nn_fixed16
    oq101_main10_stitcher
    ordinary_buffer_plan
    ordinary_portable_model
    osv_demuxer
    osv_frame_scheduler
    p010_bt709
    pis_flow_ai_layout
    pis_flow_ai_portable
    rgba16_float_path
    row_worker_pool
    serial_worker
    unorm16_half
    video_toolbox_codec
)
    psk_test(${name} cpp)
endforeach()
# These hashes were captured from the Apple reference. The unchanged baseline
# also differs on GCC/Linux; keep cross-platform numerical comparisons explicit.
if(APPLE OR PANOSTITCHKIT_TEST_APPLE_REFERENCE)
    foreach(name compensation_alpha compensation_curve compensation_frame compensation_gains compensation_postprocess dynamic_seam_1211 edge_compensation)
        psk_test(${name} cpp)
        set_tests_properties(sdk.${name} PROPERTIES LABELS "apple-reference")
    endforeach()
endif()
if(APPLE)
    psk_test(metal_gpu cpp)
    psk_test(compensation_images cpp)
    psk_test(high_precision_backbone cpp)
    psk_test(high_precision_compensation_parameters cpp)
    psk_test(high_precision_flow_model cpp)
    psk_test(high_precision_pipeline cpp)
    psk_test(high_precision_post_models cpp)
    # 迁进来的 HighPrecision 推理与被替换的流水线逐位对照。只在 Apple 上——
    # 那三套包是 Core ML 的，非 Apple 上新的那边如实报告不可用。
    psk_test(migration_high_precision_inference cpp
        Pano::RecipeHighPrecision Pano::Runtime Pano::Platform
        Pano::HostProvider Pano::Testing)
    set_tests_properties(sdk.migration_high_precision_inference PROPERTIES
        LABELS "migration" TIMEOUT 1800)
    psk_test(metal_p010 mm)
    psk_test(pis_flow_ai_coreml cpp)
    # 迁进来的 ordinary AI 推理（Core ML）与被替换的那份逐位对照，顺带给 D-7
    # 一个判据：Core ML 跑的是 .rknn 转换**之前**的那个模型。
    psk_test(migration_coreml_inference cpp Pano::RecipeStudio1211
        Pano::HostProvider)
    set_tests_properties(sdk.migration_coreml_inference PROPERTIES
        LABELS "migration" TIMEOUT 900)
    psk_test(pis_flow_ai_estimator cpp)
    psk_test(pis_flow_ai_pipeline cpp)
    psk_test(pis_flow_ai_resample cpp)
    psk_test(pis_flow_ai_temporal cpp)
    psk_test(pis_flow_ai_warp cpp)

    target_sources(psk_test_ai_temporal_portable PRIVATE "${PROJECT_SOURCE_DIR}/src/pis_flow_ai_temporal_portable.cpp")
    target_sources(psk_test_ordinary_portable_model PRIVATE "${PROJECT_SOURCE_DIR}/src/pis_flow_ai_coreml_portable.cpp")
    if(TARGET pano-stitch)
        psk_test(osv_main10_cli mm)
    endif()
elseif(PANOSTITCHKIT_HAS_GLES_GPU)
    psk_test(pis_flow_ai_resample cpp)
endif()
if(PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
    target_link_libraries(psk_test_hevc_mp4_muxer PRIVATE PkgConfig::PANOSTITCHKIT_FFMPEG)
    target_compile_definitions(psk_test_hevc_mp4_muxer PRIVATE PANOSTITCHKIT_TEST_FFMPEG_MUX=1)
endif()
foreach(name eis_half_angle_math eis_heading_atan2 metal_sin_first_stage)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(psk_test_${name} PRIVATE -ffp-contract=off)
    endif()
endforeach()
if(TARGET pano-stitch)
    add_test(NAME cli.help COMMAND pano-stitch --help)
    add_test(NAME cli.resources COMMAND pano-stitch --check-resources)
endif()

if(PANOSTITCHKIT_INSTALL_RESOURCES)
    add_test(NAME package.relocation COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_ROOT=${PROJECT_SOURCE_DIR}" "-DBINARY_ROOT=${PROJECT_BINARY_DIR}"
        "-DCONFIG=$<CONFIG>" "-DGENERATOR=${CMAKE_GENERATOR}"
        "-DOSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}"
        "-DOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}"
        "-DINSTALL_BINDIR=${CMAKE_INSTALL_BINDIR}" "-DINSTALL_DATADIR=${CMAKE_INSTALL_DATADIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test_install_package.cmake")
endif()

# 迁移期等价性对照：证明新模块与旧实现逐位相同。这些用例在 P5 旧实现退出时
# 一并删除，它们的存在本身就是"还没迁完"的标记。
psk_test(migration_half cpp Pano::Core)
set_tests_properties(sdk.migration_half PROPERTIES LABELS "migration")
psk_test(migration_p010 cpp Pano::HostProvider)
set_tests_properties(sdk.migration_p010 PROPERTIES LABELS "migration")
psk_test(migration_multiband cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_multiband PROPERTIES LABELS "migration")
psk_test(migration_heading_math cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_heading_math PROPERTIES LABELS "migration")
psk_test(migration_digest cpp Pano::Core)
set_tests_properties(sdk.migration_digest PROPERTIES LABELS "migration")
psk_test(migration_projection cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_projection PROPERTIES LABELS "migration")
psk_test(migration_seam cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_seam PROPERTIES LABELS "migration")
psk_test(migration_fixed16 cpp Pano::HostProvider)
set_tests_properties(sdk.migration_fixed16 PROPERTIES LABELS "migration")
psk_test(migration_exposure cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_exposure PROPERTIES LABELS "migration")
psk_test(migration_eis_rotation cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_eis_rotation PROPERTIES LABELS "migration")
psk_test(migration_blend cpp Pano::HostProvider)
set_tests_properties(sdk.migration_blend PROPERTIES LABELS "migration")
psk_test(migration_blend_weights cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_blend_weights PROPERTIES LABELS "migration")
psk_test(migration_view_hold cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_view_hold PROPERTIES LABELS "migration")
psk_test(migration_panorama_remap cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_panorama_remap PROPERTIES LABELS "migration")
psk_test(migration_warped_blend cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_warped_blend PROPERTIES LABELS "migration")
psk_test(migration_stitch cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_stitch PROPERTIES LABELS "migration")
psk_test(migration_studio_dispatch cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_studio_dispatch PROPERTIES LABELS "migration")
psk_test(migration_flow_stitch cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_flow_stitch PROPERTIES LABELS "migration")
psk_test(migration_ai_stitch cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_ai_stitch PROPERTIES LABELS "migration")
psk_test(migration_studio_stitch cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_studio_stitch PROPERTIES LABELS "migration")
psk_test(migration_view_hold_builder cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_view_hold_builder PROPERTIES LABELS "migration")
psk_test(migration_decode_scheduler cpp Pano::Runtime)
set_tests_properties(sdk.migration_decode_scheduler PROPERTIES LABELS "migration")
psk_test(migration_compensation_pipeline cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_compensation_pipeline PROPERTIES LABELS "migration")
psk_test(migration_column_compensation cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_column_compensation PROPERTIES LABELS "migration")
# 真素材上的几何对照。素材不在仓库里，缺 PSK_OSV_MATERIAL 时跳过。
psk_test(real_material_geometry cpp Pano::Assembly)
set_tests_properties(sdk.real_material_geometry PROPERTIES LABELS "migration")
psk_test(migration_ai_compensation cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_ai_compensation PROPERTIES LABELS "migration")
psk_test(migration_osmo360_global_rotation cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_osmo360_global_rotation PROPERTIES
    LABELS "migration")
psk_test(migration_pano_rect_masks cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_pano_rect_masks PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "migration")
psk_test(migration_global_rotation_contract cpp Pano::Contracts)
set_tests_properties(sdk.migration_global_rotation_contract PROPERTIES LABELS "migration")
psk_test(migration_oq101_configuration cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_oq101_configuration PROPERTIES LABELS "migration")
psk_test(migration_eis_runtime cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_eis_runtime PROPERTIES LABELS "migration")
psk_test(migration_highprecision_temporal cpp Pano::RecipeHighPrecision)
set_tests_properties(sdk.migration_highprecision_temporal PROPERTIES LABELS "migration")
psk_test(migration_highprecision_prepare cpp Pano::RecipeHighPrecision)
set_tests_properties(sdk.migration_highprecision_prepare PROPERTIES LABELS "migration")
psk_test(migration_highprecision_tensor cpp Pano::RecipeHighPrecision)
set_tests_properties(sdk.migration_highprecision_tensor PROPERTIES LABELS "migration")
# RKNN 与同一份权重的 CPU 复刻对照。没有 NPU 的机器上跳过——它要的不是"能不能
# 编译"，而是"这块 NPU 上跑出来的东西与复刻一致"。
psk_test(migration_rknn_inference cpp Pano::RecipeStudio1211 Pano::ProviderRockchipRknn Pano::HostProvider)
set_tests_properties(sdk.migration_rknn_inference PROPERTIES LABELS "migration")
if(EXISTS "${PANOSTITCHKIT_RKNN_TEST_MODEL}")
    target_compile_definitions(psk_test_migration_rknn_inference PRIVATE
        "PANO_RKNN_TEST_MODEL=\"${PANOSTITCHKIT_RKNN_TEST_MODEL}\"")
endif()
psk_test(migration_cylinder_cpst_kernel cpp Pano::RecipeStudio1211
    Pano::HostProvider)
set_tests_properties(sdk.migration_cylinder_cpst_kernel PROPERTIES
    LABELS "migration")
psk_test(migration_cpst_alpha_heights cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_cpst_alpha_heights PROPERTIES LABELS "migration")
psk_test(migration_compensation_prepare cpp Pano::HostProvider)
set_tests_properties(sdk.migration_compensation_prepare PROPERTIES LABELS "migration")
psk_test(migration_edge_light cpp Pano::HostProvider)
set_tests_properties(sdk.migration_edge_light PROPERTIES LABELS "migration")
psk_test(migration_overlap_statistics cpp Pano::HostProvider Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_overlap_statistics PROPERTIES LABELS "migration")
psk_test(migration_flow_resample cpp Pano::HostProvider)
set_tests_properties(sdk.migration_flow_resample PROPERTIES LABELS "migration")
psk_test(migration_flow_temporal cpp Pano::HostProvider)
set_tests_properties(sdk.migration_flow_temporal PROPERTIES LABELS "migration")
psk_test(migration_video_metadata cpp Pano::CameraDji Pano::ContainerIsoBmff)
set_tests_properties(sdk.migration_video_metadata PROPERTIES LABELS "migration")
psk_test(migration_slice_sampling cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_slice_sampling PROPERTIES LABELS "migration")
psk_test(migration_sun_glare cpp Pano::HostProvider)
set_tests_properties(sdk.migration_sun_glare PROPERTIES LABELS "migration")
psk_test(migration_pano_mesh cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_pano_mesh PROPERTIES LABELS "migration")
psk_test(migration_exposure_field cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_exposure_field PROPERTIES LABELS "migration")
psk_test(migration_optical_flow cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_optical_flow PROPERTIES LABELS "migration")
psk_test(migration_ai_flow cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_ai_flow PROPERTIES LABELS "migration")
psk_test(migration_eis cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_eis PROPERTIES LABELS "migration")
psk_test(migration_dng_metadata cpp Pano::ContainerDng)
set_tests_properties(sdk.migration_dng_metadata PROPERTIES LABELS "migration")
psk_test(migration_multiband_blend cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_multiband_blend PROPERTIES LABELS "migration")
psk_test(migration_dynamic_seam cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_dynamic_seam PROPERTIES LABELS "migration")
psk_test(migration_pano_rect cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_pano_rect PROPERTIES LABELS "migration")
psk_test(migration_ab_sun_glare cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_ab_sun_glare PROPERTIES LABELS "migration")
psk_test(migration_compensation_alpha cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_compensation_alpha PROPERTIES LABELS "migration")
psk_test(migration_compensation_gains cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_compensation_gains PROPERTIES LABELS "migration")
psk_test(migration_compensation_histogram cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_compensation_histogram PROPERTIES LABELS "migration")
psk_test(migration_compensation_postprocess cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_compensation_postprocess PROPERTIES LABELS "migration")
psk_test(migration_global_rotation_cpu cpp Pano::HostProvider Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_global_rotation_cpu PROPERTIES LABELS "migration")
# OSV 解复用的等价性对照需要真实素材。路径由 cache 变量
# PANOSTITCHKIT_OSV_TEST_MATERIAL 给出，通过环境变量传给用例；没有素材时用例
# 自己返回 77 记为跳过——这条对照的全部内容就是"两边读同一份文件"。
psk_test(migration_osv_demuxer cpp Pano::ContainerOsv)
set_tests_properties(sdk.migration_osv_demuxer PROPERTIES LABELS "migration")
if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
    set_tests_properties(sdk.migration_osv_demuxer PROPERTIES ENVIRONMENT
        "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
endif()
psk_test(migration_mp4_muxer cpp Pano::ContainerMp4 Pano::ContainerOsv)
set_tests_properties(sdk.migration_mp4_muxer PROPERTIES LABELS "migration")
if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
    set_tests_properties(sdk.migration_mp4_muxer PROPERTIES ENVIRONMENT
        "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
endif()
# GPU 设备发现的等价性对照。按构建里实际有哪些 provider 决定比较哪几项。
# 两个 provider 都链接：它们在所有平台都能编译，探测不到设备时返回空 optional。
# 这样"GLES 与 Metal 是两个不同的 backend device"那条检查在两个平台都跑得到——
# 板子有 GLES 没 Metal，Mac 有 Metal 没 GLES，按探测结果来的话哪边都跑不到。
psk_test(migration_gpu_discovery cpp Pano::ProviderGles Pano::ProviderMetal)
set_tests_properties(sdk.migration_gpu_discovery PROPERTIES LABELS "migration")
target_compile_definitions(psk_test_migration_gpu_discovery
    PRIVATE PANO_TEST_HAS_GLES=1 PANO_TEST_HAS_METAL=1)
psk_test(migration_rgba16_warp cpp Pano::HostProvider)
set_tests_properties(sdk.migration_rgba16_warp PROPERTIES LABELS "migration")
psk_test(migration_dmabuf_image cpp Pano::InteropDmaBuf)
set_tests_properties(sdk.migration_dmabuf_image PROPERTIES LABELS "migration")
psk_test(migration_hevc_configuration cpp Pano::ContainerHevc)
set_tests_properties(sdk.migration_hevc_configuration PROPERTIES LABELS "migration")
psk_test(migration_hevc_bitstream cpp Pano::ContainerHevc)
set_tests_properties(sdk.migration_hevc_bitstream PROPERTIES LABELS "migration")
psk_test(migration_mpp_p010_unpack cpp Pano::ProviderRockchipMpp)
set_tests_properties(sdk.migration_mpp_p010_unpack PROPERTIES LABELS "migration")
# MPP 解码器的对照要真实素材与真实硬件：没有 MPP 的构建里不加入这个目标。
if(PANOSTITCHKIT_HAS_MPP)
    psk_test(migration_mpp_decoder cpp Pano::ProviderRockchipMpp Pano::ContainerOsv)
    set_tests_properties(sdk.migration_mpp_decoder PROPERTIES LABELS "migration")
    if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
        set_tests_properties(sdk.migration_mpp_decoder PROPERTIES ENVIRONMENT
            "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
    endif()
    # 真实 AFBC 帧的 GLES 导入对齐。它跨 MPP、OSV 与 GLES 三方，补的是
    # dmabuf_import 里那条"AFBC 必须用存储尺寸"此前无法验证的主张。
    if(PANOSTITCHKIT_HAS_GLES_GPU)
        psk_test(afbc_import_alignment cpp
            Pano::ProviderRockchipMpp Pano::ContainerOsv Pano::ProviderGles)
        set_tests_properties(sdk.afbc_import_alignment PROPERTIES LABELS "integration")
        if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
            set_tests_properties(sdk.afbc_import_alignment PROPERTIES ENVIRONMENT
                "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
        endif()
    endif()
endif()
psk_test(migration_edge_compensation cpp Pano::RecipeStudio1211)
set_tests_properties(sdk.migration_edge_compensation PROPERTIES LABELS "migration")
# GLES 全局旋转的等价性对照只在有 GLES 后端的构建里加入；没有 GPU 栈时
# 用例自己返回 77 记为跳过。
if(PANOSTITCHKIT_HAS_GLES_GPU)
    psk_test(migration_gles_global_rotation cpp Pano::ProviderGles)
    set_tests_properties(sdk.migration_gles_global_rotation PROPERTIES LABELS "migration")
    psk_test(migration_gles_p010 cpp Pano::ProviderGles)
    set_tests_properties(sdk.migration_gles_p010 PROPERTIES LABELS "migration")
    psk_test(migration_gles_ai_resample cpp Pano::ProviderGles)
    set_tests_properties(sdk.migration_gles_ai_resample PROPERTIES LABELS "migration")
    # AI 那四步的前两步接到 GLES 上之后，与旧实现的**产品级联**逐位对照。
    psk_test(migration_gles_ai_prepare cpp
        Pano::ProviderGles Pano::HostProvider Pano::RecipeStudio1211
        Pano::RecipeStudio1211Gles)
    set_tests_properties(sdk.migration_gles_ai_prepare PROPERTIES LABELS "migration")
    # host 与旧实现 GLES 之间还剩多少差，逐步量。它断言的是**差多少**与
    # **什么性质**，见文件抬头。
    psk_test(gles_host_divergence cpp
        Pano::ProviderGles Pano::HostProvider Pano::RecipeStudio1211
        Pano::RecipeStudio1211Gles)
    set_tests_properties(sdk.gles_host_divergence PROPERTIES LABELS "migration")
    psk_test(migration_gles_cylinder cpp Pano::ProviderGles)
    set_tests_properties(sdk.migration_gles_cylinder PROPERTIES LABELS "migration")
    psk_test(migration_gles_pano_rect cpp Pano::ProviderGles)
    set_tests_properties(sdk.migration_gles_pano_rect PROPERTIES LABELS "migration")
    # DMA-BUF 输入的 PanoRect 还要 MPP 与真实素材；没有 MPP 的构建里不加入。
    if(PANOSTITCHKIT_HAS_MPP)
        psk_test(migration_gles_dmabuf_pano_rect cpp
            Pano::ProviderGles Pano::ProviderRockchipMpp Pano::ContainerOsv)
        set_tests_properties(sdk.migration_gles_dmabuf_pano_rect
            PROPERTIES LABELS "migration")
        if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
            set_tests_properties(sdk.migration_gles_dmabuf_pano_rect PROPERTIES
                ENVIRONMENT
                "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
        endif()
        # 编码侧的迁移对照：新的 MPP 编码器与被替换的那份逐字节相同。
        psk_test(migration_mpp_encoder cpp Pano::ProviderRockchipMpp)
        set_tests_properties(sdk.migration_mpp_encoder PROPERTIES
            LABELS "migration")

        # 端到端零拷贝：解码 → DMA-BUF → GLES 的 ComputeProviding。
        # 它要配方那一层，所以在这里而不在 platforms 下。
        psk_test(native_decode_chain cpp
            Pano::RecipeStudio1211Gles Pano::ProviderRockchipMpp
            Pano::ContainerOsv Pano::InteropDmaBuf Pano::Platform)
        set_tests_properties(sdk.native_decode_chain PROPERTIES
            SKIP_RETURN_CODE 77 LABELS "migration")
        if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
            set_tests_properties(sdk.native_decode_chain PROPERTIES
                ENVIRONMENT
                "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
        endif()
    endif()
endif()

# Metal 全局旋转的等价性对照只在 Apple 上加入。它需要构建期生成的 AIR 头，
# 所以额外带上那个目录。
if(APPLE)
    psk_test(migration_metal_cylinder cpp Pano::ProviderMetal)
    set_tests_properties(sdk.migration_metal_cylinder PROPERTIES LABELS "migration")
    psk_test(migration_metal_pano_rect cpp Pano::ProviderMetal)
    set_tests_properties(sdk.migration_metal_pano_rect PROPERTIES LABELS "migration")
    psk_test(migration_apple_hevc_decoder cpp Pano::ProviderAppleVideo)
    set_tests_properties(sdk.migration_apple_hevc_decoder PROPERTIES LABELS "migration")
    psk_test(migration_apple_hevc_encoder cpp Pano::ProviderAppleVideo)
    set_tests_properties(sdk.migration_apple_hevc_encoder PROPERTIES LABELS "migration")
    psk_test(migration_metal_p010 mm Pano::ProviderMetal)
    # 这条对照要引新模块的头，那些是 C++20；psk_test 默认给 .mm 设的是 17。
    set_target_properties(psk_test_migration_metal_p010 PROPERTIES
        OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    set_tests_properties(sdk.migration_metal_p010 PROPERTIES LABELS "migration")
    psk_test(migration_metal_native_frame cpp Pano::ProviderMetal)
    set_tests_properties(sdk.migration_metal_native_frame PROPERTIES LABELS "migration")
    psk_test(migration_metal_fused cpp Pano::ProviderMetal)
    target_include_directories(psk_test_migration_metal_fused
        PRIVATE "${PROJECT_BINARY_DIR}/generated")
    add_dependencies(psk_test_migration_metal_fused panostitchkit)
    set_tests_properties(sdk.migration_metal_fused PROPERTIES LABELS "migration")
    psk_test(migration_metal_global_rotation cpp Pano::ProviderMetal)
    target_include_directories(psk_test_migration_metal_global_rotation
        PRIVATE "${PROJECT_BINARY_DIR}/generated")
    add_dependencies(psk_test_migration_metal_global_rotation panostitchkit)
    set_tests_properties(sdk.migration_metal_global_rotation PROPERTIES LABELS "migration")
endif()
