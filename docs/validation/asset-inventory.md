# 资产清单（P0）

> 由 `tools/dev/asset_inventory.py` 生成，请勿手工编辑；
> 改分类规则请改脚本的 `MODULE_RULES`。内容只依赖工作区文件，
> 因此 `--check` 可以在 CI 里作为「清单已过期」的门。

对应 [ROADMAP](../ROADMAP.md) P0 第 1 项：在移动任何代码之前，
先记录每个文件的用途、生产引用、测试引用与迁移去向。

## 汇总

| 指标 | 数量 |
| --- | --- |
| 受清点文件 | 255 |
| 合计行数 | 78,120 |
| 进入产品库编译 | 210 |
| 有测试引用 | 83 |
| **依赖 DJI 真实二进制** | **2** |
| 未分类 | 41 |

## DJI 二进制运行期依赖

这些文件在运行期 `dlopen` DJI Studio 的真实编译产物，属于数值对照
oracle，不是产品能力。P0 已把它们全部迁到 `research/harness/dji-hosts/`，
默认不构建、不安装。下表若出现 `src/` 或 `include/` 下的路径即为回归。

| 文件 | 行数 | 命中标记 | 测试引用 |
| --- | ---: | --- | --- |
| `research/harness/dji-hosts/src/high_precision.cpp` | 991 | `ML_ImageStitcherInit` | — |
| `research/harness/dji-hosts/src/dji_eis_runtime.cpp` | 920 | `PanoPreview.full.bundle` | — |

## 按目标模块

### modules/Contracts　`P1`　3 文件 / 532 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `image16.hpp` | 325 | ✓ | cylinder_cpst, gpu_compute, metal_gpu, metal_p010, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_global_rotation, migration_gles_p010, migration_gles_pano_rect, migration_metal_cylinder, migration_metal_fused, migration_metal_global_rotation, migration_metal_pano_rect, migration_pano_rect, p010_bt709, rgba16_float_path, unorm16_half |
| `image.hpp` | 130 | ✓ | — |
| `status.hpp` | 77 | ✓ | — |

### modules/Core　`P1`　5 文件 / 716 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `unorm16_half.cpp` | 354 | ✓ | migration_half, unorm16_half |
| `math.cpp` | 211 | ✓ | migration_video_metadata, migration_view_hold |
| `unorm16_half.hpp` | 69 | ✓ | migration_half, unorm16_half |
| `math.hpp` | 67 | ✓ | migration_video_metadata, migration_view_hold |
| `int128.hpp` | 15 | ✓ | — |

### modules/Kit + modules/Runtime　`P2`　2 文件 / 2,100 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `oq101_main10_stitcher.cpp` | 1818 | ✓ | migration_oq101_configuration, oq101_main10_stitcher |
| `oq101_main10_stitcher.hpp` | 282 | ✓ | migration_oq101_configuration, oq101_main10_stitcher |

### modules/Runtime　`P1`　4 文件 / 500 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `osv_frame_scheduler.cpp` | 309 | ✓ | migration_decode_scheduler, osv_frame_scheduler |
| `parallel_for_rows.hpp` | 86 | ✓ | — |
| `osv_frame_scheduler.hpp` | 59 | ✓ | migration_decode_scheduler, osv_frame_scheduler |
| `bounded_channel.hpp` | 46 | ✓ | — |

### platforms/interop/dmabuf-egl　`P3`　3 文件 / 109 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `dma_buf_image.hpp` | 66 | ✓ | migration_dmabuf_image |
| `egl_display_lease.hpp` | 25 | ✓ | — |
| `dma_buf_identity.hpp` | 18 | ✓ | — |

### platforms/providers/apple-video　`P2`　2 文件 / 1,696 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `video_toolbox_codec.mm` | 1401 | ✓ | metal_gpu, metal_p010, migration_apple_hevc_decoder, migration_apple_hevc_encoder, migration_metal_p010, video_toolbox_codec |
| `video_toolbox_codec.hpp` | 295 | ✓ | metal_gpu, metal_p010, migration_apple_hevc_decoder, migration_apple_hevc_encoder, migration_metal_p010, video_toolbox_codec |

### platforms/providers/host　`P2`　3 文件 / 749 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `p010_bt709.cpp` | 562 | ✓ | metal_p010, migration_gles_p010, migration_p010, p010_bt709 |
| `p010_bt709.hpp` | 124 | ✓ | metal_p010, migration_gles_p010, migration_p010, p010_bt709 |
| `high_capacity_cpu_scope.hpp` | 63 | ✓ | — |

### platforms/providers/metal　`P2`　13 文件 / 7,212 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `metal_gpu.cpp` | 4499 | ✓ | metal_gpu, metal_p010, migration_metal_cylinder, migration_metal_fused, migration_metal_global_rotation, migration_metal_native_frame, migration_metal_pano_rect, pis_flow_ai_estimator |
| `metal_p010.mm` | 1690 | ✓ | metal_gpu, metal_p010, migration_metal_p010 |
| `metal_gpu.hpp` | 263 | ✓ | metal_gpu, metal_p010, migration_metal_cylinder, migration_metal_fused, migration_metal_global_rotation, migration_metal_native_frame, migration_metal_pano_rect, pis_flow_ai_estimator |
| `metal_p010_stub.cpp` | 154 | ✓ | — |
| `metal_p010.hpp` | 140 | ✓ | metal_gpu, metal_p010, migration_metal_p010 |
| `metal_rgba16f_frame.hpp` | 108 | ✓ | — |
| `metal_bgra8_frame.hpp` | 103 | ✓ | — |
| `metal_float_sampler.hpp` | 59 | ✓ | — |
| `metal_float_sampler_glsl.inc` | 49 | — | — |
| `global_rotation_shader.inc` | 48 | — | — |
| `metal_reciprocal.hpp` | 42 | ✓ | — |
| `metal_sin_reduction.hpp` | 35 | ✓ | — |
| `global_rotation_library.mm` | 22 | ✓ | — |

### platforms/providers/opengl　`P3`　18 文件 / 6,027 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `gpu_compute_gles.cpp` | 3343 | ✓ | — |
| `gpu_compute.cpp` | 513 | ✓ | gpu_compute, gpu_p010, migration_gles_ai_resample, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_global_rotation, migration_gles_p010, migration_gles_pano_rect, migration_gpu_discovery |
| `ai_overlap_gles.inc` | 330 | — | — |
| `gpu_compute.hpp` | 238 | ✓ | gpu_compute, gpu_p010, migration_gles_ai_resample, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_global_rotation, migration_gles_p010, migration_gles_pano_rect, migration_gpu_discovery |
| `gpu_stage_validation.cpp` | 235 | ✓ | — |
| `ai_readback_gles.inc` | 199 | — | — |
| `gles_ordinary_statistics.hpp` | 169 | ✓ | — |
| `gles_edge_statistics.hpp` | 160 | ✓ | — |
| `gles_timer_profile.hpp` | 151 | ✓ | — |
| `gpu_compute_backend.hpp` | 137 | ✓ | — |
| `ai_ordinary_statistics_gles.inc` | 109 | — | — |
| `dma_rotation_grid_gles.inc` | 98 | — | — |
| `dma_direct_mesh_gles.inc` | 91 | — | — |
| `gpu_stage_validation.hpp` | 87 | ✓ | — |
| `ai_edge_statistics_gles.inc` | 69 | — | — |
| `ai_model_dma_gles.inc` | 68 | — | — |
| `gpu_compute_gles_stub.cpp` | 20 | ✓ | — |
| `ai_prepare_gles.hpp` | 10 | ✓ | — |

### platforms/providers/rockchip-{mpp,rga}　`P3`　8 文件 / 604 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `mpp_video_decoder.cpp` | 186 | ✓ | migration_mpp_decoder |
| `mpp_video_encoder.cpp` | 168 | ✓ | — |
| `rga_video.cpp` | 65 | ✓ | — |
| `mpp_video_encoder.hpp` | 51 | ✓ | — |
| `mpp_p010_pool.hpp` | 47 | ✓ | — |
| `mpp_p010.hpp` | 45 | ✓ | — |
| `mpp_video_decoder.hpp` | 32 | ✓ | migration_mpp_decoder |
| `rga_video.hpp` | 10 | ✓ | — |

### platforms/providers/{cuda,vaapi}　`P3.5`　7 文件 / 2,500 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `hw_video_codec_ffmpeg.cpp` | 823 | ✓ | — |
| `gpu_compute_cuda.cpp` | 814 | ✓ | — |
| `gpu_compute_cuda_kernels.hpp` | 546 | ✓ | — |
| `hw_video_codec.hpp` | 144 | ✓ | hw_video_codec |
| `hw_video_codec_stub.cpp` | 88 | ✓ | — |
| `hw_video_codec_validation.hpp` | 65 | ✓ | — |
| `gpu_compute_cuda_stub.cpp` | 20 | ✓ | — |

### plugins/cameras/dji　`P2`　7 文件 / 2,742 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `video_metadata.cpp` | 2249 | ✓ | migration_eis_runtime, migration_oq101_configuration, migration_slice_sampling, migration_video_metadata |
| `video_metadata.hpp` | 202 | ✓ | migration_eis_runtime, migration_oq101_configuration, migration_slice_sampling, migration_video_metadata |
| `dji_studio_resources.cpp` | 160 | ✓ | — |
| `dji_studio_resources.hpp` | 45 | ✓ | — |
| `configuration_generation.hpp` | 41 | ✓ | — |
| `dji_model_resource.cpp` | 25 | ✓ | dji_model_resource |
| `dji_model_resource.hpp` | 20 | ✓ | dji_model_resource |

### plugins/containers + plugins/sinks　`P2`　10 文件 / 2,595 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `hevc_mp4_muxer_ffmpeg.cpp` | 742 | ✓ | — |
| `osv_demuxer_ffmpeg.cpp` | 676 | ✓ | — |
| `hevc_configuration.cpp` | 394 | ✓ | hevc_configuration, hevc_mp4_muxer, hw_video_codec, migration_hevc_configuration |
| `hevc_annexb.cpp` | 277 | ✓ | — |
| `osv_demuxer.hpp` | 159 | ✓ | migration_mp4_muxer, migration_osv_demuxer, osv_demuxer |
| `hevc_mp4_muxer.hpp` | 104 | ✓ | hevc_mp4_muxer, migration_mp4_muxer |
| `hevc_configuration.hpp` | 77 | ✓ | hevc_configuration, hevc_mp4_muxer, hw_video_codec, migration_hevc_configuration |
| `hevc_annexb.hpp` | 75 | ✓ | — |
| `hevc_mp4_muxer_stub.cpp` | 51 | ✓ | — |
| `osv_demuxer_stub.cpp` | 40 | ✓ | — |

### plugins/containers/dng　`P2`　2 文件 / 987 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `dng_metadata.cpp` | 851 | ✓ | eis_rotation, migration_ai_stitch, migration_dng_metadata, migration_eis, migration_eis_rotation, migration_flow_stitch, migration_pano_mesh, migration_panorama_remap, migration_stitch, migration_view_hold_builder |
| `dng_metadata.hpp` | 136 | ✓ | eis_rotation, migration_ai_stitch, migration_dng_metadata, migration_eis, migration_eis_rotation, migration_flow_stitch, migration_pano_mesh, migration_panorama_remap, migration_stitch, migration_view_hold_builder |

### plugins/recipes/studio1211　`P2`　45 文件 / 16,808 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `pis_flow_ai_sep_host.cpp` | 2775 | — | — |
| `flow.cpp` | 2116 | ✓ | migration_ai_flow, migration_flow_temporal, migration_optical_flow, migration_rgba16_warp, migration_warped_blend |
| `pis_flow_ai.cpp` | 1921 | ✓ | — |
| `sun_glare.cpp` | 1759 | ✓ | migration_sun_glare |
| `multiband.cpp` | 864 | ✓ | migration_multiband, migration_multiband_blend |
| `seam.cpp` | 832 | ✓ | dynamic_seam_1211, migration_dynamic_seam, migration_seam |
| `nn_color.cpp` | 688 | ✓ | — |
| `pis_flow_ab_sun_glare.cpp` | 483 | ✓ | migration_ab_sun_glare |
| `pis_flow_ai_estimator.cpp` | 456 | ✓ | — |
| `rgba16_flow.cpp` | 404 | ✓ | — |
| `pis_flow_ai_warp.mm` | 397 | ✓ | migration_compensation_gains, migration_compensation_histogram, migration_compensation_pipeline, migration_compensation_postprocess, migration_flow_resample, pis_flow_ai_warp |
| `pis_flow_ai_sep.cpp` | 389 | ✓ | cylinder_cpst, gpu_compute, migration_cpst_alpha_heights, migration_gles_cylinder, migration_metal_cylinder, migration_metal_fused |
| `flow.hpp` | 384 | ✓ | migration_ai_flow, migration_flow_temporal, migration_optical_flow, migration_rgba16_warp, migration_warped_blend |
| `pis_flow_ai_warp.hpp` | 321 | ✓ | migration_compensation_gains, migration_compensation_histogram, migration_compensation_pipeline, migration_compensation_postprocess, migration_flow_resample, pis_flow_ai_warp |
| `pis_flow_ai_temporal.mm` | 239 | ✓ | ai_temporal_portable, migration_flow_temporal, pis_flow_ai_temporal |
| `multiband.hpp` | 234 | ✓ | migration_multiband, migration_multiband_blend |
| `pis_flow_ai_pipeline.hpp` | 192 | ✓ | pis_flow_ai_estimator, pis_flow_ai_pipeline |
| `pis_flow_ai_coreml.mm` | 191 | ✓ | ordinary_portable_model, pis_flow_ai_coreml, pis_flow_ai_temporal |
| `pis_flow_ai_sep_host.hpp` | 190 | — | — |
| `pis_flow_ai_sep.hpp` | 169 | ✓ | cylinder_cpst, gpu_compute, migration_cpst_alpha_heights, migration_gles_cylinder, migration_metal_cylinder, migration_metal_fused |
| `pis_flow_ai_fixed16.cpp` | 163 | ✓ | — |
| `pis_flow_ai_coreml_portable.cpp` | 151 | ✓ | — |
| `pis_flow_ai_temporal_portable.cpp` | 135 | ✓ | — |
| `pis_flow_ai_warp_metal.inc` | 129 | — | — |
| `pis_flow_ai_resample.mm` | 126 | ✓ | pis_flow_ai_resample |
| `seam.hpp` | 117 | ✓ | dynamic_seam_1211, migration_dynamic_seam, migration_seam |
| `pis_flow_ai_ordinary.cpp` | 89 | ✓ | — |
| `pis_flow_ai_coreml.hpp` | 89 | ✓ | ordinary_portable_model, pis_flow_ai_coreml, pis_flow_ai_temporal |
| `pis_flow_ai_portable.cpp` | 87 | ✓ | — |
| `pis_flow_ai_warp_stub.cpp` | 84 | ✓ | — |
| `pis_flow_ab_sun_glare.hpp` | 82 | ✓ | migration_ab_sun_glare |
| `pis_flow_ai_pipeline.cpp` | 79 | ✓ | pis_flow_ai_estimator, pis_flow_ai_pipeline |
| `sun_glare.hpp` | 69 | ✓ | migration_sun_glare |
| `pis_flow_ai_prepare.cpp` | 67 | ✓ | — |
| `pis_flow_ai_temporal_metal.inc` | 58 | — | — |
| `pis_flow_ai_resample_gles.cpp` | 41 | ✓ | — |
| `pis_flow_ai_temporal.hpp` | 39 | ✓ | ai_temporal_portable, migration_flow_temporal, pis_flow_ai_temporal |
| `pis_flow_ai_coreml_output.cpp` | 35 | ✓ | — |
| `pis_flow_ai_threshold_portable.cpp` | 33 | ✓ | — |
| `pis_flow_ai_resample_metal.inc` | 32 | — | — |
| `seam_blend_portable.cpp` | 30 | ✓ | — |
| `pis_flow_ai_resample.hpp` | 30 | ✓ | pis_flow_ai_resample |
| `pis_flow_ai_temporal_pipeline.cpp` | 17 | ✓ | — |
| `pis_flow_ai_coreml_images.cpp` | 15 | ✓ | — |
| `seam_blend_portable.hpp` | 7 | ✓ | — |

### plugins/recipes/studio1211-highprecision　`P4`　16 文件 / 1,239 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `high_precision_flow_coreml.mm` | 175 | ✓ | — |
| `high_precision_pipeline.cpp` | 169 | ✓ | high_precision_pipeline |
| `high_precision_coreml.mm` | 169 | ✓ | high_precision_backbone, high_precision_flow_model |
| `high_precision_prepare.cpp` | 121 | ✓ | — |
| `high_precision_post_coreml.mm` | 100 | ✓ | — |
| `high_precision_seams.cpp` | 99 | — | — |
| `high_precision_coreml.hpp` | 71 | ✓ | high_precision_backbone, high_precision_flow_model |
| `high_precision_tensor.cpp` | 65 | ✓ | — |
| `high_precision_pipeline.hpp` | 54 | ✓ | high_precision_pipeline |
| `high_precision_post_resources.inc` | 52 | — | — |
| `high_precision_coreml_stub.cpp` | 40 | ✓ | — |
| `high_precision_seams.hpp` | 32 | — | — |
| `high_precision_temporal.cpp` | 28 | ✓ | — |
| `high_precision_temporal.hpp` | 23 | ✓ | — |
| `high_precision_prepare.hpp` | 21 | ✓ | — |
| `high_precision_tensor.hpp` | 20 | ✓ | — |

### plugins/recipes/studio1211/geometry　`P2`　17 文件 / 6,970 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `eis_mesh.cpp` | 1945 | ✓ | gpu_compute, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_pano_rect, migration_metal_cylinder, migration_metal_fused, migration_metal_pano_rect, migration_pano_mesh, migration_pano_rect |
| `pano_rect.cpp` | 1529 | ✓ | cylinder_cpst, eis_cpu_cylinder, gpu_compute, high_precision_pipeline, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_pano_rect, migration_metal_cylinder, migration_metal_fused, migration_metal_pano_rect, migration_pano_rect, rgba16_float_path |
| `eis.cpp` | 1068 | ✓ | migration_eis, migration_slice_sampling |
| `eis_global_render.cpp` | 466 | ✓ | eis_global_render, gpu_compute, metal_gpu, migration_global_rotation_cpu, rgba16_float_path |
| `eis_mesh.hpp` | 438 | ✓ | gpu_compute, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_pano_rect, migration_metal_cylinder, migration_metal_fused, migration_metal_pano_rect, migration_pano_mesh, migration_pano_rect |
| `eis_rotation.cpp` | 261 | ✓ | migration_eis, migration_eis_rotation |
| `pano_rect.hpp` | 250 | ✓ | cylinder_cpst, eis_cpu_cylinder, gpu_compute, high_precision_pipeline, migration_gles_cylinder, migration_gles_dmabuf_pano_rect, migration_gles_pano_rect, migration_metal_cylinder, migration_metal_fused, migration_metal_pano_rect, migration_pano_rect, rgba16_float_path |
| `eis.hpp` | 241 | ✓ | migration_eis, migration_slice_sampling |
| `eis_stabilizer.cpp` | 200 | ✓ | eis_stabilizer, migration_eis_runtime |
| `projection.cpp` | 120 | ✓ | migration_projection |
| `eis_heading_atan2.hpp` | 93 | ✓ | — |
| `eis_rotation.hpp` | 92 | ✓ | migration_eis, migration_eis_rotation |
| `eis_global_render.hpp` | 79 | ✓ | eis_global_render, gpu_compute, metal_gpu, migration_global_rotation_cpu, rgba16_float_path |
| `eis_half_angle_math.hpp` | 63 | ✓ | — |
| `projection.hpp` | 47 | ✓ | migration_projection |
| `eis_stabilizer.hpp` | 40 | ✓ | eis_stabilizer, migration_eis_runtime |
| `eis_frame_matrices.hpp` | 38 | ✓ | migration_eis_runtime |

### plugins/recipes/studio1211/photometric　`P2`　31 文件 / 6,273 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `exposure.cpp` | 3092 | ✓ | migration_exposure, migration_exposure_field |
| `edge_compensation.cpp` | 469 | ✓ | high_precision_compensation_parameters, migration_edge_compensation |
| `exposure.hpp` | 371 | ✓ | migration_exposure, migration_exposure_field |
| `compensation_postprocess.cpp` | 328 | ✓ | — |
| `edge_compensation.hpp` | 297 | ✓ | high_precision_compensation_parameters, migration_edge_compensation |
| `compensation_images.cpp` | 260 | ✓ | — |
| `edge_light_portable.cpp` | 242 | ✓ | — |
| `compensation_histogram.cpp` | 231 | ✓ | — |
| `compensation_gains.cpp` | 176 | ✓ | — |
| `compensation_histogram_portable.cpp` | 98 | ✓ | — |
| `compensation_color_portable.cpp` | 94 | ✓ | — |
| `compensation_alpha.cpp` | 68 | ✓ | migration_compensation_alpha |
| `compensation_scale.hpp` | 67 | ✓ | — |
| `mps_gaussian_portable.cpp` | 65 | ✓ | — |
| `edge_compensation_metal.inc` | 52 | — | — |
| `compensation_correct_portable.cpp` | 50 | ✓ | — |
| `edge_mask_portable.cpp` | 49 | ✓ | — |
| `compensation_prepare_portable.cpp` | 47 | ✓ | — |
| `compensation_histogram_metal.inc` | 45 | — | — |
| `compensation_color_metal.inc` | 33 | — | — |
| `compensation_alpha.hpp` | 26 | ✓ | migration_compensation_alpha |
| `edge_mask_byte_tables.hpp` | 24 | ✓ | — |
| `compensation_frame.cpp` | 20 | ✓ | — |
| `edge_light_portable.hpp` | 13 | ✓ | — |
| `compensation_prepare_metal.inc` | 12 | — | — |
| `compensation_color_portable.hpp` | 8 | ✓ | — |
| `compensation_correct_portable.hpp` | 8 | ✓ | — |
| `compensation_histogram_portable.hpp` | 7 | ✓ | — |
| `compensation_prepare_portable.hpp` | 7 | ✓ | — |
| `edge_mask_portable.hpp` | 7 | ✓ | — |
| `mps_gaussian_portable.hpp` | 7 | ✓ | — |

### plugins/recipes/traditional　`P4`　2 文件 / 1,702 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `traditional_compensation.cpp` | 1528 | — | — |
| `traditional_compensation.hpp` | 174 | — | — |

### recipes + research/harness (split)　`P0+P2`　2 文件 / 4,668 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `stitcher.cpp` | 3925 | ✓ | high_precision_pipeline, migration_ai_stitch, migration_blend_weights, migration_flow_stitch, migration_multiband_blend, migration_panorama_remap, migration_stitch, migration_studio_dispatch, migration_studio_stitch, migration_view_hold, migration_view_hold_builder, migration_warped_blend |
| `stitcher.hpp` | 743 | ✓ | high_precision_pipeline, migration_ai_stitch, migration_blend_weights, migration_flow_stitch, migration_multiband_blend, migration_panorama_remap, migration_stitch, migration_studio_dispatch, migration_studio_stitch, migration_view_hold, migration_view_hold_builder, migration_warped_blend |

### research/harness/dji-hosts　`P0`　14 文件 / 8,008 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `pis_flow_ai_ab.cpp` | 1471 | — | — |
| `pis_flow_ab_sep.cpp` | 1356 | — | — |
| `raw_stitcher.cpp` | 1237 | — | — |
| `high_precision_compensation.cpp` | 1161 | — | — |
| `high_precision.cpp` | 991 | — | — |
| `dji_eis_runtime.cpp` | 920 | — | — |
| `pis_flow_ai_ab.hpp` | 159 | — | — |
| `pis_flow_ab_sep.hpp` | 155 | — | — |
| `raw_stitcher.hpp` | 154 | — | — |
| `high_precision_compensation.hpp` | 123 | — | — |
| `high_precision.hpp` | 113 | — | — |
| `dji_eis_runtime.hpp` | 73 | — | — |
| `ml_fis_runtime_lease.cpp` | 67 | — | — |
| `ml_fis_runtime_lease.hpp` | 28 | — | — |

### unclassified　`-`　41 文件 / 3,383 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `ordinary_rknn.hpp` | 420 | ✓ | — |
| `ordinary_graph.inc` | 315 | — | — |
| `ai_metal_cache.hpp` | 299 | ✓ | — |
| `ordinary_gles_session.hpp` | 204 | ✓ | — |
| `apple_objc_runtime.hpp` | 187 | ✓ | — |
| `row_worker_pool.hpp` | 167 | ✓ | — |
| `nn_sha256.hpp` | 151 | ✓ | — |
| `ordinary_gles_graph.hpp` | 147 | ✓ | — |
| `video_toolbox_codec_stub.cpp` | 137 | ✓ | — |
| `ai_transfer_batch.hpp` | 111 | ✓ | — |
| `temporal_half.hpp` | 90 | ✓ | — |
| `ordinary_statistics_analysis.hpp` | 87 | ✓ | — |
| `nn_conv_fixed16_glsl.inc` | 75 | — | — |
| `serial_worker.hpp` | 74 | ✓ | — |
| `verified_model_cache.hpp` | 70 | ✓ | — |
| `stage_profile.hpp` | 69 | ✓ | — |
| `ordinary_mnn.hpp` | 67 | ✓ | — |
| `nn_fixed16.hpp` | 66 | ✓ | — |
| `panostitchkit.hpp` | 60 | ✓ | main |
| `nn_fixed16_glsl.inc` | 59 | — | — |
| `compensated_blend_portable.cpp` | 58 | ✓ | — |
| `native_dma_completion.hpp` | 57 | ✓ | — |
| `ordinary_buffer_plan.hpp` | 44 | ✓ | — |
| `nn_conv_native_float_glsl.inc` | 40 | — | — |
| `ai_model_dma_input.hpp` | 34 | ✓ | — |
| `nn_elementwise_glsl.inc` | 34 | — | — |
| `gpu_bgra8_frame.hpp` | 29 | ✓ | — |
| `pano_mask_snapshot.hpp` | 28 | ✓ | — |
| `gpu_bgra8_frame.hpp` | 24 | ✓ | — |
| `nn_upsample_fixed16_glsl.inc` | 24 | — | — |
| `ai_model_dma_input.hpp` | 24 | ✓ | — |
| `dji_eis_runtime_internal.hpp` | 20 | — | — |
| `ai_gpu_overlap.hpp` | 18 | ✓ | — |
| `ordinary_model.hpp` | 17 | ✓ | — |
| `nn_validate_half_glsl.inc` | 15 | — | — |
| `gpu_image_processing.hpp` | 14 | ✓ | — |
| `ai_estimator_stages.hpp` | 13 | ✓ | — |
| `ai_prepare_gpu.hpp` | 10 | ✓ | — |
| `ai_portable.hpp` | 9 | ✓ | — |
| `ordinary_graph.hpp` | 9 | ✓ | — |
| `compensated_blend_portable.hpp` | 7 | ✓ | — |

## 迁移燃尽（P2–P4）

每完成一项迁移，必须同时存在 `tests/` 下带 `migration` label 的逐位
等价对照。没有对照的不算迁移完成——那只是新代码能编译。

| 指标 | 数值 |
| --- | --- |
| 产品源文件总数 | 145 |
| 已完整迁移 | 54 |
| 部分迁移 | 16 |
| 待迁移 | 91 |
| 产品源码总行数 | 54,190 |
| 待迁移行数 | 30,009 |
| 完成度（按行） | 44.6% |

口径不变：**不退役旧实现就不算完**，上面按整份文件算。但那三万行里有相当
一部分不是「还没干的活」，所以再分一层——否则读数字的人会把「已经决定保留」
当成「落后」。

| 剩余行数的去向 | 行数 | 说明 |
| --- | ---: | --- |
| 按决定保留到 P5 | 11,030 | 见下表，每条都指向 ROADMAP 里的决定 |
| 大文件的剩余部分 | 12,745 | 已迁走一部分，剩下的仍要迁 |
| 尚未开始 | 6,234 | |

### 按决定保留到 P5

**行数是整份文件的大小，不是剩余部分的大小**——与上面的 headline 同一套
保守口径。`metal_gpu.cpp` 的 4,499 行里绝大部分已经迁出，留下的只有会话
外观；它仍按 4,499 计，因为旧实现一天不退役，那份文件就一天还在。这张表
回答的是「这些文件为什么还在」，不是「还剩多少行要写」。

| 文件 | 整份行数 | 决定 |
| --- | ---: | --- |
| `src/metal_gpu.cpp` | 4499 | 三个渲染 operation 与原生帧桥接均已迁出；剩下的会话外观（池容量策略、缓存裁剪、传输计数）属于组合层 |
| `src/stitcher.cpp` | 3925 | 每一族都已迁出并逐位对照（见下表的详细清单）；剩下的只有对高精度那条独立子系统的转发，而分派已改为按接口注入它。按三步迁移规则，旧实现的退休留到 P5 |
| `src/hw_video_codec_ffmpeg.cpp` | 823 | P3.5；板子上没有可验证的 CUDA/VAAPI 设备（ROADMAP D-3） |
| `src/gpu_compute_cuda.cpp` | 814 | P3.5；同上（ROADMAP D-3） |
| `src/gpu_compute.cpp` | 513 | 会话外观与二十余个入口的转发属于组合层；整份搬过去等于重建那个单体（ROADMAP P3） |
| `src/pis_flow_ai_estimator.cpp` | 456 | 跨 CoreML、GPU 处理与串行 worker 的编排，属于 P4 规模的组合，不按 operation 迁 |

### 已迁移

| 旧实现 | 新位置 |
| --- | --- |
| `src/compensated_blend_portable.cpp` | platforms/providers/host/src/seam_blend.cpp |
| `src/compensation_alpha.cpp` | plugins/recipes/studio1211/src/compensation_alpha.cpp |
| `src/compensation_color_portable.cpp` | platforms/providers/host/src/color_statistics.cpp |
| `src/compensation_correct_portable.cpp` | platforms/providers/host/src/compensation_correct.cpp |
| `src/compensation_frame.cpp` | plugins/recipes/studio1211/src/compensation_frame.cpp |
| `src/compensation_gains.cpp` | plugins/recipes/studio1211/src/compensation_gains.cpp |
| `src/compensation_histogram.cpp` | plugins/recipes/studio1211/src/compensation_histogram.cpp |
| `src/compensation_histogram_portable.cpp` | platforms/providers/host/src/histogram_statistics.cpp |
| `src/compensation_postprocess.cpp` | plugins/recipes/studio1211/src/compensation_postprocess.cpp |
| `src/compensation_prepare_portable.cpp` | platforms/providers/host/src/compensation_prepare.cpp |
| `src/dng_metadata.cpp` | plugins/containers/dng/src/metadata.cpp |
| `src/edge_compensation.cpp` | plugins/recipes/studio1211 |
| `src/edge_light_portable.cpp` | platforms/providers/host + plugins/recipes/studio1211（编排入口） |
| `src/edge_mask_portable.cpp` | platforms/providers/host/src/edge_light.cpp |
| `src/eis_mesh.cpp` | plugins/recipes/studio1211/src/pano_mesh.cpp |
| `src/eis_rotation.cpp` | plugins/recipes/studio1211 |
| `src/exposure.cpp` | plugins/recipes/studio1211 exposure.cpp + exposure_field.cpp |
| `src/flow.cpp` | plugins/recipes/studio1211/src/optical_flow.cpp |
| `src/hevc_annexb.cpp` | plugins/containers/hevc |
| `src/hevc_configuration.cpp` | plugins/containers/hevc |
| `src/hevc_mp4_muxer_ffmpeg.cpp` | plugins/containers/mp4 |
| `src/hevc_mp4_muxer_stub.cpp` | plugins/containers/mp4（hevc_muxer_unavailable.cpp） |
| `src/internal/bounded_channel.hpp` | modules/Runtime/include/pano/runtime/channel.hpp |
| `src/internal/dma_buf_identity.hpp` | platforms/interop/dmabuf-egl |
| `src/internal/edge_mask_byte_tables.hpp` | platforms/providers/host src/edge_mask_tables.hpp |
| `src/internal/egl_display_lease.hpp` | platforms/interop/dmabuf-egl（display lease 由 GLES provider 的上下文直接管理，不再单列） |
| `src/internal/eis_half_angle_math.hpp` | plugins/recipes/studio1211 heading_math.hpp |
| `src/internal/eis_heading_atan2.hpp` | plugins/recipes/studio1211 heading_math.hpp |
| `src/internal/metal_float_sampler.hpp` | platforms/providers/host metal_compatible_math.hpp |
| `src/internal/metal_reciprocal.hpp` | platforms/providers/host/src/metal_compatible_math.cpp |
| `src/internal/mpp_p010.hpp` | platforms/providers/rockchip-mpp |
| `src/internal/nn_fixed16.hpp` | platforms/providers/host ordinary_fixed16.hpp |
| `src/internal/nn_sha256.hpp` | modules/Core/include/pano/core/digest.hpp |
| `src/mpp_video_decoder.cpp` | platforms/providers/rockchip-mpp |
| `src/mps_gaussian_portable.cpp` | platforms/providers/host/src/gaussian_blur.cpp |
| `src/multiband.cpp` | plugins/recipes/studio1211/src/multiband.cpp |
| `src/nn_color.cpp` | plugins/recipes/studio1211/src/nn_color.cpp |
| `src/osv_demuxer_ffmpeg.cpp` | plugins/containers/osv |
| `src/osv_demuxer_stub.cpp` | plugins/containers/osv（demuxer_unavailable.cpp） |
| `src/osv_frame_scheduler.cpp` | modules/Runtime/src/decode_scheduler.cpp |
| `src/p010_bt709.cpp` | platforms/providers/host/src/p010_bt709.cpp |
| `src/pis_flow_ab_sun_glare.cpp` | plugins/recipes/studio1211/src/ab_sun_glare.cpp |
| `src/pis_flow_ai.cpp` | plugins/recipes/studio1211/src/ai_flow.cpp |
| `src/pis_flow_ai_fixed16.cpp` | platforms/providers/host/src/ordinary_fixed16.cpp |
| `src/pis_flow_ai_portable.cpp` | platforms/providers/host/src/flow_resample.cpp |
| `src/pis_flow_ai_threshold_portable.cpp` | platforms/providers/host/src/flow_resample.cpp |
| `src/projection.cpp` | plugins/recipes/studio1211/src/projection.cpp |
| `src/rga_video.cpp` | platforms/interop/dmabuf-egl + platforms/providers/rockchip-rga |
| `src/rgba16_flow.cpp` | platforms/providers/host/src/rgba16_warp.cpp |
| `src/seam.cpp` | plugins/recipes/studio1211 seam.cpp + dynamic_seam.cpp |
| `src/seam_blend_portable.cpp` | platforms/providers/host/src/seam_blend.cpp |
| `src/sun_glare.cpp` | platforms/providers/host/src/sun_glare.cpp |
| `src/unorm16_half.cpp` | modules/Core/src/half.cpp |
| `src/video_metadata.cpp` | plugins/containers/isobmff + modules/Core wire + plugins/cameras/dji |

### 部分迁移（仍计入待迁移）

| 文件 | 已迁走的部分 |
| --- | --- |
| `src/compensation_images.cpp` | 传统补偿一帧的编排（构造时的 DSP 几何、extent 与曲线滤波系数；分析链的直方图采集 → 归约 → 边界 → 灰度 → 块可信度 → 颜色统计 → 求解）→ plugins/recipes/studio1211/compensation_pipeline。AI 那条带状态的 Analyzer 类未迁——它跨 GLES/Metal 与串行 worker，属于组合层 |
| `src/eis.cpp` | 四元数运算、逐切片旋转表与方向锁定 → plugins/recipes/studio1211；从相机元数据取样的两个便捷重载留给组合层 |
| `src/eis_global_render.cpp` | 矩阵合成 composeGlobalRotation → plugins/recipes/studio1211；两个 CPU 渲染入口 → platforms/providers/host；从研究 Runtime Host 矩阵桥接的 makeDjiOsmo360GlobalRotation 留给组合层 |
| `src/eis_stabilizer.cpp` | 姿态采样（行时间在 float 上连乘、曝光在 double 上算、相位走整数除法、previous 为空时复制当前组）与时序前置（含 3840×3840 的硬要求）→ plugins/recipes/studio1211/eis_runtime，逐位对照；Studio 视图矩阵的合成同样迁入，但旧的 studioView 是文件私有的，只能经 stabilizer::matrices() 间接触及——**逐位对照够不到它**，目前由性质断言约束（基变换对合、不对易），这是写明的缺口。stabilizer 的状态机待迁 |
| `src/gpu_compute.cpp` | 后端发现（queryGpuComputeBackends 的探测部分）→ platforms/providers/{gles,metal}/discovery.cpp，并产出 modules/Platform 的 DeviceDescriptor；会话外观与二十余个渲染入口的转发属于组合层，整份搬过去等于重建那个单体 |
| `src/gpu_compute_gles.cpp` | 运行期入口表、EGL 上下文、program 缓存、资源缓存、host↔纹理搬运，以及 globalRotation 与 P010→RGBA16Float 两个 kernel → platforms/providers/gles；PanoRect 与 CPST Cylinder 两个网格 operation、AI 重采样、DMA-BUF 导入（EGL 属性构造、AFBC modifier、NV12/NV15 双平面偏移与有界LRU 缓存）也已迁入（网格与逐列补偿的契约在 modules/Contracts）；把基础着色器改写成外部纹理版本的 externalSamplingSource 与裁剪/存储尺寸绑定也已迁入；DMA-BUF 版 PanoRect **不需要**独立路径——导入 + 外部采样改写 + 已迁 kernel 的组合与它逐字节相同（见 tests/test_migration_gles_dmabuf_pano_rect.cpp）；DMA-BUF 版 Cylinder、AI warp/overlap/prepare/blend 与 ordinary 统计待迁 |
| `src/gpu_stage_validation.cpp` | 全局旋转的合法性判据与尺寸补全 → modules/Contracts/global_rotation，三个后端共用（此前 GlobalRotation3 有四份定义、行列式有三份实现，默认值还不一致）；网格、遮罩与逐列补偿的校验此前已作为 contracts 类型的成员迁出；Cylinder 的 EffectControl→textureScale 落在配方（算式逐字一致），标量范围检查落在两个 provider；PanoRect 的行区间检查落在 provider，写法不同但在 rowCount≠0 已先检查的前提下等价。整份已落位 |
| `src/math.cpp` | 四元数的基本运算与 slerp、矩阵↔四元数、DJI 外参旋转→ modules/Core + plugins/recipes/studio1211/quaternion_slerp；DJI 版的向量旋转（先归一化、对角线写作 1-2yy-2zz）与 Core 的 Quaternion::rotate() **不逐位相同**，已单列为 rotateDjiCompatible 并在 ViewHold 与 EIS 两处换过去。viewHoldCorrection 产品路径上没有调用方，不迁 |
| `src/metal_gpu.cpp` | 运行期垫片、设备上下文、资源缓存、渲染通道与命令提交、AIR 库注册，以及 globalRotation kernel → platforms/providers/metal；PanoRect、CPST Cylinder 与原生帧桥接（按像素格式参数化的有界池 + staging 搬运，BGRA8Unorm 与 RGBA16Float 共用一份）已迁入。融合的 CpstCylinder+GlobalRotation **不需要**第三条代码路径：串接两个已迁 kernel 的输出与它逐位相同（见 tests/test_migration_metal_fused.cpp），补上的只是 transfer.hpp 里的读回入口。**剩下的只有会话外观本身**——含池容量 {3,4} 的策略、缓存裁剪与传输计数，属于组合层。（此前这条写的『补偿与统计各 stage、AI 重采样待迁』是错的：metal_gpu.cpp 里没有这些，AI 重采样在 pis_flow_ai_resample.mm） |
| `src/metal_p010.mm` | P010 ↔ RGBA16Float 的两个 compute kernel（MSL 逐字搬运，BT.709 参数用 contracts/bt709.hpp 的同一份）→ platforms/providers/metal/kernels/p010_convert；provider 也因此补上了 compute dispatch（此前三个已迁 kernel 都是 render pipeline）。会话外观、CVMetalTextureCache 的原生帧互操作、GPU decode 池与融合的 Global→P010 未迁——它们都要经 VideoToolbox 的 CVPixelBuffer，属于原生帧互操作那一片，是切片边界 |
| `src/oq101_main10_stitcher.cpp` | 几何解析（选项 × 素材事实 → 十四个固定尺寸，以及那一串互相咬合的拒绝条件）→ plugins/recipes/studio1211/oq101_configuration，元数据由调用方先取出来，配方不认识 MP4。对照只比**接受/拒绝**（旧的 resolveInitialization 是文件私有的，用公开 initialize() 当 oracle，它先解析配置后加载资源）；派生尺寸用咬合性质钉，底下的 seam 几何已有 38880 组逐位对照——这是写明的缺口。会话状态机与三条 processFrame 待迁，它们要落在应用层组合（Kit 的 Context/Session） |
| `src/pano_rect.cpp` | 遮罩解析、网格光栅化与三条渲染路径 → plugins/recipes/studio1211；按版本从资源目录找遮罩的四个便捷入口留给组合层 |
| `src/pis_flow_ai_sep.cpp` | CPST payload 的类型与自校验此前已随 pano_rect 迁出；这次补上 alpha 高度对 Cylinder 源图几何的业务校验 → plugins/recipes/studio1211/pano_rect。gamma 视图的校验**不单独迁**——它就是一个 RGBA16Float 视图，contracts 的 Rgba16FloatSpan::validate() 已覆盖其全部检查（还多查首地址对齐），八种情形的接受/拒绝逐一对过。Metal 原生帧那半边未迁 |
| `src/pis_flow_ai_temporal_portable.cpp` | CPU 的 5x5 可分离滤波、边界接合与有状态时域滤波 → platforms/providers/host；GLES 路由待迁（属 P3） |
| `src/stitcher.cpp` | novelLinearShrinkMasterWeight → plugins/recipes/studio1211/multiband_weights（另两条纵向混合权重曲线此前已迁，这次补上穷举的直接对照）；DJI 版四元数 slerp/归一化/求逆 → quaternion_slerp；经纬 ViewHold 采样表与 8/16 位两条重采样入口 → view_hold；全景 remap 表（含 DJI 外参旋转与鱼眼投影的坐标缩放）与两条 warp 入口与 RGBA16 的线性融合 → panorama_remap（multiband / AI-color 在 RGBA16 通路上明确拒绝，不退化）；8 位的线性融合同样迁入，而 multiband / AI-color **不需要**在这里重写——warp + multiband.hpp 里早已迁好的融合，其组合与旧实现逐字节相同（第三次同类验证）；warp 之后的融合（8/16 位五种线性模式）与它的标量增益 → warped_blend，边界改由实际 alpha 扫描给出，与 remap 表的那条分开——补偿与光流会在 warp 之后改写 alpha，两者此后不再一致，multiband 再次由组合覆盖（第四次同类验证）；拼接编排（simpleStitchSeams 的五步顺序、从鱼眼原图的全程入口、按格式分叉的便捷入口与 RGBA16 那条）→ stitch，曝光增益场的整条链 → exposure_field::computeExposureGainField——两者都只有编排没有算法，对照钉的是**顺序**；产品配置解析（两条 selector、设备类型、并行开关）与 seam 几何 → studio_dispatch，38880 组几何穷举逐位相同；光流对齐的拼接编排（seam 入口与从鱼眼原图的全程入口，含 seam 带的截取与回填）→ flow_stitch，融合模式的路由 blendWarpedByMode 落在stitch；AI 光流那一族（core/cap 的两级舍入、动态接缝的两次坐标搬运、cap 的固定回填方向）→ ai_stitch；顶层的产品级分派 → studio_stitch（1280 组配置逐一比较接受/拒绝，走通的 508 组再逐字节对照；高精度那条链按接口注入，它本身还没迁）；ViewHold 的构造（panoramaToImu 的乘法顺序与 DJI 版归一化、矩阵→四元数的四条分支、扫描方向判定）→ view_hold_builder + quaternion_slerp。旧实现的五个入口里四个是转发壳，迁过来只留两对——容器解析留在调用方，配方不认识 DNG 也不认识 MP4 |
| `src/video_toolbox_codec.mm` | HEVC Main10 的**解码器与编码器**（都是 host P010 那一路）→ platforms/providers/apple-video；配置校验拆成不碰 VideoToolbox 的纯函数，任何平台都测；CF/CoreMedia 的支撑（所有权包装、时间换算、颜色标签、P010 属性）两边共用一份。capabilities 查询与编解码器的原生 CVPixelBuffer 出入口未迁——后者要跟 Metal 的 P010 互操作一起迁，是切片边界不是遗漏 |

### 待迁移的前 20 大文件

| 文件 | 行数 | 目标模块 | 阶段 |
| --- | ---: | --- | --- |
| `metal_gpu.cpp` | 4499 | platforms/providers/metal | P2 |
| `stitcher.cpp` | 3925 | recipes + research/harness (split) | P0+P2 |
| `gpu_compute_gles.cpp` | 3343 | platforms/providers/opengl | P3 |
| `oq101_main10_stitcher.cpp` | 1818 | modules/Kit + modules/Runtime | P2 |
| `metal_p010.mm` | 1690 | platforms/providers/metal | P2 |
| `pano_rect.cpp` | 1529 | plugins/recipes/studio1211/geometry | P2 |
| `video_toolbox_codec.mm` | 1401 | platforms/providers/apple-video | P2 |
| `eis.cpp` | 1068 | plugins/recipes/studio1211/geometry | P2 |
| `hw_video_codec_ffmpeg.cpp` | 823 | platforms/providers/{cuda,vaapi} | P3.5 |
| `gpu_compute_cuda.cpp` | 814 | platforms/providers/{cuda,vaapi} | P3.5 |
| `gpu_compute.cpp` | 513 | platforms/providers/opengl | P3 |
| `eis_global_render.cpp` | 466 | plugins/recipes/studio1211/geometry | P2 |
| `pis_flow_ai_estimator.cpp` | 456 | plugins/recipes/studio1211 | P2 |
| `ordinary_rknn.hpp` | 420 | unclassified | - |
| `pis_flow_ai_warp.mm` | 397 | plugins/recipes/studio1211 | P2 |
| `pis_flow_ai_sep.cpp` | 389 | plugins/recipes/studio1211 | P2 |
| `ai_metal_cache.hpp` | 299 | unclassified | - |
| `compensation_images.cpp` | 260 | plugins/recipes/studio1211/photometric | P2 |
| `pis_flow_ai_temporal.mm` | 239 | plugins/recipes/studio1211 | P2 |
| `gpu_stage_validation.cpp` | 235 | platforms/providers/opengl | P3 |

## 进入产品库但无测试引用

迁移这些文件时没有回归网可依赖；P0 之后按需补齐契约测试。

- `src/gpu_compute_gles.cpp` — 3343 行 → platforms/providers/opengl
- `src/pis_flow_ai.cpp` — 1921 行 → plugins/recipes/studio1211
- `src/hw_video_codec_ffmpeg.cpp` — 823 行 → platforms/providers/{cuda,vaapi}
- `src/gpu_compute_cuda.cpp` — 814 行 → platforms/providers/{cuda,vaapi}
- `src/hevc_mp4_muxer_ffmpeg.cpp` — 742 行 → plugins/containers + plugins/sinks
- `src/nn_color.cpp` — 688 行 → plugins/recipes/studio1211
- `src/osv_demuxer_ffmpeg.cpp` — 676 行 → plugins/containers + plugins/sinks
- `src/gpu_compute_cuda_kernels.hpp` — 546 行 → platforms/providers/{cuda,vaapi}
- `src/pis_flow_ai_estimator.cpp` — 456 行 → plugins/recipes/studio1211
- `src/internal/ordinary_rknn.hpp` — 420 行 → unclassified
- `src/rgba16_flow.cpp` — 404 行 → plugins/recipes/studio1211
- `src/compensation_postprocess.cpp` — 328 行 → plugins/recipes/studio1211/photometric
- `src/internal/ai_metal_cache.hpp` — 299 行 → unclassified
- `src/hevc_annexb.cpp` — 277 行 → plugins/containers + plugins/sinks
- `src/compensation_images.cpp` — 260 行 → plugins/recipes/studio1211/photometric
- `src/edge_light_portable.cpp` — 242 行 → plugins/recipes/studio1211/photometric
- `src/gpu_stage_validation.cpp` — 235 行 → platforms/providers/opengl
- `src/compensation_histogram.cpp` — 231 行 → plugins/recipes/studio1211/photometric
- `src/internal/ordinary_gles_session.hpp` — 204 行 → unclassified
- `src/internal/apple_objc_runtime.hpp` — 187 行 → unclassified
- `src/compensation_gains.cpp` — 176 行 → plugins/recipes/studio1211/photometric
- `src/high_precision_flow_coreml.mm` — 175 行 → plugins/recipes/studio1211-highprecision
- `src/internal/gles_ordinary_statistics.hpp` — 169 行 → platforms/providers/opengl
- `src/mpp_video_encoder.cpp` — 168 行 → platforms/providers/rockchip-{mpp,rga}
- `src/internal/row_worker_pool.hpp` — 167 行 → unclassified
- `src/pis_flow_ai_fixed16.cpp` — 163 行 → plugins/recipes/studio1211
- `src/dji_studio_resources.cpp` — 160 行 → plugins/cameras/dji
- `src/internal/gles_edge_statistics.hpp` — 160 行 → platforms/providers/opengl
- `src/metal_p010_stub.cpp` — 154 行 → platforms/providers/metal
- `src/pis_flow_ai_coreml_portable.cpp` — 151 行 → plugins/recipes/studio1211
- …… 另有 97 个文件
