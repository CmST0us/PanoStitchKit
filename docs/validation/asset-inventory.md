# 资产清单（P0）

> 由 `tools/dev/asset_inventory.py` 生成，基线 `426f4ab`。
> 不要手工编辑；改分类规则请改脚本的 `MODULE_RULES`。

对应 [ROADMAP](../ROADMAP.md) P0 第 1 项：在移动任何代码之前，
先记录每个文件的用途、生产引用、测试引用与迁移去向。

## 汇总

| 指标 | 数量 |
| --- | --- |
| 受清点文件 | 185 |
| 合计行数 | 169,562 |
| 进入产品库编译 | 174 |
| 有测试引用 | 57 |
| **依赖 DJI 真实二进制** | **25** |
| 未分类 | 6 |

## DJI 二进制运行期依赖（P0 必须迁出产品闭包）

这些文件在运行期 `dlopen` DJI Studio 的真实编译产物，属于数值对照
oracle，不是产品能力。目标：`research/harness/dji-hosts/`，默认不构建。

| 文件 | 行数 | 命中标记 | 测试引用 |
| --- | ---: | --- | --- |
| `src/stitcher.cpp` | 4415 | `DjiHighPrecisionCompensationHost`, `DjiHighPrecisionHost`, `DjiPisFlowAbSepHost`, `DjiPisFlowAiAbHost` | test_high_precision_pipeline.cpp |
| `src/pis_flow_ai_sep.cpp` | 3283 | `DualStitcher`, `libdInfer`, `openmcv2` | test_cylinder_cpst.cpp, test_gpu_compute.cpp |
| `src/oq101_main10_stitcher.cpp` | 2060 | `DualStitcher`, `libdInfer`, `openmcv2` | test_oq101_main10_stitcher.cpp |
| `src/traditional_compensation.cpp` | 1528 | `DualStitcher`, `libdInfer`, `openmcv2` | — |
| `src/pis_flow_ai_ab.cpp` | 1471 | `DjiPisFlowAiAbHost`, `DualStitcher`, `libdInfer`, `openmcv2` | — |
| `src/pis_flow_ab_sep.cpp` | 1356 | `DjiPisFlowAbSepHost`, `DualStitcher`, `libdInfer`, `openmcv2` | — |
| `src/raw_stitcher.cpp` | 1237 | `DjiRawStitcherHost`, `DualStitcher`, `libdInfer`, `openmcv2` | — |
| `src/high_precision_compensation.cpp` | 1161 | `DjiHighPrecisionCompensationHost`, `DualStitcher`, `libdInfer`, `openmcv2` | — |
| `src/high_precision.cpp` | 991 | `DjiHighPrecisionHost`, `ML_GetStitcherImageInfo`, `ML_ImageStitcher` | — |
| `src/dji_eis_runtime.cpp` | 916 | `DjiEisRuntimeHost`, `EisInit` | — |
| `src/seam.cpp` | 832 | `openmcv2` | test_dynamic_seam_1211.cpp |
| `include/panostitchkit/stitcher.hpp` | 808 | `DjiHighPrecisionCompensationHost`, `DjiHighPrecisionHost`, `DjiPisFlowAbSepHost`, `DjiPisFlowAiAbHost` 等 5 项 | test_high_precision_pipeline.cpp |
| `include/panostitchkit/pis_flow_ai_sep.hpp` | 347 | `DualStitcher` | test_cylinder_cpst.cpp, test_gpu_compute.cpp |
| `include/panostitchkit/pano_rect.hpp` | 250 | `DualStitcher` | test_cylinder_cpst.cpp, test_eis_cpu_cylinder.cpp, test_gpu_compute.cpp, test_high_precision_pipeline.cpp, test_rgba16_float_path.cpp |
| `src/dji_studio_resources.cpp` | 176 | `PanoPreview.full.bundle` | — |
| `include/panostitchkit/pis_flow_ai_ab.hpp` | 159 | `DjiPisFlowAiAbHost`, `DualStitcher`, `libdInfer`, `openmcv2` | — |
| `include/panostitchkit/pis_flow_ab_sep.hpp` | 155 | `DjiPisFlowAbSepHost`, `DualStitcher` | — |
| `include/panostitchkit/raw_stitcher.hpp` | 154 | `DjiRawStitcherHost` | — |
| `include/panostitchkit/high_precision_compensation.hpp` | 123 | `DjiHighPrecisionCompensationHost`, `DjiHighPrecisionHost`, `DualStitcher`, `openmcv2` | — |
| `include/panostitchkit/seam.hpp` | 117 | `openmcv2` | test_dynamic_seam_1211.cpp |
| `include/panostitchkit/high_precision.hpp` | 113 | `DjiHighPrecisionHost`, `DualStitcher`, `libdInfer` | — |
| `include/panostitchkit/eis_rotation.hpp` | 92 | `EisInit` | — |
| `include/panostitchkit/dji_eis_runtime.hpp` | 73 | `DjiEisRuntimeHost`, `PanoPreview.full.bundle` | — |
| `include/panostitchkit/dji_studio_resources.hpp` | 49 | `DualStitcher` | — |
| `src/ml_fis_runtime_lease.hpp` | 28 | `DualStitcher` | — |

## 按目标模块

### modules/Contracts　`P1`　3 文件 / 532 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `image16.hpp` | 325 | ✓ | cylinder_cpst, gpu_compute, metal_gpu, metal_p010, p010_bt709, rgba16_float_path, unorm16_half |
| `image.hpp` | 130 | ✓ | — |
| `status.hpp` | 77 | ✓ | — |

### modules/Core　`P1`　5 文件 / 716 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `unorm16_half.cpp` | 354 | ✓ | unorm16_half |
| `math.cpp` | 211 | ✓ | — |
| `unorm16_half.hpp` | 69 | ✓ | unorm16_half |
| `math.hpp` | 67 | ✓ | — |
| `int128.hpp` | 15 | ✓ | — |

### modules/Kit + modules/Runtime　`P2`　2 文件 / 2,360 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `oq101_main10_stitcher.cpp` | 2060 | ✓ | oq101_main10_stitcher |
| `oq101_main10_stitcher.hpp` | 300 | ✓ | oq101_main10_stitcher |

### modules/Runtime　`P1`　3 文件 / 454 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `osv_frame_scheduler.cpp` | 309 | ✓ | osv_frame_scheduler |
| `parallel_for_rows.hpp` | 86 | ✓ | — |
| `osv_frame_scheduler.hpp` | 59 | ✓ | osv_frame_scheduler |

### platforms/interop/dmabuf-egl　`P3`　1 文件 / 66 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `dma_buf_image.hpp` | 66 | ✓ | — |

### platforms/providers/apple-video　`P2`　2 文件 / 1,696 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `video_toolbox_codec.mm` | 1401 | ✓ | metal_gpu, metal_p010, video_toolbox_codec |
| `video_toolbox_codec.hpp` | 295 | ✓ | metal_gpu, metal_p010, video_toolbox_codec |

### platforms/providers/host　`P2`　2 文件 / 686 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `p010_bt709.cpp` | 562 | ✓ | metal_p010, p010_bt709 |
| `p010_bt709.hpp` | 124 | ✓ | metal_p010, p010_bt709 |

### platforms/providers/metal　`P2`　9 文件 / 7,027 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `metal_gpu.cpp` | 4499 | ✓ | metal_gpu, metal_p010, pis_flow_ai_estimator |
| `metal_p010.mm` | 1690 | ✓ | metal_gpu, metal_p010 |
| `metal_gpu.hpp` | 263 | ✓ | metal_gpu, metal_p010, pis_flow_ai_estimator |
| `metal_p010_stub.cpp` | 154 | ✓ | — |
| `metal_p010.hpp` | 140 | ✓ | metal_gpu, metal_p010 |
| `metal_rgba16f_frame.hpp` | 108 | ✓ | — |
| `metal_bgra8_frame.hpp` | 103 | ✓ | — |
| `global_rotation_shader.inc` | 48 | — | — |
| `global_rotation_library.mm` | 22 | ✓ | — |

### platforms/providers/opengl　`P3`　7 文件 / 4,573 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `gpu_compute_gles.cpp` | 3343 | ✓ | — |
| `gpu_compute.cpp` | 513 | ✓ | gpu_compute, gpu_p010 |
| `gpu_compute.hpp` | 238 | ✓ | gpu_compute, gpu_p010 |
| `gpu_stage_validation.cpp` | 235 | ✓ | — |
| `gpu_compute_backend.hpp` | 137 | ✓ | — |
| `gpu_stage_validation.hpp` | 87 | ✓ | — |
| `gpu_compute_gles_stub.cpp` | 20 | ✓ | — |

### platforms/providers/rockchip-{mpp,rga}　`P3`　6 文件 / 512 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `mpp_video_decoder.cpp` | 186 | ✓ | — |
| `mpp_video_encoder.cpp` | 168 | ✓ | — |
| `rga_video.cpp` | 65 | ✓ | — |
| `mpp_video_encoder.hpp` | 51 | ✓ | — |
| `mpp_video_decoder.hpp` | 32 | ✓ | — |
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

### plugins/cameras/dji　`P2`　7 文件 / 2,762 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `video_metadata.cpp` | 2249 | ✓ | — |
| `video_metadata.hpp` | 202 | ✓ | — |
| `dji_studio_resources.cpp` | 176 | ✓ | — |
| `dji_studio_resources.hpp` | 49 | ✓ | — |
| `configuration_generation.hpp` | 41 | ✓ | — |
| `dji_model_resource.cpp` | 25 | ✓ | dji_model_resource |
| `dji_model_resource.hpp` | 20 | ✓ | dji_model_resource |

### plugins/containers + plugins/sinks　`P2`　10 文件 / 2,595 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `hevc_mp4_muxer_ffmpeg.cpp` | 742 | ✓ | — |
| `osv_demuxer_ffmpeg.cpp` | 676 | ✓ | — |
| `hevc_configuration.cpp` | 394 | ✓ | hevc_configuration, hevc_mp4_muxer, hw_video_codec |
| `hevc_annexb.cpp` | 277 | ✓ | — |
| `osv_demuxer.hpp` | 159 | ✓ | osv_demuxer |
| `hevc_mp4_muxer.hpp` | 104 | ✓ | hevc_mp4_muxer |
| `hevc_configuration.hpp` | 77 | ✓ | hevc_configuration, hevc_mp4_muxer, hw_video_codec |
| `hevc_annexb.hpp` | 75 | ✓ | — |
| `hevc_mp4_muxer_stub.cpp` | 51 | ✓ | — |
| `osv_demuxer_stub.cpp` | 40 | ✓ | — |

### plugins/containers/dng　`P2`　2 文件 / 987 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `dng_metadata.cpp` | 851 | ✓ | eis_rotation |
| `dng_metadata.hpp` | 136 | ✓ | eis_rotation |

### plugins/recipes/studio1211　`P2`　44 文件 / 112,785 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `pis_flow_ai_model_data.inc` | 89598 | — | — |
| `nn_color_model_data.inc` | 6285 | — | — |
| `pis_flow_ai_sep.cpp` | 3283 | ✓ | cylinder_cpst, gpu_compute |
| `flow.cpp` | 2116 | ✓ | — |
| `pis_flow_ai.cpp` | 1919 | ✓ | — |
| `sun_glare.cpp` | 1759 | ✓ | — |
| `multiband.cpp` | 864 | ✓ | — |
| `seam.cpp` | 832 | ✓ | dynamic_seam_1211 |
| `nn_color.cpp` | 686 | ✓ | — |
| `pis_flow_ab_sun_glare.cpp` | 483 | ✓ | — |
| `pis_flow_ai_estimator.cpp` | 456 | ✓ | — |
| `rgba16_flow.cpp` | 404 | ✓ | — |
| `pis_flow_ai_warp.mm` | 397 | ✓ | pis_flow_ai_warp |
| `flow.hpp` | 384 | ✓ | — |
| `pis_flow_ai_sep.hpp` | 347 | ✓ | cylinder_cpst, gpu_compute |
| `pis_flow_ai_warp.hpp` | 321 | ✓ | pis_flow_ai_warp |
| `pis_flow_ai_temporal.mm` | 239 | ✓ | ai_temporal_portable, pis_flow_ai_temporal |
| `multiband.hpp` | 234 | ✓ | — |
| `pis_flow_ai_pipeline.hpp` | 192 | ✓ | pis_flow_ai_estimator, pis_flow_ai_pipeline |
| `pis_flow_ai_coreml.mm` | 191 | ✓ | ordinary_portable_model, pis_flow_ai_coreml, pis_flow_ai_temporal |
| `pis_flow_ai_fixed16.cpp` | 163 | ✓ | — |
| `pis_flow_ai_coreml_portable.cpp` | 151 | ✓ | — |
| `pis_flow_ai_temporal_portable.cpp` | 135 | ✓ | — |
| `pis_flow_ai_warp_metal.inc` | 129 | — | — |
| `pis_flow_ai_resample.mm` | 126 | ✓ | pis_flow_ai_resample |
| `seam.hpp` | 117 | ✓ | dynamic_seam_1211 |
| `pis_flow_ai_ordinary.cpp` | 89 | ✓ | — |
| `pis_flow_ai_coreml.hpp` | 89 | ✓ | ordinary_portable_model, pis_flow_ai_coreml, pis_flow_ai_temporal |
| `pis_flow_ai_portable.cpp` | 85 | ✓ | — |
| `pis_flow_ai_warp_stub.cpp` | 84 | ✓ | — |
| `pis_flow_ab_sun_glare.hpp` | 82 | ✓ | — |
| `pis_flow_ai_pipeline.cpp` | 79 | ✓ | pis_flow_ai_estimator, pis_flow_ai_pipeline |
| `sun_glare.hpp` | 69 | ✓ | — |
| `pis_flow_ai_prepare.cpp` | 67 | ✓ | — |
| `pis_flow_ai_temporal_metal.inc` | 58 | — | — |
| `pis_flow_ai_resample_gles.cpp` | 41 | ✓ | — |
| `pis_flow_ai_temporal.hpp` | 39 | ✓ | ai_temporal_portable, pis_flow_ai_temporal |
| `pis_flow_ai_coreml_output.cpp` | 35 | ✓ | — |
| `pis_flow_ai_threshold_portable.cpp` | 33 | ✓ | — |
| `pis_flow_ai_resample_metal.inc` | 32 | — | — |
| `seam_blend_portable.cpp` | 30 | ✓ | — |
| `pis_flow_ai_resample.hpp` | 30 | ✓ | pis_flow_ai_resample |
| `pis_flow_ai_temporal_pipeline.cpp` | 17 | ✓ | — |
| `pis_flow_ai_coreml_images.cpp` | 15 | ✓ | — |

### plugins/recipes/studio1211-highprecision　`P4`　14 文件 / 1,108 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `high_precision_flow_coreml.mm` | 175 | ✓ | — |
| `high_precision_pipeline.cpp` | 169 | ✓ | high_precision_pipeline |
| `high_precision_coreml.mm` | 169 | ✓ | high_precision_backbone, high_precision_flow_model |
| `high_precision_prepare.cpp` | 121 | ✓ | — |
| `high_precision_post_coreml.mm` | 100 | ✓ | — |
| `high_precision_coreml.hpp` | 71 | ✓ | high_precision_backbone, high_precision_flow_model |
| `high_precision_tensor.cpp` | 65 | ✓ | — |
| `high_precision_pipeline.hpp` | 54 | ✓ | high_precision_pipeline |
| `high_precision_post_resources.inc` | 52 | — | — |
| `high_precision_coreml_stub.cpp` | 40 | ✓ | — |
| `high_precision_temporal.cpp` | 28 | ✓ | — |
| `high_precision_temporal.hpp` | 23 | ✓ | — |
| `high_precision_prepare.hpp` | 21 | ✓ | — |
| `high_precision_tensor.hpp` | 20 | ✓ | — |

### plugins/recipes/studio1211/geometry　`P2`　15 文件 / 6,814 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `eis_mesh.cpp` | 1945 | ✓ | gpu_compute |
| `pano_rect.cpp` | 1529 | ✓ | cylinder_cpst, eis_cpu_cylinder, gpu_compute, high_precision_pipeline, rgba16_float_path |
| `eis.cpp` | 1068 | ✓ | — |
| `eis_global_render.cpp` | 466 | ✓ | eis_global_render, gpu_compute, metal_gpu, rgba16_float_path |
| `eis_mesh.hpp` | 438 | ✓ | gpu_compute |
| `eis_rotation.cpp` | 261 | ✓ | — |
| `pano_rect.hpp` | 250 | ✓ | cylinder_cpst, eis_cpu_cylinder, gpu_compute, high_precision_pipeline, rgba16_float_path |
| `eis.hpp` | 241 | ✓ | — |
| `eis_stabilizer.cpp` | 200 | ✓ | eis_stabilizer |
| `projection.cpp` | 120 | ✓ | — |
| `eis_rotation.hpp` | 92 | ✓ | — |
| `eis_global_render.hpp` | 79 | ✓ | eis_global_render, gpu_compute, metal_gpu, rgba16_float_path |
| `projection.hpp` | 47 | ✓ | — |
| `eis_stabilizer.hpp` | 40 | ✓ | eis_stabilizer |
| `eis_frame_matrices.hpp` | 38 | ✓ | — |

### plugins/recipes/studio1211/photometric　`P2`　22 文件 / 6,125 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `exposure.cpp` | 3092 | ✓ | — |
| `edge_compensation.cpp` | 469 | ✓ | high_precision_compensation_parameters |
| `exposure.hpp` | 371 | ✓ | — |
| `compensation_postprocess.cpp` | 328 | ✓ | — |
| `edge_compensation.hpp` | 297 | ✓ | high_precision_compensation_parameters |
| `compensation_images.cpp` | 260 | ✓ | — |
| `edge_light_portable.cpp` | 242 | ✓ | — |
| `compensation_histogram.cpp` | 231 | ✓ | — |
| `compensation_gains.cpp` | 176 | ✓ | — |
| `compensation_histogram_portable.cpp` | 98 | ✓ | — |
| `compensation_color_portable.cpp` | 94 | ✓ | — |
| `compensation_alpha.cpp` | 68 | ✓ | — |
| `mps_gaussian_portable.cpp` | 65 | ✓ | — |
| `edge_compensation_metal.inc` | 52 | — | — |
| `compensation_correct_portable.cpp` | 50 | ✓ | — |
| `edge_mask_portable.cpp` | 49 | ✓ | — |
| `compensation_prepare_portable.cpp` | 47 | ✓ | — |
| `compensation_histogram_metal.inc` | 45 | — | — |
| `compensation_color_metal.inc` | 33 | — | — |
| `compensation_alpha.hpp` | 26 | ✓ | — |
| `compensation_frame.cpp` | 20 | ✓ | — |
| `compensation_prepare_metal.inc` | 12 | — | — |

### plugins/recipes/traditional　`P4`　2 文件 / 1,702 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `traditional_compensation.cpp` | 1528 | ✓ | — |
| `traditional_compensation.hpp` | 174 | ✓ | — |

### recipes + research/harness (split)　`P0+P2`　2 文件 / 5,223 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `stitcher.cpp` | 4415 | ✓ | high_precision_pipeline |
| `stitcher.hpp` | 808 | ✓ | high_precision_pipeline |

### research/harness/dji-hosts　`P0`　14 文件 / 8,004 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `pis_flow_ai_ab.cpp` | 1471 | ✓ | — |
| `pis_flow_ab_sep.cpp` | 1356 | ✓ | — |
| `raw_stitcher.cpp` | 1237 | ✓ | — |
| `high_precision_compensation.cpp` | 1161 | ✓ | — |
| `high_precision.cpp` | 991 | ✓ | — |
| `dji_eis_runtime.cpp` | 916 | ✓ | — |
| `pis_flow_ai_ab.hpp` | 159 | ✓ | — |
| `pis_flow_ab_sep.hpp` | 155 | ✓ | — |
| `raw_stitcher.hpp` | 154 | ✓ | — |
| `high_precision_compensation.hpp` | 123 | ✓ | — |
| `high_precision.hpp` | 113 | ✓ | — |
| `dji_eis_runtime.hpp` | 73 | ✓ | — |
| `ml_fis_runtime_lease.cpp` | 67 | ✓ | — |
| `ml_fis_runtime_lease.hpp` | 28 | ✓ | — |

### unclassified　`-`　6 文件 / 335 行

| 文件 | 行数 | 产品 | 测试引用 |
| --- | ---: | :---: | --- |
| `video_toolbox_codec_stub.cpp` | 137 | ✓ | — |
| `panostitchkit.hpp` | 67 | ✓ | main |
| `compensated_blend_portable.cpp` | 58 | ✓ | — |
| `gpu_bgra8_frame.hpp` | 29 | ✓ | — |
| `ai_model_dma_input.hpp` | 24 | ✓ | — |
| `dji_eis_runtime_internal.hpp` | 20 | ✓ | — |

## 进入产品库但无测试引用

迁移这些文件时没有回归网可依赖；P0 之后按需补齐契约测试。

- `src/gpu_compute_gles.cpp` — 3343 行 → platforms/providers/opengl
- `src/exposure.cpp` — 3092 行 → plugins/recipes/studio1211/photometric
- `src/video_metadata.cpp` — 2249 行 → plugins/cameras/dji
- `src/flow.cpp` — 2116 行 → plugins/recipes/studio1211
- `src/pis_flow_ai.cpp` — 1919 行 → plugins/recipes/studio1211
- `src/sun_glare.cpp` — 1759 行 → plugins/recipes/studio1211
- `src/traditional_compensation.cpp` — 1528 行 → plugins/recipes/traditional
- `src/pis_flow_ai_ab.cpp` — 1471 行 → research/harness/dji-hosts
- `src/pis_flow_ab_sep.cpp` — 1356 行 → research/harness/dji-hosts
- `src/raw_stitcher.cpp` — 1237 行 → research/harness/dji-hosts
- `src/high_precision_compensation.cpp` — 1161 行 → research/harness/dji-hosts
- `src/eis.cpp` — 1068 行 → plugins/recipes/studio1211/geometry
- `src/high_precision.cpp` — 991 行 → research/harness/dji-hosts
- `src/dji_eis_runtime.cpp` — 916 行 → research/harness/dji-hosts
- `src/multiband.cpp` — 864 行 → plugins/recipes/studio1211
- `src/hw_video_codec_ffmpeg.cpp` — 823 行 → platforms/providers/{cuda,vaapi}
- `src/gpu_compute_cuda.cpp` — 814 行 → platforms/providers/{cuda,vaapi}
- `src/hevc_mp4_muxer_ffmpeg.cpp` — 742 行 → plugins/containers + plugins/sinks
- `src/nn_color.cpp` — 686 行 → plugins/recipes/studio1211
- `src/osv_demuxer_ffmpeg.cpp` — 676 行 → plugins/containers + plugins/sinks
- `src/gpu_compute_cuda_kernels.hpp` — 546 行 → platforms/providers/{cuda,vaapi}
- `src/pis_flow_ab_sun_glare.cpp` — 483 行 → plugins/recipes/studio1211
- `src/pis_flow_ai_estimator.cpp` — 456 行 → plugins/recipes/studio1211
- `src/rgba16_flow.cpp` — 404 行 → plugins/recipes/studio1211
- `include/panostitchkit/flow.hpp` — 384 行 → plugins/recipes/studio1211
- `include/panostitchkit/exposure.hpp` — 371 行 → plugins/recipes/studio1211/photometric
- `src/compensation_postprocess.cpp` — 328 行 → plugins/recipes/studio1211/photometric
- `src/hevc_annexb.cpp` — 277 行 → plugins/containers + plugins/sinks
- `src/eis_rotation.cpp` — 261 行 → plugins/recipes/studio1211/geometry
- `src/compensation_images.cpp` — 260 行 → plugins/recipes/studio1211/photometric
- …… 另有 87 个文件
