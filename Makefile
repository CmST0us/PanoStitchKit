.DEFAULT_GOAL := all
CXX ?= clang++
AR ?= ar
PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT ?= $(abspath resources/dji-studio/1.2.11-build28782)

# Optional external research snapshot; the repository only ships 1.2.11 data.
PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT ?=
CPPFLAGS := -Iinclude '-DPANOSTITCHKIT_DJI_1145_RESOURCE_ROOT="$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)"'
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra -Wpedantic
DEPFLAGS := -MMD -MP

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
CPPFLAGS += -Ibuild/generated
build/generated/psk_global_rotation_metallib.hpp: tools/build_global_rotation_air.py src/metal/global_rotation_vertex.air.ll src/metal/global_rotation_fragment.air.ll
	python3 tools/build_global_rotation_air.py build/generated/psk_global_rotation.metallib --header $@
build/global_rotation_library.o: build/generated/psk_global_rotation_metallib.hpp
COMPENSATION_IMAGES_TEST_COMMAND := ./build/panostitchkit_compensation_images_tests
AI_RESAMPLE_TEST_TARGET := build/panostitchkit_ai_warp_tests build/panostitchkit_ai_resample_tests build/panostitchkit_ai_pipeline_tests
AI_RESAMPLE_TEST_COMMAND := ./build/panostitchkit_ai_warp_tests && ./build/panostitchkit_ai_resample_tests && ./build/panostitchkit_ai_pipeline_tests
AI_TEMPORAL_TEST_TARGET := build/panostitchkit_ai_temporal_tests
AI_TEMPORAL_TEST_COMMAND := ./build/panostitchkit_ai_temporal_tests
COREML_MODEL_TEST_TARGET := build/panostitchkit_coreml_model_tests build/panostitchkit_high_precision_backbone_tests build/panostitchkit_high_precision_flow_model_tests build/panostitchkit_high_precision_post_models_tests build/panostitchkit_high_precision_pipeline_tests build/panostitchkit_high_precision_compensation_parameters_tests build/panostitchkit_ai_estimator_tests
COREML_MODEL_TEST_COMMAND := ./build/panostitchkit_coreml_model_tests && ./build/panostitchkit_high_precision_backbone_tests && ./build/panostitchkit_high_precision_flow_model_tests && ./build/panostitchkit_high_precision_post_models_tests && ./build/panostitchkit_high_precision_pipeline_tests && ./build/panostitchkit_high_precision_compensation_parameters_tests && ./build/panostitchkit_ai_estimator_tests
VIDEO_CODEC_MM_SOURCES := src/global_rotation_library.mm src/video_toolbox_codec.mm src/metal_p010.mm src/pis_flow_ai_coreml.mm src/high_precision_coreml.mm src/high_precision_flow_coreml.mm src/high_precision_post_coreml.mm src/pis_flow_ai_temporal.mm src/pis_flow_ai_resample.mm src/pis_flow_ai_warp.mm
VIDEO_CODEC_CPP_SOURCES :=
VIDEO_CODEC_TOOLS := build/pano_videotoolbox_probe
VIDEO_CODEC_LDLIBS := -framework MetalPerformanceShaders -framework CoreML -framework Foundation -framework Metal -framework CoreFoundation -framework CoreMedia -framework CoreVideo -framework VideoToolbox
METAL_P010_TEST_TARGET := build/panostitchkit_metal_p010_tests
METAL_P010_TEST_COMMAND := ./build/panostitchkit_metal_p010_tests
PIS_FLOW_AI_SEP_METAL_TEST_TARGET := build/panostitchkit_pis_flow_ai_sep_metal_tests
PIS_FLOW_AI_SEP_METAL_TEST_COMMAND := ./build/panostitchkit_pis_flow_ai_sep_metal_tests
# 这两个工具会 dlopen DJI Studio 的私有 arm64 Host 并用 dup/dup2 隔离 MNN
# stdout，只有 macOS arm64 能真正运行；与 CMakeLists.txt 保持同一门控。
DJI_HOST_TOOLS := build/pano_stitch_dji_mnn_stream build/pano_stitch_dji_eis_mnn_10bit_stream
SHA256_CHECK := shasum -a 256 -c
else
VIDEO_CODEC_MM_SOURCES :=
VIDEO_CODEC_CPP_SOURCES := src/video_toolbox_codec_stub.cpp src/metal_p010_stub.cpp src/pis_flow_ai_coreml_stub.cpp src/high_precision_coreml_stub.cpp src/pis_flow_ai_temporal_stub.cpp src/pis_flow_ai_resample_stub.cpp src/pis_flow_ai_warp_stub.cpp
VIDEO_CODEC_TOOLS :=
VIDEO_CODEC_LDLIBS :=
METAL_P010_TEST_TARGET :=
METAL_P010_TEST_COMMAND :=
PIS_FLOW_AI_SEP_METAL_TEST_TARGET :=
PIS_FLOW_AI_SEP_METAL_TEST_COMMAND :=
DJI_HOST_TOOLS :=
# Linux/coreutils 没有 shasum，sha256sum 才是常驻工具。
SHA256_CHECK := sha256sum -c
endif

PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX ?= 1
PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX ?= 1
PANOSTITCHKIT_NEEDS_FFMPEG := 0
ifeq ($(PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX),1)
PANOSTITCHKIT_NEEDS_FFMPEG := 1
endif
ifeq ($(PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX),1)
PANOSTITCHKIT_NEEDS_FFMPEG := 1
endif
ifeq ($(PANOSTITCHKIT_NEEDS_FFMPEG),1)
FFMPEG_CFLAGS := $(shell pkg-config --cflags libavformat libavcodec libavutil 2>/dev/null)
FFMPEG_LDLIBS := $(shell pkg-config --libs libavformat libavcodec libavutil 2>/dev/null)
endif
OSV_DEMUX_SOURCE := src/osv_demuxer_stub.cpp
HEVC_MP4_MUX_SOURCE := src/hevc_mp4_muxer_stub.cpp
HW_VIDEO_CODEC_SOURCE := src/hw_video_codec_stub.cpp
ifneq ($(strip $(FFMPEG_LDLIBS)),)
CPPFLAGS += $(FFMPEG_CFLAGS)
# VAAPI/CUDA 硬件编解码与容器能力共用同一组 FFmpeg 库。
HW_VIDEO_CODEC_SOURCE := src/hw_video_codec_ffmpeg.cpp
ifeq ($(PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX),1)
OSV_DEMUX_SOURCE := src/osv_demuxer_ffmpeg.cpp
CPPFLAGS += -DPANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX=1
ifeq ($(UNAME_S),Darwin)
VIDEO_CODEC_TOOLS += build/pano_osv_videotoolbox_decode_probe
endif
endif
ifeq ($(PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX),1)
HEVC_MP4_MUX_SOURCE := src/hevc_mp4_muxer_ffmpeg.cpp
ifeq ($(UNAME_S),Darwin)
VIDEO_CODEC_TOOLS += build/pano_videotoolbox_mp4_mux_probe
ifeq ($(PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX),1)
VIDEO_CODEC_TOOLS += build/pano_stitch_dji_osv_main10
endif
endif
endif
endif

# GPU 计算后端只需要头文件：EGL/GLES 与 CUDA 驱动都在运行期 dlopen。
PANOSTITCHKIT_ENABLE_GLES_GPU ?= 1
PANOSTITCHKIT_ENABLE_CUDA_GPU ?= 1
GLES_GPU_SOURCE := src/gpu_compute_gles_stub.cpp
CUDA_GPU_SOURCE := src/gpu_compute_cuda_stub.cpp
GPU_LDLIBS :=
ifneq ($(UNAME_S),Darwin)
ifeq ($(PANOSTITCHKIT_ENABLE_GLES_GPU),1)
ifneq ($(wildcard /usr/include/EGL/egl.h),)
ifneq ($(wildcard /usr/include/GLES3/gl31.h),)
GLES_GPU_SOURCE := src/gpu_compute_gles.cpp
GPU_LDLIBS := -ldl
endif
endif
endif
ifeq ($(PANOSTITCHKIT_ENABLE_CUDA_GPU),1)
CUDA_INCLUDE_DIR := $(firstword $(wildcard /usr/local/cuda/include/cuda.h /usr/include/cuda.h))
ifneq ($(CUDA_INCLUDE_DIR),)
CUDA_GPU_SOURCE := src/gpu_compute_cuda.cpp
CPPFLAGS += -I$(dir $(CUDA_INCLUDE_DIR))
GPU_LDLIBS := -ldl
endif
endif
endif

PANOSTITCHKIT_LDLIBS := -lz $(VIDEO_CODEC_LDLIBS) $(FFMPEG_LDLIBS) $(GPU_LDLIBS)
LIB_SOURCES := src/gpu_compute.cpp $(GLES_GPU_SOURCE) $(CUDA_GPU_SOURCE) src/gpu_stage_validation.cpp src/hevc_annexb.cpp $(HW_VIDEO_CODEC_SOURCE) src/dng_metadata.cpp src/dji_eis_runtime.cpp src/dji_model_resource.cpp src/high_precision_tensor.cpp src/high_precision_prepare.cpp src/high_precision_temporal.cpp src/high_precision_pipeline.cpp src/pis_flow_ai_coreml_output.cpp src/pis_flow_ai_coreml_images.cpp src/dji_studio_resources.cpp src/eis.cpp src/eis_rotation.cpp src/eis_stabilizer.cpp src/eis_global_render.cpp src/eis_mesh.cpp src/compensation_histogram.cpp src/compensation_gains.cpp src/edge_compensation.cpp src/compensation_frame.cpp src/compensation_images.cpp src/compensation_postprocess.cpp src/compensation_alpha.cpp src/exposure.cpp src/flow.cpp src/hevc_configuration.cpp $(HEVC_MP4_MUX_SOURCE) src/high_precision.cpp src/high_precision_compensation.cpp src/math.cpp src/metal_gpu.cpp src/ml_fis_runtime_lease.cpp src/multiband.cpp src/nn_color.cpp src/oq101_main10_stitcher.cpp $(OSV_DEMUX_SOURCE) src/osv_frame_scheduler.cpp src/pano_rect.cpp src/p010_bt709.cpp src/pis_flow_ab_sep.cpp src/pis_flow_ab_sun_glare.cpp src/pis_flow_ai.cpp src/pis_flow_ai_estimator.cpp src/pis_flow_ai_pipeline.cpp src/pis_flow_ai_prepare.cpp src/pis_flow_ai_temporal_pipeline.cpp src/pis_flow_ai_ab.cpp src/pis_flow_ai_sep.cpp src/projection.cpp src/raw_stitcher.cpp src/rgba16_flow.cpp src/seam.cpp src/stitcher.cpp src/sun_glare.cpp src/traditional_compensation.cpp src/unorm16_half.cpp src/video_metadata.cpp $(VIDEO_CODEC_CPP_SOURCES)
LIB_OBJECTS := $(patsubst src/%.cpp,build/%.o,$(LIB_SOURCES)) $(patsubst src/%.mm,build/%.o,$(VIDEO_CODEC_MM_SOURCES))
LIB_DEPFILES := $(LIB_OBJECTS:.o=.d)

.PHONY: all benchmark benchmark-metal benchmark-metal-p010 clean inspect test verify-dji-resources verify-dji-resources-1145 verify-dji-models

all: build/libpanostitchkit.a build/pano_inspect build/pano_benchmark_gpu_compute build/pano_stitch_dji_remap_stream $(DJI_HOST_TOOLS) build/pano_benchmark_cpu_pipeline build/pano_benchmark_metal_global build/pano_benchmark_metal_stages build/pano_benchmark_metal_p010 build/pano_osv_demux_probe $(VIDEO_CODEC_TOOLS)

build/libpanostitchkit.a: $(LIB_OBJECTS)
	$(AR) rcs $@ $^

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/%.o: src/%.mm
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/pano_inspect: tools/pano_inspect.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_stitch_dji_remap_stream: tools/pano_stitch_dji_remap_stream.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_stitch_dji_mnn_stream: tools/pano_stitch_dji_mnn_stream.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_stitch_dji_eis_mnn_10bit_stream: tools/pano_stitch_dji_eis_mnn_10bit_stream.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_benchmark_gpu_compute: tools/pano_benchmark_gpu_compute.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_benchmark_cpu_pipeline: tools/pano_benchmark_cpu_pipeline.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_benchmark_metal_global: tools/pano_benchmark_metal_global.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_benchmark_metal_stages: tools/pano_benchmark_metal_stages.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_benchmark_metal_p010: tools/pano_benchmark_metal_p010.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_osv_demux_probe: tools/pano_osv_demux_probe.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_videotoolbox_probe: tools/pano_videotoolbox_probe.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_osv_videotoolbox_decode_probe: tools/pano_osv_videotoolbox_decode_probe.mm build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -framework Metal -o $@

build/pano_videotoolbox_mp4_mux_probe: tools/pano_videotoolbox_mp4_mux_probe.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/pano_stitch_dji_osv_main10: tools/pano_stitch_dji_osv_main10.mm build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_tests: tests/test_main.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_eis_rotation_tests: tests/test_eis_rotation.cpp tests/eis_rotation_fixture.hpp tests/eis_rotation_golden.inc build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_eis_stabilizer_tests: tests/test_eis_stabilizer.cpp tests/oq101_eis_golden.hpp tests/oq101_eis_variations.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_eis_global_render_tests: tests/test_eis_global_render.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_eis_cpu_cylinder_tests: tests/test_eis_cpu_cylinder.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_rgba16_float_path_tests: tests/test_rgba16_float_path.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_metal_gpu_tests: tests/test_metal_gpu.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_cylinder_cpst_tests: tests/test_cylinder_cpst.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_video_toolbox_codec_tests: tests/test_video_toolbox_codec.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_unorm16_half_tests: tests/test_unorm16_half.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_p010_bt709_tests: tests/test_p010_bt709.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_metal_p010_tests: tests/test_metal_p010.mm build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_pis_flow_ai_sep_metal_tests: tests/test_pis_flow_ai_sep_metal.mm build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_hevc_configuration_tests: tests/test_hevc_configuration.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_hevc_mp4_muxer_tests: tests/test_hevc_mp4_muxer.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_osv_demuxer_tests: tests/test_osv_demuxer.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_osv_frame_scheduler_tests: tests/test_osv_frame_scheduler.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_hw_video_codec_tests: tests/test_hw_video_codec.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_gpu_compute_tests: tests/test_gpu_compute.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_oq101_main10_stitcher_tests: tests/test_oq101_main10_stitcher.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

inspect: build/pano_inspect

benchmark: build/pano_benchmark_cpu_pipeline
	./build/pano_benchmark_cpu_pipeline --quick

benchmark-metal: build/pano_benchmark_metal_global
	./build/pano_benchmark_metal_global

benchmark-metal-p010: build/pano_benchmark_metal_p010
	./build/pano_benchmark_metal_p010 --4k

test: build/panostitchkit_high_precision_temporal_tests build/panostitchkit_high_precision_tensor_tests build/panostitchkit_compensation_frame_tests build/panostitchkit_compensation_postprocess_tests build/panostitchkit_compensation_gains_tests build/panostitchkit_compensation_curve_tests build/panostitchkit_compensation_alpha_tests build/panostitchkit_dynamic_seam_1211_tests $(AI_RESAMPLE_TEST_TARGET) build/panostitchkit_ai_layout_tests $(AI_TEMPORAL_TEST_TARGET) build/panostitchkit_model_resource_tests $(COREML_MODEL_TEST_TARGET) build/panostitchkit_eis_stabilizer_tests build/panostitchkit_eis_rotation_tests build/panostitchkit_tests build/panostitchkit_eis_global_render_tests build/panostitchkit_eis_cpu_cylinder_tests build/panostitchkit_rgba16_float_path_tests build/panostitchkit_metal_gpu_tests build/panostitchkit_cylinder_cpst_tests build/panostitchkit_video_toolbox_codec_tests build/panostitchkit_unorm16_half_tests build/panostitchkit_p010_bt709_tests $(METAL_P010_TEST_TARGET) $(PIS_FLOW_AI_SEP_METAL_TEST_TARGET) build/panostitchkit_hevc_configuration_tests build/panostitchkit_hevc_mp4_muxer_tests build/panostitchkit_osv_demuxer_tests build/panostitchkit_osv_frame_scheduler_tests build/panostitchkit_oq101_main10_stitcher_tests build/panostitchkit_gpu_compute_tests build/panostitchkit_hw_video_codec_tests
	./build/panostitchkit_tests
	$(COMPENSATION_IMAGES_TEST_COMMAND)
	./build/panostitchkit_edge_compensation_tests
	./build/panostitchkit_compensation_frame_tests
	./build/panostitchkit_compensation_postprocess_tests
	./build/panostitchkit_compensation_gains_tests
	./build/panostitchkit_compensation_curve_tests
	./build/panostitchkit_compensation_alpha_tests
	./build/panostitchkit_dynamic_seam_1211_tests
	./build/panostitchkit_ai_layout_tests
	./build/panostitchkit_model_resource_tests
	./build/panostitchkit_high_precision_tensor_tests
	./build/panostitchkit_high_precision_temporal_tests
	$(COREML_MODEL_TEST_COMMAND)
	$(AI_TEMPORAL_TEST_COMMAND)
	$(AI_RESAMPLE_TEST_COMMAND)
	./build/panostitchkit_eis_stabilizer_tests
	./build/panostitchkit_eis_rotation_tests
	./build/panostitchkit_eis_global_render_tests
	./build/panostitchkit_eis_cpu_cylinder_tests
	./build/panostitchkit_rgba16_float_path_tests
	./build/panostitchkit_metal_gpu_tests
	./build/panostitchkit_cylinder_cpst_tests
	./build/panostitchkit_video_toolbox_codec_tests
	./build/panostitchkit_unorm16_half_tests
	./build/panostitchkit_p010_bt709_tests
	$(METAL_P010_TEST_COMMAND)
	$(PIS_FLOW_AI_SEP_METAL_TEST_COMMAND)
	./build/panostitchkit_hevc_configuration_tests
	./build/panostitchkit_hevc_mp4_muxer_tests
	./build/panostitchkit_osv_demuxer_tests
	./build/panostitchkit_osv_frame_scheduler_tests
	./build/panostitchkit_oq101_main10_stitcher_tests
	@./build/panostitchkit_gpu_compute_tests; status=$$?; \
	if [ $$status -ne 0 ] && [ $$status -ne 77 ]; then exit $$status; fi
	@./build/panostitchkit_hw_video_codec_tests; status=$$?; \
	if [ $$status -ne 0 ] && [ $$status -ne 77 ]; then exit $$status; fi

verify-dji-resources:
	cd "$(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)" && $(SHA256_CHECK) SHA256SUMS

verify-dji-resources-1145:
	@test -n "$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)" || { echo "Set an external PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT for legacy research"; exit 1; }
	cd "$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)" && $(SHA256_CHECK) SHA256SUMS

verify-dji-models: verify-dji-resources

clean:
	rm -rf build

-include $(LIB_DEPFILES)

build/panostitchkit_model_resource_tests: tests/test_dji_model_resource.cpp tests/pis_flow_ai_coreml_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_ai_estimator_tests: tests/test_pis_flow_ai_estimator.cpp tests/ai_panorama_fixture.hpp tests/ai_panorama_golden.hpp tests/ai_compensation_analyzer_fixture.hpp tests/ai_compensation_analysis_fixture.hpp tests/pis_flow_ai_temporal_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) '-DPANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="$(abspath resources/dji-studio/1.2.11-build28782)"' $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_coreml_model_tests: tests/test_pis_flow_ai_coreml.cpp tests/pis_flow_ai_coreml_fixture.hpp tests/pis_flow_ai_pack_fixture.hpp tests/pis_flow_ai_coreml_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) '-DPANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="$(abspath resources/dji-studio/1.2.11-build28782)"' $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_ai_temporal_tests: tests/test_pis_flow_ai_temporal.cpp tests/pis_flow_ai_temporal_fixture.hpp tests/ai_temporal_golden.hpp tests/ai_edge_golden.hpp tests/ai_resize_golden.hpp tests/ai_pack_golden.hpp tests/pis_flow_ai_pack_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_dynamic_seam_1211_tests: tests/test_dynamic_seam_1211.cpp tests/dynamic_seam_fixture.hpp tests/dynamic_seam_1211_golden.hpp tests/ai_seam_upscale_fixture.hpp tests/ai_seam_upscale_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_ai_layout_tests: tests/test_pis_flow_ai_layout.cpp tests/pis_flow_ai_layout_fixture.hpp tests/ai_layout_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_ai_warp_tests: tests/test_pis_flow_ai_warp.cpp tests/ai_warp_fixture.hpp tests/ai_warp_golden.hpp tests/compensation_histogram_fixture.hpp tests/compensation_histogram_golden.hpp tests/compensation_statistics_golden.hpp tests/compensation_color_fixture.hpp tests/compensation_color_golden.hpp tests/pis_flow_ai_temporal_fixture.hpp tests/edge_compensation_render_fixture.hpp tests/edge_compensation_render_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_ai_pipeline_tests: tests/test_pis_flow_ai_pipeline.cpp tests/ai_pipeline_golden.hpp tests/dynamic_seam_fixture.hpp tests/dynamic_seam_1211_golden.hpp tests/pis_flow_ai_temporal_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_ai_resample_tests: tests/test_pis_flow_ai_resample.cpp tests/pis_flow_ai_temporal_fixture.hpp tests/ai_resample_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_compensation_alpha_tests: tests/test_compensation_alpha.cpp tests/compensation_alpha_fixture.hpp tests/compensation_alpha_golden.hpp tests/compensation_layout_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_compensation_curve_tests: tests/test_compensation_curve.cpp tests/compensation_curve_fixture.hpp tests/compensation_curve_golden.hpp tests/compensation_blocks_fixture.hpp tests/compensation_blocks_golden.hpp tests/compensation_areas_fixture.hpp tests/compensation_areas_golden.hpp tests/compensation_boundary_fixture.hpp tests/compensation_boundary_golden.hpp tests/compensation_gray_fixture.hpp tests/compensation_gray_golden.hpp tests/compensation_histogram_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_compensation_gains_tests: tests/test_compensation_gains.cpp tests/compensation_gain_factors_fixture.hpp tests/compensation_gain_factors_golden.hpp tests/compensation_gain_solver_fixture.hpp tests/compensation_gain_solver_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_compensation_postprocess_tests: tests/test_compensation_postprocess.cpp tests/compensation_gain_interpolation_fixture.hpp tests/compensation_gain_interpolation_golden.hpp tests/compensation_gain_outliers_fixture.hpp tests/compensation_gain_outliers_golden.hpp tests/compensation_gain_temporal_fixture.hpp tests/compensation_gain_temporal_golden.hpp tests/compensation_history_fixture.hpp tests/compensation_history_golden.hpp tests/compensation_gain_spatial_fixture.hpp tests/compensation_gain_spatial_golden.hpp tests/compensation_gain_columns_fixture.hpp tests/compensation_gain_columns_golden.hpp tests/compensation_gain_column_smoothing_fixture.hpp tests/compensation_gain_column_smoothing_golden.hpp tests/compensation_postprocess_fixture.hpp tests/compensation_postprocess_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_compensation_frame_tests: tests/test_compensation_frame.cpp $(wildcard tests/compensation*fixture.hpp) tests/compensation_frame_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

ifeq ($(UNAME_S),Darwin)
test: build/panostitchkit_compensation_images_tests

build/panostitchkit_compensation_images_tests: tests/test_compensation_images.cpp tests/ai_cylinder_cpst_fixture.hpp tests/ai_cylinder_cpst_golden.hpp tests/ai_compensation_blended_golden.hpp tests/ai_warp_fixture.hpp tests/ai_compensation_corrected_fixture.hpp tests/ai_compensation_corrected_golden.hpp tests/ai_compensation_analyzer_fixture.hpp tests/ai_compensation_analyzer_golden.hpp tests/compensation_initialization_fixture.hpp tests/compensation_initialization_golden.hpp tests/ai_compensation_analysis_fixture.hpp tests/ai_compensation_analysis_golden.hpp $(wildcard tests/compensation*fixture.hpp) tests/compensation_images_golden.hpp tests/compensation_prepare_golden.hpp tests/edge_compensation_mask_fixture.hpp tests/edge_compensation_mask_golden.hpp tests/edge_compensation_light_fixture.hpp tests/edge_compensation_light_golden.hpp tests/edge_compensation_images_fixture.hpp tests/edge_compensation_images_golden.hpp tests/edge_compensation_frame_fixture.hpp tests/edge_compensation_solver_fixture.hpp tests/edge_compensation_regions_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@
endif

test: build/panostitchkit_edge_compensation_tests

build/panostitchkit_edge_compensation_tests: tests/test_edge_compensation.cpp tests/edge_compensation_initialization_fixture.hpp tests/edge_compensation_initialization_golden.hpp tests/edge_compensation_random_fixture.hpp tests/edge_compensation_random_golden.hpp tests/edge_compensation_fixture.hpp tests/edge_compensation_golden.hpp tests/edge_compensation_blocks_fixture.hpp tests/edge_compensation_blocks_golden.hpp tests/edge_compensation_history_fixture.hpp tests/edge_compensation_history_golden.hpp tests/edge_compensation_temporal_fixture.hpp tests/edge_compensation_temporal_golden.hpp tests/edge_compensation_interpolation_fixture.hpp tests/edge_compensation_interpolation_golden.hpp tests/edge_compensation_postprocess_fixture.hpp tests/edge_compensation_postprocess_golden.hpp tests/edge_compensation_areas_fixture.hpp tests/edge_compensation_areas_golden.hpp tests/edge_compensation_gray_fixture.hpp tests/edge_compensation_gray_golden.hpp tests/edge_compensation_boundary_fixture.hpp tests/edge_compensation_boundary_golden.hpp tests/edge_compensation_search_fixture.hpp tests/edge_compensation_search_golden.hpp tests/edge_compensation_regions_fixture.hpp tests/edge_compensation_regions_golden.hpp tests/edge_compensation_solver_fixture.hpp tests/edge_compensation_solver_golden.hpp tests/edge_compensation_frame_fixture.hpp tests/edge_compensation_frame_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

# Source-only HighPrecision tensor regression; no DJI runtime required.
build/panostitchkit_high_precision_tensor_tests: tests/test_high_precision_tensor.cpp tests/high_precision_tensor_fixture.hpp tests/high_precision_tensor_golden.hpp tests/high_precision_output_fixture.hpp tests/high_precision_output_golden.hpp tests/high_precision_pyramid_fixture.hpp tests/high_precision_pyramid_golden.hpp tests/high_precision_area_fixture.hpp tests/high_precision_area_golden.hpp tests/high_precision_prepare_fixture.hpp tests/high_precision_prepare_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_high_precision_temporal_tests: tests/test_high_precision_temporal.cpp tests/high_precision_temporal_fixture.hpp tests/high_precision_temporal_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_high_precision_backbone_tests: tests/test_high_precision_backbone.cpp tests/high_precision_backbone_fixture.hpp tests/high_precision_backbone_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) '-DPANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="$(abspath resources/dji-studio/1.2.11-build28782)"' $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_high_precision_flow_model_tests: tests/test_high_precision_flow_model.cpp tests/high_precision_backbone_fixture.hpp tests/high_precision_flow_golden.hpp tests/high_precision_temporal_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) '-DPANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="$(abspath resources/dji-studio/1.2.11-build28782)"' $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_high_precision_post_models_tests: tests/test_high_precision_post_models.cpp tests/high_precision_post_fixture.hpp tests/high_precision_post_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) '-DPANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="$(abspath resources/dji-studio/1.2.11-build28782)"' $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_high_precision_pipeline_tests: tests/test_high_precision_pipeline.cpp tests/high_precision_area_fixture.hpp tests/high_precision_pipeline_golden.hpp tests/high_precision_product_golden.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) '-DPANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="$(abspath resources/dji-studio/1.2.11-build28782)"' $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@

build/panostitchkit_high_precision_compensation_parameters_tests: tests/test_high_precision_compensation_parameters.cpp tests/high_precision_compensation_golden.hpp tests/high_precision_area_fixture.hpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a $(PANOSTITCHKIT_LDLIBS) -o $@
