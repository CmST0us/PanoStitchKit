CXX ?= clang++
AR ?= ar
PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT ?= $(abspath resources/dji-studio/1.1.45-build26798)
CPPFLAGS := -Iinclude '-DPANOSTITCHKIT_DJI_1145_RESOURCE_ROOT="$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)"'
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra -Wpedantic
DEPFLAGS := -MMD -MP

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
VIDEO_CODEC_MM_SOURCES := src/video_toolbox_codec.mm src/metal_p010.mm
VIDEO_CODEC_CPP_SOURCES :=
VIDEO_CODEC_TOOLS := build/pano_videotoolbox_probe
VIDEO_CODEC_LDLIBS := -framework Foundation -framework Metal -framework CoreFoundation -framework CoreMedia -framework CoreVideo -framework VideoToolbox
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
VIDEO_CODEC_CPP_SOURCES := src/video_toolbox_codec_stub.cpp src/metal_p010_stub.cpp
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
LIB_SOURCES := src/gpu_compute.cpp $(GLES_GPU_SOURCE) $(CUDA_GPU_SOURCE) src/gpu_stage_validation.cpp src/hevc_annexb.cpp $(HW_VIDEO_CODEC_SOURCE) src/dng_metadata.cpp src/dji_eis_runtime.cpp src/dji_studio_resources.cpp src/eis.cpp src/eis_global_render.cpp src/eis_mesh.cpp src/exposure.cpp src/flow.cpp src/hevc_configuration.cpp $(HEVC_MP4_MUX_SOURCE) src/high_precision.cpp src/high_precision_compensation.cpp src/math.cpp src/metal_gpu.cpp src/ml_fis_runtime_lease.cpp src/multiband.cpp src/nn_color.cpp src/oq101_main10_stitcher.cpp $(OSV_DEMUX_SOURCE) src/osv_frame_scheduler.cpp src/pano_rect.cpp src/p010_bt709.cpp src/pis_flow_ab_sep.cpp src/pis_flow_ab_sun_glare.cpp src/pis_flow_ai.cpp src/pis_flow_ai_ab.cpp src/pis_flow_ai_sep.cpp src/projection.cpp src/raw_stitcher.cpp src/rgba16_flow.cpp src/seam.cpp src/stitcher.cpp src/sun_glare.cpp src/traditional_compensation.cpp src/unorm16_half.cpp src/video_metadata.cpp $(VIDEO_CODEC_CPP_SOURCES)
LIB_OBJECTS := $(patsubst src/%.cpp,build/%.o,$(LIB_SOURCES)) $(patsubst src/%.mm,build/%.o,$(VIDEO_CODEC_MM_SOURCES))
LIB_DEPFILES := $(LIB_OBJECTS:.o=.d)

.PHONY: all benchmark benchmark-metal benchmark-metal-p010 clean inspect test verify-dji-resources verify-dji-models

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

test: build/panostitchkit_tests build/panostitchkit_eis_global_render_tests build/panostitchkit_eis_cpu_cylinder_tests build/panostitchkit_rgba16_float_path_tests build/panostitchkit_metal_gpu_tests build/panostitchkit_cylinder_cpst_tests build/panostitchkit_video_toolbox_codec_tests build/panostitchkit_unorm16_half_tests build/panostitchkit_p010_bt709_tests $(METAL_P010_TEST_TARGET) $(PIS_FLOW_AI_SEP_METAL_TEST_TARGET) build/panostitchkit_hevc_configuration_tests build/panostitchkit_hevc_mp4_muxer_tests build/panostitchkit_osv_demuxer_tests build/panostitchkit_osv_frame_scheduler_tests build/panostitchkit_oq101_main10_stitcher_tests build/panostitchkit_gpu_compute_tests build/panostitchkit_hw_video_codec_tests
	./build/panostitchkit_tests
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
	cd "$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)" && $(SHA256_CHECK) SHA256SUMS

verify-dji-models: verify-dji-resources

clean:
	rm -rf build

-include $(LIB_DEPFILES)
