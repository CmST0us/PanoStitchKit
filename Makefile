CXX ?= clang++
AR ?= ar
PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT ?= $(abspath resources/dji-studio/1.1.45-build26798)
CPPFLAGS := -Iinclude '-DPANOSTITCHKIT_DJI_1145_RESOURCE_ROOT="$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)"'
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra -Wpedantic
DEPFLAGS := -MMD -MP

LIB_SOURCES := src/dng_metadata.cpp src/dji_eis_runtime.cpp src/dji_studio_resources.cpp src/eis.cpp src/eis_global_render.cpp src/eis_mesh.cpp src/exposure.cpp src/flow.cpp src/high_precision.cpp src/high_precision_compensation.cpp src/math.cpp src/ml_fis_runtime_lease.cpp src/multiband.cpp src/nn_color.cpp src/pano_rect.cpp src/pis_flow_ab_sep.cpp src/pis_flow_ab_sun_glare.cpp src/pis_flow_ai.cpp src/pis_flow_ai_ab.cpp src/pis_flow_ai_sep.cpp src/projection.cpp src/raw_stitcher.cpp src/rgba16_flow.cpp src/seam.cpp src/stitcher.cpp src/sun_glare.cpp src/traditional_compensation.cpp src/video_metadata.cpp
LIB_OBJECTS := $(patsubst src/%.cpp,build/%.o,$(LIB_SOURCES))
LIB_DEPFILES := $(LIB_OBJECTS:.o=.d)

.PHONY: all clean inspect test verify-dji-resources verify-dji-models

all: build/libpanostitchkit.a build/pano_inspect build/pano_stitch_dji_remap_stream build/pano_stitch_dji_mnn_stream build/pano_stitch_dji_eis_mnn_10bit_stream

build/libpanostitchkit.a: $(LIB_OBJECTS)
	$(AR) rcs $@ $^

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/pano_inspect: tools/pano_inspect.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/pano_stitch_dji_remap_stream: tools/pano_stitch_dji_remap_stream.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/pano_stitch_dji_mnn_stream: tools/pano_stitch_dji_mnn_stream.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/pano_stitch_dji_eis_mnn_10bit_stream: tools/pano_stitch_dji_eis_mnn_10bit_stream.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/panostitchkit_tests: tests/test_main.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/panostitchkit_eis_global_render_tests: tests/test_eis_global_render.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/panostitchkit_eis_cpu_cylinder_tests: tests/test_eis_cpu_cylinder.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/panostitchkit_rgba16_float_path_tests: tests/test_rgba16_float_path.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

build/panostitchkit_cylinder_cpst_tests: tests/test_cylinder_cpst.cpp build/libpanostitchkit.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpanostitchkit.a -lz -o $@

inspect: build/pano_inspect

test: build/panostitchkit_tests build/panostitchkit_eis_global_render_tests build/panostitchkit_eis_cpu_cylinder_tests build/panostitchkit_rgba16_float_path_tests build/panostitchkit_cylinder_cpst_tests
	./build/panostitchkit_tests
	./build/panostitchkit_eis_global_render_tests
	./build/panostitchkit_eis_cpu_cylinder_tests
	./build/panostitchkit_rgba16_float_path_tests
	./build/panostitchkit_cylinder_cpst_tests

verify-dji-resources:
	cd "$(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)" && shasum -a 256 -c SHA256SUMS

verify-dji-models: verify-dji-resources

clean:
	rm -rf build

-include $(LIB_DEPFILES)
