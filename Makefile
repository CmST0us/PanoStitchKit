# CMake is the single build definition on every platform.
.DEFAULT_GOAL := all
BUILD_DIR ?= build/release
CMAKE ?= cmake
CMAKE_ARGS ?=
JOBS ?= 4
PREFIX ?= $(CURDIR)/dist/PanoStitchKit
.PHONY: all configure test install clean
all: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel $(JOBS)
configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
test:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DPANOSTITCHKIT_BUILD_TESTS=ON $(CMAKE_ARGS)
	$(CMAKE) --build "$(BUILD_DIR)" --parallel $(JOBS)
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure
install: all
	$(CMAKE) --install "$(BUILD_DIR)" --prefix "$(PREFIX)"
clean:
	$(CMAKE) --build "$(BUILD_DIR)" --target clean
