# CMake is the single build definition on every platform.
.DEFAULT_GOAL := all
BUILD_DIR ?= build/release
CMAKE ?= cmake
CTEST ?= ctest
CMAKE_ARGS ?=
CONFIG ?= Release
JOBS ?= 4
PREFIX ?= $(CURDIR)/dist/PanoStitchKit
.PHONY: all configure test install clean macos macos-install macos-test macos-xcode
all: configure
	$(CMAKE) --build "$(BUILD_DIR)" --config "$(CONFIG)" --parallel $(JOBS)
configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE="$(CONFIG)" $(CMAKE_ARGS)
test:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE="$(CONFIG)" -DPANOSTITCHKIT_BUILD_TESTS=ON $(CMAKE_ARGS)
	$(CMAKE) --build "$(BUILD_DIR)" --config "$(CONFIG)" --parallel $(JOBS)
	$(CTEST) --test-dir "$(BUILD_DIR)" -C "$(CONFIG)" --output-on-failure
install: all
	$(CMAKE) --install "$(BUILD_DIR)" --config "$(CONFIG)" --prefix "$(PREFIX)"
clean:
	$(CMAKE) --build "$(BUILD_DIR)" --config "$(CONFIG)" --target clean

# Convenience targets share the tracked CMake presets.
macos:
	$(CMAKE) --preset macos -DCMAKE_BUILD_TYPE="$(CONFIG)" $(CMAKE_ARGS)
	$(CMAKE) --build --preset macos --parallel $(JOBS)
macos-install: macos
	$(CMAKE) --install build/macos --config "$(CONFIG)" --prefix "$(PREFIX)"
macos-test:
	$(CMAKE) --preset macos-dev -DCMAKE_BUILD_TYPE="$(CONFIG)" $(CMAKE_ARGS)
	$(CMAKE) --build --preset macos-dev --parallel $(JOBS)
	$(CTEST) --preset macos-dev
macos-xcode:
	$(CMAKE) --preset macos-xcode $(CMAKE_ARGS)
	$(CMAKE) --build --preset macos-xcode --config "$(CONFIG)" --parallel $(JOBS)
