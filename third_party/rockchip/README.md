# Rockchip Linux ARM64 runtime

`include/{mpp,rga,rknn}` and `linux-aarch64/` preserve the working deployment's public
headers and userspace libraries. SHA256SUMS locks every file; provenance.json records
known package versions, upstreams and the limits of the available provenance.

The bundled MPP and RGA binaries require glibc 2.38 or newer and compatible Rockchip
kernel drivers. They were recovered from Ubuntu 24.04. RKNN runtime is 2.3.2.
These are CPU-architecture and driver-specific dependencies, not portable SDK code.

CMake selects them for the `linux-rk3588` preset and installs the shared libraries
under `lib/PanoStitchKit`. No model compiler, Python wheel or development virtualenv
is required at runtime. Set `PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP=OFF` in a fresh build
to use compatible system development packages instead.

Upstream license texts and copyright notices are retained in `licenses/` and headers.
Kernel drivers, FFmpeg, Zlib, libc and libstdc++ remain system dependencies.
