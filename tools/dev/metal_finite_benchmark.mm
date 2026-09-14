// clang++ -O3 -std=c++20 -fobjc-arc tools/dev/metal_finite_benchmark.mm
// -framework Metal -framework Foundation -o /tmp/metal-finite-benchmark
// Whole-page shared inputs only. Standalone experiment; not enabled in
// production.
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <unistd.h>

namespace experiment {
bool allFinite(std::span<const float> values) {
  std::uint32_t bad = 0;
  for (float v : values)
    bad |= (std::bit_cast<std::uint32_t>(v) & 0x7f800000U) == 0x7f800000U;
  return bad == 0;
}
namespace {
// A serial predictor uses its thread's validator. Each input remains owned by
// the caller until the synchronous command completes. No range is rounded up.
struct Validator {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> pipeline;
  id<MTLBuffer> result;
  Validator() {
    device = MTLCreateSystemDefaultDevice();
    if (!device.hasUnifiedMemory)
      return;
    NSError *error = nil;
    NSString *source =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void finite(device const uint4* input [[buffer(0)]], device "
         "atomic_uint* bad [[buffer(1)]], constant uint& count [[buffer(2)]], "
         "uint i [[thread_position_in_grid]]) {"
         "if(i>=count)return;uint4 "
         "bits=input[i];if(any((bits&uint4(0x7f800000u))==uint4(0x7f800000u)))"
         "atomic_store_explicit(bad,1u,memory_order_relaxed);}";
    id<MTLLibrary> library = [device newLibraryWithSource:source
                                                  options:nil
                                                    error:&error];
    if (!library)
      return;
    pipeline = [device
        newComputePipelineStateWithFunction:[library
                                                newFunctionWithName:@"finite"]
                                      error:&error];
    queue = [device newCommandQueue];
    result = [device newBufferWithLength:sizeof(std::uint32_t)
                                 options:MTLResourceStorageModeShared];
  }
  bool usable() const { return pipeline && queue && result; }
};
} // namespace
std::optional<bool>
tryGpuFinite(std::span<const std::span<const float>> inputs) {
  const auto page = static_cast<std::size_t>(getpagesize());
  bool large = false;
  for (auto values : inputs)
    if (values.size_bytes() >= 8U * 1024U * 1024U) {
      if (reinterpret_cast<std::uintptr_t>(values.data()) % page ||
          values.size_bytes() % page || values.size() / 4 > UINT32_MAX)
        return std::nullopt;
      large = true;
    }
  if (!large)
    return std::nullopt;
  @autoreleasepool {
    thread_local Validator validator;
    if (!validator.usable())
      return std::nullopt;
    // Small inputs retain the CPU path. All validation occurs before
    // prediction.
    for (auto values : inputs)
      if (values.size_bytes() < 8U * 1024U * 1024U && !allFinite(values))
        return false;
    auto command = [validator.queue commandBuffer];
    if (!command)
      return std::nullopt;
    *static_cast<std::uint32_t *>(validator.result.contents) = 0;
    auto encoder = [command computeCommandEncoder];
    if (!encoder)
      return std::nullopt;
    [encoder setComputePipelineState:validator.pipeline];
    [encoder setBuffer:validator.result offset:0 atIndex:1];
    for (auto values : inputs)
      if (values.size_bytes() >= 8U * 1024U * 1024U) {
        id<MTLBuffer> input = [validator.device
            newBufferWithBytesNoCopy:const_cast<float *>(values.data())
                              length:values.size_bytes()
                             options:MTLResourceStorageModeShared
                         deallocator:nil];
        if (!input) {
          [encoder endEncoding];
          return std::nullopt;
        }
        const std::uint32_t count =
            static_cast<std::uint32_t>(values.size() / 4);
        [encoder setBuffer:input offset:0 atIndex:0];
        [encoder setBytes:&count length:sizeof(count) atIndex:2];
        const auto width = std::min<NSUInteger>(
            256, validator.pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
      return std::nullopt;
    return *static_cast<const std::uint32_t *>(validator.result.contents) == 0;
  }
}
} // namespace experiment

int main() {
  constexpr std::size_t count = 70778880 / sizeof(float);
  void *allocation = nullptr;
  if (posix_memalign(&allocation, 65536, count * 2 * sizeof(float)))
    return 1;
  auto *data = static_cast<float *>(allocation);
  std::fill_n(data, count * 2, 0.125f);
  std::span<const float> inputs[] = {
      std::span<const float>(data, count),
      std::span<const float>(data + count, count)};
  auto valid = experiment::tryGpuFinite(inputs);
  if (!valid || !*valid) {
    free(allocation);
    std::fprintf(stderr, "GPU validation unavailable\n");
    return 77;
  }
  for (auto at : {std::size_t(0), std::size_t(1), std::size_t(2),
                  std::size_t(3), count - 1, count, count * 2 - 1}) {
    data[at] = std::numeric_limits<float>::quiet_NaN();
    if (experiment::tryGpuFinite(inputs) != false) {
      free(allocation);
      return 1;
    }
    data[at] = 0.125f;
  }
  for (bool gpu : {false, true}) {
    double elapsed = 0;
    bool good = true;
    for (unsigned i = 0; i < 40; ++i) {
      auto start = std::chrono::steady_clock::now();
      if (gpu)
        good &= experiment::tryGpuFinite(inputs).value_or(false);
      else
        for (auto input : inputs)
          good &= experiment::allFinite(input);
      auto ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
      if (i >= 10)
        elapsed += ms;
    }
    std::printf("%s mean_ms=%.6f valid=%d\n", gpu ? "gpu" : "cpu", elapsed / 30,
                good);
    if (!good) {
      free(allocation);
      return 1;
    }
  }
  free(allocation);
  return 0;
}
