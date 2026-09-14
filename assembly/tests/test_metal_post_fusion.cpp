#include "pano/assembly/high_precision.hpp"
#include "pano/recipes/highprecision/inference.hpp"
#include "pano/recipes/highprecision/metal_post.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace pano;
namespace hp = pano::recipes::highprecision;
namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;
int main() {
#if !defined(__APPLE__)
  return 77;
#else
  // A fused graph explicitly advertises a different model contract, removes
  // only the pair-correction stage, and keeps Warp -> Blend -> Cylinder edges.
  recipe::Oq101Configuration c;
  c.cylinderWidth = 3840;
  c.cylinderHeight = 2160;
  c.inputWidth = 3840;
  c.inputHeight = 3840;
  c.outputWidth = 7680;
  c.outputHeight = 3840;
  c.meshWidth = 120;
  c.meshHeight = 80;
  c.seamWidth = 7680;
  c.seamHeight = 768;
  c.seamFirstRow = 1536;
  c.flowWidth = 960;
  c.flowHeight = 48;
  c.highPrecision = true;
  recipe::Oq101GraphOptions options;
  options.colorAdjust = true;
  auto normal = pano::assembly::buildHighPrecisionChainGraph(c, options);
  auto fused = pano::assembly::buildHighPrecisionChainGraph(c, options, true);
  if (!normal || !fused ||
      normal.value().stages.size() != fused.value().stages.size() + 1)
    return 1;
  unsigned blendCount = 0;
  for (auto &stage : fused.value().stages) {
    if (stage.stage == pano::assembly::kHighPrecisionCompensateStage)
      return 1;
    if (stage.stage == pano::assembly::kHighPrecisionBlendStage) {
      ++blendCount;
      if (!stage.inferenceProbe ||
          stage.inferenceProbe->model != hp::kCompensatedBlendModel ||
          stage.dependsOn !=
              std::vector<StageID>{pano::assembly::kHighPrecisionWarpStage})
        return 1;
    }
  }
  if (blendCount != 1)
    return 1;
  options.colorAdjust = false;
  if (pano::assembly::buildHighPrecisionChainGraph(c, options, true))
    return 1;
  auto gpu = recipe::MetalCompensation::create();
  auto post = hp::MetalPost::create();
  if (!gpu || !post)
    return 1;
  std::mt19937 rng(47);
  for (unsigned trial = 0; trial < 4; ++trial) {
    ImageDescriptor d;
    d.width = trial < 2 ? 128 : 1536;
    d.height = trial < 2 ? 64 : 192;
    d.channels = ChannelOrder::bgra;
    d.sample = SampleType::unorm8;
    d.bitsPerSample = 8;
    d.hasAlpha = true;
    auto a = host::ImageBuffer::allocate(d), b = host::ImageBuffer::allocate(d);
    if (!a || !b)
      return 1;
    for (auto *image : {&a.value(), &b.value()})
      for (auto &byte : image->pixels)
        byte = std::uint8_t(rng());
    // Include translucent pixels and alpha cutoff boundaries.
    for (auto *image : {&a.value(), &b.value()})
      for (std::size_t i = 3; i < image->pixels.size(); i += 4)
        image->pixels[i] = 251 + rng() % 5;
    host::AiCompensation gains;
    hp::ImageTensors masks;
    for (unsigned eye = 0; eye < 2; ++eye) {
      gains.verticalAlpha[eye].resize(d.height);
      gains.horizontalFactors[eye].resize(d.width * 4);
      gains.edgeGains[eye].resize(d.width * 3);
      for (auto &v : gains.verticalAlpha[eye])
        v = float(rng() % 1001) / 1000;
      for (auto &v : gains.horizontalFactors[eye])
        v = float(rng() % 2501) / 1000;
      for (auto &v : gains.edgeGains[eye])
        v = float(int(rng() % 1001) - 500) / 1000;
      masks[eye].resize(768 * 96 * 3);
      for (auto &v : masks[eye])
        v = float(rng() % 1001) / 1000;
    }
    auto corrected =
        gpu.value()->correct(a.value().span(), b.value().span(), gains);
    if (!corrected)
      return 1;
    const auto stride = d.width * 4U + (trial % 2 ? 16 : 0),
               bytes = stride * d.height;
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 65536, bytes))
      return 1;
    std::unique_ptr<std::uint8_t, decltype(&std::free)> actual(
        static_cast<std::uint8_t *>(ptr), &std::free);
    std::vector<std::uint8_t> expected(bytes, 0xcd);
    if (!post.value()->blend(
            {corrected.value()[0].span(), corrected.value()[1].span()}, masks,
            expected, stride))
      return 1;
    const std::array<host::ImageSpan, 2> inputs{a.value().span(),
                                                b.value().span()};
    // Abort after encoding correction+blend but before commit. No output
    // publication/write may occur. A subsequent call must reuse scratch safely.
    std::memset(ptr, 0xcd, bytes);
    auto failed = post.value()->blendProduced(
        inputs, masks, {actual.get(), bytes}, stride,
        [&](const hp::MetalPost::ImageConsumer &consume) {
          return gpu.value()->correctAndConsume(
              inputs[0], inputs[1], gains,
              [&](auto &ctx, auto command, const auto &buffers) -> Status {
                auto status = consume(ctx, command, buffers);
                if (!status)
                  return status;
                return makeError(domain::platform, ErrorCode::internalError,
                                 "injected tail failure");
              });
        });
    if (failed || !std::all_of(actual.get(), actual.get() + bytes,
                               [](auto v) { return v == 0xcd; }))
      return 1;
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
      auto result = post.value()->blendProduced(
          inputs, masks, {actual.get(), bytes}, stride,
          [&](const hp::MetalPost::ImageConsumer &consume) {
            return gpu.value()->correctAndConsume(inputs[0], inputs[1], gains,
                                                  consume);
          });
      if (!result) {
        std::puts(result.error().describe().c_str());
        return 1;
      }
      if (std::memcmp(actual.get(), expected.data(), bytes))
        return 1;
    }
    if (post.value()->blendProduced(inputs, masks, {actual.get(), bytes},
                                    stride,
                                    [](const auto &) { return success(); }))
      return 1;
    if (gpu.value()->correctAndConsume(inputs[0], inputs[1], gains, {}))
      return 1;
  }
  std::puts("Fused correction/blend exact; packed/padded outputs, abort, retry "
            "and graph checked");
  return 0;
#endif
}
