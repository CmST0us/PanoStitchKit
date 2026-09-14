#include "pano/recipes/studio1211/metal_ai_images.hpp"
#include <cstdio>
#include <limits>
#include <random>
#include <thread>
#include <cstring>
using namespace pano;
using namespace pano::recipes::studio1211;
namespace h = pano::platforms::host;
int main() {
  auto gpu = makeMetalAiImages();
  if (!gpu) {
    std::puts(gpu.error().describe().c_str());
#ifdef __APPLE__
    return 1;
#else
    return 77;
#endif
  }
  int errors = 0;
  std::mt19937 rng(9891);
  auto same = [&](const h::ImageBuffer &a, const h::ImageBuffer &b,
                  const char *label) {
    size_t diff = 0;
    for (size_t i = 0; i < a.pixels.size(); i++)
      if (a.pixels[i] != b.pixels[i]) {
        if (diff++ < 3)
          std::printf("%s %zu: %u/%u\n", label, i, a.pixels[i], b.pixels[i]);
      }
    if (diff) {
      std::printf("%s total %zu\n", label, diff);
      errors++;
    }
  };
  for (unsigned iter = 0; iter < 4; iter++) {
    ImageDescriptor d;
    d.width = iter == 3 ? 7680 : 961;
    d.height = iter == 3 ? 1536 : 193;
    d.sample = SampleType::unorm8;
    d.bitsPerSample = 8;
    d.channels = iter % 2 ? ChannelOrder::bgra : ChannelOrder::rgba;
    d.hasAlpha = true;
    auto a = h::ImageBuffer::allocate(d).value(),
         b = h::ImageBuffer::allocate(d).value();
    for (auto *im : {&a, &b})
      for (auto &v : im->pixels)
        v = uint8_t(rng());
    auto c = prepareAiFlowModelInputs(a.span(), b.span(), iter == 1),
         g = gpu.value()->prepare(a.span(), b.span(), iter == 1);
    if (!c || !g) {
      std::puts((!c ? c.error() : g.error()).describe().c_str());
      return 1;
    }
    same(c.value().firstModel, g.value().firstModel, "prepare first");
    same(c.value().secondModel, g.value().secondModel, "prepare second");
    auto cm = resampleAiFlowMotion(c.value().firstModel.span(), 240, 48),
         gm = gpu.value()->motion(c.value().firstModel.span(), 240, 48);
    if (!cm || !gm)
      return 1;
    same(cm.value(), gm.value(), "motion");
    AiFlowResult flow;
    flow.computationWidth = 240;
    flow.computationHeight = 48;
    flow.flowScaleW = float(d.width) / 240;
    flow.flowScaleH = float(d.height) / 48;
    flow.alignmentGrid.width = 240;
    flow.alignmentGrid.height = 48;
    flow.alignmentGrid.rowStride = 480;
    flow.alignmentGrid.values.resize(240 * 48 * 2);
    for (auto &v : flow.alignmentGrid.values)
      v = float(int(rng() % 1000) - 500) * 0.003f;
    flow.flowThresholds.resize(d.width);
    for (auto &v : flow.flowThresholds)
      v = float(rng() % 20);
    auto cw = warpAiFlowAlignedPair(a.span(), b.span(), flow),
         gw = gpu.value()->warp(a.span(), b.span(), flow);
    if (!cw || !gw) {
      std::puts((!cw ? cw.error() : gw.error()).describe().c_str());
      return 1;
    }
    same(cw.value().upper, gw.value().upper, "warp upper");
    same(cw.value().lower, gw.value().lower, "warp lower");
    if(iter==0) {
      auto held=gpu.value()->warpViews(a.span(),b.span(),flow);
      if(!held)return 1;
      if(gpu.value()->warpViews(a.span(),b.span(),flow)){std::puts("live warp scratch overwritten");return 1;}
      for(unsigned row=0;row<d.height;row++)
        if(std::memcmp(cw.value().upper.row(row),held.value().upper.row(row),d.width*4)){std::puts("held view differs");return 1;}
      std::thread release([owner=std::move(held.value().owner)]() mutable {owner.reset();});release.join();
      auto again=gpu.value()->warpViews(a.span(),b.span(),flow);if(!again)return 1;
    }
    flow.alignmentGrid.values[0] = std::numeric_limits<float>::quiet_NaN();
    if (gpu.value()->warp(a.span(), b.span(), flow)) {
      errors++;
      std::puts("NaN accepted");
    }
  }
  return errors ? 1 : 0;
}
