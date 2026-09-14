#include "pano/recipes/highprecision/metal_post.hpp"
#include "pano/recipes/highprecision/post_process.hpp"
#include "pano/recipes/highprecision/tensor.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <limits>
using namespace pano;
using namespace pano::recipes::highprecision;
int main() {
#if !defined(__APPLE__)
  return 77;
#else
  auto gpu = MetalPost::create();
  if (!gpu) {
    std::fprintf(stderr, "%s\n", gpu.error().message().c_str());
    return 1;
  }
  constexpr std::size_t n = 768 * 96;
  for (unsigned trial = 0; trial < 3; ++trial) {
    ImageDescriptor d;
    d.width = trial == 2 ? 1536 : 128;
    d.height = trial == 2 ? 192 : 64;
    d.channels = ChannelOrder::bgra;
    d.sample = SampleType::unorm8;
    d.bitsPerSample = 8;
    d.hasAlpha = true;
    auto a = platforms::host::ImageBuffer::allocate(d),
         b = platforms::host::ImageBuffer::allocate(d);
    if (!a || !b)
      return 1;
    for (unsigned y = 0; y < d.height; ++y)
      for (unsigned x = 0; x < d.width; ++x)
        for (unsigned c = 0; c < 4; ++c) {
          auto i = y * a.value().rowStride + x * 4 + c;
          a.value().pixels[i] = c == 3 ? 255 : (x / 3 + y / 2 + c * 41) % 256;
          b.value().pixels[i] = c == 3 ? 255 : (x / 2 + y / 3 + c * 19) % 256;
        }
    Flows f;
    ImageTensors m;
    for (unsigned s = 0; s < 2; ++s) {
      f[s].resize(n * 2);
      m[s].resize(n * 3);
      for (std::size_t i = 0; i < n * 2; ++i)
        f[s][i] = trial ? std::sin(float(i % 768) * .03f + s) * 3 : 0;
      for (std::size_t i = 0; i < n * 3; ++i)
        m[s][i] = trial == 1 ? float((i % 768) > 20 && (i % 768) < 745) : 1;
    }
    auto pa = packTensor(a.value().span()), pb = packTensor(b.value().span());
    if (!pa || !pb)
      return 1;
    auto ref = warpPostProcess(
        {f[0], f[1], pa.value(), pb.value(), m[0], m[1], d.width, d.height});
    if (!ref)
      return 1;
    const std::size_t stride = d.width * 4 + 16;
    std::vector<std::uint8_t> out[2];
    for (auto &v : out)
      v.assign(stride * d.height, 0xcd);
    auto got = gpu.value()->warp({a.value().span(), b.value().span()}, f, m,
                                 {out[0], out[1]}, {stride, stride});
    if (!got) {
      std::fprintf(stderr, "%s\n", got.error().message().c_str());
      return 1;
    }
    for (unsigned s = 0; s < 2; ++s) {
      const auto &mask =
          s ? ref.value().warpedMask01 : ref.value().warpedMask00;
      float max = 0;
      for (std::size_t i = 0; i < mask.size(); ++i)
        max = std::max(max, std::abs(mask[i] - got.value()[s][i]));
      std::printf("trial %u mask %u max %.8f\n", trial, s, max);
      if (max > 0.002f)
        return 1;
      auto bytes = unpackTensor(s ? ref.value().warpedImage01
                                  : ref.value().warpedImage00,
                                d.width, d.height);
      if (!bytes)
        return 1;
      int maxByte = 0;
      for (unsigned y = 0; y < d.height; ++y) {
        for (unsigned x = 0; x < d.width * 4; ++x)
          maxByte = std::max(
              maxByte,
              std::abs(
                  int(out[s][y * stride + x]) -
                  int(bytes.value().pixels[y * bytes.value().rowStride + x])));
        for (unsigned x = d.width * 4; x < stride; ++x)
          if (out[s][y * stride + x] != 0xcd)
            return 1;
      }
      std::printf("warp byte max %d\n", maxByte);
      if (maxByte > 1)
        return 1;
    }
    // Packed page-aligned write leases exercise direct GPU output, while the
    // padded vectors above exercise scratch/copy. Compare exact bytes and masks.
    const std::size_t packedStride = d.width * 4, packedBytes = packedStride * d.height;
    std::unique_ptr<std::uint8_t, decltype(&std::free)> direct[2] = {
        {nullptr, &std::free}, {nullptr, &std::free}};
    for (auto &v : direct) {
      void *ptr = nullptr;
      if (posix_memalign(&ptr, 65536, packedBytes)) return 1;
      v.reset(static_cast<std::uint8_t *>(ptr));
      std::memset(ptr, 0xcd, packedBytes);
    }
    auto directMasks = gpu.value()->warp({a.value().span(), b.value().span()}, f, m,
        {std::span{direct[0].get(), packedBytes}, std::span{direct[1].get(), packedBytes}},
        {packedStride, packedStride});
    if (!directMasks || directMasks.value() != got.value()) return 1;
    for (unsigned eye = 0; eye < 2; ++eye)
      for (unsigned y = 0; y < d.height; ++y)
        if (std::memcmp(direct[eye].get() + y * packedStride,
                        out[eye].data() + y * stride, packedStride)) return 1;
    auto blendRef = blendPostProcess({pa.value(), pb.value(), got.value()[0],
                                      got.value()[1], d.width, d.height});
    if (!blendRef)
      return 1;
    if (!gpu.value()->blend({a.value().span(), b.value().span()}, got.value(),
                            out[0], stride))
      return 1;
    auto bytes = unpackTensor(blendRef.value(), d.width, d.height);
    if (!bytes)
      return 1;
    int maxByte = 0;
    for (unsigned y = 0; y < d.height; ++y)
      for (unsigned x = 0; x < d.width * 4; ++x)
        maxByte = std::max(
            maxByte,
            std::abs(
                int(out[0][y * stride + x]) -
                int(bytes.value().pixels[y * bytes.value().rowStride + x])));
    std::printf("blend byte max %d\n", maxByte);
    if (maxByte > 1)
      return 1;
    if (!gpu.value()->blend({a.value().span(), b.value().span()}, got.value(),
                            {direct[0].get(), packedBytes}, packedStride)) return 1;
    for (unsigned y = 0; y < d.height; ++y)
      if (std::memcmp(direct[0].get() + y * packedStride,
                      out[0].data() + y * stride, packedStride)) return 1;
    // An aliased destination must take scratch/copy rather than overwrite input
    // while neighboring pixels are still being sampled.
    std::memcpy(direct[0].get(), a.value().pixels.data(), packedBytes);
    std::memcpy(direct[1].get(), b.value().pixels.data(), packedBytes);
    auto aliasMasks = gpu.value()->warp(
        {platforms::host::ImageSpan{direct[0].get(), packedStride, d},
         platforms::host::ImageSpan{direct[1].get(), packedStride, d}}, f, m,
        {std::span{direct[0].get(), packedBytes}, std::span{direct[1].get(), packedBytes}},
        {packedStride, packedStride});
    if (!aliasMasks || aliasMasks.value() != got.value()) return 1;
    auto expectedWarp = gpu.value()->warp({a.value().span(), b.value().span()}, f, m,
        {out[0], out[1]}, {stride, stride});
    if (!expectedWarp) return 1;
    for (unsigned eye = 0; eye < 2; ++eye)
      for (unsigned y = 0; y < d.height; ++y)
        if (std::memcmp(direct[eye].get() + y * packedStride,
                        out[eye].data() + y * stride, packedStride)) return 1;
    if (gpu.value()->blend({a.value().span(), b.value().span()}, m, {}, stride))
      return 1;
    f[0][0] = std::numeric_limits<float>::quiet_NaN();
    if (gpu.value()->warp({a.value().span(), b.value().span()}, f, m,
                          {out[0], out[1]}, {stride, stride}))
      return 1;
    m[0][0] = 2.0F;
    if (gpu.value()->blend({a.value().span(), b.value().span()}, m, out[0], stride))
      return 1;
    m[0][0] = std::numeric_limits<float>::infinity();
    if (gpu.value()->blend({a.value().span(), b.value().span()}, m, out[0],
                           stride))
      return 1;
  }
  return 0;
#endif
}
