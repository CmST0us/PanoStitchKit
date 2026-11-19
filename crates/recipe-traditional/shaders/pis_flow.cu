// SPDX-License-Identifier: LicenseRef-Proprietary
// Product PIS patch search. Generate the checked-in PTX with NVRTC targeting
// compute_75, --fmad=false and --prec-div=true. Keep raster-order accumulation.
#include <cuda_runtime.h>
struct Pixel {
  float gray, mask, byte;
};
struct Tensor {
  float sx, sy, xx, yy, xy;
};
struct Score {
  float error, raw, gx, gy;
};
struct Seed {
  float2 uv;
  float error;
};
static_assert(sizeof(Seed) == 16, "Seed allocation stride");
static_assert(sizeof(Tensor) == 20, "Tensor allocation stride");
struct Layer {
  Pixel *pixels;
  float2 *gradient, *sparse, *dense;
  Tensor *tensors;
  Seed *seeds;
  const float2 *previous;
  float2 *initial, *scratch;
  float4 *arguments;
  int w, h, pw, ph, prevw, prevh, scale;
};
__device__ float bound(float v, float lo, float hi) {
  return fminf(hi, fmaxf(lo, v));
}

struct Eye {
  Layer l;
  const Pixel *a, *b;
  float2 *gradient, *sparse, *dense;
  Tensor *tensors;
  Seed *seeds;
  int dir;
  __device__ Eye(Layer layer, int eye) : l(layer) {
    int n = l.w * l.h, p = l.pw * l.ph;
    a = l.pixels + eye * n;
    b = l.pixels + (1 - eye) * n;
    gradient = l.gradient + eye * n;
    dense = l.dense + eye * n;
    sparse = l.sparse + eye * p;
    tensors = l.tensors + eye * p;
    seeds = l.seeds + eye * p;
    dir = eye ? 1 : -1;
  }
};
extern "C" __global__ void gradient(Layer l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= l.w * l.h)
    return;
  Eye e(l, blockIdx.y);
  int x = i % l.w, y = i / l.w;
  int a = abs(x - 1), b = x + 1 == l.w ? l.w - 2 : x + 1;
  int t = abs(y - 1) * l.w, d = (y + 1 == l.h ? l.h - 2 : y + 1) * l.w;
  float2 g = make_float2(0, 0);
  if (e.a[i].mask > 200.f / 255.f) {
    g.x = e.a[t + b].byte + e.a[d + b].byte - e.a[t + a].byte -
          e.a[d + a].byte +
          2.f * (e.a[y * l.w + b].byte - e.a[y * l.w + a].byte);
    g.y = e.a[d + a].byte + e.a[d + b].byte - e.a[t + a].byte -
          e.a[t + b].byte + 2.f * (e.a[d + x].byte - e.a[t + x].byte);
  }
  e.gradient[i] = g;
}
__device__ Score evaluate(const Eye &e, Tensor t, int x, int y, float2 v) {
  Score result = {1.e10f, 1.e10f, 0, 0};
  int w = e.l.w, h = e.l.h, sx = x * 5, sy = y * 5;
  int rows = (y == 0 || y + 1 == e.l.ph) ? h - (e.l.ph - 1) * 5 : 8;
  float ox = sx + v.x, oy = sy + v.y;
  if (!(ox >= 0 && ox < w && oy < h && oy >= 2 - rows))
    return result;
  int tx = sx + int(v.x), ty = int(oy);
  if (oy < 0) {
    sy += int(ceilf(-oy));
    ty = 0;
  } else if (oy > h - rows) {
    int at = int(ceilf(oy)), shift = min(sy, min(at - (h - rows), at));
    sy -= shift;
    ty = at - shift;
  }
  rows = min(rows, h - max(sy, ty));
  if (rows <= 0 || tx < 0 || tx + 8 > w)
    return result;
  float fx = bound(sx + v.x, 0, w - 1), fy = bound(sy + v.y, 0, h - 1);
  fx -= floorf(fx);
  fy -= floorf(fy);
  float w0 = (1 - fx) * (1 - fy), w1 = fx * (1 - fy), w2 = (1 - fx) * fy,
        w3 = fx * fy;
  float n = 0, sum = 0, sq = 0, gx = 0, gy = 0;
  // One warp gathers a patch. Four lanes sum its four moments from shared
  // memory in raster order, preserving every FP32 addition of the reference.
  extern __shared__ float samples[];
  int lane = threadIdx.x % 32;
  float *tile = samples + (threadIdx.x / 32) * 128;
  float moment = 0;
  for (int base = 0; base < 8 * rows; base += 32) {
    int k = base + lane, dy = k / 8, dx = k % 8;
    int i = (sy + dy) * w + sx + dx, j = (ty + dy) * w + tx + dx;
    bool valid = k < 8 * rows && e.a[i].mask >= 200.f / 255.f &&
                 e.b[j].mask >= 200.f / 255.f;
    float d = 0;
    float2 g = make_float2(0, 0);
    if (valid) {
      float sample = e.b[j].byte;
      if (dx < 7 && dy + 1 < rows) {
        valid = e.b[j + 1].mask >= 200.f / 255.f &&
                e.b[j + w].mask >= 200.f / 255.f &&
                e.b[j + w + 1].mask >= 200.f / 255.f;
        if (valid)
          sample = sample * w0 + e.b[j + 1].byte * w1 + e.b[j + w].byte * w2 +
                   e.b[j + w + 1].byte * w3;
      }
      if (valid) {
        d = sample - e.a[i].byte;
        g = e.gradient[i];
      }
    }
    n += __popc(__ballot_sync(0xffffffff, valid));
    tile[4 * lane] = d;
    tile[4 * lane + 1] = d * d;
    tile[4 * lane + 2] = g.x * d;
    tile[4 * lane + 3] = g.y * d;
    __syncwarp();
    if (lane < 4) {
#pragma unroll
      for (int j = 0; j < 32; ++j)
        moment += tile[4 * j + lane];
    }
    __syncwarp();
  }
  sum = __shfl_sync(0xffffffff, moment, 0);
  sq = __shfl_sync(0xffffffff, moment, 1);
  gx = __shfl_sync(0xffffffff, moment, 2);
  gy = __shfl_sync(0xffffffff, moment, 3);
  if (n >= 16)
    result = {(sq - sum * sum / n) / n, sq / n, gx - sum * t.sx / n,
              gy - sum * t.sy / n};
  return result;
}
__device__ float interp(float a, float b, float t) { return a + (b - a) * t; }
__device__ float2 seed_flow(Layer l, int x, int y, int eye) {
  if (l.scale == 0 || l.prevw == 0)
    return make_float2(0, 0);
  double u = fmax(0., fmin(double(l.prevw - 1), (x + .5) * l.prevw / l.w - .5));
  double v = fmax(0., fmin(double(l.prevh - 1), (y + .5) * l.prevh / l.h - .5));
  int left = int(u), right = min(left + 1, l.prevw - 1), top = int(v),
      bottom = min(top + 1, l.prevh - 1);
  const float2 *p = l.previous + eye * l.prevw * l.prevh;
  float2 a = p[top * l.prevw + left], b = p[top * l.prevw + right],
         c = p[bottom * l.prevw + left], d = p[bottom * l.prevw + right];
  float fx = float(u - left), fy = float(v - top);
  return make_float2(
      2 * interp(interp(a.x, b.x, fx), interp(c.x, d.x, fx), fy),
      2 * interp(interp(a.y, b.y, fx), interp(c.y, d.y, fx), fy));
}
extern "C" __global__ void prepare_seeds(Layer l) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= l.pw * l.ph)
    return;
  Eye e(l, blockIdx.y);
  int x = i % l.pw, y = i / l.pw;
  Tensor t = {};
  for (int dy = 0; dy < 8; ++dy)
    for (int dx = 0; dx < 8; ++dx) {
      float2 g = e.gradient[(5 * y + dy) * l.w + 5 * x + dx];
      // The product call swaps only the first moments.
      t.sx += g.y;
      t.sy += g.x;
      t.xx += g.x * g.x;
      t.yy += g.y * g.y;
      t.xy += g.x * g.y;
    }
  if (threadIdx.x % 32 == 0)
    e.tensors[i] = t;
  float2 v = seed_flow(l, x * 5 + 4, y * 5 + 4, blockIdx.y);
  float err = evaluate(e, t, x, y, v).error;
  const float reliable[] = {-.2f, .2f, .5f, .8f},
              coarse[] = {-.4f, .5f, 1.f, 1.5f, 2.f};
  if ((l.scale == 0 && err <= 500) ||
      (l.scale == 1 && err < 1e5f && fabsf(v.y) < 2.2f)) {
    for (int k = 0; k < (l.scale ? 5 : 4); ++k) {
      float2 candidate =
          make_float2(0, (l.scale ? coarse[k] : reliable[k]) * e.dir);
      float cost = evaluate(e, t, x, y, candidate).error;
      if (k && cost > err * 1.6f)
        break;
      if (cost < 1e5f && cost + 10 < err) {
        v = candidate;
        err = cost;
      }
    }
  } else if (l.scale == 0 && err < 1e5f) {
    const float probe[] = {1, 2, 3, 4, 6, 8};
    float reliability = expf((500 - err) / 1000);
    bool stopped = false, rise = false, committed = false;
    for (int k = 0; k < 6; ++k) {
      float2 candidate = make_float2(0, probe[k] * e.dir);
      Score s = evaluate(e, t, x, y, candidate);
      float diff = s.error - err, rel = expf((500 - s.error) / 1000);
      rise |= diff > 500;
      bool improves =
          !stopped && s.error < 1.e5f && s.raw < 8000 && s.error + 10 < err;
      bool recovery = stopped && !rise && rel < 1 && err > 1000 &&
                      s.error < 125 && s.raw < 8000;
      if ((improves || recovery) && !(committed && diff > 50)) {
        v = candidate;
        err = s.error;
        reliability = rel;
        committed |= rel >= 1;
      } else {
        float delta = reliability - rel;
        stopped |= rise || diff > err * .1f || delta > .1f ||
                   (delta > .05f && reliability < .3f);
      }
    }
  }
  if (threadIdx.x % 32 == 0) {
    e.seeds[i] = {v, err};
    e.sparse[i] = v;
  }
}

__device__ float2 descend(const Eye &e, Tensor t, int x, int y, float2 entry) {
  float det = t.yy * t.xx - t.xy * t.xy;
  if (fabsf(det) < .001f)
    det = .001f;
  float xx = t.yy / det, xy = -t.xy / det, yy = t.xx / det, prev = 1.e10f;
  float limit = .2f * (1 << e.l.scale);
  float2 v = entry, best = entry;
  for (int k = 0; k < 4; ++k) {
    Score s = evaluate(e, t, x, y, v);
    float2 next = make_float2(v.x - (s.gx * xx + s.gy * xy),
                              v.y - (s.gx * xy + s.gy * yy));
    if (!(s.error < 1e5f && s.error < prev) || fabsf(next.x) > limit ||
        e.dir * next.y < -limit || (prev <= 50 && prev - s.error < 5))
      break;
    best = v;
    v = next;
    prev = s.error;
  }
  float dx = best.x - entry.x, dy = best.y - entry.y;
  if (sqrtf(dx * dx + dy * dy) > 4)
    best = entry;
  float vertical = 8.f * (e.l.scale + 1);
  return make_float2(bound(best.x, -limit, limit),
                     bound(best.y, -vertical, vertical));
}

// Two dependency arguments suffice to replay a patch. Retaining them lets the
// ordered sweep reuse any speculative result whose actual neighbors agree.
__device__ float4 neighbors(const Eye &e, const float2 *src, int x, int y,
                            int eye, bool reverse) {
  Layer l = e.l;
  int i = y * l.pw + x, p = l.ph * l.pw;
  float2 a = make_float2(0, 0), b = a;
  if (reverse) {
    a = x + 1 < l.pw ? src[i + 1] : l.initial[eye * p + y * l.pw];
    if (y + 1 < l.ph)
      b = src[i + l.pw];
  } else {
    if (x)
      a = src[i - 1];
    if (y)
      b = src[i - l.pw];
  }
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ float2 update(const Eye &e, int x, int y, int eye, bool reverse,
                         float4 args) {
  const Layer l = e.l;
  const int p = l.pw * l.ph;
  int i = y * l.pw + x;
  Tensor t = e.tensors[i];
  Seed seed = e.seeds[i];
  float2 v = reverse ? e.l.initial[eye * p + i] : seed.uv;
  float err = reverse ? evaluate(e, t, x, y, v).error : seed.error;
  bool valid = err < 1.e5f;
  float weight = 1.f / fmaxf(1.f, err), total = weight;
  float2 sum = make_float2(weight * v.x, weight * v.y);
  for (int k = 0; k < 2; ++k) {
    if (k && (reverse ? y + 1 == l.ph : y == 0))
      break;
    float2 c = k ? make_float2(args.z, args.w) : make_float2(args.x, args.y);
    if (fabsf(c.x) > .2f * (1 << l.scale) || (reverse && e.dir * c.y < -.2f))
      continue;
    float cost = evaluate(e, t, x, y, c).error;
    if (cost >= 1.e5f || (cost - err > 20 && cost - err > err * .2f))
      continue;
    if (reverse && !valid && !(l.scale == 1 && cost < 80))
      continue;
    if (err - cost >= err * .2f) {
      total = 0;
      sum = make_float2(0, 0);
      err = cost;
    }
    weight = 1.f / fmaxf(1.f, cost);
    total += weight;
    sum.x += weight * c.x;
    sum.y += weight * c.y;
  }
  if (total >= 1.e-5f)
    v = make_float2(sum.x / total, sum.y / total);
  return reverse ? v : descend(e, t, x, y, v);
}

extern "C" __global__ void relax(Layer l, int reverse, int pass) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, p = l.pw * l.ph;
  if (i >= p)
    return;
  int eye = blockIdx.y, x = i % l.pw, y = i / l.pw;
  Eye e(l, eye);
  float2 *src = pass % 2 ? l.scratch + eye * p : e.sparse;
  float2 *dst = pass % 2 ? e.sparse : l.scratch + eye * p;
  float4 args = neighbors(e, src, x, y, eye, reverse);
  float4 last = l.arguments[eye * p + i];
  bool same = pass && args.x == last.x && args.y == last.y &&
              args.z == last.z && args.w == last.w;
  float2 v = same ? src[i] : update(e, x, y, eye, reverse, args);
  if (threadIdx.x % 32 == 0) {
    dst[i] = v;
    l.arguments[eye * p + i] = args;
  }
}
// After an even number of independent sweeps, fix the remaining dependency
// chains in topological order. This is exact regardless of the number of
// sweeps.
extern "C" __global__ void propagate(Layer l, int reverse) {
  int eye = blockIdx.x, p = l.pw * l.ph;
  Eye e(l, eye);
  int row = threadIdx.x / 32, y = reverse ? l.ph - 1 - row : row;
  for (int d = 0; d < l.pw + l.ph - 1; ++d) {
    int col = d - row, x = reverse ? l.pw - 1 - col : col;
    if (row < l.ph && col >= 0 && col < l.pw) {
      int i = y * l.pw + x;
      float4 args = neighbors(e, e.sparse, x, y, eye, reverse),
             last = l.arguments[eye * p + i];
      if (args.x != last.x || args.y != last.y || args.z != last.z ||
          args.w != last.w) {
        float2 v = update(e, x, y, eye, reverse, args);
        if (threadIdx.x % 32 == 0)
          e.sparse[i] = v;
      }
      __syncwarp();
      if (!reverse && threadIdx.x % 32 == 0)
        l.initial[eye * p + i] = e.sparse[i];
    }
    __syncthreads();
  }
}
extern "C" __global__ void densify(Layer l) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= l.w * l.h)
    return;
  Eye e(l, blockIdx.y);
  int x = i % l.w, y = i / l.w;
  float sx = 0, sy = 0, sw = 0;
  for (int py = max(0, (y - 3) / 5); py <= min(l.ph - 1, y / 5); ++py) {
    for (int px = max(0, (x - 3) / 5); px <= min(l.pw - 1, x / 5); ++px) {
      float2 v = e.sparse[py * l.pw + px];
      float tx = bound(x + v.x, 0, l.w - 1.001f),
            ty = bound(y + v.y, 0, l.h - 1.001f);
      int left = int(tx), top = int(ty), j = top * l.w + left;
      float fx = tx - left, fy = ty - top;
      float sampled =
          interp(interp(e.b[j].gray, e.b[j + 1].gray, fx),
                 interp(e.b[j + l.w].gray, e.b[j + l.w + 1].gray, fx), fy);
      float weight = 1.f / fmaxf(1.f, fabsf((sampled - e.a[i].gray) * 255.f));
      sx += v.x * weight;
      sy += v.y * weight;
      sw += weight;
    }
  }
  e.dense[i] = sw > 0 ? make_float2(sx / sw, sy / sw) : make_float2(0, 0);
}

#include <cuda_fp16.h>
struct History {
  unsigned *colors;
  float2 *flow, *filtered_x;
  int initialized;
};
__device__ float channel(unsigned v, int c) {
  return float((v >> (8 * c)) & 255u) / 255.f;
}
__device__ float quantized(float v) {
  return floorf(bound(v, 0, 1) * 255.f + .5f) / 255.f;
}
extern "C" __global__ void prepare_low(Layer l, const unsigned *upper,
                                       const unsigned *lower, int width,
                                       int bgra) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= l.w * l.h)
    return;
  int x = (i % l.w - (l.w - width) / 2) % width;
  if (x < 0)
    x += width;
  int eye = blockIdx.y;
  unsigned c = (eye ? lower : upper)[(i / l.w) * width + x];
  float y = quantized(channel(c, bgra ? 2 : 0) * .299072265625f +
                      channel(c, 1) * .5869140625f +
                      channel(c, bgra ? 0 : 2) * .114013671875f);
  l.pixels[eye * l.w * l.h + i] = {y, quantized(channel(c, 3)),
                                   roundf(y * 255.f)};
}
extern "C" __global__ void downsample(Layer dst, Layer src) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dst.w * dst.h)
    return;
  int eye = blockIdx.y;
  double x = (double(i % dst.w) + .5) * src.w / dst.w - .5,
         y = (double(i / dst.w) + .5) * src.h / dst.h - .5;
  int left = int(x), top = int(y);
  const Pixel *s = src.pixels + eye * src.w * src.h + top * src.w + left;
  float fx = float(x - left), fy = float(y - top);
  float gray =
      quantized(interp(interp(s[0].gray, s[1].gray, fx),
                       interp(s[src.w].gray, s[src.w + 1].gray, fx), fy));
  float mask =
      quantized(interp(interp(s[0].mask, s[1].mask, fx),
                       interp(s[src.w].mask, s[src.w + 1].mask, fx), fy));
  dst.pixels[eye * dst.w * dst.h + i] = {gray, mask, roundf(gray * 255.f)};
}
__device__ float half_round(float x) {
  return __half2float(__float2half_rn(x));
}
__device__ float motion(unsigned a, unsigned b, int bgra) {
  float dr = fabsf(half_round(half_round(channel(a, bgra ? 2 : 0)) -
                              half_round(channel(b, bgra ? 2 : 0))));
  float dg =
      fabsf(half_round(half_round(channel(a, 1)) - half_round(channel(b, 1))));
  float db = fabsf(half_round(half_round(channel(a, bgra ? 0 : 2)) -
                              half_round(channel(b, bgra ? 0 : 2))));
  return half_round(half_round(dr + dg) + db);
}
extern "C" __global__ void filter_time(Layer l, History h,
                                       const unsigned *upper,
                                       const unsigned *lower, int width,
                                       int bgra) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, n = l.w * l.h;
  if (i >= n)
    return;
  int x = (i % l.w - (l.w - width) / 2) % width, y = i / l.w;
  if (x < 0)
    x += width;
  unsigned a = upper[y * width + x], b = lower[y * width + x];
  float alpha = 1;
  if (h.initialized) {
    float m = fminf(1.f, fmaxf(motion(a, h.colors[i], bgra),
                               motion(b, h.colors[n + i], bgra)) *
                             .6375f);
    alpha = bound(1 - m * 4, .1f, y < l.h * .25f || y > l.h * .75f ? .5f : .8f);
  }
  for (int eye = 0; eye < 2; ++eye) {
    int j = eye * n + i;
    float2 v = l.dense[j];
    if (h.initialized) {
      float2 prev = h.flow[j];
      v = make_float2(interp(prev.x, v.x, alpha), interp(prev.y, v.y, alpha));
    }
    h.flow[j] = v;
  }
  h.colors[i] = a;
  h.colors[n + i] = b;
}
extern "C" __global__ void filter_x(Layer l, History h, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * l.h)
    return;
  int y = i / width, x = i % width, n = l.h * l.w;
  float2 v = make_float2(0, 0);
  for (int k = -2; k <= 2; ++k) {
    int sx = (x + k + width) % width;
    int j = y * l.w + sx + (l.w - width) / 2;
    float2 a = h.flow[j], b = h.flow[j + n];
    v.x += (a.x - b.x) * .5f;
    v.y += (a.y - b.y) * .5f;
  }
  h.filtered_x[i] = make_float2(v.x * .2f, v.y * .2f);
}
extern "C" __global__ void filter_y(Layer l, History h, int width,
                                    float2 *grid) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * l.h)
    return;
  float2 v = make_float2(0, 0);
  for (int k = -2; k <= 2; ++k) {
    int sy = abs(i / width + k);
    if (sy >= l.h)
      sy = 2 * l.h - 1 - sy;
    float2 a = h.filtered_x[sy * width + i % width];
    v.x += a.x;
    v.y += a.y;
  }
  grid[i] = make_float2(v.x * .2f, v.y * .2f);
}
