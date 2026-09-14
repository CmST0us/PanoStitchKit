// Included as an adjacent literal in the Metal compensation library.
R"MSL(

float4 statPixel(uchar4 p, uint red, device const float *norm) {
    return float4(norm[p[red]], norm[p.g], norm[p[2 - red]], norm[p.a]);
}
float y709(float4 p) { return fma(p.b, .0722f, fma(p.g, .7152f, p.r * .2126f)); }
float3 statYcc(float4 p) {
    float y = fma(p.b, .114f, fma(p.g, .587f, p.r * .299f));
    return float3(y, fma(p.r - y, .713f, .5f), fma(p.b - y, .564f, .5f));
}
kernel void statHistogram(constant P &p [[buffer(0)]], device const uchar4 *a [[buffer(1)]],
                          device const uchar4 *b [[buffer(2)]],
                          device const float *norm [[buffer(3)]], device int *counts [[buffer(4)]],
                          device int *hist [[buffer(5)]], device float4 *gray [[buffer(6)]],
                          device uchar4 *mask [[buffer(7)]], uint x [[thread_position_in_grid]]) {
    if (x >= p.w)
        return;
    int ca = 0, cb = 0, matches = 0, h = int(p.h);
    float alpha = float(half(.99f));
    for (int y = 0; y < h; ++y) {
        ca += norm[a[y * p.w + x].a] > alpha;
        cb += norm[b[y * p.w + x].a] > alpha;
    }
    counts[x] = ca;
    counts[p.w + x] = cb;
    bool restricted = h - cb < ca - h / 10;
    int lo = clamp(restricted ? h - cb : 0, 0, h), hi = clamp(restricted ? ca : h, lo, h);
    float factor = float(half(
        clamp(1.0f - precise::divide(float(max(ca + cb - h, 0)), float(h)), 0.0f, .2f) * 5.0f));
    float threshold = float(
        half(fma(float(half(float(half(p.iw)) - float(half(p.ih)))), factor, float(half(p.ih)))));
    for (uint i = 0; i < 48; ++i)
        hist[x * 48 + i] = 0;
    float4 sums = 0;
    for (int y = 0; y < h; ++y) {
        uint at = y * p.w + x;
        mask[at] = 0;
        float4 left = statPixel(a[at], p.red, norm), right = statPixel(b[at], p.red, norm);
        bool va = y >= lo && y < hi && !(left.a < alpha),
             vb = y >= lo && y < hi && !(right.a < alpha);
        float ya = 0, yb = 0;
        if (va) {
            ya = y709(left);
            ++hist[x * 48 + clamp(int(fma(ya, 23.0f, .5f)), 0, 23)];
            sums.x += ya;
            sums.y += 1;
        }
        if (vb) {
            yb = y709(right);
            ++hist[x * 48 + 24 + clamp(int(fma(yb, 23.0f, .5f)), 0, 23)];
            sums.z += yb;
            sums.w += 1;
        }
        if (!(va && vb))
            continue;
        float3 delta = abs(float3(half3(left.rgb - right.rgb)));
        float diff = max(delta.r, max(delta.g, delta.b));
        bool reject = diff > threshold;
        if (!reject) {
            float high = float(half(max(ya, yb) + .00100040435791015625f));
            float low = float(half(min(ya, yb) + .00100040435791015625f));
            reject = float(half(precise::divide(high, low))) > 2.2f ||
                     float(half(precise::divide(diff, low))) > float(half(1.3f)) ||
                     float(half(precise::divide(diff, high))) > float(half(.3f));
        }
        mask[at] = uchar4(reject ? 0 : 255, reject ? 0 : 255, reject ? 0 : 255, 255);
        matches += !reject;
    }
    counts[2 * p.w + x] = matches;
    gray[x] = sums;
}
kernel void statColor(constant P &p [[buffer(0)]], device const uchar4 *a [[buffer(1)]],
                      device const uchar4 *b [[buffer(2)]], device const float *norm [[buffer(3)]],
                      device const uchar4 *mask [[buffer(4)]], device const int *geom [[buffer(5)]],
                      device int *counts [[buffer(6)]], device float *sums [[buffer(7)]],
                      uint x [[thread_position_in_grid]]) {
    if (x >= p.w)
        return;
    int lo = int(p.h) - geom[p.w + x], hi = geom[x];
    bool accept =
        geom[3 * p.w + geom[2 * p.w + x]] && precise::divide(float(hi - lo), float(p.h)) > .95f;
    float3 accum[4] = {float3(0), float3(0), float3(0), float3(0)};
    int n[4] = {0, 0, 0, 0};
    for (int y = lo; y < hi; ++y) {
        uint at = y * p.w + x;
        if (!(norm[mask[at][p.red]] > .5f || accept))
            continue;
        float4 l = statPixel(a[at], p.red, norm), r = statPixel(b[at], p.red, norm);
        bool lv = !(l.a < float(half(.99f))), rv = !(r.a < float(half(.99f)));
        l.rgb *= float(lv);
        r.rgb *= float(rv);
        float3 lc = statYcc(l), rc = statYcc(r);
        if (lv && rv && y >= lo + 4 && y < hi - 4) {
            ++n[1];
            ++n[2];
            accum[1] = float3(half3(accum[1] + lc));
            accum[2] = float3(half3(accum[2] + rc));
        }
        if (lv) {
            ++n[0];
            accum[0] = float3(half3(accum[0] + lc));
        }
        if (rv) {
            ++n[3];
            accum[3] = float3(half3(accum[3] + rc));
        }
    }
    for (uint i = 0; i < 4; ++i) {
        uint at = i * p.w + x;
        counts[at] = n[i];
        sums[at] = accum[i].x;
        sums[4 * p.w + at] = accum[i].y;
        sums[8 * p.w + at] = accum[i].z;
    }
}
kernel void statEdge(constant P &p [[buffer(0)]], device const uchar4 *a [[buffer(1)]],
                     device const uchar4 *b [[buffer(2)]], device const float *norm [[buffer(3)]],
                     device const float4 *reciprocals [[buffer(4)]],
                     device int *counts [[buffer(5)]], device float *curves [[buffer(6)]],
                     device float *infos [[buffer(7)]], device int *bins [[buffer(8)]],
                     uint x [[thread_position_in_grid]]) {
    if (x >= p.w)
        return;
    int ca = 0, cb = 0, match = 0, h = int(p.h);
    float alpha = float(half(.99f));
    for (int y = 0; y < h; ++y) {
        uint at = y * p.w + x;
        float4 l = statPixel(a[at], p.red, norm), r = statPixel(b[at], p.red, norm);
        bool lv = l.a > alpha, rv = r.a > alpha;
        ca += lv;
        cb += rv;
        float3 delta = abs(float3(half3(l.rgb - r.rgb)));
        match += lv && rv && max(delta.r, max(delta.g, delta.b)) <= p.iw;
    }
    counts[x] = ca;
    counts[p.w + x] = cb;
    counts[2 * p.w + x] = match;
    int overlap = max(ca - h + cb, 0), start = h - cb, end = ca;
    float4 reciprocal = reciprocals[overlap];
    float missing = fma(-float(overlap), p.ih, 1.0f);
    for (uint eye = 0; eye < 2; ++eye) {
        int lo = start, hi = end, margin = int(ceil(float(h) * .05f));
        if (eye == 0 && missing > .3f)
            lo = clamp(start - margin, 0, h);
        else if (eye != 0 && missing > .3f)
            hi = clamp(end + margin, 0, h);
        if (missing > 1e-4f) {
            lo = clamp(start + 4, 0, h);
            hi = clamp(end - 4, 0, h);
        }
        float3 sums[8];
        int n[8];
        for (uint k = 0; k < 8; ++k) {
            sums[k] = 0;
            n[k] = 0;
        }
        int hist[16];
        for (uint k = 0; k < 16; ++k)
            hist[k] = 0;
        float luminance = 0;
        for (int y = lo; y < hi; ++y) {
            uint at = y * p.w + x;
            float4 rgb = statPixel(eye ? b[at] : a[at], p.red, norm);
            if (rgb.a < .99f)
                continue;
            float t =
                overlap > 1 ? clamp((float(y) - float(start)) * reciprocal.x, 0.0f, 1.0f) : 0.0f;
            if ((missing < .3f || (t > .1f && t < .9f)) && !(norm[a[at].a] > alpha))
                continue;
            float3 full = statYcc(rgb), color = float3(half3(full));
            bool regions[8] = {t < reciprocal.y,
                               t < .3f,
                               t >= .05f && t < .35f,
                               t >= .2f && t < .6f,
                               t >= .4f && t < .8f,
                               t >= .65f && t < .95f,
                               t >= .7f,
                               t >= 1.0f - reciprocal.y};
            for (uint k = 0; k < 8; ++k)
                if (regions[k]) {
                    ++n[k];
                    sums[k] = float3(half3(sums[k] + color));
                }
            if (t >= .3f && t < .7f) {
                luminance += color.x;
                ++hist[clamp(int(fma(full.x, 15.0f, .5f)), 0, 15)];
            }
        }
        float curve = luminance * 255.0f * reciprocal.z;
        curves[eye * 2 * p.w + x] = curve;
        curves[(eye * 2 + 1) * p.w + p.w - 1 - x] = curve;
        for (uint k = 0; k < 8; ++k) {
            for (uint c = 0; c < 3; ++c)
                infos[eye * 32 * 1920 + (c * 8 + k) * 1920 + x] = sums[k][c];
            infos[eye * 32 * 1920 + (24 + k) * 1920 + x] = float(n[k]);
        }
        for (uint k = 0; k < 16; ++k)
            bins[(eye * p.w + x) * 16 + k] = hist[k];
    }
}
)MSL"
