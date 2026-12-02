#include <metal_stdlib>
using namespace metal;

struct WarpVertex {
    float4 position [[position]];
    float2 uv;
};

// Use the same diagonal and vertex order for both eyes. The rasterizer rounds
// interpolated UVs before the flow and image samplers quantize their positions.
vertex WarpVertex pisWarpVertex(uint index [[vertex_id]]) {
    constexpr float2 corners[] = {
        float2(1, 1), float2(0, 1), float2(0, 0),
        float2(1, 1), float2(0, 0), float2(1, 0),
    };
    float2 uv = corners[index];
    return {float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), uv};
}

struct WarpEyes {
    float4 upper [[color(0)]];
    float4 lower [[color(1)]];
};

constexpr sampler warpSampler(coord::normalized, address::clamp_to_edge, filter::linear);

float4 warpPixel(texture2d<float> eye, float2 size, float x, float y) {
    if (y < 0 || y >= size.y) return 0;
    x += x < 0 ? size.x : 0;
    x -= x >= size.x ? size.x : 0;
    return eye.sample(warpSampler, float2(x / size.x, y / size.y));
}

fragment WarpEyes pisWarp(WarpVertex pixel [[stage_in]],
                           constant float2& scale [[buffer(0)]],
                           texture2d<float> grid [[texture(0)]],
                           texture2d<float> upper [[texture(1)]],
                           texture2d<float> lower [[texture(2)]]) {
    float2 uv = pixel.uv;
    float2 flow = grid.sample(warpSampler, uv).xy;
    float2 upperFlow = -scale.y * flow;
    float2 lowerFlow = scale.x * flow;
    float2 a(upper.get_width(), upper.get_height());
    float2 b(lower.get_width(), lower.get_height());
    float upperX = a.x * uv.x + upperFlow.x * uv.y;
    float upperY = (a.y + upperFlow.y) * uv.y;
    float lowerX = b.x * uv.x + lowerFlow.x * (1 - uv.y);
    float lowerY = b.y * uv.y + lowerFlow.y * (1 - uv.y);
    return {warpPixel(upper, a, upperX, upperY), warpPixel(lower, b, lowerX, lowerY)};
}

kernel void pisAiWarpThresholds(texture2d<float, access::read> upper [[texture(0)]],
                                texture2d<float, access::read> lower [[texture(1)]],
                                device float* thresholds [[buffer(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint x = gid.x;
    uint width = upper.get_width();
    if (gid.y != 0 || x >= width) return;
    int height = int(upper.get_height());
    int first = 0;
    for (int y = height - 1; y >= 0; --y) {
        if (lower.read(uint2(x, y)).a < 0.5f) {
            first = y + 1;
            break;
        }
    }
    int last = height - 1;
    for (int y = 0; y < height; ++y) {
        if (upper.read(uint2(x, y)).a < 0.5f) {
            last = max(y - 1, 0);
            break;
        }
    }
    float minimum = float(width) * as_type<float>(0x3bc00001u);
    float overlap = float(last - first);
    float margin = (overlap - minimum) * 0.5f;
    float h = float(height) + 1e-6f;
    float a = margin / (1.0f - (float(last) - margin) / h) + 1e-6f;
    float b = (h * margin) / (float(first) + margin) + 1e-6f;
    thresholds[x] = overlap < minimum ? 0.0f : min(float(height), min(a, b));
}

float4 aiWarpPixel(texture2d<float> eye, float2 size, float x, float y) {
    if (y < 0 || y > size.y) return 0;
    x += x > size.x ? 1 - size.x : 0;
    return eye.sample(warpSampler, float2(x, clamp(y, 0.0f, size.y)) / size);
}

fragment WarpEyes pisAiWarp(WarpVertex pixel [[stage_in]],
                            constant float2& scale [[buffer(0)]],
                            device const float* thresholds [[buffer(1)]],
                            texture2d<float> grid [[texture(0)]],
                            texture2d<float> upper [[texture(1)]],
                            texture2d<float> lower [[texture(2)]]) {
    float2 uv = pixel.uv;
    float2 flow = grid.sample(warpSampler, uv).xy * scale;
    float limit = thresholds[uint(pixel.position.x)];
    float2 a(upper.get_width(), upper.get_height());
    float2 b(lower.get_width(), lower.get_height());
    float upperX = a.x * uv.x + (-flow.x) * uv.y;
    float upperY = (a.y + min(-flow.y, limit)) * uv.y;
    float lowerX = b.x * uv.x + flow.x * (1 - uv.y);
    float lowerY = b.y * uv.y + max(flow.y, -limit) * (1 - uv.y);
    return {aiWarpPixel(upper, a, upperX, upperY), aiWarpPixel(lower, b, lowerX, lowerY)};
}

constant float lowWeights[25]={
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .035064697265625f,.06829833984375f,.0853271484375f,.06829833984375f,.035064697265625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f};

fragment WarpEyes pisLowResize(WarpVertex pixel [[stage_in]],
                               texture2d<half> upper [[texture(0)]],
                               texture2d<half> lower [[texture(1)]]) {
    return {float4(upper.sample(warpSampler, pixel.uv)), float4(lower.sample(warpSampler, pixel.uv))};
}

float4 lowGaussian(texture2d<float> eye, float2 uv) {
    float2 size(eye.get_width(), eye.get_height());
    float3 color = 0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            float2 sampleUV = uv + float2(x, y) / size;
            color += eye.sample(warpSampler, sampleUV).rgb * lowWeights[(y + 2) * 5 + x + 2];
        }
    }
    return float4(color, eye.sample(warpSampler, uv).a);
}

fragment WarpEyes pisLowGaussian(WarpVertex pixel [[stage_in]],
                                 texture2d<float> upper [[texture(0)]],
                                 texture2d<float> lower [[texture(1)]]) {
    return {lowGaussian(upper, pixel.uv), lowGaussian(lower, pixel.uv)};
}
