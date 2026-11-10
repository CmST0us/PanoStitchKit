#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform highp image2D dst;
uniform highp sampler2D src;
uniform vec3 row0;
uniform vec3 row1;
uniform vec3 row2;
uniform uvec2 output_size;

bool allFinite(vec3 v) {
    return !any(isinf(v)) && !any(isnan(v));
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= output_size.x || gid.y >= output_size.y) {
        return;
    }
    // Exact constants from global_rotation_fragment.air.ll. Rounded mathematical
    // pi is one ULP higher. These constants alone do not align driver trig or
    // raster coordinates; the remaining longitude seam difference is tracked.
    float pi = uintBitsToFloat(0x40490fdau);
    float two_pi = uintBitsToFloat(0x40c90fdau);
    float u = (float(gid.x) + 0.5) / float(output_size.x);
    float longitude = two_pi - u * two_pi;
    float raster_v = 1.0 - (float(gid.y) + 0.5) / float(output_size.y);
    float half_width = float(output_size.x) * 0.5;
    float adjusted_v =
        (((half_width - float(output_size.y)) * 0.5) +
         float(output_size.y) * raster_v) / half_width;
    float theta = adjusted_v * pi;
    float sin_theta = sin(theta);
    vec3 direction = vec3(cos(longitude) * sin_theta,
                          sin(longitude) * sin_theta,
                          cos(theta));
    vec3 rotated = vec3(dot(row0, direction),
                        dot(row1, direction),
                        dot(row2, direction));
    float length_squared = dot(rotated, rotated);
    if (!(length_squared > 0.0) || !allFinite(rotated)) {
        imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    rotated *= inversesqrt(length_squared);
    float angle = atan(rotated.y, rotated.x);
    float shifted = angle + pi;
    float wrapped = shifted;
    if (shifted < 0.0) {
        wrapped = angle + uintBitsToFloat(0x4116cbe4u);
    } else if (shifted > two_pi) {
        wrapped = angle - pi;
    }
    vec2 source_uv = vec2(wrapped * uintBitsToFloat(0x3e22f984u),
                          acos(clamp(rotated.z, -1.0, 1.0)) *
                          uintBitsToFloat(0x3ea2f984u));
    if (any(isinf(source_uv)) || any(isnan(source_uv)) ||
        any(lessThan(source_uv, vec2(0.0))) ||
        any(greaterThan(source_uv, vec2(1.0)))) {
        imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    imageStore(dst, ivec2(gid), texture(src, source_uv));
}
