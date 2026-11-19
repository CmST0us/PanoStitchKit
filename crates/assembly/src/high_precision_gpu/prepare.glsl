// SPDX-License-Identifier: LicenseRef-Proprietary
#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=128) in;
uniform highp sampler2D source_image;
uniform int eye;
layout(std430, binding=0) writeonly buffer ModelInput { float values[]; };

// Eight model pixels span 40 x 4 pyramid pixels. The reflected 5 x 5
// Gaussian therefore needs an 83 x 11 source tile, including its halo.
shared uvec2 source_tile[83 * 11];
shared uvec2 horizontal[40 * 11];
shared uvec2 pyramid[40 * 4];

void main() {
    int lane = int(gl_LocalInvocationIndex);
    ivec2 origin = ivec2(gl_WorkGroupID.xy) * ivec2(80, 8) - 2;
    ivec2 last = textureSize(source_image, 0) - 1;
    // Each 16-bit lane holds one channel. The largest vertical sum including
    // the rounding bias is 255 * 256 + 128, so there is no carry between lanes.
    for (int i = lane; i < 83 * 11; i += 128) {
        ivec2 q = abs(origin + ivec2(i % 83, i / 83));
        q = min(q, 2 * last - q);
        uvec4 rgba = uvec4(roundEven(texelFetch(source_image, q, 0) * 255.0));
        source_tile[i] = rgba.rg | (rgba.ba << 16u);
    }
    barrier();
    for (int i = lane; i < 40 * 11; i += 128) {
        int k = (i / 40) * 83 + (i % 40) * 2;
        horizontal[i] = source_tile[k] + 4u * source_tile[k+1] +
            6u * source_tile[k+2] + 4u * source_tile[k+3] + source_tile[k+4];
    }
    barrier();
    for (int i = lane; i < 40 * 4; i += 128) {
        int k = (i / 40) * 80 + i % 40;
        uvec2 sum = horizontal[k] + 4u * horizontal[k+40] +
            6u * horizontal[k+80] + 4u * horizontal[k+120] + horizontal[k+160];
        // Preserve the RGBA8 pyramid's rounding before the area reduction.
        pyramid[i] = ((sum + 0x00800080u) >> 8u) & 0x00ff00ffu;
    }
    barrier();
    if (lane < 8) {
        uvec2 sum = uvec2(0);
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 5; ++x)
                sum += pyramid[y * 40 + lane * 5 + x];
        precise vec4 bytes = roundEven(vec4(uvec4(sum & 65535u, sum >> 16u)) * (1.0 / 20.0));
        precise vec3 color = fma(bytes.rgb, vec3(2.0 / 255.0), vec3(-1.0));
        int n = int(gl_WorkGroupID.y) * 768 + int(gl_WorkGroupID.x) * 8 + lane;
        for (int c = 0; c < 3; ++c) {
            values[n + (6 * eye + c) * 73728] = color[c];
            values[n + (6 * eye + 3 + c) * 73728] = bytes.a * (1.0 / 255.0);
        }
    }
}
