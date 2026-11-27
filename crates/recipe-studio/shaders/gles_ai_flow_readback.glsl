#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 64) in;

// 把一张通道分块的张量拷进 SSBO 供主机映射读回。
//
// **不走 framebuffer + glReadPixels**：`RGBA32F` 在 GL ES 3.1 里不是 color-renderable
// 格式，挂到 FBO 上会 incomplete。SSBO 这条路没有那个限制，而且少一次格式转换。

layout(rgba32f, binding = 0) readonly uniform highp image2D src;
layout(std430, binding = 1) writeonly buffer Destination { vec4 destination[]; };

uniform ivec2 size;
uniform int blocks;

void main() {
    uint index = gl_GlobalInvocationID.x;
    uint plane = uint(size.x) * uint(size.y);
    if (index >= plane) { return; }
    ivec2 at = ivec2(int(index % uint(size.x)), int(index / uint(size.x)));
    for (int block_index = 0; block_index < blocks; ++block_index) {
        // 与纹理一致的行主序分块布局：第 y 行先放 block0 的 width 个 texel，再放
        // block1 的。主机侧按同一套下标解释。
        uint row = index / uint(size.x);
        uint column = index % uint(size.x);
        destination[row * uint(size.x) * uint(blocks) + uint(block_index) * uint(size.x) + column] =
            imageLoad(src, ivec2(at.x + block_index * size.x, at.y));
    }
}
