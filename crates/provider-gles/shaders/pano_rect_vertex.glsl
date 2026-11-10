#version 310 es
precision highp float;
layout(location = 0) in vec4 in_position;
layout(location = 1) in vec2 in_master_uv;
layout(location = 2) in vec2 in_slave_uv;
out vec2 v_master_uv;
out vec2 v_slave_uv;
void main() {
    v_master_uv = in_master_uv;
    v_slave_uv = in_slave_uv;
    // **纵向翻一下，让光栅化直接写成自上而下。**
    //
    // GL 的 framebuffer 首行在底部，所以不翻的话这张纹理是自下而上的，而
    // host / Metal / 上传出来的纹理都是自上而下——`ImageDescriptor` 里没有表达
    // 行序的字段，于是同一个 `ImageSurface` 在两个域上含义不同（D-8）。便利入口
    // 读回时翻一次就看不出来，但 `ComputeProviding` 交出去的是**纹理本身**：
    // 混合域的计划上（GLES 光栅 → host AI → GLES 柱面）下一步会把它读反。
    // 板子上实测：与旧实现的 PSNR 15.7 dB（同一条链压到 host 上是 32.6 dB）。
    gl_Position = vec4(in_position.x, -in_position.y, in_position.zw);
}
