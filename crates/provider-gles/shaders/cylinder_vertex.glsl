#version 310 es
precision highp float;
layout(location = 0) in vec4 in_position;
layout(location = 1) in vec2 in_master_uv;
layout(location = 2) in vec2 in_slave_uv;
layout(location = 3) in vec2 in_model_uv;
out vec2 v_master_uv;
out vec2 v_slave_uv;
out vec2 v_model_uv;
void main() {
    v_master_uv = in_master_uv;
    v_slave_uv = in_slave_uv;
    v_model_uv = in_model_uv;
    // 纵向翻一下，让光栅化直接写成自上而下——理由见 `pano_rect.cpp` 里同一处
    // 的那一段（D-8）。model_uv 是顶点属性，不跟着翻，所以分支边界不变。
    gl_Position = vec4(in_position.x, -in_position.y, in_position.zw);
}
