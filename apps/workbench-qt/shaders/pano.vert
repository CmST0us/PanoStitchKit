#version 440

layout(location = 0) out vec2 v_uv;

layout(std140, binding = 0) uniform PanoUniforms {
    vec4 u_cam;     // yaw_rad, pitch_rad, roll_rad, fov_rad
    vec4 u_view;    // aspect, mode, ab_split, flip_y
    vec4 u_color;   // exposure, contrast, saturation, temp_shift
    vec4 u_flags;   // dlog_lut, show_roi_box, source_kind, has_frame
    vec4 u_texSize; // tex_w, tex_h, 1/tex_w, 1/tex_h
    vec4 u_lens;    // eyez (0..1), roi_aspect, reserved, reserved
};

void main() {
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    v_uv = pos;
    vec2 ndc = pos * 2.0 - 1.0;
    if (u_view.w > 0.5) {
        v_uv.y = 1.0 - v_uv.y;
    }
    gl_Position = vec4(ndc, 0.0, 1.0);
}
