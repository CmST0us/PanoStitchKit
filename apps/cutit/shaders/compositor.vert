#version 440

layout(location = 0) out vec2 v_uv;

layout(std140, binding = 0) uniform CompositorUniforms {
    vec4 u_cam;      // yaw_rad, pitch_rad, roll_rad, fov_rad
    vec4 u_view;     // aspect, mode (0..6=pano, 7=flat2D), ab_split (<0 off), flip_y
    vec4 u_color;    // exposure (-2..2), contrast (-0.5..0.5), saturation (-0.5..0.5), temp (-1..1)
    vec4 u_flags;    // dlog_lut, show_roi, source_kind, has_frame
    vec4 u_texSize;  // tex_w, tex_h, 1/tex_w, 1/tex_h
    vec4 u_xform;    // posX (-1..1), posY (-1..1), scaleX, scaleY
    vec4 u_xform2;   // rotRad, opacity (0..1), blendMode, texAspect
    vec4 u_mask;     // maskType (0..7), sizeX, sizeY, feather
    vec4 u_mask2;    // centerX, centerY, rotRad, invert (0/1)
    vec4 u_fx;       // blur (0..1), vignette (0..1), grain (0..1), timeSeed
    vec4 u_bg;       // bgR, bgG, bgB, bgBlurMode (0=solid, 1=blur)
    vec4 u_ovRect;   // overlay cx, cy, halfW, halfH
    vec4 u_ovStyle;  // overlay opacity, cornerRadius, rotRad, hasOverlay (0/1)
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
