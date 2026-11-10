#version 310 es
precision highp float;
precision highp sampler2D;
in vec2 v_master_uv;
in vec2 v_slave_uv;
layout(location = 0) out vec4 out_upper;
layout(location = 1) out vec4 out_lower;
uniform highp sampler2D master_texture;
uniform highp sampler2D slave_texture;
uniform highp sampler2D master_mask;
uniform highp sampler2D slave_mask;

bool validUv(vec2 uv) {
    return !any(isinf(uv)) && !any(isnan(uv)) &&
           all(greaterThanEqual(uv, vec2(0.0))) &&
           all(lessThanEqual(uv, vec2(1.0)));
}

void main() {
    out_upper = vec4(0.0);
    out_lower = vec4(0.0);
    if (validUv(v_slave_uv)) {
        vec4 raw = texture(slave_texture, v_slave_uv);
        float alpha = texture(slave_mask, v_slave_uv).r;
        out_upper = vec4(raw.rgb, alpha);
    }
    if (validUv(v_master_uv)) {
        vec4 raw = texture(master_texture, v_master_uv);
        float alpha = texture(master_mask, v_master_uv).r;
        out_lower = vec4(raw.rgb, alpha);
    }
}
