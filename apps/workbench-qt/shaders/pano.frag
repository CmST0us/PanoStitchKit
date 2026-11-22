#version 440

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform PanoUniforms {
    vec4 u_cam;    // x: yaw_rad, y: pitch_rad, z: roll_rad, w: fov_rad
    vec4 u_view;   // x: aspect, y: mode (0=persp,1=equidist,2=stereo,3=equirect,4=seam,5=fisheye,6=minimap), z: ab_split (<0 off), w: flip_y
    vec4 u_color;  // x: exposure (-2..2), y: contrast (-0.5..0.5), z: saturation (-0.5..0.5), w: temp (-1..1)
    vec4 u_flags;  // x: dlog_lut (0/1), y: show_roi (0/1), z: source_kind (0=eq,1=seam,2=fisheye), w: has_frame (0/1)
};

layout(binding = 1) uniform sampler2D u_tex;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

vec3 sampleEquirect(float lon, float lat) {
    float u = fract(lon / TWO_PI + 0.5);
    float v = clamp(0.5 - lat / PI, 0.001, 0.999);
    return texture(u_tex, vec2(u, v)).rgb;
}

vec3 applyGrade(vec3 c, bool isRawSide) {
    if (isRawSide) {
        return clamp(c, 0.0, 1.0);
    }
    if (u_flags.x > 0.5) {
        // Subtle D-Log M -> Rec.709 S-curve + saturation lift for preview
        c = pow(clamp(c, 0.0, 1.0), vec3(0.92));
        c = clamp((c - 0.5) * 1.12 + 0.5, 0.0, 1.0);
        float l0 = dot(c, vec3(0.299, 0.587, 0.114));
        c = mix(vec3(l0), c, 1.14);
    }
    c *= exp2(u_color.x * 0.65);
    c = (c - 0.5) * (1.0 + u_color.y) + 0.5;
    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(luma), c, 1.0 + u_color.z);
    c.r += u_color.w * 0.06;
    c.b -= u_color.w * 0.06;
    return clamp(c, 0.0, 1.0);
}

vec3 overlayRoiBox(vec3 rgb, vec2 uv, float borderPx) {
    float cp = cos(u_cam.y), sp = sin(u_cam.y);
    float cyaw = cos(u_cam.x), syaw = sin(u_cam.x);
    vec3 fwd = vec3(syaw * cp, -sp, cyaw * cp);
    float lon = atan(fwd.x, fwd.z);
    float lat = asin(clamp(-fwd.y, -1.0, 1.0));
    float cx = fract(lon / TWO_PI + 0.5);
    float cy = clamp(0.5 - lat / PI, 0.05, 0.95);
    float fovDeg = degrees(u_cam.w);
    float bw = clamp((fovDeg / 360.0) * max(1.0, u_view.x), 0.10, 0.94);
    float bh = clamp(fovDeg / 180.0, 0.10, 0.92);

    float dx = abs(uv.x - cx);
    dx = min(dx, 1.0 - dx);
    float dy = abs(uv.y - cy);

    float hx = bw * 0.5;
    float hy = bh * 0.5;
    bool inside = (dx <= hx && dy <= hy);
    bool onEdge = inside && (dx >= hx - borderPx * 0.5 || dy >= hy - borderPx);

    if (onEdge) {
        return vec3(0.984, 0.749, 0.141); // amber #fbbf24
    }
    if (inside) {
        return mix(rgb, vec3(0.984, 0.749, 0.141), 0.16);
    }
    return rgb;
}

void main() {
    if (u_flags.w < 0.5) {
        fragColor = vec4(0.031, 0.035, 0.047, 1.0);
        return;
    }

    vec2 uv = v_uv;
    int mode = int(u_view.y + 0.5);
    int srcKind = int(u_flags.z + 0.5);

    // Mode 6: 360 Minimap (equirectangular + live amber FOV rectangle)
    if (mode == 6) {
        vec3 col = texture(u_tex, uv).rgb;
        col = overlayRoiBox(col, uv, 0.028);
        fragColor = vec4(col, 1.0);
        return;
    }

    // Mode 5: Raw Dual-Fisheye texture from Rust
    if (mode == 5) {
        vec3 col = texture(u_tex, uv).rgb;
        fragColor = vec4(col, 1.0);
        return;
    }

    // Mode 3: Equirectangular (+ optional ROI box) | Mode 4: Seam Inspect
    if (mode == 3 || mode == 4) {
        vec3 col = texture(u_tex, uv).rgb;
        if (mode == 4 && srcKind != 1) {
            float dSeam = min(abs(uv.x - 0.25), abs(uv.x - 0.75));
            if (dSeam < 0.024) {
                float a = (1.0 - dSeam / 0.024) * 0.50;
                col = mix(col, vec3(0.22, 0.74, 0.97), a);
            }
        }
        if (mode == 3 && u_flags.y > 0.5) {
            col = overlayRoiBox(col, uv, 0.010);
        }
        bool isRawA = (u_view.z >= 0.0 && uv.x < u_view.z);
        fragColor = vec4(applyGrade(col, isRawA), 1.0);
        return;
    }

    // Modes 0 (Perspective), 1 (Equidistant), 2 (Stereographic / Tiny Planet)
    // Exact camera ray & rotation conventions aligned with `crates/contracts/src/reframe.rs`
    bool isRawA = (u_view.z >= 0.0 && uv.x < u_view.z);
    float yaw = u_cam.x;
    float pitch = u_cam.y;
    float roll = u_cam.z;
    float halfFov = clamp(u_cam.w, radians(10.0), radians(175.0)) * 0.5;
    float aspect = max(0.2, u_view.x);

    // ndc_x in [-1, 1] (+X right), ndc_y in [-1, 1] (+Y down, image row order)
    float ndc_x = uv.x * 2.0 - 1.0;
    float ndc_y = uv.y * 2.0 - 1.0;

    vec3 dCam;
    if (mode == 1) {
        // Equidistant fisheye
        float px = ndc_x * aspect;
        float py = ndc_y;
        float r = length(vec2(px, py));
        float theta = r * halfFov;
        if (r > 1e-6) {
            dCam = vec3(sin(theta) * px / r, sin(theta) * py / r, cos(theta));
        } else {
            dCam = vec3(0.0, 0.0, 1.0);
        }
    } else if (mode == 2) {
        // Stereographic / Tiny Planet
        float scale = tan(halfFov * 0.5);
        float px = ndc_x * aspect * scale;
        float py = ndc_y * scale;
        float r2 = px * px + py * py;
        float denom = 1.0 + r2;
        dCam = vec3(2.0 * px / denom, 2.0 * py / denom, (1.0 - r2) / denom);
    } else {
        // Perspective (rectilinear)
        float tanY = tan(min(halfFov, radians(78.0)));
        dCam = normalize(vec3(ndc_x * tanY * aspect, ndc_y * tanY, 1.0));
    }

    // R_view = R_yaw * R_pitch * R_roll (matches ReframeCamera::view_rotation)
    float cr = cos(roll), sr = sin(roll);
    vec3 d1 = vec3(cr * dCam.x - sr * dCam.y,
                   sr * dCam.x + cr * dCam.y,
                   dCam.z);

    float cp = cos(pitch), sp = sin(pitch);
    vec3 d2 = vec3(d1.x,
                   cp * d1.y - sp * d1.z,
                   sp * d1.y + cp * d1.z);

    float cy = cos(yaw), sy = sin(yaw);
    vec3 d3 = vec3(cy * d2.x + sy * d2.z,
                   d2.y,
                   -sy * d2.x + cy * d2.z);

    float lon = atan(d3.x, d3.z);
    float lat = asin(clamp(-d3.y, -1.0, 1.0));
    vec3 col = sampleEquirect(lon, lat);
    fragColor = vec4(applyGrade(col, isRawA), 1.0);
}
