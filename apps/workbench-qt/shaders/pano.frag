#version 440

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform PanoUniforms {
    vec4 u_cam;     // x: yaw_rad, y: pitch_rad, z: roll_rad, w: fov_rad
    vec4 u_view;    // x: aspect, y: mode (0=persp/gen_persp,1=equidist,2=stereo,3=equirect,4=seam,5=fisheye,6=minimap), z: ab_split (<0 off), w: flip_y
    vec4 u_color;   // x: exposure (-2..2), y: contrast (-0.5..0.5), z: saturation (-0.5..0.5), w: temp (-1..1)
    vec4 u_flags;   // x: dlog_lut (0/1), y: show_roi (0/1), z: source_kind (0=eq,1=seam,2=fisheye), w: has_frame (0/1)
    vec4 u_texSize; // x: tex_w, y: tex_h, z: 1.0/tex_w, w: 1.0/tex_h
    vec4 u_lens;    // x: eyez (0..1 spherical offset anti-stretch), y: roi_aspect, zw: reserved
};

layout(binding = 1) uniform sampler2D u_tex;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

// 5-tap Jimenez hardware-bilinear Catmull-Rom bicubic filter:
// leverages QRhiSampler::Linear + Repeat (U) / ClampToEdge (V) to achieve crisp negative-lobe
// bicubic sharpness across zoomed rectilinear views with zero 360° wrap seam artifacts.
vec3 sampleEquirect(float lon, float lat) {
    float u = fract(lon / TWO_PI + 0.5);
    float v = clamp(0.5 - lat / PI, 0.0005, 0.9995);

    vec2 texSize = u_texSize.xy;
    if (texSize.x < 8.0 || texSize.y < 8.0) {
        return texture(u_tex, vec2(u, v)).rgb;
    }
    vec2 invTexSize = u_texSize.zw;
    vec2 samplePos = vec2(u, v) * texSize;
    vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
    vec2 f = samplePos - texPos1;

    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);

    vec2 w12 = w1 + w2;
    vec2 offset12 = w2 / w12;

    vec2 texPos0 = (texPos1 - 1.0) * invTexSize;
    vec2 texPos3 = (texPos1 + 2.0) * invTexSize;
    vec2 texPos12 = (texPos1 + offset12) * invTexSize;

    float k0 = w12.x * w0.y;
    float k1 = w0.x  * w12.y;
    float k2 = w12.x * w12.y;
    float k3 = w3.x  * w12.y;
    float k4 = w12.x * w3.y;
    float norm = 1.0 / (k0 + k1 + k2 + k3 + k4);

    vec3 col = (texture(u_tex, vec2(texPos12.x, texPos0.y)).rgb * k0
              + texture(u_tex, vec2(texPos0.x,  texPos12.y)).rgb * k1
              + texture(u_tex, vec2(texPos12.x, texPos12.y)).rgb * k2
              + texture(u_tex, vec2(texPos3.x,  texPos12.y)).rgb * k3
              + texture(u_tex, vec2(texPos12.x, texPos3.y)).rgb * k4) * norm;
    return clamp(col, 0.0, 1.0);
}

vec3 applyGrade(vec3 c, bool isRawSide) {
    c = clamp(c, 0.0, 1.0);
    if (isRawSide) {
        return c;
    }
    if (u_flags.x > 0.5) {
        // Filmic DJI D-Log M -> Rec.709 log-pedestal toe + smooth shoulder & chroma restoration
        vec3 x = clamp((c - 0.065) / 0.935, 0.0, 1.0);
        vec3 toe = x * x * (3.0 - 2.0 * x);
        c = mix(x, toe, 0.42);
        c = pow(c, vec3(0.90));
        float l0 = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c = clamp(mix(vec3(l0), c, 1.22), 0.0, 1.0);
    }
    if (abs(u_color.x) > 1e-4) {
        vec3 lin = pow(max(c, vec3(0.0)), vec3(2.2)) * exp2(u_color.x);
        if (u_color.x > 0.0) {
            // Smooth highlight shoulder roll-off to preserve sky/cloud gradations
            vec3 over = max(lin - vec3(0.75), vec3(0.0));
            lin = min(lin, vec3(0.75)) + over / (1.0 + over * 0.85);
        }
        c = pow(clamp(lin, 0.0, 1.0), vec3(1.0 / 2.2));
    }
    if (abs(u_color.y) > 1e-4) {
        c = (c - 0.5) * (1.0 + u_color.y) + 0.5;
    }
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(luma), c, 1.0 + u_color.z);
    if (abs(u_color.w) > 1e-4) {
        c.r += u_color.w * 0.065;
        c.g += u_color.w * 0.012;
        c.b -= u_color.w * 0.065;
    }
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
    float halfFovRoi = clamp(u_cam.w, radians(10.0), radians(175.0)) * 0.5;
    float ezRoi = clamp(u_lens.x, 0.0, 1.0);
    float roiAspect = u_lens.y > 0.1 ? u_lens.y : max(0.2, u_view.x);
    float scaleYRoi = sin(halfFovRoi) / max(1e-5, cos(halfFovRoi) + ezRoi);
    float pxRoi = roiAspect * scaleYRoi;
    float r2Roi = pxRoi * pxRoi;
    float sRoi = (ezRoi + sqrt(max(0.0, 1.0 + r2Roi * (1.0 - ezRoi * ezRoi)))) / (1.0 + r2Roi);
    float hfovRad = 2.0 * atan(sRoi * pxRoi, sRoi - ezRoi);
    float bw = clamp(hfovRad / TWO_PI, 0.06, 0.96);
    float bh = clamp(u_cam.w / PI, 0.08, 0.92);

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
        // General Perspective (eyez == 0: Rectilinear, eyez in (0,1]: Spherical Offset Anti-Stretch, aligned with ReframeCamera::camera_ray)
        float ez = clamp(u_lens.x, 0.0, 1.0);
        if (ez <= 1e-6) {
            float tanY = tan(min(halfFov, radians(78.0)));
            dCam = normalize(vec3(ndc_x * tanY * aspect, ndc_y * tanY, 1.0));
        } else {
            float scaleY = sin(halfFov) / max(1e-5, cos(halfFov) + ez);
            float px = ndc_x * aspect * scaleY;
            float py = ndc_y * scaleY;
            float r2 = px * px + py * py;
            float disc = max(0.0, 1.0 + r2 * (1.0 - ez * ez));
            float s = (ez + sqrt(disc)) / (1.0 + r2);
            dCam = normalize(vec3(s * px, s * py, s - ez));
        }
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
