#version 440

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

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

layout(binding = 1) uniform sampler2D u_tex;
layout(binding = 2) uniform sampler2D u_overlayTex;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

// 5-tap Jimenez Catmull-Rom bicubic filter for razor-sharp 360° zoomed rectilinear views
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

vec3 applyGrade(vec3 c, bool isRawSide, vec2 uv) {
    c = clamp(c, 0.0, 1.0);
    if (isRawSide) {
        return c;
    }
    if (u_flags.x > 0.5) {
        // DJI D-Log M -> Rec.709 filmic toe + smooth highlight shoulder & chroma recovery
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
    // Vignette
    if (u_fx.y > 0.001) {
        vec2 d = (uv - 0.5) * vec2(max(1.0, u_view.x * 0.75), 1.0);
        float dist = length(d);
        float vig = smoothstep(0.32, 0.88, dist) * u_fx.y;
        c *= (1.0 - vig * 0.85);
    }
    // Film Grain
    if (u_fx.z > 0.001) {
        float n = fract(sin(dot(uv * 1024.0 + u_fx.w, vec2(12.9898, 78.233))) * 43758.5453);
        c += (n - 0.5) * u_fx.z * 0.16;
    }
    return clamp(c, 0.0, 1.0);
}

// OpenCut-style analytic SDF masks (0=None,1=Rect,2=Ellipse,3=Diamond,4=Heart,5=Star,6=Split,7=CinematicBars)
float evalMask(vec2 uv) {
    int mtype = int(u_mask.x + 0.5);
    if (mtype <= 0) return 1.0;

    float aspect = max(0.2, u_view.x);
    vec2 p = uv - vec2(u_mask2.x, u_mask2.y);
    p.x *= aspect;
    float c = cos(u_mask2.z), s = sin(u_mask2.z);
    p = vec2(c * p.x - s * p.y, s * p.x + c * p.y);

    vec2 halfSz = max(vec2(0.02), vec2(u_mask.y * aspect, u_mask.z) * 0.5);
    float feather = max(0.002, u_mask.w * 0.25);
    float sd = -1.0;

    if (mtype == 1) {
        // Rectangle
        vec2 q = abs(p) - halfSz;
        sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    } else if (mtype == 2) {
        // Ellipse
        vec2 pn = p / halfSz;
        sd = (length(pn) - 1.0) * min(halfSz.x, halfSz.y);
    } else if (mtype == 3) {
        // Diamond
        vec2 pn = abs(p) / halfSz;
        sd = (pn.x + pn.y - 1.0) * min(halfSz.x, halfSz.y) * 0.707;
    } else if (mtype == 4) {
        // Heart
        vec2 hp = p / max(0.05, min(halfSz.x, halfSz.y));
        hp.y = -hp.y + 0.22;
        hp.x = abs(hp.x);
        float a = hp.x * hp.x + hp.y * hp.y - 0.55;
        sd = (a * a * a - hp.x * hp.x * hp.y * hp.y * hp.y) * 0.35;
    } else if (mtype == 5) {
        // 5-Point Star
        vec2 sp = p / max(0.05, min(halfSz.x, halfSz.y));
        float ang = atan(sp.y, sp.x);
        float r = length(sp);
        float starR = 0.65 + 0.30 * cos(5.0 * ang);
        sd = (r - starR) * 0.5;
    } else if (mtype == 6) {
        // Split Curtain
        sd = p.x;
    } else if (mtype == 7) {
        // Cinematic Letterbox Bars
        sd = abs(p.y) - halfSz.y;
    }

    float alpha = 1.0 - smoothstep(-feather, feather, sd);
    if (u_mask2.w > 0.5) {
        alpha = 1.0 - alpha;
    }
    return clamp(alpha, 0.0, 1.0);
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
        return vec3(0.086, 0.659, 0.961); // OpenCut primary #16a8f5
    }
    if (inside) {
        return mix(rgb, vec3(0.086, 0.659, 0.961), 0.16);
    }
    return rgb;
}

vec3 samplePanoAt(vec2 uv, int mode, int srcKind) {
    if (mode == 6) {
        vec3 col = texture(u_tex, uv).rgb;
        return overlayRoiBox(col, uv, 0.028);
    }
    if (mode == 5) {
        return texture(u_tex, uv).rgb;
    }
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
        return col;
    }

    float yaw = u_cam.x;
    float pitch = u_cam.y;
    float roll = u_cam.z;
    float halfFov = clamp(u_cam.w, radians(10.0), radians(175.0)) * 0.5;
    float aspect = max(0.2, u_view.x);

    float ndc_x = uv.x * 2.0 - 1.0;
    float ndc_y = uv.y * 2.0 - 1.0;

    vec3 dCam;
    if (mode == 1) {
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
        float scale = tan(halfFov * 0.5);
        float px = ndc_x * aspect * scale;
        float py = ndc_y * scale;
        float r2 = px * px + py * py;
        float denom = 1.0 + r2;
        dCam = vec3(2.0 * px / denom, 2.0 * py / denom, (1.0 - r2) / denom);
    } else {
        float tanY = tan(min(halfFov, radians(78.0)));
        dCam = normalize(vec3(ndc_x * tanY * aspect, ndc_y * tanY, 1.0));
    }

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
    return sampleEquirect(lon, lat);
}

vec4 sampleFlat2D(vec2 uv) {
    float aspect = max(0.2, u_view.x);
    float texAspect = max(0.2, u_xform2.w);
    // Transform uv around center with scale & rotation
    vec2 p = uv - vec2(0.5 + u_xform.x * 0.5, 0.5 + u_xform.y * 0.5);
    p.x *= aspect;
    float c = cos(-u_xform2.x), s = sin(-u_xform2.x);
    p = vec2(c * p.x - s * p.y, s * p.x + c * p.y);
    // Fit media aspect inside canvas
    vec2 fitHalf = (texAspect >= aspect)
        ? vec2(aspect * 0.5, (aspect / texAspect) * 0.5)
        : vec2(texAspect * 0.5, 0.5);
    vec2 scaled = p / max(vec2(0.01), fitHalf * max(vec2(0.02), vec2(u_xform.z, u_xform.w)));
    vec2 suv = scaled * 0.5 + 0.5;
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        return vec4(0.0);
    }
    if (u_fx.x > 0.002) {
        float r = u_fx.x * 0.018;
        vec4 acc = texture(u_tex, suv) * 0.24;
        acc += texture(u_tex, clamp(suv + vec2( r,  0.0), 0.0, 1.0)) * 0.12;
        acc += texture(u_tex, clamp(suv + vec2(-r,  0.0), 0.0, 1.0)) * 0.12;
        acc += texture(u_tex, clamp(suv + vec2(0.0,  r),  0.0, 1.0)) * 0.12;
        acc += texture(u_tex, clamp(suv + vec2(0.0, -r),  0.0, 1.0)) * 0.12;
        acc += texture(u_tex, clamp(suv + vec2( r,  r) * 0.7, 0.0, 1.0)) * 0.07;
        acc += texture(u_tex, clamp(suv + vec2(-r,  r) * 0.7, 0.0, 1.0)) * 0.07;
        acc += texture(u_tex, clamp(suv + vec2( r, -r) * 0.7, 0.0, 1.0)) * 0.07;
        acc += texture(u_tex, clamp(suv + vec2(-r, -r) * 0.7, 0.0, 1.0)) * 0.07;
        return acc;
    }
    return texture(u_tex, suv);
}

vec3 blendColor(vec3 base, vec3 top, int mode) {
    if (mode == 1) return base * top;                             // Multiply
    if (mode == 2) return 1.0 - (1.0 - base) * (1.0 - top);       // Screen
    if (mode == 3) {                                               // Overlay
        return mix(2.0 * base * top, 1.0 - 2.0 * (1.0 - base) * (1.0 - top), step(0.5, base));
    }
    if (mode == 4) return min(base, top);                         // Darken
    if (mode == 5) return max(base, top);                         // Lighten
    return top;
}

void main() {
    vec2 uv = v_uv;
    int mode = int(u_view.y + 0.5);
    int srcKind = int(u_flags.z + 0.5);
    vec3 bgCol = u_bg.rgb;

    if (u_flags.w < 0.5) {
        fragColor = vec4(bgCol, 1.0);
        return;
    }

    // Minimap and Dual-Fisheye bypass 2D masks/fx
    if (mode == 6 || mode == 5) {
        fragColor = vec4(samplePanoAt(uv, mode, srcKind), 1.0);
        return;
    }

    vec3 col = bgCol;
    float alpha = 1.0;

    if (mode == 7) {
        vec4 s = sampleFlat2D(uv);
        col = s.rgb;
        alpha = s.a;
    } else {
        if (u_fx.x > 0.002 && mode <= 3) {
            float r = u_fx.x * 0.012;
            col = samplePanoAt(uv, mode, srcKind) * 0.36
                + samplePanoAt(uv + vec2( r, 0.0), mode, srcKind) * 0.16
                + samplePanoAt(uv + vec2(-r, 0.0), mode, srcKind) * 0.16
                + samplePanoAt(uv + vec2(0.0,  r), mode, srcKind) * 0.16
                + samplePanoAt(uv + vec2(0.0, -r), mode, srcKind) * 0.16;
        } else {
            col = samplePanoAt(uv, mode, srcKind);
        }
    }

    bool isRawA = (u_view.z >= 0.0 && uv.x < u_view.z);
    vec3 graded = applyGrade(col, isRawA, uv);

    // Mask & opacity over canvas background
    float maskA = evalMask(uv);
    float finalA = clamp(alpha * maskA * clamp(u_xform2.y, 0.0, 1.0), 0.0, 1.0);
    int bmode = int(u_xform2.z + 0.5);
    vec3 outCol = mix(bgCol, blendColor(bgCol, graded, bmode), finalA);

    // Optional PiP / Overlay image or video layer
    if (u_ovStyle.w > 0.5 && u_ovRect.z > 0.001 && u_ovRect.w > 0.001) {
        vec2 dp = uv - u_ovRect.xy;
        float oc = cos(-u_ovStyle.z), os = sin(-u_ovStyle.z);
        dp = vec2(oc * dp.x - os * dp.y, os * dp.x + oc * dp.y);
        vec2 ouv = dp / (u_ovRect.zw * 2.0) + 0.5;
        if (ouv.x >= 0.0 && ouv.x <= 1.0 && ouv.y >= 0.0 && ouv.y <= 1.0) {
            vec4 ovSample = texture(u_overlayTex, ouv);
            float ovAlpha = ovSample.a * clamp(u_ovStyle.x, 0.0, 1.0);
            outCol = mix(outCol, ovSample.rgb, ovAlpha);
        }
    }

    fragColor = vec4(outCol, 1.0);
}
