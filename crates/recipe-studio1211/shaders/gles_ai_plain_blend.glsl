#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32, local_size_y=4) in;
uniform highp sampler2D upper_image, lower_image;
uniform int bgra;
layout(std430, binding=0) readonly buffer Ramps { ivec2 ramp[]; };
layout(std430, binding=1) readonly buffer Weights { float ratio[]; };
layout(rgba8, binding=0) writeonly uniform highp image2D destination;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = textureSize(upper_image, 0);
    if (any(greaterThanEqual(p, size))) return;
    ivec2 at = ivec2(p.x, size.y-1-p.y);
    ivec2 r = ramp[p.x];
    int width = r.y-r.x, row = clamp(p.y-r.x, 0, width);
    float weight = ratio[width*(width+1)/2 + row];
    vec3 a = roundEven(texelFetch(upper_image,at,0).rgb*255.0);
    vec3 b = roundEven(texelFetch(lower_image,at,0).rgb*255.0);
    // Host blends integer byte values in f64 and rounds half up. Recover
    // the sign of the exact residual when the f32 result lands on a half.
    precise vec3 v = fma(b-a,vec3(weight),a);
    precise vec3 residual = fma(b-a,vec3(weight),a-v);
    vec3 q = floor(v), part = v-q;
    for (int k=0; k<3; ++k)
        if (part[k]>0.5 || (part[k]==0.5 && residual[k]>=0.0)) q[k]+=1.0;
    imageStore(destination,p,vec4((bgra!=0 ? q : q.bgr)/255.0,1.0));
}
