#version 320 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=8) in;
layout(binding=0, rgba16f) readonly uniform highp image2D panorama;
layout(std430,binding=1) writeonly buffer Output { uint words[]; };
layout(std430,binding=2) readonly buffer Matrix {
    vec4 decode_rows[3], y_row, cb_row, cr_row, decode_code, encode_code, limits;
    uvec4 storage;
};
uniform int pitch;
float apply_row(vec3 rgb, vec4 row) {
    return fma(row.b,rgb.b,fma(row.g,rgb.g,row.r*rgb.r));
}
uint pack_code(float value,float offset,float scale,float lo,float hi) {
    return uint(floor(clamp(fma(value,scale,offset),lo,hi)+0.5)) << storage.x;
}
void main() {
    ivec2 block = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(panorama);
    if (any(greaterThanEqual(block,size/2))) return;
    vec2 uv[4];
    for (int dy=0;dy<2;++dy) {
        uint pair=0u;
        for (int dx=0;dx<2;++dx) {
            vec3 raw=imageLoad(panorama,2*block+ivec2(dx,dy)).rgb;
            vec3 rgb=clamp(mix(raw,vec3(0),isnan(raw)),0.0,1.0);
            pair |= pack_code(apply_row(rgb,y_row),encode_code.x,encode_code.y,limits.x,limits.y) << uint(dx*16);
            uv[2*dy+dx]=vec2(apply_row(rgb,cb_row),apply_row(rgb,cr_row));
        }
        words[(2*block.y+dy)*pitch+block.x]=pair;
    }
    precise vec2 avg=((uv[0]+uv[1])+(uv[2]+uv[3]))*0.25;
    words[(size.y+block.y)*pitch+block.x]=pack_code(avg.x,encode_code.z,encode_code.w,limits.z,limits.w)
        | (pack_code(avg.y,encode_code.z,encode_code.w,limits.z,limits.w)<<16);
}
