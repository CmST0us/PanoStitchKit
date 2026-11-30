// SPDX-License-Identifier: LicenseRef-Proprietary
#include <metal_stdlib>
using namespace metal;

// Resize in RGB signal space before prediction (half-pixel centers, edge extension).
kernel void hdrGuide(texture2d<float,access::read> src [[texture(0)]],
                     device half *guide [[buffer(1)]], uint2 q [[thread_position_in_grid]]) {
    if (any(q >= uint2(256))) return;
    uint2 last = uint2(src.get_width(),src.get_height()) - 1;
    float2 pos = clamp((float2(q)+0.5f)*float2(last+1)/256.0f-0.5f, 0.0f, float2(last));
    uint2 lo = uint2(pos), hi = min(lo+1,last);
    float2 w = pos-float2(lo);
    float3 top = (1-w.x)*src.read(lo).rgb + w.x*src.read(uint2(hi.x,lo.y)).rgb;
    float3 bottom = (1-w.x)*src.read(uint2(lo.x,hi.y)).rgb + w.x*src.read(hi).rgb;
    half3 rgb = half3((1-w.y)*top+w.y*bottom);
    for(uint c=0;c<3;++c) guide[c*65536+q.y*256+q.x] = rgb[c];
}

// The 1.2.41 model's 9 → 3 output projection, paired with abc0234f6789def0.bin.
constant float conv[30] = {
    -0.342860162,-0.162750721,0.310179651,0.0620621182,0.246311322,-0.325780541,-0.116667107,-0.118906453,0.22734049,
    0.24107191,0.0378508493,0.233197466,0.555095851,-0.581379414,-0.141701743,0.061954692,0.0844630525,0.357449263,
    0.451065809,-0.128424987,-0.563818693,-0.10904412,0.107817948,0.00463163527,0.40791893,0.188592553,0.0139544886,
    0.349219292,0.165936917,0.103550024
};

kernel void hdrToPq(texture2d<float,access::read> src [[texture(0)]],
                    texture2d<float,access::write> dst [[texture(1)]],
                    device const float2 *grid [[buffer(1)]], device const float4 *lut [[buffer(2)]],
                    device const float4 *view [[buffer(3)]],
                    uint2 q [[thread_position_in_grid]]) {
    if (q.x >= src.get_width() || q.y >= src.get_height()) return;
    float3 rgb=src.read(q).rgb;
    float3 z=rgb*16.0f;
    uint3 lo=uint3(clamp(floor(z),0.0f,15.0f));
    // Studio specializes its spatially degenerate grid, using the final spatial bin at each far edge.
    uint offset=(q.x+1==src.get_width() && q.x>0 ? 16u:0u)+(q.y+1==src.get_height() && q.y>0 ? 272u:0u);
    float v[9];
    for(uint c=0;c<3;++c){
        uint i=(lo[c]*289+offset)*3+c;
        float f=z[c]-float(lo[c]);
        float2 pair=fma(f, grid[i+867], (1-f)*grid[i]);
        v[2*c]=pair.x; v[2*c+1]=pair.y; v[6+c]=rgb[c];
    }
    float3 coords;
    for(uint c=0;c<3;++c) {
        float value=conv[27+c];
        for(uint k=0;k<9;++k) value+=v[k]*conv[9*c+k];
        coords[c]=saturate(value)*16;
    }
    lo=uint3(min(floor(coords),15.0f));
    float3 f=coords-float3(lo);
    // Tetrahedral interpolation, R changes fastest in the model's cube.
    uint3 order = f.r>f.g ? (f.g>f.b ? uint3(0,1,2) : f.r>f.b ? uint3(0,2,1) : uint3(2,0,1))
                          : (f.b>f.g ? uint3(2,1,0) : f.b>f.r ? uint3(1,2,0) : uint3(1,0,2));
    uint3 step=uint3(1,17,289);
    uint i=lo.x + 17*lo.y + 289*lo.z, j=i+step[order.x], k=j+step[order.y];
    float3 pq=(1-f[order.x])*lut[i].rgb + (f[order.x]-f[order.y])*lut[j].rgb
              +(f[order.y]-f[order.z])*lut[k].rgb + f[order.z]*lut[i+307].rgb;
    if (view[0].x != 0) {
        float3 pos = saturate(pq) * 32;
        uint3 cell = uint3(min(floor(pos), 31.0f));
        float3 w = pos - float3(cell);
        uint base = 1 + cell.x + 33 * cell.y + 1089 * cell.z;
        float3 lower = mix(mix(view[base].rgb, view[base+1].rgb, w.x),
                           mix(view[base+33].rgb, view[base+34].rgb, w.x), w.y);
        base += 1089;
        float3 upper = mix(mix(view[base].rgb, view[base+1].rgb, w.x),
                           mix(view[base+33].rgb, view[base+34].rgb, w.x), w.y);
        pq = mix(lower, upper, w.z);
    }
    dst.write(float4(saturate(pq),1),q);
}

kernel void hdrReadHalf(texture2d<half,access::read> src [[texture(0)]], device half4* result [[buffer(1)]], uint2 q [[thread_position_in_grid]]) {
    if (q.x >= src.get_width() || q.y >= src.get_height()) return;
    result[q.y*src.get_width()+q.x]=src.read(q);
}
