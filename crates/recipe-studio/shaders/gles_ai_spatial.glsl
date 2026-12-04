// SPDX-License-Identifier: LicenseRef-Proprietary
// Channel layout and kernel geometry are constant for each layer.
precision highp float;
precision highp int;
layout(local_size_x=8,local_size_y=8) in;
layout(rgba32f,binding=0) readonly uniform highp image2D src;
layout(rgba32f,binding=2) writeonly uniform highp image2D dst;
layout(std430,binding=3) readonly buffer Weights {vec4 weights[];};
layout(std430,binding=4) readonly buffer Biases {float biases[];};
uniform ivec2 size, source_size;
uniform int activation, weight_base, bias_base, output_channels;
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p,size))) return;
    int block=int(gl_GlobalInvocationID.z), lane=block*4;
    vec4 sum=vec4(0);
    for (int k=0;k<4;++k) if (lane+k<output_channels) sum[k]=biases[bias_base+lane+k];
    ivec2 origin=p*STRIDE-PAD;
#if DEPTHWISE
    int base=weight_base+block*KERNEL_SIZE*KERNEL_SIZE;
    for (int y=0;y<KERNEL_SIZE;++y) {
        for (int x=0;x<KERNEL_SIZE;++x) {
            ivec2 q=origin+ivec2(x,y);
            if (all(greaterThanEqual(q,ivec2(0))) && all(lessThan(q,source_size))) {
                vec4 v=imageLoad(src,q+ivec2(block*source_size.x,0));
                sum+=v*weights[base+y*KERNEL_SIZE+x];
            }
        }
    }
#else
    int base=weight_base+block*IN_CHANNELS*9;
    // Fetch each input tile once per four input lanes and four output channels.
    for (int group=0;group<(IN_CHANNELS+3)/4;++group) {
        vec4 tile[9];
        bool valid[9];
        for (int i=0;i<9;++i) {
            ivec2 q=origin+ivec2(i%3,i/3);
            valid[i]=all(greaterThanEqual(q,ivec2(0))) && all(lessThan(q,source_size));
            tile[i]=valid[i]?imageLoad(src,q+ivec2(group*source_size.x,0)):vec4(0);
        }
        for (int c=0;c<4 && group*4+c<IN_CHANNELS;++c) {
            for (int i=0;i<9;++i) if (valid[i]) sum+=tile[i][c]*weights[base+(group*4+c)*9+i];
        }
    }
#endif
    if (activation==2) sum=clamp(sum,vec4(0),vec4(6));
    if (activation==1) sum=max(sum,vec4(0));
    imageStore(dst,ivec2(p.x+block*size.x,p.y),sum);
}
