// INPUT_CHANNELS is specialized to the actual layer at program creation.
precision highp float;
precision highp int;
layout(local_size_x=8, local_size_y=8) in;
layout(rgba32f,binding=0) readonly uniform highp image2D src;
layout(rgba32f,binding=2) writeonly uniform highp image2D dst;
layout(std430,binding=3) readonly buffer Weights {vec4 weights[];};
layout(std430,binding=4) readonly buffer Biases {float biases[];};
uniform ivec2 size;
uniform int activation, bias_base, weight_base;
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(p,size)))return;
    int block=int(gl_GlobalInvocationID.z);
    int base=bias_base+block*4;
    vec4 sum=vec4(biases[base],biases[base+1],biases[base+2],biases[base+3]);
    int row=weight_base+block*INPUT_CHANNELS;
    for(int i=0;i<INPUT_CHANNELS;i+=4) {
        vec4 inputValue=imageLoad(src,ivec2(p.x+(i/4)*size.x,p.y));
        sum+=inputValue.x*weights[row+i];
        sum+=inputValue.y*weights[row+i+1];
        sum+=inputValue.z*weights[row+i+2];
        sum+=inputValue.w*weights[row+i+3];
    }
    if(activation==2)sum=clamp(sum,vec4(0),vec4(6));
    if(activation==1)sum=max(sum,vec4(0));
    imageStore(dst,ivec2(p.x+block*size.x,p.y),sum);
}
