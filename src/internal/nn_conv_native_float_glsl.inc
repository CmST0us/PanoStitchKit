R"GLSL(
// Performance path: identical NCHW graph and weights, native float FMA sums.
// Accumulation differs from the reference integer arithmetic by design.
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Features {uint features[];};
layout(std430,binding=1) readonly buffer Weights {uint weights[];};
layout(std430,binding=2) readonly buffer Biases {uint biases[];};
layout(std430,binding=3) writeonly buffer Results {uint results[];};
uniform ivec4 inputShape;
uniform ivec4 kernelShape;
uniform ivec3 outputShape;
float feature(uint i){return unpackHalf2x16(features[i>>1u])[i&1u];}
float weight(uint i){return unpackHalf2x16(weights[i>>1u])[i&1u];}
float bias(uint i){return unpackHalf2x16(biases[i>>1u])[i&1u];}
void main(){
 uint word=gl_GlobalInvocationID.x,index=word*2u;
 if(index>=uint(outputShape.z))return;
 ivec2 x=ivec2(int(index)%outputShape.x,int(index+1u)%outputShape.x);
 ivec2 y=ivec2((int(index)/outputShape.x)%outputShape.y,(int(index+1u)/outputShape.x)%outputShape.y);
 ivec2 oc=ivec2(int(index)/(outputShape.x*outputShape.y),int(index+1u)/(outputShape.x*outputShape.y));
 int channels=inputShape.z/kernelShape.w;
 vec2 sum=vec2(bias(uint(oc.x)),index+1u<uint(outputShape.z)?bias(uint(oc.y)):0.0);
 for(int c=0;c<channels;++c){
  ivec2 ic=kernelShape.w==1?ivec2(c):oc;
  for(int ky=0;ky<kernelShape.x;++ky){
   ivec2 iy=y*kernelShape.y+ky-kernelShape.z;
   for(int kx=0;kx<kernelShape.x;++kx){
    ivec2 ix=x*kernelShape.y+kx-kernelShape.z;
    for(int p=0;p<2;++p)if(index+uint(p)<uint(outputShape.z) && iy[p]>=0 && iy[p]<inputShape.y && ix[p]>=0 && ix[p]<inputShape.x){
     float a=feature(uint((ic[p]*inputShape.y+iy[p])*inputShape.x+ix[p]));
     float b=weight(uint(((oc[p]*channels+c)*kernelShape.x+ky)*kernelShape.x+kx));
     sum[p]=fma(a,b,sum[p]);
    }
   }
  }
 }
 results[word]=packHalf2x16(sum);
}
)GLSL"
