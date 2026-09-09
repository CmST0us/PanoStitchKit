R"GLSL(
// Batch-one NCHW. Two binary16 values per uint, low half first.
// Validated host geometry: dense groups=1 or depthwise groups=channels=outputs.
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Features {uint features[];};
layout(std430,binding=1) readonly buffer Weights {uint weights[];};
layout(std430,binding=2) readonly buffer Biases {uint biases[];};
layout(std430,binding=3) writeonly buffer Results {uint results[];};
uniform ivec4 inputShape; // width, height, channels, outputs
uniform ivec4 kernelShape; // kernel, stride, padding, groups
uniform ivec3 outputShape; // width, height, total half values
#ifndef NN_CONV_KERNEL
#define NN_CONV_KERNEL kernelShape.x
#endif
uint featureAt(uint i){return (features[i>>1u]>>((i&1u)*16u))&65535u;}
uint weightAt(uint i){return (weights[i>>1u]>>((i&1u)*16u))&65535u;}
uint biasAt(uint i){return (biases[i>>1u]>>((i&1u)*16u))&65535u;}
uint convolve(uint index){
 if(index>=uint(outputShape.z))return 0u;
 int x=int(index)%outputShape.x;
 int y=(int(index)/outputShape.x)%outputShape.y;
 int oc=int(index)/(outputShape.x*outputShape.y);
 int channels=inputShape.z/kernelShape.w;
 uvec2 sum=nnFixed16Product(biasAt(uint(oc)),0x3c00u);
 for(int c=0;c<channels;++c){
  int ic=kernelShape.w==1?c:oc;
  for(int ky=0;ky<NN_CONV_KERNEL;++ky){
   int iy=y*kernelShape.y+ky-kernelShape.z;
   if(iy<0 || iy>=inputShape.y)continue;
   for(int kx=0;kx<NN_CONV_KERNEL;++kx){
    int ix=x*kernelShape.y+kx-kernelShape.z;
    if(ix<0 || ix>=inputShape.x)continue;
    uint a=featureAt(uint((ic*inputShape.y+iy)*inputShape.x+ix));
    uint b=weightAt(uint(((oc*channels+c)*NN_CONV_KERNEL+ky)*NN_CONV_KERNEL+kx));
    sum=nnAdd64(sum,nnFixed16Product(a,b));
   }
  }
 }
 return nnFixed16Half(sum);
}
// Adjacent output pixels in an even-width row share channel, kernel and bias.
// Keep the two integer accumulators independent and in the original loop order.
uint convolvePair(uint index){
 int x=int(index)%outputShape.x;
 int y=(int(index)/outputShape.x)%outputShape.y;
 int oc=int(index)/(outputShape.x*outputShape.y);
 int channels=inputShape.z/kernelShape.w;
 uvec2 first=nnFixed16Product(biasAt(uint(oc)),0x3c00u),second=first;
 for(int c=0;c<channels;++c){
  int ic=kernelShape.w==1?c:oc;
  for(int ky=0;ky<NN_CONV_KERNEL;++ky){
   int iy=y*kernelShape.y+ky-kernelShape.z;
   if(iy<0 || iy>=inputShape.y)continue;
   for(int kx=0;kx<NN_CONV_KERNEL;++kx){
    int ix=x*kernelShape.y+kx-kernelShape.z;
    int next=ix+kernelShape.y;
    bool validFirst=ix>=0 && ix<inputShape.x;
    bool validSecond=next>=0 && next<inputShape.x;
    if(!validFirst && !validSecond)continue;
    uint b=weightAt(uint(((oc*channels+c)*NN_CONV_KERNEL+ky)*NN_CONV_KERNEL+kx));
    int row=(ic*inputShape.y+iy)*inputShape.x;
    if(validFirst)first=nnAdd64(first,nnFixed16Product(featureAt(uint(row+ix)),b));
    if(validSecond)second=nnAdd64(second,nnFixed16Product(featureAt(uint(row+next)),b));
   }
  }
 }
 return nnFixed16Half(first)|(nnFixed16Half(second)<<16u);
}
void main(){uint word=gl_GlobalInvocationID.x;if(word>=uint((outputShape.z+1)/2))return;
 uint index=word*2u;
 if((outputShape.x&1)==0 && index+1u<uint(outputShape.z))results[word]=convolvePair(index);
 else results[word]=convolve(index)|(convolve(index+1u)<<16u);
}
)GLSL"
