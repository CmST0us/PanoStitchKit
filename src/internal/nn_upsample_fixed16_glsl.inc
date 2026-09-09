R"GLSL(
// One separable axis per dispatch, with half rounding after each axis.
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Input {uint inputValues[];};
layout(std430,binding=1) readonly buffer Axis {uvec2 coordinates[];}; // low index, packed near/far half
layout(std430,binding=2) writeonly buffer Output {uint outputValues[];};
uniform ivec4 shape; // input width,height,channels,axis (0 horizontal,1 vertical)
uint inputAt(int i){uint n=uint(i);return (inputValues[n>>1u]>>((n&1u)*16u))&65535u;}
uint interpolate(uint index){
 int ow=shape.x*(shape.w==0?2:1),oh=shape.y*(shape.w==1?2:1);
 if(index>=uint(ow*oh*shape.z))return 0u;
 int x=int(index)%ow,y=(int(index)/ow)%oh,c=int(index)/(ow*oh);
 uvec2 a=coordinates[shape.w==0?x:y];
 int lo=int(a.x),hi=min(lo+1,(shape.w==0?shape.x:shape.y)-1);
 int first=shape.w==0?(c*shape.y+y)*shape.x+lo:(c*shape.y+lo)*shape.x+x;
 int second=shape.w==0?(c*shape.y+y)*shape.x+hi:(c*shape.y+hi)*shape.x+x;
 return nnFixed16Half(nnAdd64(nnFixed16Product(inputAt(first),a.y&65535u),nnFixed16Product(inputAt(second),a.y>>16u)));
}
void main(){uint i=gl_GlobalInvocationID.x;uint count=uint(shape.x*shape.y*shape.z*2);
 if(i>=(count+1u)/2u)return;
 outputValues[i]=interpolate(i*2u)|(interpolate(i*2u+1u)<<16u);
}
)GLSL"
