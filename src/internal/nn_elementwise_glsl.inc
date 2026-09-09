R"GLSL(
// Finite inputs, validated counts and operations. Packed binary16 output.
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Left {uint leftValues[];};
layout(std430,binding=1) readonly buffer Right {uint rightValues[];};
layout(std430,binding=2) writeonly buffer Output {uint outputValues[];};
uniform uvec4 counts; // lhs count, rhs count, output count, operation
uniform uvec2 formats; // 0 packed half, 1 float32 bits
float leftAt(uint i){return formats.x==1u?uintBitsToFloat(leftValues[i]):unpackHalf2x16(leftValues[i>>1u])[i&1u];}
float rightAt(uint i){return formats.y==1u?uintBitsToFloat(rightValues[i]):unpackHalf2x16(rightValues[i>>1u])[i&1u];}
uint nnHalfAway(float value){
 uint bits=floatBitsToUint(value),sign=(bits>>16u)&0x8000u;
 int exponent=int((bits>>23u)&255u)-127;
 if(exponent < -25)return sign;
 if(exponent > 15)return sign|0x7c00u;
 uint significand=(bits&0x7fffffu)|0x800000u;
 uint shift=exponent < -14?uint(-exponent-1):13u;
 uint rounded=(significand+(1u<<(shift-1u)))>>shift;
 return sign|(exponent < -14?rounded:(uint(exponent+14)<<10u)+rounded);
}
uint element(uint i){
 if(i>=counts.z)return 0u;
 uint op=counts.w;
 float value=(op==5u && i>=counts.x)?rightAt(i-counts.x):leftAt(i);
 if(op>=1u && op<=3u){float rhs=rightAt(counts.y==1u?0u:i);
  if(op==1u)value+=rhs;else if(op==2u)value-=rhs;else value*=rhs;
 }else if(op==4u && value<=0.0)value=0.0;
 return nnHalfAway(value);
}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=(counts.z+1u)/2u)return;
 outputValues[i]=element(i*2u)|(element(i*2u+1u)<<16u);
}
)GLSL"
