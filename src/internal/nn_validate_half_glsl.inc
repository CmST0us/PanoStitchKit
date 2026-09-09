R"GLSL(
// Check packed intermediate half values without reading the tensor back to CPU.
// First failing graph node is retained across dispatches; 0xffffffff means none.
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Values {uint values[];};
layout(std430,binding=1) buffer Failure {uint firstFailure;};
uniform uvec2 validation; // half count, graph node ID
void main(){uint word=gl_GlobalInvocationID.x;if(word>=(validation.x+1u)/2u)return;
 uint bits=values[word];
 bool invalid=(bits&0x7c00u)==0x7c00u;
 if(word*2u+1u<validation.x)invalid=invalid || ((bits>>16u)&0x7c00u)==0x7c00u;
 if(invalid)atomicMin(firstFailure,validation.y);
}
)GLSL"
