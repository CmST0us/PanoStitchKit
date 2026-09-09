R"GLSL(
// Signed fixed16 arithmetic stored as low/high two's-complement uint32 words.
// Finite binary16 operands only. Accumulated magnitude must fit signed 64 bits.
uvec2 nnAdd64(uvec2 a,uvec2 b){uint lo=a.x+b.x;return uvec2(lo,a.y+b.y+uint(lo<a.x));}
uvec2 nnNeg64(uvec2 v){return nnAdd64(~v,uvec2(1u,0u));}
uvec2 nnShiftLeft64(uvec2 v,uint s){
 if(s==0u)return v;
 if(s>=32u)return uvec2(0u,v.x<<(s-32u));
 return uvec2(v.x<<s,(v.y<<s)|(v.x>>(32u-s)));
}
uvec2 nnShiftRight64(uvec2 v,uint s){
 if(s==0u)return v;
 if(s>=32u)return uvec2(v.y>>(s-32u),0u);
 return uvec2((v.x>>s)|(v.y<<(32u-s)),v.y>>s);
}
uvec2 nnFixed16Product(uint a,uint b){
 uint ea=max((a>>10u)&31u,1u),eb=max((b>>10u)&31u,1u);
 if(ea+eb<14u)return uvec2(0u);
#ifdef NN_PRODUCT_BINARY32
 // Binary32 multiplication with explicit fixed16 quantization. Keep the
 // original exponent gate, including its nonstandard underflow behavior.
 // A binary16 product has at most 22 significant bits and fits binary32.
 highp vec2 operands=unpackHalf2x16(a|(b<<16u));
 highp float magnitude=abs(operands.x*operands.y)*65536.0;
 uvec2 value;
 if(magnitude<8388608.0)value=uvec2(uint(floor(magnitude+0.5)),0u);
 else {
  uint bits=floatBitsToUint(magnitude);
  value=nnShiftLeft64(uvec2((bits&0x7fffffu)|0x800000u,0u),((bits>>23u)&255u)-150u);
 }
#else
 uint ma=(a&1023u)+uint((a&0x7c00u)!=0u)*1024u;
 uint mb=(b&1023u)+uint((b&0x7c00u)!=0u)*1024u;
 uint product=ma*mb;
 int shift=int(ea+eb)-34;
 uvec2 value;
 if(shift>=0)value=nnShiftLeft64(uvec2(product,0u),uint(shift));
 else {uint s=uint(-shift);value=uvec2((product+(1u<<(s-1u)))>>s,0u);}
#endif
 return ((a^b)&0x8000u)!=0u?nnNeg64(value):value;
}
uint nnFixed16Half(uvec2 value){
 uint sign=(value.y&0x80000000u)!=0u?0x8000u:0u;
 uvec2 magnitude=sign!=0u?nnNeg64(value):value;
 if(magnitude.y==0u && magnitude.x<4u)return sign|(magnitude.x<<8u);
 uint leading=magnitude.y!=0u?32u+uint(findMSB(magnitude.y)):uint(findMSB(magnitude.x));
 // Any magnitude >= 2^32 rounds outside finite binary16 range.
 if(leading>=32u)return sign|0x7c00u;
 uint significand;
 if(leading>10u){
  uvec2 rounded=nnAdd64(magnitude,nnShiftLeft64(uvec2(1u,0u),leading-11u));
  significand=nnShiftRight64(rounded,leading-10u).x;
 }else significand=magnitude.x<<(10u-leading);
 if(significand==2048u){significand=1024u;++leading;}
 if(leading>=32u)return sign|0x7c00u;
 return sign|((leading-1u)<<10u)|(significand-1024u);
}
)GLSL"
